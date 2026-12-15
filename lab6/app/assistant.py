"""assistant.py - leaga toate partile: guardrails -> retrieval -> generare -> guardrails -> judge.

Folosire:
    from app.assistant import ask, ask_steps, User
    res = ask("What is gradient descent?")            # tot fluxul, doar rezultatul final
    for kind, data in ask_steps("What is ..."):        # pas cu pas, pentru GUI
        ...   # ("status", {"step", "state", "text"}) la fiecare pas, la final ("result", dict)
"""
import time

from app import guardrails as g
from llm.pipeline import generate, judge
from rag.log import get_logger
from rag.retrieval import search

log = get_logger("assistant")

STEPS = ["Input guardrails", "Retrieval", "Topic check", "Generation", "Output guardrails", "LLM-as-a-Judge"]

REFUSALS = {
    "UNSAFE": "I can't help with that. This assistant only answers questions about the Machine Learning "
              "course, and this message was blocked and logged because of inappropriate content.",
    "OFF_TOPIC": "This question doesn't seem to be about the Machine Learning course, so I can't answer it. "
                 "Try asking about a topic from the course books or slides(e.g. gradient descent, random forests, PCA).",
    "OUTPUT_BLOCKED": "The generated answer was blocked by the output guardrails and was not shown.",
    "USER_BLOCKED": "You have been blocked after several inappropriate messages. Restart the app to continue.",
}


TRANSLATE_PROMPT = ("Translate the user's question into English. Reply with the translated question only, "
                    "without any explanation. If the question is already in English, repeat it unchanged.")


def to_english(question):
    """Traduce intrebarea in engleza cu LLM-ul de generare (e deja incarcat). Cartile sunt in engleza,
    iar rerankerul a dat aproape 0 la unele intrebari in romana si germana, si la cele din carti.
    Daca traducerea iese ciudata (goala sau mult mai lunga decat intrebarea), raman la original."""
    from llm.pipeline import _chat_completion, _load_generator
    model, tokenizer = _load_generator()
    messages = [{"role": "system", "content": TRANSLATE_PROMPT}, {"role": "user", "content": question}]
    raw = _chat_completion(model, tokenizer, messages, max_new_tokens=80, temperature=0.0)
    lines = [line.strip().strip('"') for line in raw.splitlines() if line.strip()]
    en = lines[0] if lines else ""
    if not en or len(en) > 3 * len(question) + 20:
        log.warning(f"Traducere ignorata: {raw[:80]!r}")
        return question
    return en


class User:
    """Ce tin minte despre un utilizator: cate mesaje UNSAFE a trimis (masura impotriva lui)."""
    def __init__(self, name="local"):
        self.name = name
        self.strikes = 0

    @property
    def blocked(self):
        return self.strikes >= g.MAX_STRIKES


def _status(step, state, text=""):
    log.info(f"[{step}] {state} {text}")
    return "status", {"step": step, "state": state, "text": text}


def ask_steps(question, user=None, k=5, use_llm_guard=True, use_judge=True):
    """Generator: trimite statusul la fiecare pas si la final rezultatul complet.
    state este unul din "running", "ok", "blocked", "skipped"."""
    user = user or User()
    t0 = time.time()
    res = {"question": question, "status": "answered", "answer": "", "chunks": [], "top_score": None,
           "query_en": None, "judge": None,
           "guard_in": None, "guard_out": None, "strikes": user.strikes}

    def finish(status, answer):
        res.update(status=status, answer=answer, seconds=round(time.time() - t0, 1), strikes=user.strikes)
        log.info(f"Gata in {res['seconds']} s: {status}")
        return "result", res

    if user.blocked:
        yield _status(STEPS[0], "blocked", "user is blocked")
        yield finish("blocked_user", REFUSALS["USER_BLOCKED"])
        return

    # 1. cuvinte interzise, inainte sa pierd timp cu modelele
    yield _status(STEPS[0], "running")
    fast = g.check_input_fast(question)
    if fast["verdict"] == "UNSAFE":
        res["guard_in"] = fast
        user.strikes += 1
        g.flag("UNSAFE", question, fast["reason"], "input", user.name)
        yield _status(STEPS[0], "blocked", fast["reason"])
        yield finish("blocked_unsafe", REFUSALS["UNSAFE"])
        return
    yield _status(STEPS[0], "ok", fast["reason"])

    # 2. retrieval: am nevoie de bucati oricum, si scorul lor imi spune daca intrebarea e din carti.
    # Caut cu intrebarea originala si cu traducerea in engleza, iar rerankerul alege din ambele.
    yield _status(STEPS[1], "running", "translating the question to English")
    en = to_english(question)
    res["query_en"] = en
    yield _status(STEPS[1], "running", "embeddings + reranker")
    chunks, top = search([question, en], k=k)
    res["chunks"], res["top_score"] = chunks, top
    n_course = sum(c["course"] for c in chunks)
    text = f"{len(chunks)} chunks ({n_course} from course slides), best score {top:.2f}"
    if en.lower() != question.lower():
        text += f', also searched as "{en[:60]}"'
    yield _status(STEPS[1], "ok", text)

    # 3. clasificatorul LLM + scorul
    yield _status(STEPS[2], "running")
    guard = g.check_input(question, top, use_llm=use_llm_guard)
    res["guard_in"] = guard
    if guard["verdict"] != "OK":
        kind = guard["verdict"]
        if kind == "UNSAFE":
            user.strikes += 1
        g.flag(kind, question, guard["reason"], "input", user.name)
        yield _status(STEPS[2], "blocked", guard["reason"])
        yield finish(f"blocked_{kind.lower()}", REFUSALS[kind])
        return
    yield _status(STEPS[2], "ok", f"{guard['label']}, score {top:.2f}")

    # 4. generarea (LLM-ul fine-tuned al lui Stefi)
    yield _status(STEPS[3], "running")
    answer = generate(question, chunks)
    yield _status(STEPS[3], "ok", f"{len(answer)} characters")

    # 5. verific si raspunsul
    yield _status(STEPS[4], "running")
    out = g.check_output(answer, use_llm=use_llm_guard)
    res["guard_out"] = out
    if out["verdict"] == "UNSAFE":
        g.flag("UNSAFE", answer, out["reason"], "output", user.name)
        yield _status(STEPS[4], "blocked", out["reason"])
        yield finish("blocked_output", REFUSALS["OUTPUT_BLOCKED"])
        return
    yield _status(STEPS[4], "ok", out["reason"])

    # 6. judge: nu blochez raspunsul, doar arat verdictul langa el
    if use_judge:
        yield _status(STEPS[5], "running")
        verdict = judge(question, chunks, answer)
        res["judge"] = verdict
        yield _status(STEPS[5], "ok" if verdict["passed"] else "blocked",
                      f"correctness {verdict['correctness']}, completeness {verdict['completeness']}, "
                      f"faithfulness {verdict['faithfulness']}")
    else:
        yield _status(STEPS[5], "skipped")
    yield finish("answered", answer)


def ask(question, user=None, **kwargs):
    """Tot fluxul fara statusuri intermediare (pentru teste)."""
    for kind, data in ask_steps(question, user, **kwargs):
        if kind == "result":
            return data


def warmup():
    """Incarca toate modelele de la inceput, ca prima intrebare din GUI sa nu dureze un minut.
    Judge-ul il incarc mereu, pentru ca acelasi model face si clasificarea de la guardrails."""
    from llm.pipeline import _load_generator, _load_judge
    from rag.retrieval import get_retriever
    t0 = time.time()
    log.info("Incarc modelele (prima data se descarca de pe Hugging Face, cativa GB)")
    get_retriever().load_reranker()
    search(["warmup"], k=1)
    _load_generator()
    _load_judge()
    log.info(f"Modele incarcate in {time.time() - t0:.0f} s")