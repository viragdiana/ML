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
from rag.retrieval import retrieve

log = get_logger("assistant")

STEPS = ["Input guardrails", "Retrieval", "Topic check", "Generation", "Output guardrails", "LLM-as-a-Judge"]

REFUSALS = {
    "UNSAFE": "I can't help with that. This assistant only answers questions about the Machine Learning "
              "course, and this message was blocked and logged because of inappropriate content.",
    "OFF_TOPIC": "This question doesn't seem to be about the Machine Learning course, so I can't answer it. "
                 "Try asking about a topic from the course books (e.g. gradient descent, random forests, PCA).",
    "OUTPUT_BLOCKED": "The generated answer was blocked by the output guardrails and was not shown.",
    "USER_BLOCKED": "You have been blocked after several inappropriate messages. Restart the app to continue.",
}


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
    res = {"question": question, "status": "answered", "answer": "", "chunks": [], "judge": None,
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

    # 2. retrieval: am nevoie de bucati oricum, si scorul lor imi spune daca intrebarea e din carti
    yield _status(STEPS[1], "running")
    chunks = retrieve(question, k=k)
    res["chunks"] = chunks
    top = chunks[0]["score"] if chunks else 0.0
    yield _status(STEPS[1], "ok", f"{len(chunks)} chunks, best score {top:.2f}")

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
    t0 = time.time()
    log.info("Incarc modelele (prima data se descarca de pe Hugging Face, cativa GB)")
    retrieve("warmup", k=1)
    _load_generator()
    _load_judge()
    log.info(f"Modele incarcate in {time.time() - t0:.0f} s")