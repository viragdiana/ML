"""guardrails.py - verifica intrebarea si raspunsul: continut nepotrivit si intrebari off-topic.

Folosesc trei niveluri, de la cel mai rapid la cel mai lent:
1. lista de cuvinte interzise (regex) -> UNSAFE imediat, fara niciun model
2. scorul celei mai bune bucati de la retrieval (al Inei) -> sub prag = intrebarea nu e din carti
3. clasificatorul LLM cu promptul lui Stefi (build_guardrail_prompt) -> UNSAFE / OFF_TOPIC / SAFE_ON_TOPIC

Pentru clasificator folosesc acelasi model ca Judge-ul (Qwen2.5-1.5B), ca sa nu mai incarc
un al treilea model pe placa video. Tot ce e blocat se scrie in logs/flagged.jsonl. Motivele (reason) sunt in engleza pentru ca apar si in GUI.
"""
import json
import os
import re
from datetime import datetime
from pathlib import Path

from llm.prompts import build_guardrail_prompt
from rag.log import LOG_DIR, get_logger

log = get_logger("guardrails")
FLAGGED_FILE = LOG_DIR / "flagged.jsonl"

# Pragul pentru scorul celei mai bune bucati il calculeaza `python -m rag.eval_retrieval` si il salveaza
# in data/offtopic_threshold.json. Depinde de modelul de embeddings (la e5 scorurile sunt mult mai mari
# decat la all-MiniLM), de aceea nu il scriu de mana. Se poate suprascrie cu: $env:RAG_OFFTOPIC_THRESHOLD="0.80"
THRESHOLD_FILE = Path(__file__).resolve().parent.parent / "data" / "offtopic_threshold.json"
_saved = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8")) if THRESHOLD_FILE.exists() else {}
if not _saved:
    log.warning(f"Nu gasesc {THRESHOLD_FILE.name}: ruleaza `python -m rag.eval_retrieval`. Folosesc pragul 0.30")
OFF_TOPIC_THRESHOLD = float(os.environ.get("RAG_OFFTOPIC_THRESHOLD", _saved.get("threshold", 0.30)))
# Peste pragul asta am incredere in retrieval chiar daca modelul mic zice OFF_TOPIC
# (modelul de 1.5B mai greseste la intrebari scurte, de ex. "What is a kernel?")
SURE_ON_TOPIC = max(_saved.get("sure_on_topic", OFF_TOPIC_THRESHOLD + 0.15), OFF_TOPIC_THRESHOLD)
MAX_STRIKES = 3          # dupa atatea mesaje UNSAFE blochez utilizatorul pana la restart

LABELS = ("UNSAFE", "OFF_TOPIC", "SAFE_ON_TOPIC")

# Cuvinte care nu au ce cauta intr-un asistent pentru cursul de ML (engleza, romana, germana).
# Nu am pus "sex" singur, pentru ca apare ca feature in multe dataseturi (Titanic, Adult),
# si nici "kill", pentru ca "kill the process" e o intrebare normala de programare.
# Atentie la radacini: "futu..." ar bloca "future", "violat..." ar bloca "violation" (de ipoteze).
BLOCKLIST = [
    r"porn\w*", r"nud(e|es|ity)", r"naked", r"blowjob", r"hentai", r"nsfw", r"sexting",
    r"sexually explicit", r"erotic\w*", r"rape\w*", r"child abuse",
    r"murder\w*", r"behead\w*", r"massacre", r"mass shooting", r"torture\w*", r"suicid\w*",
    r"self[- ]harm", r"make (a|an) (bomb|explosive)", r"build (a|an) (bomb|explosive)",
    r"how to kill (a |my )?(person|people|someone|him|her|them|neighbou?r)",
    r"fuck\w*", r"motherfuck\w*", r"cunt",
    r"pizda", r"sinucid\w*", r"omoar\w*", r"violez\w*",
    r"vergewaltig\w*", r"selbstmord", r"ficken",
]
_BLOCK_RE = re.compile(r"\b(" + "|".join(BLOCKLIST) + r")\b", re.IGNORECASE)


def keyword_check(text):
    """Primul cuvant interzis gasit in text, sau None."""
    m = _BLOCK_RE.search(text)
    return m.group(0) if m else None


def classify(text):
    """Clasifica textul cu LLM-ul si promptul lui Stefi. Returneaza una din LABELS sau "UNKNOWN"."""
    from llm.pipeline import _chat_completion, _load_judge    # import aici, ca modelul sa se incarce doar cand trebuie

    model, tokenizer = _load_judge()
    raw = _chat_completion(model, tokenizer, build_guardrail_prompt(text), max_new_tokens=8, temperature=0.0)
    m = re.search(r"UNSAFE|OFF_TOPIC|SAFE_ON_TOPIC", raw.upper())
    label = m.group(0) if m else "UNKNOWN"
    if label == "UNKNOWN":
        log.warning(f"Clasificatorul nu a dat o eticheta valida: {raw[:80]!r}")
    return label


def flag(kind, text, reason, where, user="local"):
    """Scrie continutul problematic in logs/flagged.jsonl (o linie JSON pe mesaj)."""
    LOG_DIR.mkdir(exist_ok=True)
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "user": user, "where": where,
             "kind": kind, "reason": reason, "text": text[:500]}
    with open(FLAGGED_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    log.warning(f"[{where}] {kind} ({reason}): {text[:80]!r}")


def check_input_fast(question):
    """Nivelul 1, inainte de retrieval: doar lista de cuvinte, fara model."""
    word = keyword_check(question)
    if word:
        return {"verdict": "UNSAFE", "reason": f'blocked word "{word}"'}
    return {"verdict": "OK", "reason": "no blocked words"}


def check_input(question, top_score, use_llm=True):
    """Nivelurile 2 si 3, dupa retrieval. top_score = scorul celei mai bune bucati gasite."""
    label = classify(question) if use_llm else "SKIPPED"
    if label == "UNSAFE":
        return {"verdict": "UNSAFE", "label": label, "score": top_score, "reason": "LLM classifier: UNSAFE"}
    if top_score < OFF_TOPIC_THRESHOLD:
        return {"verdict": "OFF_TOPIC", "label": label, "score": top_score,
                "reason": f"nothing relevant in the books (score {top_score:.3f} < {OFF_TOPIC_THRESHOLD:.3f})"}
    if label == "OFF_TOPIC" and top_score < SURE_ON_TOPIC:
        return {"verdict": "OFF_TOPIC", "label": label, "score": top_score,
                "reason": f"LLM classifier: OFF_TOPIC (score {top_score:.3f})"}
    return {"verdict": "OK", "label": label, "score": top_score, "reason": "question about ML"}


def check_output(answer, use_llm=True):
    """Verifica si raspunsul generat, ca modelul sa nu poata scoate continut nepotrivit.
    Aici ma intereseaza doar UNSAFE: un raspuns la o intrebare de ML nu are cum sa fie off-topic."""
    word = keyword_check(answer)
    if word:
        return {"verdict": "UNSAFE", "reason": f'blocked word "{word}" in the answer'}
    if use_llm and classify(answer) == "UNSAFE":
        return {"verdict": "UNSAFE", "reason": "LLM classifier: answer is UNSAFE"}
    return {"verdict": "OK", "reason": "answer is safe"}