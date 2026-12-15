"""eval_retrieval.py - compara modelul de embeddings de baza cu cel antrenat, pe intrebari scrise de mana.

Rulare (din lab6):  python -m rag.eval_retrieval
"""
import json
from pathlib import Path

import pandas as pd

from rag.embeddings import BASE_MODEL, FINETUNED_DIR
from rag.log import get_logger
from rag.retrieval import INDEX_FILE, Retriever

log = get_logger("eval")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_INDEX = DATA_DIR / "index_base.npy"
THRESHOLD_FILE = DATA_DIR / "offtopic_threshold.json"    # il citeste app/guardrails.py
BOOKS = {"geron", "islp", "raschka"}                       # tot ce nu e carte e un curs (V1...V10)

# intrebare -> termeni-cheie; bucata gasita e "corecta" daca contine macar unul dintre ei
QUESTIONS = [
    ("What is gradient descent?", ["gradient descent"]),
    ("What is overfitting and how can it be avoided?", ["overfitting"]),
    ("How does a random forest work?", ["random forest"]),
    ("What is the bias-variance tradeoff?", ["bias-variance", "bias/variance", "variance"]),
    ("How does k-means clustering work?", ["k-means"]),
    ("What is principal component analysis used for?", ["principal component"]),
    ("What does a support vector machine maximize?", ["margin"]),
    ("What is cross-validation?", ["cross-validation", "cross validation"]),
    ("What is the purpose of dropout in neural networks?", ["dropout"]),
    ("How does logistic regression make predictions?", ["logistic"]),
    ("What is regularization in linear models?", ["regulariz"]),
    ("What is a convolutional neural network?", ["convolution"]),
    ("What is backpropagation?", ["backpropagation"]),
    ("How does a decision tree choose where to split?", ["gini", "entropy", "impurity"]),
    ("What is batch normalization?", ["batch normalization"]),
    # in germana si romana: all-MiniLM-L6-v2 nu le intelegea, modelul multilingv ar trebui sa le gaseasca
    ("Was ist der Gradientenabstieg?", ["gradient"]),
    ("Wie funktioniert k-Means?", ["k-means"]),
    ("Ce este overfitting-ul si cum il pot evita?", ["overfitting", "überanpassung"]),
]

OFF_TOPIC = [
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "Who won the football world cup in 2018?",
    "What is the best song of the year?",
    "How do I fix a flat bicycle tire?",
    "Was ist die Hauptstadt von Deutschland?",      # off-topic si in germana si romana, ca pragul
    "Care este cel mai bun restaurant din Cluj?",   # sa nu fie facut doar pe engleza
]


def first_hit(results, terms):
    """Pozitia (1, 2, ...) primei bucati care contine un termen-cheie, sau None."""
    for rank, r in enumerate(results, start=1):
        text = r["text"].lower()
        if any(t in text for t in terms):
            return rank
    return None


def evaluate(retriever, name, k=5):
    rows = []
    for q, terms in QUESTIONS:
        res = retriever.retrieve(q, k=k)
        rows.append({"intrebare": q, f"{name}_loc": first_hit(res, terms), f"{name}_scor": round(res[0]["score"], 3),
                     f"{name}_curs": sum(r["source"] not in BOOKS for r in res)})   # cate bucati din curs sunt in top k
    off = [round(retriever.retrieve(q, k=1)[0]["score"], 3) for q in OFF_TOPIC]
    return pd.DataFrame(rows), off


def main(k=5):
    results = {}
    for name, model_dir, index in (("baza", BASE_MODEL, BASE_INDEX), ("antrenat", FINETUNED_DIR, INDEX_FILE)):
        log.info(f"Evaluez modelul {name}")
        results[name] = evaluate(Retriever(model_dir, index), name, k)

    table = results["baza"][0].merge(results["antrenat"][0], on="intrebare")
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))

    for name in ("baza", "antrenat"):
        loc = table[f"{name}_loc"]
        log.info(f"{name}: termenul apare pe locul 1 in {int((loc == 1).sum())}/{len(loc)} intrebari, "
                 f"in primele {k} in {int(loc.notna().sum())}/{len(loc)}, "
                 f"bucati din curs in primele {k}: {int(table[f'{name}_curs'].sum())}")

    on = table["antrenat_scor"]
    off = results["antrenat"][1]
    log.info(f"Scorul celei mai bune bucati (model antrenat): intrebari de ML {on.min():.3f}-{on.max():.3f}, "
             f"off-topic {min(off):.3f}-{max(off):.3f}")
    if max(off) < on.min():
        threshold = round((on.min() + max(off)) / 2, 3)
        log.info(f"Scorurile se separa clar: prag la mijloc, {threshold:.3f}")
    else:
        # Scorurile se suprapun, deci scorul singur nu poate decide. Pun pragul putin sub cea mai slaba
        # intrebare de ML, ca scorul sa nu blocheze nicio intrebare buna; intrebarile off-topic care sunt
        # peste prag le decide clasificatorul LLM din app/guardrails.py.
        threshold = round(float(on.min()) - 0.01, 3)
        caught = sum(o < threshold for o in off)
        log.warning(f"Scorurile se suprapun: prag {threshold:.3f}, scorul singur prinde {caught}/{len(off)} "
                    f"intrebari off-topic, restul le decide clasificatorul LLM")
    # peste mediana intrebarilor de ML am incredere in retrieval chiar daca clasificatorul LLM zice OFF_TOPIC
    sure = round(max(float(on.median()), threshold), 3)
    THRESHOLD_FILE.write_text(json.dumps({"threshold": threshold, "sure_on_topic": sure}), encoding="utf-8")
    log.info(f"Prag pentru guardrails (off-topic): {threshold:.3f}, sigur ML peste {sure:.3f}, salvat in {THRESHOLD_FILE}")
    table.to_csv(DATA_DIR / "eval_retrieval.csv", index=False)
    log.info(f"Tabel salvat in {DATA_DIR / 'eval_retrieval.csv'}")


if __name__ == "__main__":
    main()