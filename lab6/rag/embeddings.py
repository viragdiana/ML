"""embeddings.py - fine-tuning pentru modelul de embeddings pe bucatile din carti si cursuri.

Modelul de baza e multilingual-e5-small (in loc de all-MiniLM-L6-v2), pentru ca slide-urile cursului
sunt in germana si all-MiniLM-L6-v2 nu le gasea: cel mai bun slide avea scoruri de 0.08-0.35.
Modelele e5 cer un prefix: "query: " in fata intrebarii si "passage: " in fata fiecarei bucati.
"""
import random
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import MultipleNegativesRankingLoss

from rag.log import get_logger

log = get_logger("embeddings")
BASE_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "        # cum a fost antrenat e5; fara prefixe scorurile ies mai proaste
PASSAGE_PREFIX = "passage: "
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FINETUNED_DIR = MODELS_DIR / "e5-finetuned"      # nume nou, ca sa nu se amestece cu vechiul minilm-finetuned


def make_pairs(chunks, span_words=(12, 30), seed=42):
    """Perechi (fragment scurt, bucata lui) facute din text, fara etichete de mana.
    Fragmentul joaca rolul unei intrebari; modelul invata sa gaseasca bucata din care vine."""
    rnd = random.Random(seed)
    pairs = []
    for c in chunks:
        words = c["text"].split()
        n = rnd.randint(*span_words)
        if len(words) < n + 20:                    # bucata prea scurta (de ex. finalul unei carti)
            continue
        start = rnd.randrange(0, len(words) - n)
        pairs.append({"anchor": QUERY_PREFIX + " ".join(words[start:start + n]),
                      "positive": PASSAGE_PREFIX + c["text"], "id": c["id"]})
    return pairs


def split_pairs(pairs, val_fraction=0.1, seed=42):
    """90% perechi pentru antrenare, 10% tinute deoparte pentru evaluare."""
    rnd = random.Random(seed)
    pairs = pairs[:]
    rnd.shuffle(pairs)
    n_val = int(len(pairs) * val_fraction)
    return pairs[n_val:], pairs[:n_val]


def make_evaluator(val_pairs, chunks, name="val"):
    """Pentru fiecare fragment din validare, cauta bucata corecta printre TOATE bucatile."""
    queries = {str(i): p["anchor"] for i, p in enumerate(val_pairs)}
    corpus = {str(c["id"]): PASSAGE_PREFIX + c["text"] for c in chunks}
    relevant = {str(i): {str(p["id"])} for i, p in enumerate(val_pairs)}
    return InformationRetrievalEvaluator(queries, corpus, relevant, name=name,
                                         accuracy_at_k=[1, 5, 10], precision_recall_at_k=[5],
                                         mrr_at_k=[10], ndcg_at_k=[10], map_at_k=[10],
                                         show_progress_bar=False)


def summary(scores):
    """Pastreaza doar cifrele importante din rezultatul evaluatorului."""
    keep = {"accuracy@1": "val_cosine_accuracy@1", "accuracy@5": "val_cosine_accuracy@5",
            "accuracy@10": "val_cosine_accuracy@10", "MRR@10": "val_cosine_mrr@10"}
    return {k: round(scores[v], 3) for k, v in keep.items()}


def finetune(chunks, base=BASE_MODEL, out_dir=FINETUNED_DIR, epochs=1, batch_size=32, lr=2e-5):
    """Antreneaza modelul de embeddings pe bucati si il salveaza local, in models/e5-finetuned."""
    pairs = make_pairs(chunks)
    train_pairs, val_pairs = split_pairs(pairs)
    log.info(f"{len(train_pairs)} perechi de antrenare, {len(val_pairs)} de validare")

    log.info(f"Incarc modelul de baza {base} (prima data se descarca de pe Hugging Face)")
    model = SentenceTransformer(base)
    evaluator = make_evaluator(val_pairs, chunks)
    before = summary(evaluator(model))
    log.info(f"Inainte de fine-tuning: {before}")

    train_ds = Dataset.from_list([{"anchor": p["anchor"], "positive": p["positive"]} for p in train_pairs])
    loss = MultipleNegativesRankingLoss(model)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(MODELS_DIR / "checkpoints"), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, learning_rate=lr, warmup_steps=0.1,
        save_strategy="no", logging_steps=20, report_to="none", seed=42)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, loss=loss)
    log.info("Pornesc fine-tuning-ul")
    trainer.train()

    after = summary(evaluator(model))
    log.info(f"Dupa fine-tuning: {after}")
    model.save(str(out_dir))
    log.info(f"Model salvat in {out_dir}")
    return model, before, after