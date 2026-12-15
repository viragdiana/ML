"""retrieval.py - indexul de embeddings al bucatilor si functia retrieve().

Folosire (Stefi, Diana):
    from rag.retrieval import retrieve
    chunks = retrieve("What is gradient descent?", k=5)
    # -> lista de {"id", "source", "page", "text", "score"}, de la cea mai potrivita
"""
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import load_chunks
from rag.embeddings import FINETUNED_DIR, PASSAGE_PREFIX, QUERY_PREFIX
from rag.log import get_logger

log = get_logger("retrieval")
INDEX_FILE = Path(__file__).resolve().parent.parent / "data" / "index.npy"


def build_index(model_dir=FINETUNED_DIR, path=INDEX_FILE):
    """Calculeaza o singura data embeddings pentru toate bucatile si le salveaza."""
    chunks = load_chunks()
    model = SentenceTransformer(str(model_dir))
    log.info(f"Calculez embeddings pentru {len(chunks)} bucati cu modelul din {model_dir}")
    emb = model.encode([PASSAGE_PREFIX + c["text"] for c in chunks], batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True)
    np.save(path, emb.astype(np.float32))
    log.info(f"Index salvat in {path}: {emb.shape[0]} vectori de {emb.shape[1]} numere")


class Retriever:
    def __init__(self, model_dir=FINETUNED_DIR, index_path=INDEX_FILE):
        log.info(f"Incarc modelul de embeddings din {model_dir}")
        self.model = SentenceTransformer(str(model_dir))
        self.chunks = load_chunks()
        if not Path(index_path).exists():
            log.info("Nu exista index, il construiesc acum")
            build_index(model_dir, index_path)
        self.emb = np.load(index_path)
        if len(self.emb) != len(self.chunks):
            raise ValueError("Indexul nu corespunde bucatilor: ruleaza din nou build_index()")
        log.info(f"Index incarcat: {len(self.chunks)} bucati")

    def retrieve(self, question, k=5):
        """Cele mai potrivite k bucati pentru intrebare (similaritate cosinus)."""
        q = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        scores = self.emb @ q                     # vectorii sunt normalizati, deci produsul scalar = cosinus
        top = np.argsort(-scores)[:k]
        results = [{**self.chunks[i], "score": float(scores[i])} for i in top]
        log.info(f'Retrieval "{question[:60]}" -> ' +
                 ", ".join(f'{r["source"]} p.{r["page"]} ({r["score"]:.2f})' for r in results))
        return results


_retriever = None


def retrieve(question, k=5):
    """Functia folosita de restul proiectului. Modelul si indexul se incarca o singura data."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever.retrieve(question, k)