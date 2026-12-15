"""retrieval.py - indexul de embeddings al bucatilor, retrieve() si search() cu reranker.

Folosire (Stefi, Diana):
    from rag.retrieval import retrieve, search
    chunks = retrieve("What is gradient descent?", k=5)
    # -> lista de {"id", "source", "page", "text", "score"}, de la cea mai potrivita (doar embeddings)
    chunks, best = search(["Ce este gradient descent?", "What is gradient descent?"], k=5)
    # -> aceleasi bucati plus "rerank" si "course", ordonate de reranker; best = cel mai bun scor din embeddings
"""
import os
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import load_chunks
from rag.embeddings import FINETUNED_DIR, PASSAGE_PREFIX, QUERY_PREFIX
from rag.log import get_logger

log = get_logger("retrieval")
INDEX_FILE = Path(__file__).resolve().parent.parent / "data" / "index.npy"

# reranker = cross-encoder: primeste perechea (intrebare, bucata) si da un scor de relevanta intre 0 si 1.
# Embeddings-urile fine-tuned se uita mai mult la limba decat la subiect: la o intrebare in engleza
# slide-urile din curs (in germana) ieseau pe locul 24-384, la una in germana ieseau pe locul 1 chiar daca
# erau despre altceva. Rerankerul citeste perechea, deci limba nu mai conteaza asa mult.
RERANKER = os.environ.get("RAG_RERANKER", "BAAI/bge-reranker-v2-m3")
USE_RERANK = os.environ.get("RAG_RERANK", "1") != "0"     # RAG_RERANK=0 -> doar embeddings, pentru comparatie
BOOKS = {"geron", "islp", "raschka"}                       # tot ce nu e carte e un curs (V1...V10)
CANDIDATES = 20       # cate bucati iau din embeddings pentru fiecare formulare a intrebarii
MIN_COURSE = 0.5      # de la scorul asta in sus un slide din curs e relevant (sub el erau slide-uri fara legatura)
MAX_COURSE = 2        # cate locuri din top k pot fi rezervate pentru curs
MIN_RERANK = 0.1      # daca nicio bucata nu trece de asta, rerankerul n-a inteles intrebarea si pastrez embeddings
# Batch mic si texte scurte: cu generatorul si Judge-ul incarcate placa de 12 GB e aproape plina, iar cu batch 64
# rerankerul trecea in memoria partajata (RAM) si un retrieval dura ~45 s in loc de ~1 s.
# Bucatile au maxim 230 de tokeni, deci 384 ajunge pentru intrebare + bucata.
RERANK_BATCH = 16
RERANK_MAX_LENGTH = 384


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
        self.course = np.array([c["source"] not in BOOKS for c in self.chunks])
        self.course_idx = [int(i) for i in np.where(self.course)[0]]
        self.reranker = None
        log.info(f"Index incarcat: {len(self.chunks)} bucati, din care {len(self.course_idx)} din cursuri")

    def retrieve(self, question, k=5):
        """Cele mai potrivite k bucati pentru intrebare (similaritate cosinus)."""
        q = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        scores = self.emb @ q                     # vectorii sunt normalizati, deci produsul scalar = cosinus
        top = np.argsort(-scores)[:k]
        results = [{**self.chunks[i], "score": float(scores[i])} for i in top]
        log.info(f'Retrieval "{question[:60]}" -> ' +
                 ", ".join(f'{r["source"]} p.{r["page"]} ({r["score"]:.2f})' for r in results))
        return results

    def load_reranker(self):
        if self.reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            log.info(f"Incarc rerankerul {RERANKER} ({dtype})")
            # use_kernels=False din acelasi motiv ca la LLM-uri: kernel-urile de pe Hugging Face cer triton
            self.reranker = CrossEncoder(RERANKER, max_length=RERANK_MAX_LENGTH,
                                         model_kwargs={"dtype": dtype, "use_kernels": False})
        return self.reranker

    def search(self, queries, k=5):
        """Retrieval in doi pasi pentru una sau mai multe formulari ale aceleiasi intrebari
        (originala si traducerea in engleza). Intoarce (bucati, cel mai bun scor din embeddings).

        1. embeddings: primele CANDIDATES bucati pentru fiecare formulare, plus toate slide-urile din curs
           (sunt doar cateva sute, iar embeddings le gasesc prost cand limba difera);
        2. rerankerul noteaza fiecare bucata cu fiecare formulare si pastreaza scorul cel mai mare;
        3. top k dupa reranker, cu pana la MAX_COURSE locuri rezervate pentru slide-uri cu scor >= MIN_COURSE.
        Cel mai bun scor din embeddings ramane cel de dinainte, pentru pragul off-topic din guardrails."""
        # fara dubluri: daca traducerea e aceeasi intrebare (doar alte litere mari), o caut o singura data
        queries = list({q.strip().lower(): q for q in reversed(queries) if q and q.strip()}.values())[::-1]
        q = self.model.encode([QUERY_PREFIX + x for x in queries], normalize_embeddings=True)
        sims = self.emb @ q.T                     # (bucati, formulari)
        emb_scores = sims.max(axis=1)
        best = float(emb_scores.max())

        rr_of = {}
        if USE_RERANK:
            cand = {int(i) for j in range(sims.shape[1]) for i in np.argsort(-sims[:, j])[:CANDIDATES]}
            cand = sorted(cand | set(self.course_idx))
            pairs = [(x, self.chunks[i]["text"]) for x in queries for i in cand]
            t0 = time.time()
            rr = self.load_reranker().predict(pairs, batch_size=RERANK_BATCH)
            log.info(f"Reranker: {len(pairs)} perechi in {time.time() - t0:.1f} s")
            rr = np.asarray(rr, dtype=np.float32).reshape(len(queries), len(cand)).max(axis=0)
            rr_of = dict(zip(cand, rr.tolist()))

        if not rr_of or max(rr_of.values()) < MIN_RERANK:
            if rr_of:
                log.warning(f"Rerankerul nu gaseste nimic relevant (maxim {max(rr_of.values()):.2f}), "
                            f"pastrez ordinea din embeddings")
            top = [int(i) for i in np.argsort(-emb_scores)[:k]]
        else:
            ranked = sorted(rr_of, key=lambda i: -rr_of[i])
            top = ranked[:k]
            extra = [i for i in ranked[k:] if self.course[i] and rr_of[i] >= MIN_COURSE]
            # un slide relevant ia locul celei mai slabe bucati din carti
            while extra and sum(self.course[i] for i in top) < min(MAX_COURSE, k // 2):
                drop = max(j for j, i in enumerate(top) if not self.course[i])
                top[drop] = extra.pop(0)
            top.sort(key=lambda i: -rr_of[i])

        results = [{**self.chunks[i], "score": float(emb_scores[i]), "rerank": rr_of.get(i),
                    "course": bool(self.course[i])} for i in top]
        n_course = sum(r["course"] for r in results)
        log.info(f'Search {queries} -> ' + ", ".join(
            f'{r["source"]} p.{r["page"]} ({r["score"]:.2f}' + (f', rerank {r["rerank"]:.2f})' if r["rerank"] is not None else ")")
            for r in results) + f" | {n_course} din curs, cel mai bun scor embeddings {best:.3f}")
        return results, best


_retriever = None


def get_retriever():
    """Modelul si indexul se incarca o singura data."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def retrieve(question, k=5):
    """Functia folosita de restul proiectului: doar embeddings, ca inainte."""
    return get_retriever().retrieve(question, k)


def search(queries, k=5):
    """Embeddings + reranker, cu locuri pentru slide-urile din curs. Vezi Retriever.search."""
    return get_retriever().search(queries, k)