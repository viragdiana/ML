"""build.py - construieste de la zero tot ce trebuie pentru retrieval.

Rulare (din lab6):  python -m rag.build
Inainte: PDF-urile cartilor in data/sources/ (raschka.pdf, geron.pdf, islp.pdf).
Durata pe procesor: ~40 de minute (din care fine-tuning-ul ~30).
"""
import time

from rag.chunking import chunk_pages, save_chunks
from rag.embeddings import finetune
from rag.eval_retrieval import BASE_INDEX
from rag.log import get_logger
from rag.retrieval import build_index, retrieve
from rag.sources import load_sources

log = get_logger("build")


def main():
    t0 = time.time()
    log.info("Pasul 1/4: citesc PDF-urile")
    pages = load_sources()

    log.info("Pasul 2/4: impart textul in bucati")
    chunks = chunk_pages(pages)
    save_chunks(chunks)
    BASE_INDEX.unlink(missing_ok=True)        # indexul vechi al modelului de baza nu mai corespunde bucatilor noi

    log.info("Pasul 3/4: fine-tuning pentru modelul de embeddings (dureaza cel mai mult)")
    finetune(chunks)

    log.info("Pasul 4/4: construiesc indexul cu modelul antrenat")
    build_index()

    log.info(f"Gata in {(time.time() - t0) / 60:.0f} minute. Test rapid:")
    retrieve("What is gradient descent?")


if __name__ == "__main__":
    main()