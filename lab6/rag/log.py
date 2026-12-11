"""log.py - logging comun pentru tot proiectul RAG.

Folosire in orice fisier:
    from rag.log import get_logger
    log = get_logger("chunking")
    log.info("Am facut 1200 de bucati")
"""
import logging
import sys
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"   # lab6/logs/
FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-16s | %(message)s"


def _setup():
    """Configureaza o singura data loggerul principal "rag": afiseaza in consola si scrie in fisier."""
    root = logging.getLogger("rag")
    if root.handlers:                      # deja configurat, nu mai adaugam inca o data
        return root
    root.setLevel(logging.INFO)
    fmt = logging.Formatter(FORMAT, datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    LOG_DIR.mkdir(exist_ok=True)
    file = logging.FileHandler(LOG_DIR / "rag.log", encoding="utf-8")
    file.setFormatter(fmt)
    root.addHandler(file)
    return root


def get_logger(name):
    """Logger pentru o parte a proiectului, de ex. get_logger("retrieval") -> "rag.retrieval"."""
    _setup()
    return logging.getLogger(f"rag.{name}")