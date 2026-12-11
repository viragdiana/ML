"""chunking.py - imparte textul cartilor in bucati (chunks) cu suprapunere."""
import json
from pathlib import Path

from rag.log import get_logger

log = get_logger("chunking")
CHUNKS_FILE = Path(__file__).resolve().parent.parent / "data" / "chunks.json"

CHUNK_WORDS = 150     # ~200 de tokeni: sub limita de 256 a modelului all-MiniLM-L6-v2
OVERLAP_WORDS = 30    # cuvinte comune intre doua bucati consecutive


def chunk_pages(pages, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """pages = lista de la load_sources() -> lista de bucati {"id", "source", "page", "text"}.
    Fiecare carte e tratata ca un text continuu, deci o bucata poate trece de la o pagina la alta;
    "page" este pagina pe care incepe bucata."""
    step = size - overlap
    chunks = []
    for source in dict.fromkeys(p["source"] for p in pages):        # cartile, in ordine
        words, word_page = [], []
        for p in pages:
            if p["source"] == source:
                w = p["text"].split()
                words += w
                word_page += [p["page"]] * len(w)
        for start in range(0, len(words), step):
            piece = words[start:start + size]
            if len(piece) < overlap:                                 # coada prea mica, deja inclusa in bucata dinainte
                break
            chunks.append({"id": len(chunks), "source": source,
                           "page": word_page[start], "text": " ".join(piece)})
        log.info(f"{source}: {len(words)} cuvinte -> {sum(c['source'] == source for c in chunks)} bucati")
    log.info(f"Total: {len(chunks)} bucati de {size} cuvinte, suprapunere {overlap}")
    return chunks


def save_chunks(chunks, path=CHUNKS_FILE):
    path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    log.info(f"Am salvat {len(chunks)} bucati in {path}")


def load_chunks(path=CHUNKS_FILE):
    chunks = json.loads(path.read_text(encoding="utf-8"))
    log.info(f"Am incarcat {len(chunks)} bucati din {path}")
    return chunks