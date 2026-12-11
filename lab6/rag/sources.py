"""sources.py - citeste PDF-urile din data/sources/ cu PyPDF2, pagina cu pagina."""
import re
from pathlib import Path

from PyPDF2 import PdfReader

from rag.log import get_logger

log = get_logger("sources")
SOURCES_DIR = Path(__file__).resolve().parent.parent / "data" / "sources"   # lab6/data/sources/


def clean_text(text):
    """Curata textul scos din PDF."""
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "ignore")   # repara literele matematice (𝑥, 𝜃) rupte in doua
    text = re.sub(r"(\w)[-\u2010\u00ad]\s*\n\s*(\w)", r"\1\2", text)   # "learn-\ning" -> "learning" (si cratimele tipografice)
    text = re.sub(r"\s+", " ", text)               # randuri noi, tab-uri, spatii multiple -> un singur spatiu
    return text.strip()

def read_pdf(path, min_words=20):
    """Citeste un PDF -> lista de pagini {"source", "page", "text"}.
    Sare peste paginile aproape goale (coperti, pagini albe, figuri fara text)."""
    path = Path(path)
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = clean_text(page.extract_text() or "")
        if len(text.split()) >= min_words:
            pages.append({"source": path.stem, "page": i + 1, "text": text})
    log.info(f"{path.name}: {len(reader.pages)} pagini, {len(pages)} cu text")
    return pages


def load_sources(folder=SOURCES_DIR):
    """Citeste toate PDF-urile din folder."""
    files = sorted(Path(folder).glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"Nu am gasit niciun PDF in {folder}")
    log.info(f"Citesc {len(files)} PDF-uri din {folder}")
    pages = []
    for f in files:
        pages += read_pdf(f)
    log.info(f"Total: {len(pages)} pagini cu text")
    return pages