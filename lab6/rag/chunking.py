"""chunking.py - imparte textul cartilor in bucati (chunks) cu suprapunere, dupa numarul de TOKENI."""
import json
from pathlib import Path

from transformers import AutoTokenizer

from rag.log import get_logger

log = get_logger("chunking")
CHUNKS_FILE = Path(__file__).resolve().parent.parent / "data" / "chunks.json"

# acelasi tokenizer ca modelul de embeddings (rag/embeddings.py). Am trecut la modelul multilingv
# pentru ca slide-urile cursului sunt in germana, iar all-MiniLM-L6-v2 intelege practic doar engleza.
TOKENIZER = "intfloat/multilingual-e5-small"
MAX_TOKENS = 230        # modelul vede pana la 512 tokeni, dar pastrez bucati mici ca sa incapa 5 in promptul LLM-ului
OVERLAP_TOKENS = 40     # cat se suprapun doua bucati consecutive (~25-30 de cuvinte)
MAX_WORD_TOKENS = 40    # "cuvintele" mai lungi sunt gunoi din PDF (URL-uri, cod lipit) si le sarim


def chunk_pages(pages, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS, tokenizer=TOKENIZER):
    """pages = lista de la load_sources() -> lista de bucati {"id", "source", "page", "text"}.
    Bucatile se taie la granita dintre cuvinte, dar marimea lor se masoara in tokeni,
    ca sa nu depaseasca limita modelului de embeddings. Fiecare carte e tratata ca text continuu;
    "page" este pagina pe care incepe bucata."""
    tok = AutoTokenizer.from_pretrained(tokenizer)
    chunks = []
    for source in dict.fromkeys(p["source"] for p in pages):          # cartile, in ordine
        words, word_page = [], []
        for p in pages:
            if p["source"] == source:
                w = p["text"].split()
                words += w
                word_page += [p["page"]] * len(w)
        lens = [len(ids) for ids in tok(words, add_special_tokens=False)["input_ids"]]
        keep = [i for i, n in enumerate(lens) if n <= MAX_WORD_TOKENS]
        if len(keep) < len(words):
            log.info(f"{source}: sar peste {len(words) - len(keep)} 'cuvinte' foarte lungi")
        words = [words[i] for i in keep]
        word_page = [word_page[i] for i in keep]
        lens = [lens[i] for i in keep]

        n_before = len(chunks)
        start = 0
        while start < len(words):
            end, total = start, 0
            while end < len(words) and total + lens[end] <= max_tokens:   # adaug cuvinte cat incap
                total += lens[end]
                end += 1
            chunks.append({"id": len(chunks), "source": source, "page": word_page[start],
                           "text": " ".join(words[start:end]), "tokens": total})
            if end >= len(words):
                break
            back, tot = end, 0                                             # bucata urmatoare incepe cu
            while back > start + 1 and tot + lens[back - 1] <= overlap:    # ultimii ~overlap tokeni din asta
                back -= 1
                tot += lens[back]
            start = back
        made = chunks[n_before:]
        log.info(f"{source}: {len(words)} cuvinte -> {len(made)} bucati, "
                 f"in medie {sum(c['tokens'] for c in made) // max(len(made), 1)} tokeni")
    log.info(f"Total: {len(chunks)} bucati de maxim {max_tokens} tokeni, suprapunere ~{overlap} tokeni")
    return chunks


def save_chunks(chunks, path=CHUNKS_FILE):
    path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    log.info(f"Am salvat {len(chunks)} bucati in {path}")


def load_chunks(path=CHUNKS_FILE):
    chunks = json.loads(path.read_text(encoding="utf-8"))
    log.info(f"Am incarcat {len(chunks)} bucati din {path}")
    return chunks