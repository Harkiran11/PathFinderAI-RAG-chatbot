import re
from pathlib import Path

from pypdf import PdfReader

from .store import LocalVectorStore

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"])")
SENTENCE_END = re.compile(r"[.!?]$")


def sentences(text: str) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    parts = SENTENCE_SPLIT.split(cleaned)
    merged = []
    for part in parts:
        if merged and not SENTENCE_END.search(merged[-1]) and len(merged[-1]) < 160:
            merged[-1] += " " + part
        else:
            merged.append(part)
    return merged


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    parts = sentences(text)
    if not parts:
        return []
    chunks = []
    current = ""
    overlap_tail = ""
    for part in parts:
        candidate = (current + " " + part).strip()
        if current and len(candidate) > chunk_size:
            chunks.append(current)
            tail_words = current.split()
            tail = ""
            for word in reversed(tail_words):
                if len(tail) + len(word) + 1 > overlap:
                    break
                tail = word + (" " + tail if tail else "")
            overlap_tail = tail.strip()
            current = (overlap_tail + " " + part).strip()
        else:
            current = candidate
    if current:
        chunks.append(current)
    capped = []
    for chunk in chunks:
        while len(chunk) > chunk_size:
            cut = chunk.rfind(" ", 0, chunk_size)
            if cut <= 0:
                cut = chunk_size
            capped.append(chunk[:cut].strip())
            chunk = chunk[cut:].strip()
        if chunk:
            capped.append(chunk)
    return capped


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def ingest_path(data_dir: str, store_path: str) -> dict[str, int]:
    store = LocalVectorStore(store_path)
    store.load()
    root = Path(data_dir)
    files = [
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    ]
    total_chunks = 0
    for path in files:
        if path.suffix.lower() == ".pdf":
            text = read_pdf(path)
        else:
            text = read_text_file(path)
        chunks = split_text(text)
        total_chunks += store.add_texts(chunks, source=str(path), metadata={"name": path.name})
    store.save()
    return {"files": len(files), "chunks": total_chunks}
