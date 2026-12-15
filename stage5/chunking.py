"""
Reusable PDF loading + chunking functions (used by lessons 02, 03 and 04).
"""
import hashlib
from pathlib import Path

from pypdf import PdfReader


def load_pdf_pages(path: Path) -> list[dict]:
    """[{page: 1, text: '...'}, ...] - one entry per page that has text."""
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = " ".join((page.extract_text() or "").split())   # tidy whitespace
        if text:
            pages.append({"page": number, "text": text})
    return pages


def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into chunks of ~chunk_size characters.
    - overlap: the end of one chunk is repeated at the start of the next,
      so a sentence cut at a boundary still appears whole in one of them.
    - We try to cut at the end of a sentence ('. ') instead of mid-word."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            sentence_end = text.rfind(". ", start + chunk_size // 2, end)
            if sentence_end != -1:
                end = sentence_end + 1               # keep the full stop
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
        next_space = text.find(" ", start, end)      # don't start in the middle of a word
        if next_space != -1:
            start = next_space + 1
    return [c for c in chunks if c]


def chunk_pdf(path: Path, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """PDF -> list of chunks with metadata {id, text, source, page, chunk}."""
    records = []
    for page in load_pdf_pages(path):
        for i, chunk in enumerate(split_text(page["text"], chunk_size, overlap)):
            records.append({
                "id": f"{path.name}::p{page['page']}::c{i}",
                "text": chunk,
                "source": path.name,
                "page": page["page"],
                "chunk": i,
            })
    return records


def file_hash(path: Path) -> str:
    """Fingerprint of the file's bytes - changes whenever the PDF changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
