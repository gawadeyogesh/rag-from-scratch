"""
Six chunking strategies. Each returns a list of dicts: {"text": ..., "metadata": {...}}
  1. fixed_size        - every N characters (the naive way)
  2. recursive         - split on paragraphs, then lines, then sentences, then words
  3. sentences         - group N whole sentences, with sentence overlap
  4. markdown_sections - one chunk per heading section (structure-aware)
  5. contextual        - markdown sections + "Document > Section > Subsection" header in the text
  6. semantic          - split where the MEANING changes (uses embeddings)
"""
import re

import numpy as np


# ---------- 1. Fixed size ----------
def fixed_size(text: str, size: int = 300, overlap: int = 50) -> list[dict]:
    """Cuts blindly every `size` characters - can cut words and sentences in half."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append({"text": text[start:start + size], "metadata": {"strategy": "fixed"}})
        start += size - overlap
    return chunks


# ---------- 2. Recursive ----------
SEPARATORS = ["\n\n", "\n", ". ", " "]


def _recursive_split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size or not separators:
        return [text]
    sep, rest = separators[0], separators[1:]
    pieces, current = [], ""
    for part in text.split(sep):
        if len(part) > size:                          # one part alone is too big:
            if current:                               #   finish what we have, then
                pieces.append(current)                #   split that part with the
                current = ""                          #   next, smaller separator
            pieces.extend(_recursive_split(part, size, rest))
            continue
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= size:
            current = candidate                       # keep packing parts together
        else:
            pieces.append(current)
            current = part
    if current:
        pieces.append(current)
    return pieces


def recursive(text: str, size: int = 400) -> list[dict]:
    """Tries the BIGGEST natural boundary first (paragraph), and only falls back to smaller
    ones (line, sentence, word) when a piece is still too long. (This is how LangChain's
    RecursiveCharacterTextSplitter works.)"""
    return [{"text": p.strip(), "metadata": {"strategy": "recursive"}}
            for p in _recursive_split(text, size, SEPARATORS) if p.strip()]


# ---------- 3. Sentence groups ----------
def split_sentences(text: str) -> list[str]:
    text = re.sub(r"^#+ .*$", "", text, flags=re.MULTILINE)          # drop heading lines
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [s for s in sentences if len(s) > 3]


def sentences(text: str, per_chunk: int = 3, overlap: int = 1) -> list[dict]:
    """Never cuts a sentence. Each chunk = `per_chunk` sentences, sharing `overlap` with the next."""
    sents = split_sentences(text)
    step = per_chunk - overlap
    return [{"text": " ".join(sents[i:i + per_chunk]), "metadata": {"strategy": "sentences"}}
            for i in range(0, max(len(sents) - overlap, 1), step)]


# ---------- 4 & 5. Markdown / structure aware ----------
def markdown_sections(text: str, add_context_header: bool = False) -> list[dict]:
    """One chunk per lowest-level heading. Keeps the heading path as METADATA:
       {"doc": ..., "section": "1. Leave", "subsection": "1.4 Parental leave"}
    add_context_header=True also writes that path INTO the chunk text, so the
    embedding knows what the chunk is about ("2 weeks" of WHAT?)."""
    doc_title, section, subsection = "", "", ""
    chunks, buffer = [], []

    def flush():
        body = " ".join(" ".join(buffer).split())
        if body:
            meta = {"strategy": "contextual" if add_context_header else "markdown",
                    "doc": doc_title, "section": section, "subsection": subsection}
            header = " > ".join(x for x in (doc_title, section, subsection) if x)
            chunks.append({"text": f"[{header}]\n{body}" if add_context_header else body, "metadata": meta})
        buffer.clear()

    for line in text.splitlines():
        if line.startswith("# "):
            flush(); doc_title = line[2:].strip()
        elif line.startswith("## "):
            flush(); section, subsection = line[3:].strip(), ""
        elif line.startswith("### "):
            flush(); subsection = line[4:].strip()
        else:
            buffer.append(line)
    flush()
    return chunks


def contextual(text: str) -> list[dict]:
    return markdown_sections(text, add_context_header=True)


# ---------- 6. Semantic ----------
def semantic(text: str, embed_fn, percentile: float = 80) -> list[dict]:
    """Embed every sentence, then measure the DISTANCE between neighbours.
    Where the distance jumps (topic change) -> start a new chunk.
    percentile=80 -> the biggest 20% of jumps become chunk boundaries."""
    sents = split_sentences(text)
    vecs = embed_fn(sents)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    distances = 1 - np.sum(vecs[:-1] * vecs[1:], axis=1)        # distance sentence i -> i+1
    threshold = np.percentile(distances, percentile)

    chunks, current = [], [sents[0]]
    for i, dist in enumerate(distances):
        if dist > threshold:
            chunks.append(current)
            current = []
        current.append(sents[i + 1])
    chunks.append(current)
    return [{"text": " ".join(c), "metadata": {"strategy": "semantic"}} for c in chunks]
