"""
Shared setup for Stage 7 (advanced retrieval):
  - the IT helpdesk knowledge base, cut into one chunk per section
  - VECTOR search  (Gemini embeddings, cached on disk - plus a small free LOCAL model to compare)
  - KEYWORD search (BM25, written from scratch below)
  - HYBRID search  (both lists merged with Reciprocal Rank Fusion)
  - RE-RANKING     (a small cross-encoder model that runs on your PC, free)
  - generate()     (Gemini, falls back to the next model on 429 / 503)
"""
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    sys.exit("No GEMINI_API_KEY found in D:\\RAG System\\.env")

gemini = genai.Client()
CHAT_MODELS = [os.getenv("GEMINI_MODEL", "gemini-3.6-flash"), "gemini-3.5-flash", "gemini-3.1-flash-lite"]
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

HERE = Path(__file__).parent
KB_TEXT = (HERE / "data" / "it_helpdesk.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- chunks
def load_chunks() -> list[dict]:
    """One chunk per '###' article, with a 'Section > Title' header (Stage 6's best strategy)."""
    chunks, section, title, lines = [], "", "", []

    def flush():
        body = " ".join(l.strip() for l in lines if l.strip())
        if title and body:
            chunks.append({"id": len(chunks), "section": section, "title": title,
                           "text": f"[{section} > {title}]\n{body}"})

    for line in KB_TEXT.splitlines():
        if line.startswith("### "):
            flush(); title, lines = line[4:].strip(), []
        elif line.startswith("## "):
            flush(); section, title, lines = line[3:].strip(), "", []
        elif not line.startswith("# "):
            lines.append(line)
    flush()
    return chunks


CHUNKS = load_chunks()
TEXTS = [c["text"] for c in CHUNKS]


# ---------------------------------------------------------------- embeddings (cached)
CACHE_FILE = HERE / "embeddings_cache.json"
_cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    missing = list(dict.fromkeys(t for t in texts if f"{task_type}|{t}" not in _cache))
    for start in range(0, len(missing), 50):
        batch = missing[start:start + 50]
        while True:
            try:
                result = gemini.models.embed_content(
                    model=EMBED_MODEL, contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM))
                break
            except errors.ClientError as e:          # free tier: 100 texts / minute
                if e.code != 429:
                    raise
                m = re.search(r"retry in ([\d.]+)s", str(e))
                wait = float(m.group(1)) + 2 if m else 60
                print(f"   [embedding limit reached - waiting {wait:.0f}s]", flush=True)
                time.sleep(wait)
        for text, e in zip(batch, result.embeddings):
            _cache[f"{task_type}|{text}"] = e.values
        CACHE_FILE.write_text(json.dumps(_cache))
    return np.array([_cache[f"{task_type}|{t}"] for t in texts])


_doc_vectors = None


def doc_vectors() -> np.ndarray:
    global _doc_vectors
    if _doc_vectors is None:
        v = embed(TEXTS)
        _doc_vectors = v / np.linalg.norm(v, axis=1, keepdims=True)
    return _doc_vectors


def vector_search(query: str, k: int = 10, as_document: bool = False) -> list[tuple[int, float]]:
    """Meaning-based search with Gemini -> [(chunk_id, cosine similarity), ...] best first.
    as_document=True embeds the text as a DOCUMENT (used by HyDE in lesson 4)."""
    q = embed([query], "RETRIEVAL_DOCUMENT" if as_document else "RETRIEVAL_QUERY")[0]
    scores = doc_vectors() @ (q / np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in best]


# A SMALL FREE LOCAL embedding model (all-MiniLM-L6-v2, 384 numbers, ~80 MB, runs on your CPU).
# It ships with ChromaDB. Many real projects use models like this to save cost - and they are
# much weaker than Gemini at exact codes, which is where keyword search earns its place.
_local_ef, _local_vectors = None, None


def local_vector_search(query: str, k: int = 10) -> list[tuple[int, float]]:
    global _local_ef, _local_vectors
    if _local_ef is None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        _local_ef = DefaultEmbeddingFunction()
        v = np.array(_local_ef(TEXTS))
        _local_vectors = v / np.linalg.norm(v, axis=1, keepdims=True)
    q = np.array(_local_ef([query]))[0]
    scores = _local_vectors @ (q / np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in best]


# ---------------------------------------------------------------- BM25 keyword search
STOPWORDS = set("""a an the and or but if is are was were be been am i me my we our you your it its
this that these those to of in on at for with from by as what which who how when where why do does
did can could should would will shall may might must have has had not no so than then there their
they them he she his her get got any some all about into up out just""".split())


def tokenize(text: str) -> list[str]:
    """Lower-case words. A code like 'VPN-812' is kept whole AND split into its parts
    ('vpn-812', 'vpn', '812'), so both 'VPN-812' and 'error 812' can match it."""
    tokens = []
    for t in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower()):
        tokens.append(t)
        if "-" in t:
            tokens.extend(t.split("-"))
    return [t for t in tokens if t not in STOPWORDS]


class BM25:
    """The classic keyword-ranking formula used by search engines (Elasticsearch, Lucene, ...).
    A chunk scores high when it contains the query words often (tf), the words are RARE across
    all chunks (idf), and the chunk is not overly long (length normalisation b)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.tf = [Counter(d) for d in self.docs]
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        n = len(self.docs)
        df = Counter(word for d in self.docs for word in set(d))
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for word in tokenize(query):
            if word not in self.idf:
                continue                                   # word never appears -> no score
            for i, tf in enumerate(self.tf):
                f = tf[word]
                if f:
                    norm = 1 - self.b + self.b * len(self.docs[i]) / self.avg_len
                    out[i] += self.idf[word] * f * (self.k1 + 1) / (f + self.k1 * norm)
        return out


bm25 = BM25(TEXTS)


def bm25_search(query: str, k: int = 10) -> list[tuple[int, float]]:
    s = bm25.scores(query)
    best = [i for i in np.argsort(s)[::-1] if s[i] > 0][:k]   # 0 = no word in common
    return [(int(i), float(s[i])) for i in best]


# ---------------------------------------------------------------- hybrid = RRF fusion
def rrf(result_lists: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: each list gives a chunk 1/(k + rank) points.
    Only RANKS are used, so it does not matter that BM25 scores (0..20) and
    cosine scores (0..1) are on completely different scales."""
    points: dict[int, float] = {}
    for results in result_lists:
        for rank, (cid, _score) in enumerate(results, start=1):
            points[cid] = points.get(cid, 0.0) + 1 / (k + rank)
    return sorted(points.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(query: str, k: int = 10, embedder: str = "gemini") -> list[tuple[int, float]]:
    """Vector + BM25 merged with RRF. embedder = 'gemini' or 'local' (the small MiniLM model)."""
    vec = vector_search(query, k=20) if embedder == "gemini" else local_vector_search(query, k=20)
    return rrf([vec, bm25_search(query, k=20)])[:k]


# ---------------------------------------------------------------- re-ranking (local, free)
_ranker = None


def rerank(query: str, candidates: list[int], k: int = 3) -> list[tuple[int, float]]:
    """A cross-encoder reads the question and each chunk TOGETHER and scores how well the
    chunk answers it (0..1). Slower than embeddings, so we only use it on the top ~10."""
    global _ranker
    if _ranker is None:
        from flashrank import Ranker
        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(HERE / "models"),
                         log_level="WARNING")
    from flashrank import RerankRequest
    passages = [{"id": cid, "text": TEXTS[cid]} for cid in candidates]
    ranked = _ranker.rerank(RerankRequest(query=query, passages=passages))
    return [(int(r["id"]), float(r["score"])) for r in ranked[:k]]


# ---------------------------------------------------------------- Gemini text generation
_out_of_quota: set[str] = set()     # models that returned 429 - skipped for the rest of the run


def generate(prompt: str, system: str = "", **config) -> types.GenerateContentResponse:
    """Gemini call that falls back to the next model if one is busy (503) or out of quota (429)."""
    cfg = types.GenerateContentConfig(system_instruction=system or None, max_output_tokens=8000, **config)
    last_error = None
    for model in CHAT_MODELS:
        if model in _out_of_quota:
            continue
        try:
            return gemini.models.generate_content(model=model, contents=prompt, config=cfg)
        except errors.APIError as e:
            if e.code not in (429, 503):
                raise
            if e.code == 429:
                _out_of_quota.add(model)
            print(f"   [{model}: {'daily quota used up' if e.code == 429 else 'busy'} - using next model]", flush=True)
            last_error = e
    raise last_error or RuntimeError("All Gemini models are out of quota for today - try again tomorrow.")


# ---------------------------------------------------------------- evaluation helpers
# (question, phrase that must be in the right chunk, question type)
# "keyword" questions hinge on an exact code or number; "meaning" questions use
# different words from the article (no keyword overlap on purpose).
TEST_SET = [
    ("PRN-202",                                            "jammed in tray 2",                  "keyword"),
    ("PRN-201",                                            "jammed in tray 1",                  "keyword"),
    ("printer showing 205 again",                          "rear output door",                  "keyword"),
    ("VPN-812",                                            "certificate on your laptop",        "keyword"),
    ("0x00000709",                                         "default printer",                   "keyword"),
    ("What does error VPN-691 mean?",                      "username or password was rejected", "keyword"),
    ("ME21N",                                              "create a purchase order",           "keyword"),
    ("What is extension 2200 for?",                        "toner is empty",                    "keyword"),
    ("My notebook dies after two hours unplugged",         "BIOS version 1.8",                  "meaning"),
    ("I can't remember my login secret",                   "registered phone number",           "meaning"),
    ("The computer burns my legs",                         "very hot",                          "meaning"),
    ("Someone pretending to be my bank messaged me",       "Report Phish",                      "meaning"),
    ("The parcel I ordered arrived, what do I enter in the system?", "goods receipt",           "meaning"),
    ("Can I use a memory stick?",                          "USB storage drives are blocked",    "meaning"),
    ("Why can't I see a program I need on my PC?",         "cannot install",                    "meaning"),
    ("The pages coming out look pale and stripy",          "drum unit",                         "meaning"),
]


def metrics(ranks: list[int | None]) -> tuple[float, float, float]:
    """Hit@1, Hit@3, MRR for a list of ranks (None = not found)."""
    n = len(ranks)
    return (sum(r == 1 for r in ranks) / n,
            sum(1 for r in ranks if r and r <= 3) / n,
            sum(1 / r for r in ranks if r) / n)


def rank_of(answer_phrase: str, results: list[tuple[int, float]]) -> int | None:
    """1-based position of the correct chunk in a result list (None = not found)."""
    for pos, (cid, _s) in enumerate(results, start=1):
        if answer_phrase.lower() in TEXTS[cid].lower():
            return pos
    return None


def short(cid: int) -> str:
    return CHUNKS[cid]["title"]
