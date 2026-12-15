"""
Shared code for the vector-database comparison.

Every database file implements the SAME two methods:
    index(records)        -> store chunks + vectors
    search(vector, k)     -> list of Hit(similarity, text, source)
so you can see that only the storage layer changes - the RAG logic stays the same.

Embeddings are CACHED in storage/embeddings_cache.json, so all databases reuse the
same vectors and we only call the Gemini embedding API once per text.
"""
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    sys.exit("No GEMINI_API_KEY found in D:\\RAG System\\.env")

gemini = genai.Client()
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
EMBED_MODEL = "gemini-embedding-001"
DIM = 768

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"            # the same .txt files as lesson 05
STORAGE = HERE / "storage"                 # local databases save their files here
STORAGE.mkdir(exist_ok=True)
CACHE_FILE = STORAGE / "embeddings_cache.json"

QUESTIONS = [
    "Can I use my personal laptop for work?",
    "How much is the hotel limit in Mumbai?",
    "How much paternity leave do fathers get?",
]


@dataclass
class Hit:
    similarity: float   # 1.0 = identical meaning
    text: str
    source: str


# ---------------- embeddings (with a cache) ----------------
_cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    missing = [t for t in texts if f"{task_type}|{t}" not in _cache]
    if missing:
        result = gemini.models.embed_content(
            model=EMBED_MODEL,
            contents=missing,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM),
        )
        for text, e in zip(missing, result.embeddings):
            _cache[f"{task_type}|{text}"] = e.values
        CACHE_FILE.write_text(json.dumps(_cache))
    return [_cache[f"{task_type}|{t}"] for t in texts]


def embed_query(question: str) -> list[float]:
    return embed([question], task_type="RETRIEVAL_QUERY")[0]


# ---------------- data ----------------
def load_records() -> list[dict]:
    """Every paragraph of every .txt file -> {id, text, source, vector}."""
    records = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        paragraphs = [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip()]
        for p in paragraphs:
            records.append({"id": len(records), "text": p, "source": path.name})
    vectors = embed([r["text"] for r in records])
    for r, v in zip(records, vectors):
        r["vector"] = v
    return records


# ---------------- RAG answer (same for every DB) ----------------
SYSTEM = (
    "Answer using ONLY the <context>. Cite the source file in square brackets after each fact. "
    "If the answer is not in the context, say: \"I don't know based on the provided documents.\""
)


BACKUP_MODEL = "gemini-3.5-flash"   # used if the main model is overloaded (503)


def rag_answer(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{h.source}]\n{h.text}" for h in hits)
    for model in (CHAT_MODEL, BACKUP_MODEL):
        try:
            response = gemini.models.generate_content(
                model=model,
                contents=f"<context>\n{context}\n</context>\n\nQuestion: {question}",
                config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=8000),
            )
            return response.text or "[no answer]"
        except errors.ServerError as e:      # 503 = model busy -> try the backup
            print(f"   ({model} unavailable: {e.code}, trying backup...)")
    return "[all models busy - try again in a minute]"


# ---------------- demo runner used by every db_*.py file ----------------
def run_demo(db, with_llm_answer: bool = True):
    print(f"===== {db.name} =====")
    records = load_records()

    start = time.perf_counter()
    db.index(records)
    print(f"Indexed {len(records)} chunks in {(time.perf_counter() - start) * 1000:.1f} ms")

    for q in QUESTIONS:
        q_vec = embed_query(q)
        start = time.perf_counter()
        hits = db.search(q_vec, k=3)
        ms = (time.perf_counter() - start) * 1000
        print(f"\nQ: {q}   (search took {ms:.2f} ms)")
        for h in hits:
            print(f"   {h.similarity:.3f}  [{h.source}] {h.text[:65]}...")

    if with_llm_answer:
        q = QUESTIONS[0]
        print(f"\nRAG answer for: {q}")
        print("  ", rag_answer(q, db.search(embed_query(q), k=3)))

    if hasattr(db, "close"):
        db.close()
