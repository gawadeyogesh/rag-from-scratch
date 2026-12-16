"""
Shared setup for Stage 6: Gemini embeddings (cached on disk), cosine search, a test set.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    sys.exit("No GEMINI_API_KEY found in D:\\RAG System\\.env")

gemini = genai.Client()
# Free tier: each model has its OWN daily request limit (e.g. 20/day), so we try the next
# model when one is busy (503) or out of quota (429).
CHAT_MODELS = [os.getenv("GEMINI_MODEL", "gemini-3.6-flash"), "gemini-3.5-flash", "gemini-3.1-flash-lite"]
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

HERE = Path(__file__).parent
HANDBOOK = (HERE / "data" / "handbook.md").read_text(encoding="utf-8")
CACHE_FILE = HERE / "embeddings_cache.json"      # avoids re-embedding the same text
_cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}


def _embed_batch_with_retry(batch: list[str], task_type: str):
    """Free tier = 100 embedded texts per minute. On a 429 'quota exceeded' error,
    wait for the time Google suggests, then try again."""
    while True:
        try:
            return gemini.models.embed_content(
                model=EMBED_MODEL, contents=batch,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM))
        except errors.ClientError as e:
            if e.code != 429:
                raise
            wait = 60
            match = re.search(r"retry in ([\d.]+)s", str(e))
            if match:
                wait = float(match.group(1)) + 2
            print(f"   [free-tier limit reached - waiting {wait:.0f}s, then continuing...]", flush=True)
            time.sleep(wait)


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    missing = list(dict.fromkeys(t for t in texts if f"{task_type}|{t}" not in _cache))
    for start in range(0, len(missing), 50):               # batches of 50
        batch = missing[start:start + 50]
        result = _embed_batch_with_retry(batch, task_type)
        for text, e in zip(batch, result.embeddings):
            _cache[f"{task_type}|{text}"] = e.values
        CACHE_FILE.write_text(json.dumps(_cache))           # save progress after every batch
    return np.array([_cache[f"{task_type}|{t}"] for t in texts])


def top_k(query: str, chunk_texts: list[str], chunk_vectors: np.ndarray, k: int = 3) -> list[tuple[float, int]]:
    """Cosine search -> [(similarity, chunk_index), ...] best first."""
    q = embed([query], task_type="RETRIEVAL_QUERY")[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), int(i)) for i in best]


def generate(prompt: str, system: str = "", **config) -> types.GenerateContentResponse:
    """Gemini call that falls back to the next model if one is busy (503) or out of quota (429)."""
    cfg = types.GenerateContentConfig(system_instruction=system or None, max_output_tokens=8000, **config)
    last_error = None
    for model in CHAT_MODELS:
        try:
            return gemini.models.generate_content(model=model, contents=prompt, config=cfg)
        except errors.APIError as e:
            if e.code not in (429, 503):
                raise
            print(f"   [{model}: {'quota used up' if e.code == 429 else 'busy'} - trying next model]", flush=True)
            last_error = e
    raise last_error


# A small TEST SET: question + a phrase that MUST be in a retrieved chunk for it to count as found.
# Several answers look alike on purpose ("2 weeks", "within ... days") - so context matters!
TEST_SET = [
    ("How much leave do fathers get when a baby is born?",           "Fathers receive 2 weeks"),
    ("How far ahead must I book a flight to Singapore?",              "international trips at least 2 weeks"),
    ("How early do I need to apply for a 10-day vacation?",           "at least 2 weeks in advance. Your manager"),
    ("Until when can I use my carried-forward leave days?",           "used before 31 March"),
    ("What happens if my manager ignores my leave request?",          "approved automatically"),
    ("Can I add my mother and father to the medical insurance?",      "Parents can be added"),
    ("How am I compensated for working extra hours?",                 "one day off for every 8 hours"),
    ("By when must I report a stolen phone?",                         "within 24 hours"),
    ("How long until I receive my final settlement after resigning?", "within 45 days"),
    ("What is the deadline to submit travel expenses?",               "claimed within 30 days"),
]
