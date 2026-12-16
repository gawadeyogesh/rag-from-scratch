"""
Shared setup for Stage 5: Gemini (chat + embeddings) and ChromaDB.
"""
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    sys.exit("No GEMINI_API_KEY found in D:\\RAG System\\.env")

gemini = genai.Client()
# Backups are used if a model is busy (503) or its free-tier daily quota is used up (429).
CHAT_MODELS = [os.getenv("GEMINI_MODEL", "gemini-3.6-flash"), "gemini-3.5-flash", "gemini-3.1-flash-lite"]
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
EMBED_BATCH = 50          # texts per embedding API call

HERE = Path(__file__).parent
PDF_DIR = HERE / "pdfs"
DB_PATH = HERE / "chroma_db"

chroma = chromadb.PersistentClient(path=str(DB_PATH))


def get_collection():
    return chroma.get_or_create_collection(
        name="pdf_docs",
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Embeds in batches - a big PDF can have hundreds of chunks."""
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        result = gemini.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed([text], task_type="RETRIEVAL_QUERY")[0]


def generate(prompt, system: str, stream: bool = False):
    """Calls Gemini, falling back to the backup model if the main one is busy (503).
    stream=True returns an iterator of text pieces."""
    config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=8000)
    last_error = None
    for model in CHAT_MODELS:
        try:
            if not stream:
                return gemini.models.generate_content(model=model, contents=prompt, config=config).text or ""
            chunks = gemini.models.generate_content_stream(model=model, contents=prompt, config=config)
            first = next(chunks)                     # errors appear on the first chunk
            return _stream_text(first, chunks)
        except errors.APIError as e:
            if e.code not in (429, 503):
                raise
            last_error = e                           # busy or out of quota -> next model
    raise last_error


def _stream_text(first, rest):
    if first.text:
        yield first.text
    for chunk in rest:
        if chunk.text:
            yield chunk.text
