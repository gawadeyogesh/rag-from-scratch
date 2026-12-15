"""
Shared setup for Stage 4: Gemini embeddings + a ChromaDB client that saves to disk.
"""
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    sys.exit("No GEMINI_API_KEY found in D:\\RAG System\\.env")

gemini = genai.Client()
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

HERE = Path(__file__).parent
DB_PATH = HERE / "chroma_db"     # the database is just a folder on disk
DATA_DIR = HERE / "data"

# PersistentClient = data is SAVED to DB_PATH and survives restarts.
# (chromadb.EphemeralClient() would keep everything in RAM only.)
chroma = chromadb.PersistentClient(path=str(DB_PATH))


def get_collection(name: str):
    """A COLLECTION is like a table: it holds ids, texts, vectors and metadata.
    - space 'cosine'          -> rank by cosine (same maths as Stage 3)
    - embedding_function None -> WE give Chroma the vectors (from Gemini)
    """
    return chroma.get_or_create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Gemini embeddings as plain Python lists (the format Chroma wants)."""
    result = gemini.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
    )
    return [e.values for e in result.embeddings]


def embed_query(question: str) -> list[float]:
    return embed([question], task_type="RETRIEVAL_QUERY")[0]


def similarity(distance: float) -> float:
    """Chroma returns cosine DISTANCE (0 = identical). similarity = 1 - distance."""
    return 1 - distance
