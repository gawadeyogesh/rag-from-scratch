"""
Shared setup for Stage 3 lessons: Gemini client + an embed() helper.
"""
import os
import sys

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    sys.exit("No GEMINI_API_KEY found in D:\\RAG System\\.env")

client = genai.Client()

CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768   # vector length. Options: 768, 1536, 3072 (bigger = a bit more accurate, more storage)


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Turn a list of texts into a 2-D numpy array: one row (vector) per text.

    task_type tells Gemini what the vectors are for:
      RETRIEVAL_DOCUMENT -> the texts you STORE (your chunks)
      RETRIEVAL_QUERY    -> the user's QUESTION
      SEMANTIC_SIMILARITY -> comparing two texts directly
    """
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,                      # one API call for the whole list
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
    )
    return np.array([e.values for e in result.embeddings])


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1.0 = same meaning, ~0 = unrelated. (Explained in lesson 02.)"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
