"""
Shared setup for all Stage 2 lessons (Google Gemini).
Every lesson does:   from common import client, MODEL, types, text_of
"""
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # loads GEMINI_API_KEY from D:\RAG System\.env (if present)

if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    print("No Gemini API key found.")
    print("Create the file  D:\\RAG System\\.env  containing one line:")
    print("    GEMINI_API_KEY=your-key-here")
    print("Get a free key at https://aistudio.google.com/apikey")
    sys.exit(1)

# The client reads GEMINI_API_KEY from the environment automatically.
client = genai.Client()

# Which Gemini model to use. Flash models are fast, cheap and have a free tier.
# To use a different one, add  GEMINI_MODEL=<name>  to .env
# (run 00_list_models.py to see the names your key can use).
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")


def text_of(response) -> str:
    """The answer text. (response.text is None if the answer was blocked.)"""
    return response.text or "[no text returned]"


def finish_reason(response) -> str:
    """Why the model stopped: STOP (finished), MAX_TOKENS (cut off), SAFETY (blocked)..."""
    if not response.candidates:
        return "NO_CANDIDATES (prompt blocked)"
    return str(response.candidates[0].finish_reason)
