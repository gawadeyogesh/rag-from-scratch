"""
Stage 1 - Lesson 3: Keeping API keys safe with a .env file.
NEVER hard-code keys in your .py files.
Run:  python stage1/03_env_secrets.py
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads D:\RAG System\.env into environment variables

key = os.getenv("ANTHROPIC_API_KEY")
if key and not key.startswith("your-"):
    print("API key loaded. Starts with:", key[:8] + "...")
else:
    print("No real API key yet - that's fine for Stage 1.")
    print("Later: put it in .env as  ANTHROPIC_API_KEY=sk-ant-...")
