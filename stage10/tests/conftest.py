import sys
from pathlib import Path

# make "import app" work when pytest is started from D:\RAG System or from stage10
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
