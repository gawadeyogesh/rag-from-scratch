"""
Build (or check) the vector index for the knowledge base - an offline step, separate from serving.

Real systems split RAG into two jobs:
  1. INGESTION (this script) - read documents, chunk, embed, save the index. Runs when documents change.
  2. SERVING   (app/main.py) - load the saved index and answer questions. Runs all the time.

The server also builds the index itself if it is missing, but running this first means the
server starts instantly and you see any embedding errors here rather than in production.

    python stage10\\ingest.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from app.config import Settings, setup_logging    # noqa: E402
from app.rag import RagEngine                     # noqa: E402

setup_logging("WARNING")
settings = Settings()
engine = RagEngine(settings)          # loads the index if it is up to date, otherwise builds it
meta = json.loads((settings.index_dir / "meta.json").read_text())
print(f"Index ready: {meta['chunks']} chunks, {engine.vectors.shape[1]} dimensions, "
      f"model {meta['model']}, built {meta['built']}")
print(f"Saved in {settings.index_dir}")
