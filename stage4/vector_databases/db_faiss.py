"""
FAISS (Facebook AI Similarity Search) - a vector SEARCH LIBRARY, not a full database.
+ Extremely fast, runs in RAM, used inside many other systems
- Stores ONLY vectors: you keep the text/metadata yourself (here: a Python list)
- No filters, no update-by-id out of the box; you save/load the index file manually
Install:  pip install faiss-cpu
Run:      python stage4/vector_databases/db_faiss.py
"""
import json

import faiss
import numpy as np

from common_vdb import DIM, STORAGE, Hit, run_demo


class FaissDB:
    name = "FAISS (in-memory library)"

    def __init__(self):
        # IndexFlatIP = exact search by Inner Product.
        # Inner product of NORMALISED vectors == cosine similarity.
        self.index_ = faiss.IndexFlatIP(DIM)
        self.docs = []            # FAISS only knows row numbers -> we keep the text here

    def index(self, records):
        vectors = np.array([r["vector"] for r in records], dtype="float32")
        faiss.normalize_L2(vectors)          # make every vector length 1
        self.index_.add(vectors)
        self.docs = [{"text": r["text"], "source": r["source"]} for r in records]

        # Persisting is manual: save the index + our own docs list
        faiss.write_index(self.index_, str(STORAGE / "faiss.index"))
        (STORAGE / "faiss_docs.json").write_text(json.dumps(self.docs))

    def search(self, vector, k=3):
        q = np.array([vector], dtype="float32")
        faiss.normalize_L2(q)
        scores, rows = self.index_.search(q, k)       # top-k row numbers + scores
        return [Hit(float(s), self.docs[r]["text"], self.docs[r]["source"])
                for s, r in zip(scores[0], rows[0]) if r != -1]


if __name__ == "__main__":
    run_demo(FaissDB())
