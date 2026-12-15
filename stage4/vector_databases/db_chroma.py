"""
ChromaDB - the simplest real vector database (you used it in lessons 01-05).
+ pip install and go, saves to a folder, metadata filters, update/delete
- Single machine; for very large scale people move to Qdrant/Milvus/pgvector
Install:  pip install chromadb
Run:      python stage4/vector_databases/db_chroma.py
"""
import chromadb

from common_vdb import STORAGE, Hit, run_demo


class ChromaDB:
    name = "ChromaDB (embedded, saves to folder)"

    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(STORAGE / "chroma"))
        if "compare" in [c.name for c in self.client.list_collections()]:
            self.client.delete_collection("compare")
        self.col = self.client.create_collection(
            "compare", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)

    def index(self, records):
        self.col.add(
            ids=[str(r["id"]) for r in records],
            embeddings=[r["vector"] for r in records],
            documents=[r["text"] for r in records],
            metadatas=[{"source": r["source"]} for r in records],
        )

    def search(self, vector, k=3):
        res = self.col.query(query_embeddings=[vector], n_results=k)
        return [Hit(1 - d, doc, meta["source"])
                for doc, meta, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


if __name__ == "__main__":
    run_demo(ChromaDB())
