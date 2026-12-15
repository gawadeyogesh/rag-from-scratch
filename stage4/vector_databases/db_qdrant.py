"""
Qdrant - a production vector database (written in Rust).
+ Same Python code works in 3 modes - only the client line changes:
      QdrantClient(":memory:")                 -> RAM only, for tests
      QdrantClient(path="storage/qdrant")      -> local files, no server  (default here)
      QdrantClient(url="http://localhost:6333") -> real server in Docker / Qdrant Cloud
+ Rich payload (metadata) filters, scales to billions of vectors
Install:  pip install qdrant-client
Run:      python stage4/vector_databases/db_qdrant.py            (local files)
          python stage4/vector_databases/db_qdrant.py --server   (Docker server)
"""
import sys

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from common_vdb import DIM, STORAGE, Hit, run_demo

COLLECTION = "company_docs"


class QdrantDB:
    def __init__(self, server: bool = False):
        if server:
            self.name = "Qdrant (server in Docker, localhost:6333)"
            self.client = QdrantClient(url="http://localhost:6333")
        else:
            self.name = "Qdrant (local mode, saves to folder)"
            self.client = QdrantClient(path=str(STORAGE / "qdrant"))

        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))

    def index(self, records):
        # A Qdrant "point" = id + vector + payload (payload = metadata, any JSON)
        self.client.upsert(COLLECTION, points=[
            PointStruct(id=r["id"], vector=r["vector"], payload={"text": r["text"], "source": r["source"]})
            for r in records
        ])

    def search(self, vector, k=3):
        points = self.client.query_points(COLLECTION, query=vector, limit=k).points
        # With COSINE distance, Qdrant's score IS the cosine similarity
        return [Hit(p.score, p.payload["text"], p.payload["source"]) for p in points]

    def close(self):
        self.client.close()     # releases the lock on the local folder


if __name__ == "__main__":
    run_demo(QdrantDB(server="--server" in sys.argv))
