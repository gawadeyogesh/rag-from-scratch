"""
PostgreSQL + pgvector - vectors inside the world's most popular open-source SQL database.
+ If your app already uses Postgres, you need NO extra database
+ Full SQL: JOINs, WHERE filters, transactions, backups - all the normal Postgres tools
+ HNSW index for fast approximate search on millions of rows
- Needs a running Postgres server (here: Docker)
Install:  pip install "psycopg[binary]" pgvector
Start DB: docker compose -f stage4/vector_databases/docker-compose.yml up -d
Run:      python stage4/vector_databases/db_pgvector.py
"""
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from common_vdb import DIM, Hit, run_demo

DSN = "postgresql://rag:rag@localhost:5432/rag"   # user:password@host:port/database (local Docker only)


class PgVectorDB:
    name = "PostgreSQL + pgvector (server in Docker)"

    def __init__(self):
        self.conn = psycopg.connect(DSN, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)                   # lets us pass numpy arrays as vectors
        self.conn.execute("DROP TABLE IF EXISTS chunks")
        self.conn.execute(f"""
            CREATE TABLE chunks (
                id        INTEGER PRIMARY KEY,
                text      TEXT NOT NULL,
                source    TEXT NOT NULL,
                embedding VECTOR({DIM})
            )""")
        # HNSW index = fast approximate nearest-neighbour search using cosine distance
        self.conn.execute("CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops)")

    def index(self, records):
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, text, source, embedding) VALUES (%s, %s, %s, %s)",
                [(r["id"], r["text"], r["source"], np.array(r["vector"])) for r in records],
            )

    def search(self, vector, k=3):
        # <=> is pgvector's COSINE DISTANCE operator  (<-> = L2 distance, <#> = inner product)
        rows = self.conn.execute(
            "SELECT text, source, embedding <=> %s AS distance FROM chunks ORDER BY distance LIMIT %s",
            (np.array(vector), k),
        ).fetchall()
        return [Hit(1 - dist, text, source) for text, source, dist in rows]


if __name__ == "__main__":
    run_demo(PgVectorDB())
