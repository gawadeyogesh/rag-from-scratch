"""
SQLite + sqlite-vec - vector search inside the SQLite file you already know.
+ One single .db file, normal SQL, zero servers - great for small apps, mobile, desktop
+ Text and vectors live in the same database -> JOIN them with SQL
- Brute-force search: fine up to ~100k vectors, not for very large datasets
Install:  pip install sqlite-vec
Run:      python stage4/vector_databases/db_sqlite_vec.py
"""
import sqlite3

import sqlite_vec

from common_vdb import DIM, STORAGE, Hit, run_demo


class SqliteVecDB:
    name = "SQLite + sqlite-vec (single .db file)"

    def __init__(self):
        path = STORAGE / "sqlite_vec.db"
        path.unlink(missing_ok=True)                 # fresh file each run
        self.db = sqlite3.connect(path)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)                     # adds vector functions to SQLite
        self.db.enable_load_extension(False)

        # Normal table for the text...
        self.db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, text TEXT, source TEXT)")
        # ...and a vec0 virtual table for the vectors (same id = rowid)
        self.db.execute(f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{DIM}] distance_metric=cosine)")

    def index(self, records):
        self.db.executemany("INSERT INTO chunks VALUES (?, ?, ?)",
                            [(r["id"], r["text"], r["source"]) for r in records])
        self.db.executemany("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                            [(r["id"], sqlite_vec.serialize_float32(r["vector"])) for r in records])
        self.db.commit()

    def search(self, vector, k=3):
        rows = self.db.execute(
            """
            SELECT chunks.text, chunks.source, v.distance
            FROM (SELECT rowid, distance FROM vec_chunks
                  WHERE embedding MATCH ? AND k = ?) AS v
            JOIN chunks ON chunks.id = v.rowid
            ORDER BY v.distance
            """,
            (sqlite_vec.serialize_float32(vector), k),
        ).fetchall()
        return [Hit(1 - dist, text, source) for text, source, dist in rows]


if __name__ == "__main__":
    run_demo(SqliteVecDB())
