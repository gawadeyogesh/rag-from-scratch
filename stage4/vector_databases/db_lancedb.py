"""
LanceDB - an embedded vector database built on the Lance columnar file format.
+ No server (like SQLite, but for vectors), very fast on disk, handles huge datasets
+ Works like a table/DataFrame: each row = vector + any columns you like
+ Can also store data on S3 / cloud storage
Install:  pip install lancedb
Run:      python stage4/vector_databases/db_lancedb.py
"""
import lancedb

from common_vdb import STORAGE, Hit, run_demo


class LanceDB:
    name = "LanceDB (embedded, columnar files)"

    def __init__(self):
        self.db = lancedb.connect(str(STORAGE / "lancedb"))
        self.table = None

    def index(self, records):
        rows = [{"vector": r["vector"], "text": r["text"], "source": r["source"]} for r in records]
        # mode="overwrite" -> recreate the table on every run
        self.table = self.db.create_table("company_docs", data=rows, mode="overwrite")

    def search(self, vector, k=3):
        rows = self.table.search(vector).distance_type("cosine").limit(k).to_list()
        # LanceDB returns cosine DISTANCE in "_distance" -> similarity = 1 - distance
        return [Hit(1 - r["_distance"], r["text"], r["source"]) for r in rows]


if __name__ == "__main__":
    run_demo(LanceDB())
