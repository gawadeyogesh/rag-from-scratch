"""
Run the SAME data and the SAME questions through every vector database,
and compare indexing time, search time and the top result.
Run:  python stage4/vector_databases/compare_all.py
(Server databases are skipped automatically if Docker isn't running.)
"""
import time

from common_vdb import QUESTIONS, embed_query, load_records

records = load_records()
query_vectors = {q: embed_query(q) for q in QUESTIONS}


def make_databases():
    """Each entry: (label, factory). Imports happen inside so one failure doesn't stop the rest."""
    def faiss():
        from db_faiss import FaissDB; return FaissDB()
    def chroma():
        from db_chroma import ChromaDB; return ChromaDB()
    def qdrant_local():
        from db_qdrant import QdrantDB; return QdrantDB(server=False)
    def lance():
        from db_lancedb import LanceDB; return LanceDB()
    def sqlite_vec():
        from db_sqlite_vec import SqliteVecDB; return SqliteVecDB()
    def pgvector():
        from db_pgvector import PgVectorDB; return PgVectorDB()
    def qdrant_server():
        from db_qdrant import QdrantDB; return QdrantDB(server=True)
    return [faiss, chroma, qdrant_local, lance, sqlite_vec, pgvector, qdrant_server]


results = []
for factory in make_databases():
    try:
        db = factory()
        t0 = time.perf_counter()
        db.index(records)
        index_ms = (time.perf_counter() - t0) * 1000

        search_times, top_sources = [], []
        for q in QUESTIONS:
            t0 = time.perf_counter()
            hits = db.search(query_vectors[q], k=3)
            search_times.append((time.perf_counter() - t0) * 1000)
            top_sources.append(f"{hits[0].source.split('_')[0]}:{hits[0].similarity:.3f}")
        results.append((db.name, f"{index_ms:8.1f}", f"{sum(search_times) / len(search_times):7.2f}", "  ".join(top_sources)))
    except Exception as e:
        results.append((factory.__name__, "   -    ", "   -   ", f"SKIPPED: {type(e).__name__}: {str(e)[:60]}"))

print(f"\n{len(records)} chunks, {len(QUESTIONS)} questions, same vectors for every database\n")
print(f"{'Database':44} {'index ms':>8}  {'search ms':>9}   top hit per question (file:similarity)")
print("-" * 125)
for name, idx, srch, tops in results:
    print(f"{name:44} {idx}  {srch}     {tops}")
print("""
Things to notice:
  - Every database returns the SAME top documents with the SAME similarity:
    they all compute cosine similarity on the same vectors. The database choice is about
    scale, features (filters, SQL, updates), and operations - not answer quality.
  - Server databases (pgvector, Qdrant server) are slower here because every call
    travels over the network - but they can be shared by many apps and users.
  - Times are tiny because we only have 15 chunks. The differences matter at millions.""")
