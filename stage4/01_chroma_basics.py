"""
Stage 4 - Lesson 1: ChromaDB basics - add, count, get, query.
A vector database stores (id, text, vector, metadata) and finds the
nearest vectors FAST, without comparing against every row one by one.
Run:  python stage4/01_chroma_basics.py
"""
from common import chroma, get_collection, embed, embed_query, similarity

# Start fresh every run so the output is always the same.
if "basics" in [c.name for c in chroma.list_collections()]:
    chroma.delete_collection("basics")
collection = get_collection("basics")

documents = [
    "Full-time employees receive 24 paid leave days per calendar year.",
    "Salaries are credited on the last working day of every month.",
    "Employees can work from home up to 2 days per week.",
    "Health insurance covers the employee, spouse and up to two children.",
    "The office cafeteria serves free lunch from 12:30 to 2 PM.",
]

# ---------- ADD ----------
# Every record needs a UNIQUE id. Vectors come from Gemini.
collection.add(
    ids=[f"doc{i}" for i in range(len(documents))],
    documents=documents,
    embeddings=embed(documents),
)
print("Records in collection:", collection.count())

# ---------- GET by id (no search, just fetch) ----------
record = collection.get(ids=["doc1"])
print("\nGet doc1:", record["documents"][0])

# ---------- QUERY (semantic search) ----------
question = "When do I get paid?"
results = collection.query(
    query_embeddings=[embed_query(question)],
    n_results=3,                        # top-K
)

print(f"\nQuestion: {question}")
# Results are lists-of-lists: one inner list per query (we sent 1 query -> index [0])
for doc_id, doc, dist in zip(results["ids"][0], results["documents"][0], results["distances"][0]):
    print(f"  {doc_id}  distance={dist:.3f}  similarity={similarity(dist):.3f}  {doc}")

print("\nNote: Chroma gives DISTANCE (smaller = closer). similarity = 1 - distance.")
