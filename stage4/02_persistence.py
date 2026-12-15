"""
Stage 4 - Lesson 2: PERSISTENCE - embed once, reuse forever.
Run this file TWICE:
  1st run -> embeds and saves the documents (costs API calls)
  2nd run -> finds them already on disk, ZERO embedding calls
Run:  python stage4/02_persistence.py
"""
import time

from common import get_collection, embed, embed_query, DB_PATH

collection = get_collection("persistent_demo")

documents = {
    "leave":   "Full-time employees receive 24 paid leave days per calendar year.",
    "salary":  "Salaries are credited on the last working day of every month.",
    "wfh":     "Employees can work from home up to 2 days per week.",
    "health":  "Health insurance covers the employee, spouse and up to two children.",
}

# Only embed the documents that are NOT already stored.
existing_ids = set(collection.get(ids=list(documents))["ids"])
new_ids = [doc_id for doc_id in documents if doc_id not in existing_ids]

if new_ids:
    start = time.time()
    texts = [documents[i] for i in new_ids]
    collection.add(ids=new_ids, documents=texts, embeddings=embed(texts))
    print(f"FIRST RUN: embedded and saved {len(new_ids)} documents in {time.time() - start:.1f}s")
else:
    print("ALREADY SAVED: all documents found on disk - no embedding API calls needed!")

print(f"Records stored: {collection.count()}")
print(f"Database folder: {DB_PATH}")

result = collection.query(query_embeddings=[embed_query("Can I work remotely?")], n_results=1)
print("\nTop match for 'Can I work remotely?':", result["documents"][0][0])
print("\nNow run this file again and see the difference.")
