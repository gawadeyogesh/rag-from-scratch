"""
Stage 4 - Lesson 3: METADATA + FILTERS.
Store extra info with each chunk (department, year, source file...)
then restrict the search: "only HR documents", "only from 2026"...
Run:  python stage4/03_metadata_filters.py
"""
from common import chroma, get_collection, embed, embed_query

if "filters_demo" in [c.name for c in chroma.list_collections()]:
    chroma.delete_collection("filters_demo")
collection = get_collection("filters_demo")

records = [
    ("Employees receive 24 paid leave days per year.",            {"department": "hr",      "year": 2026}),
    ("Employees received 20 paid leave days per year.",           {"department": "hr",      "year": 2024}),
    ("Laptops are replaced every 3 years.",                       {"department": "it",      "year": 2026}),
    ("Passwords must be changed every 90 days.",                  {"department": "it",      "year": 2025}),
    ("Hotel stays are reimbursed up to 5000 INR per night.",      {"department": "finance", "year": 2026}),
    ("Travel must be booked through the company portal.",         {"department": "finance", "year": 2025}),
]
texts = [t for t, _ in records]
collection.add(
    ids=[f"r{i}" for i in range(len(records))],
    documents=texts,
    embeddings=embed(texts),
    metadatas=[m for _, m in records],
)


def search(title: str, question: str, **filters):
    res = collection.query(query_embeddings=[embed_query(question)], n_results=3, **filters)
    print(f"\n--- {title} ---\nQ: {question}   filters: {filters or 'none'}")
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        print(f"   [{meta['department']:7} {meta['year']}] {doc}")


q = "How many days off do I get?"
search("1. No filter", q)
search("2. Only the newest policies", q, where={"year": 2026})
search("3. Only HR", q, where={"department": "hr"})
search("4. HR AND newer than 2024", q, where={"$and": [{"department": "hr"}, {"year": {"$gt": 2024}}]})
search("5. IT or Finance only", "What are the rules?", where={"department": {"$in": ["it", "finance"]}})
search("6. Text must contain a word", "company rules", where_document={"$contains": "portal"})

print("""
Filter operators:  $eq  $ne  $gt  $gte  $lt  $lte  $in  $nin   combine with $and / $or
Why it matters: without the year filter, the OLD 2024 policy (20 days) can come back
and the LLM may give an outdated answer. Metadata keeps answers correct.""")
