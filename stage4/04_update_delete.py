"""
Stage 4 - Lesson 4: Keeping the database up to date - update, upsert, delete.
Documents change! When a policy changes you must update its vector too.
Run:  python stage4/04_update_delete.py
"""
from common import chroma, get_collection, embed


def show(title):
    data = collection.get()
    print(f"\n{title}  ({collection.count()} records)")
    for i, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        print(f"   {i:8} {meta}  {doc}")


if "crud_demo" in [c.name for c in chroma.list_collections()]:
    chroma.delete_collection("crud_demo")
collection = get_collection("crud_demo")

# CREATE
texts = ["Leave: 20 days per year.", "WFH: 1 day per week.", "Old canteen timings: 1 to 2 PM."]
collection.add(
    ids=["leave", "wfh", "canteen"],
    documents=texts,
    embeddings=embed(texts),
    metadatas=[{"version": 1}, {"version": 1}, {"version": 1}],
)
show("1. After ADD")

# UPDATE - the text changed, so re-embed it too!
new_text = "Leave: 24 days per year."
collection.update(ids=["leave"], documents=[new_text], embeddings=embed([new_text]), metadatas=[{"version": 2}])
show("2. After UPDATE of 'leave'")

# UPSERT = update if the id exists, insert if it doesn't (most useful in practice)
upsert_texts = ["WFH: 2 days per week.", "Gym: free membership for all employees."]
collection.upsert(
    ids=["wfh", "gym"],
    documents=upsert_texts,
    embeddings=embed(upsert_texts),
    metadatas=[{"version": 2}, {"version": 1}],
)
show("3. After UPSERT of 'wfh' (exists) and 'gym' (new)")

# DELETE by id, or by metadata filter
collection.delete(ids=["canteen"])
show("4. After DELETE of 'canteen'")

print("\nRule: if the TEXT changes, always re-embed it - otherwise search uses the OLD meaning.")
