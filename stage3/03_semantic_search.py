"""
Stage 3 - Lesson 3: SEMANTIC SEARCH - the "R" (Retrieval) in RAG.
1. Embed all documents once (RETRIEVAL_DOCUMENT)
2. Embed the question       (RETRIEVAL_QUERY)
3. Score every document with cosine similarity, return the top-K
We also compare it with old-fashioned KEYWORD search.
Run:  python stage3/03_semantic_search.py
"""
import numpy as np

from common import embed

documents = [
    "Full-time employees receive 24 paid leave days per calendar year.",
    "Up to 10 unused leave days may be carried forward to the next year.",
    "Salaries are credited on the last working day of every month.",
    "The office cafeteria serves free lunch from 12:30 to 2 PM.",
    "Employees can work from home up to 2 days per week with manager approval.",
    "Laptops must be returned to the IT department on the last working day.",
    "Health insurance covers the employee, spouse and up to two children.",
    "Travel expenses must be submitted within 30 days with original receipts.",
]

# Step 1: embed all documents ONCE (in a real system you store these - Stage 4)
doc_vectors = embed(documents, task_type="RETRIEVAL_DOCUMENT")


def semantic_search(question: str, top_k: int = 3):
    q_vec = embed([question], task_type="RETRIEVAL_QUERY")[0]       # Step 2
    # Step 3: cosine similarity against ALL docs at once (vectorised numpy)
    scores = doc_vectors @ q_vec / (np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(q_vec))
    best = np.argsort(scores)[::-1][:top_k]                           # highest first
    return [(float(scores[i]), documents[i]) for i in best]


def keyword_search(question: str, top_k: int = 3):
    q_words = set(question.lower().replace("?", "").split())
    scored = [(len(q_words & set(d.lower().split())), d) for d in documents]
    return sorted(scored, reverse=True)[:top_k]


questions = [
    "How many holidays do I get?",            # doc says "leave days", not "holidays"!
    "When does my pay arrive?",               # doc says "salaries are credited"
    "Is my wife covered by medical insurance?",
    "Can I do remote work?",
]

for q in questions:
    print("=" * 80)
    print("QUESTION:", q)
    print("\n  Semantic search (meaning):")
    for score, doc in semantic_search(q):
        print(f"    {score:.3f}  {doc}")
    print("\n  Keyword search (shared words):")
    for hits, doc in keyword_search(q):
        print(f"    {hits} words  {doc}")
    print()

print("Semantic search finds the right answer even when the WORDS are different.")
print("Keyword search only matches identical words (and gets fooled by 'the', 'my', 'do'...).")
