"""
Stage 3 - Lesson 4: Your FIRST complete RAG pipeline (all in memory, no database).
   Retrieve (embeddings + cosine)  ->  Augment (build prompt)  ->  Generate (Gemini)
Run:  python stage3/04_mini_rag_in_memory.py      (type 'quit' to exit)
"""
import numpy as np

from common import client, embed, types, CHAT_MODEL

# ----- Our "knowledge base" (pretend these are chunks from several PDFs) -----
chunks = [
    {"text": "Full-time employees receive 24 paid leave days per calendar year.", "source": "hr_policy.pdf, sec 4.1"},
    {"text": "Up to 10 unused leave days may be carried forward to the next year.", "source": "hr_policy.pdf, sec 4.2"},
    {"text": "Leave longer than 5 days needs manager approval 2 weeks in advance.", "source": "hr_policy.pdf, sec 4.3"},
    {"text": "Salaries are credited on the last working day of every month.", "source": "payroll.pdf, sec 1"},
    {"text": "Employees can work from home up to 2 days per week with manager approval.", "source": "wfh_policy.pdf, sec 2"},
    {"text": "Health insurance covers the employee, spouse and up to two children.", "source": "benefits.pdf, sec 3"},
    {"text": "Travel expenses must be submitted within 30 days with original receipts.", "source": "finance.pdf, sec 7"},
]

# ----- INDEXING (done once) -----
print("Embedding knowledge base...")
chunk_vectors = embed([c["text"] for c in chunks], task_type="RETRIEVAL_DOCUMENT")


# ----- 1. RETRIEVE -----
def retrieve(question: str, top_k: int = 3, min_score: float = 0.6):
    q = embed([question], task_type="RETRIEVAL_QUERY")[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in best if scores[i] >= min_score]


# ----- 2. AUGMENT -----
def build_prompt(question: str, hits) -> str:
    context = "\n".join(f"[{c['source']}] {c['text']}" for _, c in hits)
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}"


SYSTEM = (
    "You answer employee questions using ONLY the <context>. "
    "Cite the source in square brackets after each fact, e.g. [hr_policy.pdf, sec 4.1]. "
    "If the context does not contain the answer, say: \"I don't know based on the provided documents.\""
)


# ----- 3. GENERATE -----
def answer(question: str) -> str:
    hits = retrieve(question)
    print("\n  Retrieved chunks:")
    for score, c in hits:
        print(f"    {score:.3f}  [{c['source']}] {c['text']}")
    if not hits:
        print("    (nothing relevant enough)")
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=build_prompt(question, hits),
        config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=8000),
    )
    return response.text or "[no answer]"


print("\nAsk about leave, salary, WFH, insurance, travel... (type 'quit' to exit)")
print("Try: 'Can I take 7 days off next week?'  or  'Is my husband covered?'\n")
while True:
    q = input("You: ").strip()
    if q.lower() in {"quit", "exit"}:
        break
    if q:
        print("\nAnswer:", answer(q), "\n")
