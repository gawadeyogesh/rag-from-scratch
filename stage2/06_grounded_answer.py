"""
Stage 2 - Lesson 6: A preview of RAG - answering WITH vs WITHOUT context.
Here we paste the "retrieved" text by hand. In later stages a vector
database will find it automatically. Everything else stays the same!
Run:  python stage2/06_grounded_answer.py
"""
from common import client, MODEL, types, text_of

# Pretend this came from our company's private PDF (Gemini has never seen it).
context = """
ACME Corp HR Policy (2026), Section 4 - Leave
4.1 Full-time employees receive 24 paid leave days per calendar year.
4.2 Up to 10 unused days may be carried forward to the next year.
4.3 Leave requests longer than 5 days need manager approval 2 weeks in advance.
"""

RAG_SYSTEM = (
    "Answer the question using ONLY the information inside <context>. "
    "If the answer is not in the context, say exactly: \"I don't know based on the provided documents.\" "
    "Mention the section number you used."
)

questions = [
    "How many leave days can I carry forward at ACME?",
    "What is ACME's maternity leave policy?",   # NOT in the context
]


def ask(question: str, with_context: bool) -> str:
    if with_context:
        system = RAG_SYSTEM
        prompt = f"<context>\n{context}\n</context>\n\nQuestion: {question}"
    else:
        system = "Answer briefly."
        prompt = question
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=8000),
    )
    return text_of(response)


for q in questions:
    print("=" * 70)
    print("QUESTION:", q)
    print("\n--- WITHOUT context (plain LLM) ---")
    print(ask(q, with_context=False))
    print("\n--- WITH context (RAG-style) ---")
    print(ask(q, with_context=True))
    print()
