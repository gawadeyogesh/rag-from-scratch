"""
Lesson 4 - Query transformations: fix the QUESTION before searching

Users write short, vague or oddly-worded questions. Two popular fixes, both use the LLM:
  A) MULTI-QUERY: ask the LLM for 3 rephrasings, search with each, fuse with RRF
  B) HyDE (Hypothetical Document Embeddings): ask the LLM to WRITE a fake answer
     article, then search with that - an answer looks more like the stored chunks
     than a question does.
This lesson uses 6 Gemini calls (2 per question).
Run: python stage7\04_query_transformations.py
"""
from common import generate, hybrid_search, rank_of, rerank, rrf, short, vector_search

HARD_QUESTIONS = [
    ("My notebook dies after two hours unplugged",                   "BIOS version 1.8"),
    ("I can't remember my login secret",                             "registered phone number"),
    ("The parcel I ordered arrived, what do I enter in the system?", "goods receipt"),
]


def multi_query(question: str) -> list[str]:
    response = generate(
        f"Rewrite this employee question in 3 different ways for searching an IT helpdesk "
        f"knowledge base. Use typical IT words.\n\nQuestion: {question}",
        response_mime_type="application/json", response_schema=list[str])
    return response.parsed[:3]


def hyde(question: str) -> str:
    response = generate(
        f"Write a short (2-3 sentence) IT helpdesk article that answers this question. "
        f"If you don't know company details, make them plausible.\n\nQuestion: {question}")
    return response.text.strip()


def fmt(r):
    return str(r) if r else "not in top 10"


for question, phrase in HARD_QUESTIONS:
    print("=" * 78)
    print(f"Q: {question}\n")

    # Baseline
    base = hybrid_search(question, k=10)
    base_top_score = rerank(question, [c for c, _ in base], k=1)[0][1]
    print(f"   plain hybrid search       -> correct chunk at rank {fmt(rank_of(phrase, base))}"
          f"   (best re-rank score {base_top_score:.3f})")

    # A) Multi-query
    variants = multi_query(question)
    for v in variants:
        print(f"      rewrite: {v}")
    fused = rrf([hybrid_search(q, k=10) for q in [question, *variants]])[:10]
    mq_top_score = rerank(variants[0], [c for c, _ in fused], k=1)[0][1]
    print(f"   A) multi-query + RRF       -> correct chunk at rank {fmt(rank_of(phrase, fused))}"
          f"   (best re-rank score {mq_top_score:.3f})")

    # B) HyDE
    fake = hyde(question)
    print(f"      fake answer: {fake[:110]}...")
    hyde_hits = vector_search(fake, k=10, as_document=True)
    print(f"   B) HyDE                    -> correct chunk at rank {fmt(rank_of(phrase, hyde_hits))}"
          f"   (top hit: {short(hyde_hits[0][0])})\n")

print("""What to notice
  - The rewrites translate the user's words ('notebook dies', 'login secret') into the
    words the articles use ('laptop battery drains', 'password reset').
  - The best re-rank score jumps from ~0 to about 0.5-0.9: in IT words, the re-ranker
    now recognises the right article.
  - Neither trick wins every time: here multi-query fixed 'notebook', HyDE fixed
    'login secret'. Production systems often run one of them only for low-score questions.
  - HyDE's fake answer may contain WRONG facts - that's fine, it is only used for
    searching. The real answer still comes from the retrieved chunk.
  - Cost: each technique adds an LLM call (time + quota) before every search.
    Use it when questions are vague; skip it for exact codes like 'PRN-202'.""")
