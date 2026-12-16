"""
Lesson 3 - Re-ranking with a cross-encoder

Two-step retrieval:
  1. RECALL   : a fast search (hybrid) fetches ~10 candidate chunks
  2. PRECISION: a slower, smarter model re-scores those 10 and keeps the best 3
The re-ranker (ms-marco-MiniLM-L-12-v2, ~22 MB) runs on your PC: free, no API calls.
The first run downloads it into stage7\\models\\.
Run: python stage7\03_reranking.py
"""
import time

from common import TEST_SET, hybrid_search, metrics, rank_of, rerank, short

# ---- 1. Two examples, before and after
def before_after(question: str, embedder: str):
    candidates = hybrid_search(question, k=10, embedder=embedder)
    reranked = rerank(question, [cid for cid, _ in candidates], k=10)
    print(f"Q: {question}   (hybrid with the {embedder} embedding model)\n")
    print(f"   {'HYBRID order':<36} RE-RANKED order (score 0-1)")
    for i in range(4):
        print(f"   {i + 1}. {short(candidates[i][0]):<33} "
              f"{i + 1}. {short(reranked[i][0])}  ({reranked[i][1]:.3f})")
    print()


before_after("PRN-202", "local")
before_after("My notebook dies after two hours unplugged", "gemini")
print("""   - PRN-202: fusion left the right article 2nd; the re-ranker moves it to 1st.
   - 'notebook dies': every score is near 0. The re-ranker does not understand this
     phrasing either, so it cannot confidently choose. Lesson 4 fixes it by rewriting
     the question into the words the articles use.
""")

start = time.perf_counter()
rerank("PRN-202", [cid for cid, _ in hybrid_search("PRN-202", k=10)], k=3)
print(f"   Re-ranking 10 chunks took {(time.perf_counter() - start) * 1000:.0f} ms on this PC.\n")

# ---- 2. Full test set
methods = {
    "local+bm25":            lambda q: hybrid_search(q, k=10, embedder="local"),
    "local+bm25 + rerank":   lambda q: rerank(q, [c for c, _ in hybrid_search(q, k=10, embedder="local")], k=10),
    "gemini+bm25":           lambda q: hybrid_search(q, k=10),
    "gemini+bm25 + rerank":  lambda q: rerank(q, [c for c, _ in hybrid_search(q, k=10)], k=10),
}
print(f"   {'method':<22} {'Hit@1':>6} {'Hit@3':>6} {'MRR':>6}")
for name, fn in methods.items():
    h1, h3, mrr = metrics([rank_of(phrase, fn(q)) for q, phrase, _ in TEST_SET])
    print(f"   {name:<22} {h1:>6.0%} {h3:>6.0%} {mrr:>6.2f}")

print("""
What to notice
  - Embeddings compare two SEPARATE vectors. A cross-encoder reads question + chunk
    TOGETHER, so it can judge 'does this chunk actually answer this question?'.
  - It is too slow for 100,000 chunks, so it only re-scores the top 10 from hybrid search.
  - This small re-ranker is good at ORDER, but its raw scores swing a lot with wording,
    so don't use them as a fixed 'relevant / not relevant' cut-off without testing
    (lesson 5 explains why it doesn't).
  - A re-ranker is only as good as its training. This small one learned from web search
    data; bigger ones (bge-reranker, Cohere Rerank, Jina, Voyage) or asking the LLM to
    score the chunks are more accurate, but slower or paid. Measure on YOUR questions.""")
