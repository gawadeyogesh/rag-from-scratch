"""
Lesson 2 - Hybrid search: vector + BM25, merged with Reciprocal Rank Fusion (RRF)

For each test question we find WHERE the correct chunk lands (rank 1 = best) with
each method, then compute Hit@1, Hit@3 and MRR.
Run: python stage7\02_hybrid_search.py
"""
from common import (TEST_SET, bm25_search, hybrid_search, local_vector_search, metrics, rank_of,
                    rrf, vector_search)

# ---- 1. How RRF works, on a tiny example
print("1) RECIPROCAL RANK FUSION (k = 60)")
vec = [(7, 0.81), (3, 0.79), (5, 0.70)]        # (chunk id, score), best first
kw = [(3, 12.4), (9, 8.1), (7, 2.0)]
for cid, pts in rrf([vec, kw]):
    print(f"   chunk {cid}: {pts:.4f} points")
print("   -> chunk 3 is 2nd in one list and 1st in the other, so it wins overall.")
print("      Each list gives 1/(60 + rank). Only RANKS count, so BM25 scores (0-20)")
print("      and cosine scores (0-1) never need to be put on the same scale.\n")

# ---- 2. Evaluate five methods
METHODS = {
    "local":        lambda q: local_vector_search(q, k=10),
    "gemini":       lambda q: vector_search(q, k=10),
    "bm25":         lambda q: bm25_search(q, k=10),
    "local+bm25":   lambda q: hybrid_search(q, k=10, embedder="local"),
    "gemini+bm25":  lambda q: hybrid_search(q, k=10, embedder="gemini"),
}
ranks = {m: [] for m in METHODS}

print("2) RANK OF THE CORRECT CHUNK  (1 = first, - = not in the top 10)\n")
print(f"   {'type':<8} {'question':<44}" + "".join(f"{m:>12}" for m in METHODS))
for question, phrase, qtype in TEST_SET:
    cells = []
    for name, search in METHODS.items():
        r = rank_of(phrase, search(question))
        ranks[name].append((qtype, r))
        cells.append(str(r) if r else "-")
    print(f"   {qtype:<8} {question[:44]:<44}" + "".join(f"{c:>12}" for c in cells))

print("\n3) SCORES  (Hit@1 = right chunk first | Hit@3 = in the top 3 | MRR 1.00 = always first)\n")
print(f"   {'method':<13} {'keyword Hit@1':>14} {'meaning Hit@1':>14} {'ALL Hit@1':>10} {'ALL Hit@3':>10} {'ALL MRR':>8}")
for name in METHODS:
    kw1 = metrics([r for t, r in ranks[name] if t == "keyword"])[0]
    mn1 = metrics([r for t, r in ranks[name] if t == "meaning"])[0]
    h1, h3, mrr = metrics([r for _, r in ranks[name]])
    print(f"   {name:<13} {kw1:>14.0%} {mn1:>14.0%} {h1:>10.0%} {h3:>10.0%} {mrr:>8.2f}")

print("""
What to notice
  - BM25: perfect on codes, lost on questions that use different words.
  - Small local model: good on meaning, shaky on codes (PRN-201 vs PRN-202 look alike to it).
  - local + BM25: hybrid fixes most of the code misses (keyword Hit@1 38% -> 88%).
    A FREE local model + BM25 gets much closer to the Gemini model.
  - Hybrid is NOT always better: when BM25 returns junk (no shared words), RRF pulls the
    right chunk down ('notebook dies': 1st -> 5th). Here Gemini alone even beats
    gemini+bm25 on Hit@1. On a small, clean knowledge base a strong embedding model
    may be enough; on big real data (millions of chunks, IDs, new product names)
    hybrid is the safer default.
  - The lesson from Stage 6 again: MEASURE on your own questions before choosing.
    Lesson 3 adds a re-ranker to repair the order after fusion.""")
