"""
Lesson 1 - Evaluating RETRIEVAL (free: no LLM calls)

A golden set (golden_set.json) lists, for each question, which articles SHOULD be found
and what a good answer says. Here we score three retrievers with five standard metrics.
Run: python stage8\01_retrieval_metrics.py
"""
from evalkit import (GOLDEN, TITLE, hit_at_k, ndcg_at_k, precision_at_k, rag, recall_at_k,
                     reciprocal_rank, retrieve)

RETRIEVERS = {
    "bm25 only":        lambda q: [TITLE[c] for c, _ in rag.bm25_search(q, k=5)],
    "local vector":     lambda q: [TITLE[c] for c, _ in rag.local_vector_search(q, k=5)],
    "gemini vector":    lambda q: [TITLE[c] for c, _ in rag.vector_search(q, k=5)],
    "hybrid":           lambda q: [TITLE[c] for c, _ in rag.hybrid_search(q, k=5)],
    "hybrid + rerank":  lambda q: [TITLE[c] for c in retrieve(q, k=5)],
}
answerable = [g for g in GOLDEN if g["relevant"]]   # unanswerable questions have nothing to find
print(f"Golden set: {len(GOLDEN)} questions ({len(answerable)} answerable, "
      f"{len(GOLDEN) - len(answerable)} with no answer in the knowledge base)\n")

# ---- one question in detail
g = next(x for x in GOLDEN if len(x["relevant"]) == 2)
got = RETRIEVERS["hybrid + rerank"](g["question"])
print(f"EXAMPLE  Q: {g['question']}")
print(f"   should find : {g['relevant']}")
for pos, t in enumerate(got, start=1):
    print(f"   {pos}. {'YES' if t in g['relevant'] else ' - '}  {t}")
print(f"   Hit@1={hit_at_k(got, g['relevant'], 1):.0f}  Recall@3={recall_at_k(got, g['relevant'], 3):.2f}  "
      f"Precision@3={precision_at_k(got, g['relevant'], 3):.2f}  RR={reciprocal_rank(got, g['relevant']):.2f}  "
      f"nDCG@5={ndcg_at_k(got, g['relevant'], 5):.2f}\n")

# ---- all retrievers, averaged
print(f"   {'retriever':<17} {'Hit@1':>6} {'Recall@3':>9} {'Prec@3':>7} {'MRR':>6} {'nDCG@5':>7}")
for name, fn in RETRIEVERS.items():
    rows = []
    for g in answerable:
        got = fn(g["question"])
        rel = g["relevant"]
        rows.append((hit_at_k(got, rel, 1), recall_at_k(got, rel, 3), precision_at_k(got, rel, 3),
                     reciprocal_rank(got, rel), ndcg_at_k(got, rel, 5)))
    avg = [sum(col) / len(rows) for col in zip(*rows)]
    print(f"   {name:<17} {avg[0]:>6.0%} {avg[1]:>9.0%} {avg[2]:>7.2f} {avg[3]:>6.2f} {avg[4]:>7.2f}")

print("""
What the metrics mean
  Hit@1        right article ranked first?                    (simple, strict)
  Recall@3     share of ALL needed articles in the top 3      (did we MISS anything?)
  Precision@3  share of the top 3 that is relevant            (how much NOISE goes to the LLM)
  MRR          1 / position of the first relevant article     (1.00 = always first)
  nDCG@5       all relevant articles, near the top?           (best when several are needed)

What to notice
  - These questions are fairly easy, so the strong retrievers score perfectly. A real golden
    set should include HARD questions too (vague wording, typos, multi-part) - a test that
    everything passes can't tell two systems apart.
  - Precision@3 is low by design: most questions have ONE right article, so 2 of the 3
    slots are 'noise'. That's normal; the LLM's job is to ignore it.
  - Recall matters most: if the right article is not retrieved, no LLM can answer well.
  - All of this is FREE and fast: run it after every change to chunking or search.
  - But it says nothing about the ANSWER. Lessons 2 and 3 evaluate that.""")
