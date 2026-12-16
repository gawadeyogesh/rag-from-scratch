"""
Stage 6 - Lesson 2: MEASURE which chunking strategy retrieves best.
For each strategy: embed all chunks, ask the 10 test questions, and check whether
the chunk containing the right answer is retrieved.
   Hit@1 = the right chunk is ranked FIRST
   Hit@3 = the right chunk is somewhere in the TOP 3 (what the LLM will see)
   MRR   = Mean Reciprocal Rank: 1st place = 1, 2nd = 0.5, 3rd = 0.33, missed = 0
Run:  python stage6/02_compare_retrieval.py
"""
import chunkers
from common import HANDBOOK, TEST_SET, embed, top_k

strategies = {
    "fixed_size": chunkers.fixed_size(HANDBOOK),
    "recursive": chunkers.recursive(HANDBOOK),
    "sentences": chunkers.sentences(HANDBOOK),
    "markdown_sections": chunkers.markdown_sections(HANDBOOK),
    "contextual": chunkers.contextual(HANDBOOK),
    "semantic": chunkers.semantic(HANDBOOK, embed),
}

results = {}
failures = {}
for name, chunks in strategies.items():
    texts = [c["text"] for c in chunks]
    vectors = embed(texts)
    hit1 = hit3 = rr = 0.0
    failures[name] = []
    for question, must_contain in TEST_SET:
        ranked = top_k(question, texts, vectors, k=3)
        rank = next((pos for pos, (_, i) in enumerate(ranked, start=1) if must_contain in texts[i]), None)
        if rank == 1:
            hit1 += 1
        if rank:
            hit3 += 1
            rr += 1 / rank
        else:
            failures[name].append(question)
    n = len(TEST_SET)
    results[name] = (len(chunks), hit1 / n, hit3 / n, rr / n)

print(f"{len(TEST_SET)} test questions\n")
print(f"{'Strategy':20} {'chunks':>6} {'Hit@1':>7} {'Hit@3':>7} {'MRR':>6}")
print("-" * 50)
for name, (n_chunks, h1, h3, mrr) in sorted(results.items(), key=lambda x: -x[1][3]):
    print(f"{name:20} {n_chunks:6} {h1:7.0%} {h3:7.0%} {mrr:6.2f}")

print("\nQuestions each strategy MISSED (answer not in top 3):")
for name, missed in failures.items():
    if missed:
        print(f"  {name}:")
        for q in missed:
            print(f"     - {q}")

print("""
Important: a 'miss' can also mean the answer was SPLIT across two chunks (fixed_size!)
-> the LLM would only see half of the fact. Good chunking keeps each fact whole.
The best strategy depends on YOUR documents - always test with YOUR questions (Stage 8).""")
