"""
Lesson 2 - Run the RAG system on every golden question and SAVE the results

Evaluation needs a record of: question, retrieved contexts, answer.
We save it to stage8\\results\\rag_answers.json so judging (lesson 3) can be re-run
without paying for the answers again. Already-answered questions are skipped.
Cost: 1 Gemini call per new question (11 the first time).
Run: python stage8\02_generate_answers.py          (add --fresh to start over)
"""
import sys

from evalkit import GOLDEN, answer_with_rag, load, save

FILE = "rag_answers.json"
results = {} if "--fresh" in sys.argv else {r["id"]: r for r in (load(FILE) or [])}

for g in GOLDEN:
    if g["id"] in results:
        print(f"[{g['id']:>2}] (saved earlier) {g['question']}")
        continue
    out = answer_with_rag(g["question"])
    results[g["id"]] = {"id": g["id"], "question": g["question"], **out}
    save(FILE, sorted(results.values(), key=lambda r: r["id"]))      # save after EVERY answer
    print(f"[{g['id']:>2}] {g['question']}")
    print(f"     context: {out['titles']}")
    print(f"     answer : {out['answer'][:150].replace(chr(10), ' ')}\n")

print(f"\nSaved {len(results)} answers to stage8\\results\\{FILE}")
print("""
Why save the results?
  - Reproducible: you can judge, re-judge or inspect the exact same answers later.
  - Cheap: generating answers costs API calls; judging them again doesn't need new ones.
  - Comparable: keep one results file per version of your system (rag_v1.json, rag_v2.json)
    and compare them side by side - that's what lesson 4 does.""")
