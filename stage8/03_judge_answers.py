"""
Lesson 3 - Evaluating the ANSWERS: code checks + LLM-as-a-judge

Two layers, cheapest first:
  A) CODE CHECKS (free): cites a source? citations real? says "I don't know" exactly when it should?
  B) LLM JUDGE (1 Gemini call for all answers): faithfulness, relevance, correctness (1-5)
     - the same ideas as the popular RAGAS library, written out so you can see them.
Needs lesson 2's results. Judgements are saved; add --rejudge to judge again.
Run: python stage8\03_judge_answers.py
"""
import sys

from evalkit import GOLDEN, code_checks, judge, load, save

records = load("rag_answers.json")
if not records:
    sys.exit("Run stage8\\02_generate_answers.py first.")
gold = {g["id"]: g for g in GOLDEN}

# ---- A) code checks
print("A) CODE CHECKS (no LLM)\n")
print(f"   {'id':>3} {'question':<48} {'cited':>6} {'valid':>6} {'decline':>8}")
check_rows = {}
for r in records:
    c = code_checks(r, gold[r["id"]])
    check_rows[r["id"]] = c
    mark = lambda ok: "ok" if ok else "FAIL"
    print(f"   {r['id']:>3} {r['question'][:48]:<48} {mark(c['has_citation']):>6} "
          f"{mark(c['citations_valid']):>6} {mark(c['decline_ok']):>8}")
passed = sum(all(c.values()) for c in check_rows.values())
print(f"\n   {passed}/{len(records)} answers pass every code check.\n")

# ---- B) LLM judge
verdicts = None if "--rejudge" in sys.argv else load("judgements_rag.json")
if verdicts is None:
    print("B) LLM JUDGE - asking Gemini to grade all answers in one call...\n")
    verdicts = judge(records)
    save("judgements_rag.json", verdicts)
else:
    print("B) LLM JUDGE (saved judgements - add --rejudge to grade again)\n")

print(f"   {'id':>3} {'question':<48} {'faithful':>9} {'relevant':>9} {'correct':>8}")
for v in sorted(verdicts, key=lambda v: v["id"]):
    print(f"   {v['id']:>3} {gold[v['id']]['question'][:48]:<48} "
          f"{v['faithfulness']:>9} {v['relevance']:>9} {v['correctness']:>8}")
n = len(verdicts)
avg = {k: sum(v[k] for v in verdicts) / n for k in ("faithfulness", "relevance", "correctness")}
print(f"   {'':>3} {'AVERAGE (out of 5)':<48} {avg['faithfulness']:>9.2f} "
      f"{avg['relevance']:>9.2f} {avg['correctness']:>8.2f}")

problems = [v for v in verdicts if min(v["faithfulness"], v["relevance"], v["correctness"]) <= 3]
print(f"\n   Answers to look at (any score <= 3): {len(problems)}")
for v in problems:
    print(f"   - [{v['id']}] {v['reason']}")
    for claim in v["unsupported_claims"]:
        print(f"         unsupported: {claim}")

print("""
The RAG evaluation triangle
  faithfulness  answer <-> context    "Did it make anything up?"     (hallucination)
  relevance     answer <-> question   "Did it answer what was asked?"
  correctness   answer <-> reference  "Is it actually right?"         (needs a golden answer)
  + retrieval metrics (lesson 1)      "Did we find the right documents?"

Can you trust an LLM judge?
  - Mostly, for clear-cut cases. But it can be lenient, biased toward long answers,
    or inconsistent. Read a sample of its verdicts yourself, especially the low ones.
  - Use a strong judge model and a precise rubric; keep the judge prompt FIXED so scores
    stay comparable between versions of your system.
  - Libraries: RAGAS, DeepEval, TruLens, promptfoo - same ideas, more metrics.""")
