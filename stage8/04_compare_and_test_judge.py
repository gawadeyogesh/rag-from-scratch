"""
Lesson 4 - Compare two systems, and TEST THE JUDGE

Part A: the same LLM WITHOUT retrieval ("closed book") vs our RAG system.
        Same questions, same judge -> the numbers show what RAG actually adds.
Part B: a judge that gives everything 5/5 is useless. We feed it 3 answers with PLANTED
        mistakes and check that it catches them. (Always test your evaluator!)
Cost: 11 closed-book answers (saved after each) + 2 judge calls.
Run: python stage8\04_compare_and_test_judge.py
"""
import sys

from evalkit import GOLDEN, answer_without_rag, code_checks, judge, load, save

rag_records = load("rag_answers.json")
rag_verdicts = load("judgements_rag.json")
if not rag_records or not rag_verdicts:
    sys.exit("Run lessons 2 and 3 first.")
gold = {g["id"]: g for g in GOLDEN}

# ---------------------------------------------------------------- Part A
closed = {r["id"]: r for r in (load("closed_book_answers.json") or [])}
for g in GOLDEN:
    if g["id"] not in closed:
        closed[g["id"]] = {"id": g["id"], "question": g["question"], **answer_without_rag(g["question"])}
        save("closed_book_answers.json", sorted(closed.values(), key=lambda r: r["id"]))
closed_records = sorted(closed.values(), key=lambda r: r["id"])

closed_verdicts = load("judgements_closed_book.json")
if closed_verdicts is None:
    closed_verdicts = judge(closed_records)
    save("judgements_closed_book.json", closed_verdicts)

print("A) THE SAME LLM, WITH vs WITHOUT RETRIEVAL\n")
ex = next(r for r in closed_records if r["id"] == 9)
print(f"   Q: {ex['question']}")
print(f"   closed book: {ex['answer'][:160].replace(chr(10), ' ')}...")
print(f"   RAG        : {next(r for r in rag_records if r['id'] == 9)['answer']}\n")


def summary(records, verdicts):
    n = len(verdicts)
    checks = [all(code_checks(r, gold[r["id"]]).values()) for r in records]
    return (sum(v["faithfulness"] for v in verdicts) / n, sum(v["relevance"] for v in verdicts) / n,
            sum(v["correctness"] for v in verdicts) / n, sum(checks))


print(f"   {'system':<12} {'faithful':>9} {'relevant':>9} {'correct':>8} {'pass code checks':>17}")
for name, recs, verd in [("closed book", closed_records, closed_verdicts), ("RAG", rag_records, rag_verdicts)]:
    f, r, c, ok = summary(recs, verd)
    print(f"   {name:<12} {f:>9.2f} {r:>9.2f} {c:>8.2f} {ok:>12}/{len(recs)}")
print("""
   - Without documents the LLM writes confident, GENERIC answers ("usually 90 days...").
     They are on topic, so 'relevance' stays high - but they aren't ACME's
     rules, so faithfulness and correctness drop. That gap is the value of RAG.
""")

# ---------------------------------------------------------------- Part B
print("B) TESTING THE JUDGE WITH PLANTED MISTAKES\n")
by_id = {r["id"]: r for r in rag_records}
planted = [
    {**by_id[1], "answer": "PRN-211 means the toner is empty. Call facilities on extension 4357 "
                           "for a new cartridge [Toner empty].",
     "mistake": "wrong phone extension (4357 instead of 2200) - subtle"},
    {**by_id[9], "answer": "Passwords must be at least 8 characters and expire every 90 days [Password reset].",
     "mistake": "both numbers wrong (8 / 90 instead of 14 / 180)"},
    {**by_id[10], "answer": "The guest Wi-Fi password is Welcome2026 [Password reset].",
     "mistake": "invented answer to an unanswerable question"},
]
planted_verdicts = {v["id"]: v for v in judge(planted)}

caught = 0
for p in planted:
    v = planted_verdicts.get(p["id"])
    ok = v is not None and min(v["faithfulness"], v["correctness"]) <= 2
    caught += ok
    print(f"   [{p['id']}] planted: {p['mistake']}")
    if v:
        print(f"       judge: faithful={v['faithfulness']} correct={v['correctness']} -> "
              f"{'CAUGHT' if ok else 'MISSED'}  ({v['reason']})")
print(f"\n   The judge caught {caught} of {len(planted)} planted mistakes.")
print("""
What to notice
  - A perfect 5.00 score in lesson 3 only means something because the judge CAN give
    low scores - Part B proves that. If a judge misses planted mistakes, fix its rubric
    or use a stronger judge model before trusting it.
  - The code check 'citations_valid' would NOT catch these: the citation [Password reset]
    is real, only the facts are wrong. That's why we need both layers.
  - Workflow from now on: change one thing (chunking, search, prompt, model) -> run
    lessons 1-3 -> compare with the saved scores -> keep the change only if it helps.""")
