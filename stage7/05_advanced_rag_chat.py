"""
Lesson 5 - The full advanced RAG pipeline: chat with the IT helpdesk

Every question goes through:
  1. TRANSFORM : 1 LLM call -> a stand-alone question (uses chat history for follow-ups)
                 + 2 rephrasings in IT words
  2. HYBRID    : vector + BM25 search for each version, fused with RRF   (no LLM)
  3. RE-RANK   : the local cross-encoder puts the candidates in order; keep the best 3 (no LLM)
  4. ANSWER    : 1 LLM call, answers only from those chunks, with [article] citations,
                 or says "I don't know" when they don't contain the answer
So a normal turn costs 2 Gemini calls.

Why no score cut-off? This small re-ranker is good at ORDER, but its raw scores swing
with wording: 'laptop battery drains fast' -> 0.98, 'premature battery depletion on my
laptop' -> 0.001, for the SAME correct article. A fixed threshold would throw away
right answers, so the LLM (told to answer only from the context) makes the final call.
Bigger re-rankers have steadier scores; measure before you trust a threshold.

Commands: /debug (show retrieval on/off), /quit
Run: python stage7\05_advanced_rag_chat.py
"""
from pydantic import BaseModel

from common import CHUNKS, TEXTS, generate, hybrid_search, rerank, rrf

TOP_K = 3


class SearchPlan(BaseModel):
    standalone_question: str
    rephrasings: list[str]


def plan_search(question: str, history: list[tuple[str, str]]) -> SearchPlan:
    past = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:]) or "(none)"
    response = generate(
        f"Chat history:\n{past}\n\nNew user message: {question}\n\n"
        "1. Rewrite the new message as a stand-alone question (resolve 'it', 'that', etc. "
        "using the history). Keep any error codes exactly as written.\n"
        "2. Give 2 rephrasings of that question using typical IT helpdesk words.",
        response_mime_type="application/json", response_schema=SearchPlan)
    return response.parsed


def retrieve(plan: SearchPlan) -> list[tuple[int, float]]:
    queries = [plan.standalone_question, *plan.rephrasings[:2]]
    fused = rrf([hybrid_search(q, k=10) for q in queries])[:10]
    candidates = [cid for cid, _ in fused]
    # Re-rank against EVERY version of the question; each chunk keeps its best score.
    # (The user's own words may be odd - 'notebook dies' - while a rephrasing nails it.)
    best: dict[int, float] = {}
    for q in queries:
        for cid, score in rerank(q, candidates, k=len(candidates)):
            best[cid] = max(best.get(cid, 0.0), score)
    return sorted(best.items(), key=lambda x: x[1], reverse=True)[:TOP_K]


SYSTEM = """You are ACME's IT helpdesk assistant.
Answer ONLY from the articles inside <context>. Be short and practical (steps if useful).
After each fact, cite the article title in square brackets, e.g. [Password reset].
If the articles do not contain the answer, say you don't know and suggest calling the helpdesk."""


def answer(question: str, hits: list[tuple[int, float]]) -> str:
    context = "\n\n".join(f"<article title=\"{CHUNKS[cid]['title']}\">\n{TEXTS[cid]}\n</article>"
                          for cid, _ in hits)
    response = generate(f"<context>\n{context}\n</context>\n\nQuestion: {question}", system=SYSTEM)
    return response.text.strip()


def main():
    print("ACME IT Helpdesk (advanced RAG). Commands: /debug, /quit\n")
    history: list[tuple[str, str]] = []
    debug = True
    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            break
        if not question:
            continue
        if question == "/quit":
            break
        if question == "/debug":
            debug = not debug
            print(f"   (debug {'on' if debug else 'off'})\n")
            continue

        plan = plan_search(question, history)
        hits = retrieve(plan)
        if debug:
            print(f"   search as : {plan.standalone_question}")
            print(f"   also      : {' | '.join(plan.rephrasings[:2])}")
            for cid, score in hits:
                print(f"   context   : {score:.3f}  {CHUNKS[cid]['title']}")

        reply = answer(plan.standalone_question, hits)
        print(f"\nAssistant: {reply}\n")
        history.append((question, reply))


if __name__ == "__main__":
    main()
