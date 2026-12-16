"""
Shared code for Stage 8 (evaluation).
We evaluate the Stage 7 helpdesk RAG, so its search code is reused from stage7\\common.py.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "stage7"))
import common as rag  # noqa: E402  (Stage 7: CHUNKS, hybrid_search, rerank, generate, ...)

GOLDEN = json.loads((HERE / "golden_set.json").read_text(encoding="utf-8"))
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TITLE = {c["id"]: c["title"] for c in rag.CHUNKS}


# ---------------------------------------------------------------- retrieval metrics
def hit_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """1 if ANY relevant article is in the top k, else 0."""
    return float(any(t in relevant for t in retrieved[:k]))


def recall_at_k(retrieved, relevant, k) -> float:
    """What share of ALL relevant articles did we find in the top k?"""
    return sum(t in retrieved[:k] for t in relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k) -> float:
    """What share of the top k results are relevant? (low = the LLM gets noise)"""
    return sum(t in relevant for t in retrieved[:k]) / k


def reciprocal_rank(retrieved, relevant) -> float:
    """1/position of the FIRST relevant article (1st -> 1.0, 2nd -> 0.5, 3rd -> 0.33 ...)."""
    for pos, t in enumerate(retrieved, start=1):
        if t in relevant:
            return 1 / pos
    return 0.0


def ndcg_at_k(retrieved, relevant, k) -> float:
    """Like MRR but rewards finding ALL relevant articles near the top (1.0 = perfect order)."""
    dcg = sum(1 / math.log2(pos + 1) for pos, t in enumerate(retrieved[:k], start=1) if t in relevant)
    ideal = sum(1 / math.log2(pos + 1) for pos in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


# ---------------------------------------------------------------- the RAG system under test
SYSTEM = """You are ACME's IT helpdesk assistant.
Answer ONLY from the articles inside <context>. Be short and practical.
After each fact, cite the article title in square brackets, e.g. [Password reset].
If the articles do not contain the answer, say "I don't know" and suggest calling the helpdesk."""


def retrieve(question: str, k: int = 3) -> list[int]:
    candidates = [cid for cid, _ in rag.hybrid_search(question, k=10)]
    return [cid for cid, _ in rag.rerank(question, candidates, k=k)]


def answer_with_rag(question: str, k: int = 3) -> dict:
    ids = retrieve(question, k)
    context = "\n\n".join(f"<article title=\"{TITLE[i]}\">\n{rag.TEXTS[i]}\n</article>" for i in ids)
    text = rag.generate(f"<context>\n{context}\n</context>\n\nQuestion: {question}", system=SYSTEM).text
    return {"contexts": [rag.TEXTS[i] for i in ids], "titles": [TITLE[i] for i in ids], "answer": text.strip()}


def answer_without_rag(question: str) -> dict:
    """'Closed book': the same LLM with NO retrieved articles - the baseline to beat."""
    text = rag.generate(f"You are ACME's IT helpdesk assistant. Answer briefly.\n\nQuestion: {question}").text
    return {"contexts": [], "titles": [], "answer": text.strip()}


# ---------------------------------------------------------------- cheap checks in code (free)
import re  # noqa: E402

DECLINE = re.compile(r"\b(don't know|do not know|not (?:in|found in) the|no information|couldn't find)\b", re.I)


def code_checks(record: dict, golden: dict) -> dict:
    """Rules that need no LLM. Run these first: they are free, instant and never 'moody'."""
    cited = re.findall(r"\[([^\]]+)\]", record["answer"])
    declined = bool(DECLINE.search(record["answer"]))
    should_decline = not golden["relevant"]
    return {
        "has_citation": bool(cited) or declined,                       # facts must be cited
        "citations_valid": all(c in record["titles"] for c in cited),   # no invented sources
        "decline_ok": declined == should_decline,                       # 'I don't know' exactly when right
    }


# ---------------------------------------------------------------- LLM-as-a-judge
from pydantic import BaseModel  # noqa: E402


class Verdict(BaseModel):
    id: int
    faithfulness: int          # 1-5: is EVERY claim supported by the context?
    unsupported_claims: list[str]
    relevance: int             # 1-5: does it answer the question that was asked?
    correctness: int           # 1-5: does it match the reference answer?
    reason: str


JUDGE_RULES = """You are a strict evaluator of a company IT helpdesk assistant.
For EACH item, score 1-5 (5 = best):
- faithfulness: every claim in ANSWER is supported by CONTEXT. List each unsupported
  claim in unsupported_claims. If CONTEXT is empty, any specific company fact
  (numbers, names, procedures) is unsupported. "I don't know" is fully faithful (5).
- relevance: ANSWER addresses the QUESTION directly, without padding.
- correctness: ANSWER agrees with REFERENCE. If REFERENCE says the answer is not in the
  knowledge base, a clear "I don't know" scores 5 and any invented answer scores 1.
reason: one short sentence. Judge only what is written; do not reward length."""


def judge(records: list[dict]) -> list[dict]:
    """Judge ALL answers in ONE Gemini call (saves free-tier quota).
    For high-stakes evaluation, judging one item per call is more reliable."""
    gold = {g["id"]: g for g in GOLDEN}
    items = []
    for r in records:
        ctx = "\n".join(f"- {c}" for c in r["contexts"]) or "(empty - no documents were given)"
        items.append(f"### ITEM id={r['id']}\nQUESTION: {r['question']}\nCONTEXT:\n{ctx}\n"
                     f"ANSWER: {r['answer']}\nREFERENCE: {gold[r['id']]['reference_answer']}")
    response = rag.generate("\n\n".join(items), system=JUDGE_RULES,
                            response_mime_type="application/json", response_schema=list[Verdict])
    return [v.model_dump() for v in response.parsed]


def save(name: str, data) -> None:
    (RESULTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
