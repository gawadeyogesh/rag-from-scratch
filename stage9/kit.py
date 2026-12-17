"""
Shared setup for Stage 9 (advanced RAG). Reuses the Stage 7 IT-helpdesk knowledge base and
its search (hybrid + re-rank), and adds `call_model()` for multi-turn / tool / image requests.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "stage7"))
import common as rag  # noqa: E402  (CHUNKS, TEXTS, hybrid_search, rerank, embed, generate ...)
from google.genai import errors, types  # noqa: E402

TITLE = {c["id"]: c["title"] for c in rag.CHUNKS}


def search_kb(query: str, k: int = 3) -> list[int]:
    """Stage 7's best retrieval: hybrid search -> local re-ranker -> top k chunk ids."""
    candidates = [cid for cid, _ in rag.hybrid_search(query, k=10)]
    return [cid for cid, _ in rag.rerank(query, candidates, k=k)]


def call_model(contents, config: types.GenerateContentConfig) -> types.GenerateContentResponse:
    """Like rag.generate(), but takes a full conversation (list of Content) and any config
    (tools, images ...). Falls back to the next model on 429 (quota) / 503 (busy)."""
    last_error = None
    for model in rag.CHAT_MODELS:
        if model in rag._out_of_quota:
            continue
        try:
            return rag.gemini.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code not in (429, 503):
                raise
            if e.code == 429:
                rag._out_of_quota.add(model)
            print(f"   [{model}: {'daily quota used up' if e.code == 429 else 'busy'} - using next model]",
                  flush=True)
            last_error = e
    raise last_error or RuntimeError("All Gemini models are out of quota for today - try again tomorrow.")
