"""Unit tests for the retrieval pieces that need no API: chunking, tokenizer, BM25, RRF, prompts."""
from app.config import Settings
from app.guards import AnswerCache, normalize
from app.rag import BM25, Chunk, Hit, build_prompt, load_chunks, rrf, search_query, tokenize

KB = Settings(gemini_api_key="unused").kb_path.read_text(encoding="utf-8")


def test_knowledge_base_has_30_articles():
    chunks = load_chunks(KB)
    assert len(chunks) == 30
    assert all(c.text.startswith(f"[{c.section} > {c.title}]") for c in chunks)


def test_tokenizer_keeps_error_codes_whole_and_split():
    assert tokenize("Error VPN-812 again") == ["error", "vpn-812", "vpn", "812", "again"]


def test_bm25_finds_the_exact_error_code():
    chunks = load_chunks(KB)
    best_id, _ = BM25([c.text for c in chunks]).search("PRN-211", k=1)[0]
    assert chunks[best_id].title == "Toner empty"


def test_rrf_rewards_items_found_by_both_searches():
    fused = rrf([[(1, 0.9), (2, 0.8)], [(2, 15.0), (3, 9.0)]])
    assert fused[0][0] == 2


def test_short_follow_up_borrows_the_previous_question():
    history = [{"role": "user", "text": "My Latitude 7440 battery dies fast"}]
    assert search_query("how do I fix that?", history) == "My Latitude 7440 battery dies fast how do I fix that?"
    assert search_query("What is the guest Wi-Fi password for visitors?", history).startswith("What")


def test_prompt_contains_context_and_question():
    hit = Hit(Chunk(0, "Printers", "Toner empty", "PRN-211 ..."), 0.9)
    prompt = build_prompt("PRN-211?", [hit], [])
    assert '<article title="Toner empty">' in prompt and prompt.endswith("Question: PRN-211?")


def test_cache_normalising_and_expiry():
    assert normalize("  How do I reset my PASSWORD?? ") == "how do i reset my password"
    cache = AnswerCache(ttl_seconds=0, max_items=10)       # ttl 0 = caching switched off
    cache.set("k", {"a": 1})
    assert cache.get("k") is None
