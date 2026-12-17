"""
Automated tests - run them before every deployment:

    python -m pytest stage10 -q

They use a FAKE engine, so they are free, need no API key or internet, and take about a second.
What they check is OUR code: validation, caching, rate limiting, API keys, error handling, streaming.
(The quality of the answers is measured separately - that was Stage 8.)
"""
import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.rag import Chunk, Hit, LLMUnavailable


class FakeEngine:
    def __init__(self, settings):
        self.chunks = [Chunk(0, "Printers", "Toner empty", "PRN-211 means the toner is empty.")]
        self.calls = 0
        self.fail = False

    def retrieve(self, query):
        return [Hit(self.chunks[0], 0.9)], "hybrid"

    def generate(self, prompt):
        self.calls += 1
        if self.fail:
            raise LLMUnavailable("All Gemini models are busy")
        return "Call facilities on extension 2200 [Toner empty]", "fake-model", {}

    def stream(self, prompt):
        self.calls += 1
        for piece in ["Call facilities ", "on extension 2200 ", "[Toner empty]"]:
            yield "fake-model", piece


def make_client(**overrides) -> TestClient:
    settings = Settings(gemini_api_key="unused", log_level="WARNING", **overrides)
    return TestClient(create_app(settings, engine_factory=FakeEngine))


@pytest.fixture
def client():
    with make_client() as c:          # "with" runs the start-up code (creates the engine)
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "chunks": 1, "auth_required": False}


def test_ask_returns_answer_with_sources(client):
    r = client.post("/ask", json={"question": "My printer shows PRN-211"})
    assert r.status_code == 200
    body = r.json()
    assert "2200" in body["answer"]
    assert body["sources"][0]["title"] == "Toner empty"
    assert body["cached"] is False
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_same_question_is_served_from_cache(client):
    client.post("/ask", json={"question": "My printer shows PRN-211"})
    r = client.post("/ask", json={"question": "  my printer shows prn-211?? "})   # same after normalising
    assert r.json()["cached"] is True
    assert client.app.state.engine.calls == 1                                    # LLM called only once
    assert client.get("/stats").json()["cache_hits"] == 1


def test_follow_up_questions_are_not_cached(client):
    history = [{"role": "user", "text": "PRN-211"}, {"role": "assistant", "text": "Toner is empty."}]
    client.post("/ask", json={"question": "who do I call?", "history": history})
    client.post("/ask", json={"question": "who do I call?", "history": history})
    assert client.app.state.engine.calls == 2        # the answer depends on the conversation


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 1001},
                                     {"question": "hi", "history": [{"role": "hacker", "text": "x"}]}])
def test_bad_requests_are_rejected(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_api_key_is_required_when_configured():
    with make_client(app_api_key="s3cret") as c:
        assert c.post("/ask", json={"question": "hi"}).status_code == 401
        assert c.post("/ask", json={"question": "hi"}, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/ask", json={"question": "hi"}, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_rate_limit():
    with make_client(rate_limit_per_minute=2) as c:
        codes = [c.post("/ask", json={"question": f"question {i}"}).status_code for i in range(3)]
        assert codes == [200, 200, 429]


def test_llm_outage_returns_503(client):
    client.app.state.engine.fail = True
    r = client.post("/ask", json={"question": "PRN-211"})
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "60"


def test_stream_sends_sources_tokens_then_done(client):
    with client.stream("POST", "/ask/stream", json={"question": "PRN-211"}) as r:
        text = "".join(r.iter_text())
    events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in text.strip().split("\n\n")]
    names = [e for e, _ in events]
    assert names[0] == "sources" and names[-1] == "done" and names.count("token") == 3
    assert "".join(d for e, d in events if e == "token") == "Call facilities on extension 2200 [Toner empty]"
    # the streamed answer was cached, so /ask now answers instantly
    assert client.post("/ask", json={"question": "PRN-211"}).json()["cached"] is True
