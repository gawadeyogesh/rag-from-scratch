"""
Small building blocks that make the service cheaper and safer:

  AnswerCache  - the same question asked twice is answered from memory: 0 API calls, ~1 ms
  RateLimiter  - each client may send N questions per minute (protects your Gemini quota)
  Stats        - simple counters for the /stats page (requests, cache hits, latency, models)

They all live in this process's memory, which is fine for ONE server process. With several
servers or workers you would move them to a shared store such as Redis.
"""
import re
import threading
import time
from collections import Counter, OrderedDict, defaultdict, deque


def normalize(question: str) -> str:
    """'  How do I reset my PASSWORD?? ' and 'how do i reset my password' -> same cache key."""
    return re.sub(r"\s+", " ", re.sub(r"[?!.\s]+$", "", question.strip().lower()))


class AnswerCache:
    """Least-recently-used cache whose entries expire after ttl seconds.
    Expiry matters: when the knowledge base changes, old answers must not live forever."""

    def __init__(self, ttl_seconds: int, max_items: int):
        self.ttl, self.max_items = ttl_seconds, max_items
        self._data: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stored_at, value = item
            if time.time() - stored_at > self.ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)           # mark as recently used
            return value

    def set(self, key: str, value: dict) -> None:
        if self.ttl <= 0:
            return
        with self._lock:
            self._data[key] = (time.time(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)    # drop the least recently used

    def __len__(self) -> int:
        return len(self._data)


class RateLimiter:
    """Sliding window: remember the times of each client's recent requests."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str) -> int:
        """Returns 0 if allowed, otherwise the seconds to wait."""
        if self.per_minute <= 0:
            return 0
        now = time.time()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return int(60 - (now - hits[0])) + 1
            hits.append(now)
            return 0


class Stats:
    def __init__(self):
        self.started = time.time()
        self.questions = 0
        self.cache_hits = 0
        self.errors = 0
        self.latencies_ms: deque = deque(maxlen=200)
        self.models: Counter = Counter()
        self.search_modes: Counter = Counter()
        self._lock = threading.Lock()

    def record(self, latency_ms: float, model: str | None = None, cached: bool = False,
               mode: str | None = None, error: bool = False) -> None:
        with self._lock:
            self.questions += 1
            self.cache_hits += cached
            self.errors += error
            if not error:
                self.latencies_ms.append(latency_ms)
            if model:
                self.models[model] += 1
            if mode:
                self.search_modes[mode] += 1

    def snapshot(self) -> dict:
        with self._lock:
            lat = sorted(self.latencies_ms)
            pct = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))]) if lat else None
            return {
                "uptime_seconds": round(time.time() - self.started),
                "questions": self.questions,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(self.cache_hits / self.questions, 2) if self.questions else 0,
                "errors": self.errors,
                "latency_ms_p50": pct(0.5),
                "latency_ms_p95": pct(0.95),
                "models_used": dict(self.models),
                "search_modes": dict(self.search_modes),
            }
