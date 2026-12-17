"""
The RAG engine behind the web service - the Stage 7 pipeline, made production-ready:

  question ─► hybrid search (Gemini vectors + BM25, merged with RRF) ─► re-rank (local) ─► Gemini answer

What changed compared with the learning scripts:
  * The vector index is built ONCE and saved to disk (index/). It is rebuilt only when the
    knowledge base text changes (checked with a hash) - restarts cost no embedding calls.
  * Everything slow is loaded at start-up (index, BM25, re-ranker), not on the first request.
  * Graceful degradation: if Gemini embeddings fail, search falls back to BM25 alone
    instead of returning an error.
  * A model that runs out of quota is skipped for one hour, not forever - a server runs
    for days, and the free-tier quota resets daily.
  * Errors become clear exceptions (LLMUnavailable) that the API turns into HTTP 503.
"""
import hashlib
import json
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .config import Settings, log_event

log = logging.getLogger("rag")

SYSTEM = """You are ACME's IT helpdesk assistant.
Answer ONLY from the articles inside <context>. After each fact, cite the article title in
square brackets, e.g. [Toner empty]. Keep answers short and practical.
If the articles do not contain the answer, say you don't know and suggest calling the IT
helpdesk on extension 4357. Never invent policies, numbers or steps."""


class LLMUnavailable(Exception):
    """Every Gemini model is busy or out of quota."""


@dataclass
class Chunk:
    id: int
    section: str
    title: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


# ---------------------------------------------------------------- chunking (Stage 6's best strategy)
def load_chunks(markdown: str) -> list[Chunk]:
    """One chunk per '###' article, prefixed with '[Section > Title]'."""
    chunks: list[Chunk] = []
    section, title, lines = "", "", []

    def flush():
        body = " ".join(l.strip() for l in lines if l.strip())
        if title and body:
            chunks.append(Chunk(len(chunks), section, title, f"[{section} > {title}]\n{body}"))

    for line in markdown.splitlines():
        if line.startswith("### "):
            flush(); title, lines = line[4:].strip(), []
        elif line.startswith("## "):
            flush(); section, title, lines = line[3:].strip(), "", []
        elif not line.startswith("# "):
            lines.append(line)
    flush()
    return chunks


# ---------------------------------------------------------------- BM25 keyword search (Stage 7)
STOPWORDS = set("""a an the and or but if is are was were be been am i me my we our you your it its
this that these those to of in on at for with from by as what which who how when where why do does
did can could should would will shall may might must have has had not no so than then there their
they them he she his her get got any some all about into up out just""".split())


def tokenize(text: str) -> list[str]:
    tokens = []
    for t in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower()):
        tokens.append(t)
        if "-" in t:
            tokens.extend(t.split("-"))
    return [t for t in tokens if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.tf = [Counter(d) for d in self.docs]
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        n = len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = np.zeros(len(self.docs))
        for word in tokenize(query):
            if word not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                if tf[word]:
                    norm = 1 - self.b + self.b * len(self.docs[i]) / self.avg_len
                    scores[i] += self.idf[word] * tf[word] * (self.k1 + 1) / (tf[word] + self.k1 * norm)
        best = [i for i in np.argsort(scores)[::-1] if scores[i] > 0][:k]
        return [(int(i), float(scores[i])) for i in best]


def rrf(result_lists: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    points: dict[int, float] = {}
    for results in result_lists:
        for rank, (cid, _) in enumerate(results, start=1):
            points[cid] = points.get(cid, 0.0) + 1 / (k + rank)
    return sorted(points.items(), key=lambda x: x[1], reverse=True)


def build_prompt(question: str, hits: list[Hit], history: list[dict]) -> str:
    context = "\n\n".join(f"<article title=\"{h.chunk.title}\">\n{h.chunk.text}\n</article>" for h in hits)
    convo = "".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['text'][:500]}\n"
                    for t in history[-6:])
    convo = f"<conversation_so_far>\n{convo}</conversation_so_far>\n\n" if convo else ""
    return f"<context>\n{context}\n</context>\n\n{convo}Question: {question}"


def search_query(question: str, history: list[dict]) -> str:
    """A follow-up like 'how do I fix that?' finds nothing on its own. Stage 7 asked the LLM to
    rewrite it (one extra call per question). Cheaper: add the previous user question to the
    search text when the new one is short."""
    previous = [t["text"] for t in history if t["role"] == "user"]
    if previous and len(question.split()) <= 6:
        return f"{previous[-1]} {question}"
    return question


# ---------------------------------------------------------------- the engine
class RagEngine:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in D:\\RAG System\\.env or pass it to Docker)")
        from google import genai
        self.s = settings
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.chunks = load_chunks(settings.kb_path.read_text(encoding="utf-8"))
        self.texts = [c.text for c in self.chunks]
        self.bm25 = BM25(self.texts)
        self.vectors = self._load_or_build_index()
        self._ranker = self._load_ranker()
        self._out_of_quota: dict[str, float] = {}       # model -> time it ran out
        log_event(log, "engine ready", chunks=len(self.chunks), models=settings.chat_models)

    # ---------- start-up
    def _load_or_build_index(self) -> np.ndarray:
        kb_hash = hashlib.sha256(json.dumps(self.texts).encode()).hexdigest()
        meta_file, vec_file = self.s.index_dir / "meta.json", self.s.index_dir / "vectors.npy"
        if meta_file.exists() and vec_file.exists():
            meta = json.loads(meta_file.read_text())
            if meta.get("kb_hash") == kb_hash and meta.get("model") == self.s.embed_model:
                log_event(log, "index loaded from disk", path=str(vec_file))
                return np.load(vec_file)
        log_event(log, "building index", chunks=len(self.texts))
        vectors = self._embed(self.texts, "RETRIEVAL_DOCUMENT")
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.s.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(vec_file, vectors)
        meta_file.write_text(json.dumps({"kb_hash": kb_hash, "model": self.s.embed_model,
                                         "chunks": len(self.texts), "built": time.strftime("%Y-%m-%d %H:%M:%S")}))
        return vectors

    def _load_ranker(self):
        from flashrank import Ranker
        return Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(self.s.models_dir), log_level="WARNING")

    # ---------- retrieval
    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import errors, types
        out = []
        for start in range(0, len(texts), 50):
            batch = texts[start:start + 50]
            for attempt in range(3):
                try:
                    r = self.client.models.embed_content(
                        model=self.s.embed_model, contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.s.embed_dim))
                    out.extend(e.values for e in r.embeddings)
                    break
                except errors.APIError as e:
                    if e.code not in (429, 503) or attempt == 2:
                        raise
                    m = re.search(r"retry in ([\d.]+)s", str(e))
                    time.sleep(float(m.group(1)) + 2 if m else 20)
        return np.array(out)

    def retrieve(self, query: str) -> tuple[list[Hit], str]:
        """Returns (hits, mode). mode = 'hybrid' normally, 'keyword-only' if embeddings failed."""
        keyword = self.bm25.search(query, k=20)
        try:
            q = self._embed([query], "RETRIEVAL_QUERY")[0]
            scores = self.vectors @ (q / np.linalg.norm(q))
            vector = [(int(i), float(scores[i])) for i in np.argsort(scores)[::-1][:20]]
            candidates, mode = rrf([vector, keyword])[:10], "hybrid"
        except Exception as e:                        # graceful degradation
            log.warning("embedding failed, using keyword search only: %s", str(e)[:200])
            candidates, mode = keyword[:10], "keyword-only"
        if not candidates:
            return [], mode
        from flashrank import RerankRequest
        passages = [{"id": cid, "text": self.texts[cid]} for cid, _ in candidates]
        ranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))[: self.s.top_k]
        return [Hit(self.chunks[int(r["id"])], float(r["score"])) for r in ranked], mode

    # ---------- generation
    def _models(self) -> list[str]:
        now = time.time()
        return [m for m in self.s.chat_models if now - self._out_of_quota.get(m, 0) > 3600]

    def _config(self):
        from google.genai import types
        return types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=2000)

    def _failed(self, model: str, e: Exception) -> None:
        code = getattr(e, "code", None)
        if code == 429:
            self._out_of_quota[model] = time.time()
        log.warning("model %s failed (%s), trying the next one", model, code)

    def generate(self, prompt: str) -> tuple[str, str, dict]:
        """-> (answer text, model used, token usage)"""
        from google.genai import errors
        for model in self._models():
            try:
                r = self.client.models.generate_content(model=model, contents=prompt, config=self._config())
                u = r.usage_metadata
                usage = {"input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count} if u else {}
                return r.text or "", model, usage
            except errors.APIError as e:
                if e.code not in (429, 500, 503):
                    raise
                self._failed(model, e)
        raise LLMUnavailable("All Gemini models are busy or out of quota. Please try again later.")

    def stream(self, prompt: str) -> Iterator[tuple[str, str]]:
        """Yields (model, text piece). Falls back to the next model only if the stream fails
        BEFORE the first piece - after that the user has already seen part of the answer."""
        from google.genai import errors
        for model in self._models():
            started = False
            try:
                for piece in self.client.models.generate_content_stream(
                        model=model, contents=prompt, config=self._config()):
                    if piece.text:
                        started = True
                        yield model, piece.text
                return
            except errors.APIError as e:
                if started or e.code not in (429, 500, 503):
                    raise
                self._failed(model, e)
        raise LLMUnavailable("All Gemini models are busy or out of quota. Please try again later.")
