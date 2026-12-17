# Stage 10: Deployment - the RAG as a real web service

Stages 1-9 were scripts you run in a terminal. Stage 10 turns the Stage 7 pipeline
(hybrid search → re-rank → cited Gemini answer) into a **service other people and programs can use**:
an HTTP API, a chat web page, automated tests and a Docker container.

```
 Browser chat page ─┐
 Any program (HTTP) ┼─►  FastAPI  ─►  guards (API key, rate limit) ─► cache? ──yes──► answer (0 API calls)
 curl / Postman ────┘        │                                            │ no
                             │                                            ▼
                     JSON logs, /stats             hybrid search ─► re-rank ─► Gemini (fallback models) ─► answer
```

## Files

| File | What it is |
|---|---|
| `app/config.py` | Settings from environment variables, JSON logging |
| `app/rag.py` | The RAG engine: saved index, hybrid search, re-ranking, Gemini with model fallback |
| `app/guards.py` | Answer cache (TTL + LRU), rate limiter, statistics |
| `app/main.py` | The FastAPI app: endpoints, validation, error handling, streaming |
| `app/static/index.html` | The chat web page |
| `ingest.py` | Builds the vector index (the offline "ingestion" job) |
| `client_demo.py` | How another program calls the API |
| `tests/` | 19 automated tests (free: they use a fake engine, no API key needed) |
| `Dockerfile`, `.dockerignore`, `docker-compose.yml` | Packaging and running it as a container |
| `requirements.txt` | Only the service's packages, with exact versions |

## Run it on your PC

```powershell
cd "D:\RAG System"
.\.venv\Scripts\Activate.ps1
python -m pytest stage10 -q                                   # 1. tests first (about 1 second)
python stage10\ingest.py                                      # 2. build the index (once)
python -m uvicorn app.main:app --app-dir stage10 --port 8000  # 3. start the server
```
Then open:
- **http://localhost:8000** - the chat page
- **http://localhost:8000/docs** - interactive API documentation (try `/ask` from the browser)
- **http://localhost:8000/stats** - questions, cache hit rate, latency, models used

In a second terminal: `python stage10\client_demo.py`. Stop the server with **Ctrl+C**.

## Run it in Docker

```powershell
docker compose -f stage10/docker-compose.yml up -d --build   # build the image and start
docker compose -f stage10/docker-compose.yml logs -f         # watch the JSON logs (Ctrl+C to stop watching)
docker compose -f stage10/docker-compose.yml down            # stop and remove the container
```
Same address: http://localhost:8000. Stop the local server first - both use port 8000.

## The API

| Method + path | Body | Returns |
|---|---|---|
| `GET /health` | - | `{"status": "ok", "chunks": 30, "auth_required": false}` |
| `GET /stats` | - | counters and latency percentiles |
| `POST /ask` | `{"question": "...", "history": [{"role": "user", "text": "..."}]}` | `answer`, `sources`, `model`, `search_mode`, `cached`, `latency_ms`, `request_id` |
| `POST /ask/stream` | same | Server-Sent Events: `sources`, many `token`, then `done` (or `error`) |

```powershell
curl.exe -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"VPN-812\"}'
```

| Status | Meaning |
|---|---|
| 200 | Answer |
| 401 | `APP_API_KEY` is set and the `X-API-Key` header is missing or wrong |
| 422 | Bad request (empty question, more than 1000 characters, unknown role, ...) |
| 429 | Rate limit - too many questions per minute from you (see the `Retry-After` header) |
| 503 | Every Gemini model is busy or out of quota |
| 500 | A bug - the response carries a `request_id` you can find in the logs |

## Settings (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | - | Required |
| `GEMINI_MODEL` | `gemini-3.6-flash` | First model to try; `gemini-3.5-flash` and `gemini-3.1-flash-lite` are the backups |
| `APP_API_KEY` | empty (off) | Require an `X-API-Key` header on `/ask` |
| `RATE_LIMIT_PER_MINUTE` | 10 | Questions per minute per client (0 = no limit) |
| `CACHE_TTL_SECONDS` | 3600 | How long a cached answer stays valid (0 = no cache) |
| `TOP_K` | 3 | Articles sent to the LLM |
| `LOG_LEVEL` | INFO | DEBUG, INFO, WARNING, ERROR |

## What makes this "production" and not a script

1. **Ingestion is separate from serving.** The index is built once and saved. It is rebuilt only when the knowledge base text changes (a hash check), so restarts cost no API calls.
2. **Slow things load at start-up,** not on the first user's request.
3. **Input validation.** Pydantic rejects bad requests before any money is spent.
4. **Caching.** A repeated question is answered in about 1 ms with no API call. Follow-ups are never cached, because their answer depends on the conversation.
5. **Rate limiting and an optional API key** protect your quota and your bill.
6. **Graceful degradation.** Embeddings down → keyword search only. A model out of quota → the next model (and the failed one is retried an hour later, because quotas reset).
7. **Structured JSON logs with a request ID** on every line, and `/stats` for monitoring.
8. **Errors never leak internals.** The user gets a `request_id`; the full error is in the log.
9. **Tests** that run for free, in about a second, before every deployment.
10. **Docker.** The same image runs on any machine: pinned versions, non-root user, health check, the model downloaded at build time, and the API key passed in at runtime, never baked into the image.

## Honest limits of this version

- **Cache, rate limiter and stats live in one process's memory.** With several servers (or `--workers 4`) each would have its own. Real deployments move them to **Redis**.
- **Behind a proxy or load balancer,** every request comes from the proxy's address, so the rate limiter must read `X-Forwarded-For` instead (`uvicorn --proxy-headers`).
- **No user accounts.** The single API key suits a team tool; a public app needs real login (OAuth).
- **Privacy.** The logs record which articles were used, not the question text. If you log questions, treat the logs as personal data.
- **The free Gemini tier** (about 20 answers per model per day) is for learning only. A real service needs billing turned on - and then the Gemini terms also stop allowing Google to use your users' questions to improve its products.

## Where to deploy it next

The Docker image runs unchanged on any container platform: **Google Cloud Run** (scales to zero, pay per request, a good fit with Gemini), AWS App Runner / ECS, Azure Container Apps, Fly.io, Render, or your own server with `docker compose`. On each one you set `GEMINI_API_KEY` as a **secret** in the platform's settings.
