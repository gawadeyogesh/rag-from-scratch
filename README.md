# RAG from Scratch

Learning **Retrieval-Augmented Generation (RAG)** step by step in Python, using **Google Gemini**: from Python and LLM basics, through embeddings and semantic search, to a working RAG pipeline.

## What is RAG?

An LLM on its own answers from memory (a closed-book exam). RAG first **retrieves** the relevant pieces of your own documents and gives them to the LLM (an open-book exam). The answers are grounded in your data, cite their sources, and say "I don't know" instead of hallucinating.

```
Question ──► Embed ──► Find similar chunks ──► Prompt = Question + Chunks ──► LLM ──► Answer
```

## Roadmap

| Stage | Topic | Status |
|---|---|---|
| 1 | Python basics, APIs, pip, virtual environments | ✅ Done |
| 2 | LLM basics with Gemini: prompts, tokens, chat, streaming | ✅ Done |
| 3 | Embeddings, cosine similarity, semantic search, in-memory mini RAG | ✅ Done |
| 4 | Vector databases: ChromaDB in depth + FAISS, Qdrant, LanceDB, SQLite-vec, pgvector compared | ✅ Done |
| 5 | Full RAG: chat with your PDFs (page citations, re-indexing, follow-up questions, streaming) | ✅ Done |
| 6 | Chunking strategies (6 compared and measured), metadata, parent-child retrieval | ✅ Done |
| 7 | Advanced retrieval: BM25, hybrid search (RRF), re-ranking, query rewriting (multi-query, HyDE) | ✅ Done |
| 8 | Evaluation: golden set, retrieval metrics, code checks, LLM-as-a-judge, testing the judge | ✅ Done |
| 9 | Advanced RAG: agentic RAG (tool calling), GraphRAG (knowledge graph), multimodal RAG (images) | ✅ Done |
| 10 | Deployment: FastAPI web service, chat page, streaming, caching, rate limiting, JSON logs, tests, Docker | ✅ Done |

## Project structure

```
stage1/   Python basics, HTTP APIs, keeping secrets in .env
stage2/   Gemini API: first call, system prompts, tokens & cost, chat memory, streaming, grounded answers
stage3/   Embeddings, cosine similarity, semantic vs keyword search, mini RAG pipeline
stage4/   ChromaDB vector database: basics, persistence, metadata filters, update/delete, RAG over .txt files
stage4/vector_databases/   The same RAG data in 7 vector databases, plus a comparison and a guide
stage5/   Chat with your PDFs: PDF loading, chunking with overlap, smart re-indexing, query rewriting, cited streaming answers
stage6/   Chunking strategies (fixed, recursive, sentences, markdown, contextual, semantic) with Hit@k/MRR, metadata, parent-child
stage7/   Advanced retrieval on an IT helpdesk KB: BM25 from scratch, hybrid search with RRF, local cross-encoder re-ranking, multi-query and HyDE, full pipeline chat
stage8/   Evaluation of the Stage 7 RAG: golden set, Hit@k/Recall/Precision/MRR/nDCG, code checks, LLM judge (faithfulness, relevance, correctness), RAG vs closed book, planted-mistake judge test
stage9/   Advanced RAG: an agent that decides when/what to search (Gemini function calling), GraphRAG with networkx, multimodal RAG over images
stage10/  Deployment: the RAG as a FastAPI service with a chat page, streaming, cache, rate limit, API key, JSON logs, tests and Docker (see stage10/README.md)
```

> **Gemini free tier limits:** about 20 chat requests per day per model, and 100 embedded texts per minute. The code retries embeddings automatically and switches to a backup chat model when one runs out of quota.

## Setup (Windows / PowerShell)

```powershell
git clone <this-repo-url>
cd rag-from-scratch
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your key in .env
```

Get a free Gemini API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

## Run

```powershell
python stage2\00_list_models.py          # check your key works
python stage3\04_mini_rag_in_memory.py   # chat with the mini RAG
python stage4\05_rag_with_chroma.py      # RAG over the .txt files in stage4\data, stored in ChromaDB
python stage4\vector_databases\compare_all.py   # the same RAG in 7 vector databases
python stage5\04_chat_with_pdfs.py       # chat with every PDF in stage5\pdfs (drop in your own!)
python stage6\02_compare_retrieval.py    # which chunking strategy retrieves best?
python stage7\02_hybrid_search.py        # vector vs BM25 vs hybrid, measured
python stage7\05_advanced_rag_chat.py    # rewrite -> hybrid search -> re-rank -> cited answer
python stage8\02_generate_answers.py     # run the RAG on the golden set and save the answers
python stage8\03_judge_answers.py        # score them: code checks + LLM judge
python stage9\01_agentic_rag.py          # an agent that plans its own searches and tool calls
python -m pytest stage10 -q              # Stage 10 tests (free, no API key needed)
python -m uvicorn app.main:app --app-dir stage10 --port 8000   # the web service -> open http://localhost:8000
```

Run the Stage 10 service in Docker: `docker compose -f stage10/docker-compose.yml up -d --build`.

The server databases (pgvector, Qdrant server) need Docker: `docker compose -f stage4\vector_databases\docker-compose.yml up -d`.

## Tech

Python 3.12 · [google-genai](https://pypi.org/project/google-genai/) · `gemini-3.6-flash` (chat) · `gemini-embedding-001` (embeddings) · NumPy · ChromaDB · FAISS · Qdrant · LanceDB · sqlite-vec · PostgreSQL + pgvector · Docker · pypdf · FlashRank (local re-ranker) · networkx · Pillow · FastAPI · Uvicorn · pytest
