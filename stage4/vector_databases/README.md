# Vector databases for RAG: a hands-on comparison

The same 15 chunks, the same Gemini vectors and the same questions, stored in 7 different databases.
Every `db_*.py` file has the same two methods, `index()` and `search()`, so you can see that **only the storage layer changes**. The RAG logic stays the same.

## Run it

```powershell
# Local databases (no server needed)
python stage4\vector_databases\db_faiss.py
python stage4\vector_databases\db_chroma.py
python stage4\vector_databases\db_qdrant.py
python stage4\vector_databases\db_lancedb.py
python stage4\vector_databases\db_sqlite_vec.py

# Server databases (need Docker)
docker compose -f stage4\vector_databases\docker-compose.yml up -d
python stage4\vector_databases\db_pgvector.py
python stage4\vector_databases\db_qdrant.py --server     # dashboard: http://localhost:6333/dashboard

# All of them side by side
python stage4\vector_databases\compare_all.py

# Stop the Docker databases when done
docker compose -f stage4\vector_databases\docker-compose.yml down
```

## The 3 kinds of vector storage

| Kind | Runs where | Examples | Good for |
|---|---|---|---|
| **Library** | Inside your Python process, in RAM | FAISS | Fastest raw search, research, building blocks |
| **Embedded database** | Inside your app, saves to a folder or file | ChromaDB, LanceDB, Qdrant local, SQLite + sqlite-vec | Learning, prototypes, desktop apps, small to medium production |
| **Server or cloud database** | Separate server (Docker or managed cloud) | pgvector, Qdrant, Milvus, Weaviate, Pinecone, Elasticsearch, MongoDB Atlas, Redis | Many users, many apps, big data, high availability |

## Databases covered hands-on in this folder

| Database | Type | Strengths | Limits |
|---|---|---|---|
| **FAISS** | Library (Meta) | Extremely fast; many index types (Flat, IVF, HNSW, PQ) | Vectors only: you store the text and metadata yourself; no filters; manual save and load |
| **ChromaDB** | Embedded / server | Easiest API, metadata filters, update and delete | Mostly single-machine |
| **Qdrant** | Embedded / server / cloud | Same code from laptop to cluster; strong filtering; Rust, fast | Server mode needs Docker or the cloud for production |
| **LanceDB** | Embedded (columnar files) | No server, handles very large datasets on disk or S3, table-like API | Younger ecosystem |
| **SQLite + sqlite-vec** | Extension inside SQLite | One `.db` file, plain SQL, JOIN text and vectors | Brute-force search: best below ~100k vectors |
| **PostgreSQL + pgvector** | Postgres extension (server) | Use your existing Postgres; full SQL, transactions, backups; HNSW index | Needs a Postgres server |

## Other popular databases (need a server or cloud account)

| Database | Type | Notes |
|---|---|---|
| **Pinecone** | Fully managed cloud | Zero operations, serverless; needs an account; pay as you grow |
| **Weaviate** | Open source / cloud | Built-in hybrid search (keyword + vector), modules for embedding |
| **Milvus / Zilliz Cloud** | Open source / cloud | Built for billions of vectors; Milvus Lite has no Windows version, so use Docker or Zilliz Cloud |
| **Elasticsearch / OpenSearch** | Search engine | Great if you already use it; strong keyword + vector hybrid search |
| **MongoDB Atlas Vector Search** | Document database (cloud) | Vectors next to your app's documents |
| **Redis** | In-memory database | Very low latency; good for caching and real-time apps |
| **Azure AI Search / Vertex AI Vector Search / Amazon OpenSearch** | Cloud-provider services | Best when you're already on that cloud |

## Which one should I use?

| Your situation | Pick |
|---|---|
| Learning, notebooks, first projects | **ChromaDB** |
| Small app, desktop or mobile, want one file | **SQLite + sqlite-vec** or **LanceDB** |
| Your app already uses PostgreSQL | **pgvector** |
| Serious production, self-hosted, need filters | **Qdrant** (or Milvus at very large scale) |
| Don't want to run any servers | **Pinecone** (or Qdrant Cloud / Zilliz Cloud) |
| Need keyword + vector hybrid search | **Weaviate**, **Elasticsearch / OpenSearch**, Qdrant |
| Maximum raw speed inside your own code | **FAISS** |

## Key ideas

- **Same vectors give the same answers.** Every database here returns identical results with identical similarity scores. You choose a database for scale, features and operations, not for answer quality.
- **Exact vs. approximate search.** FAISS `IndexFlatIP` and sqlite-vec compare against every vector, which is exact but slower at scale. HNSW indexes (Chroma, Qdrant, pgvector) jump through a graph, which is approximate but very fast on millions of vectors.
- **Distance vs. similarity.** Chroma, LanceDB, sqlite-vec and pgvector return cosine distance, while Qdrant and FAISS (on normalised vectors) return similarity. `similarity = 1 - distance`.
- **Metadata matters.** Libraries like FAISS store only vectors. Databases also keep the text and metadata, which you need for filters and citations.
