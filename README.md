# Local Document QA

A local-first Retrieval-Augmented Generation (RAG) API with role-based access control (RBAC), hybrid vector + full-text search, and grounded citations—running entirely on Docker Compose without external API keys.

## Architecture

- **API:** FastAPI (`app/main.py`) with JWT authentication (`HS256`) and pre-filtered RBAC (`public` vs. `admin`).
- **Database:** PostgreSQL 16 with `pgvector` for dense cosine similarity search and `tsvector` + GIN indexes for keyword search, combined via Reciprocal Rank Fusion (RRF) in `hybrid` mode.
- **Embeddings & LLM:** Local Ollama instance running `nomic-embed-text` (768-dim embeddings) and `llama3.2:3b` (answer generation).
- **Orchestration:** Docker Compose (`db`, `ollama`, `api`).
```mermaid
flowchart LR
    A[Client Request + JWT] --> B[FastAPI /query]
    B --> C{JWT Role Check<br/>public / admin}
    C --> D[PostgreSQL<br/>Pre-Filter: access_role = ANY]
    D --> E[pgvector HNSW / tsvector GIN<br/>Top-K Chunks]
    E --> F[Ollama llama3.2:3b<br/>Grounded Prompt]
    F --> G[Cited Answer + Latency<br/>filename, p. X]
```


## Quickstart

1. **Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

2. **Start the services:**

   ```bash
   docker compose up -d
   ```

3. **Pull the Ollama models:**

   ```bash
   docker compose exec ollama ollama pull nomic-embed-text
   docker compose exec ollama ollama pull llama3.2:3b
   ```

4. **Download and ingest the corpus:**

   ```bash
   docker compose exec api python scripts/download_docs.py
   docker compose exec api python scripts/ingest.py
   ```

5. **Verify the API is healthy:**

   ```bash
   curl http://localhost:8000/health
   ```

## API Usage

### 1. Obtain a JWT Token

```bash
curl -s -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "role": "admin"}'
```

### 2. List Authorized Documents

```bash
curl -s http://localhost:8000/documents \
  -H "Authorization: Bearer <ACCESS_TOKEN>"
```

- `public` tokens return only `public` documents (6 documents).
- `admin` tokens return both `public` and `admin` documents (9 documents).

### 3. Query the RAG Pipeline

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the core principles of Zero Trust Architecture?",
    "top_k": 3,
    "mode": "hybrid"
  }'
```

Supported retrieval modes: `vector`, `keyword`, and `hybrid`.

## Retrieval Benchmark

Evaluated on a 60-question benchmark across 200, 400, and 800 token chunk sizes comparing dense `vector` search (`nomic-embed-text`) against `keyword` search (`tsvector`):

| Chunk Size (tokens) | Mode | Top-1 Accuracy | Top-3 Accuracy | MRR@3 |
| :--- | :--- | :---: | :---: | :---: |
| 200 | Vector | 71.67% | 90.00% | 0.8000 |
| 200 | Keyword | 58.33% | 78.33% | 0.6722 |
| **400** | **Vector** | **80.00%** | **95.00%** | **0.8694** |
| 400 | Keyword | 61.67% | 81.67% | 0.7056 |
| 800 | Vector | 75.00% | 91.67% | 0.8250 |
| 800 | Keyword | 60.00% | 80.00% | 0.6889 |

**400-token chunks** with vector retrieval achieved the strongest performance (**95.00% Top-3** / **80.00% Top-1** accuracy, **MRR@3 0.8694**).

## Running Tests

Run the automated RBAC and API test suite inside the `api` container (or locally with `pytest` against a running database and Ollama instance):

```bash
docker compose exec api pytest -v
```

## License

MIT
