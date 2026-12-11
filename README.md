# DocuMind AI – Production RAG Platform

DocuMind AI is an end-to-end Retrieval-Augmented Generation (RAG) backend platform built with **FastAPI**, **PostgreSQL + pgvector**, **PyMuPDF**, **BM25 + Dense Vector Hybrid Search**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Reranking**, **Verified Citations**, and a **Reproducible Evaluation Framework**.

---

## Architecture

```text
                    CLIENT
                      |
                      v
                FASTAPI SERVER (X-Request-ID, Error Handling)
                      |
          +-----------+-----------+
          |                       |
          v                       v
   JWT AUTH (Argon2id)     API ROUTES (/api/v1/*)
          |                       |
          v                       v
      PostgreSQL           DOCUMENT SERVICE
                           (SHA-256 Dedup, Ownership)
                                  |
                                  v
                          INGESTION PIPELINE
               +------------------+------------------+
               |                  |                  |
               v                  v                  v
         PyMuPDF Extract    Token Chunking      Embeddings
         (Page-Preserving)  (256/512, ov=50)   (Dim Validated)
               |                  |                  |
               +------------------+------------------+
                                  |
                                  v
                      PostgreSQL + pgvector
                   (HNSW Vector + GIN FTS Indexes)
                                  |
                                  v
                           QUERY SERVICE
                      +-----------+-----------+
                      |                       |
                      v                       v
               Vector Search            BM25 / FTS Search
                 (top_k=20)               (top_k=20)
                      |                       |
                      +-----------+-----------+
                                  |
                                  v
                     Reciprocal Rank Fusion (k=60)
                                  |
                                  v
                   Cross-Encoder / Lexical Reranker
                      (input_k=40 -> output_k=5)
                                  |
                                  v
                   Untrusted-Context Builder + LLM
                                  |
                                  v
                 Citation Validator + Refusal Guard
                                  |
                                  v
                    Answer + Citations + QueryLog
```

---

## Key Features

- **Authentication & Multi-Tenant Isolation**:
  - Argon2id password hashing (`argon2-cffi`) and HS256 JWT access tokens (`PyJWT`) with expiration validation.
  - Strict `user_id` ownership enforcement across documents, chunks, and query logs (unauthorized cross-user lookups return `404`).
- **Reliable PDF Ingestion Pipeline**:
  - Extension + `%PDF-` magic-byte validation, size limits (`HTTP 413`), and randomized UUID disk storage.
  - SHA-256 content deduplication prevents redundant embedding generation on identical re-uploads.
  - Page-level PyMuPDF text extraction, artifact cleaning, and token-aware chunking (`tiktoken` `cl100k_base`) preserving `page_number` and `chunk_index`.
  - Transactional chunk persistence; failures roll back partial chunks and record `status="failed"` with sanitized errors.
- **Hybrid Retrieval + Reranking**:
  - Combines dense vector search (`pgvector` cosine distance in PostgreSQL, NumPy cosine fallback in SQLite tests) with Lucene-smoothed Okapi BM25 & PostgreSQL FTS.
  - Reciprocal Rank Fusion (`RRF(d) = sum(1 / (60 + rank_i(d)))`).
  - Toggleable reranking (`CrossEncoderReranker` or `LexicalCrossReranker`) preserving `vector_score`, `keyword_score`, `rrf_score`, and `rerank_score` independently.
- **Grounded Generation & Citation Integrity**:
  - Wraps retrieved passages in `<untrusted_document_context>` delimiters to defend against prompt injection.
  - Validates every returned `chunk_id` against retrieved chunks and overrides metadata with authoritative database values.
  - Returns `status: "insufficient_context"` with empty citations when supporting evidence is missing.
- **Observability & Evaluation**:
  - Persists latency breakdowns (`retrieval_latency_ms`, `reranking_latency_ms`, `generation_latency_ms`, `total_latency_ms`), model ID, token usage, and retrieved chunk IDs in `query_logs`.
  - Runs a reproducible 36-question benchmark comparing 4 configurations (`256`/`512` chunks × reranking disabled/enabled).

---

## Project Structure

```text
documind-ai/
├── app/
│   ├── main.py                  # FastAPI app, middleware, health check
│   ├── api/                     # auth, documents, query routes & dependencies
│   ├── core/                    # config, Argon2id/JWT security, exceptions, logging
│   ├── db/                      # SQLAlchemy models, engine, Alembic migrations
│   ├── schemas/                 # Pydantic request/response contracts
│   ├── services/                # extraction, chunking, embeddings, ingestion, retrieval, fusion, reranking, generation, citations
│   └── evaluation/              # dataset loader, Hit@K/MRR/Faithfulness metrics, experiment runner
├── evaluation/
│   ├── questions.json           # 36-question benchmark dataset
│   ├── sample_docs/             # 4 multi-page PDF documents
│   └── results/                 # Measured JSON & Markdown experiment reports
├── scripts/
│   ├── generate_eval_corpus.py  # Generates reproducible multi-page sample PDFs
│   └── run_evaluation.py        # CLI runner for Experiments A–D
├── tests/                       # Unit, integration, security, and evaluation tests
├── .github/workflows/ci.yml     # GitHub Actions (Ruff, pytest, Alembic + pgvector check)
├── Dockerfile
├── docker-compose.yml
├── alembic.ini
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quickstart (Local Development)

### 1. Configure Environment

```bash
cp .env.example .env
```

For real OpenAI / OpenAI-compatible providers, set `EMBEDDING_PROVIDER=openai`, `EMBEDDING_API_KEY=...`, `EMBEDDING_DIMENSION=1536`, `LLM_PROVIDER=openai`, and `LLM_API_KEY=...`.
For offline / zero-API-key local testing, use `EMBEDDING_PROVIDER=local_hash`, `EMBEDDING_DIMENSION=384`, `LLM_PROVIDER=local_extractive`, and `RERANKER_PROVIDER=lexical`.

### 2. Run with Docker Compose (Recommended)

```bash
docker compose up --build
```

This starts PostgreSQL 16 with `pgvector` (`pgvector/pgvector:pg16`), runs `alembic upgrade head`, and serves the FastAPI app at `http://localhost:8000` (OpenAPI docs at `http://localhost:8000/docs`).

### 3. Run Locally with Python Virtual Environment

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload
```

### 4. Run the TypeScript Minimalist Frontend (Local Dev)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` (proxied automatically to FastAPI on `http://127.0.0.1:8000`). When running `docker compose up --build`, the Nginx-hosted UI is available at `http://localhost:3000`.

---

## API Endpoints

| Method | Endpoint | Purpose | Auth |
|---|---|---|---|
| `GET` | `/health` | Health check | Public |
| `POST` | `/api/v1/auth/register` | Register account | Public |
| `POST` | `/api/v1/auth/login` | Issue JWT access token | Public |
| `GET` | `/api/v1/auth/me` | Get authenticated user | Bearer JWT |
| `POST` | `/api/v1/auth/demo` | Provision 1-click demo workspace | Public |
| `POST` | `/api/v1/documents/upload` | Upload & ingest PDF (`?background=true` for 202 async) | Bearer JWT |
| `GET` | `/api/v1/documents` | List owned documents | Bearer JWT |
| `GET` | `/api/v1/documents/{id}` | Inspect document status | Bearer JWT |
| `GET` | `/api/v1/documents/{id}/chunks` | Inspect extracted chunks & bounding boxes | Bearer JWT |
| `GET` | `/api/v1/documents/{id}/file` | Stream original PDF binary | Bearer JWT |
| `DELETE` | `/api/v1/documents/{id}` | Delete document & chunks | Bearer JWT |
| `POST` | `/api/v1/query` | Ask question with citations | Bearer JWT |
| `POST` | `/api/v1/query/stream` | Stream pipeline stages, tokens, & verified citations (SSE) | Bearer JWT |
| `GET` | `/api/v1/queries` | List recent query logs | Bearer JWT |
| `GET` | `/api/v1/queries/{id}` | Retrieve persisted query log | Bearer JWT |

---

## Measured Evaluation Results (Experiments A–D)

Executed via `python scripts/run_evaluation.py` against the 48-question ground-truth dataset (`evaluation/questions.json`, covering factual, paraphrased, multi-hop, and unanswerable trap questions) and 4 multi-page PDF documents (`evaluation/sample_docs/`).

**Evaluation Configuration:**
- **Questions:** 48 (45 answerable + 3 unanswerable traps)
- **Embedding Provider:** `local_hash` (`dim=384`) with Contextual Retrieval prefixing
- **LLM Provider:** `local_extractive` with Parent–Child context expansion
- **Reranker Provider:** `lexical`
- **Faithfulness Evaluator:** `deterministic_claim_support`
- **Top-K Evaluated:** 5

| Experiment | Chunk Size | Reranking | Total Chunks | Hit Rate@5 | MRR | Faithfulness | Refusal Acc | Retrieval Latency (ms) | Total Latency (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | 256 | Disabled | 13 | 1.0000 | 0.9407 | 1.0000 | 1.0000 | 11.36 | 16.04 |
| **B** | 256 | Enabled | 13 | 1.0000 | **0.9667** | 1.0000 | 1.0000 | 10.34 | 15.59 |
| **C** | 512 | Disabled | 12 | 1.0000 | 0.9444 | 1.0000 | 1.0000 | 7.80 | 10.62 |
| **D** | 512 | Enabled | 12 | 1.0000 | **0.9667** | 1.0000 | 1.0000 | 6.02 | 9.13 |

**Observed Findings:**
- Enabling reranking improved **MRR** on both chunk sizes (`0.9407 → 0.9667` at 256 tokens; `0.9444 → 0.9667` at 512 tokens) while maintaining **1.0000 Refusal Accuracy** on unanswerable trap questions.
- Full JSON and Markdown reports are saved in [`evaluation/results/experiment_results.json`](evaluation/results/experiment_results.json) and [`evaluation/results/experiment_report.md`](evaluation/results/experiment_report.md).

---

## Testing & Linting

```bash
ruff check app tests scripts
pytest -v
```

Test coverage includes authentication/JWT validation, 1-click demo workspace provisioning, PDF upload validation & async background ingestion, extraction with normalized bounding boxes, chunking, embedding dimension checks, failed-ingestion rollback, RRF fusion, reranking, SSE streaming, grounded citation validation, refusal behavior, cross-user security isolation, and evaluation metrics.

---

## Production Deployment (Render / Railway)

1. Use the included [`render.yaml`](render.yaml) Blueprint (or provision managed PostgreSQL with `pgvector` + API + Nginx Frontend services).
2. Set production environment variables (`APP_ENV=production`, strong `SECRET_KEY`, `DATABASE_URL`, `LLM_PROVIDER`, `LLM_API_KEY`, `EMBEDDING_PROVIDER`, `EMBEDDING_API_KEY`, `EMBEDDING_DIMENSION`).
3. Container startup runs `alembic upgrade head` automatically before launching `uvicorn`.
4. Verify `/health`, click **Try Live Demo** (or register/login), upload a PDF, and verify streaming citations and PDF bounding-box highlights over HTTPS.
