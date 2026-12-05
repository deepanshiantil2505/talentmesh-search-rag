# TalentMesh — Hybrid Semantic Search, Personalised Recommender & RAG Pipeline

An end-to-end **Embeddings + Hybrid Search + Personalised Ranking + Agentic RAG** backend built in Python (`FastAPI` + `SQLite FTS5` + binary vector storage) designed for a constantly changing jobs index.

## Architecture

```mermaid
flowchart LR
    ING["Incremental Upsert API (SHA-256 Content Hash)"] --> DB[("SQLite: jobs_index + FTS5 + user_events + semantic_cache")]
    ING --> EMB["EmbeddingEngine (Local Hash / Gemini / OpenAI)"]
    SEARCH["Search & Recommend API"] --> RET["Two-Stage RetrievalEngine"]
    RET --> DENSE["Dense Cosine Similarity"]
    RET --> BM25["SQLite FTS5 BM25"]
    DENSE --> RRF["Reciprocal Rank Fusion (RRF)"]
    BM25 --> RRF
    RRF --> PERS["Personalised Re-Ranker (Skill Overlap + User Events)"]
    RAG["RAG Explain API"] --> CACHE["SQL Semantic Cache"]
    RAG --> RET
```

## Key Features
- **Incremental Indexing for Dynamic Catalogs**: `POST /api/v1/jobs/upsert` and `/batch-upsert` compute SHA-256 content hashes to skip unchanged jobs, re-embed only modified postings, and support soft-deletes (`DELETE /api/v1/jobs/{external_id}`) synchronized with `FTS5`.
- **Two-Stage Hybrid Retrieval (RRF)**: Combines dense embedding cosine similarity with `SQLite FTS5` BM25 keyword scores using Reciprocal Rank Fusion (`k=60`) and SQL metadata filters (`location`, `remote_only`, `min_salary_lpa`, `max_experience`).
- **Personalised Recommender**: Incorporates `user_events` (`click`, `save`, `apply`, `dismiss`) via online embedding-space affinity boosting + explicit skill overlap scoring.
- **Grounded RAG + Semantic Cache**: `POST /api/v1/rag/explain` checks a cosine-similarity semantic cache (`>= 0.92`) in SQL before retrieving top-K jobs and generating grounded explanations with `[external_id]` citations and faithfulness scoring.
- **Retrieval Benchmark Suite**: `POST /api/v1/evals/run` compares `bm25`, `dense`, and `hybrid` on **Recall@3**, **MRR**, and **NDCG@5**.

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8002
```
Open `http://127.0.0.1:8002` for the interactive search/RAG dashboard or `http://127.0.0.1:8002/docs` for Swagger OpenAPI docs.

### Run Tests & Docker
```bash
pytest -v
docker compose up --build
```
