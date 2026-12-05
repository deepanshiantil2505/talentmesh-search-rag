from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.embeddings.engine import compute_content_hash, local_hash_embed, pack_vector


SEED_JOBS: list[dict] = [
    {
        "external_id": "elip-swe-ai-01",
        "title": "Software Engineer - AI Agents, Semantic Search & Backend",
        "company": "Elip",
        "location": "Gurugram, Bengaluru",
        "remote_allowed": False,
        "salary_min_lpa": 18,
        "salary_max_lpa": 28,
        "experience_min": 0,
        "skills": ["python", "llms", "agents", "sql", "apis", "embeddings", "rag", "docker"],
        "description": "Build LLM-powered agents that use tools and remember context. Match people to jobs through retrieval, ranking and personalisation over a constantly changing jobs index.",
    },
    {
        "external_id": "vec-rag-02",
        "title": "AI Engineer - Hybrid RAG & Embeddings Pipeline",
        "company": "VectorScale AI",
        "location": "Bengaluru",
        "remote_allowed": True,
        "salary_min_lpa": 20,
        "salary_max_lpa": 32,
        "experience_min": 1,
        "skills": ["python", "embeddings", "rag", "bm25", "sql", "evals", "fastapi"],
        "description": "Architect hybrid semantic search combining dense embeddings, FTS5 BM25 sparse search, Reciprocal Rank Fusion, and automated Recall@K / MRR evaluation.",
    },
    {
        "external_id": "rec-rank-03",
        "title": "Search & Personalisation Software Engineer",
        "company": "TalentGrid",
        "location": "Bengaluru",
        "remote_allowed": False,
        "salary_min_lpa": 19,
        "salary_max_lpa": 30,
        "experience_min": 1,
        "skills": ["python", "embeddings", "ranking", "personalisation", "sql", "apis"],
        "description": "Design two-stage candidate-to-job matching pipelines, learning-to-rank re-scorers, clickstream feedback loops, and real-time vector indexing.",
    },
    {
        "external_id": "be-py-04",
        "title": "Backend Engineer - Python, FastAPI & PostgreSQL",
        "company": "FinPulse Labs",
        "location": "Bengaluru",
        "remote_allowed": True,
        "salary_min_lpa": 16,
        "salary_max_lpa": 25,
        "experience_min": 1,
        "skills": ["python", "fastapi", "postgresql", "sql", "apis", "docker", "redis"],
        "description": "Build resilient async Python REST APIs, relational SQL schemas, caching layers, and containerized microservices.",
    },
    {
        "external_id": "agent-ops-05",
        "title": "Applied LLM Engineer - Tool Calling & Structured Outputs",
        "company": "AutoFlow Labs",
        "location": "Remote",
        "remote_allowed": True,
        "salary_min_lpa": 22,
        "salary_max_lpa": 35,
        "experience_min": 1,
        "skills": ["python", "llms", "agents", "pydantic", "sql", "apis", "docker"],
        "description": "Build production tool-calling agents with strict Pydantic structured outputs, persistent session memory, and automated LLM output evaluation.",
    },
    {
        "external_id": "eval-qa-06",
        "title": "LLM Evaluation & Quality Infrastructure Engineer",
        "company": "GuardRail Systems",
        "location": "Remote",
        "remote_allowed": True,
        "salary_min_lpa": 18,
        "salary_max_lpa": 28,
        "experience_min": 1,
        "skills": ["python", "llms", "evals", "rag", "pytest", "sql", "apis"],
        "description": "Measure and improve LLM faithfulness, hallucination rates, tool accuracy, and RAG retrieval metrics in CI pipelines.",
    },
    {
        "external_id": "jr-ai-07",
        "title": "Junior Software Engineer - Generative AI & APIs",
        "company": "NexaMind Tech",
        "location": "Gurugram",
        "remote_allowed": False,
        "salary_min_lpa": 12,
        "salary_max_lpa": 18,
        "experience_min": 0,
        "skills": ["python", "llms", "apis", "sql", "prompting", "docker"],
        "description": "Implement FastAPI backends, structured prompting pipelines, and SQL persistence for enterprise knowledge assistants.",
    },
    {
        "external_id": "data-sql-08",
        "title": "SQL & Analytics API Engineer",
        "company": "MetricWave",
        "location": "Gurugram",
        "remote_allowed": False,
        "salary_min_lpa": 14,
        "salary_max_lpa": 22,
        "experience_min": 1,
        "skills": ["sql", "python", "postgresql", "apis", "etl", "fastapi"],
        "description": "Optimize relational SQL queries, design transactional data models, and ship high-reliability Python analytics APIs.",
    },
    {
        "external_id": "mlops-emb-09",
        "title": "Inference & Vector Index Infrastructure Engineer",
        "company": "ScaleServe AI",
        "location": "Bengaluru",
        "remote_allowed": False,
        "salary_min_lpa": 21,
        "salary_max_lpa": 34,
        "experience_min": 2,
        "skills": ["python", "embeddings", "docker", "fastapi", "apis", "caching"],
        "description": "Maintain low-latency incremental embedding pipelines, semantic caches, and high-throughput vector similarity APIs.",
    },
    {
        "external_id": "fe-react-10",
        "title": "Frontend Engineer - React & TypeScript Design Systems",
        "company": "PixelCraft",
        "location": "Pune",
        "remote_allowed": True,
        "salary_min_lpa": 14,
        "salary_max_lpa": 22,
        "experience_min": 1,
        "skills": ["react", "typescript", "css", "accessibility", "nextjs"],
        "description": "Build accessible component libraries, interactive dashboards, and design systems in React and TypeScript.",
    },
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """SQLite + FTS5 + binary vector store for TalentMesh."""

    def __init__(self, db_path: str, embedding_dim: int = 384) -> None:
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs_index (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    external_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    company TEXT NOT NULL,
                    location TEXT NOT NULL,
                    remote_allowed INTEGER NOT NULL DEFAULT 0,
                    salary_min_lpa INTEGER NOT NULL,
                    salary_max_lpa INTEGER NOT NULL,
                    experience_min INTEGER NOT NULL DEFAULT 0,
                    skills_json TEXT NOT NULL,
                    description TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5(
                    external_id UNINDEXED,
                    title,
                    company,
                    location,
                    skills_text,
                    description
                );

                CREATE TABLE IF NOT EXISTS user_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    job_id INTEGER NOT NULL REFERENCES jobs_index(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    weight REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    query_embedding_blob BLOB NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS retrieval_eval_runs (
                    run_id TEXT PRIMARY KEY,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM jobs_index").fetchone()[0]
            if count == 0:
                now = utc_now()
                for job in SEED_JOBS:
                    skills_text = ", ".join(job["skills"])
                    doc_text = f"{job['title']} at {job['company']} ({job['location']}). Skills: {skills_text}. {job['description']}"
                    c_hash = compute_content_hash(
                        [
                            job["title"],
                            job["company"],
                            job["location"],
                            str(job["remote_allowed"]),
                            str(job["salary_min_lpa"]),
                            str(job["salary_max_lpa"]),
                            str(job["experience_min"]),
                            skills_text,
                            job["description"],
                        ]
                    )
                    vec = local_hash_embed(doc_text, dim=self.embedding_dim)
                    conn.execute(
                        """
                        INSERT INTO jobs_index (
                            external_id, title, company, location, remote_allowed,
                            salary_min_lpa, salary_max_lpa, experience_min,
                            skills_json, description, content_hash,
                            embedding_blob, embedding_dim, is_active, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            job["external_id"],
                            job["title"],
                            job["company"],
                            job["location"],
                            1 if job["remote_allowed"] else 0,
                            job["salary_min_lpa"],
                            job["salary_max_lpa"],
                            job["experience_min"],
                            json.dumps(job["skills"]),
                            job["description"],
                            c_hash,
                            pack_vector(vec),
                            len(vec),
                            now,
                            now,
                        ),
                    )
                    row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                    conn.execute(
                        """
                        INSERT INTO jobs_fts (rowid, external_id, title, company, location, skills_text, description)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row_id,
                            job["external_id"],
                            job["title"],
                            job["company"],
                            job["location"],
                            skills_text,
                            job["description"],
                        ),
                    )
