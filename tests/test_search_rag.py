from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        database_path=str(tmp_path / "test_talentmesh.db"),
        embedding_provider="local",
        llm_provider="mock",
    )
    app = create_app(settings)
    return TestClient(app)


def test_incremental_upsert_dedup_and_soft_delete(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        payload = {
            "external_id": "dyn-ai-99",
            "title": "Senior Agentic RAG Engineer",
            "company": "HyperSearch",
            "location": "Bengaluru",
            "remote_allowed": True,
            "salary_min_lpa": 24,
            "salary_max_lpa": 38,
            "experience_min": 1,
            "skills": ["python", "rag", "embeddings", "sql"],
            "description": "Build real-time hybrid RAG and semantic indexing pipelines.",
        }
        r1 = client.post("/api/v1/jobs/upsert", json=payload)
        assert r1.status_code == 200
        assert r1.json()["inserted"] == 1

        # Re-upserting identical payload skips re-embedding via SHA-256 content hash
        r2 = client.post("/api/v1/jobs/upsert", json=payload)
        assert r2.status_code == 200
        assert r2.json()["skipped_unchanged"] == 1

        # Modifying description triggers re-embedding update
        payload["description"] = "Build real-time hybrid RAG, semantic caching, and SQL ranking pipelines."
        r3 = client.post("/api/v1/jobs/upsert", json=payload)
        assert r3.status_code == 200
        assert r3.json()["updated"] == 1

        # Soft delete removes from FTS and search
        d_res = client.delete("/api/v1/jobs/dyn-ai-99")
        assert d_res.status_code == 200
        assert d_res.json()["deleted"] is True


def test_hybrid_search_and_personalised_recommender(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        s_res = client.post(
            "/api/v1/search",
            json={
                "query": "LLM agents tools semantic search SQL embeddings",
                "mode": "hybrid",
                "top_k": 3,
            },
        )
        assert s_res.status_code == 200
        results = s_res.json()["results"]
        assert len(results) == 3
        assert results[0]["job"]["external_id"] == "elip-swe-ai-01"

        top_job_id = results[0]["job"]["id"]
        ev_res = client.post(
            "/api/v1/events",
            json={"user_id": "deepanshi", "job_id": top_job_id, "event_type": "save"},
        )
        assert ev_res.status_code == 200

        rec_res = client.post(
            "/api/v1/recommend",
            json={
                "user_id": "deepanshi",
                "candidate_summary": "Software Engineer experienced in Python, LLMs, Agents, SQL, APIs, and Embeddings",
                "skills": ["python", "llms", "agents", "sql", "apis", "embeddings"],
                "top_k": 3,
            },
        )
        assert rec_res.status_code == 200
        rec_items = rec_res.json()["results"]
        assert len(rec_items) == 3
        assert rec_items[0]["personalisation_boost"] > 0.0
        assert len(rec_items[0]["matched_skills"]) >= 4


def test_rag_explain_semantic_cache_and_retrieval_eval(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        q = {
            "user_id": "deepanshi",
            "question": "Which roles fit Python, LLMs, Agents, SQL, and Embeddings?",
            "candidate_skills": ["python", "llms", "agents", "sql", "embeddings"],
            "top_k": 3,
            "use_cache": True,
        }
        r1 = client.post("/api/v1/rag/explain", json=q)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["cache_hit"] is False
        assert d1["faithfulness_score"] == 1.0
        assert len(d1["citations"]) == 3

        # Identical/paraphrased query hits semantic cache
        r2 = client.post("/api/v1/rag/explain", json=q)
        assert r2.status_code == 200
        assert r2.json()["cache_hit"] is True

        eval_res = client.post("/api/v1/evals/run")
        assert eval_res.status_code == 200
        modes = {m["mode"]: m for m in eval_res.json()["modes"]}
        assert modes["hybrid"]["recall_at_3"] >= 0.7
        assert modes["hybrid"]["mrr"] >= 0.7
