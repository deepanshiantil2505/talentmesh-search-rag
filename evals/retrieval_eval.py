from __future__ import annotations

import math
import uuid

from app.db.database import Database, utc_now
from app.models import ModeMetrics, RetrievalEvalOut, SearchRequest
from app.retrieval.engine import RetrievalEngine


RETRIEVAL_BENCHMARK: list[dict] = [
    {
        "query": "tool calling LLM agents with SQL memory and embeddings in Bengaluru",
        "relevant_external_ids": {"elip-swe-ai-01", "agent-ops-05"},
    },
    {
        "query": "hybrid RAG pipeline with dense embeddings BM25 evaluation",
        "relevant_external_ids": {"vec-rag-02", "eval-qa-06"},
    },
    {
        "query": "candidate to job matching ranking and personalisation recommender",
        "relevant_external_ids": {"rec-rank-03", "elip-swe-ai-01"},
    },
    {
        "query": "Python FastAPI Postgres REST backend microservices",
        "relevant_external_ids": {"be-py-04", "data-sql-08"},
    },
    {
        "query": "React TypeScript frontend design system accessibility",
        "relevant_external_ids": {"fe-react-10"},
    },
    {
        "query": "LLM hallucination faithfulness evals pytest",
        "relevant_external_ids": {"eval-qa-06", "vec-rag-02"},
    },
]


def _compute_ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int = 5) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k]):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0


async def run_retrieval_eval(db: Database, retrieval: RetrievalEngine) -> RetrievalEvalOut:
    mode_results: list[ModeMetrics] = []

    for mode in ("bm25", "dense", "hybrid"):
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []

        for case in RETRIEVAL_BENCHMARK:
            res = await retrieval.search(SearchRequest(query=case["query"], mode=mode, top_k=5))
            ranked_ids = [item.job.external_id for item in res.results]
            rel: set[str] = case["relevant_external_ids"]

            hits_at_3 = sum(1 for doc_id in ranked_ids[:3] if doc_id in rel)
            recalls.append(hits_at_3 / max(len(rel), 1))

            rr = 0.0
            for idx, doc_id in enumerate(ranked_ids):
                if doc_id in rel:
                    rr = 1.0 / (idx + 1)
                    break
            mrrs.append(rr)
            ndcgs.append(_compute_ndcg_at_k(ranked_ids, rel, k=5))
            latencies.append(res.latency_ms)

        n = len(RETRIEVAL_BENCHMARK)
        mode_results.append(
            ModeMetrics(
                mode=mode,
                recall_at_3=round(sum(recalls) / n, 3),
                mrr=round(sum(mrrs) / n, 3),
                ndcg_at_5=round(sum(ndcgs) / n, 3),
                avg_latency_ms=round(sum(latencies) / n, 2),
            )
        )

    run_id = f"ret_{uuid.uuid4().hex[:10]}"
    now = utc_now()
    report = RetrievalEvalOut(
        run_id=run_id,
        created_at=now,
        total_queries=len(RETRIEVAL_BENCHMARK),
        modes=mode_results,
    )

    with db.connect() as conn:
        conn.execute(
            "INSERT INTO retrieval_eval_runs (run_id, report_json, created_at) VALUES (?, ?, ?)",
            (run_id, report.model_dump_json(), now),
        )
    return report
