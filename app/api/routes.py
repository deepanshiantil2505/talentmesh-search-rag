from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.config import Settings
from app.db.database import Database
from app.embeddings.engine import EmbeddingEngine
from app.models import (
    InteractionEventRequest,
    JobBatchUpsertRequest,
    JobDocumentOut,
    JobUpsertRequest,
    RAGExplainRequest,
    RAGExplainResponse,
    RecommendRequest,
    RetrievalEvalOut,
    SearchRequest,
    SearchResponse,
    UpsertStatsOut,
)
from app.rag.explainer import RAGExplainer
from app.retrieval.engine import RetrievalEngine, _row_to_job_doc
from evals.retrieval_eval import run_retrieval_eval

router = APIRouter()


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_embedder(request: Request) -> EmbeddingEngine:
    return request.app.state.embedder


def get_retrieval(request: Request) -> RetrievalEngine:
    return request.app.state.retrieval


def get_rag(request: Request) -> RAGExplainer:
    return request.app.state.rag


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    settings: Settings = request.app.state.settings
    embedder: EmbeddingEngine = request.app.state.embedder
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "embedding_provider": embedder.active_provider,
    }


@router.get("/api/v1/jobs", response_model=list[JobDocumentOut])
def list_active_jobs(
    limit: int = Query(default=25, ge=1, le=100),
    db: Database = Depends(get_db),
) -> list[JobDocumentOut]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs_index WHERE is_active = 1 ORDER BY updated_at DESC, id ASC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_job_doc(r) for r in rows]


@router.post("/api/v1/jobs/upsert", response_model=UpsertStatsOut)
async def upsert_single_job(
    payload: JobUpsertRequest,
    retrieval: RetrievalEngine = Depends(get_retrieval),
) -> UpsertStatsOut:
    return await retrieval.upsert_jobs([payload])


@router.post("/api/v1/jobs/batch-upsert", response_model=UpsertStatsOut)
async def upsert_batch_jobs(
    payload: JobBatchUpsertRequest,
    retrieval: RetrievalEngine = Depends(get_retrieval),
) -> UpsertStatsOut:
    return await retrieval.upsert_jobs(payload.jobs)


@router.delete("/api/v1/jobs/{external_id}")
def delete_job(external_id: str, retrieval: RetrievalEngine = Depends(get_retrieval)) -> dict[str, bool]:
    deleted = retrieval.soft_delete_job(external_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Active job '{external_id}' not found")
    return {"deleted": True}


@router.post("/api/v1/search", response_model=SearchResponse)
async def semantic_search(
    payload: SearchRequest,
    retrieval: RetrievalEngine = Depends(get_retrieval),
) -> SearchResponse:
    return await retrieval.search(payload)


@router.post("/api/v1/recommend", response_model=SearchResponse)
async def recommend_jobs(
    payload: RecommendRequest,
    retrieval: RetrievalEngine = Depends(get_retrieval),
) -> SearchResponse:
    return await retrieval.recommend(payload)


@router.post("/api/v1/events")
def record_interaction(
    payload: InteractionEventRequest,
    retrieval: RetrievalEngine = Depends(get_retrieval),
) -> dict:
    try:
        return retrieval.record_event(payload.user_id, payload.job_id, payload.event_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/v1/rag/explain", response_model=RAGExplainResponse)
async def rag_explain(
    payload: RAGExplainRequest,
    rag: RAGExplainer = Depends(get_rag),
) -> RAGExplainResponse:
    return await rag.explain(payload)


@router.post("/api/v1/evals/run", response_model=RetrievalEvalOut)
async def trigger_retrieval_eval(
    db: Database = Depends(get_db),
    retrieval: RetrievalEngine = Depends(get_retrieval),
) -> RetrievalEvalOut:
    return await run_retrieval_eval(db, retrieval)


@router.get("/api/v1/evals", response_model=list[RetrievalEvalOut])
def list_retrieval_evals(db: Database = Depends(get_db)) -> list[RetrievalEvalOut]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT report_json FROM retrieval_eval_runs ORDER BY created_at DESC LIMIT 10"
        ).fetchall()
    return [RetrievalEvalOut.model_validate_json(r["report_json"]) for r in rows]
