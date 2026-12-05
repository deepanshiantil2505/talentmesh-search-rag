from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class JobUpsertRequest(BaseModel):
    external_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=2, max_length=160)
    company: str = Field(..., min_length=1, max_length=120)
    location: str = Field(..., min_length=1, max_length=120)
    remote_allowed: bool = False
    salary_min_lpa: int = Field(default=10, ge=0)
    salary_max_lpa: int = Field(default=20, ge=0)
    experience_min: int = Field(default=0, ge=0)
    skills: list[str] = Field(default_factory=list)
    description: str = Field(..., min_length=5)


class JobBatchUpsertRequest(BaseModel):
    jobs: list[JobUpsertRequest] = Field(..., min_length=1, max_length=200)


class UpsertStatsOut(BaseModel):
    inserted: int
    updated: int
    skipped_unchanged: int
    total_processed: int


class JobDocumentOut(BaseModel):
    id: int
    external_id: str
    title: str
    company: str
    location: str
    remote_allowed: bool
    salary_min_lpa: int
    salary_max_lpa: int
    experience_min: int
    skills: list[str]
    description: str
    content_hash: str
    is_active: bool
    updated_at: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    location: str | None = None
    remote_only: bool = False
    min_salary_lpa: int | None = Field(default=None, ge=0)
    max_experience: int | None = Field(default=None, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResultItem(BaseModel):
    job: JobDocumentOut
    final_score: float
    dense_score: float
    bm25_score: float
    rrf_score: float
    personalisation_boost: float = 0.0
    matched_skills: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    mode: str
    total_candidates: int
    latency_ms: float
    results: list[SearchResultItem]


class RecommendRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=64)
    candidate_summary: str = Field(..., min_length=2, max_length=1500)
    skills: list[str] = Field(default_factory=list)
    preferred_location: str | None = None
    remote_only: bool = False
    min_salary_lpa: int | None = Field(default=None, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)


class InteractionEventRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=64)
    job_id: int
    event_type: Literal["click", "save", "apply", "dismiss"]


class RAGExplainRequest(BaseModel):
    user_id: str = Field(default="anonymous", min_length=1, max_length=64)
    question: str = Field(..., min_length=2, max_length=1000)
    candidate_skills: list[str] = Field(default_factory=list)
    top_k: int = Field(default=3, ge=1, le=10)
    use_cache: bool = True


class JobCitation(BaseModel):
    job_id: int
    external_id: str
    title: str
    company: str
    relevance_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    evidence_snippet: str


class RAGExplainResponse(BaseModel):
    question: str
    answer: str
    citations: list[JobCitation]
    faithfulness_score: float
    cache_hit: bool
    provider: str
    latency_ms: float


class ModeMetrics(BaseModel):
    mode: str
    recall_at_3: float
    mrr: float
    ndcg_at_5: float
    avg_latency_ms: float


class RetrievalEvalOut(BaseModel):
    run_id: str
    created_at: str
    total_queries: int
    modes: list[ModeMetrics]
