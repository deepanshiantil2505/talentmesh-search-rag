from __future__ import annotations

import json
import time

import httpx

from app.config import Settings
from app.db.database import Database, utc_now
from app.embeddings.engine import EmbeddingEngine, cosine_similarity, pack_vector, unpack_vector
from app.models import JobCitation, RAGExplainRequest, RAGExplainResponse, SearchRequest
from app.retrieval.engine import RetrievalEngine


class RAGExplainer:
    """Grounded RAG pipeline with SQL semantic query caching and explicit job citations."""

    def __init__(
        self, db: Database, settings: Settings, embedder: EmbeddingEngine, retrieval: RetrievalEngine
    ) -> None:
        self.db = db
        self.settings = settings
        self.embedder = embedder
        self.retrieval = retrieval

    @property
    def active_llm_provider(self) -> str:
        if self.settings.llm_provider == "gemini" and self.settings.gemini_api_key:
            return "gemini"
        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            return "openai"
        return "mock"

    async def explain(self, req: RAGExplainRequest) -> RAGExplainResponse:
        t0 = time.perf_counter()
        cache_key_text = f"{req.question} | skills:{','.join(sorted(req.candidate_skills))}"
        q_vec = await self.embedder.embed_text(cache_key_text)

        if req.use_cache:
            cached = self._lookup_semantic_cache(q_vec)
            if cached is not None:
                cached.cache_hit = True
                cached.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return cached

        search_res = await self.retrieval.search(
            SearchRequest(query=f"{req.question} {' '.join(req.candidate_skills)}", mode="hybrid", top_k=req.top_k)
        )

        user_sk = {s.lower().strip() for s in req.candidate_skills if s.strip()}
        citations: list[JobCitation] = []
        for item in search_res.results:
            matched = [s for s in item.job.skills if s.lower().strip() in user_sk]
            missing = [s for s in item.job.skills if s.lower().strip() not in user_sk]
            citations.append(
                JobCitation(
                    job_id=item.job.id,
                    external_id=item.job.external_id,
                    title=item.job.title,
                    company=item.job.company,
                    relevance_score=item.final_score,
                    matched_skills=matched,
                    missing_skills=missing,
                    evidence_snippet=item.job.description[:180],
                )
            )

        provider = self.active_llm_provider
        answer = await self._generate_grounded_answer(provider, req, citations)
        faithfulness = self._compute_faithfulness(answer, citations)

        resp = RAGExplainResponse(
            question=req.question,
            answer=answer,
            citations=citations,
            faithfulness_score=faithfulness,
            cache_hit=False,
            provider=provider,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

        if req.use_cache:
            self._save_semantic_cache(cache_key_text, q_vec, resp)

        return resp

    def _lookup_semantic_cache(self, q_vec: list[float]) -> RAGExplainResponse | None:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT query_embedding_blob, response_json FROM semantic_cache ORDER BY id DESC LIMIT 100"
            ).fetchall()

        best_sim = -1.0
        best_json: str | None = None
        for r in rows:
            sim = cosine_similarity(q_vec, unpack_vector(r["query_embedding_blob"]))
            if sim > best_sim:
                best_sim = sim
                best_json = r["response_json"]

        if best_sim >= self.settings.semantic_cache_threshold and best_json:
            return RAGExplainResponse.model_validate_json(best_json)
        return None

    def _save_semantic_cache(self, query_text: str, q_vec: list[float], resp: RAGExplainResponse) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO semantic_cache (query_text, query_embedding_blob, response_json, created_at) VALUES (?, ?, ?, ?)",
                (query_text, pack_vector(q_vec), resp.model_dump_json(), utc_now()),
            )

    async def _generate_grounded_answer(
        self, provider: str, req: RAGExplainRequest, citations: list[JobCitation]
    ) -> str:
        if not citations:
            return "No active jobs matched your query in the index."

        if provider != "mock":
            context_blocks = [
                f"[{c.external_id}] {c.title} at {c.company} | Matched: {c.matched_skills} | Missing: {c.missing_skills} | Details: {c.evidence_snippet}"
                for c in citations
            ]
            prompt = (
                "Answer the candidate's job-search question using ONLY the retrieved job records below.\n"
                "Cite jobs inline using their exact [external_id] tag.\n\n"
                f"Question: {req.question}\nCandidate skills: {req.candidate_skills}\n\n"
                "Retrieved Jobs:\n" + "\n".join(context_blocks)
            )
            try:
                async with httpx.AsyncClient(timeout=self.settings.request_timeout_s) as client:
                    if provider == "gemini":
                        url = (
                            f"https://generativelanguage.googleapis.com/v1beta/models/"
                            f"{self.settings.llm_model}:generateContent?key={self.settings.gemini_api_key}"
                        )
                        r = await client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                        r.raise_for_status()
                        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
                    r = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                        json={
                            "model": self.settings.llm_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2,
                        },
                    )
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                pass

        # Deterministic grounded synthesis with inline [external_id] citations
        lines = [f"Based on hybrid retrieval over the active jobs index for \"{req.question}\":"]
        for c in citations:
            matched_str = ", ".join(c.matched_skills) if c.matched_skills else "general SWE alignment"
            gap_str = f" | Skills to emphasize/ramp on: {', '.join(c.missing_skills[:3])}" if c.missing_skills else ""
            lines.append(
                f"- [{c.external_id}] {c.title} at {c.company}: strong match on {matched_str}{gap_str}."
            )
        return "\n".join(lines)

    @staticmethod
    def _compute_faithfulness(answer: str, citations: list[JobCitation]) -> float:
        if not citations:
            return 1.0
        cited = sum(1 for c in citations if c.external_id in answer or c.company in answer)
        return round(min(1.0, cited / len(citations)), 2)
