from __future__ import annotations

import json
import re
import time
from typing import Any

from app.db.database import Database, utc_now
from app.embeddings.engine import (
    EmbeddingEngine,
    compute_content_hash,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from app.models import (
    JobDocumentOut,
    JobUpsertRequest,
    RecommendRequest,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    UpsertStatsOut,
)


EVENT_WEIGHTS: dict[str, float] = {
    "click": 0.25,
    "save": 0.65,
    "apply": 1.0,
    "dismiss": -0.8,
}


def _row_to_job_doc(row: Any) -> JobDocumentOut:
    return JobDocumentOut(
        id=row["id"],
        external_id=row["external_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"],
        remote_allowed=bool(row["remote_allowed"]),
        salary_min_lpa=row["salary_min_lpa"],
        salary_max_lpa=row["salary_max_lpa"],
        experience_min=row["experience_min"],
        skills=json.loads(row["skills_json"]),
        description=row["description"],
        content_hash=row["content_hash"],
        is_active=bool(row["is_active"]),
        updated_at=row["updated_at"],
    )


def _fts_query_string(raw: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9]+", raw.lower())
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:16])


class RetrievalEngine:
    """Incremental embedding indexer + hybrid dense/BM25 RRF search + personalised recommender."""

    def __init__(self, db: Database, embedder: EmbeddingEngine) -> None:
        self.db = db
        self.embedder = embedder

    async def upsert_jobs(self, jobs: list[JobUpsertRequest]) -> UpsertStatsOut:
        inserted = 0
        updated = 0
        skipped = 0
        now = utc_now()

        for job in jobs:
            skills_text = ", ".join(job.skills)
            c_hash = compute_content_hash(
                [
                    job.title,
                    job.company,
                    job.location,
                    str(job.remote_allowed),
                    str(job.salary_min_lpa),
                    str(job.salary_max_lpa),
                    str(job.experience_min),
                    skills_text,
                    job.description,
                ]
            )

            with self.db.connect() as conn:
                existing = conn.execute(
                    "SELECT id, content_hash, is_active FROM jobs_index WHERE external_id = ?",
                    (job.external_id,),
                ).fetchone()

            if existing and existing["content_hash"] == c_hash and existing["is_active"] == 1:
                skipped += 1
                continue

            doc_text = f"{job.title} at {job.company} ({job.location}). Skills: {skills_text}. {job.description}"
            vec = await self.embedder.embed_text(doc_text)
            blob = pack_vector(vec)

            with self.db.connect() as conn:
                if existing:
                    row_id = existing["id"]
                    conn.execute(
                        """
                        UPDATE jobs_index SET
                            title = ?, company = ?, location = ?, remote_allowed = ?,
                            salary_min_lpa = ?, salary_max_lpa = ?, experience_min = ?,
                            skills_json = ?, description = ?, content_hash = ?,
                            embedding_blob = ?, embedding_dim = ?, is_active = 1, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            job.title,
                            job.company,
                            job.location,
                            1 if job.remote_allowed else 0,
                            job.salary_min_lpa,
                            job.salary_max_lpa,
                            job.experience_min,
                            json.dumps(job.skills),
                            job.description,
                            c_hash,
                            blob,
                            len(vec),
                            now,
                            row_id,
                        ),
                    )
                    conn.execute("DELETE FROM jobs_fts WHERE rowid = ?", (row_id,))
                    conn.execute(
                        """
                        INSERT INTO jobs_fts (rowid, external_id, title, company, location, skills_text, description)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (row_id, job.external_id, job.title, job.company, job.location, skills_text, job.description),
                    )
                    updated += 1
                else:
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
                            job.external_id,
                            job.title,
                            job.company,
                            job.location,
                            1 if job.remote_allowed else 0,
                            job.salary_min_lpa,
                            job.salary_max_lpa,
                            job.experience_min,
                            json.dumps(job.skills),
                            job.description,
                            c_hash,
                            blob,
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
                        (row_id, job.external_id, job.title, job.company, job.location, skills_text, job.description),
                    )
                    inserted += 1

        return UpsertStatsOut(
            inserted=inserted,
            updated=updated,
            skipped_unchanged=skipped,
            total_processed=len(jobs),
        )

    def soft_delete_job(self, external_id: str) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT id FROM jobs_index WHERE external_id = ? AND is_active = 1",
                (external_id,),
            ).fetchone()
            if not row:
                return False
            conn.execute(
                "UPDATE jobs_index SET is_active = 0, updated_at = ? WHERE id = ?",
                (utc_now(), row["id"]),
            )
            conn.execute("DELETE FROM jobs_fts WHERE rowid = ?", (row["id"],))
        return True

    def record_event(self, user_id: str, job_id: int, event_type: str) -> dict[str, Any]:
        weight = EVENT_WEIGHTS[event_type]
        now = utc_now()
        with self.db.connect() as conn:
            exists = conn.execute("SELECT id FROM jobs_index WHERE id = ?", (job_id,)).fetchone()
            if not exists:
                raise KeyError(f"Job id {job_id} not found")
            conn.execute(
                "INSERT INTO user_events (user_id, job_id, event_type, weight, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, job_id, event_type, weight, now),
            )
        return {"recorded": True, "user_id": user_id, "job_id": job_id, "event_type": event_type, "weight": weight}

    def _fetch_filtered_rows(
        self,
        location: str | None,
        remote_only: bool,
        min_salary_lpa: int | None,
        max_experience: int | None,
    ) -> list[Any]:
        clauses = ["is_active = 1"]
        params: list[Any] = []
        if location and location.strip():
            loc = location.strip().lower()
            clauses.append("(LOWER(location) LIKE ? OR (? = 'remote' AND remote_allowed = 1))")
            params.extend([f"%{loc}%", loc])
        if remote_only:
            clauses.append("remote_allowed = 1")
        if min_salary_lpa is not None:
            clauses.append("salary_max_lpa >= ?")
            params.append(min_salary_lpa)
        if max_experience is not None:
            clauses.append("experience_min <= ?")
            params.append(max_experience)

        sql = f"SELECT * FROM jobs_index WHERE {' AND '.join(clauses)}"
        with self.db.connect() as conn:
            return conn.execute(sql, params).fetchall()

    def _fetch_bm25_scores(self, query: str, allowed_ids: set[int]) -> dict[int, float]:
        fts_q = _fts_query_string(query)
        if not fts_q or not allowed_ids:
            return {}
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT rowid AS id, bm25(jobs_fts) AS raw_bm25 FROM jobs_fts WHERE jobs_fts MATCH ? ORDER BY raw_bm25 ASC",
                (fts_q,),
            ).fetchall()
        # SQLite bm25() returns negative numbers where more negative = stronger match
        scores: dict[int, float] = {}
        for r in rows:
            jid = r["id"]
            if jid in allowed_ids:
                scores[jid] = max(0.0, -float(r["raw_bm25"]))
        return scores

    async def search(self, req: SearchRequest) -> SearchResponse:
        t0 = time.perf_counter()
        rows = self._fetch_filtered_rows(
            location=req.location,
            remote_only=req.remote_only,
            min_salary_lpa=req.min_salary_lpa,
            max_experience=req.max_experience,
        )
        if not rows:
            return SearchResponse(
                query=req.query,
                mode=req.mode,
                total_candidates=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                results=[],
            )

        q_vec = await self.embedder.embed_text(req.query)
        row_by_id = {r["id"]: r for r in rows}
        allowed_ids = set(row_by_id.keys())

        dense_scores: dict[int, float] = {}
        for r in rows:
            doc_vec = unpack_vector(r["embedding_blob"])
            dense_scores[r["id"]] = max(0.0, cosine_similarity(q_vec, doc_vec))

        bm25_scores = self._fetch_bm25_scores(req.query, allowed_ids)

        dense_ranked = sorted(allowed_ids, key=lambda jid: dense_scores.get(jid, 0.0), reverse=True)
        bm25_ranked = sorted(bm25_scores.keys(), key=lambda jid: bm25_scores[jid], reverse=True)

        dense_rank_map = {jid: idx + 1 for idx, jid in enumerate(dense_ranked)}
        bm25_rank_map = {jid: idx + 1 for idx, jid in enumerate(bm25_ranked)}

        k_rrf = 60.0
        items: list[SearchResultItem] = []
        for jid in allowed_ids:
            d_score = dense_scores.get(jid, 0.0)
            b_score = bm25_scores.get(jid, 0.0)

            rrf = 0.0
            if jid in dense_rank_map:
                rrf += 1.0 / (k_rrf + dense_rank_map[jid])
            if jid in bm25_rank_map:
                rrf += 1.0 / (k_rrf + bm25_rank_map[jid])

            if req.mode == "dense":
                final = d_score
            elif req.mode == "bm25":
                final = b_score
            else:
                final = rrf + 0.35 * d_score

            items.append(
                SearchResultItem(
                    job=_row_to_job_doc(row_by_id[jid]),
                    final_score=round(final, 5),
                    dense_score=round(d_score, 4),
                    bm25_score=round(b_score, 4),
                    rrf_score=round(rrf, 5),
                )
            )

        items.sort(key=lambda x: x.final_score, reverse=True)
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            total_candidates=len(rows),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            results=items[: req.top_k],
        )

    async def recommend(self, req: RecommendRequest) -> SearchResponse:
        t0 = time.perf_counter()
        query_text = f"{req.candidate_summary} Skills: {', '.join(req.skills)}"
        base_search = await self.search(
            SearchRequest(
                query=query_text,
                mode="hybrid",
                location=req.preferred_location,
                remote_only=req.remote_only,
                min_salary_lpa=req.min_salary_lpa,
                top_k=20,
            )
        )

        # Fetch user interaction signals to personalize ranking (Rocchio-style vector affinity)
        with self.db.connect() as conn:
            events = conn.execute(
                """
                SELECT e.job_id, e.weight, j.embedding_blob
                FROM user_events e
                JOIN jobs_index j ON j.id = e.job_id
                WHERE e.user_id = ?
                ORDER BY e.id DESC LIMIT 30
                """,
                (req.user_id,),
            ).fetchall()

            blobs = {
                r["id"]: unpack_vector(r["embedding_blob"])
                for r in conn.execute("SELECT id, embedding_blob FROM jobs_index WHERE is_active = 1").fetchall()
            }

        dismissed_ids = {e["job_id"] for e in events if e["weight"] < 0}
        user_skills_norm = {s.lower().strip() for s in req.skills if s.strip()}

        reranked: list[SearchResultItem] = []
        for item in base_search.results:
            if item.job.id in dismissed_ids:
                continue

            job_skills_norm = {s.lower().strip() for s in item.job.skills}
            matched = sorted(
                s for s in item.job.skills if s.lower().strip() in user_skills_norm
            )
            skill_overlap = len(matched) / max(len(job_skills_norm), 1)

            # Personalisation affinity from historical clicked/saved/dismissed embeddings
            pers_boost = 0.0
            job_vec = blobs.get(item.job.id)
            if job_vec and events:
                for ev in events:
                    ev_vec = unpack_vector(ev["embedding_blob"])
                    sim = max(0.0, cosine_similarity(job_vec, ev_vec))
                    pers_boost += float(ev["weight"]) * sim * 0.15

            combined = (item.final_score * 1.5) + (skill_overlap * 0.45) + pers_boost
            reranked.append(
                SearchResultItem(
                    job=item.job,
                    final_score=round(combined, 5),
                    dense_score=item.dense_score,
                    bm25_score=item.bm25_score,
                    rrf_score=item.rrf_score,
                    personalisation_boost=round(pers_boost, 4),
                    matched_skills=matched,
                )
            )

        reranked.sort(key=lambda x: x.final_score, reverse=True)
        return SearchResponse(
            query=req.candidate_summary,
            mode="hybrid+personalised",
            total_candidates=base_search.total_candidates,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            results=reranked[: req.top_k],
        )
