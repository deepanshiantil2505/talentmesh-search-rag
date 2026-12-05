from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.routes import router
from app.config import Settings, get_settings
from app.db.database import Database
from app.embeddings.engine import EmbeddingEngine
from app.rag.explainer import RAGExplainer
from app.retrieval.engine import RetrievalEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("talentmesh")


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    db = Database(settings.database_path, embedding_dim=settings.embedding_dim)
    embedder = EmbeddingEngine(settings)
    retrieval = RetrievalEngine(db=db, embedder=embedder)
    rag = RAGExplainer(db=db, settings=settings, embedder=embedder, retrieval=retrieval)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.init_schema()
        logger.info("TalentMesh index initialized at %s", settings.database_path)
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="End-to-end semantic job search, incremental embedding index, personalised recommender, and RAG pipeline.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = db
    app.state.embedder = embedder
    app.state.retrieval = retrieval
    app.state.rag = rag

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next):
        req_id = uuid.uuid4().hex[:8]
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Latency-Ms"] = str(round((time.perf_counter() - t0) * 1000, 2))
        return response

    app.include_router(router)

    static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(static_index)

    return app


app = create_app()
