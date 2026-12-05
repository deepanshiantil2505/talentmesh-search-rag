from __future__ import annotations

import hashlib
import math
import re
import struct
from typing import Sequence

import httpx

from app.config import Settings


SYNONYM_MAP: dict[str, list[str]] = {
    "llm": ["llms", "language", "genai", "generative"],
    "llms": ["llm", "language", "genai", "generative"],
    "agent": ["agents", "agentic", "tool", "orchestration"],
    "agents": ["agent", "agentic", "tool", "orchestration"],
    "rag": ["retrieval", "embeddings", "semantic", "vector"],
    "embedding": ["embeddings", "vector", "semantic", "cosine"],
    "embeddings": ["embedding", "vector", "semantic", "cosine"],
    "postgres": ["postgresql", "sql", "relational"],
    "postgresql": ["postgres", "sql", "relational"],
    "sql": ["database", "relational", "postgres", "queries"],
    "api": ["apis", "rest", "backend", "fastapi"],
    "apis": ["api", "rest", "backend", "fastapi"],
    "fastapi": ["python", "backend", "api", "async"],
    "bangalore": ["bengaluru"],
    "bengaluru": ["bangalore"],
    "gurgaon": ["gurugram"],
    "gurugram": ["gurgaon"],
    "eval": ["evals", "evaluation", "benchmark", "quality"],
    "evals": ["eval", "evaluation", "benchmark", "quality"],
    "search": ["retrieval", "ranking", "semantic"],
    "recommender": ["recommendation", "personalisation", "ranking"],
}


def compute_content_hash(parts: Sequence[str]) -> str:
    joined = "|".join(p.strip() for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, dot))


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def local_hash_embed(text: str, dim: int = 384) -> list[float]:
    """Deterministic L2-normalized semantic feature-hashing embedder (unigrams + bigrams + char 3-grams + synonyms)."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9+#.]+", text.lower())
    if not tokens:
        return vec

    weighted_features: list[tuple[str, float]] = []
    for i, tok in enumerate(tokens):
        weighted_features.append((f"w:{tok}", 1.5))
        for syn in SYNONYM_MAP.get(tok, []):
            weighted_features.append((f"w:{syn}", 0.7))
        if i + 1 < len(tokens):
            weighted_features.append((f"bi:{tok}_{tokens[i+1]}", 1.2))
        if len(tok) >= 3:
            padded = f"^{tok}$"
            for j in range(len(padded) - 2):
                weighted_features.append((f"c3:{padded[j:j+3]}", 0.35))

    for feat, weight in weighted_features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx_raw, sign_raw = struct.unpack("<II", digest)
        idx = idx_raw % dim
        sign = 1.0 if (sign_raw & 1) == 0 else -1.0
        vec[idx] += sign * weight

    return _l2_normalize(vec)


class EmbeddingEngine:
    """Pluggable embedding engine supporting local feature-hashing, Gemini, and OpenAI embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def active_provider(self) -> str:
        if self.settings.embedding_provider == "gemini" and self.settings.gemini_api_key:
            return "gemini"
        if self.settings.embedding_provider == "openai" and self.settings.openai_api_key:
            return "openai"
        return "local"

    async def embed_text(self, text: str) -> list[float]:
        provider = self.active_provider
        if provider == "local":
            return local_hash_embed(text, dim=self.settings.embedding_dim)

        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_s) as client:
                if provider == "gemini":
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{self.settings.embedding_model}:embedContent?key={self.settings.gemini_api_key}"
                    )
                    payload = {"content": {"parts": [{"text": text}]}}
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    return _l2_normalize(resp.json()["embedding"]["values"])

                url = f"{self.settings.openai_base_url.rstrip('/')}/embeddings"
                headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
                payload = {"model": self.settings.embedding_model, "input": text}
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return _l2_normalize(resp.json()["data"][0]["embedding"])
        except Exception:
            return local_hash_embed(text, dim=self.settings.embedding_dim)
