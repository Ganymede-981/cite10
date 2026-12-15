"""Reranking backends (hosted Cohere/Jina API, fastembed ONNX, or RRF pass-through)."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

import requests
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.query.retrieve import RetrievalFilters, RetrievedChunk, hybrid_retrieve

logger = logging.getLogger(__name__)


class NoOpReranker:
    """Pass-through reranker keeping Qdrant RRF scores when reranking is disabled."""

    def rerank(
        self,
        query: str,  # noqa: ARG002
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 8,
    ) -> list[RetrievedChunk]:
        return chunks[:top_n]


class APIReranker:
    """Hosted reranker compatible with Cohere (/v2/rerank) and Jina (/v1/rerank) APIs."""

    def __init__(self, api_url: str, api_key: str, model_name: str, timeout: int = 30) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 8,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": [ch.text for ch in chunks],
            "top_n": min(top_n, len(chunks)),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(self.api_url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        ranked: list[RetrievedChunk] = []
        for item in data.get("results", []):
            idx = int(item["index"])
            if 0 <= idx < len(chunks):
                ch = chunks[idx]
                ch.rerank_score = float(item["relevance_score"])
                ranked.append(ch)
        ranked.sort(
            key=lambda c: c.rerank_score if c.rerank_score is not None else c.score,
            reverse=True,
        )
        return ranked[:top_n]


class FastEmbedReranker:
    """Lightweight local ONNX cross-encoder via fastembed (e.g. Xenova/ms-marco-MiniLM-L-6-v2)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 8,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._get_model()
        scores = list(model.rerank(query, [c.text for c in chunks]))
        for ch, sc in zip(chunks, scores, strict=True):
            ch.rerank_score = float(sc)
        ranked = sorted(
            chunks,
            key=lambda c: c.rerank_score if c.rerank_score is not None else c.score,
            reverse=True,
        )
        return ranked[:top_n]


class CrossEncoderReranker:
    """Optional sentence-transformers cross-encoder reranker."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 8,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._get_model()
        pairs = [(query, ch.text) for ch in chunks]
        scores = model.predict(pairs, show_progress_bar=False)
        for ch, sc in zip(chunks, scores, strict=True):
            ch.rerank_score = float(sc)
        ranked = sorted(
            chunks,
            key=lambda c: c.rerank_score if c.rerank_score is not None else c.score,
            reverse=True,
        )
        return ranked[:top_n]


def _resolve_rerank_api_key(settings: Settings) -> str | None:
    return (
        settings.reranker_api_key
        or os.getenv("RERANKER_API_KEY")
        or os.getenv("COHERE_API_KEY")
        or os.getenv("JINA_API_KEY")
    )


@lru_cache(maxsize=2)
def _cached_reranker(
    backend: str,
    api_url: str,
    api_key: str | None,
    model_name: str,
) -> Any:
    mode = backend.strip().lower()
    if mode == "none":
        return NoOpReranker()
    if mode == "api":
        if not api_key:
            logger.warning(
                "RERANKER_BACKEND=api but no RERANKER_API_KEY/COHERE_API_KEY/JINA_API_KEY set; "
                "falling back to Qdrant RRF order."
            )
            return NoOpReranker()
        return APIReranker(api_url=api_url, api_key=api_key, model_name=model_name)
    if mode == "fastembed":
        return FastEmbedReranker(model_name=model_name)
    if mode == "cross_encoder":
        return CrossEncoderReranker(model_name=model_name)
    raise ValueError(f"Unsupported reranker_backend: {backend}")


def get_reranker(settings: Settings | None = None) -> Any:
    """Return configured reranker instance."""
    cfg = settings or get_settings()
    return _cached_reranker(
        cfg.reranker_backend,
        cfg.reranker_api_url,
        _resolve_rerank_api_key(cfg),
        cfg.reranker_model,
    )


def retrieve_and_rerank(
    session: Session,
    query: str,
    *,
    filters: RetrievalFilters | None = None,
    prefetch_k: int = 35,
    top_n: int = 8,
    client: QdrantClient | None = None,
    embedder: Any = None,
    reranker: Any = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Run hybrid RRF retrieval followed by configured reranking."""
    cfg = settings or get_settings()
    candidates = hybrid_retrieve(
        session,
        query,
        filters=filters,
        top_k=prefetch_k,
        client=client,
        embedder=embedder,
        settings=cfg,
    )
    if not candidates:
        return []
    rk = reranker or get_reranker(cfg)
    return rk.rerank(query, candidates, top_n=top_n)
