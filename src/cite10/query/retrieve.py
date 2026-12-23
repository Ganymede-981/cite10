"""Metadata-filtered Qdrant hybrid retrieval (dense + sparse BM25 fused with RRF)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models
from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.index.embed import get_embedder
from cite10.index.qdrant_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    get_qdrant_client,
)
from cite10.models import Chunk, Filing


@dataclass(frozen=True)
class RetrievalFilters:
    company_id: str | None = None
    form: str | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    section_item: str | list[str] | None = None


@dataclass
class RetrievedChunk:
    chunk_id: str
    company_id: str
    ticker: str
    form: str
    fiscal_year: int
    fiscal_period: str
    period_end: str
    filing_date: str
    section_item: str
    chunk_type: str
    accession: str
    text: str
    table_json: str | None
    char_start: int
    char_end: int
    source_url: str
    score: float
    rerank_score: float | None = None


def build_qdrant_filter(filters: RetrievalFilters | None) -> models.Filter | None:
    """Translate RetrievalFilters into a Qdrant Filter."""
    if filters is None:
        return None
    must: list[models.FieldCondition] = []
    if filters.company_id:
        must.append(
            models.FieldCondition(
                key="company_id",
                match=models.MatchValue(value=filters.company_id.upper()),
            )
        )
    if filters.form:
        must.append(
            models.FieldCondition(
                key="form",
                match=models.MatchValue(value=filters.form.upper()),
            )
        )
    if filters.fiscal_year is not None:
        must.append(
            models.FieldCondition(
                key="fiscal_year",
                match=models.MatchValue(value=int(filters.fiscal_year)),
            )
        )
    if filters.fiscal_period:
        must.append(
            models.FieldCondition(
                key="fiscal_period",
                match=models.MatchValue(value=filters.fiscal_period.upper()),
            )
        )
    if filters.section_item:
        if isinstance(filters.section_item, list):
            must.append(
                models.FieldCondition(
                    key="section_item",
                    match=models.MatchAny(any=[str(s) for s in filters.section_item]),
                )
            )
        else:
            must.append(
                models.FieldCondition(
                    key="section_item",
                    match=models.MatchValue(value=str(filters.section_item)),
                )
            )

    return models.Filter(must=must) if must else None


def hybrid_retrieve(
    session: Session,
    query: str,
    *,
    filters: RetrievalFilters | None = None,
    top_k: int = 35,
    client: QdrantClient | None = None,
    embedder: Any = None,
    query_vecs: tuple[list[float], Any] | None = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Run dense + sparse BM25 prefetch fused with RRF and hydrate chunk text from SQLite."""
    cfg = settings or get_settings()
    qdrant = client or get_qdrant_client(cfg)
    if query_vecs is not None:
        dense_vec, sparse_vec = query_vecs
    else:
        emb = embedder or get_embedder(cfg.dense_model, cfg.sparse_model)
        dense_vec, sparse_vec = emb.embed_query(query)
    qdrant_filter = build_qdrant_filter(filters)

    response = qdrant.query_points(
        collection_name=cfg.qdrant_collection,
        prefetch=[
            models.Prefetch(
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                limit=top_k,
                filter=qdrant_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices,
                    values=sparse_vec.values,
                ),
                using=SPARSE_VECTOR_NAME,
                limit=top_k,
                filter=qdrant_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    points = response.points or []
    if not points:
        return []

    chunk_ids = [
        str(pt.payload["chunk_id"]) for pt in points if pt.payload and "chunk_id" in pt.payload
    ]
    if not chunk_ids:
        return []

    rows = session.execute(
        select(Chunk, Filing.source_url)
        .join(Filing, Chunk.filing_accession == Filing.accession)
        .where(Chunk.chunk_id.in_(chunk_ids))
    ).all()
    by_id: dict[str, tuple[Chunk, str]] = {chunk.chunk_id: (chunk, url) for chunk, url in rows}

    results: list[RetrievedChunk] = []
    for pt in points:
        payload = pt.payload or {}
        cid = str(payload.get("chunk_id", ""))
        hydrated = by_id.get(cid)
        if hydrated is None:
            continue
        chunk_row, source_url = hydrated
        results.append(
            RetrievedChunk(
                chunk_id=cid,
                company_id=str(payload["company_id"]),
                ticker=str(payload["ticker"]),
                form=str(payload["form"]),
                fiscal_year=int(payload["fiscal_year"]),
                fiscal_period=str(payload["fiscal_period"]),
                period_end=str(payload["period_end"]),
                filing_date=str(payload["filing_date"]),
                section_item=str(payload["section_item"]),
                chunk_type=str(payload["chunk_type"]),
                accession=str(payload["accession"]),
                text=chunk_row.text,
                table_json=chunk_row.table_json,
                char_start=chunk_row.char_start,
                char_end=chunk_row.char_end,
                source_url=source_url,
                score=float(pt.score),
            )
        )
    return results
