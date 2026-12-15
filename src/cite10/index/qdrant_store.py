"""Qdrant vector store setup and incremental chunk indexing."""

from __future__ import annotations

import contextlib
import json
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.index.chunker import ChunkRecord, chunk_parsed_filing
from cite10.index.embed import get_embedder
from cite10.models import Chunk, Company, Filing

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_DIM = 384


@dataclass
class FilingIndexStat:
    accession: str
    company_id: str
    form: str
    total_chunks: int
    text_chunks: int
    table_chunks: int
    dedup_skipped: int


@dataclass
class IndexSummary:
    filings_indexed: int = 0
    filings_skipped_unchanged: int = 0
    chunks_stored: int = 0
    chunks_upserted: int = 0
    chunks_deduped: int = 0
    stats: list[FilingIndexStat] = field(default_factory=list)


def chunk_point_id(chunk_id: str) -> str:
    """Deterministic UUIDv5 point ID derived from chunk_id for idempotent Qdrant upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


@lru_cache(maxsize=2)
def _cached_qdrant_client(
    qdrant_url: str,
    qdrant_api_key: str | None,
    qdrant_path: str | None,
) -> QdrantClient:
    if qdrant_api_key or qdrant_url != "http://localhost:6333":
        return QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    client = QdrantClient(url=qdrant_url, timeout=3, check_compatibility=False)
    try:
        client.get_collections()
        return client
    except Exception:
        if qdrant_path:
            return QdrantClient(path=qdrant_path)
        raise


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Connect to configured Qdrant server, falling back to local path if localhost is down."""
    cfg = settings or get_settings()
    return _cached_qdrant_client(cfg.qdrant_url, cfg.qdrant_api_key, cfg.qdrant_path)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    *,
    quantize_int8: bool = True,
    on_disk: bool = True,
) -> None:
    """Create Qdrant collection with named dense + sparse vectors and payload indexes."""
    if not client.collection_exists(collection_name):
        quant_cfg = (
            models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    always_ram=True,
                )
            )
            if quantize_int8
            else None
        )
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DENSE_DIM,
                    distance=models.Distance.COSINE,
                    on_disk=on_disk,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
            quantization_config=quant_cfg,
        )

    index_fields = {
        "company_id": models.PayloadSchemaType.KEYWORD,
        "fiscal_year": models.PayloadSchemaType.INTEGER,
        "fiscal_period": models.PayloadSchemaType.KEYWORD,
        "form": models.PayloadSchemaType.KEYWORD,
        "section_item": models.PayloadSchemaType.KEYWORD,
    }
    if type(getattr(client, "_client", None)).__name__ == "QdrantLocal":
        return

    for field_name, schema in index_fields.items():
        with contextlib.suppress(Exception):
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
            )


def _load_existing_company_hashes(
    session: Session, company_id: str, exclude_accession: str
) -> set[str]:
    """Load canonical content hashes already indexed for a company."""
    rows = session.scalars(
        select(Chunk.content_hash)
        .join(Filing, Chunk.filing_accession == Filing.accession)
        .where(
            Filing.company_id == company_id,
            Filing.accession != exclude_accession,
            Chunk.is_duplicate.is_(False),
        )
    ).all()
    return set(rows)


def _upsert_chunks_to_qdrant(
    client: QdrantClient,
    collection_name: str,
    embedder: Any,
    chunks: list[ChunkRecord],
    *,
    company_id: str,
    ticker: str,
    form: str,
    fiscal_year: int,
    fiscal_period: str,
    period_end: str,
    filing_date: str,
    accession: str,
    batch_size: int = 64,
) -> int:
    """Embed non-duplicate chunks and upsert them with metadata-only payloads."""
    to_index = [c for c in chunks if not c.is_duplicate]
    if not to_index:
        return 0

    for i in range(0, len(to_index), batch_size):
        batch = to_index[i : i + batch_size]
        dense_vecs, sparse_vecs = embedder.embed_documents([c.text for c in batch])
        points: list[models.PointStruct] = []
        for chunk, dvec, svec in zip(batch, dense_vecs, sparse_vecs, strict=True):
            points.append(
                models.PointStruct(
                    id=chunk_point_id(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: dvec,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=svec.indices,
                            values=svec.values,
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "company_id": company_id,
                        "ticker": ticker,
                        "form": form,
                        "fiscal_year": fiscal_year,
                        "fiscal_period": fiscal_period,
                        "period_end": period_end,
                        "filing_date": filing_date,
                        "section_item": chunk.section_item,
                        "chunk_type": chunk.chunk_type,
                        "accession": accession,
                    },
                )
            )
        client.upsert(collection_name=collection_name, points=points)
    return len(to_index)


def index_all_filings(
    session: Session,
    settings: Settings | None = None,
    *,
    client: QdrantClient | None = None,
    embedder: Any = None,
    tickers: list[str] | None = None,
    force: bool = False,
    commit_per_filing: bool = True,
    on_filing_indexed: Any = None,
) -> IndexSummary:
    """Incrementally chunk, embed, and upsert parsed filings into SQLite and Qdrant."""
    cfg = settings or get_settings()
    qdrant = client or get_qdrant_client(cfg)
    ensure_collection(
        qdrant,
        cfg.qdrant_collection,
        quantize_int8=cfg.qdrant_quantize_int8,
        on_disk=cfg.qdrant_on_disk,
    )
    emb = embedder or get_embedder(cfg.dense_model, cfg.sparse_model)

    ticker_by_company = {
        c.company_id: c.primary_ticker for c in session.scalars(select(Company)).all()
    }

    query = select(Filing).order_by(Filing.company_id, Filing.filing_date.desc())
    if tickers:
        query = query.where(Filing.company_id.in_([t.upper() for t in tickers]))
    filings = session.scalars(query).all()

    summary = IndexSummary()
    seen_hashes_by_company: dict[str, set[str]] = {}

    for filing in filings:
        if not force and filing.indexed_sha256 == filing.sha256 and filing.status == "indexed":
            summary.filings_skipped_unchanged += 1
            continue

        parsed_path = cfg.parsed_dir / f"{filing.accession}.json"
        if not parsed_path.exists():
            continue

        parsed_payload = json.loads(parsed_path.read_text(encoding="utf-8"))
        chunks = chunk_parsed_filing(parsed_payload)

        if filing.company_id not in seen_hashes_by_company:
            seen_hashes_by_company[filing.company_id] = _load_existing_company_hashes(
                session, filing.company_id, filing.accession
            )
        company_hashes = seen_hashes_by_company[filing.company_id]

        dedup_count = 0
        for ch in chunks:
            if ch.content_hash in company_hashes:
                ch.is_duplicate = True
                dedup_count += 1
            else:
                company_hashes.add(ch.content_hash)

        # Replace Chunk rows in SQLite cleanly
        session.execute(delete(Chunk).where(Chunk.filing_accession == filing.accession))
        if chunks:
            session.bulk_insert_mappings(
                Chunk,
                [
                    {
                        "chunk_id": ch.chunk_id,
                        "filing_accession": ch.filing_accession,
                        "section_item": ch.section_item,
                        "chunk_type": ch.chunk_type,
                        "ordinal": ch.ordinal,
                        "text": ch.text,
                        "table_json": ch.table_json,
                        "char_start": ch.char_start,
                        "char_end": ch.char_end,
                        "token_count": ch.token_count,
                        "content_hash": ch.content_hash,
                        "is_duplicate": ch.is_duplicate,
                    }
                    for ch in chunks
                ],
            )

        ticker = ticker_by_company.get(filing.company_id, filing.company_id)
        upserted = _upsert_chunks_to_qdrant(
            qdrant,
            cfg.qdrant_collection,
            emb,
            chunks,
            company_id=filing.company_id,
            ticker=ticker,
            form=filing.form,
            fiscal_year=filing.fiscal_year,
            fiscal_period=filing.fiscal_period,
            period_end=filing.period_end.isoformat(),
            filing_date=filing.filing_date.isoformat(),
            accession=filing.accession,
        )

        filing.indexed_sha256 = filing.sha256
        filing.status = "indexed"

        text_n = sum(1 for c in chunks if c.chunk_type == "text")
        table_n = sum(1 for c in chunks if c.chunk_type == "table")
        summary.filings_indexed += 1
        summary.chunks_stored += len(chunks)
        summary.chunks_upserted += upserted
        summary.chunks_deduped += dedup_count
        stat = FilingIndexStat(
            accession=filing.accession,
            company_id=filing.company_id,
            form=filing.form,
            total_chunks=len(chunks),
            text_chunks=text_n,
            table_chunks=table_n,
            dedup_skipped=dedup_count,
        )
        summary.stats.append(stat)
        if commit_per_filing:
            session.commit()
        if on_filing_indexed is not None:
            on_filing_indexed(stat)

    session.flush()
    return summary
