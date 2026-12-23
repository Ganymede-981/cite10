"""Query router dispatching to SQL XBRL facts, hybrid retrieval, or both."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.facts.concepts import lookup_latest_fact
from cite10.index.embed import get_embedder
from cite10.models import Filing
from cite10.query.rerank import get_reranker
from cite10.query.retrieve import RetrievalFilters, RetrievedChunk, hybrid_retrieve
from cite10.query.understand import UnderstoodQuery, understand_query


@dataclass(frozen=True)
class FactRecord:
    fact_id: int
    company_id: str
    metric: str
    concept: str
    unit: str
    value: float
    period_start: str | None
    period_end: str
    fiscal_year: int
    fiscal_period: str
    form: str
    filed: str
    accession: str


@dataclass
class CoverageItem:
    company_id: str
    fiscal_year: int
    fiscal_period: str
    form: str | None = None


@dataclass
class RoutedContext:
    understood: UnderstoodQuery
    facts: list[FactRecord] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    coverage: list[CoverageItem] = field(default_factory=list)
    out_of_scope_reason: str | None = None


def _indexed_summary(session: Session) -> str:
    rows = session.scalars(select(Filing).order_by(Filing.company_id)).all()
    companies = sorted({r.company_id for r in rows})
    return f"Indexed companies ({len(companies)}): {', '.join(companies)}"


def _lookup_facts_for_query(
    session: Session,
    understood: UnderstoodQuery,
) -> list[FactRecord]:
    metrics = understood.metrics or ["revenue"]
    found: list[FactRecord] = []
    seen_ids: set[int] = set()

    for cid in understood.company_ids:
        periods = understood.periods_by_company.get(cid, [])
        for pt in periods:
            for metric in metrics:
                res = lookup_latest_fact(
                    session,
                    company_id=cid,
                    metric_or_concept=metric,
                    fiscal_year=pt.fiscal_year,
                    fiscal_period=pt.fiscal_period,
                )
                if res is not None and res.fact.id not in seen_ids:
                    f = res.fact
                    seen_ids.add(f.id)
                    found.append(
                        FactRecord(
                            fact_id=f.id,
                            company_id=f.company_id,
                            metric=res.metric,
                            concept=f.concept,
                            unit=f.unit,
                            value=f.value,
                            period_start=f.period_start.isoformat() if f.period_start else None,
                            period_end=f.period_end.isoformat(),
                            fiscal_year=f.fiscal_year,
                            fiscal_period=f.fiscal_period,
                            form=f.form,
                            filed=f.filed.isoformat(),
                            accession=f.accession,
                        )
                    )
    return found


def _expand_section_hints(hints: list[str], form: str | None) -> list[str] | None:
    if not hints:
        return None
    expanded: list[str] = []
    for h in hints:
        clean = h.strip().upper()
        if clean not in expanded:
            expanded.append(clean)
        # Map 10-K/10-Q equivalents when form is unconstrained
        if form != "10-K":
            if clean == "7" and "P1_I2" not in expanded:
                expanded.append("P1_I2")
            elif clean == "8" and "P1_I1" not in expanded:
                expanded.append("P1_I1")
            elif clean == "1A" and "P2_I1A" not in expanded:
                expanded.append("P2_I1A")
    return expanded


def retrieve_for_plan(
    session: Session,
    understood: UnderstoodQuery,
    *,
    widen_filters: bool = False,
    top_n_per_slice: int = 5,
    max_total_chunks: int = 10,
    client: QdrantClient | None = None,
    embedder: Any = None,
    reranker: Any = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Run metadata-filtered retrieval with shared query embedding and single-shot reranking."""
    cfg = settings or get_settings()
    emb = embedder or get_embedder(cfg.dense_model, cfg.sparse_model)
    rk = reranker or get_reranker(cfg)
    query_vecs = emb.embed_query(understood.search_query)
    section_filter = (
        None if widen_filters else _expand_section_hints(understood.sections_hint, None)
    )

    if not understood.company_ids:
        candidates = hybrid_retrieve(
            session,
            understood.search_query,
            filters=RetrievalFilters(section_item=section_filter),
            top_k=30,
            client=client,
            embedder=emb,
            query_vecs=query_vecs,
            settings=cfg,
        )
        return rk.rerank(understood.search_query, candidates, top_n=max_total_chunks)

    merged: dict[str, RetrievedChunk] = {}
    per_slice_k = 30 if len(understood.company_ids) == 1 else 18

    for cid in understood.company_ids:
        periods = understood.periods_by_company.get(cid, [])
        # Lock period only when a single explicit period is targeted; otherwise let rerank pick
        # across the company's periods in one Qdrant pass instead of N separate scans.
        if widen_filters or len(periods) != 1 or understood.intent in {"narrative", "comparison"}:
            f_year = None if (widen_filters or len(periods) != 1) else periods[0].fiscal_year
            f_per = None if (widen_filters or len(periods) != 1) else periods[0].fiscal_period
            hits = hybrid_retrieve(
                session,
                understood.search_query,
                filters=RetrievalFilters(
                    company_id=cid,
                    fiscal_year=f_year,
                    fiscal_period=f_per,
                    section_item=section_filter,
                ),
                top_k=per_slice_k,
                client=client,
                embedder=emb,
                query_vecs=query_vecs,
                settings=cfg,
            )
            for h in hits:
                merged.setdefault(h.chunk_id, h)
        else:
            for pt in periods:
                hits = hybrid_retrieve(
                    session,
                    understood.search_query,
                    filters=RetrievalFilters(
                        company_id=cid,
                        fiscal_year=pt.fiscal_year,
                        fiscal_period=pt.fiscal_period,
                        section_item=section_filter,
                    ),
                    top_k=per_slice_k,
                    client=client,
                    embedder=emb,
                    query_vecs=query_vecs,
                    settings=cfg,
                )
                for h in hits:
                    merged.setdefault(h.chunk_id, h)

    candidates = list(merged.values())
    if not candidates:
        return []

    reranked = rk.rerank(
        understood.search_query,
        candidates,
        top_n=max(max_total_chunks, len(understood.company_ids) * top_n_per_slice),
    )
    if len(understood.company_ids) <= 1:
        return reranked[:max_total_chunks]

    # Preserve company balance in comparisons while keeping top rerank order
    chosen: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for cid in understood.company_ids:
        for ch in [c for c in reranked if c.company_id == cid][:top_n_per_slice]:
            if ch.chunk_id not in seen_ids:
                seen_ids.add(ch.chunk_id)
                chosen.append(ch)
    for ch in reranked:
        if len(chosen) >= max_total_chunks:
            break
        if ch.chunk_id not in seen_ids:
            seen_ids.add(ch.chunk_id)
            chosen.append(ch)
    return chosen[:max_total_chunks]


def route_query(
    session: Session,
    question: str,
    *,
    understood: UnderstoodQuery | None = None,
    client: QdrantClient | None = None,
    embedder: Any = None,
    reranker: Any = None,
    settings: Settings | None = None,
    completion_fn: Callable[..., Any] | None = None,
) -> RoutedContext:
    """Understand and route a question to SQL facts, hybrid vector search, or abstention."""
    cfg = settings or get_settings()
    uq = understood or understand_query(
        session, question, settings=cfg, completion_fn=completion_fn
    )

    if uq.intent == "out_of_scope":
        reason = (
            "; ".join(uq.notes) if uq.notes else "Question is outside indexed SEC 10-K/10-Q scope."
        )
        return RoutedContext(
            understood=uq,
            out_of_scope_reason=f"{reason} {_indexed_summary(session)}",
        )

    facts: list[FactRecord] = []
    chunks: list[RetrievedChunk] = []

    if uq.intent in {"numeric_lookup", "mixed"} or uq.metrics:
        facts = _lookup_facts_for_query(session, uq)

    # Numeric lookup skips vector search when SQL facts answer all requested metrics;
    # otherwise fall back to hybrid retrieval.
    need_retrieval = uq.intent in {"narrative", "trend", "comparison", "mixed"} or (
        uq.intent == "numeric_lookup" and not facts
    )
    if need_retrieval:
        chunks = retrieve_for_plan(
            session,
            uq,
            client=client,
            embedder=embedder,
            reranker=reranker,
            settings=cfg,
        )

    coverage_seen: set[tuple[str, int, str]] = set()
    coverage: list[CoverageItem] = []
    for f in facts:
        key = (f.company_id, f.fiscal_year, f.fiscal_period)
        if key not in coverage_seen:
            coverage_seen.add(key)
            coverage.append(CoverageItem(f.company_id, f.fiscal_year, f.fiscal_period, f.form))
    for ch in chunks:
        key = (ch.company_id, ch.fiscal_year, ch.fiscal_period)
        if key not in coverage_seen:
            coverage_seen.add(key)
            coverage.append(CoverageItem(ch.company_id, ch.fiscal_year, ch.fiscal_period, ch.form))

    return RoutedContext(
        understood=uq,
        facts=facts,
        chunks=chunks,
        coverage=coverage,
    )
