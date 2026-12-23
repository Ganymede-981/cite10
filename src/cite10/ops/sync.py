"""Idempotent daily/weekly incremental pipeline runner with completeness alerting."""

from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.db import Base, sync_turso_replica
from cite10.facts.load_xbrl import load_all_xbrl_facts
from cite10.index.qdrant_store import index_all_filings
from cite10.ingest.completeness import CompanyCompleteness, check_completeness
from cite10.ingest.download import run_ingest
from cite10.parse.pipeline import parse_all_filings


@dataclass
class SyncReport:
    filings_downloaded: int
    filings_parsed: int
    facts_loaded: int
    filings_indexed: int
    completeness_gaps: list[CompanyCompleteness] = field(default_factory=list)


def run_incremental_sync(
    session: Session,
    settings: Settings | None = None,
    *,
    tickers: list[str] | None = None,
    offline: bool = False,
    refresh_submissions: bool = True,
    stateless: bool = False,
    client: QdrantClient | None = None,
    embedder: object | None = None,
) -> SyncReport:
    """Run ingest -> completeness check -> parse -> facts -> index incrementally."""
    cfg = settings or get_settings()
    Base.metadata.create_all(session.get_bind())

    ingest_res = run_ingest(
        session,
        cfg,
        tickers=tickers,
        refresh_submissions=refresh_submissions,
        local_only=offline,
        skip_indexed_in_db=True,
    )
    comp_reports = check_completeness(
        session,
        cfg,
        tickers=tickers,
        offline=offline,
        refresh=False,
        check_local_files=not stateless,
    )
    gaps = [r for r in comp_reports if not r.is_complete]

    parse_res = parse_all_filings(session, cfg, tickers=tickers, force=False)

    # In stateless CI runs (e.g. GitHub Actions), skip reloading XBRL when no new filings
    # or XBRL files were downloaded so unchanged facts do not consume remote DB write quota.
    facts_inserted = 0
    if not stateless or ingest_res.filings_downloaded > 0 or ingest_res.xbrl_downloaded > 0:
        facts_res = load_all_xbrl_facts(session, cfg, tickers=tickers)
        facts_inserted = facts_res.facts_inserted

    index_res = index_all_filings(
        session,
        cfg,
        client=client,
        embedder=embedder,
        tickers=tickers,
        force=False,
    )
    session.commit()
    sync_turso_replica(session.get_bind())

    return SyncReport(
        filings_downloaded=ingest_res.filings_downloaded,
        filings_parsed=parse_res.parsed_ok,
        facts_loaded=facts_inserted,
        filings_indexed=index_res.filings_indexed,
        completeness_gaps=gaps,
    )
