"""Completeness checker comparing local filings against SEC EDGAR submissions."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.ingest.download import list_company_filings_from_edgar
from cite10.models import Company, Filing


@dataclass
class CompanyCompleteness:
    company_id: str
    expected_10k: int
    expected_10q: int
    present_10k: int
    present_10q: int
    amendments_skipped: int
    missing_accessions: list[str] = field(default_factory=list)
    missing_files_on_disk: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return not self.missing_accessions and not self.missing_files_on_disk


def check_completeness(
    session: Session,
    settings: Settings | None = None,
    *,
    tickers: list[str] | None = None,
    offline: bool = False,
    refresh: bool = False,
    check_local_files: bool = True,
) -> list[CompanyCompleteness]:
    """Compare DB + optional local files against EDGAR submissions."""
    cfg = settings or get_settings()
    cutoff = (dt.date.today() - dt.timedelta(days=365 * cfg.years_back)).isoformat()
    query = select(Company).order_by(Company.company_id)
    if tickers:
        query = query.where(Company.primary_ticker.in_([t.upper() for t in tickers]))
    companies = session.scalars(query).all()
    reports: list[CompanyCompleteness] = []

    for company in companies:
        db_filings = session.scalars(
            select(Filing).where(Filing.company_id == company.company_id)
        ).all()
        db_by_acc = {f.accession: f for f in db_filings}

        missing_files = (
            [f.accession for f in db_filings if not Path(f.local_path).exists()]
            if check_local_files
            else []
        )
        present_10k = sum(1 for f in db_filings if f.form == "10-K")
        present_10q = sum(1 for f in db_filings if f.form == "10-Q")

        if offline:
            reports.append(
                CompanyCompleteness(
                    company_id=company.company_id,
                    expected_10k=present_10k,
                    expected_10q=present_10q,
                    present_10k=present_10k,
                    present_10q=present_10q,
                    amendments_skipped=0,
                    missing_accessions=[],
                    missing_files_on_disk=missing_files,
                )
            )
            continue

        refs, amendments = list_company_filings_from_edgar(
            session, company.company_id, cutoff, cfg, refresh=refresh
        )
        expected_10k = sum(1 for r in refs if r.form == "10-K")
        expected_10q = sum(1 for r in refs if r.form == "10-Q")
        missing_acc = [
            f"{r.accession} ({r.form} {r.period_end})" for r in refs if r.accession not in db_by_acc
        ]
        reports.append(
            CompanyCompleteness(
                company_id=company.company_id,
                expected_10k=expected_10k,
                expected_10q=expected_10q,
                present_10k=present_10k,
                present_10q=present_10q,
                amendments_skipped=amendments,
                missing_accessions=missing_acc,
                missing_files_on_disk=missing_files,
            )
        )

    return reports
