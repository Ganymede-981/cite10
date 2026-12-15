"""Load SEC XBRL companyfacts JSON files into the relational fact table."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.models import CompanyCIK, Fact, Filing

MIN_PERIOD_END = dt.date(2021, 1, 1)
ALLOWED_FORMS = {"10-K", "10-Q"}


@dataclass
class FactsLoadSummary:
    files_processed: int = 0
    facts_inserted: int = 0
    facts_skipped_old: int = 0


def _discover_xbrl_files(session: Session, xbrl_dir: Path) -> list[tuple[str, int, Path]]:
    """Map each CIK in company_cik to its local XBRL JSON path without duplicates."""
    cik_rows = session.scalars(
        select(CompanyCIK).order_by(CompanyCIK.company_id, CompanyCIK.cik)
    ).all()
    discovered: list[tuple[str, int, Path]] = []
    seen_ciks: set[int] = set()

    for row in cik_rows:
        if row.cik in seen_ciks:
            continue
        cik_file = xbrl_dir / f"CIK{row.cik:010d}.json"
        ticker_file = xbrl_dir / f"{row.ticker}.json"
        if cik_file.exists():
            discovered.append((row.company_id, row.cik, cik_file))
            seen_ciks.add(row.cik)
        elif ticker_file.exists():
            # Verify ticker file actually matches this CIK (avoids XOM.json duplicate)
            try:
                head = json.loads(ticker_file.read_text(encoding="utf-8"))
                if int(head.get("cik", -1)) == row.cik:
                    discovered.append((row.company_id, row.cik, ticker_file))
                    seen_ciks.add(row.cik)
            except (ValueError, KeyError, json.JSONDecodeError):
                continue

    return discovered


def _company_fy_end_months(session: Session) -> dict[str, int]:
    """Determine fiscal year-end month per company from its 10-K filings."""
    months: dict[str, int] = {}
    ten_ks = session.scalars(
        select(Filing).where(Filing.form == "10-K").order_by(Filing.period_end.desc())
    ).all()
    for f in ten_ks:
        if f.company_id not in months:
            # Handle 52/53-week calendars ending in early Jan (e.g. Jan 1 -> Dec) or late Sep
            if f.period_end.month == 1 and f.period_end.day <= 5:
                months[f.company_id] = 12
            else:
                months[f.company_id] = f.period_end.month
    return months


def classify_fiscal_period(
    *,
    form: str,
    period_start: dt.date | None,
    period_end: dt.date,
    fy_end_month: int,
    filing_lookup: dict[str, Filing],
    accession: str,
) -> tuple[int, str] | None:
    """Derive true (fiscal_year, fiscal_period) for a fact item using duration and FY-end."""
    # Direct match if this fact's period_end is the exact period_end of an indexed filing
    if (f := filing_lookup.get(accession)) is not None and abs(
        (f.period_end - period_end).days
    ) <= 6:
        if period_start is not None:
            days = (period_end - period_start).days
            if form == "10-Q" and days > 130:
                if 150 <= days <= 215:
                    return f.fiscal_year, "Q2_YTD"
                if 240 <= days <= 300:
                    return f.fiscal_year, "Q3_YTD"
                return None
            if form == "10-K" and days < 320:
                # 10-K sometimes includes Q4 or partial comparative period
                return None
        return f.fiscal_year, f.fiscal_period

    # Adjust 52/53-week early-month bleed (e.g., Jan 1-5 belongs to prior Dec month)
    eff_month = (
        12
        if (fy_end_month == 12 and period_end.month == 1 and period_end.day <= 5)
        else period_end.month
    )
    eff_year = (
        (period_end.year - 1)
        if (fy_end_month == 12 and period_end.month == 1 and period_end.day <= 5)
        else period_end.year
    )

    fiscal_year = eff_year + 1 if eff_month > fy_end_month else eff_year

    if period_start is None:
        # Instant fact (balance sheet)
        months_since_fy = (eff_month - fy_end_month) % 12
        if months_since_fy == 0:
            return fiscal_year, "FY"
        q = ((months_since_fy - 1) // 3) + 1
        return fiscal_year, f"Q{min(q, 3)}"

    days = (period_end - period_start).days
    if 330 <= days <= 385:
        return fiscal_year, "FY"
    if 65 <= days <= 115:
        months_since_fy = (eff_month - fy_end_month) % 12
        if months_since_fy == 0:
            return fiscal_year, "Q4"
        q = ((months_since_fy - 1) // 3) + 1
        return fiscal_year, f"Q{min(q, 3)}"
    if 150 <= days <= 215:
        return fiscal_year, "Q2_YTD"
    if 240 <= days <= 300:
        return fiscal_year, "Q3_YTD"
    return None


def load_xbrl_file_for_company(
    session: Session,
    *,
    company_id: str,
    cik: int,
    path: Path,
    fy_end_month: int,
    filing_lookup: dict[str, Filing],
) -> tuple[int, int]:
    """Load one XBRL companyfacts JSON into Fact rows idempotently."""
    data = json.loads(path.read_text(encoding="utf-8"))
    facts_root = data.get("facts", {})

    # Replace facts for this (company_id, cik) cleanly so re-runs are idempotent & Postgres-safe
    session.execute(delete(Fact).where(Fact.company_id == company_id, Fact.cik == cik))

    # Deduplicate in-memory by unique constraint key before bulk insert
    deduped: dict[tuple, dict] = {}
    skipped_old = 0

    for taxonomy, concepts in facts_root.items():
        if taxonomy not in {"us-gaap", "dei"}:
            continue
        for tag, concept_obj in concepts.items():
            full_concept = f"{taxonomy}:{tag}"
            for unit, items in concept_obj.get("units", {}).items():
                for item in items:
                    form = str(item.get("form") or "")
                    if form not in ALLOWED_FORMS:
                        continue
                    end_str = item.get("end")
                    filed_str = item.get("filed")
                    accn = item.get("accn")
                    val = item.get("val")
                    if not (end_str and filed_str and accn) or val is None:
                        continue
                    period_end = dt.date.fromisoformat(end_str)
                    if period_end < MIN_PERIOD_END:
                        skipped_old += 1
                        continue
                    filed = dt.date.fromisoformat(filed_str)
                    start_str = item.get("start")
                    period_start = dt.date.fromisoformat(start_str) if start_str else None

                    classified = classify_fiscal_period(
                        form=form,
                        period_start=period_start,
                        period_end=period_end,
                        fy_end_month=fy_end_month,
                        filing_lookup=filing_lookup,
                        accession=accn,
                    )
                    if classified is None:
                        continue
                    fiscal_year, fiscal_period = classified

                    key = (
                        company_id,
                        cik,
                        full_concept,
                        unit,
                        period_start,
                        period_end,
                        accn,
                    )
                    deduped[key] = {
                        "company_id": company_id,
                        "cik": cik,
                        "concept": full_concept,
                        "unit": unit[:64],
                        "value": float(val),
                        "period_start": period_start,
                        "period_end": period_end,
                        "fiscal_year": fiscal_year,
                        "fiscal_period": fiscal_period,
                        "form": form,
                        "filed": filed,
                        "accession": accn,
                    }

    rows = list(deduped.values())
    if rows:
        # Insert in batches to stay under SQLite parameter limits
        batch_size = 2000
        for i in range(0, len(rows), batch_size):
            session.bulk_insert_mappings(Fact, rows[i : i + batch_size])
    return len(rows), skipped_old


def load_all_xbrl_facts(
    session: Session,
    settings: Settings | None = None,
    *,
    tickers: list[str] | None = None,
) -> FactsLoadSummary:
    """Load XBRL facts for all configured companies into SQLite."""
    cfg = settings or get_settings()
    files = _discover_xbrl_files(session, cfg.xbrl_dir)
    if tickers:
        allowed = {t.upper() for t in tickers}
        files = [f for f in files if f[0] in allowed]

    fy_months = _company_fy_end_months(session)
    filings = session.scalars(select(Filing)).all()
    filing_lookup = {f.accession: f for f in filings}

    summary = FactsLoadSummary()
    for company_id, cik, path in files:
        fy_end_month = fy_months.get(company_id, 12)
        inserted, skipped_old = load_xbrl_file_for_company(
            session,
            company_id=company_id,
            cik=cik,
            path=path,
            fy_end_month=fy_end_month,
            filing_lookup=filing_lookup,
        )
        summary.files_processed += 1
        summary.facts_inserted += inserted
        summary.facts_skipped_old += skipped_old

    session.flush()
    return summary
