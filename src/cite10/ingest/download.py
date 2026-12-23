"""SEC EDGAR downloader wrapping scraper.py with multi-CIK and DB tracking."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scraper  # noqa: E402

from cite10.config import Settings, get_settings  # noqa: E402
from cite10.ingest.entities import (  # noqa: E402
    onboard_company_from_edgar,
    sync_configured_companies,
)
from cite10.models import Company, CompanyCIK, Filing  # noqa: E402

TARGET_FORMS = {"10-K", "10-Q"}
AMENDMENT_FORMS = {"10-K/A", "10-Q/A"}


@dataclass(frozen=True)
class FilingRef:
    company_id: str
    cik: int
    form: str
    filing_date: str
    period_end: str
    accession: str
    doc: str
    url: str


@dataclass
class IngestSummary:
    companies_processed: int = 0
    filings_registered: int = 0
    filings_downloaded: int = 0
    filings_skipped_existing: int = 0
    amendments_skipped: int = 0
    xbrl_downloaded: int = 0


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configure_scraper(settings: Settings) -> None:
    """Apply configured User-Agent and throttling to the wrapped scraper module."""
    if "example.com" in settings.sec_user_agent.lower():
        raise ValueError(
            "SEC_USER_AGENT must be set to a real Name + Email (not example.com) "
            "before making requests to SEC EDGAR."
        )
    scraper.MIN_INTERVAL = settings.sec_min_interval
    scraper.session.headers.update(
        {"User-Agent": settings.sec_user_agent, "Accept-Encoding": "gzip, deflate"}
    )


def fetch_submissions_for_cik(
    cik: int,
    settings: Settings,
    *,
    refresh: bool = False,
) -> dict:
    """Fetch (or read cached) SEC EDGAR submissions JSON for a 10-digit CIK."""
    cache_dir = settings.cite10_data_dir / "submissions"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"CIK{cik:010d}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    _configure_scraper(settings)
    data = scraper.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _extract_block_rows(
    block: dict,
    cutoff: str,
    company_id: str,
    cik: int,
) -> tuple[list[FilingRef], int]:
    """Extract target filings and count skipped amendments from one EDGAR column block."""
    refs: list[FilingRef] = []
    amendments = 0
    for i, form in enumerate(block.get("form", [])):
        filed = block["filingDate"][i]
        if filed < cutoff:
            continue
        if form in AMENDMENT_FORMS:
            amendments += 1
            continue
        if form not in TARGET_FORMS:
            continue
        accession = block["accessionNumber"][i]
        doc = block["primaryDocument"][i]
        refs.append(
            FilingRef(
                company_id=company_id,
                cik=cik,
                form=form,
                filing_date=filed,
                period_end=block["reportDate"][i] or filed,
                accession=accession,
                doc=doc,
                url=scraper.filing_url(cik, accession, doc),
            )
        )
    return refs, amendments


def list_company_filings_from_edgar(
    session: Session,
    company_id: str,
    cutoff: str,
    settings: Settings,
    *,
    refresh: bool = False,
) -> tuple[list[FilingRef], int]:
    """List all 10-K/10-Q filings across all CIKs for a company since cutoff."""
    cik_rows = session.scalars(select(CompanyCIK).where(CompanyCIK.company_id == company_id)).all()
    seen_accessions: set[str] = set()
    all_refs: list[FilingRef] = []
    amendments_total = 0

    for cik_row in cik_rows:
        sub = fetch_submissions_for_cik(cik_row.cik, settings, refresh=refresh)
        recent_refs, recent_amends = _extract_block_rows(
            sub["filings"]["recent"], cutoff, company_id, cik_row.cik
        )
        amendments_total += recent_amends
        for ref in recent_refs:
            if ref.accession not in seen_accessions:
                seen_accessions.add(ref.accession)
                all_refs.append(ref)

        for extra in sub["filings"].get("files", []):
            if extra.get("filingTo", "9999-12-31") < cutoff:
                continue
            extra_cache = settings.cite10_data_dir / "submissions" / extra["name"]
            if extra_cache.exists() and not refresh:
                older = json.loads(extra_cache.read_text(encoding="utf-8"))
            else:
                _configure_scraper(settings)
                older = scraper.get(f"https://data.sec.gov/submissions/{extra['name']}").json()
                extra_cache.parent.mkdir(parents=True, exist_ok=True)
                extra_cache.write_text(json.dumps(older), encoding="utf-8")

            older_refs, older_amends = _extract_block_rows(older, cutoff, company_id, cik_row.cik)
            amendments_total += older_amends
            for ref in older_refs:
                if ref.accession not in seen_accessions:
                    seen_accessions.add(ref.accession)
                    all_refs.append(ref)

    all_refs.sort(key=lambda r: (r.filing_date, r.accession), reverse=True)
    return all_refs, amendments_total


def _provisional_fiscal_labels(form: str, period_end: dt.date) -> tuple[int, str]:
    """Provisional fiscal year/period before Phase 2 inline-XBRL dei extraction."""
    if form == "10-K":
        return period_end.year, "FY"
    quarter = ((period_end.month - 1) // 3) + 1
    return period_end.year, f"Q{min(quarter, 3)}"


def _load_manifest_accessions(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return {row["accession"] for row in reader if row.get("accession")}


def _append_manifest_row(manifest_path: Path, row: list[str | int]) -> None:
    is_new = not manifest_path.exists()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(
                ["ticker", "cik", "form", "filed", "period", "accession", "url", "local_path"]
            )
        writer.writerow(row)


def _upsert_filing(
    session: Session,
    *,
    accession: str,
    company_id: str,
    cik: int,
    form: str,
    filing_date: dt.date,
    period_end: dt.date,
    source_url: str,
    local_path: Path,
) -> bool:
    """Register or update a downloaded filing row in SQLite. Returns True if newly inserted."""
    sha = compute_sha256(local_path)
    existing = session.get(Filing, accession)
    if existing is None:
        fy, fp = _provisional_fiscal_labels(form, period_end)
        session.add(
            Filing(
                accession=accession,
                company_id=company_id,
                cik=cik,
                form=form,
                filing_date=filing_date,
                period_end=period_end,
                fiscal_year=fy,
                fiscal_period=fp,
                source_url=source_url,
                local_path=str(local_path),
                sha256=sha,
                status="downloaded",
            )
        )
        return True
    existing.local_path = str(local_path)
    existing.sha256 = sha
    return False


def sync_existing_manifest(session: Session, settings: Settings) -> int:
    """Import already-downloaded filings from data/manifest.csv into the filing table."""
    if not settings.manifest_path.exists():
        return 0
    registered = 0
    with settings.manifest_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            accession = row["accession"]
            local_path = Path(row["local_path"])
            if not local_path.exists():
                continue
            company_id = row["ticker"].upper()
            if session.get(Company, company_id) is None:
                continue
            inserted = _upsert_filing(
                session,
                accession=accession,
                company_id=company_id,
                cik=int(row["cik"]),
                form=row["form"],
                filing_date=dt.date.fromisoformat(row["filed"]),
                period_end=dt.date.fromisoformat(row["period"]),
                source_url=row["url"],
                local_path=local_path,
            )
            if inserted:
                registered += 1
    session.flush()
    return registered


def _ensure_xbrl_for_cik(
    cik: int,
    primary_ticker: str,
    num_ciks: int,
    settings: Settings,
    *,
    refresh: bool = False,
) -> bool:
    """Ensure XBRL companyfacts JSON exists locally for a CIK without redundant fetches."""
    settings.xbrl_dir.mkdir(parents=True, exist_ok=True)
    cik_path = settings.xbrl_dir / f"CIK{cik:010d}.json"
    legacy_ticker_path = settings.xbrl_dir / f"{primary_ticker}.json"

    if not refresh and cik_path.exists():
        return False
    # Reuse existing single-CIK legacy file if present to avoid re-downloading 4-8MB JSON
    if not refresh and num_ciks == 1 and legacy_ticker_path.exists():
        return False

    _configure_scraper(settings)
    resp = scraper.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    cik_path.write_bytes(resp.content)
    return True


def run_ingest(
    session: Session,
    settings: Settings | None = None,
    *,
    tickers: list[str] | None = None,
    refresh_submissions: bool = False,
    refresh_xbrl: bool = False,
    local_only: bool = False,
    skip_indexed_in_db: bool = True,
) -> IngestSummary:
    """Run idempotent ingestion: sync configured entities, manifest, and download missing data."""
    cfg = settings or get_settings()
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    cfg.xbrl_dir.mkdir(parents=True, exist_ok=True)

    sync_configured_companies(session, cfg)
    summary = IngestSummary()
    summary.filings_registered += sync_existing_manifest(session, cfg)

    if local_only:
        return summary

    if tickers:
        for raw_t in tickers:
            t_up = raw_t.strip().upper()
            if t_up and session.get(Company, t_up) is None:
                onboard_company_from_edgar(session, t_up, settings=cfg)

    cutoff = (dt.date.today() - dt.timedelta(days=365 * cfg.years_back)).isoformat()
    manifest_accessions = _load_manifest_accessions(cfg.manifest_path)

    query = select(Company)
    if tickers:
        upper = [t.upper() for t in tickers]
        query = query.where(Company.primary_ticker.in_(upper))
    companies = session.scalars(query).all()

    for company in companies:
        summary.companies_processed += 1
        refs, amendments = list_company_filings_from_edgar(
            session, company.company_id, cutoff, cfg, refresh=refresh_submissions
        )
        summary.amendments_skipped += amendments

        company_dir = cfg.raw_dir / company.primary_ticker
        company_dir.mkdir(parents=True, exist_ok=True)
        company_downloaded = 0

        for ref in refs:
            suffix = Path(ref.doc).suffix or ".htm"
            filename = f"{ref.form}_{ref.period_end}_{ref.accession}{suffix}"
            local_path = company_dir / filename
            existing_db = session.get(Filing, ref.accession)

            if (
                skip_indexed_in_db
                and existing_db is not None
                and existing_db.status == "indexed"
                and not local_path.exists()
            ):
                # In stateless runners (e.g. GitHub Actions), already-indexed filings live in
                # the remote DB + Qdrant and do not need to be re-downloaded from EDGAR.
                summary.filings_skipped_existing += 1
                continue

            if not local_path.exists():
                _configure_scraper(cfg)
                resp = scraper.get(ref.url)
                local_path.write_bytes(resp.content)
                summary.filings_downloaded += 1
                company_downloaded += 1
            else:
                summary.filings_skipped_existing += 1

            if ref.accession not in manifest_accessions:
                _append_manifest_row(
                    cfg.manifest_path,
                    [
                        company.primary_ticker,
                        ref.cik,
                        ref.form,
                        ref.filing_date,
                        ref.period_end,
                        ref.accession,
                        ref.url,
                        str(local_path),
                    ],
                )
                manifest_accessions.add(ref.accession)

            if _upsert_filing(
                session,
                accession=ref.accession,
                company_id=company.company_id,
                cik=ref.cik,
                form=ref.form,
                filing_date=dt.date.fromisoformat(ref.filing_date),
                period_end=dt.date.fromisoformat(ref.period_end),
                source_url=ref.url,
                local_path=local_path,
            ):
                summary.filings_registered += 1

        ciks = session.scalars(
            select(CompanyCIK).where(CompanyCIK.company_id == company.company_id)
        ).all()
        # In stateless mode, skip XBRL download when nothing new was filed unless refresh_xbrl=True
        has_missing_xbrl = any(
            not (cfg.xbrl_dir / f"CIK{c.cik:010d}.json").exists()
            and not (len(ciks) == 1 and (cfg.xbrl_dir / f"{company.primary_ticker}.json").exists())
            for c in ciks
        )
        all_indexed = bool(refs) and all(
            (row := session.get(Filing, r.accession)) is not None and row.status == "indexed"
            for r in refs
        )
        if refresh_xbrl or company_downloaded > 0 or (has_missing_xbrl and not all_indexed):
            for cik_row in ciks:
                if _ensure_xbrl_for_cik(
                    cik_row.cik,
                    company.primary_ticker,
                    len(ciks),
                    cfg,
                    refresh=refresh_xbrl or company_downloaded > 0,
                ):
                    summary.xbrl_downloaded += 1

    session.flush()
    return summary
