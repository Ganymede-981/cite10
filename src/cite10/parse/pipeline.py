"""Orchestrate filing parsing, DB persistence, and parse quality reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.models import Filing, Section
from cite10.parse.dei import extract_dei
from cite10.parse.sections import parse_filing_html

REQUIRED_10K_ITEMS = {"1A", "7", "8"}
REQUIRED_10Q_ITEMS = {"P1_I2"}


@dataclass
class FilingParseResult:
    accession: str
    company_id: str
    form: str
    items_found: list[str]
    missing_required_items: list[str]
    table_count: int
    text_length: int
    ok: bool
    error: str | None = None


@dataclass
class ParseReport:
    total_filings: int = 0
    parsed_ok: int = 0
    failed: int = 0
    skipped_cached: int = 0
    results: list[FilingParseResult] = field(default_factory=list)


def parse_all_filings(
    session: Session,
    settings: Settings | None = None,
    *,
    tickers: list[str] | None = None,
    force: bool = False,
) -> ParseReport:
    """Parse downloaded filings into data/parsed/<accession>.json and SQLite section rows."""
    cfg = settings or get_settings()
    cfg.parsed_dir.mkdir(parents=True, exist_ok=True)

    query = select(Filing).order_by(Filing.company_id, Filing.filing_date.desc())
    if tickers:
        query = query.where(Filing.company_id.in_([t.upper() for t in tickers]))
    filings = session.scalars(query).all()

    report = ParseReport(total_filings=len(filings))

    for filing in filings:
        parsed_json_path = cfg.parsed_dir / f"{filing.accession}.json"
        if not force and filing.status in {"parsed", "indexed"} and parsed_json_path.exists():
            report.skipped_cached += 1
            existing_items = [
                s.item_code
                for s in session.scalars(
                    select(Section).where(Section.filing_accession == filing.accession)
                ).all()
            ]
            required = REQUIRED_10K_ITEMS if filing.form == "10-K" else REQUIRED_10Q_ITEMS
            missing = sorted(required - set(existing_items))
            report.results.append(
                FilingParseResult(
                    accession=filing.accession,
                    company_id=filing.company_id,
                    form=filing.form,
                    items_found=existing_items,
                    missing_required_items=missing,
                    table_count=0,
                    text_length=0,
                    ok=not missing,
                )
            )
            if not missing:
                report.parsed_ok += 1
            continue

        raw_path = Path(filing.local_path)
        if not raw_path.exists():
            report.failed += 1
            filing.status = "parse_failed"
            report.results.append(
                FilingParseResult(
                    accession=filing.accession,
                    company_id=filing.company_id,
                    form=filing.form,
                    items_found=[],
                    missing_required_items=[],
                    table_count=0,
                    text_length=0,
                    ok=False,
                    error=f"Missing local file: {raw_path}",
                )
            )
            continue

        html = raw_path.read_text(encoding="utf-8", errors="ignore")
        dei = extract_dei(html)
        if dei.fiscal_year is not None:
            filing.fiscal_year = dei.fiscal_year
        if dei.fiscal_period is not None:
            filing.fiscal_period = dei.fiscal_period
        if dei.period_end is not None:
            filing.period_end = dei.period_end

        parsed = parse_filing_html(html, filing.form)

        # Replace existing section rows for this filing cleanly
        session.execute(delete(Section).where(Section.filing_accession == filing.accession))
        for sec in parsed.sections:
            session.add(
                Section(
                    section_id=f"{filing.accession}:{sec.item_code}",
                    filing_accession=filing.accession,
                    item_code=sec.item_code,
                    title=sec.title,
                    char_start=sec.char_start,
                    char_end=sec.char_end,
                )
            )

        payload = {
            "accession": filing.accession,
            "company_id": filing.company_id,
            "cik": filing.cik,
            "form": filing.form,
            "filing_date": filing.filing_date.isoformat(),
            "period_end": filing.period_end.isoformat(),
            "fiscal_year": filing.fiscal_year,
            "fiscal_period": filing.fiscal_period,
            "source_url": filing.source_url,
            "dei": {
                "document_type": dei.document_type,
                "fiscal_year": dei.fiscal_year,
                "fiscal_period": dei.fiscal_period,
                "period_end": dei.period_end.isoformat() if dei.period_end else None,
            },
            "sections": [asdict(s) for s in parsed.sections],
            "tables": [
                {
                    **asdict(t),
                    "char_offset": parsed.table_offsets.get(t.table_id, 0),
                    "section_item": parsed.table_sections.get(t.table_id, "FULL"),
                }
                for t in parsed.tables
            ],
            "full_text": parsed.full_text,
        }
        parsed_json_path.write_text(json.dumps(payload), encoding="utf-8")

        items_found = [s.item_code for s in parsed.sections]
        required = REQUIRED_10K_ITEMS if filing.form == "10-K" else REQUIRED_10Q_ITEMS
        missing = sorted(required - set(items_found))

        if missing:
            filing.status = "parse_failed"
            report.failed += 1
            ok = False
        else:
            filing.status = "parsed"
            report.parsed_ok += 1
            ok = True

        report.results.append(
            FilingParseResult(
                accession=filing.accession,
                company_id=filing.company_id,
                form=filing.form,
                items_found=items_found,
                missing_required_items=missing,
                table_count=len(parsed.tables),
                text_length=len(parsed.full_text),
                ok=ok,
            )
        )

    session.flush()
    report_path = cfg.parsed_dir / "_parse_report.json"
    report_path.write_text(
        json.dumps([asdict(r) for r in report.results], indent=2),
        encoding="utf-8",
    )
    return report
