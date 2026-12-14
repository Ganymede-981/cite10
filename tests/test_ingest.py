"""Tests for Phase 1 entity seeding, multi-CIK ingestion, and completeness checks."""

import json
from pathlib import Path
from types import SimpleNamespace

import scraper
from sqlalchemy import select

from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.ingest.completeness import check_completeness
from cite10.ingest.download import run_ingest
from cite10.ingest.entities import get_company_ciks, resolve_company_id, seed_pilot_companies
from cite10.models import Filing


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        _env_file=None,
        sec_user_agent="Cite10 TestSuite test@cite10.dev",
        cite10_data_dir=data_dir,
        cite10_db_url=f"sqlite:///{data_dir / 'test.db'}",
    )


def test_seed_entities_and_xom_dual_cik(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    session_factory = get_session_factory(engine)

    with session_factory() as session:
        seed_pilot_companies(session)
        seed_pilot_companies(session)  # idempotent
        xom_ciks = {c.cik for c in get_company_ciks(session, "XOM")}
        assert xom_ciks == {34088, 2115436}
        assert resolve_company_id(session, "Apple Inc.") == "AAPL"
        assert resolve_company_id(session, "ExxonMobil") == "XOM"


def test_multi_cik_ingest_and_completeness(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path)
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    session_factory = get_session_factory(engine)

    submissions_by_url = {
        "https://data.sec.gov/submissions/CIK0002115436.json": {
            "filings": {
                "recent": {
                    "form": ["10-Q"],
                    "filingDate": ["2026-11-02"],
                    "reportDate": ["2026-09-30"],
                    "accessionNumber": ["0002115436-26-000020"],
                    "primaryDocument": ["xom-20260930.htm"],
                },
                "files": [],
            }
        },
        "https://data.sec.gov/submissions/CIK0000034088.json": {
            "filings": {
                "recent": {
                    "form": ["10-K", "10-K/A"],
                    "filingDate": ["2026-02-20", "2026-03-01"],
                    "reportDate": ["2025-12-31", "2025-12-31"],
                    "accessionNumber": ["0000034088-26-000010", "0000034088-26-000015"],
                    "primaryDocument": ["xom-20251231.htm", "xom-20251231a.htm"],
                },
                "files": [],
            }
        },
    }

    def fake_get(url: str):
        if url in submissions_by_url:
            payload = submissions_by_url[url]
            return SimpleNamespace(
                json=lambda p=payload: p,
                content=json.dumps(payload).encode("utf-8"),
            )
        if "companyfacts" in url:
            payload = {"facts": {"us-gaap": {}}}
            return SimpleNamespace(content=json.dumps(payload).encode("utf-8"))
        return SimpleNamespace(content=b"<html><body>10-K filing content</body></html>")

    monkeypatch.setattr(scraper, "get", fake_get)

    with session_factory() as session:
        summary = run_ingest(session, settings, tickers=["XOM"])
        assert summary.filings_downloaded == 2
        assert summary.amendments_skipped == 1
        assert summary.xbrl_downloaded == 2
        session.commit()

        filings = session.scalars(select(Filing).where(Filing.company_id == "XOM")).all()
        assert {f.cik for f in filings} == {2115436, 34088}

        # Re-running must be idempotent with zero additional downloads
        summary2 = run_ingest(session, settings, tickers=["XOM"])
        assert summary2.filings_downloaded == 0
        assert summary2.xbrl_downloaded == 0

        reports = check_completeness(session, settings, tickers=["XOM"])
        assert len(reports) == 1
        assert reports[0].is_complete
        assert reports[0].present_10k == 1
        assert reports[0].present_10q == 1
