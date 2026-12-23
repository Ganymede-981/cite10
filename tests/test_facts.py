"""Unit tests for Phase 3 XBRL fact loading and concept lookup."""

import datetime as dt
import json
from pathlib import Path

from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.facts.concepts import lookup_latest_fact, normalize_metric
from cite10.facts.load_xbrl import load_all_xbrl_facts
from cite10.ingest.entities import sync_configured_companies


def test_xbrl_load_duration_ytd_and_restatement(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "xbrl").mkdir(parents=True)
    settings = Settings(
        _env_file=None,
        cite10_data_dir=data_dir,
        cite10_db_url=f"sqlite:///{data_dir / 'test.db'}",
    )
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)

    # Synthetic AAPL-like XBRL fixture testing 3M vs YTD and restatement preference
    sample_xbrl = {
        "cik": 320193,
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2025-09-28",
                                "end": "2026-06-27",
                                "val": 300_000_000_000,
                                "accn": "0000320193-26-000020",
                                "fy": 2026,
                                "fp": "Q3",
                                "form": "10-Q",
                                "filed": "2026-07-31",
                            },
                            {
                                "start": "2026-03-29",
                                "end": "2026-06-27",
                                "val": 90_000_000_000,
                                "accn": "0000320193-26-000020",
                                "fy": 2026,
                                "fp": "Q3",
                                "form": "10-Q",
                                "filed": "2026-07-31",
                            },
                            {
                                "start": "2024-09-29",
                                "end": "2025-09-27",
                                "val": 400_000_000_000,
                                "accn": "0000320193-25-000079",
                                "fy": 2025,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2025-10-31",
                            },
                            {
                                "start": "2024-09-29",
                                "end": "2025-09-27",
                                "val": 401_000_000_000,
                                "accn": "0000320193-26-000026",
                                "fy": 2026,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2026-11-03",
                            },
                        ]
                    }
                }
            }
        },
    }
    (data_dir / "xbrl" / "CIK0000320193.json").write_text(json.dumps(sample_xbrl), encoding="utf-8")

    with factory() as session:
        sync_configured_companies(session, settings)
        # Seed a 10-K filing so AAPL FY-end month resolves to 9
        from cite10.models import Filing

        session.add(
            Filing(
                accession="0000320193-26-000026",
                company_id="AAPL",
                cik=320193,
                form="10-K",
                filing_date=dt.date(2026, 11, 3),
                period_end=dt.date(2026, 9, 26),
                fiscal_year=2026,
                fiscal_period="FY",
                source_url="https://sec.gov/test",
                local_path="data/raw/AAPL/test.htm",
                sha256="abc",
                status="parsed",
            )
        )
        session.commit()

        summary = load_all_xbrl_facts(session, settings, tickers=["AAPL"])
        assert summary.files_processed == 1
        assert summary.facts_inserted == 4

        # Q3 query must return the 3M standalone value (90B), not the 9M YTD value (300B)
        q3 = lookup_latest_fact(
            session,
            company_id="AAPL",
            metric_or_concept="revenue",
            fiscal_year=2026,
            fiscal_period="Q3",
        )
        assert q3 is not None
        assert q3.fact.value == 90_000_000_000

        # FY2025 comparative row inside FY2026 10-K must resolve to FY2025 and prefer latest filed
        fy25 = lookup_latest_fact(
            session,
            company_id="AAPL",
            metric_or_concept="Total Revenue",
            fiscal_year=2025,
            fiscal_period="FY",
        )
        assert fy25 is not None
        assert fy25.fact.value == 401_000_000_000
        assert normalize_metric("R&D") == "rd_expense"
