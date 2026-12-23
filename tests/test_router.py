"""Unit tests for Phase 6 query understanding, entity/period resolution, and routing."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

from qdrant_client import QdrantClient

from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.ingest.entities import sync_configured_companies
from cite10.models import Fact, Filing
from cite10.query.router import route_query
from cite10.query.understand import resolve_companies, resolve_periods_for_company, understand_query


def _fake_completion(payload: dict):
    def _fn(**_kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=f"<think>planning</think>\n```json\n{json.dumps(payload)}\n```"
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    return _fn


def test_entity_and_fiscal_period_resolution(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)

    with factory() as session:
        sync_configured_companies(session)
        # Seed WMT (Jan FY) and AAPL (Sep FY) filings
        for cid, fdate, pend, fy, fp, form in [
            ("WMT", dt.date(2026, 11, 30), dt.date(2026, 10, 31), 2027, "Q3", "10-Q"),
            ("WMT", dt.date(2026, 8, 28), dt.date(2026, 7, 31), 2027, "Q2", "10-Q"),
            ("WMT", dt.date(2026, 5, 29), dt.date(2026, 4, 30), 2027, "Q1", "10-Q"),
            ("WMT", dt.date(2026, 3, 13), dt.date(2026, 1, 31), 2026, "FY", "10-K"),
            ("AAPL", dt.date(2026, 11, 3), dt.date(2026, 9, 26), 2026, "FY", "10-K"),
        ]:
            session.add(
                Filing(
                    accession=f"{cid}-{fy}-{fp}",
                    company_id=cid,
                    cik=1,
                    form=form,
                    filing_date=fdate,
                    period_end=pend,
                    fiscal_year=fy,
                    fiscal_period=fp,
                    source_url=f"https://sec.gov/{cid}-{fy}-{fp}",
                    local_path=f"data/raw/{cid}/{fy}_{fp}.htm",
                    sha256="x",
                    status="indexed",
                )
            )
        session.add(
            Fact(
                company_id="WMT",
                cik=104169,
                concept="us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                unit="USD",
                value=186_757_000_000.0,
                period_start=dt.date(2026, 8, 1),
                period_end=dt.date(2026, 10, 31),
                fiscal_year=2027,
                fiscal_period="Q3",
                form="10-Q",
                filed=dt.date(2026, 11, 30),
                accession="WMT-2027-Q3",
            )
        )
        session.commit()

        resolved, unresolved = resolve_companies(session, ["Walmart Inc", "ExxonMobil", "ZebraCo"])
        assert resolved == ["WMT", "XOM"]
        assert unresolved == ["ZebraCo"]

        # "last 4 quarters" anchors to latest indexed WMT filing (FY2027 Q3 -> FY2026 FY)
        pts = resolve_periods_for_company(session, "WMT", ["last 4 quarters"])
        assert [(p.fiscal_year, p.fiscal_period) for p in pts] == [
            (2027, "Q3"),
            (2027, "Q2"),
            (2027, "Q1"),
            (2026, "FY"),
        ]

        # Numeric lookup routes directly to SQL without calling Qdrant
        settings = Settings(_env_file=None)
        fake_llm = _fake_completion(
            {
                "intent": "numeric_lookup",
                "companies": ["Walmart"],
                "metrics": ["revenue"],
                "period_expressions": ["Q3 2027"],
                "sections_hint": [],
                "search_query": "Walmart Q3 2027 revenue",
            }
        )
        routed = route_query(
            session,
            "What was Walmart's revenue in Q3 FY2027?",
            client=QdrantClient(":memory:"),
            settings=settings,
            completion_fn=fake_llm,
        )
        assert routed.out_of_scope_reason is None
        assert len(routed.facts) == 1
        assert routed.facts[0].value == 186_757_000_000.0
        assert routed.chunks == []

        # Unindexed company routes cleanly to out_of_scope
        uq_oos = understand_query(
            session,
            "What was ZebraCo's revenue?",
            settings=settings,
            completion_fn=_fake_completion(
                {
                    "intent": "numeric_lookup",
                    "companies": ["ZebraCo"],
                    "metrics": ["revenue"],
                    "period_expressions": ["latest"],
                    "sections_hint": [],
                    "search_query": "ZebraCo revenue",
                }
            ),
        )
        assert uq_oos.intent == "out_of_scope"
        assert uq_oos.unresolved_companies == ["ZebraCo"]
