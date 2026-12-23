"""Unit tests for Phase 9 FastAPI endpoints."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from cite10.api.main import create_app
from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.ingest.entities import load_company_specs, sync_configured_companies
from cite10.models import Chunk, Fact, Filing


def test_api_health_companies_ask_and_passages(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        _env_file=None,
        cite10_data_dir=data_dir,
        cite10_db_url=f"sqlite:///{data_dir / 'api_test.db'}",
    )
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)

    # Point api/main session_scope to the temp test DB
    from contextlib import contextmanager

    import cite10.api.main as api_main

    @contextmanager
    def _test_scope():
        s = factory()
        try:
            yield s
            s.commit()
        finally:
            s.close()

    monkeypatch.setattr(api_main, "session_scope", _test_scope)

    with factory() as s:
        sync_configured_companies(s, settings)
        s.add(
            Filing(
                accession="0000320193-26-000026",
                company_id="AAPL",
                cik=320193,
                form="10-K",
                filing_date=dt.date(2026, 11, 3),
                period_end=dt.date(2026, 9, 26),
                fiscal_year=2026,
                fiscal_period="FY",
                source_url="https://sec.gov/aapl-2026.htm",
                local_path="data/raw/AAPL/10-K.htm",
                sha256="abc",
                status="indexed",
            )
        )
        s.add(
            Chunk(
                chunk_id="0000320193-26-000026:7:0",
                filing_accession="0000320193-26-000026",
                section_item="7",
                chunk_type="text",
                ordinal=0,
                text="Services gross margin improved in FY2026.",
                table_json=None,
                char_start=10,
                char_end=50,
                token_count=10,
                content_hash="h1",
                is_duplicate=False,
            )
        )
        s.add(
            Fact(
                id=1,
                company_id="AAPL",
                cik=320193,
                concept="us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                unit="USD",
                value=478_834_000_000.0,
                period_start=dt.date(2025, 9, 28),
                period_end=dt.date(2026, 9, 26),
                fiscal_year=2026,
                fiscal_period="FY",
                form="10-K",
                filed=dt.date(2026, 11, 3),
                accession="0000320193-26-000026",
            )
        )
        s.commit()

    replies = iter(
        [
            {
                "intent": "numeric_lookup",
                "companies": ["Apple"],
                "metrics": ["revenue"],
                "period_expressions": ["FY2026"],
                "sections_hint": [],
                "search_query": "Apple FY2026 revenue",
            },
            {
                "answer": "Apple's FY2026 revenue was $478.83 billion.",
                "claims": [
                    {
                        "text": "Apple's FY2026 revenue was $478.83 billion.",
                        "chunk_ids": [],
                        "fact_ids": [1],
                        "numbers": ["$478.83 billion"],
                    }
                ],
                "abstained": False,
            },
        ]
    )

    def fake_llm(**_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(replies))))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
        )

    client = TestClient(create_app(settings=settings, completion_fn=fake_llm))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["indexed_filings"] == 1

    cos = client.get("/companies")
    assert cos.status_code == 200
    assert len(cos.json()) == len(load_company_specs(settings.companies_config_path))

    p = client.get("/passages/0000320193-26-000026:7:0")
    assert p.status_code == 200
    assert "Services gross margin" in p.json()["text"]

    ask_res = client.post("/ask", json={"question": "What was Apple's FY2026 revenue?"})
    assert ask_res.status_code == 200
    body = ask_res.json()
    assert not body["abstained"]
    assert body["citations"][0]["fact_id"] == 1

    # Verify built Stitch frontend is served at / when dist/index.html is present
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><title>Cite10</title></html>", encoding="utf-8")
    ui_client = TestClient(create_app(settings=settings, frontend_dist=dist_dir))
    ui_res = ui_client.get("/")
    assert ui_res.status_code == 200
    assert "Cite10" in ui_res.text
