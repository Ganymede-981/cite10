"""Unit tests for Phase 7 grounded generation, LangGraph corrective loop, and verifier."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

from cite10.answer.generate import answer_question
from cite10.answer.schemas import LLMAnswerDraft, LLMClaim
from cite10.answer.verify import verify_draft
from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.ingest.entities import seed_pilot_companies
from cite10.models import Filing
from cite10.query.retrieve import RetrievedChunk
from cite10.query.router import FactRecord, RoutedContext
from cite10.query.understand import PeriodTarget, UnderstoodQuery


def _chunk(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        company_id="AAPL",
        ticker="AAPL",
        form="10-K",
        fiscal_year=2026,
        fiscal_period="FY",
        period_end="2026-09-26",
        filing_date="2026-11-03",
        section_item="7",
        chunk_type="text",
        accession="0000320193-26-000026",
        text=text,
        table_json=None,
        char_start=100,
        char_end=300,
        source_url="https://sec.gov/aapl-20260926.htm",
        score=1.0,
    )


def _fact(fid: int, val: float) -> FactRecord:
    return FactRecord(
        fact_id=fid,
        company_id="AAPL",
        metric="revenue",
        concept="us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        unit="USD",
        value=val,
        period_start="2025-09-28",
        period_end="2026-09-26",
        fiscal_year=2026,
        fiscal_period="FY",
        form="10-K",
        filed="2026-11-03",
        accession="0000320193-26-000026",
    )


def test_verifier_scale_and_citation_checks() -> None:
    chunks = [_chunk("c1", "*(Units: in millions)*\nServices net sales were 109,417.")]
    facts = [_fact(1, 478_834_000_000.0)]

    # Valid scaled numbers ($478.8 billion ~ 478.834B; 109,417 million ~ 109,417 in millions)
    ok_draft = LLMAnswerDraft(
        answer="Apple FY2026 revenue was $478.8 billion.",
        claims=[
            LLMClaim(
                text="Apple FY2026 revenue was $478.8 billion.",
                fact_ids=[1],
                numbers=["$478.8 billion"],
            ),
            LLMClaim(
                text="Services net sales were $109,417 million.",
                chunk_ids=["c1"],
                numbers=["$109,417 million"],
            ),
        ],
    )
    assert verify_draft(ok_draft, chunks, facts).ok

    # Rejects unknown chunk_id
    bad_id = LLMAnswerDraft(
        answer="Fake citation.",
        claims=[LLMClaim(text="Fake.", chunk_ids=["hallucinated:99"])],
    )
    res_bad_id = verify_draft(bad_id, chunks, facts)
    assert not res_bad_id.ok
    assert "hallucinated:99" in res_bad_id.errors[0]

    # Rejects fabricated number
    bad_num = LLMAnswerDraft(
        answer="Apple revenue was $999 billion.",
        claims=[LLMClaim(text="Revenue $999B.", fact_ids=[1], numbers=["$999 billion"])],
    )
    res_bad_num = verify_draft(bad_num, chunks, facts)
    assert not res_bad_num.ok


def test_langgraph_repairs_bad_citation_and_abstains_on_oos(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)
    settings = Settings(_env_file=None)

    with factory() as session:
        seed_pilot_companies(session)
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
                source_url="https://sec.gov/aapl-20260926.htm",
                local_path="data/raw/AAPL/test.htm",
                sha256="abc",
                status="indexed",
            )
        )
        session.commit()

        routed = RoutedContext(
            understood=UnderstoodQuery(
                question="What was Apple's FY2026 revenue?",
                intent="numeric_lookup",
                company_ids=["AAPL"],
                unresolved_companies=[],
                metrics=["revenue"],
                periods_by_company={"AAPL": [PeriodTarget(2026, "FY", "10-K")]},
                sections_hint=[],
                search_query="Apple FY2026 revenue",
            ),
            facts=[_fact(1, 478_834_000_000.0)],
            chunks=[],
        )

        # First draft cites invalid fact_id 999; second draft repairs to valid fact_id 1
        drafts = iter(
            [
                {
                    "answer": "Revenue was $478.83 billion.",
                    "claims": [
                        {
                            "text": "Revenue was $478.83 billion.",
                            "chunk_ids": [],
                            "fact_ids": [999],
                            "numbers": ["$478.83 billion"],
                        }
                    ],
                    "abstained": False,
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

        def fake_completion(**_kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(drafts))))
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
            )

        resp = answer_question(
            session,
            "What was Apple's FY2026 revenue?",
            routed_override=routed,
            settings=settings,
            completion_fn=fake_completion,
        )
        assert not resp.abstained
        assert len(resp.citations) == 1
        assert resp.citations[0].fact_id == 1

        # Out-of-scope must abstain immediately without calling generator LLM
        oos_routed = RoutedContext(
            understood=UnderstoodQuery(
                question="What was SpaceX's 2025 revenue?",
                intent="out_of_scope",
                company_ids=[],
                unresolved_companies=["SpaceX"],
                metrics=["revenue"],
                periods_by_company={},
                sections_hint=[],
                search_query="SpaceX revenue",
            ),
            out_of_scope_reason="Unindexed companies requested: SpaceX.",
        )
        oos_resp = answer_question(
            session,
            "What was SpaceX's 2025 revenue?",
            routed_override=oos_routed,
            settings=settings,
        )
        assert oos_resp.abstained
        assert "Not found in the indexed filings" in oos_resp.answer


def test_default_completion_retries_on_429(monkeypatch) -> None:
    import litellm

    from cite10 import llm as llm_mod

    calls = 0
    slept: list[float] = []

    def fake_completion(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("429 Too Many Requests: Please try again in 2.5s.")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: slept.append(s))

    res = llm_mod._default_completion(
        model="groq/qwen/qwen3.8-27b",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
    )
    assert calls == 2
    assert slept == [5.0]
    assert res.choices[0].message.content == '{"ok": true}'
