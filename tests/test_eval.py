"""Unit tests for Phase 8 evaluation metrics, RAGAS integration, and golden set."""

from pathlib import Path
from types import SimpleNamespace

from eval.metrics import (
    check_citation_validity,
    check_numeric_match,
    compute_abstention_metrics,
    recall_at_k,
    reciprocal_rank,
)
from eval.ragas_eval import RagasSampleInput, evaluate_with_ragas
from eval.run_eval import load_questions

from cite10.answer.schemas import AnswerResponse, Citation, Coverage, LLMClaim


def test_golden_set_meets_minimum_size_and_balance() -> None:
    questions = load_questions(Path("eval/questions.jsonl"))
    assert len(questions) >= 60
    unanswerable = [q for q in questions if not q["answerable"]]
    assert len(unanswerable) >= 12


def test_deterministic_eval_metrics() -> None:
    resp = AnswerResponse(
        question="What was Apple's FY2026 revenue?",
        answer="Apple's FY2026 revenue was $478.83 billion.",
        claims=[
            LLMClaim(
                text="Revenue was $478.83 billion.",
                fact_ids=[1],
                numbers=["$478.83 billion"],
            )
        ],
        citations=[
            Citation(
                citation_id="FACT:1",
                kind="fact",
                fact_id=1,
                company_id="AAPL",
                form="10-K",
                fiscal_year=2026,
                fiscal_period="FY",
                section_item="XBRL",
                accession="0000320193-26-000026",
                source_url="https://sec.gov/aapl",
                excerpt="us-gaap:Revenues = 478,834,000,000.0000 USD",
            )
        ],
        abstained=False,
        coverage=Coverage(companies=["AAPL"], periods=["FY2026 FY"]),
    )
    assert check_citation_validity(resp)
    assert check_numeric_match(resp, 478_834_000_000.0)
    assert not check_numeric_match(resp, 100_000_000_000.0)

    abst = compute_abstention_metrics([(True, False), (False, True), (False, False)])
    assert abst.precision == 1.0
    assert abst.recall == 0.5


def test_ragas_runner_skips_abstentions_and_aggregates(monkeypatch) -> None:
    import ragas.metrics.collections as collections_mod

    class _FakeMetric:
        def __init__(self, **_kwargs) -> None:
            pass

        async def ascore(self, **_kwargs):
            return SimpleNamespace(value=0.92)

    monkeypatch.setattr(collections_mod, "Faithfulness", _FakeMetric)
    monkeypatch.setattr(collections_mod, "AnswerRelevancy", _FakeMetric)

    samples = [
        RagasSampleInput(
            question_id="q01",
            question="What drove Apple gross margin?",
            answer="Services mix drove gross margin higher.",
            retrieved_contexts=["Apple Services gross margin rose due to mix."],
            abstained=False,
        ),
        RagasSampleInput(
            question_id="q57",
            question="What was Amazon AWS revenue?",
            answer="Not found in the indexed filings.",
            retrieved_contexts=[],
            abstained=True,
        ),
    ]
    res = evaluate_with_ragas(samples, llm=object(), embeddings=object())
    assert res.evaluated_count == 1
    assert res.skipped_abstained == 1
    assert res.faithfulness == 0.92
    assert res.answer_relevancy == 0.92
    assert recall_at_k([], gold_company="AAPL", gold_sections=["7"]) == 0.0
    assert reciprocal_rank([], gold_company="AAPL", gold_sections=["7"]) == 0.0
