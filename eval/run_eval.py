"""Evaluation runner supporting retrieval-only (CI) and full RAGAS modes."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sqlalchemy.orm import Session
from tqdm import tqdm

from cite10.answer.generate import answer_question
from cite10.config import Settings, get_settings
from cite10.query.retrieve import RetrievalFilters, hybrid_retrieve
from eval.metrics import (
    check_citation_validity,
    check_numeric_match,
    compute_abstention_metrics,
    recall_at_k,
    reciprocal_rank,
)
from eval.ragas_eval import RagasSampleInput, evaluate_with_ragas


@dataclass
class QuestionEvalRecord:
    id: str
    qtype: str
    answerable: bool
    passed: bool
    recall_at_10: float | None = None
    mrr: float | None = None
    numeric_match: bool | None = None
    citation_valid: bool | None = None
    abstained: bool | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    latency_ms: float = 0.0
    tokens: int = 0
    failure_reason: str | None = None


@dataclass
class EvalScorecard:
    mode: str
    total_questions: int
    recall_at_10: float | None = None
    mrr: float | None = None
    numeric_accuracy: float | None = None
    citation_validity_rate: float | None = None
    abstention_precision: float | None = None
    abstention_recall: float | None = None
    ragas_faithfulness: float | None = None
    ragas_answer_relevancy: float | None = None
    avg_latency_ms: float = 0.0
    total_tokens: int = 0
    failures: list[QuestionEvalRecord] = field(default_factory=list)
    records: list[QuestionEvalRecord] = field(default_factory=list)


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load golden questions JSONL file."""
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            items.append(json.loads(stripped))
    return items


def run_evaluation(
    session: Session,
    *,
    questions_path: Path = Path("eval/questions.jsonl"),
    settings: Settings | None = None,
    retrieval_only: bool = False,
    with_ragas: bool = False,
    limit: int | None = None,
    tickers: list[str] | None = None,
    client: QdrantClient | None = None,
    embedder: Any = None,
    reranker: Any = None,
    completion_fn: Any = None,
    ragas_llm: Any = None,
    ragas_embeddings: Any = None,
    save_report: bool = True,
    show_progress: bool = True,
) -> EvalScorecard:
    """Execute golden-set evaluation in retrieval-only, deterministic, or full RAGAS mode."""
    cfg = settings or get_settings()
    questions = load_questions(questions_path)
    if tickers:
        allowed = {t.upper() for t in tickers}
        questions = [
            q
            for q in questions
            if (
                (isinstance(q.get("company"), str) and q["company"].upper() in allowed)
                or (
                    isinstance(q.get("company"), list)
                    and any(c.upper() in allowed for c in q["company"])
                )
            )
        ]
    if limit is not None:
        questions = questions[:limit]

    records: list[QuestionEvalRecord] = []
    ragas_inputs: list[RagasSampleInput] = []
    abstention_pairs: list[tuple[bool, bool]] = []

    eval_items = (
        [q for q in questions if bool(q.get("answerable", True)) and q["type"] != "single_number"]
        if retrieval_only
        else questions
    )
    pbar = tqdm(
        eval_items,
        desc=f"Eval ({'retrieval' if retrieval_only else 'QA'})",
        unit="q",
        disable=not show_progress,
    )

    for q in pbar:
        qid = q["id"]
        qtype = q["type"]
        answerable = bool(q.get("answerable", True))
        expected = q.get("expected") or {}
        gold_company = q.get("company")
        gold_sections = expected.get("gold_sections")
        pbar.set_postfix_str(f"{qid} ({qtype})")

        if retrieval_only:
            comp_filter = gold_company if isinstance(gold_company, str) else None
            hits = hybrid_retrieve(
                session,
                q["question"],
                filters=RetrievalFilters(company_id=comp_filter),
                top_k=10,
                client=client,
                embedder=embedder,
                settings=cfg,
            )
            r10 = recall_at_k(hits, gold_company=gold_company, gold_sections=gold_sections, k=10)
            mrr_val = reciprocal_rank(hits, gold_company=gold_company, gold_sections=gold_sections)
            passed = r10 == 1.0
            records.append(
                QuestionEvalRecord(
                    id=qid,
                    qtype=qtype,
                    answerable=answerable,
                    passed=passed,
                    recall_at_10=r10,
                    mrr=mrr_val,
                    failure_reason=None
                    if passed
                    else f"Missed gold company={gold_company} sections={gold_sections}",
                )
            )
            pbar.set_postfix_str(f"{qid} R@10={int(r10)}")
            continue

        resp = answer_question(
            session,
            q["question"],
            client=client,
            embedder=embedder,
            reranker=reranker,
            settings=cfg,
            completion_fn=completion_fn,
        )
        cit_ok = check_citation_validity(resp)
        abstention_pairs.append((answerable, resp.abstained))

        num_ok: bool | None = None
        if answerable and "value" in expected:
            num_ok = check_numeric_match(resp, float(expected["value"]))

        failure_reasons: list[str] = []
        if not cit_ok:
            failure_reasons.append("invalid_or_missing_citations")
        if answerable and resp.abstained:
            failure_reasons.append(f"false_abstention: {resp.abstention_reason}")
        if (not answerable) and (not resp.abstained):
            failure_reasons.append("failed_to_abstain_on_unanswerable")
        if num_ok is False:
            failure_reasons.append(f"numeric_mismatch (expected={expected.get('value')})")

        passed = not failure_reasons
        pbar.set_postfix_str(f"{qid} {'OK' if passed else 'FAIL'}")
        records.append(
            QuestionEvalRecord(
                id=qid,
                qtype=qtype,
                answerable=answerable,
                passed=passed,
                numeric_match=num_ok,
                citation_valid=cit_ok,
                abstained=resp.abstained,
                latency_ms=resp.latency_ms,
                tokens=resp.prompt_tokens + resp.completion_tokens,
                failure_reason="; ".join(failure_reasons) if failure_reasons else None,
            )
        )
        if answerable and not resp.abstained:
            ragas_inputs.append(
                RagasSampleInput(
                    question_id=qid,
                    question=q["question"],
                    answer=resp.answer,
                    retrieved_contexts=resp.retrieved_contexts
                    or [c.excerpt for c in resp.citations],
                    abstained=resp.abstained,
                )
            )

    mode = "retrieval_only" if retrieval_only else ("full_ragas" if with_ragas else "deterministic")
    scorecard = EvalScorecard(mode=mode, total_questions=len(records), records=records)

    if retrieval_only:
        r_vals = [r.recall_at_10 for r in records if r.recall_at_10 is not None]
        m_vals = [r.mrr for r in records if r.mrr is not None]
        scorecard.recall_at_10 = sum(r_vals) / len(r_vals) if r_vals else 0.0
        scorecard.mrr = sum(m_vals) / len(m_vals) if m_vals else 0.0
    else:
        num_vals = [r.numeric_match for r in records if r.numeric_match is not None]
        cit_vals = [r.citation_valid for r in records if r.citation_valid is not None]
        scorecard.numeric_accuracy = (
            sum(1 for v in num_vals if v) / len(num_vals) if num_vals else None
        )
        scorecard.citation_validity_rate = (
            sum(1 for v in cit_vals if v) / len(cit_vals) if cit_vals else None
        )
        abst = compute_abstention_metrics(abstention_pairs)
        scorecard.abstention_precision = abst.precision
        scorecard.abstention_recall = abst.recall
        scorecard.avg_latency_ms = (
            sum(r.latency_ms for r in records) / len(records) if records else 0.0
        )
        scorecard.total_tokens = sum(r.tokens for r in records)

        if with_ragas and ragas_inputs:
            ragas_res = evaluate_with_ragas(
                ragas_inputs,
                settings=cfg,
                llm=ragas_llm,
                embeddings=ragas_embeddings,
                show_progress=show_progress,
            )
            scorecard.ragas_faithfulness = ragas_res.faithfulness
            scorecard.ragas_answer_relevancy = ragas_res.answer_relevancy
            for rec in records:
                if rec.id in ragas_res.per_question:
                    rec.faithfulness = ragas_res.per_question[rec.id]["faithfulness"]
                    rec.answer_relevancy = ragas_res.per_question[rec.id]["answer_relevancy"]

    scorecard.failures = [r for r in records if not r.passed]

    if save_report:
        runs_dir = Path("eval/runs")
        runs_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_json = runs_dir / f"eval_{mode}_{stamp}.json"
        out_json.write_text(json.dumps(asdict(scorecard), indent=2), encoding="utf-8")

    return scorecard
