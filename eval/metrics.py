"""Deterministic evaluation metrics for retrieval, numeric accuracy, citations, and abstention."""

from __future__ import annotations

import math
from dataclasses import dataclass

from cite10.answer.schemas import AnswerResponse
from cite10.answer.verify import parse_scaled_numbers
from cite10.query.retrieve import RetrievedChunk


def _norm_company_list(company: str | list[str] | None) -> list[str]:
    if company is None:
        return []
    if isinstance(company, list):
        return [c.upper() for c in company]
    return [company.upper()]


def is_relevant_chunk(
    chunk: RetrievedChunk,
    *,
    gold_company: str | list[str] | None,
    gold_sections: list[str] | None,
) -> bool:
    """Return True if chunk matches expected company and section (when specified)."""
    companies = _norm_company_list(gold_company)
    if companies and chunk.company_id.upper() not in companies:
        return False
    if gold_sections:
        allowed = {s.upper() for s in gold_sections}
        if chunk.section_item.upper() not in allowed:
            return False
    return True


def recall_at_k(
    chunks: list[RetrievedChunk],
    *,
    gold_company: str | list[str] | None,
    gold_sections: list[str] | None,
    k: int = 10,
) -> float:
    """Binary hit@k for single-doc/section retrieval."""
    for ch in chunks[:k]:
        if is_relevant_chunk(ch, gold_company=gold_company, gold_sections=gold_sections):
            return 1.0
    return 0.0


def reciprocal_rank(
    chunks: list[RetrievedChunk],
    *,
    gold_company: str | list[str] | None,
    gold_sections: list[str] | None,
) -> float:
    """Reciprocal rank of the first relevant chunk."""
    for idx, ch in enumerate(chunks, start=1):
        if is_relevant_chunk(ch, gold_company=gold_company, gold_sections=gold_sections):
            return 1.0 / idx
    return 0.0


def check_citation_validity(response: AnswerResponse) -> bool:
    """Return True iff every cited ID resolved cleanly and non-abstained answers have citations."""
    if response.abstained:
        return True
    if not response.citations or not response.claims:
        return False
    valid_chunks = {c.chunk_id for c in response.citations if c.chunk_id}
    valid_facts = {c.fact_id for c in response.citations if c.fact_id is not None}
    for claim in response.claims:
        if not claim.chunk_ids and not claim.fact_ids:
            return False
        if any(cid not in valid_chunks for cid in claim.chunk_ids):
            return False
        if any(fid not in valid_facts for fid in claim.fact_ids):
            return False
    return True


def check_numeric_match(
    response: AnswerResponse,
    expected_value: float,
    *,
    rel_tol: float = 0.02,
) -> bool:
    """Check if expected_value appears in answer/claimed numbers within rounding tolerance."""
    if response.abstained:
        return False
    candidates: list[float] = []
    candidates.extend(parse_scaled_numbers(response.answer))
    for claim in response.claims:
        for num_str in claim.numbers:
            candidates.extend(parse_scaled_numbers(str(num_str)))
    for c in response.citations:
        if c.kind == "fact":
            candidates.extend(parse_scaled_numbers(c.excerpt))

    target = abs(float(expected_value))
    return any(math.isclose(abs(val), target, rel_tol=rel_tol, abs_tol=0.05) for val in candidates)


@dataclass
class AbstentionStats:
    precision: float
    recall: float
    true_positives: int
    false_positives: int
    false_negatives: int


def compute_abstention_metrics(
    outcomes: list[tuple[bool, bool]],
) -> AbstentionStats:
    """Compute abstention precision & recall from (expected_answerable, actual_abstained)."""
    tp = sum(1 for ans, abst in outcomes if (not ans) and abst)
    fp = sum(1 for ans, abst in outcomes if ans and abst)
    fn = sum(1 for ans, abst in outcomes if (not ans) and (not abst))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return AbstentionStats(
        precision=prec,
        recall=rec,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )
