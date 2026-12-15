"""Query understanding: LLM extraction + deterministic entity & period resolution."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process
from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.llm import complete_structured
from cite10.models import Company, CompanyAlias, Filing

IntentType = Literal[
    "numeric_lookup",
    "narrative",
    "trend",
    "comparison",
    "mixed",
    "out_of_scope",
]


class ExtractedQuery(BaseModel):
    """Structured query plan extracted from a natural-language user question."""

    intent: IntentType
    companies: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    period_expressions: list[str] = Field(default_factory=list)
    sections_hint: list[str] = Field(default_factory=list)
    search_query: str


@dataclass(frozen=True)
class PeriodTarget:
    fiscal_year: int
    fiscal_period: str  # FY, Q1, Q2, Q3
    form: str | None = None


@dataclass
class UnderstoodQuery:
    question: str
    intent: IntentType
    company_ids: list[str]
    unresolved_companies: list[str]
    metrics: list[str]
    periods_by_company: dict[str, list[PeriodTarget]]
    sections_hint: list[str]
    search_query: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_plan: ExtractedQuery | None = None
    notes: list[str] = field(default_factory=list)


_SYSTEM_PROMPT = """You are a financial query planner for Cite10 (SEC 10-K & 10-Q Q&A).
Extract:
- intent:
  - "numeric_lookup": specific figures (revenue, net income, EPS, assets, operating income,
    gross profit, R&D, cash flow) for specific company/periods.
  - "narrative": qualitative disclosures, risk factors, drivers, commentary, MD&A.
  - "trend": how something changed across multiple periods for a company.
  - "comparison": comparing two or more companies.
  - "mixed": both specific financial numbers AND qualitative explanations/drivers.
  - "out_of_scope": stock prices, investment advice ("should I buy"), non-SEC sources,
    or non-US companies.
- companies: company names or stock tickers mentioned.
- metrics: requested financial metrics (e.g. "revenue", "net_income", "eps_diluted",
  "gross_profit", "operating_income", "total_assets", "operating_cash_flow", "rd_expense").
- period_expressions: fiscal periods (e.g. "FY2026", "Q3 2026", "last 4 quarters",
  "last 3 years", "latest").
- sections_hint: optional SEC Item codes if clearly implied (e.g. ["1A"] for risks,
  ["7", "P1_I2"] for MD&A, ["8", "P1_I1"] for financial statements). Empty if unsure.
- search_query: concise keyword/semantic query for searching filing text.
"""


def resolve_companies(session: Session, mentions: list[str]) -> tuple[list[str], list[str]]:
    """Resolve company strings deterministically via Company and CompanyAlias (+ rapidfuzz)."""
    all_companies = session.scalars(select(Company)).all()
    id_set = {c.company_id: c.company_id for c in all_companies}
    aliases = session.scalars(select(CompanyAlias)).all()
    alias_map = {a.alias.lower(): a.company_id for a in aliases}

    resolved: list[str] = []
    unresolved: list[str] = []

    for raw in mentions:
        cleaned = raw.strip()
        if not cleaned:
            continue
        upper = cleaned.upper()
        lower = cleaned.lower()
        cid: str | None = None
        if upper in id_set:
            cid = id_set[upper]
        elif lower in alias_map:
            cid = alias_map[lower]
        elif alias_map:
            match = process.extractOne(
                lower, list(alias_map.keys()), scorer=fuzz.WRatio, score_cutoff=84
            )
            if match is not None:
                cid = alias_map[match[0]]

        if cid is not None:
            if cid not in resolved:
                resolved.append(cid)
        elif cleaned not in unresolved:
            unresolved.append(cleaned)

    return resolved, unresolved


def _parse_single_period_expr(
    expr: str,
    filings: list[Filing],
) -> list[PeriodTarget]:
    """Resolve a period expression against a company's indexed filings (newest first)."""
    low = expr.strip().lower()
    if not filings:
        return []

    if m := re.search(r"(?:last|past|recent)\s+(\d+)\s+quarters?", low):
        n = min(int(m.group(1)), len(filings))
        return [
            PeriodTarget(
                fiscal_year=f.fiscal_year,
                fiscal_period=f.fiscal_period,
                form=f.form,
            )
            for f in filings[:n]
        ]

    if m := re.search(r"(?:last|past|recent)\s+(\d+)\s+years?", low):
        n = int(m.group(1))
        annuals = [f for f in filings if f.form == "10-K"][:n]
        return [
            PeriodTarget(fiscal_year=f.fiscal_year, fiscal_period="FY", form="10-K")
            for f in annuals
        ]

    if "latest" in low or "most recent" in low or "current" in low:
        top = filings[0]
        return [
            PeriodTarget(
                fiscal_year=top.fiscal_year,
                fiscal_period=top.fiscal_period,
                form=top.form,
            )
        ]

    # Explicit quarter + year: Q3 2026, FY2026 Q3, Q3 FY26, 2026Q3
    q_match = re.search(r"\bq([1-4])\b", low)
    y_match = re.search(r"\b(?:fy\s*)?(20\d{2})\b", low) or re.search(r"\bfy(\d{2})\b", low)
    if y_match:
        yr_str = y_match.group(1)
        year = int(yr_str) if len(yr_str) == 4 else 2000 + int(yr_str)
        if q_match:
            fp = f"Q{q_match.group(1)}"
            return [PeriodTarget(fiscal_year=year, fiscal_period=fp, form="10-Q")]
        return [PeriodTarget(fiscal_year=year, fiscal_period="FY", form="10-K")]

    # Bare "Q1"/"Q2"/"Q3" -> latest matching quarter in filings
    if q_match:
        fp = f"Q{q_match.group(1)}"
        for f in filings:
            if f.fiscal_period == fp:
                return [PeriodTarget(fiscal_year=f.fiscal_year, fiscal_period=fp, form="10-Q")]

    return []


def resolve_periods_for_company(
    session: Session,
    company_id: str,
    period_expressions: list[str],
) -> list[PeriodTarget]:
    """Resolve requested period expressions against indexed filings for company_id."""
    filings = session.scalars(
        select(Filing)
        .where(Filing.company_id == company_id)
        .order_by(Filing.period_end.desc(), Filing.filing_date.desc())
    ).all()
    if not filings:
        return []

    if not period_expressions:
        # Default to latest 2 filings when no period is specified
        return [
            PeriodTarget(fiscal_year=f.fiscal_year, fiscal_period=f.fiscal_period, form=f.form)
            for f in filings[:2]
        ]

    targets: list[PeriodTarget] = []
    seen: set[tuple[int, str]] = set()
    for expr in period_expressions:
        for t in _parse_single_period_expr(expr, filings):
            key = (t.fiscal_year, t.fiscal_period)
            if key not in seen:
                seen.add(key)
                targets.append(t)
    return targets


def understand_query(
    session: Session,
    question: str,
    *,
    settings: Settings | None = None,
    completion_fn: Callable[..., Any] | None = None,
) -> UnderstoodQuery:
    """Extract structured query plan via LLM and resolve entities/periods deterministically."""
    cfg = settings or get_settings()
    llm_res = complete_structured(
        prompt=f"Question: {question}",
        response_model=ExtractedQuery,
        system=_SYSTEM_PROMPT,
        settings=cfg,
        completion_fn=completion_fn,
    )
    plan = llm_res.parsed

    company_ids, unresolved = resolve_companies(session, plan.companies)
    periods_by_company: dict[str, list[PeriodTarget]] = {}
    for cid in company_ids:
        periods_by_company[cid] = resolve_periods_for_company(session, cid, plan.period_expressions)

    intent = plan.intent
    notes: list[str] = []
    if unresolved:
        notes.append(f"Unindexed companies requested: {', '.join(unresolved)}")
        if not company_ids:
            intent = "out_of_scope"

    return UnderstoodQuery(
        question=question,
        intent=intent,
        company_ids=company_ids,
        unresolved_companies=unresolved,
        metrics=plan.metrics,
        periods_by_company=periods_by_company,
        sections_hint=plan.sections_hint,
        search_query=plan.search_query or question,
        prompt_tokens=llm_res.prompt_tokens,
        completion_tokens=llm_res.completion_tokens,
        raw_plan=plan,
        notes=notes,
    )
