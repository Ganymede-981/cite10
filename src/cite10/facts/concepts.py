"""Canonical financial metric -> ordered US-GAAP XBRL concept mappings and SQL helpers."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from cite10.models import Fact

# Ordered candidate GAAP tags per canonical user metric.
# Order matters: more specific modern tags (e.g. ASC 606) precede generic fallbacks,
# while companies like JPM / KO / XOM also fall back cleanly to us-gaap:Revenues.
CANONICAL_CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:Revenues",
        "us-gaap:SalesRevenueNet",
        "us-gaap:SalesRevenueGoodsNet",
        "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
        "us-gaap:InterestIncomeExpenseAfterProvisionForLoanLoss",
    ),
    "net_income": (
        "us-gaap:NetIncomeLoss",
        "us-gaap:ProfitLoss",
        "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic",
    ),
    "eps_diluted": ("us-gaap:EarningsPerShareDiluted",),
    "eps_basic": ("us-gaap:EarningsPerShareBasic",),
    "operating_income": (
        "us-gaap:OperatingIncomeLoss",
        "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ),
    "gross_profit": ("us-gaap:GrossProfit",),
    "total_assets": ("us-gaap:Assets",),
    "operating_cash_flow": (
        "us-gaap:NetCashProvidedByUsedInOperatingActivities",
        "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "rd_expense": (
        "us-gaap:ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
        "us-gaap:ResearchAndDevelopmentExpense",
    ),
    "interest_income": (
        "us-gaap:InterestAndDividendIncomeOperating",
        "us-gaap:InterestIncomeExpenseNet",
    ),
    "noninterest_income": ("us-gaap:NoninterestIncome",),
}

METRIC_ALIASES: dict[str, str] = {
    "revenue": "revenue",
    "revenues": "revenue",
    "sales": "revenue",
    "net sales": "revenue",
    "total revenue": "revenue",
    "total net sales": "revenue",
    "net income": "net_income",
    "net earnings": "net_income",
    "profit": "net_income",
    "eps": "eps_diluted",
    "diluted eps": "eps_diluted",
    "earnings per share": "eps_diluted",
    "basic eps": "eps_basic",
    "operating income": "operating_income",
    "operating profit": "operating_income",
    "ebit": "operating_income",
    "gross profit": "gross_profit",
    "gross margin dollars": "gross_profit",
    "total assets": "total_assets",
    "assets": "total_assets",
    "operating cash flow": "operating_cash_flow",
    "cash flow from operations": "operating_cash_flow",
    "cfo": "operating_cash_flow",
    "r&d": "rd_expense",
    "r&d expense": "rd_expense",
    "research and development": "rd_expense",
    "interest income": "interest_income",
    "noninterest income": "noninterest_income",
}


@dataclass(frozen=True)
class FactLookupResult:
    fact: Fact
    metric: str


def normalize_metric(name: str) -> str | None:
    """Normalize a user metric phrase to a canonical metric key."""
    key = name.strip().lower()
    if key in CANONICAL_CONCEPTS:
        return key
    return METRIC_ALIASES.get(key)


def lookup_latest_fact(
    session: Session,
    *,
    company_id: str,
    metric_or_concept: str,
    fiscal_year: int,
    fiscal_period: str,
) -> FactLookupResult | None:
    """Return the most recently filed Fact matching company, metric, and fiscal period."""
    canonical = normalize_metric(metric_or_concept)
    if canonical is not None:
        concepts = CANONICAL_CONCEPTS[canonical]
    elif ":" in metric_or_concept:
        concepts = (metric_or_concept,)
        canonical = metric_or_concept
    else:
        concepts = (f"us-gaap:{metric_or_concept}",)
        canonical = metric_or_concept

    fp = fiscal_period.upper()

    # Check candidate concepts in priority order, returning the latest filed row
    for concept in concepts:
        stmt = (
            select(Fact)
            .where(
                Fact.company_id == company_id,
                Fact.concept == concept,
                Fact.fiscal_year == fiscal_year,
                Fact.fiscal_period == fp,
            )
            .order_by(desc(Fact.filed), desc(Fact.period_end))
        )
        row = session.scalars(stmt).first()
        if row is not None:
            return FactLookupResult(fact=row, metric=canonical)

    return None
