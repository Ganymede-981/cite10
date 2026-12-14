"""Entity seeding and resolution for SEC companies, CIK histories, and aliases."""

from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.models import Company, CompanyAlias, CompanyCIK


@dataclass(frozen=True)
class CIKSpec:
    cik: int
    ticker: str
    valid_from: date | None = None
    valid_to: date | None = None


@dataclass(frozen=True)
class CompanySeed:
    company_id: str
    name: str
    primary_ticker: str
    sector: str
    ciks: tuple[CIKSpec, ...]
    aliases: tuple[str, ...]


PILOT_COMPANIES: tuple[CompanySeed, ...] = (
    CompanySeed(
        company_id="AAPL",
        name="Apple Inc.",
        primary_ticker="AAPL",
        sector="Technology",
        ciks=(CIKSpec(cik=320193, ticker="AAPL"),),
        aliases=("AAPL", "Apple", "Apple Inc", "Apple Inc."),
    ),
    CompanySeed(
        company_id="MSFT",
        name="Microsoft Corporation",
        primary_ticker="MSFT",
        sector="Technology",
        ciks=(CIKSpec(cik=789019, ticker="MSFT"),),
        aliases=("MSFT", "Microsoft", "Microsoft Corp", "Microsoft Corporation"),
    ),
    CompanySeed(
        company_id="NVDA",
        name="NVIDIA Corporation",
        primary_ticker="NVDA",
        sector="Technology",
        ciks=(CIKSpec(cik=1045810, ticker="NVDA"),),
        aliases=("NVDA", "Nvidia", "NVIDIA", "NVIDIA Corp", "NVIDIA Corporation"),
    ),
    CompanySeed(
        company_id="JPM",
        name="JPMorgan Chase & Co.",
        primary_ticker="JPM",
        sector="Financials",
        ciks=(CIKSpec(cik=19617, ticker="JPM"),),
        aliases=("JPM", "JPMorgan", "JPMorgan Chase", "JPMorgan Chase & Co.", "JP Morgan"),
    ),
    CompanySeed(
        company_id="XOM",
        name="Exxon Mobil Corporation",
        primary_ticker="XOM",
        sector="Energy",
        ciks=(
            CIKSpec(cik=2115436, ticker="XOM", valid_from=date(2026, 7, 1)),
            CIKSpec(cik=34088, ticker="XOM", valid_to=date(2026, 6, 30)),
        ),
        aliases=("XOM", "Exxon", "ExxonMobil", "Exxon Mobil", "Exxon Mobil Corporation"),
    ),
    CompanySeed(
        company_id="JNJ",
        name="Johnson & Johnson",
        primary_ticker="JNJ",
        sector="Healthcare",
        ciks=(CIKSpec(cik=200406, ticker="JNJ"),),
        aliases=("JNJ", "Johnson & Johnson", "Johnson and Johnson"),
    ),
    CompanySeed(
        company_id="WMT",
        name="Walmart Inc.",
        primary_ticker="WMT",
        sector="Consumer Defensive",
        ciks=(CIKSpec(cik=104169, ticker="WMT"),),
        aliases=("WMT", "Walmart", "Walmart Inc", "Walmart Inc."),
    ),
    CompanySeed(
        company_id="PG",
        name="The Procter & Gamble Company",
        primary_ticker="PG",
        sector="Consumer Defensive",
        ciks=(CIKSpec(cik=80424, ticker="PG"),),
        aliases=("PG", "P&G", "Procter & Gamble", "The Procter & Gamble Company"),
    ),
    CompanySeed(
        company_id="TSLA",
        name="Tesla, Inc.",
        primary_ticker="TSLA",
        sector="Consumer Cyclical",
        ciks=(CIKSpec(cik=1318605, ticker="TSLA"),),
        aliases=("TSLA", "Tesla", "Tesla Inc", "Tesla, Inc."),
    ),
    CompanySeed(
        company_id="KO",
        name="The Coca-Cola Company",
        primary_ticker="KO",
        sector="Consumer Defensive",
        ciks=(CIKSpec(cik=21344, ticker="KO"),),
        aliases=("KO", "Coca-Cola", "Coca Cola", "The Coca-Cola Company"),
    ),
)


def seed_pilot_companies(session: Session) -> int:
    """Idempotently seed pilot companies, CIK histories, and aliases."""
    created = 0
    for spec in PILOT_COMPANIES:
        company = session.get(Company, spec.company_id)
        if company is None:
            company = Company(
                company_id=spec.company_id,
                name=spec.name,
                primary_ticker=spec.primary_ticker,
                sector=spec.sector,
            )
            session.add(company)
            created += 1
        else:
            company.name = spec.name
            company.primary_ticker = spec.primary_ticker
            company.sector = spec.sector

        existing_ciks = {
            row.cik: row
            for row in session.scalars(
                select(CompanyCIK).where(CompanyCIK.company_id == spec.company_id)
            )
        }
        for cik_spec in spec.ciks:
            row = existing_ciks.get(cik_spec.cik)
            if row is None:
                session.add(
                    CompanyCIK(
                        company_id=spec.company_id,
                        cik=cik_spec.cik,
                        ticker=cik_spec.ticker,
                        valid_from=cik_spec.valid_from,
                        valid_to=cik_spec.valid_to,
                    )
                )
            else:
                row.ticker = cik_spec.ticker
                row.valid_from = cik_spec.valid_from
                row.valid_to = cik_spec.valid_to

        existing_aliases = {
            row.alias.lower()
            for row in session.scalars(
                select(CompanyAlias).where(CompanyAlias.company_id == spec.company_id)
            )
        }
        for alias in spec.aliases:
            if alias.lower() not in existing_aliases:
                session.add(CompanyAlias(company_id=spec.company_id, alias=alias))
                existing_aliases.add(alias.lower())

    session.flush()
    return created


def get_company_ciks(session: Session, company_id: str) -> list[CompanyCIK]:
    """Return all CIK records for a company."""
    return list(
        session.scalars(select(CompanyCIK).where(CompanyCIK.company_id == company_id)).all()
    )


def resolve_company_id(session: Session, identifier: str) -> str | None:
    """Resolve ticker or alias deterministically (case-insensitive)."""
    cleaned = identifier.strip()
    if not cleaned:
        return None
    direct = session.get(Company, cleaned.upper())
    if direct is not None:
        return direct.company_id

    aliases = session.scalars(select(CompanyAlias)).all()
    lowered = cleaned.lower()
    for row in aliases:
        if row.alias.lower() == lowered:
            return row.company_id
    return None
