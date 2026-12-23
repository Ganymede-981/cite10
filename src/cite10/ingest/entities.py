"""Entity configuration loader, registration, EDGAR onboarding, and resolution."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.config import Settings, get_settings
from cite10.models import Company, CompanyAlias, CompanyCIK

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scraper  # noqa: E402

_EDGAR_QUALIFIER_RE = re.compile(r"\s*/[A-Z]{2,5}/?\s*$", re.I)
_CORP_SUFFIX_RE = re.compile(
    r",?\s*\b(incorporated|corporation|corp\.?|inc\.?|co\.?|plc|ltd\.?|llc|l\.p\.|n\.v\.)\s*$",
    re.I,
)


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


def _parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    return date.fromisoformat(raw)


def load_company_specs(path: Path) -> list[CompanySeed]:
    """Load company definitions from an external JSON configuration file."""
    if not path.exists():
        return []
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    specs: list[CompanySeed] = []
    for item in raw_items:
        ciks = tuple(
            CIKSpec(
                cik=int(c["cik"]),
                ticker=str(c.get("ticker") or item["primary_ticker"]).upper(),
                valid_from=_parse_date(c.get("valid_from")),
                valid_to=_parse_date(c.get("valid_to")),
            )
            for c in item.get("ciks", [])
        )
        aliases = tuple(
            dict.fromkeys(str(a).strip() for a in item.get("aliases", []) if str(a).strip())
        )
        specs.append(
            CompanySeed(
                company_id=str(item["company_id"]).upper(),
                name=str(item["name"]),
                primary_ticker=str(item["primary_ticker"]).upper(),
                sector=str(item.get("sector") or "Unknown"),
                ciks=ciks,
                aliases=aliases,
            )
        )
    return specs


def save_company_specs(path: Path, specs: list[CompanySeed]) -> None:
    """Persist company definitions back to JSON cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for s in specs:
        ciks_out = []
        for c in s.ciks:
            entry: dict[str, object] = {"cik": c.cik, "ticker": c.ticker}
            if c.valid_from is not None:
                entry["valid_from"] = c.valid_from.isoformat()
            if c.valid_to is not None:
                entry["valid_to"] = c.valid_to.isoformat()
            ciks_out.append(entry)
        serializable.append(
            {
                "company_id": s.company_id,
                "name": s.name,
                "primary_ticker": s.primary_ticker,
                "sector": s.sector,
                "ciks": ciks_out,
                "aliases": list(s.aliases),
            }
        )
    path.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")


def register_company(session: Session, spec: CompanySeed) -> bool:
    """Idempotently register or update one company, its CIKs, and its aliases in the DB."""
    created = False
    company = session.get(Company, spec.company_id)
    if company is None:
        company = Company(
            company_id=spec.company_id,
            name=spec.name,
            primary_ticker=spec.primary_ticker,
            sector=spec.sector,
        )
        session.add(company)
        created = True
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


def sync_configured_companies(
    session: Session,
    settings: Settings | None = None,
    *,
    companies_path: Path | None = None,
) -> int:
    """Sync all companies from the external JSON config file into the relational DB."""
    cfg = settings or get_settings()
    path = companies_path or cfg.companies_config_path
    specs = load_company_specs(path)
    created = 0
    for spec in specs:
        if register_company(session, spec):
            created += 1
    return created


def _derive_aliases(
    ticker: str, legal_name: str, extra: list[str] | None = None
) -> tuple[str, ...]:
    """Generate clean normalized aliases from ticker and SEC legal name."""
    cleaned_name = _EDGAR_QUALIFIER_RE.sub("", legal_name.strip()).strip()
    candidates: list[str] = [ticker.upper(), legal_name.strip(), cleaned_name]
    short = cleaned_name
    while True:
        trimmed = _CORP_SUFFIX_RE.sub("", short).strip(" ,.")
        if not trimmed or trimmed == short:
            break
        candidates.append(trimmed)
        short = trimmed
    # Handle leading "The " (e.g. "The Home Depot" -> "Home Depot")
    for c in list(candidates):
        if c.lower().startswith("the "):
            candidates.append(c[4:].strip())
    if extra:
        candidates.extend(e.strip() for e in extra if e.strip())

    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        low = c.lower()
        if c and low not in seen:
            seen.add(low)
            unique.append(c)
    return tuple(unique)


def onboard_company_from_edgar(
    session: Session,
    ticker: str,
    *,
    ciks: list[int] | None = None,
    sector: str | None = None,
    aliases: list[str] | None = None,
    settings: Settings | None = None,
    save_to_config: bool = True,
) -> CompanySeed:
    """Register a company using explicit CIKs or SEC EDGAR ticker lookup, and persist to JSON."""
    cfg = settings or get_settings()
    if "example.com" in cfg.sec_user_agent.lower():
        raise ValueError("SEC_USER_AGENT must be set to a real Name + Email before calling EDGAR.")
    scraper.MIN_INTERVAL = cfg.sec_min_interval
    scraper.session.headers.update(
        {"User-Agent": cfg.sec_user_agent, "Accept-Encoding": "gzip, deflate"}
    )

    clean_ticker = ticker.strip().upper()
    cik_list = [int(c) for c in ciks] if ciks else []
    legal_title = clean_ticker
    sub_cache_dir = cfg.cite10_data_dir / "submissions"
    sub_cache_dir.mkdir(parents=True, exist_ok=True)

    if not cik_list:
        tickers_cache = sub_cache_dir / "company_tickers.json"
        if tickers_cache.exists():
            raw_map = json.loads(tickers_cache.read_text(encoding="utf-8"))
        else:
            raw_map = scraper.get("https://www.sec.gov/files/company_tickers.json").json()
            tickers_cache.write_text(json.dumps(raw_map), encoding="utf-8")
        for row in raw_map.values():
            if str(row.get("ticker", "")).upper() == clean_ticker:
                cik_list = [int(row["cik_str"])]
                legal_title = str(row.get("title") or clean_ticker)
                break
        if not cik_list:
            raise ValueError(f"Ticker '{clean_ticker}' not found in SEC company_tickers.json.")

    primary_cik = cik_list[0]
    sub_path = sub_cache_dir / f"CIK{primary_cik:010d}.json"
    if sub_path.exists():
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
    else:
        sub = scraper.get(f"https://data.sec.gov/submissions/CIK{primary_cik:010d}.json").json()
        sub_path.write_text(json.dumps(sub), encoding="utf-8")

    edgar_name = str(sub.get("name") or legal_title).strip()
    # EDGAR submissions names are often ALL CAPS; preserve mixed case if ticker map gave one
    display_name = (
        legal_title
        if (legal_title != clean_ticker and not legal_title.isupper())
        else edgar_name.title()
    )
    resolved_sector = sector or str(sub.get("sicDescription") or "Unknown").strip()
    former_names = [
        str(fn.get("name")).strip()
        for fn in sub.get("formerNames", [])
        if isinstance(fn, dict) and fn.get("name")
    ]
    all_aliases = _derive_aliases(
        clean_ticker,
        display_name,
        extra=[edgar_name, *former_names, *(aliases or [])],
    )
    cik_specs = tuple(CIKSpec(cik=c, ticker=clean_ticker) for c in cik_list)
    spec = CompanySeed(
        company_id=clean_ticker,
        name=display_name,
        primary_ticker=clean_ticker,
        sector=resolved_sector,
        ciks=cik_specs,
        aliases=all_aliases,
    )
    register_company(session, spec)

    if save_to_config:
        existing = load_company_specs(cfg.companies_config_path)
        by_id = {s.company_id: s for s in existing}
        if clean_ticker in by_id:
            merged_aliases = tuple(dict.fromkeys([*by_id[clean_ticker].aliases, *spec.aliases]))
            by_id[clean_ticker] = CompanySeed(
                company_id=spec.company_id,
                name=spec.name,
                primary_ticker=spec.primary_ticker,
                sector=spec.sector,
                ciks=spec.ciks,
                aliases=merged_aliases,
            )
        else:
            existing.append(spec)
            by_id[clean_ticker] = spec
        ordered = [by_id[s.company_id] for s in existing]
        save_company_specs(cfg.companies_config_path, ordered)

    return spec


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
