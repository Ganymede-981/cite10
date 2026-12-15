"""Extract inline XBRL DEI (Document and Entity Information) metadata from cover pages."""

from __future__ import annotations

import datetime as dt
import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_DEI_NAMES = {
    "dei:documenttype": "document_type",
    "dei:documentfiscalyearfocus": "fiscal_year",
    "dei:documentfiscalperiodfocus": "fiscal_period",
    "dei:documentperiodenddate": "period_end",
}

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%B %d, %Y",
    "%b %d, %Y",
    "%m/%d/%Y",
)


@dataclass(frozen=True)
class DEIMetadata:
    document_type: str | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    period_end: dt.date | None = None


def parse_dei_date(raw: str) -> dt.date | None:
    """Parse common SEC cover-page date strings into a date object."""
    cleaned = re.sub(r"\s+", " ", raw.replace("\xa0", " ")).strip()
    if not cleaned:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", cleaned)
    if iso_match:
        return dt.date.fromisoformat(iso_match.group(1))
    return None


def extract_dei(html: str) -> DEIMetadata:
    """Extract DEI cover-page tags from inline XBRL HTML before stripping ix:header."""
    soup = BeautifulSoup(html, "lxml")
    raw_vals: dict[str, str] = {}

    for tag in soup.find_all(attrs={"name": re.compile(r"^dei:", re.I)}):
        name = str(tag.get("name", "")).lower()
        key = _DEI_NAMES.get(name)
        if not key or key in raw_vals:
            continue
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True).replace("\xa0", " ")).strip()
        if text:
            raw_vals[key] = text

    doc_type = raw_vals.get("document_type")
    if doc_type:
        doc_type = doc_type.upper()

    fiscal_year: int | None = None
    if fy_str := raw_vals.get("fiscal_year"):
        m = re.search(r"(20\d{2}|19\d{2})", fy_str)
        if m:
            fiscal_year = int(m.group(1))

    fiscal_period: str | None = None
    if fp_str := raw_vals.get("fiscal_period"):
        fp_upper = fp_str.upper()
        if fp_upper in {"FY", "Q1", "Q2", "Q3", "Q4"}:
            fiscal_period = fp_upper

    period_end: dt.date | None = None
    if pe_str := raw_vals.get("period_end"):
        period_end = parse_dei_date(pe_str)

    return DEIMetadata(
        document_type=doc_type,
        fiscal_year=fiscal_year,
        fiscal_period=fiscal_period,
        period_end=period_end,
    )
