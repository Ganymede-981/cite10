"""Unit tests for Phase 2 DEI extraction, section splitting, and table extraction."""

import datetime as dt

from cite10.parse.dei import extract_dei
from cite10.parse.sections import parse_filing_html


def test_extract_dei_and_strip_ix_header() -> None:
    html = """
    <html>
      <body>
        <ix:header>
          <ix:hidden>
            <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2027</ix:nonNumeric>
            <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus">Q3</ix:nonNumeric>
          </ix:hidden>
        </ix:header>
        <div>
          <ix:nonNumeric name="dei:DocumentType">10-Q</ix:nonNumeric>
          <ix:nonNumeric name="dei:DocumentPeriodEndDate">October 31, 2026</ix:nonNumeric>
        </div>
        <p>PART I</p>
        <p>Item 1. Financial Statements</p>
        <p>Revenue summary paragraph.</p>
        <p>Item 2. Management's Discussion and Analysis of Financial Condition</p>
        <p>Gross margin increased by 120 bps year-over-year.</p>
        <table>
          <caption>Consolidated Revenues (in millions)</caption>
          <thead><tr><th>Metric</th><th>2026</th><th>2025</th></tr></thead>
          <tbody><tr><td>Net sales</td><td>$100,000</td><td>$90,000</td></tr></tbody>
        </table>
        <p>PART II</p>
        <p>Item 1. Legal Proceedings</p>
        <p>No material updates.</p>
        <p>Item 1A. Risk Factors</p>
        <p>Supply chain risks.</p>
      </body>
    </html>
    """
    dei = extract_dei(html)
    assert dei.document_type == "10-Q"
    assert dei.fiscal_year == 2027
    assert dei.fiscal_period == "Q3"
    assert dei.period_end == dt.date(2026, 10, 31)

    parsed = parse_filing_html(html, "10-Q")
    # ix:header hidden values must not leak into canonical text
    assert "2027" not in parsed.full_text
    item_codes = [s.item_code for s in parsed.sections]
    assert item_codes == ["P1_I1", "P1_I2", "P2_I1", "P2_I1A"]
    assert len(parsed.tables) == 1
    assert parsed.tables[0].unit == "in millions"
    assert parsed.table_sections[parsed.tables[0].table_id] == "P1_I2"
    assert "[[TABLE:T0001]]" in parsed.full_text
