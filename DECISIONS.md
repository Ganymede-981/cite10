# Architecture Decision Records (DECISIONS.md)

All deviations from the baseline stack or notable architectural refinements in `PLAN.md` are recorded here.

---

## ADR-001: Baseline Project & Schema Refinements (2026-12-14)

- **Context:** Auditing the initial workspace revealed that `scraper.py` does not yet implement multi-CIK (`EXTRA_CIKS`) downloads, leaving `XOM` with only 2 filings and a partial `XOM.json` XBRL file. Additionally, 10-Q filings reuse `Item 1` and `Item 1A` across Part I and Part II, and SEC `companyfacts` include both 3-month standalone and 6M/9M YTD cumulative figures under the same fiscal period.
- **Decision:**
  1. Keep `scraper.py` intact as the rate-limited HTTP/SEC helper and wrap it in `cite10.ingest.download`, adding multi-CIK ingestion via `company_cik` and storing XBRL facts per CIK (`data/xbrl/CIK{cik:010d}.json`).
  2. Qualify 10-Q section item codes by Part (`P1_I1`, `P1_I2`, `P2_I1`, `P2_I1A`) in the `section` table and Qdrant payloads.
  3. Store `cik` and `period_start`/`period_end` on `fact` rows and filter queries by duration (~90d vs YTD vs FY) and latest `filed` date.
- **Alternatives Considered:** Rewriting `scraper.py` in place or storing raw `Item 1` strings without Part prefixes (rejected due to data collisions and loss of CIK provenance).

---

## ADR-002: Hybrid Filing Parser (`lxml`/BeautifulSoup + Heading Matcher) Over `edgartools`-Only Extraction (2026-12-14)

- **Context:** Phase 2 API spike on `edgartools==6.6.0` (`HTMLParser`) against local `.htm` filings (`AAPL`, `JPM`, `WMT`, `XOM`) revealed three edge cases:
  1. `Section.text()` returned empty strings (`0` chars) on certain container sections such as `part_i_item_1` and `part_ii_item_7` while `.markdown()` returned content.
  2. `edgartools` omitted `part_i_item_1` on `WMT` `10-Q`.
  3. `JPM` `10-K` uses an integrated Annual Report format where `Item 7` and `Item 8` in the Part II summary contain 400-character cross-references ("appears on pages 46-160"), while the full MD&A and Financial Statements reside in subsequent body sections (~1.2M chars).
- **Decision:** Use `lxml`/BeautifulSoup to strip `ix:header` and hidden tags, extract `dei` inline-XBRL metadata, extract structured `<table>` objects into `data/parsed/<accession>.json` with deterministic `[[TABLE:...]]` markers in canonical text, and run a Part-aware heading splitter with cross-reference body-section fallback (mapping integrated MD&A / Financial Statements to Items `7` and `8`).
- **Alternatives Considered:** Relying exclusively on `edgartools` `doc.sections` (rejected because `JPM` MD&A/financials and `WMT` `P1_I1` would be truncated or missing).
