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
