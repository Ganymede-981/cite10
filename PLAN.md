# Cite10 — Formal Implementation Plan

**Project:** Cited Question Answering over SEC EDGAR Filings (10-K, 10-Q, XBRL)  
**Version:** v1.0 (Pilot: 10 Tickers, 3 Years) → Scale Target: ~500 Companies  
**Date:** December 13, 2026

---

## 1. Pre-Flight Audit of Current Workspace

Before beginning Phase 0, the existing workspace (`c:\Users\aarya\OneDrive\Desktop\ML Practice\cite10`) was audited against the draft specification:

| Item | Draft Plan Assumption | Actual Workspace State | Required Action |
| :--- | :--- | :--- | :--- |
| **`scraper.py`** | Supports `EXTRA_CIKS` for XOM (`2115436` + `34088`); descriptive `User-Agent` | `USER_AGENT` is still `"Your Name your.email@example.com"`; `TICKERS = ["XOM"]`; **no `EXTRA_CIKS` logic exists yet** (`list_filings` and XBRL download only query one CIK per ticker) | Wrap `scraper.py` in Phase 1, move `USER_AGENT` to `.env`/config, and add multi-CIK (`company_cik`) support for filings + per-CIK XBRL downloads |
| **`data/raw/` & `manifest.csv`** | 10 tickers × (3 10-Ks + 9 10-Qs) | **9 tickers** (`AAPL`, `MSFT`, `NVDA`, `JPM`, `JNJ`, `WMT`, `PG`, `TSLA`, `KO`) have **12 filings each** (108 rows). **`XOM` has only 2 filings** (`10-Q` 2026-06-30 & 2026-09-30 under CIK `2115436`) | Phase 1 completeness check + multi-CIK ingestion must backfill XOM's remaining ~10 filings from predecessor CIK `34088` |
| **`data/xbrl/`** | Full XBRL company facts for 10 tickers | 9 tickers are 3.7–8.2 MB; **`XOM.json` is 120 KB** (new CIK `2115436` only) | Store XBRL JSON per CIK (`CIK{cik:010d}.json`) so predecessor CIK `34088` facts are preserved alongside `2115436` |
| **`main.py`** | Package lives under `src/cite10/` | Empty `main.py` (0 bytes) at root | Remove or repurpose during Phase 0 scaffold |
| **Python & Tooling** | Python 3.12, `uv`, Docker, Git | System Python is `3.10.8`; `uv 0.11.16` and `Docker 27.5.1` are installed; **not yet a git repository** | Initialize `git`, provision Python 3.12 via `uv python install 3.12` / `uv venv --python 3.12`, and verify Docker daemon access |

---

## 2. Working Agreement & Non-Negotiables

1. **Sequential Gate Discipline:** Execute Phases 0–12 strictly in order. Do not begin Phase $N+1$ until all acceptance criteria and automated tests for Phase $N$ pass.
2. **Version Control:** One focused commit per task with passing tests (`ruff` + `pytest`). Keep `main` green. Never commit `data/`, `.env`, SQLite DB files, or model caches.
3. **Architecture Governance:** Follow the chosen stack below. Any deviation requires an entry in `DECISIONS.md` (context, decision, alternatives, trade-offs) prior to implementation.
4. **Verify External APIs:** Before coding against `edgartools`, `fastembed`, `qdrant-client`, `litellm`, `ragas`, or `BAAI/bge-*` query prefixes, inspect the installed package version and its current API.
5. **Financial Data Integrity:**
   - Never fabricate financial numbers in code, prompts, or test fixtures. All test fixtures must derive from downloaded filings in `data/`.
   - Never present a number without a citation; never answer from model parametric memory; abstain when evidence is absent or insufficient.
   - Always report coverage (companies and fiscal periods actually examined) in multi-period or comparison answers.
   - Include a clear disclaimer in API/UI outputs: *Informational use from SEC filings only; not investment advice.*
6. **SEC Fair-Access Compliance:** Descriptive `User-Agent` (name + email), max ≤10 req/s (keep ~6 req/s throttle), cache all downloaded artifacts locally.

---

## 3. Target Architecture & Technology Stack

| Layer | Technology | Implementation Notes & Verification Checks |
| :--- | :--- | :--- |
| **Runtime & Packaging** | Python 3.12, `pyproject.toml`, `uv` | Strict type hints (`mypy`/`ruff` compatible), `src/` layout |
| **Configuration** | `pydantic-settings` + `.env` | Central `Settings` object in `config.py`; `.env.example` committed |
| **CLI** | `typer` | Idempotent commands: `ingest`, `check`, `parse`, `facts`, `index`, `ask`, `eval` |
| **SEC Ingestion** | Existing `scraper.py` (wrapped) | Reuse throttling & pagination; extend with `company_cik` mapping + SHA-256 tracking |
| **Filing Parsing** | `edgartools` (**verify** offline HTML API), `beautifulsoup4` + `lxml`, `pandas.read_html` | Strip hidden `ix:header`; extract `dei` tags as fiscal ground truth; store canonical text + char offsets |
| **Relational Store** | SQLite + SQLAlchemy 2.x + Alembic | Postgres-compatible column types/SQL; stores metadata, sections, chunk text, and XBRL facts |
| **Embeddings (Dense)** | `BAAI/bge-small-en-v1.5` (384-d) via `sentence-transformers` | **Verify** BGE v1.5 query instruction prefix; apply int8 scalar quantization in Qdrant |
| **Embeddings (Sparse)** | BM25 via `fastembed` (**verify** exact model ID, e.g. `Qdrant/bm25`) | Used for lexical/exact-term matching (tickers, GAAP terms, Item codes) |
| **Vector Store** | Qdrant (`docker-compose.yml` locally; Qdrant Cloud free tier for demo) | Single collection with named `dense` + `sparse` vectors fused via RRF; payload contains filter IDs only |
| **Reranker** | `BAAI/bge-reranker-base` cross-encoder | Rerank top 30–40 hybrid candidates → keep top 6–10. Benchmark CPU RAM/latency for free-tier deploy |
| **LLM & Routing** | `litellm` via `src/cite10/llm.py` + Pydantic validation | Configurable provider via env var (free-tier API default, Ollama local fallback); retry once on schema failure |
| **Corrective Loop** | Plain Python + LangGraph (Phase 7 only) | Grade → rewrite once → widen filters once → abstain |
| **API & UI** | FastAPI (`/ask`, `/health`, `/companies`) + Streamlit | Side-by-side answer, clickable citations, exact source passage, coverage badge |
| **Eval & Observability** | Golden JSONL + `pytest` + `ragas` (**verify** v0.2+ API) + Langfuse (optional in dev) | Deterministic SQL/numeric + retrieval checks in CI; RAGAS faithfulness & answer relevance via judge LLM + local BGE embeddings on demand/nightly |

---

## 4. Repository Layout

```text
cite10/
  pyproject.toml
  README.md
  PLAN.md
  DECISIONS.md
  .env.example
  .gitignore
  .pre-commit-config.yaml
  docker-compose.yml              # qdrant (+ optional langfuse)
  alembic.ini
  alembic/
  scraper.py                      # existing downloader (wrapped by ingest)
  data/                           # gitignored: raw/, xbrl/, parsed/, manifest.csv, cite10.db
  src/cite10/
    __init__.py
    config.py
    cli.py
    db.py                         # SQLAlchemy engine, session, base
    models.py                     # ORM models matching Section 5
    llm.py                        # LiteLLM wrapper + structured output retry
    ingest/
      __init__.py
      download.py                 # wraps scraper.py + multi-CIK + sha256
      completeness.py             # EDGAR vs local gap report
      entities.py                 # seed/resolve company, company_cik, company_alias
    parse/
      __init__.py
      dei.py                      # inline XBRL dei cover-page extractor
      sections.py                 # 10-K/10-Q Item splitting + char offsets
      tables.py                   # structured table + unit/caption extraction
    facts/
      __init__.py
      load_xbrl.py                # multi-CIK companyfacts loader
      concepts.py                 # canonical metric -> GAAP tag mapping
    index/
      __init__.py
      chunker.py                  # text/table chunking + company-level deduplication
      embed.py                    # BGE dense + fastembed BM25 sparse
      qdrant_store.py             # collection setup, indexes, incremental upsert
    query/
      __init__.py
      understand.py               # entity, period & intent extraction
      router.py                   # SQL vs hybrid vs multi-step routing
      retrieve.py                 # Qdrant RRF hybrid query + metadata filters
      rerank.py                   # cross-encoder reranking
    answer/
      __init__.py
      schemas.py                  # Pydantic response, Claim, Citation models
      generate.py                 # LangGraph/corrective grade-rewrite-generate loop
      verify.py                   # citation ID & numeric tolerance verifier
    api/
      __init__.py
      main.py                     # FastAPI app (/ask, /health, /companies)
    ui/
      __init__.py
      app.py                      # Streamlit UI
  eval/
    questions.jsonl
    run_eval.py
    metrics.py
    ragas_eval.py                 # RAGAS Faithfulness & Answer/Response Relevancy runner
  tests/
```

---

## 5. Formal Data Model

### 5.1 Relational Schema (SQLite / Postgres-compatible)

1. **`company`**
   - `company_id` (TEXT PK, stable internal slug e.g. `"AAPL"`, `"XOM"`)
   - `name` (TEXT, NOT NULL)
   - `primary_ticker` (TEXT, NOT NULL, INDEX)
   - `sector` (TEXT, NULLABLE)
2. **`company_cik`**
   - `id` (INTEGER PK)
   - `company_id` (TEXT FK → `company.company_id`, INDEX)
   - `cik` (INTEGER, NOT NULL, INDEX)
   - `ticker` (TEXT, NOT NULL)
   - `valid_from` (DATE, NULLABLE)
   - `valid_to` (DATE, NULLABLE)
   - *Constraint:* Unique `(company_id, cik)`.
3. **`company_alias`**
   - `id` (INTEGER PK)
   - `company_id` (TEXT FK → `company.company_id`, INDEX)
   - `alias` (TEXT, NOT NULL, UNIQUE/INDEX — e.g., `"Apple"`, `"Apple Inc."`, `"AAPL"`)
4. **`filing`**
   - `accession` (TEXT PK, e.g. `"0000320193-26-000026"`)
   - `company_id` (TEXT FK → `company.company_id`, INDEX)
   - `cik` (INTEGER, NOT NULL, INDEX)
   - `form` (TEXT, NOT NULL — `"10-K"` or `"10-Q"`)
   - `filing_date` (DATE, NOT NULL, INDEX)
   - `period_end` (DATE, NOT NULL, INDEX)
   - `fiscal_year` (INTEGER, NOT NULL, INDEX)
   - `fiscal_period` (TEXT, NOT NULL — `"FY"`, `"Q1"`, `"Q2"`, `"Q3"`)
   - `source_url` (TEXT, NOT NULL)
   - `local_path` (TEXT, NOT NULL)
   - `sha256` (TEXT, NOT NULL)
   - `status` (TEXT, NOT NULL — `downloaded` | `parsed` | `parse_failed` | `indexed`)
   - `indexed_sha256` (TEXT, NULLABLE — enables incremental re-indexing)
5. **`section`**
   - `section_id` (TEXT PK, e.g. `"{accession}:{item_code}"`)
   - `filing_accession` (TEXT FK → `filing.accession`, INDEX)
   - `item_code` (TEXT, NOT NULL — for 10-K: `"1"`, `"1A"`, `"7"`, `"8"`, etc.; for 10-Q, Part-qualified to avoid collisions: `"P1_I1"`, `"P1_I2"`, `"P2_I1"`, `"P2_I1A"`, etc.)
   - `title` (TEXT, NOT NULL)
   - `char_start` (INTEGER, NOT NULL)
   - `char_end` (INTEGER, NOT NULL)
6. **`chunk`**
   - `chunk_id` (TEXT PK, deterministic hash/ID e.g. `"{accession}:{item_code}:{ordinal}"`)
   - `filing_accession` (TEXT FK → `filing.accession`, INDEX)
   - `section_item` (TEXT, NOT NULL)
   - `chunk_type` (TEXT, NOT NULL — `"text"` | `"table"`)
   - `ordinal` (INTEGER, NOT NULL)
   - `text` (TEXT, NOT NULL — includes context header; markdown for tables)
   - `table_json` (TEXT/JSON, NULLABLE — structured headers, rows, caption, unit)
   - `char_start` (INTEGER, NOT NULL)
   - `char_end` (INTEGER, NOT NULL)
   - `token_count` (INTEGER, NOT NULL)
   - `content_hash` (TEXT, NOT NULL, INDEX — used for within-company boilerplate deduplication)
   - `is_duplicate` (BOOLEAN, NOT NULL, DEFAULT FALSE — duplicate chunks stay in SQL if needed for inspection, skipped from Qdrant)
7. **`fact`**
   - `id` (INTEGER PK)
   - `company_id` (TEXT FK → `company.company_id`, INDEX)
   - `cik` (INTEGER, NOT NULL, INDEX — preserves provenance across CIK transitions like XOM)
   - `concept` (TEXT, NOT NULL, INDEX — e.g. `"us-gaap:Revenues"`)
   - `unit` (TEXT, NOT NULL — e.g. `"USD"`, `"USD/shares"`, `"shares"`)
   - `value` (NUMERIC/FLOAT, NOT NULL)
   - `period_start` (DATE, NULLABLE — NULL for instant/balance-sheet facts)
   - `period_end` (DATE, NOT NULL, INDEX)
   - `fiscal_year` (INTEGER, NOT NULL, INDEX)
   - `fiscal_period` (TEXT, NOT NULL, INDEX — `"FY"`, `"Q1"`, `"Q2"`, `"Q3"`)
   - `form` (TEXT, NOT NULL)
   - `filed` (DATE, NOT NULL, INDEX)
   - `accession` (TEXT, NOT NULL, INDEX)
   - *Index:* Composite index on `(company_id, concept, fiscal_year, fiscal_period, filed)`.

### 5.2 Qdrant Collection Schema

- **Collection:** `cite10_chunks`
- **Vectors:**
  - `dense`: `size=384`, `distance=Cosine`, `quantization_config=Scalar(int8, always_ram=True)`, `on_disk=True` (configurable).
  - `sparse`: BM25 sparse vector with IDF modifier enabled.
- **Point ID:** Deterministic UUIDv5 derived from `chunk_id` (guarantees idempotent upserts).
- **Payload (metadata only — no chunk text stored in Qdrant):**
  - `chunk_id`, `company_id`, `ticker`, `form`, `fiscal_year`, `fiscal_period`, `period_end`, `filing_date`, `section_item`, `chunk_type`, `accession`.
- **Payload Indexes:** `company_id` (keyword), `fiscal_year` (integer), `fiscal_period` (keyword), `form` (keyword), `section_item` (keyword).

---

## 6. Phased Implementation Plan

### Phase 0 — Repository Scaffold, Tooling & CI
- **Tasks:**
  1. Initialize Git repository (`git init`), create `.gitignore` (exclude `data/`, `.env`, `.venv/`, `__pycache__/`, `.ruff_cache/`, `*.db`).
  2. Configure Python 3.12 environment via `uv` and create `pyproject.toml` with core + dev dependencies (`typer`, `pydantic-settings`, `sqlalchemy`, `alembic`, `ruff`, `pytest`, etc.).
  3. Create `PLAN.md` (this plan), `DECISIONS.md`, `README.md`, and `.env.example`.
  4. Implement `src/cite10/config.py` (`pydantic-settings`), `src/cite10/db.py`, `src/cite10/models.py`, initial Alembic migration, and `src/cite10/cli.py` Typer skeleton (`--help` and stubbed subcommands).
  5. Create `docker-compose.yml` running Qdrant locally (pinned image tag, persistent volume).
  6. Configure `.pre-commit-config.yaml` and `.github/workflows/ci.yml` (`ruff check`, `ruff format --check`, `pytest`).
- **Acceptance Criteria:**
  - `uv run cite10 --help` lists all 7 commands cleanly.
  - `docker compose up -d qdrant` starts Qdrant and responds healthy on `localhost:6333`.
  - `ruff check` and `pytest` pass locally and in GitHub Actions CI.

### Phase 1 — Ingestion, Entity Resolution & Completeness Check
- **Tasks:**
  1. Implement `src/cite10/ingest/entities.py` seeding the 10 pilot companies into `company`, `company_cik`, and `company_alias` (explicitly modeling XOM's `34088` → `2115436` transition effective `2026-07-01`).
  2. Implement `src/cite10/ingest/download.py` wrapping `scraper.py`'s session/throttling/URL logic:
     - Read `USER_AGENT` from `Settings` (fail fast if still placeholder).
     - Query EDGAR submissions for **all** CIKs in `company_cik` (fixing the XOM 2-file gap).
     - Save XBRL facts per CIK (`data/xbrl/CIK{cik:010d}.json`) while preserving existing files.
     - Skip `10-K/A` and `10-Q/A` in v1 while logging skipped amendments.
     - Compute SHA-256 of downloaded `.htm` files and upsert `filing` rows (initially populating `period_end` from EDGAR metadata; refined by `dei` in Phase 2).
  3. Implement `src/cite10/ingest/completeness.py` (`cite10 check`): compare expected 10-K/10-Q filings from EDGAR submissions across all `company_cik` entries in the 3-year window against local files + DB rows; emit structured gap report.
  4. Wire `cite10 ingest` and `cite10 check`.
- **Acceptance Criteria:**
  - `cite10 ingest` backfills XOM via CIK `34088` + `2115436` without re-downloading existing filings.
  - `cite10 check` reports 12 filings (3 `10-K` + 9 `10-Q`) for all 10 pilot tickers, or documents any legitimate SEC gap.
  - Re-running `cite10 ingest` makes zero redundant network downloads.

### Phase 2 — Filing Parsing (`dei`, Sections & Tables)
- **Tasks:**
  1. **API Spike:** Test `edgartools` on local `.htm` files from `AAPL`, `JPM`, `WMT`, and `XOM` to verify offline parsing accuracy vs. BeautifulSoup/`lxml` fallback; record choice in `DECISIONS.md`.
  2. Implement `src/cite10/parse/dei.py`: extract inline XBRL `dei` cover-page tags (`DocumentType`, `DocumentFiscalYearFocus`, `DocumentFiscalPeriodFocus`, `DocumentPeriodEndDate`) from raw HTML before stripping hidden `ix:header` elements; update `filing.fiscal_year`, `filing.fiscal_period`, `filing.period_end`.
  3. Implement `src/cite10/parse/sections.py`: produce canonical cleaned plain text (preserving paragraph breaks) and split 10-Ks into Items (`1`, `1A`, `1B`, `2`, `3`, `7`, `7A`, `8`, `9A`, ...) and 10-Qs into Part-qualified Items (`P1_I1`, `P1_I2`, `P1_I3`, `P1_I4`, `P2_I1`, `P2_I1A`, ...) with accurate `[char_start, char_end]` offsets into the canonical text.
  4. Implement `src/cite10/parse/tables.py`: extract HTML tables into structured JSON (headers, rows, caption, preceding context sentence, detected unit scale such as `"in millions"` / `"in thousands"`), replacing inline table blobs in text with deterministic placeholders or offset markers so tables are never split mid-table.
  5. Save per-filing JSON to `data/parsed/<accession>.json`, write `section` rows, and emit a per-filing parse report logging found/missing Items (`cite10 parse`).
- **Acceptance Criteria:**
  - Every `10-K` parses Items `1A`, `7`, and `8`; every `10-Q` parses MD&A (`P1_I2`); any failures are explicitly flagged in the parse report.
  - `dei` extraction accurately reflects non-December fiscal calendars (`AAPL` Sep, `MSFT` Jun, `WMT` Jan).
  - Manual spot-check of 5 filings (including `JPM` and `XOM`) confirms section boundaries, char offsets, and table units match source HTML.

### Phase 3 — Structured XBRL Facts Loader
- **Tasks:**
  1. Implement `src/cite10/facts/load_xbrl.py` (`cite10 facts`): parse all `data/xbrl/*.json` files per `company_cik`, normalize `period_start`, `period_end`, `fy`, `fp`, `form`, `filed`, `accn`, `unit`, `val`, and load into `fact` idempotently.
  2. Handle SEC duration nuances: distinguish standalone 3-month quarterly flows (~80–100 days) from 6M/9M YTD flows (~170–280 days) and instant balance-sheet items (`period_start is None`) so quarterly queries do not return YTD sums.
  3. Implement `src/cite10/facts/concepts.py`: map canonical metrics (`revenue`, `net_income`, `eps_diluted`, `operating_income`, `gross_profit`, `total_assets`, `operating_cash_flow`, `rd_expense`, plus banking equivalents for `JPM` such as interest/noninterest revenue) to ordered lists of `us-gaap:*` tags.
- **Acceptance Criteria:**
  - All 10 companies' facts (including both XOM CIKs) load cleanly without duplicates on re-run.
  - 20 hand-checked values across multiple companies (including `JPM` and `AAPL`/`WMT`) and periods match the actual 10-K/10-Q financial statements.

### Phase 4 — Chunking, Embedding & Qdrant Indexing
- **Tasks:**
  1. Implement `src/cite10/index/chunker.py`:
     - Text chunks: 300–800 tokens (verify tokenizer matching `bge-small-en-v1.5`), ~10–15% overlap along paragraph/sub-heading boundaries within a single section. Prepend context header: `[Company | Form | FY Period | Section Title]`.
     - Table chunks: 1 chunk per table rendered as Markdown with caption + unit note; if exceeding max token budget, split by row groups while repeating header rows and unit note.
     - Compute `content_hash` and flag exact within-company boilerplate duplicates (`is_duplicate=True`).
  2. Implement `src/cite10/index/embed.py`: batch dense embedding (`BAAI/bge-small-en-v1.5`) + sparse BM25 (`fastembed`).
  3. Implement `src/cite10/index/qdrant_store.py` (`cite10 index`): create collection with named `dense` (int8 scalar quantization flag, `on_disk`) + `sparse` vectors and payload indexes; perform incremental upsert only where `filing.indexed_sha256 != filing.sha256`.
- **Acceptance Criteria:**
  - `cite10 index` builds end-to-end for all 10 companies and logs chunk counts (text, table, deduplicated) per filing.
  - Re-running `cite10 index` performs zero embedding/upsert operations when files are unchanged.

### Phase 5 — Hybrid Retrieval & Reranking
- **Tasks:**
  1. Implement `src/cite10/query/retrieve.py`: Qdrant Query API prefetching dense (using documented BGE query prefix) + sparse BM25, fused with RRF, filtered by metadata (`company_id`, `form`, `fiscal_year`, `fiscal_period`, `section_item`).
  2. Implement `src/cite10/query/rerank.py`: cross-encoder (`BAAI/bge-reranker-base`) scoring top 30–40 hybrid results and returning top 6–10 chunks hydrated with text from SQLite.
  3. Add a retrieval debug/inspection CLI flag or helper so golden-set recall@10 can be measured without LLM calls.
- **Acceptance Criteria:**
  - Retrieval recall@10 ≥ `0.85` on single-document questions in the initial golden set.
  - Metadata filters strictly isolate requested company/period/section.

### Phase 6 — Query Understanding, Routing & Deterministic SQL Lookup
- **Tasks:**
  1. Implement `src/cite10/query/understand.py`: LLM call returning Pydantic `QueryPlan` (`intent` ∈ `{numeric_lookup, narrative, trend, comparison, mixed, out_of_scope}`, extracted company strings, period expressions).
  2. Implement deterministic entity resolution via `company_alias` + `rapidfuzz` fallback, and relative period resolution (e.g., `"last 4 quarters"`) anchored to the **latest indexed filing** per company (not `date.today()`).
  3. Implement `src/cite10/query/router.py`:
     - `numeric_lookup` → SQL query against `fact` (preferring latest `filed` date for restatements, distinguishing 3M standalone vs YTD vs FY).
     - `narrative` → single hybrid retrieval.
     - `trend` / `comparison` → per-(company, period) retrieval fan-out + merge.
     - `mixed` → SQL `fact` lookup + hybrid retrieval.
     - `out_of_scope` → immediate structured abstention.
- **Acceptance Criteria:**
  - Numeric questions resolve via SQL accurately for `AAPL` (Sep FY), `MSFT` (Jun FY), `WMT` (Jan FY), and `XOM` (across CIK change).
  - Unindexed companies/periods resolve to `out_of_scope` or missing coverage rather than hallucinating.

### Phase 7 — Grounded Generation, Corrective Loop & Verification
- **Tasks:**
  1. Implement `src/cite10/answer/schemas.py`: `Citation`, `Claim` (`text`, `chunk_ids`, `fact_ids`, `numbers`), `Coverage`, and `AnswerResponse` (`answer`, `claims`, `abstained`, `abstention_reason`, `coverage`).
  2. Implement `src/cite10/answer/generate.py` using LangGraph for the corrective state machine:
     - **Grade** kept chunks/facts for sufficiency (rule-based + lightweight LLM check).
     - If insufficient: **Rewrite** query and retry retrieval once → if still insufficient, **Widen** filters (e.g., drop section filter) once → if still insufficient, **Abstain** (`"not found in the indexed filings"` + what *is* indexed).
     - **Generate** structured `AnswerResponse` strictly from retrieved context + SQL `fact` rows.
  3. Implement `src/cite10/answer/verify.py`:
     - Verify every cited `chunk_id` / `fact_id` exists in the retrieved context set.
     - Verify every claimed number matches the cited chunk text or `fact` row within rounding and unit scale normalization (e.g., `$391,035 million` ↔ `391035000000`).
     - Trigger one repair/regeneration attempt on failure, else force abstention.
  4. Wire `cite10 ask "..."`.
- **Acceptance Criteria:**
  - 0% invalid citations (every cited `chunk_id` belongs to the retrieved set).
  - Numeric claims match cited chunks/facts within rounding tolerance.
  - Abstention recall ≥ `0.80` on unanswerable eval questions.

### Phase 8 — Evaluation Framework, Golden Set & RAGAS Metrics
- **Tasks:**
  1. Build `eval/questions.jsonl` (≥ 60 questions covering single number, trend, cross-company comparison, narrative, mixed, and ~20% unanswerable). Auto-generate numeric Q&A from `fact`; hand-author narrative Q&A from real filings and verify.
  2. Implement deterministic metrics in `eval/metrics.py`:
     - Retrieval: `recall@k`, `MRR` against gold `section_item` / `filing_accession` / passage criteria.
     - Answer & grounding: numeric exact-match within rounding/unit tolerance, citation validity (100% of cited `chunk_id`s in retrieved set), abstention precision/recall, latency, and token cost.
  3. Implement the RAGAS evaluation module in `eval/ragas_eval.py`:
     - **Verify** the installed `ragas` version API (e.g., `SingleTurnSample`, `EvaluationDataset`, `Faithfulness`, `ResponseRelevancy` / `AnswerRelevancy`).
     - Wire RAGAS to use the project's configured judge LLM (via `litellm` / LangChain wrapper, configurable separately via `EVAL_LLM_MODEL` to reduce self-grading bias) and local `BAAI/bge-small-en-v1.5` embeddings (avoiding external embedding API costs).
     - Map each evaluated query into a RAGAS sample (`user_input=question`, `response=answer`, `retrieved_contexts=[chunk.text for chunk in kept_chunks]`, plus `reference` where available).
     - Evaluate **`Faithfulness`** (every generated statement entailed by `retrieved_contexts`) and **`Answer/Response Relevancy`** (answer directly addresses the user question) on answered queries; track intentionally abstained unanswerable questions separately via abstention precision/recall so valid abstentions do not skew relevancy scores.
  4. Implement `eval/run_eval.py` (`cite10 eval`) supporting `--retrieval-only` (CI, zero LLM cost), `--deterministic-only`, and `--with-ragas`, persisting timestamped JSON + Markdown scorecards and lowest-scoring failure cases under `eval/runs/`.
- **Acceptance Criteria:**
  - `cite10 eval --retrieval-only` runs in CI without API keys.
  - `cite10 eval --with-ragas` computes and logs `Faithfulness` (initial target ≥ `0.85`), `Answer/Response Relevancy` (initial target ≥ `0.80`), deterministic numeric/citation/abstention metrics, and a per-question failure report.
  - Every failure discovered during eval is added as a regression case to `eval/questions.jsonl`.

### Phase 9 — FastAPI Service & Streamlit UI
- **Tasks:**
  1. Implement `src/cite10/api/main.py`: `GET /health`, `GET /companies` (indexed companies + period coverage), `POST /ask` (returns `AnswerResponse` with citation metadata, passage text, char offsets, and SEC `source_url`).
  2. Implement `src/cite10/ui/app.py`: Streamlit interface displaying the answer, coverage banner, investment-advice disclaimer, clickable inline/list citations, and a side-by-side passage viewer linking directly to the SEC EDGAR filing URL.
- **Acceptance Criteria:**
  - End-to-end query via Streamlit displays grounded answer, coverage, clickable citation, exact source passage, and EDGAR link.
  - API returns clear error states on upstream LLM rate limits.

### Phase 10 — Operations, Tracing & Documentation
- **Tasks:**
  1. Add optional Langfuse tracing in `llm.py` and query pipeline (traces route, filters, retrieved chunks, prompt, verifier outcome, latency).
  2. Add incremental update workflow / GitHub Action or scheduled CLI script (`cite10 ingest && cite10 check && cite10 parse && cite10 facts && cite10 index`) with completeness-gap alert output.
  3. Finalize `README.md` with architecture diagram, setup steps, CLI reference, and Phase 8 eval benchmark table.
- **Acceptance Criteria:**
  - New filings dropped by SEC EDGAR are picked up and indexed incrementally without manual steps.
  - Every `/ask` trace is inspectable when Langfuse is enabled.

### Phase 11 — Free-Tier Deployment
- **Tasks:**
  1. **Verify** current Qdrant Cloud free-tier limits (~1 GB), Hugging Face Spaces / Streamlit Community Cloud RAM limits, and chosen free-tier LLM rate limits.
  2. Build and index the pilot dataset into Qdrant Cloud (int8 quantized, metadata-only payloads) + export slim SQLite DB (excluding unused raw blobs if needed) + add scheduled keep-alive ping to prevent Qdrant Cloud free cluster suspension.
  3. Deploy FastAPI/Streamlit app with secrets managed via platform secret store.
- **Acceptance Criteria:**
  - Public demo URL answers questions over the 10-company indexed subset within free-tier memory/storage bounds and gracefully surfaces rate-limit errors.

### Phase 12 — Sector-by-Sector Scale (Post-v1 Demo)
- **Tasks:**
  1. Expand ticker universe in batches of 25–50 companies by sector toward S&P 500.
  2. Run `cite10 ingest`, `cite10 check`, `cite10 parse`, `cite10 facts`, `cite10 index` per batch and review completeness/parse reports before advancing to the next batch.
- **Acceptance Criteria:**
  - Each 25–50 company batch clears completeness and parse-quality gates before the next batch is added; Qdrant storage budget monitored (migrate to Postgres/pgvector or paid tier only when free tier saturates).

---

## 7. Key Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **XOM multi-CIK split & missing XBRL** | Missing 10 filings and incomplete financial history | Model `company_cik` 1:N from Phase 1; fetch submissions and `companyfacts` per CIK, not per ticker |
| **10-Q Item code collisions** | `Item 1` (Financial Statements vs. Legal) and `Item 1A` overwrite or misroute | Use Part-qualified `item_code` (`P1_I1`, `P1_I2`, `P2_I1A`) in `section` and Qdrant payloads |
| **YTD vs. 3M quarterly XBRL facts** | Q2/Q3 queries return 6M/9M cumulative revenue instead of standalone quarter | Store `period_start` & `period_end` on `fact` and filter by period duration (~90d vs ~180/270d vs ~365d) |
| **Free-tier RAM exhaustion** | Loading `bge-small` + `fastembed` + `bge-reranker-base` exceeds 1–2 GB cloud container RAM | Profile memory in Phase 9/11; load models once at startup (`@st.cache_resource` / FastAPI lifespan) and use quantized/ONNX reranker if needed |
| **Numeric verification false positives** | Verifier rejects valid answer because text says `$391.0B` while XBRL has `391035000000` | Normalize units (`thousand`, `million`, `billion`, `%`) and apply relative rounding tolerance (e.g., 0.5%–1% for stated rounded figures) |
| **`edgartools` offline HTML support** | `edgartools` may expect live EDGAR API objects rather than local `.htm` files | Run an explicit spike in Phase 2 on local files; fall back cleanly to BeautifulSoup + `lxml` + `pandas.read_html` if needed |
