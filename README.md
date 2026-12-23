---
title: Cite10
emoji: 📄
colorFrom: slate
colorTo: green
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Cite10

Cited question answering over SEC EDGAR **10-K**, **10-Q**, and **XBRL** filings. Every claim is linked back to its filing accession, fiscal period, section/table, character offsets, and original SEC URL—and the system abstains when evidence is missing.

> **Disclaimer:** Cite10 provides informational summaries from public SEC filings only. It does **not** provide investment, financial, or legal advice.

---

## Architecture

```mermaid
flowchart LR
    SEC["SEC EDGAR (10-K / 10-Q / XBRL)"] --> Ingest["cite10 ingest & check"]
    Ingest --> Parse["cite10 parse (DEI + Sections + Tables)"]
    Ingest --> Facts["cite10 facts (SQLite XBRL)"]
    Parse --> Index["cite10 index (BGE-small + BM25 -> Qdrant)"]
    Q["User Question"] --> Understand["Query Planner + Entity/Period Resolver"]
    Understand -->|numeric_lookup| Facts
    Understand -->|narrative / trend / comparison| Retrieve["Qdrant RRF + API Reranker"]
    Facts --> Graph["LangGraph Grade -> Rewrite/Widen -> Generate -> Verify"]
    Retrieve --> Graph
    Graph --> Out["Verified Answer + Citations + Coverage"]
    Out --> API["FastAPI (/ask, /companies, /health)"]
    API --> UI["Streamlit UI (Side-by-Side Passage Viewer)"]
```

---

## Quickstart

### 1. Install & Configure

```bash
uv venv --python 3.12
uv sync --extra dev
cp .env.example .env
```

Edit `.env`:
* `SEC_USER_AGENT`: descriptive Name + Email required by SEC EDGAR fair-access rules.
* `LLM_MODEL` / `EVAL_LLM_MODEL`: defaults to `groq/qwen/qwen3-32b` via LiteLLM (`GROQ_API_KEY`).
* `RERANKER_BACKEND`: defaults to `api` (`https://api.cohere.com/v2/rerank` or `https://api.jina.ai/v1/rerank` with `RERANKER_API_KEY`; falls back gracefully to Qdrant RRF order if no rerank key is set).
* `QDRANT_URL` / `QDRANT_PATH`: connects to Docker Qdrant (`docker compose up -d qdrant`) or falls back to local embedded `data/qdrant_local`.

### 2. Initialize Database

```bash
uv run alembic upgrade head
```

---

## CLI Reference

All pipeline commands are idempotent:

```bash
uv run cite10 ingest                     # Download missing 10-K/10-Q & multi-CIK XBRL facts
uv run cite10 check                      # Verify completeness against SEC EDGAR submissions
uv run cite10 parse                      # Extract inline-XBRL DEI, sections, and Markdown tables
uv run cite10 facts                      # Load structured XBRL company facts into SQLite
uv run cite10 index                      # Chunk + deduplicate boilerplate + upsert to Qdrant
uv run cite10 retrieve "gross margin" -t AAPL -s 7
uv run cite10 ask "What was Apple's revenue in FY2026?"
uv run cite10 eval --retrieval-only      # CI-safe retrieval recall@10 & MRR (no LLM cost)
uv run cite10 eval --with-ragas          # Full scorecard + RAGAS Faithfulness & Answer Relevancy
uv run cite10 sync                       # Incremental ingest -> check -> parse -> facts -> index
```

---

## Running the API & UI

```bash
# FastAPI backend
uv run uvicorn cite10.api.main:app --reload --port 8000

# Streamlit UI (in a second terminal)
uv run streamlit run src/cite10/ui/app.py
```

---

## Current Pilot Benchmarks (10 Tickers, 3 Years)

* **Ingestion & Completeness (`cite10 check`):** 10/10 pilot companies (`AAPL`, `MSFT`, `NVDA`, `JPM`, `XOM`, `JNJ`, `WMT`, `PG`, `TSLA`, `KO`) at `3/3` 10-Ks and `9/9` 10-Qs (**120 filings**), including `XOM` across both CIK `34088` and CIK `2115436`.
* **Parsing (`cite10 parse`):** `120/120` filings parsed with `0` failures (`data/parsed/_parse_report.json`), including integrated Annual Report / 10-Q handling for `JPM` and `XOM`.
* **XBRL Facts (`cite10 facts`):** `92,099` structured fact rows loaded (`22/22` cross-company checks matched 10-K/10-Q tables).
* **Retrieval (`cite10 eval --retrieval-only -t AAPL`):** `Recall@10 = 1.000`, `MRR = 0.782` across `7` single-company retrieval questions.

*(Run `uv run cite10 index` to vector-index any remaining companies beyond `AAPL`, and add your `GROQ_API_KEY` to `.env` before running live `cite10 ask` or `cite10 eval --with-ragas`.)*

---

## Documentation

* [PLAN.md](PLAN.md) — Phased implementation plan & acceptance criteria
* [DECISIONS.md](DECISIONS.md) — Architectural Decision Records
