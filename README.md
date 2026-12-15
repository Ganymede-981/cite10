# Cite10

Cited question answering over SEC EDGAR 10-K, 10-Q, and XBRL filings.

> **Disclaimer:** Informational tool over public SEC filings only. Not investment advice.

## Quickstart (Dev)

```bash
uv venv --python 3.12
uv sync --extra dev
cp .env.example .env
docker compose up -d qdrant
uv run alembic upgrade head
uv run cite10 --help
```

See [PLAN.md](PLAN.md) for the phased architecture and [DECISIONS.md](DECISIONS.md) for architectural decision records.

