"""FastAPI backend exposing /health, /companies, /ask, and /passages."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from cite10.answer.generate import answer_question
from cite10.answer.schemas import AnswerResponse
from cite10.config import Settings, get_settings
from cite10.db import get_default_engine, session_scope
from cite10.index.embed import get_embedder
from cite10.index.qdrant_store import get_qdrant_client
from cite10.models import Chunk, Company, CompanyCIK, Filing
from cite10.query.rerank import get_reranker

DISCLAIMER = "Informational tool over public SEC filings only. Not investment advice."


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


class CompanyCoverageOut(BaseModel):
    company_id: str
    name: str
    primary_ticker: str
    sector: str | None
    ciks: list[int]
    total_filings: int
    indexed_filings: int
    periods: list[str]


class PassageOut(BaseModel):
    chunk_id: str
    filing_accession: str
    section_item: str
    chunk_type: str
    text: str
    char_start: int
    char_end: int
    source_url: str


def create_app(
    *,
    settings: Settings | None = None,
    completion_fn: Callable[..., Any] | None = None,
    frontend_dist: Path | None = None,
    preload: bool | None = None,
    include_root: bool = True,
) -> FastAPI:
    """Create configured FastAPI application instance."""
    cfg = settings or get_settings()
    should_preload = (not os.getenv("PYTEST_CURRENT_TEST")) if preload is None else preload
    dist_dir = (
        frontend_dist
        if frontend_dist is not None
        else Path(__file__).resolve().parents[3] / "frontend" / "dist"
    )
    index_html = dist_dir / "index.html"
    assets_dir = dist_dir / "assets"

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if should_preload:
            get_default_engine()
            get_qdrant_client(cfg)
            get_embedder(cfg.dense_model, cfg.sparse_model).embed_query("warmup")
            get_reranker(cfg)
        yield

    app = FastAPI(
        title="Cite10 API",
        description="Cited question answering over SEC 10-K, 10-Q, and XBRL filings.",
        version="0.1.0",
        lifespan=lifespan,
    )
    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    if include_root and assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    if include_root:

        @app.get("/", response_model=None)
        def root() -> FileResponse | dict[str, Any]:
            if index_html.is_file():
                return FileResponse(index_html)
            return {
                "service": "Cite10 API",
                "docs": "/docs",
                "endpoints": ["/health", "/companies", "/ask", "/passages/{chunk_id}"],
                "ui_hint": (
                    "Build frontend/ (npm run build) or run Streamlit: "
                    "uv run --no-sync streamlit run src/cite10/ui/app.py"
                ),
            }

    @app.get("/health")
    def health() -> dict[str, Any]:
        with session_scope() as session:
            total_filings = session.scalar(select(func.count(Filing.accession))) or 0
            indexed_filings = (
                session.scalar(
                    select(func.count(Filing.accession)).where(Filing.status == "indexed")
                )
                or 0
            )
            companies_count = session.scalar(select(func.count(Company.company_id))) or 0
        return {
            "status": "ok",
            "companies": companies_count,
            "total_filings": total_filings,
            "indexed_filings": indexed_filings,
            "llm_model": cfg.llm_model,
            "reranker_backend": cfg.reranker_backend,
            "disclaimer": DISCLAIMER,
        }

    @app.get("/companies", response_model=list[CompanyCoverageOut])
    def companies() -> list[CompanyCoverageOut]:
        with session_scope() as session:
            cos = session.scalars(select(Company).order_by(Company.company_id)).all()
            out: list[CompanyCoverageOut] = []
            for c in cos:
                ciks = [
                    row.cik
                    for row in session.scalars(
                        select(CompanyCIK).where(CompanyCIK.company_id == c.company_id)
                    ).all()
                ]
                filings = session.scalars(
                    select(Filing)
                    .where(Filing.company_id == c.company_id)
                    .order_by(Filing.period_end.desc())
                ).all()
                periods = [f"FY{f.fiscal_year} {f.fiscal_period} ({f.form})" for f in filings]
                indexed_n = sum(1 for f in filings if f.status == "indexed")
                out.append(
                    CompanyCoverageOut(
                        company_id=c.company_id,
                        name=c.name,
                        primary_ticker=c.primary_ticker,
                        sector=c.sector,
                        ciks=ciks,
                        total_filings=len(filings),
                        indexed_filings=indexed_n,
                        periods=periods,
                    )
                )
            return out

    @app.post("/ask", response_model=AnswerResponse)
    def ask(req: AskRequest) -> AnswerResponse:
        try:
            with session_scope() as session:
                return answer_question(
                    session,
                    req.question,
                    settings=cfg,
                    completion_fn=completion_fn,
                )
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if "rate" in low and "limit" in low or "429" in low:
                raise HTTPException(
                    status_code=429,
                    detail=f"Upstream LLM rate limit reached; please retry shortly. ({msg})",
                ) from exc
            raise HTTPException(
                status_code=503,
                detail=f"Query failed: {msg}",
            ) from exc

    @app.get("/passages/{chunk_id:path}", response_model=PassageOut)
    def get_passage(chunk_id: str) -> PassageOut:
        with session_scope() as session:
            row = session.execute(
                select(Chunk, Filing.source_url)
                .join(Filing, Chunk.filing_accession == Filing.accession)
                .where(Chunk.chunk_id == chunk_id)
            ).first()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Chunk '{chunk_id}' not found.")
            chunk, source_url = row
            return PassageOut(
                chunk_id=chunk.chunk_id,
                filing_accession=chunk.filing_accession,
                section_item=chunk.section_item,
                chunk_type=chunk.chunk_type,
                text=chunk.text,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                source_url=source_url,
            )

    return app


app = create_app()
