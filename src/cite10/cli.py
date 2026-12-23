"""Typer CLI entrypoint for Cite10."""

import sys
from pathlib import Path
from typing import Annotated

import typer

from cite10.answer.generate import answer_question
from cite10.config import get_settings
from cite10.db import Base, get_default_engine, session_scope
from cite10.facts.load_xbrl import load_all_xbrl_facts
from cite10.index.qdrant_store import index_all_filings
from cite10.ingest.completeness import check_completeness
from cite10.ingest.download import run_ingest
from cite10.ingest.entities import onboard_company_from_edgar, sync_configured_companies
from cite10.ops.sync import run_incremental_sync
from cite10.parse.pipeline import parse_all_filings
from cite10.query.rerank import retrieve_and_rerank
from cite10.query.retrieve import RetrievalFilters

app = typer.Typer(
    name="cite10",
    help="Cited question answering over SEC 10-K, 10-Q, and XBRL filings.",
    no_args_is_help=True,
)


@app.command("add-company")
def add_company(
    tickers: Annotated[
        list[str],
        typer.Argument(..., help="Ticker symbol(s) to onboard from SEC EDGAR or explicit CIKs."),
    ],
    cik: Annotated[
        list[int] | None,
        typer.Option(
            "--cik",
            help="Explicit CIK(s) for a single ticker (skip company_tickers.json lookup).",
        ),
    ] = None,
    sector: Annotated[
        str | None,
        typer.Option("--sector", help="Optional sector override (when adding a single ticker)."),
    ] = None,
    alias: Annotated[
        list[str] | None,
        typer.Option("--alias", help="Extra search alias(es) to attach (single ticker)."),
    ] = None,
    no_save: Annotated[
        bool,
        typer.Option("--no-save", help="Only write to DB; do not update config/companies.json."),
    ] = False,
) -> None:
    """Onboard new company ticker(s) into SQLite/Turso and config/companies.json."""
    if (cik or sector or alias) and len(tickers) > 1:
        raise typer.BadParameter("--cik, --sector, and --alias only apply to a single ticker.")
    settings = get_settings()
    Base.metadata.create_all(get_default_engine())
    with session_scope() as session:
        sync_configured_companies(session, settings)
        for t in tickers:
            spec = onboard_company_from_edgar(
                session,
                t,
                ciks=cik,
                sector=sector,
                aliases=alias,
                settings=settings,
                save_to_config=not no_save,
            )
            cik_str = ", ".join(str(c.cik) for c in spec.ciks)
            typer.echo(f"Added {spec.company_id} ({spec.name}) | CIKs=[{cik_str}] | {spec.sector}")


@app.command()
def ingest(
    ticker: Annotated[
        list[str] | None,
        typer.Option("--ticker", "-t", help="Limit ingestion to specific ticker(s)."),
    ] = None,
    local_only: Annotated[
        bool,
        typer.Option("--local-only", help="Only seed entities and register manifest files."),
    ] = False,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Refresh cached EDGAR submissions JSON."),
    ] = False,
) -> None:
    """Download filings and XBRL facts for configured companies."""
    settings = get_settings()
    with session_scope() as session:
        summary = run_ingest(
            session,
            settings,
            tickers=ticker,
            refresh_submissions=refresh,
            local_only=local_only,
        )
    typer.echo(
        f"Ingest complete: companies={summary.companies_processed}, "
        f"registered={summary.filings_registered}, downloaded={summary.filings_downloaded}, "
        f"skipped_existing={summary.filings_skipped_existing}, "
        f"xbrl_downloaded={summary.xbrl_downloaded}, "
        f"amendments_skipped={summary.amendments_skipped}"
    )


@app.command()
def check(
    ticker: Annotated[
        list[str] | None,
        typer.Option("--ticker", "-t", help="Limit check to specific ticker(s)."),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Verify local DB and files without querying EDGAR."),
    ] = False,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Refresh cached EDGAR submissions JSON."),
    ] = False,
) -> None:
    """Check local filing completeness against SEC EDGAR submissions."""
    settings = get_settings()
    with session_scope() as session:
        reports = check_completeness(
            session, settings, tickers=ticker, offline=offline, refresh=refresh
        )

    any_gap = False
    for r in reports:
        status = "OK" if r.is_complete else "GAP"
        if not r.is_complete:
            any_gap = True
        typer.echo(
            f"[{status}] {r.company_id:5s} | 10-K: {r.present_10k}/{r.expected_10k} | "
            f"10-Q: {r.present_10q}/{r.expected_10q} | "
            f"amendments_skipped={r.amendments_skipped} | "
            f"missing={len(r.missing_accessions)}"
        )
        for m in r.missing_accessions:
            typer.echo(f"   missing from DB/disk: {m}")
        for d in r.missing_files_on_disk:
            typer.echo(f"   missing file on disk: {d}")

    if any_gap:
        raise typer.Exit(code=1)


@app.command()
def parse(
    ticker: Annotated[
        list[str] | None,
        typer.Option("--ticker", "-t", help="Limit parsing to specific ticker(s)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-parse filings even if already parsed."),
    ] = False,
) -> None:
    """Extract DEI cover metadata, Item sections, and tables."""
    settings = get_settings()
    with session_scope() as session:
        report = parse_all_filings(session, settings, tickers=ticker, force=force)

    typer.echo(
        f"Parse complete: total={report.total_filings}, ok={report.parsed_ok}, "
        f"failed={report.failed}, cached={report.skipped_cached}"
    )
    for res in report.results:
        if not res.ok:
            typer.echo(
                f"  [FAIL] {res.company_id} {res.form} {res.accession}: "
                f"missing={res.missing_required_items} err={res.error}"
            )
    if report.failed > 0:
        raise typer.Exit(code=1)


@app.command()
def facts(
    ticker: Annotated[
        list[str] | None,
        typer.Option("--ticker", "-t", help="Limit XBRL loading to specific ticker(s)."),
    ] = None,
) -> None:
    """Load structured XBRL company facts into SQLite."""
    settings = get_settings()
    with session_scope() as session:
        summary = load_all_xbrl_facts(session, settings, tickers=ticker)
    typer.echo(
        f"Facts loaded: files={summary.files_processed}, "
        f"inserted={summary.facts_inserted}, skipped_pre_2021={summary.facts_skipped_old}"
    )


@app.command()
def index(
    ticker: Annotated[
        list[str] | None,
        typer.Option("--ticker", "-t", help="Limit indexing to specific ticker(s)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-index filings even if SHA-256 is unchanged."),
    ] = False,
) -> None:
    """Chunk parsed filings, compute embeddings, and upsert into Qdrant."""
    settings = get_settings()

    def _log_stat(st) -> None:
        typer.echo(
            f"  [indexed] {st.company_id} {st.form} {st.accession}: "
            f"total={st.total_chunks} (text={st.text_chunks}, table={st.table_chunks}, "
            f"dedup={st.dedup_skipped})"
        )

    with session_scope() as session:
        summary = index_all_filings(
            session,
            settings,
            tickers=ticker,
            force=force,
            on_filing_indexed=_log_stat,
        )

    typer.echo(
        f"Index complete: filings_indexed={summary.filings_indexed}, "
        f"skipped_unchanged={summary.filings_skipped_unchanged}, "
        f"stored={summary.chunks_stored}, upserted={summary.chunks_upserted}, "
        f"deduped={summary.chunks_deduped}"
    )


@app.command()
def retrieve(
    query: Annotated[str, typer.Argument(..., help="Search query over indexed SEC filings.")],
    ticker: Annotated[
        str | None, typer.Option("--ticker", "-t", help="Filter by company ticker.")
    ] = None,
    form: Annotated[
        str | None, typer.Option("--form", help="Filter by form (10-K or 10-Q).")
    ] = None,
    fiscal_year: Annotated[
        int | None, typer.Option("--year", "-y", help="Filter by fiscal year.")
    ] = None,
    section: Annotated[
        str | None, typer.Option("--section", "-s", help="Filter by section item code.")
    ] = None,
    top_n: Annotated[int, typer.Option("--top-n", "-k", help="Number of results to show.")] = 6,
) -> None:
    """Run metadata-filtered hybrid retrieval and cross-encoder reranking."""
    settings = get_settings()
    filters = RetrievalFilters(
        company_id=ticker.upper() if ticker else None,
        form=form.upper() if form else None,
        fiscal_year=fiscal_year,
        section_item=section,
    )
    with session_scope() as session:
        chunks = retrieve_and_rerank(
            session, query, filters=filters, top_n=top_n, settings=settings
        )

    if not chunks:
        typer.echo("No matching chunks found.")
        return

    for i, ch in enumerate(chunks, start=1):
        score_str = (
            f"rerank={ch.rerank_score:.3f}"
            if ch.rerank_score is not None
            else f"rrf={ch.score:.4f}"
        )
        preview = ch.text.replace("\n", " ")[:180]
        typer.echo(
            f"{i}. [{ch.company_id} {ch.form} FY{ch.fiscal_year} {ch.fiscal_period} "
            f"Item {ch.section_item}] ({score_str}) {ch.chunk_id}\n   {preview}..."
        )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(..., help="Natural-language question over filings.")],
    json_out: Annotated[
        bool, typer.Option("--json", help="Print full structured AnswerResponse JSON.")
    ] = False,
) -> None:
    """Answer a question with verified filing citations."""
    settings = get_settings()
    with session_scope() as session:
        resp = answer_question(session, question, settings=settings)

    if json_out:
        typer.echo(resp.model_dump_json(indent=2))
        return

    typer.echo(resp.answer)
    if resp.coverage.companies or resp.coverage.periods:
        typer.echo(
            f"\nCoverage: companies={resp.coverage.companies} | periods={resp.coverage.periods}"
        )
    if resp.citations:
        typer.echo("\nCitations:")
        for c in resp.citations:
            typer.echo(
                f"  - [{c.citation_id}] {c.company_id} {c.form} FY{c.fiscal_year} "
                f"{c.fiscal_period} (Item {c.section_item}) -> {c.source_url}"
            )
    typer.echo("\nNote: Informational summary from SEC filings only; not investment advice.")


@app.command("eval")
def run_eval(
    retrieval_only: Annotated[
        bool, typer.Option("--retrieval-only", help="Run retrieval eval only (no LLM cost).")
    ] = False,
    with_ragas: Annotated[
        bool, typer.Option("--with-ragas", help="Include RAGAS faithfulness & relevancy metrics.")
    ] = False,
    ticker: Annotated[
        list[str] | None, typer.Option("--ticker", "-t", help="Filter eval questions by ticker.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Limit number of questions evaluated.")
    ] = None,
) -> None:
    """Evaluate retrieval, numeric accuracy, citations, and RAGAS metrics."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from eval.run_eval import run_evaluation

    settings = get_settings()
    with session_scope() as session:
        card = run_evaluation(
            session,
            settings=settings,
            retrieval_only=retrieval_only,
            with_ragas=with_ragas,
            tickers=ticker,
            limit=limit,
        )

    typer.echo(f"=== Cite10 Eval Scorecard ({card.mode}) ===")
    typer.echo(f"Questions evaluated: {card.total_questions}")
    if card.recall_at_10 is not None:
        typer.echo(f"Recall@10:           {card.recall_at_10:.3f}")
    if card.mrr is not None:
        typer.echo(f"MRR:                 {card.mrr:.3f}")
    if card.numeric_accuracy is not None:
        typer.echo(f"Numeric accuracy:    {card.numeric_accuracy:.3f}")
    if card.citation_validity_rate is not None:
        typer.echo(f"Citation validity:   {card.citation_validity_rate:.3f}")
    if card.abstention_precision is not None:
        typer.echo(
            f"Abstention P / R:    {card.abstention_precision:.3f} / {card.abstention_recall:.3f}"
        )
    if card.ragas_faithfulness is not None:
        typer.echo(f"RAGAS Faithfulness:  {card.ragas_faithfulness:.3f}")
    if card.ragas_answer_relevancy is not None:
        typer.echo(f"RAGAS Relevancy:     {card.ragas_answer_relevancy:.3f}")
    typer.echo(f"Avg latency (ms):    {card.avg_latency_ms:.1f}")
    typer.echo(f"Failures ({len(card.failures)}):")
    for fail in card.failures[:15]:
        typer.echo(f"  - [{fail.id}] ({fail.qtype}) {fail.failure_reason}")


@app.command()
def sync(
    ticker: Annotated[
        list[str] | None, typer.Option("--ticker", "-t", help="Limit sync to specific ticker(s).")
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Skip live SEC network calls.")
    ] = False,
    stateless: Annotated[
        bool,
        typer.Option(
            "--stateless",
            help="Skip local-file checks and unchanged XBRL reloads (for GitHub Actions / CI).",
        ),
    ] = False,
    fail_on_gap: Annotated[
        bool, typer.Option("--fail-on-gap", help="Exit non-zero if completeness gaps are found.")
    ] = False,
) -> None:
    """Run incremental ingest -> completeness check -> parse -> facts -> index."""
    settings = get_settings()
    with session_scope() as session:
        rep = run_incremental_sync(
            session,
            settings,
            tickers=ticker,
            offline=offline,
            refresh_submissions=not offline,
            stateless=stateless,
        )

    typer.echo(
        f"Sync complete: downloaded={rep.filings_downloaded}, parsed={rep.filings_parsed}, "
        f"facts_loaded={rep.facts_loaded}, indexed={rep.filings_indexed}, "
        f"gaps={len(rep.completeness_gaps)}"
    )
    for g in rep.completeness_gaps:
        typer.echo(f"  [GAP] {g.company_id}: missing={g.missing_accessions}")
    if fail_on_gap and rep.completeness_gaps:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
