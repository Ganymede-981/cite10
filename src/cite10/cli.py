"""Typer CLI entrypoint for Cite10."""

import typer

app = typer.Typer(
    name="cite10",
    help="Cited question answering over SEC 10-K, 10-Q, and XBRL filings.",
    no_args_is_help=True,
)


@app.command()
def ingest() -> None:
    """Download filings and XBRL facts for configured companies."""
    typer.echo("ingest: not implemented yet (Phase 1)")
    raise typer.Exit(code=1)


@app.command()
def check() -> None:
    """Check local filing completeness against SEC EDGAR submissions."""
    typer.echo("check: not implemented yet (Phase 1)")
    raise typer.Exit(code=1)


@app.command()
def parse() -> None:
    """Extract DEI cover metadata, Item sections, and tables."""
    typer.echo("parse: not implemented yet (Phase 2)")
    raise typer.Exit(code=1)


@app.command()
def facts() -> None:
    """Load structured XBRL company facts into SQLite."""
    typer.echo("facts: not implemented yet (Phase 3)")
    raise typer.Exit(code=1)


@app.command()
def index() -> None:
    """Chunk parsed filings, compute embeddings, and upsert into Qdrant."""
    typer.echo("index: not implemented yet (Phase 4)")
    raise typer.Exit(code=1)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language question over indexed SEC filings."),
) -> None:
    """Answer a question with verified filing citations."""
    typer.echo(f"ask ({question}): not implemented yet (Phase 7)")
    raise typer.Exit(code=1)


@app.command("eval")
def run_eval(
    retrieval_only: bool = typer.Option(False, "--retrieval-only", help="Run retrieval eval only."),
    with_ragas: bool = typer.Option(False, "--with-ragas", help="Include RAGAS judge metrics."),
) -> None:
    """Evaluate retrieval, numeric accuracy, citations, and RAGAS metrics."""
    typer.echo(
        f"eval (retrieval_only={retrieval_only}, with_ragas={with_ragas}): "
        "not implemented yet (Phase 8)"
    )
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
