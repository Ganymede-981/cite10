"""Smoke tests for Phase 0 configuration, CLI, and database schema."""

from pathlib import Path

from sqlalchemy import inspect
from typer.testing import CliRunner

import cite10.models  # noqa: F401
from cite10.cli import app
from cite10.config import Settings
from cite10.db import Base, create_db_engine


def test_cli_help_lists_all_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("ingest", "check", "parse", "facts", "index", "ask", "eval"):
        assert cmd in result.stdout


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.raw_dir == Path("data/raw")
    assert settings.xbrl_dir == Path("data/xbrl")
    assert settings.parsed_dir == Path("data/parsed")


def test_schema_creates_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    table_names = set(inspect(engine).get_table_names())
    assert {
        "company",
        "company_cik",
        "company_alias",
        "filing",
        "section",
        "chunk",
        "fact",
    }.issubset(table_names)
