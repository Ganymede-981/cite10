"""Unit tests for Phase 10 Langfuse tracing helpers and incremental daily sync."""

from contextlib import contextmanager
from pathlib import Path

from qdrant_client import QdrantClient

from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.ops.sync import run_incremental_sync
from cite10.tracing import get_langfuse, trace_ask_span


def test_tracing_noop_when_disabled_and_records_when_client_passed() -> None:
    settings = Settings(_env_file=None, langfuse_enabled=False)
    assert get_langfuse(settings) is None
    with trace_ask_span("test question", settings=settings) as span:
        assert span is None

    recorded: list[dict] = []

    class _FakeSpan:
        def update(self, **kwargs) -> None:
            recorded.append(kwargs)

    class _FakeLangfuse:
        @contextmanager
        def start_as_current_observation(self, **kwargs):
            recorded.append(kwargs)
            yield _FakeSpan()

        def flush(self) -> None:
            recorded.append({"flushed": True})

    with trace_ask_span("Apple revenue?", langfuse_client=_FakeLangfuse()) as span:
        span.update(output={"abstained": False})

    assert recorded[0]["name"] == "cite10.ask"
    assert recorded[1]["output"] == {"abstained": False}
    assert recorded[2]["flushed"] is True


def test_incremental_sync_offline_idempotent(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        _env_file=None,
        cite10_data_dir=data_dir,
        cite10_db_url=f"sqlite:///{data_dir / 'sync.db'}",
        qdrant_collection="sync_test",
    )
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)

    with factory() as session:
        rep = run_incremental_sync(
            session,
            settings,
            offline=True,
            client=QdrantClient(":memory:"),
        )
        assert rep.filings_downloaded == 0
        assert rep.completeness_gaps == []
