"""SQLAlchemy engine and session management (SQLite, Turso/libSQL, or PostgreSQL)."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from cite10.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all Cite10 ORM models."""


class _LibSQLConnProxy:
    """Thin DBAPI proxy adding no-op create_function expected by SQLAlchemy's sqlite dialect."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def create_function(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _is_libsql_url(url: str) -> bool:
    return url.startswith(("libsql://", "sqlite+libsql://"))


def _clean_libsql_url(url: str) -> str:
    if url.startswith("sqlite+libsql://"):
        return "libsql://" + url.removeprefix("sqlite+libsql://").split("?", 1)[0].rstrip("/")
    return url.split("?", 1)[0].rstrip("/")


def _attach_sqlite_fk_pragma(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def create_db_engine(
    db_url: str | None = None,
    *,
    auth_token: str | None = None,
    sync_url: str | None = None,
) -> Engine:
    """Create a SQLAlchemy engine for local SQLite, Turso libSQL, or PostgreSQL."""
    settings = get_settings()
    url = db_url or settings.cite10_db_url
    token = auth_token if auth_token is not None else (settings.turso_auth_token or "")
    remote_sync_url = sync_url if sync_url is not None else settings.turso_database_url

    # When TURSO_DATABASE_URL is configured alongside default DB path, use a local
    # embedded replica file synced with Turso for fast reads and durable cloud writes.
    if db_url is None and remote_sync_url and url == "sqlite:///data/cite10.db":
        replica_path = settings.cite10_data_dir / "turso_replica.db"
        replica_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{replica_path.as_posix()}"

    if _is_libsql_url(url):
        import libsql

        target = _clean_libsql_url(url)

        def _connect_remote() -> _LibSQLConnProxy:
            return _LibSQLConnProxy(
                libsql.connect(target, auth_token=token, _check_same_thread=False)
            )

        engine = create_engine("sqlite://", creator=_connect_remote, future=True)
        _attach_sqlite_fk_pragma(engine)
        return engine

    if (
        url.startswith("sqlite:///")
        and remote_sync_url
        and (db_url is None or sync_url is not None)
    ):
        import libsql

        db_path = Path(url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)

        def _connect_replica() -> _LibSQLConnProxy:
            conn = libsql.connect(
                str(db_path),
                sync_url=remote_sync_url,
                auth_token=token,
                _check_same_thread=False,
            )
            conn.sync()
            return _LibSQLConnProxy(conn)

        engine = create_engine("sqlite://", creator=_connect_replica, future=True)
        _attach_sqlite_fk_pragma(engine)
        return engine

    if url.startswith("sqlite:///"):
        db_path = Path(url.removeprefix("sqlite:///"))
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(url, future=True)
    if url.startswith("sqlite"):
        _attach_sqlite_fk_pragma(engine)
    return engine


@lru_cache(maxsize=4)
def _cached_default_engine(
    db_url: str,
    turso_url: str | None,
    turso_token: str | None,
) -> Engine:
    return create_db_engine(db_url=db_url, auth_token=turso_token, sync_url=turso_url)


def get_default_engine() -> Engine:
    """Return cached default SQLAlchemy engine for configured settings."""
    cfg = get_settings()
    target_url = cfg.cite10_db_url
    if cfg.turso_database_url and target_url == "sqlite:///data/cite10.db":
        replica_path = cfg.cite10_data_dir / "turso_replica.db"
        target_url = f"sqlite:///{replica_path.as_posix()}"
    return _cached_default_engine(target_url, cfg.turso_database_url, cfg.turso_auth_token)


def sync_turso_replica(engine: Engine | None = None) -> None:
    """Pull/flush embedded Turso replica state if the underlying connection supports sync()."""
    target = engine or get_default_engine()
    raw = target.raw_connection()
    try:
        conn = getattr(raw, "driver_connection", None) or getattr(raw, "connection", None)
        if conn is not None and hasattr(conn, "sync"):
            conn.sync()
    finally:
        raw.close()


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Return a configured sessionmaker bound to the target engine."""
    target_engine = engine or get_default_engine()
    return sessionmaker(bind=target_engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope(engine: Engine | None = None) -> Generator[Session, None, None]:
    """Transactional session context manager."""
    factory = get_session_factory(engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
