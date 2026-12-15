"""Optional Langfuse v5 OpenTelemetry tracing helpers (no-op when disabled)."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Generator
from functools import lru_cache
from typing import Any

from cite10.config import Settings, get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _build_langfuse(public_key: str, secret_key: str, host: str) -> Any:
    from langfuse import Langfuse

    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=host,
    )


def get_langfuse(settings: Settings | None = None) -> Any | None:
    """Return configured Langfuse client if enabled and keys are present, else None."""
    cfg = settings or get_settings()
    if not cfg.langfuse_enabled:
        return None
    if not (cfg.langfuse_public_key and cfg.langfuse_secret_key):
        logger.warning("LANGFUSE_ENABLED=true but keys are missing; tracing disabled.")
        return None
    return _build_langfuse(cfg.langfuse_public_key, cfg.langfuse_secret_key, cfg.langfuse_host)


@contextlib.contextmanager
def trace_ask_span(
    question: str,
    *,
    settings: Settings | None = None,
    langfuse_client: Any = None,
) -> Generator[Any, None, None]:
    """Context manager wrapping a single query in a Langfuse trace span if enabled."""
    client = langfuse_client if langfuse_client is not None else get_langfuse(settings)
    if client is None:
        yield None
        return

    try:
        with client.start_as_current_observation(
            name="cite10.ask",
            as_type="chain",
            input={"question": question},
        ) as obs:
            yield obs
    except Exception as exc:
        logger.debug("Langfuse tracing error ignored: %s", exc)
        yield None
    finally:
        with contextlib.suppress(Exception):
            client.flush()
