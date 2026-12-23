"""Thin LiteLLM wrapper with Qwen <think>-tag stripping and Pydantic schema validation."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from cite10.config import Settings, get_settings

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)
_RETRY_IN_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)s", re.I)


@dataclass
class LLMResult[T: BaseModel]:
    parsed: T
    raw_text: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


def strip_reasoning_and_fences(text: str) -> str:
    """Remove Qwen <think>...</think> blocks and markdown code fences before JSON parsing."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if m := _CODE_FENCE_RE.search(cleaned):
        cleaned = m.group(1).strip()
    # Extract outermost JSON object if extra prose surrounds it
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace : last_brace + 1]
    return cleaned


def _default_completion(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None = 800,
    fallback_model: str | None = None,
) -> Any:
    import litellm

    litellm.suppress_debug_info = True
    litellm.drop_params = True

    delays = (2.0, 6.0, 15.0)
    active_model = model
    for attempt in range(len(delays) + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": active_model,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            return litellm.completion(**kwargs)
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if (
                "exceed the enforced limit" in low
                or "request too large" in low
                or "reduce your message size" in low
            ):
                raise
            is_transient = (
                "429" in msg
                or "503" in msg
                or "ratelimit" in low
                or "rate limit" in low
                or "unavailable" in low
                or "high demand" in low
            )
            if not is_transient or attempt >= len(delays):
                raise
            if fallback_model and active_model != fallback_model:
                # Immediately fail over on 503/429 instead of burning multiple backoff sleeps
                active_model = fallback_model
                continue
            wait_s = delays[attempt]
            if m := _RETRY_IN_RE.search(msg):
                wait_s = max(wait_s, float(m.group(1)) + 1.0)
            clamped = min(wait_s, 30.0)
            time.sleep(clamped)


def complete_structured[T: BaseModel](
    prompt: str,
    response_model: type[T],
    *,
    system: str | None = None,
    model: str | None = None,
    max_retries: int | None = None,
    settings: Settings | None = None,
    completion_fn: Callable[..., Any] | None = None,
) -> LLMResult[T]:
    """Call LLM via LiteLLM and validate output against response_model, retrying on schema error."""
    cfg = settings or get_settings()
    target_model = model or cfg.llm_model
    retries = cfg.llm_max_retries if max_retries is None else max_retries
    call_fn = completion_fn or _default_completion

    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    sys_msg = ((system.strip() + "\n\n") if system else "") + (
        "Respond ONLY with valid JSON matching this JSON Schema (no extra commentary):\n"
        f"{schema_json}"
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]

    t0 = time.perf_counter()
    total_prompt_tok = 0
    total_comp_tok = 0
    last_err: Exception | None = None
    last_raw = ""

    for attempt in range(retries + 1):
        call_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": cfg.llm_temperature,
        }
        if completion_fn is None:
            if cfg.llm_max_tokens is not None:
                call_kwargs["max_tokens"] = cfg.llm_max_tokens
            if cfg.llm_fallback_model and cfg.llm_fallback_model != target_model:
                call_kwargs["fallback_model"] = cfg.llm_fallback_model
        resp = call_fn(**call_kwargs)
        raw = str(resp.choices[0].message.content or "")
        last_raw = raw
        usage = getattr(resp, "usage", None)
        if usage is not None:
            total_prompt_tok += int(getattr(usage, "prompt_tokens", 0) or 0)
            total_comp_tok += int(getattr(usage, "completion_tokens", 0) or 0)

        cleaned = strip_reasoning_and_fences(raw)
        try:
            parsed = response_model.model_validate_json(cleaned)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResult(
                parsed=parsed,
                raw_text=raw,
                model=target_model,
                latency_ms=elapsed_ms,
                prompt_tokens=total_prompt_tok,
                completion_tokens=total_comp_tok,
            )
        except ValidationError as exc:
            last_err = exc
            if attempt >= retries:
                break
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your JSON failed schema validation:\n{exc}\n"
                        "Fix the JSON and return ONLY valid JSON matching the schema."
                    ),
                }
            )

    raise ValueError(
        f"LLM structured output validation failed after {retries + 1} attempts: {last_err}\n"
        f"Last raw output: {last_raw[:400]}"
    )
