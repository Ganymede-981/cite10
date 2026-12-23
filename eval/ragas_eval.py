"""RAGAS evaluation runner measuring Faithfulness and Answer Relevancy."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from tqdm import tqdm

from cite10.config import Settings, get_settings


@dataclass
class RagasSampleInput:
    question_id: str
    question: str
    answer: str
    retrieved_contexts: list[str]
    abstained: bool = False


@dataclass
class RagasEvalSummary:
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    evaluated_count: int = 0
    skipped_abstained: int = 0
    per_question: dict[str, dict[str, float]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _format_retry_wait(msg: str, default_s: float) -> float:
    import re

    if m := re.search(r"try again in\s+(\d+(?:\.\d+)?)s", msg, re.I):
        return min(max(default_s, float(m.group(1)) + 1.5), 60.0)
    return default_s


def build_ragas_judge(settings: Settings | None = None) -> tuple[Any, Any]:
    """Construct LiteLLM judge LLM and local HuggingFace BGE embeddings for RAGAS 0.4+."""
    import instructor
    import litellm
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import LiteLLMStructuredLLM

    litellm.suppress_debug_info = True
    litellm.drop_params = True

    async def _acompletion_with_retry(**kwargs: Any) -> Any:
        delays = (10.0, 20.0, 35.0, 50.0)
        for attempt in range(len(delays) + 1):
            try:
                return await litellm.acompletion(**kwargs)
            except Exception as exc:
                msg = str(exc)
                is_rl = "429" in msg or "ratelimit" in msg.lower() or "rate limit" in msg.lower()
                if not is_rl or attempt >= len(delays):
                    raise
                wait_s = _format_retry_wait(msg, delays[attempt])
                tqdm.write(f"  [rate-limit] waiting {wait_s:.1f}s before RAGAS retry...")
                await asyncio.sleep(wait_s)

    cfg = settings or get_settings()
    model_str = cfg.eval_llm_model
    provider = model_str.split("/", 1)[0] if "/" in model_str else "openai"
    client = instructor.from_litellm(_acompletion_with_retry, mode=instructor.Mode.MD_JSON)
    llm = LiteLLMStructuredLLM(
        client=client,
        model=model_str,
        provider=provider,
        temperature=0.0,
    )
    embeddings = HuggingFaceEmbeddings(
        model=cfg.dense_model,
        normalize_embeddings=True,
    )
    return llm, embeddings


async def _score_async(
    samples: list[RagasSampleInput],
    *,
    llm: Any,
    embeddings: Any,
    show_progress: bool = True,
) -> RagasEvalSummary:
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    faithfulness_metric = Faithfulness(llm=llm)
    relevancy_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)

    active = [s for s in samples if not s.abstained and s.retrieved_contexts]
    summary = RagasEvalSummary(skipped_abstained=len(samples) - len(active))
    f_scores: list[float] = []
    r_scores: list[float] = []

    pbar = tqdm(
        active,
        desc="RAGAS (Faithfulness & Relevancy)",
        unit="sample",
        disable=not show_progress,
    )
    for item in pbar:
        pbar.set_postfix_str(f"{item.question_id} scoring...")
        try:
            f_res = await faithfulness_metric.ascore(
                user_input=item.question,
                response=item.answer,
                retrieved_contexts=item.retrieved_contexts,
            )
            r_res = await relevancy_metric.ascore(
                user_input=item.question,
                response=item.answer,
            )
            f_val = float(f_res.value)
            r_val = float(r_res.value)
            f_scores.append(f_val)
            r_scores.append(r_val)
            summary.evaluated_count += 1
            summary.per_question[item.question_id] = {
                "faithfulness": f_val,
                "answer_relevancy": r_val,
            }
            pbar.set_postfix_str(f"{item.question_id} F={f_val:.2f} R={r_val:.2f}")
        except Exception as exc:
            summary.errors.append(f"{item.question_id}: {exc}")
            pbar.set_postfix_str(f"{item.question_id} ERR")

    if f_scores:
        summary.faithfulness = sum(f_scores) / len(f_scores)
    if r_scores:
        summary.answer_relevancy = sum(r_scores) / len(r_scores)
    return summary


def evaluate_with_ragas(
    samples: list[RagasSampleInput],
    *,
    settings: Settings | None = None,
    llm: Any = None,
    embeddings: Any = None,
    show_progress: bool = True,
) -> RagasEvalSummary:
    """Evaluate Faithfulness and AnswerRelevancy over non-abstained samples."""
    if llm is None or embeddings is None:
        default_llm, default_emb = build_ragas_judge(settings)
        llm = llm or default_llm
        embeddings = embeddings or default_emb

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            _score_async(samples, llm=llm, embeddings=embeddings, show_progress=show_progress)
        )

    # Support running inside an existing event loop
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            lambda: asyncio.run(
                _score_async(samples, llm=llm, embeddings=embeddings, show_progress=show_progress)
            )
        ).result()
