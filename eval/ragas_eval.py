"""RAGAS evaluation runner measuring Faithfulness and Answer Relevancy."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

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


def build_ragas_judge(settings: Settings | None = None) -> tuple[Any, Any]:
    """Construct LiteLLM judge LLM and local HuggingFace BGE embeddings for RAGAS 0.4+."""
    import instructor
    import litellm
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import LiteLLMStructuredLLM

    cfg = settings or get_settings()
    model_str = cfg.eval_llm_model
    provider = model_str.split("/", 1)[0] if "/" in model_str else "openai"
    client = instructor.from_litellm(litellm.acompletion)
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
) -> RagasEvalSummary:
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    faithfulness_metric = Faithfulness(llm=llm)
    relevancy_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)

    summary = RagasEvalSummary()
    f_scores: list[float] = []
    r_scores: list[float] = []

    for item in samples:
        if item.abstained or not item.retrieved_contexts:
            summary.skipped_abstained += 1
            continue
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
        except Exception as exc:
            summary.errors.append(f"{item.question_id}: {exc}")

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
) -> RagasEvalSummary:
    """Evaluate Faithfulness and AnswerRelevancy over non-abstained samples."""
    if llm is None or embeddings is None:
        default_llm, default_emb = build_ragas_judge(settings)
        llm = llm or default_llm
        embeddings = embeddings or default_emb

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_score_async(samples, llm=llm, embeddings=embeddings))

    # Support running inside an existing event loop
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            lambda: asyncio.run(_score_async(samples, llm=llm, embeddings=embeddings))
        ).result()
