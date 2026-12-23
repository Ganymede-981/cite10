"""LangGraph corrective QA pipeline: grade -> rewrite/widen -> generate -> verify -> abstain."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from qdrant_client import QdrantClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from cite10.answer.schemas import (
    AnswerResponse,
    Citation,
    Coverage,
    GradeDecision,
    LLMAnswerDraft,
)
from cite10.answer.verify import verify_draft
from cite10.config import Settings, get_settings
from cite10.llm import complete_structured
from cite10.models import Filing
from cite10.query.retrieve import RetrievedChunk
from cite10.query.router import FactRecord, RoutedContext, retrieve_for_plan, route_query
from cite10.tracing import trace_ask_span


class _QAState(TypedDict, total=False):
    question: str
    routed: RoutedContext
    grade_ok: bool
    rewritten_query: str | None
    rewrite_count: int
    widen_count: int
    draft: LLMAnswerDraft | None
    verify_ok: bool
    verify_errors: list[str]
    repair_count: int
    prompt_tokens: int
    completion_tokens: int
    final_response: AnswerResponse


_GENERATOR_SYSTEM = """You are Cite10, a strictly grounded financial filing assistant.
Answer ONLY from the provided SQL XBRL FACTS and FILING CHUNKS.
Rules:
1. Every factual claim in `claims` MUST list exact `chunk_ids` (from [CHUNK:<id>])
   and/or `fact_ids` (from [FACT:<id>]).
2. Include every number mentioned in a claim inside `numbers` (e.g. "$478.8 billion",
   "46.2%"). Never invent or extrapolate figures from memory.
3. State which companies and fiscal periods support your answer.
4. If the provided context lacks enough evidence, set `abstained=true` and explain
   what is missing in `abstention_reason`.
"""

_GRADER_SYSTEM = """Decide if the retrieved SEC filing chunks can answer the user question.
If they cannot, set `sufficient=false` and optionally suggest a sharper `rewritten_query`."""


def _estimate_bpe_tokens(text: str) -> int:
    """Conservative BPE token estimate accounting for pipe/digit-heavy Markdown tables."""
    return max(1, int(max(len(text.split()) * 1.4, len(text) / 3.4) + 0.5))


def _format_context_budgeted(
    facts: list[FactRecord],
    chunks: list[RetrievedChunk],
    *,
    max_context_tokens: int | None = None,
) -> tuple[str, list[RetrievedChunk]]:
    """Format facts + top-ranked chunks within an input token budget."""
    parts: list[str] = []
    if facts:
        parts.append("=== SQL XBRL FACTS ===")
        for f in facts:
            parts.append(
                f"[FACT:{f.fact_id}] {f.company_id} | {f.form} | "
                f"FY{f.fiscal_year} {f.fiscal_period} | "
                f"metric={f.metric} ({f.concept}) | value={f.value:,.4f} {f.unit} | "
                f"period={f.period_start or 'instant'}..{f.period_end} | "
                f"filed={f.filed} | acc={f.accession}"
            )

    used_chunks: list[RetrievedChunk] = []
    if chunks:
        parts.append("=== FILING CHUNKS ===")
        used_tokens = _estimate_bpe_tokens("\n\n".join(parts))
        for ch in chunks:
            entry = (
                f"[CHUNK:{ch.chunk_id}] ({ch.company_id} {ch.form} "
                f"FY{ch.fiscal_year} {ch.fiscal_period} "
                f"Item {ch.section_item})\n{ch.text}"
            )
            entry_tokens = _estimate_bpe_tokens(entry)
            if max_context_tokens is not None and used_tokens + entry_tokens > max_context_tokens:
                if not used_chunks:
                    char_budget = max(800, int((max_context_tokens - used_tokens) * 3.0))
                    trimmed_text = ch.text[:char_budget]
                    entry = (
                        f"[CHUNK:{ch.chunk_id}] ({ch.company_id} {ch.form} "
                        f"FY{ch.fiscal_year} {ch.fiscal_period} "
                        f"Item {ch.section_item})\n{trimmed_text}"
                    )
                    parts.append(entry)
                    used_chunks.append(ch)
                break
            parts.append(entry)
            used_chunks.append(ch)
            used_tokens += entry_tokens

    return "\n\n".join(parts), used_chunks


def _format_context(facts: list[FactRecord], chunks: list[RetrievedChunk]) -> str:
    ctx, _ = _format_context_budgeted(facts, chunks, max_context_tokens=None)
    return ctx


def _build_citations(
    session: Session,
    draft: LLMAnswerDraft,
    chunks: list[RetrievedChunk],
    facts: list[FactRecord],
) -> list[Citation]:
    chunk_map = {c.chunk_id: c for c in chunks}
    fact_map = {f.fact_id: f for f in facts}
    acc_needed = {f.accession for f in facts}
    url_by_acc: dict[str, str] = {}
    if acc_needed:
        for row in session.scalars(select(Filing).where(Filing.accession.in_(acc_needed))).all():
            url_by_acc[row.accession] = row.source_url

    citations: list[Citation] = []
    seen_keys: set[str] = set()

    for claim in draft.claims:
        for cid in claim.chunk_ids:
            if cid in chunk_map and f"chunk:{cid}" not in seen_keys:
                seen_keys.add(f"chunk:{cid}")
                ch = chunk_map[cid]
                citations.append(
                    Citation(
                        citation_id=cid,
                        kind="chunk",
                        chunk_id=cid,
                        company_id=ch.company_id,
                        form=ch.form,
                        fiscal_year=ch.fiscal_year,
                        fiscal_period=ch.fiscal_period,
                        section_item=ch.section_item,
                        accession=ch.accession,
                        source_url=ch.source_url,
                        excerpt=ch.text[:600],
                        char_start=ch.char_start,
                        char_end=ch.char_end,
                    )
                )
        for fid in claim.fact_ids:
            if fid in fact_map and f"fact:{fid}" not in seen_keys:
                seen_keys.add(f"fact:{fid}")
                f = fact_map[fid]
                url = url_by_acc.get(
                    f.accession,
                    f"https://www.sec.gov/Archives/edgar/data/{f.company_id}/{f.accession}",
                )
                scale_note = ""
                if f.unit == "USD" and abs(f.value) >= 1e9:
                    scale_note = f" (${f.value / 1e9:,.2f} billion)"
                elif f.unit == "USD" and abs(f.value) >= 1e6:
                    scale_note = f" (${f.value / 1e6:,.2f} million)"
                citations.append(
                    Citation(
                        citation_id=f"FACT:{fid}",
                        kind="fact",
                        fact_id=fid,
                        company_id=f.company_id,
                        form=f.form,
                        fiscal_year=f.fiscal_year,
                        fiscal_period=f.fiscal_period,
                        section_item="XBRL",
                        accession=f.accession,
                        source_url=url,
                        excerpt=(
                            f"{f.company_id} FY{f.fiscal_year} {f.fiscal_period} ({f.form}): "
                            f"{f.metric} ({f.concept}) = {f.value:,.4f} {f.unit}{scale_note} "
                            f"(period {f.period_start or 'instant'}..{f.period_end}, "
                            f"filed {f.filed})"
                        ),
                    )
                )
    return citations


def _indexed_coverage_summary(session: Session) -> str:
    rows = session.scalars(select(Filing).order_by(Filing.company_id)).all()
    if not rows:
        return "No filings indexed."
    by_co: dict[str, set[str]] = {}
    for r in rows:
        by_co.setdefault(r.company_id, set()).add(f"FY{r.fiscal_year} {r.fiscal_period}")
    parts = [f"{cid} ({len(pers)} periods)" for cid, pers in sorted(by_co.items())]
    return "Indexed coverage: " + ", ".join(parts)


def answer_question(
    session: Session,
    question: str,
    *,
    routed_override: RoutedContext | None = None,
    client: QdrantClient | None = None,
    embedder: Any = None,
    reranker: Any = None,
    settings: Settings | None = None,
    completion_fn: Callable[..., Any] | None = None,
    grade_with_llm: bool = False,
) -> AnswerResponse:
    """Run the full Cite10 LangGraph QA pipeline with corrective retrieval and verification."""
    cfg = settings or get_settings()
    t0 = time.perf_counter()

    routed = routed_override or route_query(
        session,
        question,
        client=client,
        embedder=embedder,
        reranker=reranker,
        settings=cfg,
        completion_fn=completion_fn,
    )

    def node_grade(state: _QAState) -> _QAState:
        rc = state["routed"]
        if rc.out_of_scope_reason:
            return {"grade_ok": False}
        if rc.understood.intent == "numeric_lookup" and rc.facts:
            return {"grade_ok": True}
        if not rc.chunks and not rc.facts:
            return {"grade_ok": False}

        if grade_with_llm and rc.chunks:
            preview = "\n---\n".join(c.text[:400] for c in rc.chunks[:5])
            res = complete_structured(
                prompt=f"Question: {state['question']}\n\nChunks:\n{preview}",
                response_model=GradeDecision,
                system=_GRADER_SYSTEM,
                settings=cfg,
                completion_fn=completion_fn,
            )
            return {
                "grade_ok": res.parsed.sufficient,
                "rewritten_query": res.parsed.rewritten_query,
                "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
            }

        return {"grade_ok": bool(rc.chunks or rc.facts)}

    def node_rewrite(state: _QAState) -> _QAState:
        rc = state["routed"]
        if state.get("rewritten_query"):
            rc.understood.search_query = state["rewritten_query"] or rc.understood.search_query
        else:
            rc.understood.search_query = (
                f"{state['question']} {' '.join(rc.understood.metrics)}".strip()
            )
        rc.chunks = retrieve_for_plan(
            session,
            rc.understood,
            widen_filters=False,
            client=client,
            embedder=embedder,
            reranker=reranker,
            settings=cfg,
        )
        return {"routed": rc, "rewrite_count": state.get("rewrite_count", 0) + 1}

    def node_widen(state: _QAState) -> _QAState:
        rc = state["routed"]
        rc.chunks = retrieve_for_plan(
            session,
            rc.understood,
            widen_filters=True,
            client=client,
            embedder=embedder,
            reranker=reranker,
            settings=cfg,
        )
        return {"routed": rc, "widen_count": state.get("widen_count", 0) + 1}

    def node_generate(state: _QAState) -> _QAState:
        rc = state["routed"]
        repair_note = ""
        if errs := state.get("verify_errors"):
            repair_note = (
                "\n\nPREVIOUS OUTPUT FAILED VERIFICATION:\n- "
                + "\n- ".join(errs)
                + "\nFix all citation IDs and numeric claims, or abstain."
            )
        budget = cfg.llm_max_context_tokens - (
            _estimate_bpe_tokens(repair_note) if repair_note else 0
        )
        ctx, used_chunks = _format_context_budgeted(
            rc.facts,
            rc.chunks,
            max_context_tokens=max(1200, budget),
        )
        rc.chunks = used_chunks
        prompt = f"Question: {state['question']}\n\nContext:\n{ctx}{repair_note}"
        res = complete_structured(
            prompt=prompt,
            response_model=LLMAnswerDraft,
            system=_GENERATOR_SYSTEM,
            settings=cfg,
            completion_fn=completion_fn,
        )
        return {
            "draft": res.parsed,
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
        }

    def node_verify(state: _QAState) -> _QAState:
        rc = state["routed"]
        draft = state["draft"]
        assert draft is not None
        vres = verify_draft(draft, rc.chunks, rc.facts)
        if vres.ok:
            return {"verify_ok": True, "verify_errors": []}
        return {
            "verify_ok": False,
            "verify_errors": vres.errors,
            "repair_count": state.get("repair_count", 0) + 1,
        }

    def node_finalize(state: _QAState) -> _QAState:
        rc = state["routed"]
        draft = state["draft"]
        assert draft is not None
        citations = _build_citations(session, draft, rc.chunks, rc.facts)
        companies = sorted({c.company_id for c in citations} | set(rc.understood.company_ids))
        periods = sorted({f"FY{c.fiscal_year} {c.fiscal_period}" for c in citations})
        cov = Coverage(
            companies=companies,
            periods=periods,
            indexed_summary=_indexed_coverage_summary(session),
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {
            "final_response": AnswerResponse(
                question=state["question"],
                answer=draft.answer,
                claims=draft.claims,
                citations=citations,
                abstained=draft.abstained,
                abstention_reason=draft.abstention_reason,
                coverage=cov,
                intent=rc.understood.intent,
                retrieved_contexts=[c.text for c in rc.chunks],
                latency_ms=elapsed,
                prompt_tokens=state.get("prompt_tokens", 0),
                completion_tokens=state.get("completion_tokens", 0),
            )
        }

    def node_abstain(state: _QAState) -> _QAState:
        rc = state["routed"]
        indexed_msg = _indexed_coverage_summary(session)
        reason = (
            rc.out_of_scope_reason
            or ("; ".join(state.get("verify_errors", [])) if state.get("verify_errors") else None)
            or "Insufficient evidence found in the indexed SEC 10-K/10-Q filings."
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {
            "final_response": AnswerResponse(
                question=state["question"],
                answer=f"Not found in the indexed filings. {reason} ({indexed_msg})",
                claims=[],
                citations=[],
                abstained=True,
                abstention_reason=reason,
                coverage=Coverage(
                    companies=rc.understood.company_ids,
                    periods=[],
                    indexed_summary=indexed_msg,
                ),
                intent=rc.understood.intent,
                retrieved_contexts=[c.text for c in rc.chunks],
                latency_ms=elapsed,
                prompt_tokens=state.get("prompt_tokens", 0),
                completion_tokens=state.get("completion_tokens", 0),
            )
        }

    def route_after_grade(state: _QAState) -> str:
        rc = state["routed"]
        if state.get("grade_ok"):
            return "generate"
        if rc.out_of_scope_reason:
            return "abstain"
        if state.get("rewrite_count", 0) < 1:
            return "rewrite"
        if state.get("widen_count", 0) < 1:
            return "widen"
        return "abstain"

    def route_after_verify(state: _QAState) -> str:
        if state.get("verify_ok"):
            return "finalize"
        if state.get("repair_count", 0) <= 1:
            return "generate"
        return "abstain"

    graph = StateGraph(_QAState)
    graph.add_node("grade", node_grade)
    graph.add_node("rewrite", node_rewrite)
    graph.add_node("widen", node_widen)
    graph.add_node("generate", node_generate)
    graph.add_node("verify", node_verify)
    graph.add_node("finalize", node_finalize)
    graph.add_node("abstain", node_abstain)

    graph.set_entry_point("grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "widen": "widen",
            "abstain": "abstain",
        },
    )
    graph.add_edge("rewrite", "grade")
    graph.add_edge("widen", "grade")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "finalize": "finalize",
            "generate": "generate",
            "abstain": "abstain",
        },
    )
    graph.add_edge("finalize", END)
    graph.add_edge("abstain", END)

    app = graph.compile()
    with trace_ask_span(question, settings=cfg) as span:
        result = app.invoke(
            {
                "question": question,
                "routed": routed,
                "rewrite_count": 0,
                "widen_count": 0,
                "repair_count": 0,
                "prompt_tokens": routed.understood.prompt_tokens,
                "completion_tokens": routed.understood.completion_tokens,
            }
        )
        final_resp: AnswerResponse = result["final_response"]
        if span is not None:
            with contextlib.suppress(Exception):
                span.update(
                    output={
                        "abstained": final_resp.abstained,
                        "intent": final_resp.intent,
                        "citations": [c.citation_id for c in final_resp.citations],
                    },
                    metadata={
                        "companies": final_resp.coverage.companies,
                        "periods": final_resp.coverage.periods,
                        "latency_ms": final_resp.latency_ms,
                    },
                )
        return final_resp
