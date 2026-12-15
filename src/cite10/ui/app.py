"""Streamlit UI displaying grounded answers, coverage, citations, and source passages."""

from __future__ import annotations

import os

import requests
import streamlit as st
from sqlalchemy import select

from cite10.answer.generate import answer_question
from cite10.answer.schemas import AnswerResponse
from cite10.config import get_settings
from cite10.db import session_scope
from cite10.models import Company, Filing

st.set_page_config(
    page_title="Cite10 — Cited SEC Filing Q&A",
    page_icon="📄",
    layout="wide",
)

DISCLAIMER = (
    "Informational tool over public SEC 10-K/10-Q/XBRL filings only. Not investment advice."
)

SAMPLE_QUESTIONS = [
    "What was Apple's revenue in FY2026?",
    "What drove Apple's Products and Services gross margin performance in FY2026?",
    "How did Apple's gross margin commentary change over the last 4 quarters?",
    "What was Amazon's AWS revenue in FY2025?",
]


def _load_coverage_rows() -> list[dict]:
    with session_scope() as session:
        cos = session.scalars(select(Company).order_by(Company.company_id)).all()
        rows: list[dict] = []
        for c in cos:
            filings = session.scalars(select(Filing).where(Filing.company_id == c.company_id)).all()
            rows.append(
                {
                    "ticker": c.primary_ticker,
                    "name": c.name,
                    "filings": len(filings),
                    "indexed": sum(1 for f in filings if f.status == "indexed"),
                }
            )
        return rows


def _run_query(question: str) -> AnswerResponse:
    api_url = os.getenv("CITE10_API_URL", "").strip()
    if api_url:
        resp = requests.post(f"{api_url.rstrip('/')}/ask", json={"question": question}, timeout=90)
        if not resp.ok:
            raise RuntimeError(resp.json().get("detail", resp.text))
        return AnswerResponse.model_validate(resp.json())

    settings = get_settings()
    with session_scope() as session:
        return answer_question(session, question, settings=settings)


def main() -> None:
    settings = get_settings()
    st.title("Cite10 — Cited SEC Filing Q&A")
    st.caption(DISCLAIMER)

    with st.sidebar:
        st.header("Indexed Coverage")
        for row in _load_coverage_rows():
            badge = "✅" if row["indexed"] > 0 else "⏳"
            st.text(f"{badge} {row['ticker']:5s} {row['indexed']}/{row['filings']} indexed")

        st.divider()
        st.subheader("Runtime Config")
        st.text(f"LLM: {settings.llm_model}")
        st.text(f"Reranker: {settings.reranker_backend}")

    col_q, col_btn = st.columns([5, 1])
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = SAMPLE_QUESTIONS[1]

    with st.expander("Sample Questions", expanded=False):
        for sq in SAMPLE_QUESTIONS:
            if st.button(sq, key=f"sample_{sq}"):
                st.session_state["question_input"] = sq

    question = col_q.text_input(
        "Ask a question about SEC 10-K / 10-Q filings:", key="question_input"
    )
    ask_clicked = col_btn.button("Ask", type="primary", use_container_width=True)

    if ask_clicked and question.strip():
        with st.spinner("Analyzing filings and verifying citations..."):
            try:
                st.session_state["last_response"] = _run_query(question.strip())
                st.session_state["selected_citation_idx"] = 0
            except Exception as exc:
                st.error(f"Could not answer query: {exc}")

    resp: AnswerResponse | None = st.session_state.get("last_response")
    if resp is None:
        return

    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        if resp.abstained:
            st.warning(f"Abstained: {resp.abstention_reason or 'Insufficient evidence'}")
        st.subheader("Answer")
        st.write(resp.answer)

        cov_companies = ", ".join(resp.coverage.companies) or "None"
        cov_periods = ", ".join(resp.coverage.periods) or "None"
        st.info(
            f"**Intent:** `{resp.intent}` | **Companies:** {cov_companies} | "
            f"**Periods:** {cov_periods} | **Latency:** {resp.latency_ms:.0f} ms"
        )

        if resp.citations:
            st.subheader("Citations")
            for idx, cit in enumerate(resp.citations):
                label = (
                    f"[{idx + 1}] {cit.company_id} {cit.form} FY{cit.fiscal_year} "
                    f"{cit.fiscal_period} · Item {cit.section_item} ({cit.citation_id})"
                )
                if st.button(label, key=f"cit_btn_{idx}", use_container_width=True):
                    st.session_state["selected_citation_idx"] = idx

    with right_col:
        st.subheader("Source Passage Viewer")
        if not resp.citations:
            st.info("No filing citations attached to this response.")
        else:
            sel_idx = int(st.session_state.get("selected_citation_idx", 0))
            sel_idx = max(0, min(sel_idx, len(resp.citations) - 1))
            cit = resp.citations[sel_idx]
            st.markdown(
                f"**{cit.company_id} · {cit.form} · FY{cit.fiscal_year} {cit.fiscal_period} "
                f"· Item {cit.section_item}**"
            )
            st.caption(f"Accession: `{cit.accession}` | Citation ID: `{cit.citation_id}`")
            if cit.char_start is not None:
                st.caption(f"Character offsets: `{cit.char_start}` – `{cit.char_end}`")
            st.markdown(f"[Open Original Filing on SEC EDGAR]({cit.source_url})")
            st.text_area("Passage Excerpt", value=cit.excerpt, height=340, disabled=True)


if __name__ == "__main__":
    main()
