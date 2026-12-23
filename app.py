"""Hugging Face Gradio Space + FastAPI REST backend entrypoint."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# On Hugging Face Spaces, route mutable caches and replica DBs to writable /tmp storage.
if os.getenv("SPACE_ID"):
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")
    os.environ.setdefault("FASTEMBED_CACHE_PATH", "/tmp/fastembed")
    os.environ.setdefault("CITE10_DATA_DIR", "/tmp/cite10_data")
    for _dir in (
        os.environ["HF_HOME"],
        os.environ["FASTEMBED_CACHE_PATH"],
        os.environ["CITE10_DATA_DIR"],
    ):
        Path(_dir).mkdir(parents=True, exist_ok=True)

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    spaces = None  # type: ignore[assignment]

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from sqlalchemy import select  # noqa: E402

from cite10.answer.generate import answer_question  # noqa: E402
from cite10.api.main import create_app  # noqa: E402
from cite10.config import get_settings  # noqa: E402
from cite10.db import session_scope  # noqa: E402
from cite10.models import Company, Filing  # noqa: E402

DISCLAIMER = (
    "Informational tool over public SEC 10-K/10-Q/XBRL filings only. Not investment advice."
)

SAMPLE_QUESTIONS = [
    "What was Apple's revenue in FY2026?",
    "What drove Apple's Products and Services gross margin performance in FY2026?",
    "Compare NVIDIA and AMD semiconductor demand and risk disclosures",
    "What was Berkshire Hathaway's insurance float in FY2025?",
]


def _ask_handler(question: str) -> tuple[str, str, Any, str, dict[str, dict[str, str]]]:
    cleaned = (question or "").strip()
    if len(cleaned) < 3:
        return (
            "Please enter a question (at least 3 characters).",
            "",
            gr.update(choices=[], value=None),
            "",
            {},
        )

    settings = get_settings()
    with session_scope() as session:
        resp = answer_question(session, cleaned, settings=settings)

    status_banner = (
        f"**Intent:** `{resp.intent}` | "
        f"**Companies:** {', '.join(resp.coverage.companies) or 'None'} | "
        f"**Periods:** {', '.join(resp.coverage.periods) or 'None'} | "
        f"**Latency:** `{round(resp.latency_ms)} ms`"
    )
    answer_md = resp.answer
    if resp.abstained:
        reason = resp.abstention_reason or "Insufficient evidence in indexed filings."
        answer_md = f"> **Abstained:** {reason}\n\n{resp.answer}"

    citation_map: dict[str, dict[str, str]] = {}
    choices: list[str] = []
    for idx, cit in enumerate(resp.citations, start=1):
        label = (
            f"[{idx}] {cit.company_id} · XBRL Fact ({cit.citation_id})"
            if cit.kind == "fact"
            else (
                f"[{idx}] {cit.company_id} · {cit.form} · FY{cit.fiscal_year} "
                f"{cit.fiscal_period} · Item {cit.section_item}"
            )
        )
        choices.append(label)
        citation_map[label] = {
            "meta": (
                f"**{cit.company_id} · {cit.form} · FY{cit.fiscal_year} {cit.fiscal_period} "
                f"· Item {cit.section_item}**\n\n"
                f"Accession: `{cit.accession}` | Citation ID: `{cit.citation_id}`\n\n"
                f"[Open Original Filing on SEC EDGAR]({cit.source_url})"
            ),
            "excerpt": cit.excerpt,
        }

    first_choice = choices[0] if choices else None
    first_detail = (
        f"{citation_map[first_choice]['meta']}\n\n---\n\n{citation_map[first_choice]['excerpt']}"
        if first_choice
        else "No citations attached to this response."
    )
    return (
        answer_md,
        status_banner,
        gr.update(choices=choices, value=first_choice),
        first_detail,
        citation_map,
    )


def _select_citation(choice: str | None, citation_map: dict[str, dict[str, str]]) -> str:
    if not choice or not citation_map or choice not in citation_map:
        return "Select a citation above to inspect the SEC source passage or XBRL fact."
    entry = citation_map[choice]
    return f"{entry['meta']}\n\n---\n\n{entry['excerpt']}"


def _load_coverage_table() -> list[list[Any]]:
    try:
        with session_scope() as session:
            cos = session.scalars(select(Company).order_by(Company.company_id)).all()
            rows: list[list[Any]] = []
            for c in cos:
                filings = session.scalars(
                    select(Filing).where(Filing.company_id == c.company_id)
                ).all()
                indexed_n = sum(1 for f in filings if f.status == "indexed")
                rows.append([c.primary_ticker, c.name, c.sector or "", indexed_n, len(filings)])
            return rows
    except Exception:
        return []


def build_gradio_demo() -> gr.Blocks:
    """Create the interactive Gradio UI mounted alongside FastAPI routes."""
    with gr.Blocks(title="Cite10 — Cited SEC Filing Q&A") as blocks:
        citation_state = gr.State({})
        gr.Markdown(f"# Cite10 — Cited SEC Filing Q&A\n*{DISCLAIMER}*")

        with gr.Tabs():
            with gr.Tab("Research"):
                with gr.Row():
                    question_box = gr.Textbox(
                        label="Ask a question across indexed 10-K, 10-Q, and XBRL filings",
                        placeholder="e.g. What drove Apple's Products and Services gross margin?",
                        scale=5,
                    )
                    ask_btn = gr.Button("Ask", variant="primary", scale=1)

                with gr.Row():
                    for sq in SAMPLE_QUESTIONS:
                        gr.Button(sq, size="sm").click(
                            fn=lambda s=sq: s,
                            inputs=None,
                            outputs=question_box,
                        )

                status_md = gr.Markdown("")
                with gr.Row():
                    with gr.Column(scale=3):
                        answer_out = gr.Markdown(label="Verified Answer")
                    with gr.Column(scale=2):
                        cit_radio = gr.Radio(label="Citations", choices=[], interactive=True)
                        passage_out = gr.Markdown(
                            "Select a citation after asking a question to view the source passage."
                        )

                ask_btn.click(
                    fn=_ask_handler,
                    inputs=[question_box],
                    outputs=[answer_out, status_md, cit_radio, passage_out, citation_state],
                )
                question_box.submit(
                    fn=_ask_handler,
                    inputs=[question_box],
                    outputs=[answer_out, status_md, cit_radio, passage_out, citation_state],
                )
                cit_radio.change(
                    fn=_select_citation,
                    inputs=[cit_radio, citation_state],
                    outputs=[passage_out],
                )

            with gr.Tab("Indexed Coverage & API"):
                gr.Markdown(
                    "### FastAPI Endpoints Active on This Space\n"
                    "- `GET /health` · `GET /companies` · `POST /ask` · "
                    "`GET /passages/{chunk_id}`\n"
                    "- Point your Vercel Stitch UI (`VITE_API_URL`) to this Space URL."
                )
                cov_df = gr.Dataframe(
                    headers=["Ticker", "Company", "Sector", "Indexed", "Total Filings"],
                    value=_load_coverage_table,
                    interactive=False,
                )
                gr.Button("Refresh Coverage").click(
                    fn=_load_coverage_table,
                    inputs=None,
                    outputs=cov_df,
                )

    return blocks


if spaces is not None:

    @spaces.GPU(duration=10)
    def _zerogpu_startup_probe() -> str:
        """Minimal ZeroGPU hook for Space startup when running FastAPI + ONNX CPU."""
        return "ok"


def _init_zerogpu() -> None:
    """Register ZeroGPU workers when running mounted FastAPI on HF ZeroGPU."""
    if spaces is None:
        return
    zero = getattr(spaces, "zero", None)
    cfg = getattr(getattr(spaces, "config", None), "Config", None)
    zero_enabled = bool(getattr(cfg, "zero_gpu", False))
    if not zero_enabled and zero is not None and hasattr(zero, "zerogpu_mode_enabled"):
        zero_enabled = bool(zero.zerogpu_mode_enabled())
    if zero_enabled and zero is not None and hasattr(zero, "startup"):
        zero.startup()


fastapi_app = create_app(include_root=False)
demo = build_gradio_demo()
# Disable Gradio SSR Node proxy when mounted in FastAPI so uvicorn binds port 7860 alone.
app = gr.mount_gradio_app(fastapi_app, demo, path="/", ssr_mode=False)

if __name__ == "__main__":
    _init_zerogpu()
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
