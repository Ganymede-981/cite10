"""Pydantic schemas for grounded answers, claims, citations, and coverage."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LLMClaim(BaseModel):
    """Single factual claim emitted by the generator LLM."""

    text: str
    chunk_ids: list[str] = Field(default_factory=list)
    fact_ids: list[int] = Field(default_factory=list)
    numbers: list[str] = Field(default_factory=list)


class LLMAnswerDraft(BaseModel):
    """Structured answer payload validated on every generator LLM call."""

    answer: str
    claims: list[LLMClaim] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None


class GradeDecision(BaseModel):
    """Corrective grading decision over retrieved chunks."""

    sufficient: bool
    reason: str = ""
    rewritten_query: str | None = None


class Citation(BaseModel):
    """Resolved citation pointing back to a filing chunk or XBRL fact."""

    citation_id: str
    kind: str  # "chunk" | "fact"
    chunk_id: str | None = None
    fact_id: int | None = None
    company_id: str
    form: str
    fiscal_year: int
    fiscal_period: str
    section_item: str | None = None
    accession: str
    source_url: str
    excerpt: str = ""
    char_start: int | None = None
    char_end: int | None = None


class Coverage(BaseModel):
    """Explicit scope of companies and periods used to answer."""

    companies: list[str] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=list)
    indexed_summary: str = ""


class AnswerResponse(BaseModel):
    """Final verified API/CLI response."""

    question: str
    answer: str
    claims: list[LLMClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    coverage: Coverage
    intent: str = "narrative"
    retrieved_contexts: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
