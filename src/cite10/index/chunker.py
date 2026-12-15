"""Section-aware text/table chunker with context headers and boilerplate deduplication."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from cite10.parse.tables import render_table_markdown

_TABLE_MARKER_LINE_RE = re.compile(r"^\[\[TABLE:T\d{4}\]\]$")


@dataclass
class ChunkRecord:
    chunk_id: str
    filing_accession: str
    section_item: str
    chunk_type: str
    ordinal: int
    text: str
    table_json: str | None
    char_start: int
    char_end: int
    token_count: int
    content_hash: str
    is_duplicate: bool = False


def estimate_tokens(text: str) -> int:
    """Fast deterministic token count approximation (~1.33 tokens per whitespace word)."""
    words = len(text.split())
    return max(1, int(words * 1.33 + 0.5))


def normalize_for_hash(body_text: str) -> str:
    """Normalize whitespace and case for exact within-company boilerplate deduplication."""
    return re.sub(r"\s+", " ", body_text).strip().lower()


def compute_content_hash(body_text: str) -> str:
    """SHA-256 of normalized chunk body (excluding filing-specific context header)."""
    return hashlib.sha256(normalize_for_hash(body_text).encode("utf-8")).hexdigest()


def _split_long_paragraph(para: str, max_tokens: int) -> list[str]:
    """Split a single oversized paragraph along sentence boundaries if needed."""
    if estimate_tokens(para) <= max_tokens:
        return [para]
    sentences = re.split(r"(?<=[.!?])\s+", para)
    parts: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for sent in sentences:
        stok = estimate_tokens(sent)
        if cur and cur_tok + stok > max_tokens:
            parts.append(" ".join(cur))
            cur = [sent]
            cur_tok = stok
        else:
            cur.append(sent)
            cur_tok += stok
    if cur:
        parts.append(" ".join(cur))
    return parts


def _chunk_section_text(
    *,
    company_id: str,
    form: str,
    fiscal_year: int,
    fiscal_period: str,
    accession: str,
    section_item: str,
    section_title: str,
    section_text: str,
    section_char_start: int,
    target_tokens: int = 550,
    max_tokens: int = 800,
    overlap_tokens: int = 75,
    start_ordinal: int = 0,
) -> list[ChunkRecord]:
    """Split one section's prose into overlapping 300-800 token chunks with offsets."""
    header = (
        f"[{company_id} | {form} | FY{fiscal_year} {fiscal_period} | "
        f"Item {section_item} - {section_title[:80]}]"
    )
    header_tokens = estimate_tokens(header)
    body_budget = max(200, target_tokens - header_tokens)
    max_body_budget = max(300, max_tokens - header_tokens)

    # Collect non-table paragraphs with their relative offsets in section_text
    paragraphs: list[tuple[str, int, int]] = []
    pos = 0
    for raw_line in section_text.splitlines(keepends=True):
        stripped = raw_line.strip()
        line_start = section_char_start + pos
        line_end = line_start + len(raw_line.rstrip("\r\n"))
        pos += len(raw_line)
        if not stripped or _TABLE_MARKER_LINE_RE.match(stripped):
            continue
        for sub in _split_long_paragraph(stripped, max_body_budget):
            paragraphs.append((sub, line_start, line_end))

    if not paragraphs:
        return []

    chunks: list[ChunkRecord] = []
    ordinal = start_ordinal
    i = 0
    while i < len(paragraphs):
        selected: list[tuple[str, int, int]] = []
        tok_sum = 0
        j = i
        while j < len(paragraphs):
            p_text, p_start, p_end = paragraphs[j]
            p_tok = estimate_tokens(p_text)
            if (
                selected
                and tok_sum + p_tok > body_budget
                and (tok_sum >= 300 or tok_sum + p_tok > max_body_budget)
            ):
                break
            selected.append((p_text, p_start, p_end))
            tok_sum += p_tok
            j += 1

        body = "\n".join(p[0] for p in selected)
        full_chunk_text = f"{header}\n{body}"
        chunks.append(
            ChunkRecord(
                chunk_id=f"{accession}:{section_item}:{ordinal}",
                filing_accession=accession,
                section_item=section_item,
                chunk_type="text",
                ordinal=ordinal,
                text=full_chunk_text,
                table_json=None,
                char_start=selected[0][1],
                char_end=selected[-1][2],
                token_count=estimate_tokens(full_chunk_text),
                content_hash=compute_content_hash(body),
            )
        )
        ordinal += 1
        if j >= len(paragraphs):
            break

        # Walk back ~overlap_tokens (~10-15%) to preserve context continuity
        overlap_sum = 0
        next_i = j
        while next_i > i + 1 and overlap_sum < overlap_tokens:
            next_i -= 1
            overlap_sum += estimate_tokens(paragraphs[next_i][0])
        i = next_i

    return chunks


def _chunk_table(
    *,
    company_id: str,
    form: str,
    fiscal_year: int,
    fiscal_period: str,
    accession: str,
    table: dict,
    max_tokens: int = 800,
    start_ordinal: int = 0,
) -> list[ChunkRecord]:
    """Create 1 chunk per table, splitting oversized tables by row groups with repeated headers."""
    section_item = table.get("section_item", "FULL")
    header = (
        f"[{company_id} | {form} | FY{fiscal_year} {fiscal_period} | "
        f"Item {section_item} | Table {table['table_id']}]"
    )
    headers = table.get("headers") or []
    rows = table.get("rows") or []
    caption = table.get("caption") or ""
    unit = table.get("unit")
    char_offset = int(table.get("char_offset", 0))
    table_meta = json.dumps(
        {
            "table_id": table["table_id"],
            "caption": caption,
            "unit": unit,
            "headers": headers,
            "rows": rows,
        }
    )

    full_md = table.get("markdown") or render_table_markdown(
        headers, rows, caption=caption, unit=unit
    )
    full_text = f"{header}\n{full_md}"
    if estimate_tokens(full_text) <= max_tokens or len(rows) <= 1:
        return [
            ChunkRecord(
                chunk_id=f"{accession}:{section_item}:{start_ordinal}",
                filing_accession=accession,
                section_item=section_item,
                chunk_type="table",
                ordinal=start_ordinal,
                text=full_text,
                table_json=table_meta,
                char_start=char_offset,
                char_end=char_offset,
                token_count=estimate_tokens(full_text),
                content_hash=compute_content_hash(full_md),
            )
        ]

    # Split large tables by row batches while repeating header, caption, and unit note
    chunks: list[ChunkRecord] = []
    ordinal = start_ordinal
    batch: list[list[str]] = []
    for row in rows:
        candidate = render_table_markdown(headers, batch + [row], caption=caption, unit=unit)
        if batch and estimate_tokens(f"{header}\n{candidate}") > max_tokens:
            md_part = render_table_markdown(headers, batch, caption=caption, unit=unit)
            txt_part = f"{header}\n{md_part}"
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{accession}:{section_item}:{ordinal}",
                    filing_accession=accession,
                    section_item=section_item,
                    chunk_type="table",
                    ordinal=ordinal,
                    text=txt_part,
                    table_json=table_meta,
                    char_start=char_offset,
                    char_end=char_offset,
                    token_count=estimate_tokens(txt_part),
                    content_hash=compute_content_hash(md_part),
                )
            )
            ordinal += 1
            batch = [row]
        else:
            batch.append(row)

    if batch:
        md_part = render_table_markdown(headers, batch, caption=caption, unit=unit)
        txt_part = f"{header}\n{md_part}"
        chunks.append(
            ChunkRecord(
                chunk_id=f"{accession}:{section_item}:{ordinal}",
                filing_accession=accession,
                section_item=section_item,
                chunk_type="table",
                ordinal=ordinal,
                text=txt_part,
                table_json=table_meta,
                char_start=char_offset,
                char_end=char_offset,
                token_count=estimate_tokens(txt_part),
                content_hash=compute_content_hash(md_part),
            )
        )

    return chunks


def chunk_parsed_filing(parsed_payload: dict) -> list[ChunkRecord]:
    """Convert one parsed filing JSON payload into text and table ChunkRecords."""
    accession = parsed_payload["accession"]
    company_id = parsed_payload["company_id"]
    form = parsed_payload["form"]
    fiscal_year = int(parsed_payload["fiscal_year"])
    fiscal_period = parsed_payload["fiscal_period"]
    full_text = parsed_payload["full_text"]
    sections = parsed_payload["sections"]
    tables = parsed_payload.get("tables", [])

    tables_by_section: dict[str, list[dict]] = {}
    for tbl in tables:
        sec_item = tbl.get("section_item", "FULL")
        tables_by_section.setdefault(sec_item, []).append(tbl)

    all_chunks: list[ChunkRecord] = []
    for sec in sections:
        item_code = sec["item_code"]
        sec_text = full_text[sec["char_start"] : sec["char_end"]]
        text_chunks = _chunk_section_text(
            company_id=company_id,
            form=form,
            fiscal_year=fiscal_year,
            fiscal_period=fiscal_period,
            accession=accession,
            section_item=item_code,
            section_title=sec["title"],
            section_text=sec_text,
            section_char_start=sec["char_start"],
            start_ordinal=0,
        )
        all_chunks.extend(text_chunks)

        ordinal = len(text_chunks)
        for tbl in tables_by_section.get(item_code, []):
            tbl_chunks = _chunk_table(
                company_id=company_id,
                form=form,
                fiscal_year=fiscal_year,
                fiscal_period=fiscal_period,
                accession=accession,
                table=tbl,
                start_ordinal=ordinal,
            )
            all_chunks.extend(tbl_chunks)
            ordinal += len(tbl_chunks)

    return all_chunks
