"""Extract structured tables, units, captions, and Markdown from SEC HTML."""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import Tag

_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin\s+billions\b", re.I), "in billions"),
    (re.compile(r"\bin\s+millions\b", re.I), "in millions"),
    (re.compile(r"\bin\s+thousands\b", re.I), "in thousands"),
    (re.compile(r"\$\s*in\s+millions\b", re.I), "in millions"),
    (re.compile(r"\$\s*in\s+thousands\b", re.I), "in thousands"),
    (re.compile(r"\$\s*in\s+billions\b", re.I), "in billions"),
    (re.compile(r"\bexcept\s+per\s+share\b", re.I), "except per share"),
)


@dataclass
class ExtractedTable:
    table_id: str
    headers: list[list[str]]
    rows: list[list[str]]
    caption: str
    unit: str | None
    context_before: str
    markdown: str


def _clean_cell(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    return cleaned.replace("|", "\\|")


def detect_unit(text: str) -> str | None:
    """Detect common SEC table scale/unit notes."""
    found: list[str] = []
    for pat, label in _UNIT_PATTERNS:
        if pat.search(text) and label not in found:
            found.append(label)
    return ", ".join(found) if found else None


def _is_toc_or_layout_table(rows: list[list[str]], table_tag: Tag) -> bool:
    """Filter out single-column layout tables, empty wrappers, and tiny spacers."""
    non_empty_rows = [r for r in rows if any(cell for cell in r)]
    if len(non_empty_rows) < 2:
        return True
    max_cols = max((len(r) for r in non_empty_rows), default=0)
    if max_cols < 2:
        return True
    # Purely navigational/TOC tables have many internal anchor links
    links = table_tag.find_all("a")
    return len(links) >= max(4, len(non_empty_rows))


def _extract_raw_grid(table_tag: Tag) -> tuple[list[list[str]], list[list[str]]]:
    """Extract header rows and body rows from an HTML <table>."""
    header_rows: list[list[str]] = []
    body_rows: list[list[str]] = []

    thead = table_tag.find("thead")
    thead_tr_ids: set[int] = set()
    if thead:
        for tr in thead.find_all("tr", recursive=False):
            thead_tr_ids.add(id(tr))
            cells = _row_cells(tr)
            if any(cells):
                header_rows.append(cells)

    for tr in table_tag.find_all("tr"):
        if id(tr) in thead_tr_ids:
            continue
        cells = _row_cells(tr)
        if not any(cells):
            continue
        has_th = bool(tr.find("th"))
        if not body_rows and has_th:
            header_rows.append(cells)
        else:
            body_rows.append(cells)

    # Heuristic: if no <thead>/<th> was used, treat first 1-2 short rows before numbers as header
    if not header_rows and body_rows:
        inferred_headers: list[list[str]] = []
        idx = 0
        while idx < min(2, len(body_rows)):
            row = body_rows[idx]
            non_empty = [c for c in row if c]
            has_big_num = any(re.search(r"\d{3,}", c.replace(",", "")) for c in non_empty[1:])
            if non_empty and not has_big_num:
                inferred_headers.append(row)
                idx += 1
            else:
                break
        if inferred_headers and idx < len(body_rows):
            header_rows = inferred_headers
            body_rows = body_rows[idx:]

    return header_rows, body_rows


def _row_cells(tr: Tag) -> list[str]:
    """Expand horizontal colspans lightly and merge adjacent currency symbols cleanly."""
    raw_cells: list[str] = []
    for cell in tr.find_all(["th", "td"], recursive=False):
        txt = _clean_cell(cell.get_text(" ", strip=True))
        colspan_raw = cell.get("colspan", 1)
        try:
            colspan = max(1, min(int(str(colspan_raw)), 8))
        except ValueError:
            colspan = 1
        raw_cells.append(txt)
        for _ in range(colspan - 1):
            raw_cells.append("")

    # Compact completely empty spacer columns common in EDGAR HTML tables
    return raw_cells


def _compact_columns(
    header_rows: list[list[str]], body_rows: list[list[str]]
) -> tuple[list[list[str]], list[list[str]]]:
    """Drop columns that are empty across every header and body row and merge '$' cells."""
    all_rows = header_rows + body_rows
    if not all_rows:
        return header_rows, body_rows
    width = max(len(r) for r in all_rows)
    padded = [r + [""] * (width - len(r)) for r in all_rows]

    keep_cols = [c for c in range(width) if any(row[c] != "" for row in padded)]
    if not keep_cols:
        return [], []

    compacted = [[row[c] for c in keep_cols] for row in padded]
    # Merge standalone "$" or "(" cells with the following numeric cell
    merged_rows: list[list[str]] = []
    for row in compacted:
        out: list[str] = []
        i = 0
        while i < len(row):
            cur = row[i]
            if cur in {"$", "($"} and i + 1 < len(row) and row[i + 1]:
                out.append(f"{cur}{row[i + 1]}")
                i += 2
            elif cur == ")" and out:
                out[-1] = f"{out[-1]})"
                i += 1
            else:
                out.append(cur)
                i += 1
        merged_rows.append(out)

    # Re-pad to uniform width after merges
    new_width = max(len(r) for r in merged_rows)
    uniform = [r + [""] * (new_width - len(r)) for r in merged_rows]
    n_head = len(header_rows)
    return uniform[:n_head], uniform[n_head:]


def render_table_markdown(
    headers: list[list[str]],
    rows: list[list[str]],
    *,
    caption: str = "",
    unit: str | None = None,
) -> str:
    """Render structured table into Markdown with caption and unit note."""
    lines: list[str] = []
    if caption:
        lines.append(f"**Table: {caption}**")
    if unit:
        lines.append(f"*(Units: {unit})*")

    width = max(
        [len(r) for r in headers] + [len(r) for r in rows] + [1],
    )
    if headers:
        combined_header = [
            " / ".join(dict.fromkeys(h[col] for h in headers if col < len(h) and h[col]))
            or f"Col {col + 1}"
            for col in range(width)
        ]
    elif rows:
        combined_header = [f"Col {col + 1}" for col in range(width)]
    else:
        return "\n".join(lines)

    lines.append("| " + " | ".join(combined_header) + " |")
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for row in rows:
        padded = row + [""] * (width - len(row))
        lines.append("| " + " | ".join(padded[:width]) + " |")
    return "\n".join(lines)


def _preceding_context(table_tag: Tag) -> str:
    """Find caption or up to 2 preceding non-empty text blocks before a table."""
    cap = table_tag.find("caption")
    if cap:
        cap_text = _clean_cell(cap.get_text(" ", strip=True))
        if cap_text:
            return cap_text

    snippets: list[str] = []
    cur = table_tag.previous_sibling
    hops = 0
    while cur is not None and hops < 10 and len(snippets) < 2:
        hops += 1
        if isinstance(cur, Tag):
            if cur.name == "table":
                break
            txt = _clean_cell(cur.get_text(" ", strip=True))
            if txt and len(txt) > 3:
                snippets.append(txt)
        cur = cur.previous_sibling
    snippets.reverse()
    return " ".join(snippets)[:400]


def extract_table_from_tag(table_tag: Tag, table_id: str) -> ExtractedTable | None:
    """Convert an HTML <table> tag to an ExtractedTable, or None if layout/TOC noise."""
    header_rows, body_rows = _extract_raw_grid(table_tag)
    if _is_toc_or_layout_table(header_rows + body_rows, table_tag):
        return None
    headers, rows = _compact_columns(header_rows, body_rows)
    if not rows or (headers and len(headers[0]) < 2):
        return None

    context = _preceding_context(table_tag)
    table_text_sample = " ".join(cell for r in (headers + rows[:3]) for cell in r if cell)
    unit = detect_unit(context) or detect_unit(table_text_sample)
    caption = context.split(".")[0][:180] if context else ""
    markdown = render_table_markdown(headers, rows, caption=caption, unit=unit)

    return ExtractedTable(
        table_id=table_id,
        headers=headers,
        rows=rows,
        caption=caption,
        unit=unit,
        context_before=context,
        markdown=markdown,
    )
