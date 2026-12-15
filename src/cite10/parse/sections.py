"""Canonical text cleaning, table marker insertion, and 10-K/10-Q Item splitting."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from cite10.parse.tables import ExtractedTable, extract_table_from_tag

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_PART_RE = re.compile(r"^\s*PART\s+(IV|III|II|I)\b[\.\:\-\—\s]*(.*)$", re.I)
_ITEM_RE = re.compile(r"^\s*ITEM\s+(\d{1,2}[A-Z]?)\b[\.\:\-\—\s]*(.*)$", re.I)
_TOC_PAGE_RE = re.compile(r"(?:\.{2,}|\s{2,})\d{1,3}\s*$")
_TABLE_MARKER_RE = re.compile(r"\[\[TABLE:(T\d{4})\]\]")

_10Q_PART2_ONLY_ITEMS = {"1A", "5", "6"}


@dataclass
class ParsedSection:
    item_code: str
    title: str
    char_start: int
    char_end: int


@dataclass
class ParsedFiling:
    full_text: str
    sections: list[ParsedSection]
    tables: list[ExtractedTable]
    table_offsets: dict[str, int]
    table_sections: dict[str, str]


def _strip_hidden_and_ix_header(soup: BeautifulSoup) -> None:
    """Remove inline XBRL header, scripts, styles, and hidden nodes."""
    for tag in soup.find_all(re.compile(r"^(?:ix:header|script|style|noscript)$", re.I)):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()


_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "tr",
        "br",
        "hr",
        "section",
        "article",
        "blockquote",
        "caption",
    }
)


def _node_to_lines(root: Tag) -> list[str]:
    """Extract canonical text lines breaking only on block HTML elements."""
    chunks: list[str] = []

    def _walk(node: Tag | NavigableString) -> None:
        if isinstance(node, NavigableString):
            chunks.append(str(node))
            return
        if not isinstance(node, Tag):
            return
        is_block = node.name in _BLOCK_TAGS
        if is_block:
            chunks.append("\n")
        for child in node.children:
            _walk(child)
        if is_block:
            chunks.append("\n")

    _walk(root)
    raw_text = "".join(chunks)
    lines: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"[ \t\xa0]+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def html_to_canonical_text_and_tables(
    html: str,
) -> tuple[str, list[ExtractedTable], dict[str, int]]:
    """Convert SEC HTML into canonical plain text with [[TABLE:Txxxx]] markers."""
    soup = BeautifulSoup(html, "lxml")
    _strip_hidden_and_ix_header(soup)

    tables: list[ExtractedTable] = []
    table_idx = 0

    for table_tag in list(soup.find_all("table")):
        # Skip outer wrapper tables that contain nested tables; process leaf tables only
        if table_tag.find("table") is not None:
            continue
        table_idx += 1
        table_id = f"T{table_idx:04d}"
        extracted = extract_table_from_tag(table_tag, table_id)
        if extracted is not None:
            tables.append(extracted)
            marker = soup.new_string(f"\n[[TABLE:{table_id}]]\n")
            table_tag.replace_with(marker)

    body = soup.body or soup
    lines = _node_to_lines(body)
    full_text = "\n".join(lines)

    table_offsets: dict[str, int] = {}
    for m in _TABLE_MARKER_RE.finditer(full_text):
        table_offsets[m.group(1)] = m.start()

    return full_text, tables, table_offsets


@dataclass
class _HeadingHit:
    line_start: int
    part: str | None
    item: str
    title: str
    has_page_num: bool
    in_cluster: bool = False

    @property
    def is_toc_like(self) -> bool:
        return self.has_page_num or self.in_cluster


def _scan_headings(full_text: str, form: str) -> list[_HeadingHit]:
    """Find candidate Part/Item heading offsets in canonical text."""
    hits: list[_HeadingHit] = []
    current_part = "I"
    offset = 0
    lines = full_text.splitlines(keepends=True)

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if m_part := _PART_RE.match(stripped):
            if len(stripped) <= 100:
                current_part = m_part.group(1).upper()
        elif (m_item := _ITEM_RE.match(stripped)) and len(stripped) <= 180:
            item_num = m_item.group(1).upper()
            part = current_part
            if form == "10-Q":
                lowered_title = stripped.lower()
                if item_num in _10Q_PART2_ONLY_ITEMS:
                    part = "II"
                elif "market risk" in lowered_title or "controls and procedures" in lowered_title:
                    part = "I"
                elif (
                    "legal proceedings" in lowered_title
                    or "unregistered sales" in lowered_title
                    or "defaults upon senior" in lowered_title
                    or "mine safety" in lowered_title
                ):
                    part = "II"
            next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            toc_like = bool(
                _TOC_PAGE_RE.search(stripped)
                or re.fullmatch(r"\d{1,3}(?:\s*[-–]\s*\d{1,3})?", next_line)
            )
            hits.append(
                _HeadingHit(
                    line_start=offset,
                    part=part,
                    item=item_num,
                    title=stripped,
                    has_page_num=toc_like,
                )
            )
        offset += len(line)

    # Mark dense TOC clusters (3+ headings within 350 chars of neighbors)
    n = len(hits)
    for i in range(n):
        close_prev = i > 0 and (hits[i].line_start - hits[i - 1].line_start) < 350
        close_next = i + 1 < n and (hits[i + 1].line_start - hits[i].line_start) < 350
        if (
            (close_prev and close_next)
            or (close_prev and i > 1 and (hits[i - 1].line_start - hits[i - 2].line_start) < 350)
            or (
                close_next and i + 2 < n and (hits[i + 2].line_start - hits[i + 1].line_start) < 350
            )
        ):
            hits[i].in_cluster = True

    return hits


def _select_body_headings(hits: list[_HeadingHit], full_text: str, form: str) -> list[_HeadingHit]:
    """Deduplicate TOC occurrences by picking the substantive body heading per Item."""
    if not hits:
        return []

    # Group by canonical item_code
    grouped: dict[str, list[tuple[int, _HeadingHit]]] = {}
    for idx, hit in enumerate(hits):
        code = f"P{1 if hit.part in (None, 'I') else 2}_I{hit.item}" if form == "10-Q" else hit.item
        grouped.setdefault(code, []).append((idx, hit))

    chosen: dict[str, _HeadingHit] = {}
    for code, candidates in grouped.items():
        if len(candidates) == 1:
            idx, only = candidates[0]
            # Only drop isolated single-occurrence TOC entries that carry an explicit page number
            next_start = hits[idx + 1].line_start if idx + 1 < len(hits) else len(full_text)
            if only.has_page_num and (next_start - only.line_start) < 120:
                continue
            chosen[code] = only
            continue

        # Pick the non-TOC occurrence with the largest span to the next heading
        best_hit: _HeadingHit | None = None
        best_span = -(10**9)
        for idx, cand in candidates:
            next_start = hits[idx + 1].line_start if idx + 1 < len(hits) else len(full_text)
            span = next_start - cand.line_start
            penalty = 1_000_000 if cand.is_toc_like else 0
            score = span - penalty
            if score > best_span:
                best_span = score
                best_hit = cand
        if best_hit is not None:
            chosen[code] = best_hit

    ordered = sorted(chosen.values(), key=lambda h: h.line_start)
    return ordered


def _find_body_heading(pattern: str, full_text: str, start_pos: int) -> re.Match[str] | None:
    """Find first body heading match after start_pos, skipping TOC lines with page numbers."""
    for m in re.finditer(pattern, full_text[start_pos:]):
        abs_start = start_pos + m.start()
        after = full_text[abs_start + len(m.group(0)) : abs_start + len(m.group(0)) + 160]
        first_next_line = next((ln.strip() for ln in after.splitlines() if ln.strip()), "")
        # Skip Financial Section TOC lines whose next line is just a page number
        if re.fullmatch(r"\d{1,3}", first_next_line):
            continue
        return m
    return None


def _augment_integrated_annual_report(
    sections: list[ParsedSection], full_text: str
) -> list[ParsedSection]:
    """Handle integrated annual reports (JPM, XOM) where Items 7/8 cross-reference body text."""
    by_code = {s.item_code: s for s in sections}
    item7 = by_code.get("7")
    item8 = by_code.get("8")

    needs_mda = item7 is None or (item7.char_end - item7.char_start) < 2500
    needs_fs = item8 is None or (item8.char_end - item8.char_start) < 2500
    if not (needs_mda or needs_fs):
        return sections

    stub_pos = 0
    if item7 is not None:
        stub_pos = max(stub_pos, item7.char_start)
    if item8 is not None:
        stub_pos = max(stub_pos, item8.char_start)
    search_start = max(stub_pos, int(len(full_text) * 0.03))

    mda_pat = (
        r"(?im)^Management[’']s discussion and analysis"
        r"(?:\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?\s*$"
    )
    fs_pat = (
        r"(?im)^(?:Report of Independent Registered Public Accounting Firm"
        r"|Consolidated statements of income)\s*$"
    )

    mda_match = _find_body_heading(mda_pat, full_text, search_start)
    mda_abs_start = (search_start + mda_match.start()) if mda_match else search_start

    fs_search_start = mda_abs_start + 1000 if mda_match else search_start
    fs_match = _find_body_heading(fs_pat, full_text, fs_search_start)
    fs_abs_start = (fs_search_start + fs_match.start()) if fs_match else len(full_text)

    drop_codes = ({"7"} if needs_mda else set()) | ({"8"} if needs_fs else set())
    updated = [s for s in sections if s.item_code not in drop_codes]

    text_end = len(full_text)
    if needs_mda and mda_match:
        mda_end = fs_abs_start if fs_match else text_end
        if mda_end - mda_abs_start > 5000:
            updated.append(
                ParsedSection(
                    item_code="7",
                    title="Item 7 - Management's Discussion and Analysis (Annual Report)",
                    char_start=mda_abs_start,
                    char_end=mda_end,
                )
            )
    if needs_fs and fs_match:
        # End at Signatures or Glossary if present after financial statements
        tail_match = re.search(
            r"(?im)^(?:SIGNATURES|Glossary of Terms and Acronyms)\s*$",
            full_text[fs_abs_start + 1000 :],
        )
        fs_end = (fs_abs_start + 1000 + tail_match.start()) if tail_match else text_end
        if fs_end - fs_abs_start > 5000:
            updated.append(
                ParsedSection(
                    item_code="8",
                    title="Item 8 - Consolidated Financial Statements (Annual Report)",
                    char_start=fs_abs_start,
                    char_end=fs_end,
                )
            )

    updated.sort(key=lambda s: s.char_start)
    return updated


def _augment_integrated_10q(sections: list[ParsedSection], full_text: str) -> list[ParsedSection]:
    """Handle integrated 10-Q filings (e.g. JPM) where MD&A & Financials precede Item 3."""
    by_code = {s.item_code: s for s in sections}
    i1 = by_code.get("P1_I1")
    i2 = by_code.get("P1_I2")
    i3 = by_code.get("P1_I3")

    needs_fs = i1 is None or (i1.char_end - i1.char_start) < 2500
    needs_mda = i2 is None or (i2.char_end - i2.char_start) < 2500
    if not (needs_fs or needs_mda) or i3 is None or i3.char_start < 15000:
        return sections

    body_limit = i3.char_start
    search_start = int(len(full_text) * 0.01)
    mda_match = _find_body_heading(
        r"(?im)^(?:Consolidated financial highlights(?:\s*\(unaudited\))?|Introduction)\s*$",
        full_text[:body_limit],
        search_start,
    )
    fs_match = _find_body_heading(
        r"(?im)^Consolidated statements of income(?:\s*\(unaudited\))?\s*$",
        full_text[:body_limit],
        search_start,
    )
    if not (mda_match or fs_match):
        return sections

    drop_codes = ({"P1_I1"} if needs_fs else set()) | ({"P1_I2"} if needs_mda else set())
    updated = [s for s in sections if s.item_code not in drop_codes]

    mda_start = (search_start + mda_match.start()) if mda_match else search_start
    fs_start = (search_start + fs_match.start()) if fs_match else body_limit

    if needs_mda and mda_match and fs_start > mda_start + 3000:
        updated.append(
            ParsedSection(
                item_code="P1_I2",
                title="Part I Item 2 - Management's Discussion and Analysis (Integrated 10-Q)",
                char_start=mda_start,
                char_end=fs_start,
            )
        )
    if needs_fs and fs_match and body_limit > fs_start + 3000:
        updated.append(
            ParsedSection(
                item_code="P1_I1",
                title="Part I Item 1 - Financial Statements (Integrated 10-Q)",
                char_start=fs_start,
                char_end=body_limit,
            )
        )

    updated.sort(key=lambda s: s.char_start)
    return updated


def split_sections(full_text: str, form: str) -> list[ParsedSection]:
    """Split canonical filing text into Item sections with character offsets."""
    hits = _scan_headings(full_text, form)
    body_hits = _select_body_headings(hits, full_text, form)

    sections: list[ParsedSection] = []
    for i, hit in enumerate(body_hits):
        if form == "10-Q":
            part_num = 1 if hit.part in (None, "I") else 2
            code = f"P{part_num}_I{hit.item}"
        else:
            code = hit.item
        char_end = body_hits[i + 1].line_start if i + 1 < len(body_hits) else len(full_text)
        sections.append(
            ParsedSection(
                item_code=code,
                title=hit.title[:500],
                char_start=hit.line_start,
                char_end=char_end,
            )
        )

    if form == "10-K":
        sections = _augment_integrated_annual_report(sections, full_text)
    elif form == "10-Q":
        sections = _augment_integrated_10q(sections, full_text)

    if not sections:
        sections.append(
            ParsedSection(
                item_code="FULL",
                title=f"{form} Full Document",
                char_start=0,
                char_end=len(full_text),
            )
        )
    return sections


def parse_filing_html(html: str, form: str) -> ParsedFiling:
    """Parse HTML into canonical text, Item sections, and extracted tables."""
    full_text, tables, table_offsets = html_to_canonical_text_and_tables(html)
    sections = split_sections(full_text, form)

    table_sections: dict[str, str] = {}
    for t in tables:
        offset = table_offsets.get(t.table_id, 0)
        matched_item = sections[0].item_code
        for sec in sections:
            if sec.char_start <= offset < sec.char_end:
                matched_item = sec.item_code
                break
        table_sections[t.table_id] = matched_item

    return ParsedFiling(
        full_text=full_text,
        sections=sections,
        tables=tables,
        table_offsets=table_offsets,
        table_sections=table_sections,
    )
