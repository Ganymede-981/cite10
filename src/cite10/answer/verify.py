"""Citation ID and numeric grounding verifier with unit/rounding normalization."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from cite10.answer.schemas import LLMAnswerDraft
from cite10.query.retrieve import RetrievedChunk
from cite10.query.router import FactRecord

_NUM_UNIT_RE = re.compile(
    r"[-+]?\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*"
    r"(trillion|billion|million|thousand|bps|%|percent|T|B|M|K)?\b",
    re.I,
)

_SCALE_MAP = {
    "trillion": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "b": 1e9,
    "million": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}


@dataclass
class VerificationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)


def parse_scaled_numbers(text: str, default_scale: float = 1.0) -> list[float]:
    """Parse numeric magnitudes from text, normalizing trillion/billion/million/thousand."""
    values: list[float] = []
    for m in _NUM_UNIT_RE.finditer(text):
        whole = m.group(1).replace(",", "")
        frac = m.group(2) or ""
        num_str = f"{whole}.{frac}" if frac else whole
        try:
            raw_val = float(num_str)
        except ValueError:
            continue
        unit = (m.group(3) or "").lower()
        if unit in _SCALE_MAP:
            values.append(raw_val * _SCALE_MAP[unit])
        elif unit in {"%", "percent", "bps"}:
            values.append(raw_val)
        else:
            values.append(raw_val)
            if default_scale != 1.0:
                values.append(raw_val * default_scale)
    return values


def _chunk_default_scale(chunk_text: str) -> float:
    low = chunk_text.lower()
    if "in billions" in low:
        return 1e9
    if "in millions" in low:
        return 1e6
    if "in thousands" in low:
        return 1e3
    return 1.0


def _numbers_match(claimed: float, evidence_vals: list[float], rel_tol: float = 0.015) -> bool:
    """Return True if claimed matches any evidence value within rounding/scale tolerance."""
    for ev in evidence_vals:
        if ev == 0.0 and abs(claimed) < 1e-6:
            return True
        if math.isclose(claimed, ev, rel_tol=rel_tol, abs_tol=0.05):
            return True
    return False


def verify_draft(
    draft: LLMAnswerDraft,
    chunks: list[RetrievedChunk],
    facts: list[FactRecord],
) -> VerificationResult:
    """Verify every cited ID exists in retrieved context and claimed numbers match evidence."""
    if draft.abstained:
        return VerificationResult(ok=True)

    chunk_map = {c.chunk_id: c for c in chunks}
    fact_map = {f.fact_id: f for f in facts}
    errors: list[str] = []

    if not draft.claims:
        errors.append("Non-abstained answer must include at least one cited claim.")
        return VerificationResult(ok=False, errors=errors)

    for idx, claim in enumerate(draft.claims):
        if not claim.chunk_ids and not claim.fact_ids:
            errors.append(f"Claim {idx} has no chunk_ids or fact_ids citations.")
            continue

        evidence_vals: list[float] = []
        for cid in claim.chunk_ids:
            if cid not in chunk_map:
                errors.append(f"Claim {idx} cites unknown chunk_id '{cid}' not in retrieved set.")
            else:
                ch_text = chunk_map[cid].text
                evidence_vals.extend(
                    parse_scaled_numbers(ch_text, default_scale=_chunk_default_scale(ch_text))
                )

        for fid in claim.fact_ids:
            if fid not in fact_map:
                errors.append(f"Claim {idx} cites unknown fact_id {fid} not in retrieved facts.")
            else:
                f = fact_map[fid]
                evidence_vals.append(abs(f.value))
                evidence_vals.append(f.value)

        for num_str in claim.numbers:
            parsed_nums = parse_scaled_numbers(str(num_str))
            if not parsed_nums:
                continue
            target = abs(parsed_nums[0])
            if not _numbers_match(target, [abs(v) for v in evidence_vals]):
                errors.append(
                    f"Claim {idx} states number '{num_str}' which does not match cited evidence."
                )

    return VerificationResult(ok=not errors, errors=errors)
