"""Self-contained zero-MLX structural PDF packet boundary detector for `fast-ocr`.

Detects multi-document packet transitions (page-number resets, exhibit/attachment
dividers, multi-letter correspondence shifts, appended independent emails or press
releases, distinct written statement mastheads, and PDF vector horizontal dividers)
combined with adjacent-page lexical similarity drops. Runs strictly on CPU with
Python stdlib and NumPy (`< 5 ms/page`, zero MLX imports).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from .preprocess import strip_invisible

_WORD_RE = re.compile(r"[a-z0-9]{3,}")

# Cohesive single-container guards (prevent false alarms inside multi-heading transcripts/reports/QAs).
_SPEAKER_TURN_RE = re.compile(
    r"^\s*(?:The\s+(?:CHAIR|CHAIRMAN|CHAIRWOMAN|ACTING\s+CHAIR|CLERK|PRESIDING\s+OFFICER)|"
    r"(?:Mr\.|Mrs\.|Ms\.|Dr\.|Chairman|Chairwoman|Chair|Vice\s+Chair)"
    r"\s+[A-Z][A-Za-z'\-\. ]{1,28})\.\s",
    re.MULTILINE,
)
_COHESIVE_REPORT_RE = re.compile(
    r"(?:\b(?:CONFERENCE\s+REPORT|ANNUAL\s+CONSOLIDATED\s+REPORT|CALENDAR\s+NO\.)\b|"
    r"REPORT\s+\[\s*To\s+accompany|submitted\s+the\s+following\s+R\s*E\s*P\s*O\s*R\s*T)",
    re.IGNORECASE | re.DOTALL,
)
_QUESTIONNAIRE_RE = re.compile(
    r"\b(?:QUESTIONNAIRE\s+FOR\s+(?:JUDICIAL|NON-JUDICIAL|TECHNICAL)\s+NOMINEES|"
    r"ADVANCE\s+POLICY\s+QUESTIONS)\b",
    re.IGNORECASE,
)
_QFR_DOC_RE = re.compile(
    r"\b(?:QUESTIONS\s+FOR\s+THE\s+RECORD|RESPONSES\s+TO\s+QUESTIONS)\b",
    re.IGNORECASE,
)
_QFR_QA_RE = re.compile(r"^\s*(?:Question|Q\d+|Response:|Answer:)", re.IGNORECASE | re.MULTILINE)

# Page-number extraction rules (top/bottom edges; explicit markers prioritized over bare ints).
_PG_EXPLICIT_RE = re.compile(
    r"^(?:[-\u2013\u2014\s]*)(?:Page\s+(\d{1,3})(?:\s+of\s+\d{1,3})?|-+\s*(\d{1,3})\s*-+|\[(\d{1,3})\])"
    r"(?:[-\u2013\u2014\s]*)$",
    re.IGNORECASE,
)
_PG_BARE_INT_RE = re.compile(r"^(\d{1,3})$")

# Multi-letter correspondence cues.
_LETTER_SAL_RE = re.compile(
    r"^\s*Dear\s+(?:Mr\.|Mrs\.|Ms\.|Dr\.|Chair(?:man|woman)?|Director|Administrator|Commissioner|"
    r"Secretary|President|Governor|Mayor|Members|Colleagues|To\s+Whom|[A-Z][a-zA-Z'\.\- ]{1,50})[:,]\s*$",
    re.MULTILINE,
)
_LETTER_CLOSE_RE = re.compile(
    r"^\s*(?:Sincerely|Respectfully(?:\s+yours)?|Very\s+truly\s+yours|Best\s+regards),?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RUNNING_PAGE_HDR_RE = re.compile(r"The\s+Honorable\s+[A-Z].*?-\s*Page\s+\d+", re.IGNORECASE)
_INLINE_PREFIX_RE = re.compile(
    r"^(?:see|in|at|of|under|pursuant\s+to|according\s+to|attached\s+(?:as|hereto)|"
    r"referenced\s+in|described\s+in|and|or)\b",
    re.IGNORECASE,
)

# Exhibit divider and appended independent masthead cues.
_EXHIBIT_DIVIDER_RE = re.compile(
    r"^\s*(?:Exhibit|Attachment|Enclosure|Tab|Appendix)\s+[A-Z0-9]{1,4}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_EXHIBIT_TOP_HEAD_RE = re.compile(
    r"^\s*(?:EXHIBIT|ATTACHMENT|ENCLOSURE)\s+[A-Z0-9]{1,4}(?:\s*[:\-]\s*.*)?$",
    re.MULTILINE,
)
_EMAIL_FROM_RE = re.compile(r"^\s*From:\s+.*@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.IGNORECASE | re.MULTILINE)
_PRESS_MASTHEAD_RE = re.compile(r"^\s*FOR\s+IMMEDIATE\s+RELEASE\b", re.IGNORECASE | re.MULTILINE)
_NON_AUTHOR_STATEMENT_RE = re.compile(
    r"\bstatement\s+of\s+(?:general\s+performance|purpose|policy|facts|cash\s+flows|"
    r"operations|reasons|management|the\s+case|issues|work|need|financial\s+position)\b",
    re.IGNORECASE,
)
_STMT_MASTHEAD_RE = re.compile(
    r"^\s*(?:Written\s+|Prepared\s+)?(?:Testimony|Statement)\s+of\s+([A-Z][A-Za-z\.\-' ]{3,40})",
    re.MULTILINE,
)


@dataclass(frozen=True)
class PacketBoundaryCandidate:
    """Single structural packet boundary candidate detected at a page transition."""

    page_index: int
    kind: str
    score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": int(self.page_index),
            "kind": str(self.kind),
            "score": round(float(self.score), 4),
            "detail": str(self.detail),
        }


@dataclass(frozen=True)
class PacketBoundaryDecision:
    """Deterministic zero-GPU packet boundary decision and diagnostics for one PDF."""

    is_packet: bool
    score: float
    cohesive_guard: str | None
    candidates: tuple[PacketBoundaryCandidate, ...]
    min_lex_cos: float | None
    max_lex_drop: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_packet": bool(self.is_packet),
            "score": round(float(self.score), 4),
            "cohesive_guard": self.cohesive_guard,
            "candidates": [c.to_dict() for c in self.candidates],
            "boundary_pages": sorted({int(c.page_index) for c in self.candidates}),
            "min_lex_cos": round(float(self.min_lex_cos), 4) if self.min_lex_cos is not None else None,
            "max_lex_drop": round(float(self.max_lex_drop), 4) if self.max_lex_drop is not None else None,
        }


def is_printed_heading_line(line: str, prev_line: str = "") -> bool:
    """Return True if `line` looks like a standalone printed heading rather than an inline citation."""
    s = strip_invisible(line).strip()
    if not s or len(s) > 100:
        return False
    if _INLINE_PREFIX_RE.match(s):
        return False
    if s[0].islower() or s.startswith("("):
        return False
    prev = strip_invisible(prev_line).strip()
    if prev and prev[-1] not in ".!?:;)]" and prev[-1].isalpha():
        return False
    return True


def extract_page_number(page_text: str) -> tuple[int, str] | None:
    """Extract explicit (`Page N`, `- N -`, `[N]`) or edge bare integer page number."""
    cleaned = strip_invisible(page_text or "")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None
    edge_exp = lines[:6] + (lines[-4:] if len(lines) > 6 else [])
    for ln in edge_exp:
        m = _PG_EXPLICIT_RE.match(ln)
        if m:
            val = int(next(g for g in m.groups() if g is not None))
            if 1 <= val <= 500:
                return val, "explicit"
    bare_candidates = [(0, lines[0]), (len(lines) - 1, lines[-1])]
    if len(lines) > 1:
        bare_candidates.append((1, lines[1]))
    for idx_in_lines, ln in bare_candidates:
        m = _PG_BARE_INT_RE.match(ln)
        if m:
            if idx_in_lines >= 2 and all(
                _PG_BARE_INT_RE.match(lines[j]) for j in range(idx_in_lines - 2, idx_in_lines)
            ):
                continue
            val = int(m.group(1))
            if 1 <= val <= 500:
                return val, "bare"
    return None


def detect_cohesive_single_container(pages: Sequence[str]) -> str | None:
    """Identify single cohesive transcripts, reports, or questionnaires that must not trigger packet alerts."""
    if not pages:
        return None
    cleaned = [strip_invisible(p or "") for p in pages]
    head = "\n".join(cleaned[:3])
    full = "\n".join(cleaned)
    turns = _SPEAKER_TURN_RE.findall(full)
    uniq_speakers = {t.strip() for t in turns}
    if len(turns) >= 6 and len(uniq_speakers) >= 2:
        return "transcript"
    if _COHESIVE_REPORT_RE.search(head):
        return "numbered_report"
    if _QUESTIONNAIRE_RE.search(head):
        return "questionnaire"
    if _QFR_DOC_RE.search(head[:1500]) and len(_QFR_QA_RE.findall(full)) >= 3:
        return "qfr"
    return None


def compute_lexical_adjacent_cosines(pages: Sequence[str]) -> list[float]:
    """Compute bag-of-words cosine similarity between each pair of consecutive pages."""
    if len(pages) < 2:
        return []
    toks = [Counter(_WORD_RE.findall(strip_invisible(p or "").lower())) for p in pages]
    sims: list[float] = []
    for i in range(len(toks) - 1):
        a, b = toks[i], toks[i + 1]
        if not a or not b:
            sims.append(0.0)
            continue
        common = set(a) & set(b)
        num = sum(a[w] * b[w] for w in common)
        den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        sims.append(float(num / den) if den > 0.0 else 0.0)
    return sims


def collect_structural_packet_candidates(
    pages: Sequence[str],
    *,
    horizontal_dividers: Sequence[Sequence[Mapping[str, Any]]] | None = None,
) -> list[PacketBoundaryCandidate]:
    """Extract scored page-to-page packet transition candidates from structural cues and PDF dividers."""
    cands: list[PacketBoundaryCandidate] = []
    cleaned_pages = [strip_invisible(p or "") for p in pages]
    if len(cleaned_pages) < 2:
        return cands

    # 1. Page-number reset detection
    nums = [extract_page_number(pg) for pg in cleaned_pages]
    seen_max = 0
    seen_seq = 0
    for i, info in enumerate(nums):
        if info is None:
            continue
        val, kind = info
        if seen_seq >= 2 and (
            (seen_max >= 3 and val == 1)
            or (seen_max >= 4 and val == 2 and i > 0 and nums[i - 1] is None and kind == "explicit")
        ):
            cands.append(PacketBoundaryCandidate(i, "page_reset", 3.0, f"reset_{seen_max}_to_{val}_{kind}"))
            break
        if val == seen_max + 1 or (seen_max == 0 and val >= 1):
            seen_max = val
            seen_seq += 1
        elif seen_max < val <= seen_max + 3:
            seen_max = val
            seen_seq += 1

    # 2. Multi-letter correspondence cues (distinct salutations / signature -> new salutation)
    sal_pages: list[tuple[int, str]] = []
    close_pages: list[int] = []
    for i, pg in enumerate(cleaned_pages):
        body_lines = [ln for ln in pg.splitlines() if not _RUNNING_PAGE_HDR_RE.search(ln)]
        body = "\n".join(body_lines)
        sals = _LETTER_SAL_RE.findall(body)
        if sals:
            sal_pages.append((i, sals[0].strip()))
        if _LETTER_CLOSE_RE.search(body):
            close_pages.append(i)
    distinct_sals = {s.lower() for _, s in sal_pages}
    if len(sal_pages) >= 2 and (len(distinct_sals) >= 2 or sal_pages[-1][0] - sal_pages[0][0] >= 1):
        cands.append(PacketBoundaryCandidate(sal_pages[1][0], "multi_salutation", 3.0, f"sals_{len(sal_pages)}"))
    elif close_pages and sal_pages and any(s_idx > close_pages[0] for s_idx, _ in sal_pages):
        nxt = next(s_idx for s_idx, _ in sal_pages if s_idx > close_pages[0])
        cands.append(
            PacketBoundaryCandidate(nxt, "signature_then_letterhead", 3.0, f"close_{close_pages[0] + 1}_next_{nxt + 1}")
        )

    # 3. Sparse exhibit / attachment / tab divider pages
    for i in range(1, len(cleaned_pages) - 1):
        pg_no_num = "\n".join(
            ln
            for ln in cleaned_pages[i].splitlines()
            if ln.strip() and not _PG_EXPLICIT_RE.match(ln.strip()) and not _PG_BARE_INT_RE.match(ln.strip())
        )
        if len(pg_no_num.strip()) <= 80 and _EXHIBIT_DIVIDER_RE.search(pg_no_num):
            cands.append(PacketBoundaryCandidate(i, "exhibit_divider", 3.0, pg_no_num.strip()[:40]))
            break

    # 4. Appended independent email thread
    if not _EMAIL_FROM_RE.search(cleaned_pages[0]):
        for i in range(1, len(cleaned_pages)):
            if (
                _EMAIL_FROM_RE.search(cleaned_pages[i])
                and re.search(r"^\s*Subject:\s+", cleaned_pages[i], re.IGNORECASE | re.MULTILINE)
                and re.search(r"^\s*(?:To|Date|Sent):\s+", cleaned_pages[i], re.IGNORECASE | re.MULTILINE)
            ):
                cands.append(PacketBoundaryCandidate(i, "appended_email", 3.0, f"email_page_{i + 1}"))
                break

    # 5. Appended press release masthead
    if not _PRESS_MASTHEAD_RE.search(cleaned_pages[0][:600]):
        for i in range(1, len(cleaned_pages)):
            if _PRESS_MASTHEAD_RE.search(cleaned_pages[i][:400]):
                cands.append(PacketBoundaryCandidate(i, "appended_press", 3.0, f"press_page_{i + 1}"))
                break

    # 6. Multiple distinct written/prepared statement mastheads
    stmt_authors: list[tuple[int, str]] = []
    for i, pg in enumerate(cleaned_pages):
        non_empty = [ln.strip() for ln in pg.splitlines() if ln.strip()]
        top_lines = non_empty[:8]
        top = "\n".join(top_lines)
        if "summary of testimony" in top.lower() or "table of contents" in top.lower():
            continue
        for ln_idx, ln in enumerate(top_lines):
            prev_ln = top_lines[ln_idx - 1] if ln_idx > 0 else ""
            if not is_printed_heading_line(ln, prev_ln):
                continue
            m = _STMT_MASTHEAD_RE.search(ln)
            if m and not _NON_AUTHOR_STATEMENT_RE.search(top):
                who = re.sub(r"\s+", " ", m.group(1).strip().lower())
                if not any(who.startswith(prev[:8]) or prev.startswith(who[:8]) for _, prev in stmt_authors):
                    stmt_authors.append((i, who))
                break
    if len(stmt_authors) >= 2:
        cands.append(PacketBoundaryCandidate(stmt_authors[1][0], "multi_statement", 3.0, f"stmt_{stmt_authors[1][0] + 1}"))

    # 7. Borderline printed exhibit top heading
    for i in range(1, len(cleaned_pages)):
        non_empty = [ln.strip() for ln in cleaned_pages[i].splitlines() if ln.strip()]
        for ln_idx, ln in enumerate(non_empty[:4]):
            prev_ln = non_empty[ln_idx - 1] if ln_idx > 0 else ""
            if is_printed_heading_line(ln, prev_ln) and _EXHIBIT_TOP_HEAD_RE.match(ln):
                cands.append(PacketBoundaryCandidate(i, "borderline_exhibit_top", 1.5, ln[:40]))
                break

    # 8. Borderline PDF vector horizontal dividers in top 35% (excluding repeated page-0 header rules)
    if horizontal_dividers:
        p0_ys = [
            float(d["y"])
            for d in (horizontal_dividers[0] or ())
            if isinstance(d, Mapping) and "y" in d and float(d["y"]) < 0.35
        ]
        n_div_pages = min(len(cleaned_pages), len(horizontal_dividers))
        for i in range(1, n_div_pages):
            divs = horizontal_dividers[i] or ()
            for d in divs:
                if not isinstance(d, Mapping) or "y" not in d:
                    continue
                dy = float(d["y"])
                if dy < 0.35 and not any(abs(dy - y0) <= 0.015 for y0 in p0_ys):
                    cands.append(PacketBoundaryCandidate(i, "borderline_pdf_divider", 1.5, f"pdf_div_{i + 1}"))
                    break

    return cands


def detect_pdf_packet_boundaries(
    pages: Sequence[str],
    *,
    horizontal_dividers: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    decision_threshold: float = 3.0,
    lex_sim_boost_threshold: float = 0.10,
) -> PacketBoundaryDecision:
    """Classify whether a PDF page sequence bundles multiple distinct documents (`is_packet`)."""
    guard = detect_cohesive_single_container(pages)
    lex_sims = compute_lexical_adjacent_cosines(pages)
    min_lex = min(lex_sims) if lex_sims else None
    max_lex_drop = (float(np.median(lex_sims)) - min_lex) if (lex_sims and min_lex is not None) else None

    if guard is not None:
        return PacketBoundaryDecision(
            is_packet=False,
            score=0.0,
            cohesive_guard=guard,
            candidates=(),
            min_lex_cos=round(min_lex, 4) if min_lex is not None else None,
            max_lex_drop=round(max_lex_drop, 4) if max_lex_drop is not None else None,
        )

    cands = collect_structural_packet_candidates(pages, horizontal_dividers=horizontal_dividers)
    if not cands:
        return PacketBoundaryDecision(
            is_packet=False,
            score=0.0,
            cohesive_guard=None,
            candidates=(),
            min_lex_cos=round(min_lex, 4) if min_lex is not None else None,
            max_lex_drop=round(max_lex_drop, 4) if max_lex_drop is not None else None,
        )

    by_page_kind: dict[int, dict[str, float]] = {}
    for c in cands:
        kinds = by_page_kind.setdefault(int(c.page_index), {})
        kinds[c.kind] = max(kinds.get(c.kind, 0.0), float(c.score))
    best_struct = max(sum(kinds.values()) for kinds in by_page_kind.values())
    boost = 0.0
    if best_struct < float(decision_threshold):
        if min_lex is not None and min_lex <= float(lex_sim_boost_threshold):
            boost += 1.0
    total_score = best_struct + boost
    return PacketBoundaryDecision(
        is_packet=total_score >= float(decision_threshold),
        score=round(float(total_score), 4),
        cohesive_guard=None,
        candidates=tuple(cands),
        min_lex_cos=round(min_lex, 4) if min_lex is not None else None,
        max_lex_drop=round(max_lex_drop, 4) if max_lex_drop is not None else None,
    )


__all__ = [
    "PacketBoundaryCandidate",
    "PacketBoundaryDecision",
    "collect_structural_packet_candidates",
    "compute_lexical_adjacent_cosines",
    "detect_cohesive_single_container",
    "detect_pdf_packet_boundaries",
    "extract_page_number",
    "is_printed_heading_line",
]
