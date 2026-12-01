"""Zero-GPU page-to-page multi-document packet boundary detector.

Combines structural page transitions (page-number resets, bidirectional
disclosure-form and testimony/biography transitions, multi-letter correspondence
bundles, sparse exhibit dividers, appended reports/emails, printed-heading vs
inline-reference checks, two-column layout reading order, and optional PyMuPDF
vector horizontal dividers) with adjacent-passage embedding and lexical
similarity drops. Runs strictly on CPU with NumPy and Python stdlib.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_INVIS_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\ufeff\u00ad]")
_WIN_SPLIT_RE = re.compile(
    r"\n*\[\.\.\.\s*(?:p3 rescue|page\s+\d+\s+tail)\s*\.\.\.\]\n*",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")

# Cohesive single-container guards (prevent false alarms inside multi-heading transcripts/reports/QAs).
_TRANSCRIPT_MASTHEAD_RE = re.compile(
    r"\b(?:S\.\s*HRG\.|H\.\s*HRG\.|HEARING\s+BEFORE\s+THE|MARKUP\s+BEFORE\s+THE|"
    r"U\.S\.\s+GOVERNMENT\s+(?:PRINTING|PUBLISHING)\s+OFFICE|[A-Z]+\s+MEETING\s+TRANSCRIPT)\b",
    re.IGNORECASE,
)
_SPEAKER_TURN_RE = re.compile(
    r"^\s*(?:The\s+(?:CHAIR|CHAIRMAN|CHAIRWOMAN|ACTING\s+CHAIR|CLERK|PRESIDING\s+OFFICER)|"
    r"(?:Mr\.|Mrs\.|Ms\.|Dr\.|Senator|Representative|Chairman|Chairwoman|Chair|Vice\s+Chair)"
    r"\s+[A-Z][A-Za-z'\-\. ]{1,28})\.\s",
    re.MULTILINE,
)
_COHESIVE_REPORT_RE = re.compile(
    r"(?:\b(?:[HS]\.\s*REPT\.|CONFERENCE\s+REPORT|UNION\s+CALENDAR|CALENDAR\s+NO\.)\b|"
    r"REPORT\s+\[\s*To\s+accompany|submitted\s+the\s+following\s+R\s*E\s*P\s*O\s*R\s*T|"
    r"Committed\s+to\s+the\s+[A-Za-z]+\s+of\s+the\s+Whole\s+House)",
    re.IGNORECASE | re.DOTALL,
)
_QUESTIONNAIRE_RE = re.compile(
    r"\b(?:QUESTIONNAIRE\s+FOR\s+(?:JUDICIAL|NON-JUDICIAL)\s+NOMINEES|ADVANCE\s+POLICY\s+QUESTIONS)\b",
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

# Disclosure form / Rule XI transition rules.
_TTF_RE = re.compile(
    r"\btruth\s+in\s+testimony\b|\bclause\s+2\s*\(\s*g\s*\)\s*\(\s*5\s*\)\s+of\s+rule\s+xi\b",
    re.IGNORECASE,
)
_TTF_SUPPORT_RE = re.compile(
    r"\b(?:disclosure\s+form|federal\s+grant|foreign\s+government|rule\s+xi)\b",
    re.IGNORECASE,
)
_TTF_P1_FORM_RE = re.compile(
    r"\bfederal\s+grants\s+or\s+contracts\b.*?\brelevant\s+to\s+the\s+subject\s+matter\b",
    re.IGNORECASE | re.DOTALL,
)

# Testimony and biography cues.
_NON_WITNESS_STATEMENT_RE = re.compile(
    r"\bstatement\s+of\s+(?:general\s+performance|purpose|policy|facts|cash\s+flows|"
    r"operations|reasons|management|the\s+case|issues|work|need)\b",
    re.IGNORECASE,
)
_TESTIMONY_HEAD_RE = re.compile(
    r"^\s*(?:written\s+)?(?:testimony|prepared\s+statement|written\s+statement|statement)\s+of\s+[A-Z]|"
    r"\bthank\s+you\s+for\s+(?:the\s+opportunity\s+to\s+(?:testify|appear)|inviting\s+me\s+to\s+(?:testify|appear))\b|"
    r"\bconcludes\s+my\s+(?:prepared\s+|written\s+)?(?:testimony|statement)\b",
    re.IGNORECASE | re.MULTILINE,
)
_SALUTATION_RE = re.compile(
    r"\b(?:chairman|chairwoman|chair|ranking\s+member)\b[^.\n]{0,60}(?:,|and\s+(?:distinguished\s+)?members)",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(
    r"\b(?:I\s+(?:am|have|would|urge|appreciate|welcome)|"
    r"my\s+(?:testimony|statement|colleagues|name\s+is)|we\s+(?:have|urge|recommend))\b"
)

_BIO_HEAD_RE = re.compile(
    r"^\s*(?:biography|biographical\s+(?:sketch|information)|curriculum\s+vitae|r[\u00e9e]sum[\u00e9e]|"
    r"speaker\s+bio(?:graphy)?|about\s+the\s+witness)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_BIO_CAREER_RE = re.compile(
    r"(?:"
    r"\b(?:currently\s+serves\s+as|was\s+sworn\s+in\s+as|was\s+elected\s+to|previously\s+served\s+as|"
    r"most\s+recently\s+served\s+as|began\s+(?:his|her)\s+career|culminated\s+(?:his|her)\s+.*?career|"
    r"had\s+a\s+\d+-year\s+career|confirmed\s+the\s+nomination\s+of|long\s+and\s+distinguished\s+career|"
    r"graduated\s+(?:from|with)|earned\s+(?:a|his|her)\s+(?:B\.A\.|B\.S\.|M\.A\.|M\.S\.|M\.B\.A\.|J\.D\.|"
    r"Ph\.D\.|LL\.M\.|M\.D\.|bachelor|master|law\s+degree|doctorate)|"
    r"Professional\s+Affiliations|Flight\s+Information|Current\s+as\s+of)"
    r"|(?:B\.A\.|B\.S\.|M\.A\.|M\.S\.|M\.B\.A\.|J\.D\.|Ph\.D\.|LL\.M\.|M\.D\.)\s+in\b"
    r")",
    re.IGNORECASE,
)
_BIO_DEGREE_RE = re.compile(
    r"\b(?:B\.A\.|B\.S\.|M\.A\.|M\.S\.|M\.B\.A\.|J\.D\.|Ph\.D\.|LL\.M\.|M\.D\.|"
    r"magna\s+cum\s+laude|summa\s+cum\s+laude|Phi\s+Beta\s+Kappa)(?=\W|$)"
)
_BIO_3P_RE = re.compile(
    r"\b(?:Mr\.|Ms\.|Mrs\.|Dr\.|Gen\.|General|Admiral)\s+[A-Z][a-z]+(?:,|\s)+"
    r"(?:who\s+|is\b|was\b|has\b|serves\b|earned\b|graduated\b|received\b|joined\b|oversees\b|holds\b)|"
    r"\b(?:He|She)\s+(?:has|is|was|earned|graduated|received|serves|joined|holds)\b"
)
_BIO_NOT_LIST_RE = re.compile(
    r"\b(?:witness\s+list|panel\s+(?:i|ii|1|2)|summary\s+of\s+testimony|table\s+of\s+contents)\b",
    re.IGNORECASE,
)

# Multi-letter correspondence cues.
_LETTER_SAL_RE = re.compile(
    r"^\s*Dear\s+(?:Mr\.|Mrs\.|Ms\.|Dr\.|Chairman|Chairwoman|Chair|Ranking\s+Member|"
    r"Senator|Representative|Members|Secretary|Director|Administrator|Commissioner|"
    r"President|Governor|Mayor|Colleagues|To\s+Whom|[A-Z][a-zA-Z'\.\- ]{1,50})[:,]\s*$",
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
    r"^\s*(?:Exhibit|Attachment|Enclosure|Tab)\s+[A-Z0-9]{1,4}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_EXHIBIT_TOP_HEAD_RE = re.compile(
    r"^\s*(?:EXHIBIT|ATTACHMENT|ENCLOSURE)\s+[A-Z0-9]{1,4}(?:\s*[:\-]\s*.*)?$",
    re.MULTILINE,
)
_GAO_HIGHLIGHTS_RE = re.compile(r"\b(?:What\s+GAO\s+Found|Highlights\s+of\s+GAO-\d+)\b", re.IGNORECASE)
_GAO_PRINTED_MASTHEAD_RE = re.compile(
    r"^\s*(?:United\s+States\s+Government\s+Accountability\s+Office|"
    r"Highlights\s+of\s+GAO-\d+-\d+[A-Z]?|GAO-\d{2}-\d+[A-Z]?\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
_EMAIL_FROM_RE = re.compile(r"^\s*From:\s+.*@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.IGNORECASE | re.MULTILINE)
_BUDGET_MASTHEAD_RE = re.compile(r"\bBUDGET\s+OFFICE\s+COST\s+ESTIMATE\b", re.IGNORECASE)
_PRESS_MASTHEAD_RE = re.compile(r"^\s*FOR\s+IMMEDIATE\s+RELEASE\b", re.IGNORECASE | re.MULTILINE)
_STMT_MASTHEAD_RE = re.compile(
    r"^\s*(?:Written\s+)?(?:Testimony|Statement)\s+of\s+([A-Z][A-Za-z\.\-' ]{3,40})",
    re.MULTILINE,
)


@dataclass(frozen=True)
class BoundaryCandidate:
    """Single structural boundary candidate detected at a page transition."""

    page_index: int
    kind: str
    score: float
    detail: str


@dataclass(frozen=True)
class PacketDetectorProfile:
    """Development-fitted zero-GPU threshold profile for packet boundary detection."""

    decision_threshold: float = 3.0
    emb_drop_boost_threshold: float = 0.07
    lex_sim_boost_threshold: float = 0.10


@dataclass(frozen=True)
class PacketDecision:
    """Zero-GPU packet boundary decision and diagnostics for one document."""

    is_packet: bool
    score: float
    cohesive_guard: str | None
    candidates: tuple[BoundaryCandidate, ...]
    min_emb_cos: float | None
    max_emb_drop: float | None
    min_lex_cos: float | None
    max_lex_drop: float | None


DEFAULT_PACKET_DETECTOR_PROFILE = PacketDetectorProfile()


def strip_invisible(text: str) -> str:
    """Remove invisible bidirectional control characters, BOM, and soft hyphens."""
    return _INVIS_RE.sub("", text) if text else ""


def clip_box(box: Sequence[float]) -> list[float] | None:
    """Clamp normalized [l, t, r, b] box to [0, 1]; return None for zero-area boxes."""
    l, t, r, b = (min(1.0, max(0.0, float(v))) for v in box)
    if r <= l or b <= t:
        return None
    return [l, t, r, b]


def order_layout_units(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Order layout blocks in two-column reading order within bands delimited by spanning blocks."""
    ordered = sorted(
        (dict(u) for u in units),
        key=lambda r: (r["bbox"][1], r["bbox"][0], str(r.get("id", ""))),
    )
    left = [r for r in ordered if r["bbox"][2] <= 0.53]
    right = [r for r in ordered if r["bbox"][0] >= 0.47]
    if len(left) < 3 or len(right) < 3:
        return ordered
    left_ids = {id(r) for r in left}
    right_ids = {id(r) for r in right}
    spanning = [r for r in ordered if id(r) not in left_ids and id(r) not in right_ids]
    result: list[dict[str, Any]] = []
    remaining = [r for r in ordered if id(r) not in {id(s) for s in spanning}]
    for boundary in spanning + [None]:
        band = [
            r
            for r in remaining
            if boundary is None or r["bbox"][1] < boundary["bbox"][1]
        ]
        result.extend(
            sorted(
                band,
                key=lambda r: (int(r["bbox"][0] >= 0.47), r["bbox"][1], r["bbox"][0]),
            )
        )
        band_ids = {id(r) for r in band}
        remaining = [r for r in remaining if id(r) not in band_ids]
        if boundary is not None:
            result.append(boundary)
    return result


def extract_pdf_pages_with_dividers(pdf_source: Path | bytes) -> list[dict[str, Any]] | None:
    """Extract normalized page text and horizontal vector dividers via PyMuPDF when available.

    Returns None gracefully if PyMuPDF (`fitz`) is not installed.
    """
    try:
        import fitz  # type: ignore
    except ImportError:
        return None

    open_kwargs = (
        {"stream": pdf_source, "filetype": "pdf"}
        if isinstance(pdf_source, (bytes, bytearray))
        else {"filename": str(pdf_source)}
    )
    pages_out: list[dict[str, Any]] = []
    with fitz.open(**open_kwargs) as pdf:
        for idx, page in enumerate(pdf):
            w, h = float(page.rect.width), float(page.rect.height)
            if w <= 0.0 or h <= 0.0:
                continue
            transform = page.rotation_matrix

            def _norm_box(raw: Sequence[float]) -> list[float] | None:
                rect = fitz.Rect(raw) * transform
                return clip_box([rect.x0 / w, rect.y0 / h, rect.x1 / w, rect.y1 / h])

            units: list[dict[str, Any]] = []
            native = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT, sort=False)
            for block in native.get("blocks", []):
                for line in block.get("lines", []):
                    text = "".join(span.get("text", "") for span in line.get("spans", []))
                    bbox = _norm_box(line["bbox"])
                    if bbox and text.strip():
                        units.append({"id": f"n-{len(units) + 1}", "text": text, "bbox": bbox})
            ordered = order_layout_units(units)
            dividers: list[dict[str, Any]] = []
            for drawing in page.get_drawings():
                rect = fitz.Rect(drawing["rect"])
                a = fitz.Point(rect.x0, rect.y0) * transform
                b = fitz.Point(rect.x1, rect.y1) * transform
                nx0, ny0 = a.x / w, a.y / h
                nx1, ny1 = b.x / w, b.y / h
                if abs(ny1 - ny0) <= 0.015 and abs(nx1 - nx0) >= 0.45:
                    dividers.append({"y": 0.5 * (ny0 + ny1), "x_span": [min(nx0, nx1), max(nx0, nx1)]})
            pages_out.append(
                {
                    "page_number": idx + 1,
                    "text": "\n".join(u["text"] for u in ordered),
                    "units": ordered,
                    "horizontal_dividers": dividers,
                }
            )
    return pages_out


def is_printed_heading_line(line: str, prev_line: str = "") -> bool:
    """Return True if `line` looks like a standalone printed heading rather than an inline citation."""
    s = line.strip()
    if not s or len(s) > 100:
        return False
    if _INLINE_PREFIX_RE.match(s):
        return False
    if s[0].islower() or s.startswith("("):
        return False
    prev = prev_line.strip()
    if prev and prev[-1] not in ".!?:;)]" and prev[-1].isalpha():
        return False
    return True


def slice_pages_from_offsets(body: str, page_offsets: Sequence[int] | None) -> list[str]:
    """Split UTF-8 `body` string into non-empty cleaned page strings using UTF-8 byte offsets."""
    if not body:
        return []
    if not page_offsets:
        return [strip_invisible(body)]
    enc = body.encode("utf-8")
    n = len(enc)
    pages: list[str] = []
    for i, off in enumerate(page_offsets):
        s = max(0, min(int(off), n))
        e = max(s, min(int(page_offsets[i + 1]), n)) if i + 1 < len(page_offsets) else n
        pg = strip_invisible(enc[s:e].decode("utf-8", errors="replace"))
        if pg.strip():
            pages.append(pg)
    return pages or [strip_invisible(body)]


def pages_from_text_window(text: str) -> list[str]:
    """Split bounded text windows or form-feed text into virtual pages cleanly."""
    if not text:
        return []
    if "\f" in text:
        parts = [strip_invisible(p) for p in text.split("\f") if p.strip()]
        if len(parts) >= 2:
            return parts
    return [strip_invisible(p) for p in _WIN_SPLIT_RE.split(text) if p.strip()]


def detect_cohesive_single_container(pages: Sequence[str]) -> str | None:
    """Identify single cohesive proceedings/reports/questionnaires that must not trigger packet alerts."""
    if not pages:
        return None
    head = "\n".join(pages[:3])
    full = "\n".join(pages)
    turns = _SPEAKER_TURN_RE.findall(full)
    uniq_speakers = {t.strip() for t in turns}
    if (len(turns) >= 6 and len(uniq_speakers) >= 2) or (
        bool(_TRANSCRIPT_MASTHEAD_RE.search(head)) and len(turns) >= 2
    ):
        return "transcript"
    if _COHESIVE_REPORT_RE.search(head):
        return "numbered_report"
    if _QUESTIONNAIRE_RE.search(head):
        return "questionnaire"
    if _QFR_DOC_RE.search(head[:1500]) and len(_QFR_QA_RE.findall(full)) >= 3:
        return "qfr"
    return None


def extract_page_number(page_text: str) -> tuple[int, str] | None:
    """Extract explicit (`Page N`, `- N -`, `[N]`) or edge bare integer page number."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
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


def _is_testimony_page(pg: str) -> bool:
    if _NON_WITNESS_STATEMENT_RE.search(pg):
        return bool(_SALUTATION_RE.search(pg) and _FIRST_PERSON_RE.search(pg))
    return bool(_TESTIMONY_HEAD_RE.search(pg) or (_SALUTATION_RE.search(pg) and _FIRST_PERSON_RE.search(pg)))


def _bio_score(pg: str) -> int:
    if _BIO_NOT_LIST_RE.search(pg[:500]) or _FIRST_PERSON_RE.search(pg):
        return 0
    score = 0
    if _BIO_HEAD_RE.search(pg[:500]):
        score += 3
    career_hits = len(_BIO_CAREER_RE.findall(pg))
    deg_hits = len(_BIO_DEGREE_RE.findall(pg))
    p3_hits = len(_BIO_3P_RE.findall(pg))
    score += min(3, career_hits) * 2 + min(2, deg_hits) + min(2, p3_hits)
    if re.search(r"^\s*Education\s*:", pg, re.IGNORECASE | re.MULTILINE):
        score += 2
    if score >= 3 and (
        career_hits >= 1 or _BIO_HEAD_RE.search(pg[:500]) is not None or (deg_hits >= 1 and p3_hits >= 1)
    ):
        return score
    return 0


def compute_lexical_adjacent_cosines(pages: Sequence[str]) -> list[float]:
    """Compute bag-of-words cosine similarity between each pair of consecutive pages."""
    if len(pages) < 2:
        return []
    toks = [Counter(_WORD_RE.findall(p.lower())) for p in pages]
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


def compute_embedding_adjacent_cosines(
    chunk_rows: Sequence[Mapping[str, Any]] | np.ndarray | None,
) -> tuple[list[tuple[int, int, float]], float | None, float | None]:
    """Compute consecutive L2-normalized cosine similarities across INT8/FP16/FP32 passage vectors."""
    if chunk_rows is None or len(chunk_rows) < 2:
        return [], None, None
    if isinstance(chunk_rows, np.ndarray):
        vecs = np.asarray(chunk_rows, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] < 2:
            return [], None, None
        ordered_pages = list(range(1, vecs.shape[0] + 1))
    else:
        ordered = sorted(chunk_rows, key=lambda r: (int(r.get("char_start", 0)), int(r.get("page", 0))))
        vecs = np.asarray([r["vector"] for r in ordered], dtype=np.float32)
        ordered_pages = [int(r.get("page", 0)) for r in ordered]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)
    sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
    pairs = [(ordered_pages[i], ordered_pages[i + 1], float(sims[i])) for i in range(len(sims))]
    med = float(np.median(sims))
    min_c = float(np.min(sims))
    return pairs, min_c, med - min_c


def collect_structural_candidates(
    pages: Sequence[str],
    *,
    layout_pages: Sequence[Mapping[str, Any]] | None = None,
) -> list[BoundaryCandidate]:
    """Extract scored page-to-page packet transition candidates from structural page cues."""
    cands: list[BoundaryCandidate] = []
    if not pages:
        return cands

    if len(pages) == 1:
        txt = pages[0]
        m = _TTF_RE.search(txt)
        if m and m.start() >= 500:
            ctx = txt[max(0, m.start() - 300) : m.end() + 500]
            prefix = txt[: m.start()]
            if _TTF_SUPPORT_RE.search(ctx) and not _TTF_P1_FORM_RE.search(prefix):
                if _is_testimony_page(prefix) or _LETTER_SAL_RE.search(prefix):
                    cands.append(BoundaryCandidate(0, "intra_ttf", 3.5, f"ttf_at_{m.start()}"))
        return cands

    nums = [extract_page_number(pg) for pg in pages]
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
            cands.append(BoundaryCandidate(i, "page_reset", 3.0, f"reset_{seen_max}_to_{val}_{kind}"))
            break
        if val == seen_max + 1 or (seen_max == 0 and val >= 1):
            seen_max = val
            seen_seq += 1
        elif seen_max < val <= seen_max + 3:
            seen_max = val
            seen_seq += 1

    ttf_pages = [
        i
        for i, p in enumerate(pages)
        if (_TTF_RE.search(p) and _TTF_SUPPORT_RE.search(p)) or (i == 0 and _TTF_P1_FORM_RE.search(p))
    ]
    if ttf_pages:
        if 0 not in ttf_pages:
            first = ttf_pages[0]
            if sum(len(p.strip()) for p in pages[:first]) >= 150:
                cands.append(BoundaryCandidate(first, "ttf_appended", 3.5, f"ttf_page_{first + 1}"))
        else:
            for i in range(1, len(pages)):
                if i not in ttf_pages and (_is_testimony_page(pages[i]) or _bio_score(pages[i]) >= 4):
                    cands.append(BoundaryCandidate(i, "ttf_then_doc", 3.5, f"doc_page_{i + 1}"))
                    break

    test_pages = [i for i, p in enumerate(pages) if _is_testimony_page(p)]
    bio_scores = [(i, _bio_score(p)) for i, p in enumerate(pages)]
    strong_bios = [i for i, sc in bio_scores if sc >= 4]
    mod_bios = [i for i, sc in bio_scores if sc == 3]
    if test_pages and strong_bios:
        if min(test_pages) < max(strong_bios):
            b_idx = max(strong_bios)
            cands.append(BoundaryCandidate(b_idx, "testimony_to_bio", 3.0, f"test_{min(test_pages) + 1}_bio_{b_idx + 1}"))
        else:
            for b in strong_bios:
                hit = next((t for t in test_pages if b < t and len(pages[b].strip()) >= 180), None)
                if hit is not None:
                    cands.append(BoundaryCandidate(hit, "bio_to_testimony", 3.0, f"bio_{b + 1}_test_{hit + 1}"))
                    break
    elif test_pages and mod_bios:
        b_idx = max(mod_bios)
        if min(test_pages) < b_idx:
            cands.append(BoundaryCandidate(b_idx, "borderline_bio", 1.5, f"mod_bio_{b_idx + 1}"))

    sal_pages: list[tuple[int, str]] = []
    hon_pages: list[tuple[int, str]] = []
    close_pages: list[int] = []
    for i, pg in enumerate(pages):
        cleaned_lines = [ln for ln in pg.splitlines() if not _RUNNING_PAGE_HDR_RE.search(ln)]
        cleaned = "\n".join(cleaned_lines)
        sals = _LETTER_SAL_RE.findall(cleaned)
        if sals:
            sal_pages.append((i, sals[0].strip()))
        if _LETTER_CLOSE_RE.search(cleaned):
            close_pages.append(i)
        top_part = "\n".join(cleaned_lines[:15])
        m_hon = re.search(r"The\s+Honorable\s+([A-Z][a-zA-Z\.\- ]{3,35})", top_part)
        if m_hon and "cc:" not in top_part.lower() and ("washington" in top_part.lower() or "dear " in cleaned.lower()):
            hon_pages.append((i, m_hon.group(1).strip()))
    distinct_sals = {s.lower() for _, s in sal_pages}
    distinct_hons = {h.lower() for _, h in hon_pages}
    if len(sal_pages) >= 2 and (len(distinct_sals) >= 2 or sal_pages[-1][0] - sal_pages[0][0] >= 1):
        cands.append(BoundaryCandidate(sal_pages[1][0], "multi_salutation", 3.0, f"sals_{len(sal_pages)}"))
    elif len(distinct_hons) >= 2 and len(hon_pages) >= 2:
        cands.append(BoundaryCandidate(hon_pages[1][0], "multi_addressee", 3.0, f"hons_{len(distinct_hons)}"))
    elif close_pages and hon_pages and any(h_idx > close_pages[0] for h_idx, _ in hon_pages):
        nxt = next(h_idx for h_idx, _ in hon_pages if h_idx > close_pages[0])
        cands.append(
            BoundaryCandidate(nxt, "signature_then_letterhead", 3.0, f"close_{close_pages[0] + 1}_next_{nxt + 1}")
        )

    for i in range(1, len(pages) - 1):
        pg_no_num = "\n".join(
            ln
            for ln in pages[i].splitlines()
            if ln.strip() and not _PG_EXPLICIT_RE.match(ln.strip()) and not _PG_BARE_INT_RE.match(ln.strip())
        )
        if len(pg_no_num.strip()) <= 80 and _EXHIBIT_DIVIDER_RE.search(pg_no_num):
            cands.append(BoundaryCandidate(i, "exhibit_divider", 3.0, pg_no_num.strip()[:40]))
            break

    if not _GAO_PRINTED_MASTHEAD_RE.search("\n".join(pages[:2])):
        for i in range(2, len(pages)):
            if _GAO_HIGHLIGHTS_RE.search(pages[i]):
                cands.append(BoundaryCandidate(i, "appended_gao", 3.0, f"gao_page_{i + 1}"))
                break

    if not _EMAIL_FROM_RE.search(pages[0]):
        for i in range(1, len(pages)):
            if (
                _EMAIL_FROM_RE.search(pages[i])
                and re.search(r"^\s*Subject:\s+", pages[i], re.IGNORECASE | re.MULTILINE)
                and re.search(r"^\s*(?:To|Date|Sent):\s+", pages[i], re.IGNORECASE | re.MULTILINE)
            ):
                cands.append(BoundaryCandidate(i, "appended_email", 3.0, f"email_page_{i + 1}"))
                break

    if not _BUDGET_MASTHEAD_RE.search("\n".join(pages[:2])):
        for i in range(1, len(pages)):
            if _BUDGET_MASTHEAD_RE.search(pages[i][:600]):
                cands.append(BoundaryCandidate(i, "appended_budget_estimate", 3.0, f"budget_page_{i + 1}"))
                break

    if not _PRESS_MASTHEAD_RE.search(pages[0][:600]):
        for i in range(1, len(pages)):
            if _PRESS_MASTHEAD_RE.search(pages[i][:400]):
                cands.append(BoundaryCandidate(i, "appended_press", 3.0, f"press_page_{i + 1}"))
                break

    stmt_authors: list[tuple[int, str]] = []
    for i, pg in enumerate(pages):
        non_empty = [ln.strip() for ln in pg.splitlines() if ln.strip()]
        top_lines = non_empty[:8]
        top = "\n".join(top_lines)
        if "summary of testimony" in top.lower() or "contents" in top.lower():
            continue
        for ln_idx, ln in enumerate(top_lines):
            prev_ln = top_lines[ln_idx - 1] if ln_idx > 0 else ""
            if not is_printed_heading_line(ln, prev_ln):
                continue
            m = _STMT_MASTHEAD_RE.search(ln)
            if m and not _NON_WITNESS_STATEMENT_RE.search(top):
                who = re.sub(r"\s+", " ", m.group(1).strip().lower())
                if not any(who.startswith(prev[:8]) or prev.startswith(who[:8]) for _, prev in stmt_authors):
                    stmt_authors.append((i, who))
                break
    if len(stmt_authors) >= 2:
        cands.append(BoundaryCandidate(stmt_authors[1][0], "multi_statement", 3.0, f"stmt_{stmt_authors[1][0] + 1}"))

    for i in range(1, len(pages)):
        non_empty = [ln.strip() for ln in pages[i].splitlines() if ln.strip()]
        for ln_idx, ln in enumerate(non_empty[:4]):
            prev_ln = non_empty[ln_idx - 1] if ln_idx > 0 else ""
            if is_printed_heading_line(ln, prev_ln) and _EXHIBIT_TOP_HEAD_RE.match(ln):
                cands.append(BoundaryCandidate(i, "borderline_exhibit_top", 1.5, ln[:40]))
                break

    if layout_pages:
        for i in range(1, len(layout_pages)):
            divs = layout_pages[i].get("horizontal_dividers") or []
            if any(d["y"] < 0.35 for d in divs):
                cands.append(BoundaryCandidate(i, "borderline_pdf_divider", 1.5, f"pdf_div_{i + 1}"))

    return cands


def detect_packet_boundaries(
    pages: Sequence[str],
    *,
    chunk_rows: Sequence[Mapping[str, Any]] | np.ndarray | None = None,
    layout_pages: Sequence[Mapping[str, Any]] | None = None,
    profile: PacketDetectorProfile | None = None,
) -> PacketDecision:
    """Classify whether a page sequence bundles multiple distinct documents (`is_packet`)."""
    prof = profile or DEFAULT_PACKET_DETECTOR_PROFILE
    guard = detect_cohesive_single_container(pages)
    _, min_emb, max_emb_drop = compute_embedding_adjacent_cosines(chunk_rows)
    lex_sims = compute_lexical_adjacent_cosines(pages)
    min_lex = min(lex_sims) if lex_sims else None
    max_lex_drop = (float(np.median(lex_sims)) - min_lex) if (lex_sims and min_lex is not None) else None

    if guard is not None:
        return PacketDecision(False, 0.0, guard, (), min_emb, max_emb_drop, min_lex, max_lex_drop)

    cands = collect_structural_candidates(pages, layout_pages=layout_pages)
    if not cands:
        return PacketDecision(False, 0.0, None, (), min_emb, max_emb_drop, min_lex, max_lex_drop)

    best_struct = max(c.score for c in cands)
    boost = 0.0
    if best_struct < prof.decision_threshold:
        if max_emb_drop is not None and max_emb_drop >= prof.emb_drop_boost_threshold:
            boost += 1.5
        elif min_lex is not None and min_lex <= prof.lex_sim_boost_threshold:
            boost += 1.0
    total_score = best_struct + boost
    return PacketDecision(
        is_packet=total_score >= prof.decision_threshold,
        score=round(float(total_score), 4),
        cohesive_guard=None,
        candidates=tuple(cands),
        min_emb_cos=round(min_emb, 4) if min_emb is not None else None,
        max_emb_drop=round(max_emb_drop, 4) if max_emb_drop is not None else None,
        min_lex_cos=round(min_lex, 4) if min_lex is not None else None,
        max_lex_drop=round(max_lex_drop, 4) if max_lex_drop is not None else None,
    )


def fit_packet_detector_profile(
    pages_by_key: Mapping[str, Sequence[str]],
    labels_by_key: Mapping[str, bool],
    *,
    chunks_by_key: Mapping[str, Sequence[Mapping[str, Any]] | np.ndarray] | None = None,
) -> PacketDetectorProfile:
    """Fit threshold profile strictly on labelled development documents."""
    keys = sorted(labels_by_key)
    if not keys:
        raise ValueError("labels_by_key must be non-empty")
    y_true = np.array([1 if labels_by_key[k] else 0 for k in keys], dtype=np.int64)
    best = (-10**9, -1.0, 3.0, 0.07, 0.10)
    for dec_thr in (2.0, 2.5, 3.0, 3.5):
        for emb_boost in (0.04, 0.05, 0.07):
            for lex_boost in (0.10, 0.15, 0.20):
                prof = PacketDetectorProfile(dec_thr, emb_boost, lex_boost)
                preds = np.array(
                    [
                        1
                        if detect_packet_boundaries(
                            pages_by_key[k],
                            chunk_rows=chunks_by_key.get(k) if chunks_by_key else None,
                            profile=prof,
                        ).is_packet
                        else 0
                        for k in keys
                    ],
                    dtype=np.int64,
                )
                tp = int(np.sum((preds == 1) & (y_true == 1)))
                fp = int(np.sum((preds == 1) & (y_true == 0)))
                fn = int(np.sum((preds == 0) & (y_true == 1)))
                f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                net = tp - fp
                cand_key = (net, f1, dec_thr, emb_boost, -lex_boost)
                best_key = (best[0], best[1], best[2], best[3], -best[4])
                if cand_key > best_key:
                    best = (net, f1, dec_thr, emb_boost, lex_boost)
    return PacketDetectorProfile(best[2], best[3], best[4])


__all__ = [
    "BoundaryCandidate",
    "DEFAULT_PACKET_DETECTOR_PROFILE",
    "PacketDecision",
    "PacketDetectorProfile",
    "clip_box",
    "collect_structural_candidates",
    "compute_embedding_adjacent_cosines",
    "compute_lexical_adjacent_cosines",
    "detect_cohesive_single_container",
    "detect_packet_boundaries",
    "extract_page_number",
    "extract_pdf_pages_with_dividers",
    "fit_packet_detector_profile",
    "is_printed_heading_line",
    "order_layout_units",
    "pages_from_text_window",
    "slice_pages_from_offsets",
    "strip_invisible",
]
