"""Image loading, PDF rendering, ink-tight cropping, orientation rotation, and Qwen3.5 vision patchification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal, Sequence
import unicodedata

import numpy as np

from fast_shared.vision_preprocess import (
    QwenVisionInputs,
    build_qwen_vision_inputs,
    crop_to_ink,
    detect_ink_bbox,
    ensure_rgb_white_background,
    load_image,
    rotate_image_cw,
    smart_resize_qwen,
)

from .types import OCRBox, OCRLine

if TYPE_CHECKING:
    from PIL import Image

DEFAULT_MAX_PDF_PIXELS = 20_000_000
DEFAULT_PDF_LINE_MERGE_GAP = 0.015

_CONTROL_GARBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
_PDFIUM_SOFT_HYPHEN_RE = re.compile(r"(?<=\w)\x02(?=\w|\r?\n)")
_PDFIUM_LINE_END_SOFT_HYPHEN_RE = re.compile(r"(?<=\w)\x02$")
_INVISIBLE_CHAR_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200b\u200e\u200f\u2060\ufeff\u00ad]")
_MOJIBAKE_RE = re.compile(
    r"(?:\u00c3[\x80-\xbf\u00a0-\u00ff]"
    r"|\u00c2[\x80-\xbf\u00a0-\u00ff]"
    r"|\u00e2\u20ac[\x80-\xbf\u0152-\u017e\u2018-\u203a\u2122]?"
    r"|\u00d0[\x80-\xbf]"
    r"|\u00ef\u00bf\u00bd)"
)
_COLLAPSE_FILL_RE = re.compile(r"([_\-.=*~+])\1{3,}")
_STAMP_BOILERPLATE_RES = (
    re.compile(r"^\s*VerDate\s+\S+.*?\bFrm\s+\S+.*?\bFmt\s+\S+.*$", re.IGNORECASE),
    re.compile(r"^\s*[A-Z]{2,12}[-_]\d{4,10}\s+with\s+(?:DISTILLER|PROD\S*)\s*$", re.IGNORECASE),
    re.compile(r"^\s*Insert\s+offset\s+folio\s+\d+\s+here\b.*$", re.IGNORECASE),
    re.compile(r"^\s*(?:page\s+)?\d{1,5}(?:\s*(?:of|/)\s*\d{1,5})?\s*$", re.IGNORECASE),
    re.compile(r"^[\s\-_=\u2013\u2014\u00b7\u2022*]+$"),
    re.compile(r"^\s*[A-Z]{2,8}[-_]\d{4,10}\s*$"),
    re.compile(r"^\s*(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\s*$"),
)

_PAGE_NUM_ONLY_RE = re.compile(
    r"^\s*(?:[-\u2013\u2014\[\(]\s*)?(?:p(?:age|\.)?\s*)?(\d{1,5})(?:\s*(?:of|/)\s*\d{1,5})?(?:\s*[-\u2013\u2014\]\)])?\s*$",
    re.IGNORECASE,
)
_EQUATION_NUM_ONLY_RE = re.compile(r"^\s*[\(\[]\d{1,4}[\)\]]\s*$")
_BARE_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")
_HF_BOILERPLATE_RES = (
    re.compile(r"(?:\u00a9|\(c\)|\bcopyright\b|\ball\s+rights\s+reserved\b)", re.IGNORECASE),
    re.compile(r"\b(?:ISSN|ISBN)\s*[:#]?\s*\d{4}[\s\-X\d]*\b", re.IGNORECASE),
    re.compile(r"\b(?:biodiversity\s+heritage\s+library|biodiversitylibrary\.org|zobodat\.at)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:for\s+personal\s+use\s+only|authorized\s+licensed\s+use|downloaded\s+from\s+https?://|"
        r"pers\u00f6nlichen\s+gebrauch|persoenlichen\s+gebrauch|keiner\s+form\s+vervielf\u00e4ltigt|"
        r"dritte\s+weitergegeben)\b",
        re.IGNORECASE,
    ),
)
_LEADING_MEASURE_WORDS: frozenset[str] = frozenset({
    "mg", "g", "kg", "ml", "l", "cm", "mm", "m", "km", "px", "pt", "hz", "khz", "mhz",
    "pm", "am", "sec", "min", "hr", "hrs", "hour", "hours", "day", "days", "week", "weeks",
    "month", "months", "year", "years", "page", "pages", "item", "items", "row", "rows",
    "percent", "usd", "eur", "cases", "patients", "samples", "tables", "figures",
})
_MD_DECOR_EDGE_RE = re.compile(r"^(?:#{1,6}\s+|>\s+)")
_GPO_AUTH_BLOCK_RE = re.compile(
    r"^AUTHENTICATED\s+U\.?\s*S\.?\s+GOVERNMENT\s+INFORMATION(?:\s+GPO)?$",
    re.IGNORECASE,
)
_BOTTOM_FURNITURE_RES = (
    re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE),
    re.compile(r"^(?:Product\s+)?Datasheet\s*/\s*Rev\.?\S*$", re.IGNORECASE),
)
_PUBLISHER_COMPANION_RE = re.compile(
    r"\b(?:ltd|inc|llc|gmbh|verlag|press|publishers?|publishing|international|university|institute|journal|doi|issn|isbn)\b",
    re.IGNORECASE,
)


def _is_bottom_furniture_line(clean_line: str) -> bool:
    if not clean_line or len(clean_line) > 160:
        return False
    return any(pat.match(clean_line) for pat in _BOTTOM_FURNITURE_RES)


def _is_publisher_companion_line(clean_line: str) -> bool:
    """Detect a short non-sentence publisher/imprint line eligible only when stacked with explicit boilerplate."""
    if not clean_line or len(clean_line) > 120 or clean_line.endswith(("?", "!")):
        return False
    toks = clean_line.split()
    if not toks or len(toks) > 14:
        return False
    alpha = [c for c in clean_line if c.isalpha()]
    if len(alpha) < 4:
        return False
    upper_ratio = sum(1 for c in alpha if c.isupper()) / float(len(alpha))
    if upper_ratio >= 0.70 and len(toks) <= 10:
        return True
    if _PUBLISHER_COMPANION_RE.search(clean_line) and (
        not clean_line.endswith(".")
        or bool(re.search(r"\b(?:ltd|inc|llc|co|corp|vol|no|pp)\.$", clean_line, re.IGNORECASE))
    ):
        return True
    return False


@dataclass(frozen=True)
class _SpatialHFAnalysis:
    """Spatial running header/footer candidates and negative-evidence signals."""

    top_cands: set[str]
    bot_cands: set[str]
    top_rejected: set[str]
    bot_rejected: set[str]
    has_spatial_geometry: bool
    top_vetoed: bool
    bot_vetoed: bool
    top_has_boilerplate: bool
    bot_has_boilerplate: bool


@dataclass(frozen=True)
class RenderedPDFPage:
    """A single page extracted from a PDF with optional native text layer and raster image."""

    page_index: int
    width_pt: float
    height_pt: float
    native_text: str
    native_char_count: int
    native_garbled_ratio: float
    image: Image.Image | None
    image_count: int = 0
    path_count: int = 0
    effective_dpi: int | None = None
    native_control_char_count: int = 0
    native_body_char_count: int | None = None
    lines: tuple[OCRLine, ...] = ()
    image_area_ratio: float = 0.0
    max_image_area_ratio: float = 0.0
    form_widget_count: int = 0


def rotate_box_normalized(
    box: tuple[float, float, float, float],
    degrees_cw: int,
) -> tuple[float, float, float, float]:
    """Rotate a normalized top-left `(x0, y0, x1, y1)` box clockwise."""
    deg = int(degrees_cw) % 360
    x0, y0, x1, y1 = box
    if deg == 0:
        return (x0, y0, x1, y1)
    if deg == 90:
        return (1.0 - y1, x0, 1.0 - y0, x1)
    if deg == 180:
        return (1.0 - x1, 1.0 - y1, 1.0 - x0, 1.0 - y0)
    if deg == 270:
        return (y0, 1.0 - x1, y1, 1.0 - x0)
    raise ValueError(f"Unsupported clockwise rotation angle: {degrees_cw}")


def count_control_garble_chars(text: str) -> int:
    """Count C0/C1 control characters (excluding \\t, \\n, \\r) and U+FFFD replacement glyphs."""
    if not text:
        return 0
    return len(_CONTROL_GARBLE_RE.findall(text))


HygieneStatus = Literal["usable", "unusable_ocr"]


@dataclass(frozen=True)
class HygieneResult:
    """Outcome of Tier-0 native text encoding and garble hygiene inspection."""

    is_usable: bool
    status: HygieneStatus
    reason: str | None
    reasons: tuple[str, ...]
    total_chars: int
    nonspace_chars: int
    alpha_chars: int
    replacement_ratio: float
    control_ratio: float
    mojibake_ratio: float
    punctuation_ratio: float
    alpha_ratio: float
    mean_token_len: float
    single_alpha_tok_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_usable": self.is_usable,
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "total_chars": self.total_chars,
            "nonspace_chars": self.nonspace_chars,
            "alpha_chars": self.alpha_chars,
            "replacement_ratio": round(self.replacement_ratio, 6),
            "control_ratio": round(self.control_ratio, 6),
            "mojibake_ratio": round(self.mojibake_ratio, 6),
            "punctuation_ratio": round(self.punctuation_ratio, 6),
            "alpha_ratio": round(self.alpha_ratio, 6),
            "mean_token_len": round(self.mean_token_len, 4),
            "single_alpha_tok_ratio": round(self.single_alpha_tok_ratio, 6),
        }


def strip_invisible(text: str) -> str:
    """Remove PDFium word-internal `0x02` soft hyphens, invisible bidi/zero-width marks, BOM, and U+00AD."""
    if not text:
        return ""
    cleaned = _PDFIUM_SOFT_HYPHEN_RE.sub("", text)
    return _INVISIBLE_CHAR_RE.sub("", cleaned)


def clip_box(box: OCRBox | Sequence[float]) -> tuple[float, float, float, float] | None:
    """Clamp normalized `(x0, y0, x1, y1)` box to `[0.0, 1.0]`; return `None` for zero-area or invalid boxes."""
    if isinstance(box, OCRBox):
        raw = (box.x0, box.y0, box.x1, box.y1)
    else:
        if len(box) != 4:
            return None
        raw = (box[0], box[1], box[2], box[3])
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        return None
    x0 = min(1.0, max(0.0, vals[0]))
    y0 = min(1.0, max(0.0, vals[1]))
    x1 = min(1.0, max(0.0, vals[2]))
    y1 = min(1.0, max(0.0, vals[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _unusable_hygiene(reason: str, total_chars: int = 0) -> HygieneResult:
    return HygieneResult(
        is_usable=False,
        status="unusable_ocr",
        reason=reason,
        reasons=(reason,),
        total_chars=total_chars,
        nonspace_chars=0,
        alpha_chars=0,
        replacement_ratio=0.0,
        control_ratio=0.0,
        mojibake_ratio=0.0,
        punctuation_ratio=0.0,
        alpha_ratio=0.0,
        mean_token_len=0.0,
        single_alpha_tok_ratio=0.0,
    )


def check_text_hygiene(
    text: str | None,
    *,
    min_alpha_chars: int = 24,
    max_replacement_ratio: float = 0.01,
    max_control_ratio: float = 0.02,
    max_mojibake_ratio: float = 0.03,
    max_punctuation_ratio: float = 0.60,
    min_alpha_ratio: float = 0.25,
    max_single_alpha_tok_ratio: float = 0.55,
    min_mean_token_len: float = 1.65,
    min_tokens_for_garble_check: int = 24,
) -> HygieneResult:
    """Inspect text for encoding corruption, mojibake, PUA bursts, excessive punctuation, or shredded OCR garble."""
    if text is None or not isinstance(text, str):
        return _unusable_hygiene("empty_or_none")
    cleaned = strip_invisible(text)
    total_chars = len(cleaned)
    if not cleaned.strip():
        return _unusable_hygiene("empty_text", total_chars=total_chars)

    nonspace = [c for c in cleaned if not c.isspace()]
    n_ns = len(nonspace)
    if n_ns == 0:
        return _unusable_hygiene("empty_text", total_chars=total_chars)

    n_repl = cleaned.count("\ufffd")
    repl_ratio = float(n_repl) / float(n_ns)

    n_ctrl = 0
    n_c1 = 0
    alpha_chars = 0
    for ch in cleaned:
        code = ord(ch)
        if (code < 32 and ch not in ("\n", "\r", "\t")) or (0x7F <= code <= 0x9F) or (0xE000 <= code <= 0xF8FF):
            n_ctrl += 1
            if 0x80 <= code <= 0x9F:
                n_c1 += 1
        elif ch.isalpha():
            alpha_chars += 1
    ctrl_ratio = float(n_ctrl) / float(max(1, total_chars))

    moj_hits = len(_MOJIBAKE_RE.findall(cleaned))
    moj_chars = moj_hits * 2 + n_c1
    moj_ratio = float(moj_chars) / float(n_ns)

    collapsed = _COLLAPSE_FILL_RE.sub(r"\1\1", cleaned)
    col_ns = [c for c in collapsed if not c.isspace()]
    n_col_ns = len(col_ns)
    col_alpha = sum(1 for c in col_ns if c.isalpha())
    col_digit = sum(1 for c in col_ns if c.isdigit())
    col_punct = sum(1 for c in col_ns if unicodedata.category(c)[0] in ("P", "S"))
    punct_ratio = float(col_punct) / float(max(1, n_col_ns))
    alpha_ratio = float(col_alpha) / float(max(1, n_col_ns))
    digit_ratio = float(col_digit) / float(max(1, n_col_ns))

    toks = cleaned.split()
    n_toks = len(toks)
    mean_tok_len = float(sum(len(w) for w in toks)) / float(max(1, n_toks))
    single_alpha_ratio = float(sum(1 for w in toks if len(w) == 1 and w.isalpha())) / float(max(1, n_toks))

    reasons: list[str] = []
    if (
        (n_repl >= 2 and repl_ratio > max_replacement_ratio)
        or n_repl >= 16
        or (n_repl == 1 and n_ns < 40 and repl_ratio > 0.025)
    ):
        reasons.append("replacement_char_spike")
    if (
        (n_ctrl >= 2 and ctrl_ratio > max_control_ratio)
        or (n_ctrl >= 1 and n_ns < 40 and ctrl_ratio > 0.05)
        or n_ctrl >= 24
    ):
        reasons.append("control_or_nonprintable")
    if (
        (moj_hits >= 2 and moj_ratio > max_mojibake_ratio)
        or (moj_hits >= 1 and n_ns < 60)
        or moj_hits >= 12
        or (n_c1 >= 2 and float(n_c1) / float(n_ns) > max_mojibake_ratio)
    ):
        reasons.append("mojibake_spike")
    if alpha_chars < int(min_alpha_chars):
        reasons.append("too_few_alpha_chars")
    if n_col_ns >= max(20, int(min_alpha_chars)):
        if punct_ratio > max_punctuation_ratio:
            reasons.append("excessive_punctuation")
        elif alpha_ratio < min_alpha_ratio and digit_ratio < 0.50:
            reasons.append("low_alpha_ratio")
    if n_toks >= int(min_tokens_for_garble_check):
        if mean_tok_len < min_mean_token_len or single_alpha_ratio > max_single_alpha_tok_ratio:
            reasons.append("garbled_ocr")

    reason_tuple = tuple(reasons)
    usable = len(reason_tuple) == 0
    return HygieneResult(
        is_usable=usable,
        status="usable" if usable else "unusable_ocr",
        reason=reason_tuple[0] if reason_tuple else None,
        reasons=reason_tuple,
        total_chars=total_chars,
        nonspace_chars=n_ns,
        alpha_chars=alpha_chars,
        replacement_ratio=repl_ratio,
        control_ratio=ctrl_ratio,
        mojibake_ratio=moj_ratio,
        punctuation_ratio=punct_ratio,
        alpha_ratio=alpha_ratio,
        mean_token_len=mean_tok_len,
        single_alpha_tok_ratio=single_alpha_ratio,
    )


def strip_running_pdf_boilerplate(text: str) -> str:
    """Strip standalone typesetting stamps, page numbers, separators, and BATES/date lines."""
    if not text:
        return ""
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(pat.match(line) for pat in _STAMP_BOILERPLATE_RES):
            continue
        kept.append(raw_line)
    return "\n".join(kept)


def _norm_hf_cmp(text: str) -> str:
    """Normalize text for running header/footer comparison (lowercase, stripped markdown/punct)."""
    s = str(text or "").strip()
    while True:
        nxt = _MD_DECOR_EDGE_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    s = s.strip("*_`~")
    return " ".join(re.findall(r"[a-z0-9\u00c0-\u024f]+", s.lower()))


def _is_isolated_page_num_token(tok: str, *, allow_year_like: bool = False) -> bool:
    t = str(tok or "").strip()
    if not _BARE_PAGE_NUM_RE.match(t):
        return False
    val = int(t)
    if val <= 0:
        return False
    if not allow_year_like and 1900 <= val <= 2099:
        return False
    return True


def _is_hf_boilerplate_line(clean_line: str) -> bool:
    if not clean_line or len(clean_line) > 320:
        return False
    if any(pat.search(clean_line) for pat in _HF_BOILERPLATE_RES):
        return True
    if re.search(r"\(\s*97[89]\d{10}\s*\)", clean_line):
        return True
    return False


def _is_standalone_page_number_line(clean_line: str) -> bool:
    if not clean_line or _EQUATION_NUM_ONLY_RE.match(clean_line):
        return False
    m = _PAGE_NUM_ONLY_RE.match(clean_line)
    if not m:
        return False
    num = int(m.group(1))
    return 1 <= num <= 99999


def _is_text_paired_header_line(clean_line: str, *, raw_line: str = "") -> bool:
    """Detect inline running header paired with an isolated page number (e.g. `Title   1`, `164 Adam A. ZYCH`)."""
    if not clean_line or len(clean_line) > 160 or "|" in clean_line:
        return False
    if _is_hf_boilerplate_line(clean_line) or _is_standalone_page_number_line(clean_line):
        return True
    # Multi-space separated `<header>   <page_num>` or `<page_num>   <header>`
    m_trail_gap = re.match(r"^(.+?)\s{2,}(\d{1,4})\s*$", clean_line)
    if m_trail_gap:
        body, num_s = m_trail_gap.group(1).strip(), m_trail_gap.group(2)
        if body and len(body) >= 3 and _is_isolated_page_num_token(num_s, allow_year_like=True):
            return True
    m_lead_gap = re.match(r"^(\d{1,4})\s{2,}(.+)$", clean_line)
    if m_lead_gap:
        num_s, body = m_lead_gap.group(1), m_lead_gap.group(2).strip()
        if body and len(body) >= 3 and _is_isolated_page_num_token(num_s, allow_year_like=True):
            return True

    toks = clean_line.split()
    if len(toks) < 2:
        return False
    # Leading bare page number + non-sentence running header (`164 Adam A. ZYCH`), never numbered section headings (`# 1 Grundlagen`)
    is_numbered_section_heading = bool(raw_line and re.match(r"^\s*#{1,6}\s+\d{1,2}\s+\S+$", raw_line.strip()))
    first, rest_first = toks[0], toks[1].lower().strip(".,;:")
    has_caps_running_tag = any(len(t) >= 2 and t.isupper() and t.isalpha() for t in toks[1:])
    if (
        not is_numbered_section_heading
        and _is_isolated_page_num_token(first, allow_year_like=False)
        and "." not in first
        and ")" not in first
        and (int(first) >= 10 or has_caps_running_tag)
        and rest_first not in _LEADING_MEASURE_WORDS
        and toks[1][0].isalpha()
        and toks[1][0].isupper()
        and not clean_line.endswith(("?", "!"))
        and len(toks) <= 10
        and len(toks) >= 3
    ):
        return True
    # Trailing bare page number (`Inhaltsverzeichnis 11`, `Programs of Graduate Study ... 1`)
    last = toks[-1]
    prefix = " ".join(toks[:-1]).strip()
    if (
        _is_isolated_page_num_token(last, allow_year_like=False)
        and len(prefix) >= 4
        and not prefix.endswith((".", ",", ";", ":", "?", "!", "=", "(", "[", "/"))
        and not re.search(r"(?:chapter|section|part|fig(?:ure)?|table|vol(?:ume)?|no|page|pp)\.?$", prefix, re.IGNORECASE)
        and prefix[0].isalpha()
        and len(toks) <= 14
    ):
        return True
    return False


def _analyze_spatial_hf_candidates(
    vision_lines: Sequence[OCRLine],
    *,
    line_rotation_cw: int = 0,
) -> _SpatialHFAnalysis:
    """Identify spatial top/bottom HF candidates plus negative-evidence and boilerplate signals."""
    empty = _SpatialHFAnalysis(
        top_cands=set(),
        bot_cands=set(),
        top_rejected=set(),
        bot_rejected=set(),
        has_spatial_geometry=False,
        top_vetoed=False,
        bot_vetoed=False,
        top_has_boilerplate=False,
        bot_has_boilerplate=False,
    )
    if not vision_lines:
        return empty
    rot = int(line_rotation_cw) % 360
    oriented: list[OCRLine] = []
    for ln in vision_lines:
        txt = str(getattr(ln, "text", "") or "").strip()
        if not txt:
            continue
        b = getattr(ln, "box", None)
        if b is None:
            continue
        rx0, ry0, rx1, ry1 = rotate_box_normalized((float(b.x0), float(b.y0), float(b.x1), float(b.y1)), rot)
        oriented.append(OCRLine(text=txt, box=OCRBox(rx0, ry0, rx1, ry1), confidence=float(getattr(ln, "confidence", 1.0))))
    if len(oriented) < 5:
        return empty

    heights = [max(0.004, ln.box.y1 - ln.box.y0) for ln in oriented]
    med_h = float(np.median(np.asarray(heights, dtype=np.float32)))
    min_y = min(ln.box.y0 for ln in oriented)
    max_y = max(ln.box.y1 for ln in oriented)
    span_y = max_y - min_y
    is_short_page = span_y < 0.20

    oriented.sort(key=lambda ln: (0.5 * (ln.box.y0 + ln.box.y1), ln.box.x0))
    bands: list[list[OCRLine]] = []
    for ln in oriented:
        cy = 0.5 * (ln.box.y0 + ln.box.y1)
        if bands:
            anchor = bands[-1][0]
            acy = 0.5 * (anchor.box.y0 + anchor.box.y1)
            y_tol = max(0.008, 0.55 * min(max(0.004, anchor.box.y1 - anchor.box.y0), max(0.004, ln.box.y1 - ln.box.y0)))
            if abs(cy - acy) <= y_tol:
                bands[-1].append(ln)
                continue
        bands.append([ln])
    if len(bands) < 3:
        return empty

    for band in bands:
        band.sort(key=lambda ln: ln.box.x0)

    band_joined = [" ".join(ln.text for ln in band).strip() for band in bands]

    def _band_bounds(band: Sequence[OCRLine]) -> tuple[float, float]:
        return min(ln.box.y0 for ln in band), max(ln.box.y1 for ln in band)

    def _band_max_dx(band: Sequence[OCRLine]) -> float:
        if len(band) < 2:
            return 0.0
        return max(band[j + 1].box.x0 - band[j].box.x1 for j in range(len(band) - 1))

    def _band_is_horizontally_split(band: Sequence[OCRLine]) -> bool:
        return len(band) >= 2 and _band_max_dx(band) >= 0.05

    def _band_norms(band: Sequence[OCRLine]) -> set[str]:
        norms: set[str] = set()
        joined_norm = _norm_hf_cmp(" ".join(ln.text for ln in band))
        if joined_norm:
            norms.add(joined_norm)
        for ln in band:
            sn = _norm_hf_cmp(ln.text)
            if sn:
                norms.add(sn)
        return norms

    def _band_is_split_page_num_hf(band: Sequence[OCRLine], *, strict_short: bool = False) -> bool:
        joined = " ".join(ln.text for ln in band).strip()
        if not joined or len(joined) > 160 or len(band) < 2:
            return False
        max_dx = _band_max_dx(band)
        if max_dx < 0.05:
            return False
        if strict_short:
            if len(band) != 2:
                return False
            if max(max(0.004, ln.box.y1 - ln.box.y0) for ln in band) >= 1.35 * med_h:
                return False
            left_toks = band[0].text.split()
            right_toks = band[-1].text.split()
            left_is_num = len(left_toks) == 1 and _is_isolated_page_num_token(left_toks[0], allow_year_like=False)
            right_is_num = len(right_toks) == 1 and _is_isolated_page_num_token(right_toks[0], allow_year_like=False)
            return left_is_num != right_is_num
        first_tok = band[0].text.split()[0] if band[0].text.split() else ""
        last_tok = band[-1].text.split()[-1] if band[-1].text.split() else ""
        return (
            _is_isolated_page_num_token(first_tok, allow_year_like=(max_dx >= 0.12))
            or _is_isolated_page_num_token(last_tok, allow_year_like=(max_dx >= 0.12))
        )

    min_edge_gap = max(0.012, 0.65 * med_h)

    def _band_adjacent_is_tabular_peer(band: Sequence[OCRLine], adj: Sequence[OCRLine], gap: float) -> bool:
        if not _band_is_horizontally_split(adj):
            return False
        if gap < min_edge_gap or _band_is_split_page_num_hf(adj):
            return True
        max_dx = _band_max_dx(band)
        first_tok = band[0].text.split()[0] if band[0].text.split() else ""
        last_tok = band[-1].text.split()[-1] if band[-1].text.split() else ""
        if _is_isolated_page_num_token(first_tok, allow_year_like=(max_dx >= 0.12)) and len(adj[0].text.split()) <= 2:
            return True
        if _is_isolated_page_num_token(last_tok, allow_year_like=(max_dx >= 0.12)) and len(adj[-1].text.split()) <= 2:
            return True
        return False

    def _band_is_direct_hf_member(idx: int, *, is_top: bool) -> bool:
        joined = band_joined[idx]
        if not joined or len(joined) > 280:
            return False
        return (
            _is_hf_boilerplate_line(joined)
            or _is_standalone_page_number_line(joined)
            or ((not is_top) and _is_bottom_furniture_line(joined))
            or _band_is_split_page_num_hf(bands[idx])
        )

    def _band_gap(idx_a: int, idx_b: int) -> float:
        lo, hi = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
        _, lo_y1 = _band_bounds(bands[lo])
        hi_y0, _ = _band_bounds(bands[hi])
        return max(0.0, hi_y0 - lo_y1)

    def _band_has_separated_edge_block(bi: int, *, is_top: bool, block_has_boilerplate: bool = False) -> bool:
        """Walk inward up to 4 contiguous HF-like bands from ``bi`` and verify margin gap ``>= min_edge_gap``."""
        step = 1 if is_top else -1
        cur = bi
        seen_boil = block_has_boilerplate or _is_hf_boilerplate_line(band_joined[bi])
        for _ in range(4):
            nxt = cur + step
            if nxt < 0 or nxt >= len(bands):
                return False
            if _band_gap(cur, nxt) >= min_edge_gap:
                return True
            nxt_joined = band_joined[nxt]
            if _band_is_direct_hf_member(nxt, is_top=is_top):
                if _is_hf_boilerplate_line(nxt_joined):
                    seen_boil = True
                cur = nxt
                continue
            if _is_publisher_companion_line(nxt_joined):
                nxt2 = nxt + step
                ahead_boil = (
                    0 <= nxt2 < len(bands)
                    and _band_gap(nxt, nxt2) < min_edge_gap
                    and _is_hf_boilerplate_line(band_joined[nxt2])
                )
                if seen_boil or ahead_boil:
                    cur = nxt
                    continue
            return False
        return False

    def _band_is_hf(bi: int, *, is_top: bool, edge_has_boilerplate: bool = False) -> bool:
        band = bands[bi]
        adj = bands[bi + 1] if is_top else bands[bi - 1]
        gap_to_body = _band_gap(bi, bi + 1 if is_top else bi - 1)
        joined = band_joined[bi]
        if not joined or len(joined) > 280:
            return False
        separated = _band_has_separated_edge_block(bi, is_top=is_top, block_has_boilerplate=edge_has_boilerplate)
        if (_is_hf_boilerplate_line(joined) or _is_standalone_page_number_line(joined)) and separated:
            return True
        if (not is_top) and _is_bottom_furniture_line(joined) and separated:
            return True
        if _band_is_split_page_num_hf(band) and not _band_adjacent_is_tabular_peer(band, adj, gap_to_body):
            return True
        if (
            is_top
            and gap_to_body >= min_edge_gap
            and not _band_is_horizontally_split(adj)
            and _is_text_paired_header_line(joined)
        ):
            return True
        if _is_publisher_companion_line(joined) and separated:
            # Allow a short publisher/imprint companion ONLY when tightly stacked with an explicit
            # copyright/ISSN/ISBN/license band on the same edge.
            step = 1 if is_top else -1
            prev_i = bi - step
            next_i = bi + step
            tight_prev_boil = (
                edge_has_boilerplate
                and 0 <= prev_i < len(bands)
                and _band_gap(bi, prev_i) < min_edge_gap
            )
            tight_next_boil = (
                0 <= next_i < len(bands)
                and _band_gap(bi, next_i) < min_edge_gap
                and _is_hf_boilerplate_line(band_joined[next_i])
            )
            if tight_prev_boil or tight_next_boil:
                return True
        return False

    top_cands: set[str] = set()
    bot_cands: set[str] = set()
    top_has_boilerplate = False
    bot_has_boilerplate = False

    if is_short_page:
        # Short chapter-end pages (span_y < 0.20, e.g. 2f6acb03_page_8 with span_y=0.108):
        # require >= 1.5 * med_h margin gap above/below a non-split adjacent band, accepting
        # either a strict 2-span split page-number header/footer OR a single-span non-display
        # explicit boilerplate / standalone page-number / bottom-furniture line.
        top_gap = _band_gap(0, 1)
        top_max_h_ok = max(max(0.004, ln.box.y1 - ln.box.y0) for ln in bands[0]) < 1.35 * med_h
        top_joined = band_joined[0]
        top_ok = (
            top_gap >= 1.5 * med_h
            and not _band_is_horizontally_split(bands[1])
            and (
                _band_is_split_page_num_hf(bands[0], strict_short=True)
                or (
                    not _band_is_horizontally_split(bands[0])
                    and top_max_h_ok
                    and (_is_hf_boilerplate_line(top_joined) or _is_standalone_page_number_line(top_joined))
                )
            )
        )
        if top_ok:
            top_cands.update(_band_norms(bands[0]))
            top_has_boilerplate = _is_hf_boilerplate_line(top_joined)

        bot_gap = _band_gap(len(bands) - 2, len(bands) - 1)
        bot_max_h_ok = max(max(0.004, ln.box.y1 - ln.box.y0) for ln in bands[-1]) < 1.35 * med_h
        bot_joined = band_joined[-1]
        bot_ok = (
            bot_gap >= 1.5 * med_h
            and not _band_is_horizontally_split(bands[-2])
            and (
                _band_is_split_page_num_hf(bands[-1], strict_short=True)
                or (
                    not _band_is_horizontally_split(bands[-1])
                    and bot_max_h_ok
                    and (
                        _is_hf_boilerplate_line(bot_joined)
                        or _is_standalone_page_number_line(bot_joined)
                        or _is_bottom_furniture_line(bot_joined)
                    )
                )
            )
        )
        if bot_ok:
            bot_cands.update(_band_norms(bands[-1]))
            bot_has_boilerplate = _is_hf_boilerplate_line(bot_joined)

        top_rejected = _band_norms(bands[1]) if top_ok else _band_norms(bands[0])
        bot_rejected = _band_norms(bands[-2]) if bot_ok else _band_norms(bands[-1])
        return _SpatialHFAnalysis(
            top_cands=top_cands,
            bot_cands=bot_cands,
            top_rejected=top_rejected,
            bot_rejected=bot_rejected,
            has_spatial_geometry=True,
            top_vetoed=not top_ok,
            bot_vetoed=not bot_ok,
            top_has_boilerplate=top_has_boilerplate,
            bot_has_boilerplate=bot_has_boilerplate,
        )

    top_limit_y = min_y + 0.22 * span_y
    top_body_bi = 0
    for bi in range(min(4, len(bands) - 1)):
        _, by1 = _band_bounds(bands[bi])
        if by1 > top_limit_y:
            break
        if _band_is_hf(bi, is_top=True, edge_has_boilerplate=top_has_boilerplate):
            top_cands.update(_band_norms(bands[bi]))
            if _is_hf_boilerplate_line(band_joined[bi]):
                top_has_boilerplate = True
            top_body_bi = bi + 1
        else:
            break

    bot_limit_y = max_y - 0.22 * span_y
    bot_body_bi = len(bands) - 1
    for bi in range(len(bands) - 1, max(0, len(bands) - 5), -1):
        by0, _ = _band_bounds(bands[bi])
        if by0 < bot_limit_y:
            break
        if _band_is_hf(bi, is_top=False, edge_has_boilerplate=bot_has_boilerplate):
            bot_cands.update(_band_norms(bands[bi]))
            if _is_hf_boilerplate_line(band_joined[bi]):
                bot_has_boilerplate = True
            bot_body_bi = bi - 1
        else:
            break

    top_gap0 = _band_gap(0, 1)
    bot_gap0 = _band_gap(len(bands) - 2, len(bands) - 1)
    top_rejected = _band_norms(bands[top_body_bi]) if 0 <= top_body_bi < len(bands) else set()
    bot_rejected = _band_norms(bands[bot_body_bi]) if 0 <= bot_body_bi < len(bands) else set()
    top_vetoed = (not top_cands) and (top_gap0 < min_edge_gap or _band_is_horizontally_split(bands[1]))
    bot_vetoed = (not bot_cands) and (bot_gap0 < min_edge_gap or _band_is_horizontally_split(bands[-2]))
    return _SpatialHFAnalysis(
        top_cands=top_cands,
        bot_cands=bot_cands,
        top_rejected=top_rejected,
        bot_rejected=bot_rejected,
        has_spatial_geometry=True,
        top_vetoed=top_vetoed,
        bot_vetoed=bot_vetoed,
        top_has_boilerplate=top_has_boilerplate,
        bot_has_boilerplate=bot_has_boilerplate,
    )


def _extract_spatial_hf_candidates(
    vision_lines: Sequence[OCRLine],
    *,
    line_rotation_cw: int = 0,
) -> tuple[set[str], set[str]]:
    """Identify normalized top running-header and bottom running-footer texts from spatial page bands."""
    sp = _analyze_spatial_hf_candidates(
        vision_lines,
        line_rotation_cw=line_rotation_cw,
    )
    return sp.top_cands, sp.bot_cands


def _matches_spatial_candidate(line_norm: str, candidates: set[str]) -> bool:
    if not line_norm or not candidates:
        return False
    if line_norm in candidates:
        return True
    line_toks = line_norm.split()
    if not line_toks:
        return False
    line_compact = "".join(line_toks)
    line_set = set(line_toks)
    for cand in candidates:
        cand_toks = cand.split()
        if not cand_toks:
            continue
        if len(line_compact) >= 4 and line_compact == "".join(cand_toks):
            return True
        cand_set = set(cand_toks)
        overlap = len(line_set & cand_set)
        if overlap == 0:
            continue
        if (overlap / float(len(line_set))) >= 0.80 and (overlap / float(len(cand_set))) >= 0.65:
            return True
        if line_norm in cand and len(line_toks) >= 2 and (len(line_toks) / float(len(cand_toks))) >= 0.50:
            return True
    return False


def strip_running_headers_footers(
    markdown_text: str,
    *,
    vision_lines: Sequence[OCRLine] | None = None,
    line_rotation_cw: int = 0,
    dropped: list[str] | None = None,
    pre_reflow: bool = False,
) -> str:
    """Strip likely running page headers and footers from leading/trailing OCR Markdown edges.

    Preserves tables, code fences, display math, equation numbers `(2)`, titles without running
    page-number markers, and body prose. Never empties a non-empty document. When ``dropped`` is
    given, every removed line is appended to it in page order: the stripped furniture (GPO
    authentication stamps, page numbers, footer URLs) is provenance signal for downstream
    consumers, so callers surface it in result metadata instead of destroying it (fs-61uu audit).
    """
    if not markdown_text or not markdown_text.strip():
        return markdown_text

    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    n = len(lines)
    protected = [False] * n
    in_fence: tuple[str, int] | None = None
    in_math = False
    for i, raw in enumerate(lines):
        st = raw.strip()
        if st.startswith(("```", "~~~")):
            marker = "```" if st.startswith("```") else "~~~"
            if in_fence is None:
                in_fence = (marker, len(st) - len(st.lstrip(marker[0])))
            elif marker == in_fence[0] and st.strip(marker[0]).strip() == "":
                in_fence = None
            protected[i] = True
            continue
        if in_fence is not None:
            protected[i] = True
            continue
        if st.startswith("$$") or st.startswith(r"\[") or st.endswith(r"\]"):
            if st == "$$" or (st.startswith("$$") and not st[2:].rstrip().endswith("$$")):
                in_math = not in_math
            protected[i] = True
            continue
        if in_math:
            protected[i] = True
            continue
        if st.startswith("|") or st.lower().startswith(("<table", "</table", "<tr", "<td", "<th", "<img")):
            protected[i] = True
            continue
        if _EQUATION_NUM_ONLY_RE.match(st) or (
            ("\\frac" in st or "\\sum" in st or "\\int" in st or "=" in st) and not _is_hf_boilerplate_line(st)
        ):
            protected[i] = True

    ne_indices = [i for i, raw in enumerate(lines) if raw.strip()]
    if len(ne_indices) <= 1:
        return markdown_text

    if vision_lines:
        sp = _analyze_spatial_hf_candidates(vision_lines, line_rotation_cw=line_rotation_cw)
        top_spatial = sp.top_cands
        bot_spatial = sp.bot_cands
        top_rejected = sp.top_rejected
        bot_rejected = sp.bot_rejected
        has_spatial_geometry = sp.has_spatial_geometry
        top_vetoed = sp.top_vetoed
        bot_vetoed = sp.bot_vetoed
        top_has_boilerplate = sp.top_has_boilerplate
        bot_has_boilerplate = sp.bot_has_boilerplate
    else:
        top_spatial, bot_spatial = set(), set()
        top_rejected, bot_rejected = set(), set()
        has_spatial_geometry = False
        top_vetoed = False
        bot_vetoed = False
        top_has_boilerplate = False
        bot_has_boilerplate = False

    drop_mask = [False] * n

    def _clean_edge(raw_line: str) -> str:
        s = raw_line.strip()
        while True:
            nxt = _MD_DECOR_EDGE_RE.sub("", s).strip()
            if nxt == s:
                break
            s = nxt
        return s.strip("*_`~").strip()

    # Strip stacked top-edge GPO authentication stamp sequence when body text follows.
    top_start_pos = 0
    for cand_k in (4, 3):
        if len(ne_indices) > cand_k and not any(protected[ne_indices[p]] for p in range(cand_k)):
            joined_top = " ".join(_clean_edge(lines[ne_indices[p]]) for p in range(cand_k)).strip()
            if _GPO_AUTH_BLOCK_RE.match(joined_top):
                for p in range(cand_k):
                    drop_mask[ne_indices[p]] = True
                top_start_pos = cand_k
                break

    # Scan top edge inward (max 4 non-empty lines after badge); stop as soon as a kept body line is hit.
    for pos, idx in enumerate(ne_indices[top_start_pos : top_start_pos + 4]):
        if protected[idx]:
            break
        clean = _clean_edge(lines[idx])
        norm = _norm_hf_cmp(clean)
        if _matches_spatial_candidate(norm, top_spatial) or (
            pre_reflow
            and not _matches_spatial_candidate(norm, top_rejected)
            and (
                _matches_spatial_candidate(norm, bot_spatial)
                or (bot_has_boilerplate and _is_hf_boilerplate_line(clean))
            )
        ):
            is_hit = True
        else:
            top_line_vetoed = has_spatial_geometry and (
                top_vetoed
                or _matches_spatial_candidate(norm, top_rejected)
                or pre_reflow
            )
            if top_line_vetoed:
                is_hit = False
            else:
                is_hit = (
                    _is_hf_boilerplate_line(clean)
                    or _is_standalone_page_number_line(clean)
                    or _is_text_paired_header_line(clean, raw_line=lines[idx])
                )
        if is_hit:
            drop_mask[idx] = True
        else:
            break

    # Scan bottom edge inward (max 5 non-empty lines); stop as soon as a kept body line is hit.
    for idx in reversed(ne_indices[-5:]):
        if drop_mask[idx]:
            continue
        if protected[idx]:
            break
        clean = _clean_edge(lines[idx])
        norm = _norm_hf_cmp(clean)
        # Do not drop numbered bibliography items in References sections unless explicit copyright/ISSN stamp.
        is_ref_entry = bool(re.match(r"^(?:\[\d+\]|\d+\.\s+[A-Z])", clean))
        if (not is_ref_entry and _matches_spatial_candidate(norm, bot_spatial)) or (
            pre_reflow
            and not _matches_spatial_candidate(norm, bot_rejected)
            and (
                (not is_ref_entry and _matches_spatial_candidate(norm, top_spatial))
                or (top_has_boilerplate and _is_hf_boilerplate_line(clean))
            )
        ):
            is_hit = True
        else:
            bot_line_vetoed = has_spatial_geometry and (
                bot_vetoed
                or _matches_spatial_candidate(norm, bot_rejected)
                or pre_reflow
            )
            if bot_line_vetoed:
                is_hit = False
            else:
                is_hit = (
                    _is_hf_boilerplate_line(clean)
                    or _is_standalone_page_number_line(clean)
                    or (not is_ref_entry and _is_bottom_furniture_line(clean))
                )
        if is_hit:
            drop_mask[idx] = True
        else:
            break

    kept = [raw for i, raw in enumerate(lines) if not drop_mask[i]]
    # Never delete every line of a non-empty transcription.
    if not any(ln.strip() for ln in kept):
        return markdown_text
    if dropped is not None:
        dropped.extend(lines[i].strip() for i in range(n) if drop_mask[i])
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


_MULTIPAGE_SECTION_TITLE_RE = re.compile(
    r"^(?:(?:section|chapter|part|article|appendix|table|figure|fig\.|schedule|exhibit|attachment|enclosure)\b"
    r"|\d+(?:\.\d+)*\.?\s+\S)",
    re.IGNORECASE,
)
_MULTIPAGE_HTML_TBL_PREFIXES = (
    "<table",
    "</table",
    "<thead",
    "</thead",
    "<tbody",
    "</tbody",
    "<tr",
    "</tr",
    "<th",
    "</th",
    "<td",
    "</td",
    "<img",
)


def _extract_multipage_spatial_edge_norms(
    vision_lines: Sequence[OCRLine],
    *,
    line_rotation_cw: int = 0,
) -> tuple[set[str], set[str]]:
    """Extract normalized top/bottom spatial margin band texts for cross-page repetition matching.

    Rejects large-font display titles (`max_h >= 1.35 * med_h`) and multi-column table header bands
    (`>= 3` horizontally separated cells) so titles and repeated table headers are never stripped.
    """
    if not vision_lines:
        return set(), set()
    rot = int(line_rotation_cw) % 360
    oriented: list[OCRLine] = []
    for ln in vision_lines:
        txt = strip_invisible(str(getattr(ln, "text", "") or "")).strip()
        if not txt:
            continue
        b = getattr(ln, "box", None)
        if b is None:
            continue
        clipped = clip_box(b)
        if clipped is None:
            continue
        rx0, ry0, rx1, ry1 = rotate_box_normalized(clipped, rot)
        oriented.append(OCRLine(text=txt, box=OCRBox(rx0, ry0, rx1, ry1), confidence=float(getattr(ln, "confidence", 1.0))))
    if len(oriented) < 3:
        return set(), set()

    heights = [max(0.004, ln.box.y1 - ln.box.y0) for ln in oriented]
    med_h = float(np.median(np.asarray(heights, dtype=np.float32)))
    min_y = min(ln.box.y0 for ln in oriented)
    max_y = max(ln.box.y1 for ln in oriented)
    span_y = max_y - min_y
    if span_y < 0.20:
        return set(), set()

    oriented.sort(key=lambda ln: (0.5 * (ln.box.y0 + ln.box.y1), ln.box.x0))
    bands: list[list[OCRLine]] = []
    for ln in oriented:
        cy = 0.5 * (ln.box.y0 + ln.box.y1)
        if bands:
            anchor = bands[-1][0]
            acy = 0.5 * (anchor.box.y0 + anchor.box.y1)
            y_tol = max(0.008, 0.55 * min(max(0.004, anchor.box.height), max(0.004, ln.box.height)))
            if abs(cy - acy) <= y_tol:
                bands[-1].append(ln)
                continue
        bands.append([ln])
    if len(bands) < 3:
        return set(), set()

    for band in bands:
        band.sort(key=lambda ln: ln.box.x0)

    def _band_ok_for_multipage(band: Sequence[OCRLine]) -> bool:
        max_h = max(ln.box.height for ln in band)
        if max_h >= 1.35 * med_h:
            return False
        if len(band) >= 3:
            sep_cells = sum(1 for j in range(1, len(band)) if band[j].box.x0 > band[j - 1].box.x1 + 0.015) + 1
            if sep_cells >= 3:
                return False
        return True

    top_norms: set[str] = set()
    bot_norms: set[str] = set()
    top_limit_y = max(0.16, min_y + 0.16 * span_y)
    for bi in range(min(2, len(bands) - 1)):
        by1 = max(ln.box.y1 for ln in bands[bi])
        if by1 > top_limit_y:
            break
        if _band_ok_for_multipage(bands[bi]):
            joined = _norm_hf_cmp(" ".join(ln.text for ln in bands[bi]))
            if joined:
                top_norms.add(joined)
            for ln in bands[bi]:
                sn = _norm_hf_cmp(ln.text)
                if sn:
                    top_norms.add(sn)

    bot_limit_y = min(0.84, max_y - 0.16 * span_y)
    for bi in range(len(bands) - 1, max(0, len(bands) - 3), -1):
        by0 = min(ln.box.y0 for ln in bands[bi])
        if by0 < bot_limit_y:
            break
        if _band_ok_for_multipage(bands[bi]):
            joined = _norm_hf_cmp(" ".join(ln.text for ln in bands[bi]))
            if joined:
                bot_norms.add(joined)
            for ln in bands[bi]:
                sn = _norm_hf_cmp(ln.text)
                if sn:
                    bot_norms.add(sn)

    return top_norms, bot_norms


def _build_hf_protected_mask(lines: Sequence[str]) -> tuple[list[bool], list[bool]]:
    """Return `(protected_mask, table_line_mask)` for a page split into lines."""
    n = len(lines)
    protected = [False] * n
    is_table = [False] * n
    in_fence: tuple[str, int] | None = None
    in_math = False
    for i, raw in enumerate(lines):
        st = raw.strip()
        if st.startswith(("```", "~~~")):
            marker = "```" if st.startswith("```") else "~~~"
            if in_fence is None:
                in_fence = (marker, len(st) - len(st.lstrip(marker[0])))
            elif marker == in_fence[0] and st.strip(marker[0]).strip() == "":
                in_fence = None
            protected[i] = True
            continue
        if in_fence is not None:
            protected[i] = True
            continue
        if st.startswith("$$") or st.startswith(r"\[") or st.endswith(r"\]"):
            if st == "$$" or (st.startswith("$$") and not st[2:].rstrip().endswith("$$")):
                in_math = not in_math
            protected[i] = True
            continue
        if in_math:
            protected[i] = True
            continue
        if st.startswith("|") or "|" in st or st.lower().startswith(_MULTIPAGE_HTML_TBL_PREFIXES):
            protected[i] = True
            is_table[i] = True
            continue
        if _EQUATION_NUM_ONLY_RE.match(st) or (
            ("\\frac" in st or "\\sum" in st or "\\int" in st or "=" in st) and not _is_hf_boilerplate_line(st)
        ):
            protected[i] = True
    return protected, is_table


def _clean_hf_edge_line(raw_line: str) -> str:
    s = strip_invisible(raw_line).strip()
    while True:
        nxt = _MD_DECOR_EDGE_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    return s.strip("*_`~").strip()


def _is_eligible_multipage_hf_text(clean: str, norm: str) -> bool:
    """Return True iff `clean` can safely participate in cross-page running header/footer matching."""
    if not clean or not norm or len(clean) > 160 or "|" in clean:
        return False
    if sum(1 for c in clean if c.isalpha()) < 4:
        return False
    if len(re.split(r"\s{3,}", clean)) >= 3:
        return False
    if _MULTIPAGE_SECTION_TITLE_RE.match(clean):
        return False
    return True


def strip_multipage_headers_footers(
    pages: Sequence[str],
    *,
    vision_lines_by_page: Sequence[Sequence[OCRLine] | None] | None = None,
    min_pages: int = 3,
    min_fraction: float = 0.5,
    dropped_by_page: list[list[str]] | None = None,
) -> list[str]:
    """Strip unnumbered running headers and footers repeated across a multi-page document.

    Matches normalized top/bottom edge lines repeated on `>= min_pages` pages or `>= min_fraction`
    of pages (strictly no-op when `len(pages) < 3`). Guards against stripping repeated table headers
    (`<table>`, `<thead>`, GFM pipes, multi-column headers, captions preceding tables), numbered or
    structural section titles, large-font display titles (when spatial boxes are available), and
    unique printed page codes. Never empties a non-empty page. When ``dropped_by_page`` is given
    it is reset to one list per page holding that page's removed lines in order, so callers can
    surface stripped furniture as metadata instead of destroying it (fs-61uu audit).
    """
    n_pages = len(pages)
    if dropped_by_page is not None:
        dropped_by_page[:] = [[] for _ in range(n_pages)]
    if n_pages < 3:
        return list(pages)

    parsed_lines: list[list[str]] = []
    ne_by_page: list[list[int]] = []
    prot_by_page: list[list[bool]] = []
    tbl_by_page: list[list[bool]] = []
    spatial_by_page: list[tuple[set[str], set[str]] | None] = []

    top_counts: dict[str, int] = {}
    bot_counts: dict[str, int] = {}

    for p_idx, page_text in enumerate(pages):
        lines = (page_text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
        parsed_lines.append(lines)
        ne = [i for i, raw in enumerate(lines) if raw.strip()]
        ne_by_page.append(ne)
        prot, is_tbl = _build_hf_protected_mask(lines)
        prot_by_page.append(prot)
        tbl_by_page.append(is_tbl)

        vlines = (
            vision_lines_by_page[p_idx]
            if (vision_lines_by_page is not None and p_idx < len(vision_lines_by_page))
            else None
        )
        sp_pair = _extract_multipage_spatial_edge_norms(vlines) if vlines else None
        spatial_by_page.append(sp_pair)

        if len(ne) <= 1:
            continue

        page_top_seen: set[str] = set()
        for pos, idx in enumerate(ne[:2]):
            if prot[idx]:
                break
            # Guard captions/column headers immediately preceding a table
            next_ne = ne[pos + 1] if (pos + 1 < len(ne)) else None
            if next_ne is not None and is_tbl[next_ne]:
                break
            clean = _clean_hf_edge_line(lines[idx])
            norm = _norm_hf_cmp(clean)
            if not _is_eligible_multipage_hf_text(clean, norm):
                break
            if sp_pair is not None and not _matches_spatial_candidate(norm, sp_pair[0]):
                break
            page_top_seen.add(norm)
        for norm in page_top_seen:
            top_counts[norm] = top_counts.get(norm, 0) + 1

        page_bot_seen: set[str] = set()
        for idx in reversed(ne[-2:]):
            if prot[idx]:
                break
            clean = _clean_hf_edge_line(lines[idx])
            norm = _norm_hf_cmp(clean)
            if not _is_eligible_multipage_hf_text(clean, norm):
                break
            if sp_pair is not None and not _matches_spatial_candidate(norm, sp_pair[1]):
                break
            page_bot_seen.add(norm)
        for norm in page_bot_seen:
            bot_counts[norm] = bot_counts.get(norm, 0) + 1

    eff_min_pages = max(2, int(min_pages))
    eff_min_frac = max(0.0, float(min_fraction))
    top_repeated = {
        norm
        for norm, cnt in top_counts.items()
        if cnt >= eff_min_pages or (cnt >= 2 and (cnt / float(n_pages)) >= eff_min_frac)
    }
    bot_repeated = {
        norm
        for norm, cnt in bot_counts.items()
        if cnt >= eff_min_pages or (cnt >= 2 and (cnt / float(n_pages)) >= eff_min_frac)
    }
    if not top_repeated and not bot_repeated:
        return list(pages)

    out_pages: list[str] = []
    for p_idx, page_text in enumerate(pages):
        lines = parsed_lines[p_idx]
        ne = ne_by_page[p_idx]
        if len(ne) <= 1:
            out_pages.append(page_text)
            continue
        prot = prot_by_page[p_idx]
        is_tbl = tbl_by_page[p_idx]
        sp_pair = spatial_by_page[p_idx]
        drop_mask = [False] * len(lines)

        for pos, idx in enumerate(ne[:2]):
            if prot[idx]:
                break
            next_ne = ne[pos + 1] if (pos + 1 < len(ne)) else None
            if next_ne is not None and is_tbl[next_ne]:
                break
            clean = _clean_hf_edge_line(lines[idx])
            norm = _norm_hf_cmp(clean)
            if not _is_eligible_multipage_hf_text(clean, norm):
                break
            if sp_pair is not None and not _matches_spatial_candidate(norm, sp_pair[0]):
                break
            if norm in top_repeated:
                drop_mask[idx] = True
            else:
                break

        for idx in reversed(ne[-2:]):
            if drop_mask[idx]:
                continue
            if prot[idx]:
                break
            clean = _clean_hf_edge_line(lines[idx])
            norm = _norm_hf_cmp(clean)
            if not _is_eligible_multipage_hf_text(clean, norm):
                break
            if sp_pair is not None and not _matches_spatial_candidate(norm, sp_pair[1]):
                break
            if norm in bot_repeated:
                drop_mask[idx] = True
            else:
                break

        if not any(drop_mask):
            out_pages.append(page_text)
            continue
        kept = [raw for i, raw in enumerate(lines) if not drop_mask[i]]
        if not any(ln.strip() for ln in kept):
            out_pages.append(page_text)
            continue
        if dropped_by_page is not None:
            dropped_by_page[p_idx] = [lines[i].strip() for i in range(len(lines)) if drop_mask[i]]
        while kept and not kept[0].strip():
            kept.pop(0)
        while kept and not kept[-1].strip():
            kept.pop()
        out_pages.append("\n".join(kept))

    return out_pages


def normalize_faded_scan_image(
    source: str | Path | Image.Image | np.ndarray,
    *,
    white_target: float = 248.0,
) -> tuple[Image.Image, dict[str, Any] | None]:
    """Normalize low-contrast faded archival scans or gray-paper scans without touching clean pages or photos.

    Strictly skips small cropped tables (`FinTabNet`), camera photos (`CORD-v2`), high-chroma slides/charts,
    and clean digital pages. Preserves subtle stroke anti-aliasing via local background equalization + gentle
    contrast stretch (never hard binary thresholding).
    """
    from PIL import Image as _PILImage
    from PIL import ImageFilter as _PILImageFilter

    from .apple_vision import is_likely_camera_photo

    img = load_image(source)
    passthrough_img = source if (isinstance(source, _PILImage.Image) and source.size == img.size and source.mode == "RGB") else img
    w, h = img.size
    if min(w, h) < 350 or (w * h) < 200_000:
        return passthrough_img, None
    if is_likely_camera_photo(img):
        return passthrough_img, None

    raw = np.asarray(img, dtype=np.uint8)
    step = max(1, max(h, w) // 256)
    sub = raw[::step, ::step, :3].astype(np.float32)
    y_sub = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    chroma = np.max(sub, axis=2) - np.min(sub, axis=2)
    ch75 = float(np.percentile(chroma, 75))
    if ch75 > 80.0:
        return passthrough_img, None

    sh, sw = y_sub.shape
    bw = max(2, int(round(min(sh, sw) * 0.04)))
    border = np.concatenate(
        [
            y_sub[:bw, :].ravel(),
            y_sub[-bw:, :].ravel(),
            y_sub[bw:-bw, :bw].ravel(),
            y_sub[bw:-bw, -bw:].ravel(),
        ]
    )
    center = y_sub[bw:-bw, bw:-bw] if (sh > 2 * bw and sw > 2 * bw) else y_sub
    p005, p02, p05, p50, p99 = (float(v) for v in np.percentile(y_sub, [0.5, 2.0, 5.0, 50.0, 99.0]))
    b50 = float(np.median(border))
    c50 = float(np.median(center))

    is_aged_faded = (p02 >= 50.0) and (p50 <= 235.0) and (p99 <= 245.0) and ((p99 - p005) < 175.0)
    is_faint_pencil = (p005 >= 75.0) and (p02 <= 175.0) and (p05 <= 235.0) and (p99 < 253.5) and ((p99 - p005) < 170.0)
    is_dark_paper = (b50 >= 225.0) and (120.0 <= c50 <= 205.0) and (p02 >= 30.0)

    if not (is_aged_faded or is_faint_pencil or is_dark_paper):
        return passthrough_img, None

    reason = "dark_paper" if is_dark_paper else ("aged_faded" if is_aged_faded else "faint_pencil")
    arr_f = raw.astype(np.float32)

    # Local paper illumination equalization when background is dark or unevenly shaded.
    if is_dark_paper or p50 < 238.0 or (p99 - p50) >= 20.0:
        bg_long = 256
        scale = float(bg_long) / float(max(w, h))
        bg_w = max(32, int(round(w * scale)))
        bg_h = max(32, int(round(h * scale)))
        gray_small = img.convert("L").resize((bg_w, bg_h), _PILImage.Resampling.BILINEAR)
        # MaxFilter traces local bright paper level over thick ink strokes; GaussianBlur smooths tile edges.
        env_small = gray_small.filter(_PILImageFilter.MaxFilter(size=15)).filter(_PILImageFilter.GaussianBlur(radius=8))
        env_full = env_small.resize((w, h), _PILImage.Resampling.BICUBIC)
        bg = np.maximum(np.asarray(env_full, dtype=np.float32), 105.0)
        gain = np.clip(float(white_target) / bg, 0.85, 2.20)[:, :, None]
        arr_f = np.clip(arr_f * gain, 0.0, 255.0)

    y_eq = 0.299 * arr_f[::step, ::step, 0] + 0.587 * arr_f[::step, ::step, 1] + 0.114 * arr_f[::step, ::step, 2]
    lo = float(np.percentile(y_eq, 0.3))
    hi = float(np.percentile(y_eq, 96.0))
    hi_eff = max(210.0, hi)
    lo_eff = max(12.0, min(lo, hi_eff - 32.0))
    inv_span = 1.0 / max(1.0, hi_eff - lo_eff)
    norm01 = np.clip((arr_f - lo_eff) * inv_span, 0.0, 1.0)
    # Mild gamma > 1 deepens faint ink strokes slightly while keeping bright paper clean.
    stretched = np.clip(np.power(norm01, 1.12) * 255.0, 0.0, 255.0).astype(np.uint8)
    out_img = _PILImage.fromarray(stretched, mode="RGB")
    meta = {
        "applied": True,
        "reason": reason,
        "p005": round(p005, 1),
        "p50": round(p50, 1),
        "p99": round(p99, 1),
    }
    return out_img, meta


def estimate_scan_skew_angle(
    source: str | Path | Image.Image | np.ndarray,
    *,
    max_angle_deg: float = 5.0,
    coarse_step_deg: float = 0.5,
    fine_step_deg: float = 0.1,
    max_dim: int = 800,
    min_edge_px: int = 350,
    min_pixels: int = 200_000,
    max_chroma_p75: float = 60.0,
    min_bg_luma: float = 160.0,
    min_contrast: float = 20.0,
    max_ink_points: int = 40_000,
) -> dict[str, Any]:
    """Estimate sub-degree archival scan skew via pure-NumPy sparse-Radon projection energy.

    Evaluates both horizontal and vertical projection derivative energy across
    `[-max_angle_deg, +max_angle_deg]` so upright (`0`/`180` deg) and sideways (`90`/`270` deg)
    scans produce identical CCW deskew rotation angles (`PIL.Image.rotate(angle_deg)`).
    Zero MLX dependencies.
    """
    from PIL import Image as _PILImage

    img = load_image(source)
    w0, h0 = img.size
    if min(w0, h0) < int(min_edge_px) or (w0 * h0) < int(min_pixels):
        return {
            "angle_deg": 0.0,
            "axis": "none",
            "energy_gain": 0.0,
            "peak_to_median": 0.0,
            "eligible": False,
            "reason": "too_small",
        }

    raw = np.asarray(img, dtype=np.uint8)
    if raw.ndim == 3 and raw.shape[2] >= 3:
        c_step = max(1, max(w0, h0) // 256)
        sub_rgb = raw[::c_step, ::c_step, :3].astype(np.float32)
        chroma = np.max(sub_rgb, axis=2) - np.min(sub_rgb, axis=2)
        ch75 = float(np.percentile(chroma, 75))
        if ch75 > float(max_chroma_p75):
            return {
                "angle_deg": 0.0,
                "axis": "none",
                "energy_gain": 0.0,
                "peak_to_median": 0.0,
                "eligible": False,
                "reason": "high_chroma",
            }

    gray = img.convert("L")
    sc = min(1.0, float(max_dim) / float(max(w0, h0)))
    sw = max(64, int(round(w0 * sc)))
    sh = max(64, int(round(h0 * sc)))
    small = gray.resize((sw, sh), _PILImage.Resampling.BILINEAR) if sc < 1.0 else gray
    arr = np.asarray(small, dtype=np.float32)

    bg = float(np.percentile(arr, 85))
    lo = float(np.percentile(arr, 2))
    if bg < float(min_bg_luma):
        return {
            "angle_deg": 0.0,
            "axis": "none",
            "energy_gain": 0.0,
            "peak_to_median": 0.0,
            "eligible": False,
            "reason": "dark_background",
        }
    if (bg - lo) < float(min_contrast):
        return {
            "angle_deg": 0.0,
            "axis": "none",
            "energy_gain": 0.0,
            "peak_to_median": 0.0,
            "eligible": False,
            "reason": "low_contrast",
        }

    thresh = bg - max(18.0, 0.25 * (bg - lo))
    ink = np.clip((thresh - arr) / max(1.0, thresh - lo), 0.0, 1.0)
    my = max(2, int(sh * 0.03))
    mx = max(2, int(sw * 0.03))
    core = ink[my:-my, mx:-mx] if (sh > 2 * my + 8 and sw > 2 * mx + 8) else ink
    ch, cw = core.shape

    nz_y, nz_x = np.nonzero(core > 0.15)
    if len(nz_y) < 100:
        return {
            "angle_deg": 0.0,
            "axis": "none",
            "energy_gain": 0.0,
            "peak_to_median": 0.0,
            "eligible": False,
            "reason": "insufficient_ink",
        }
    nz_w = core[nz_y, nz_x]
    cap = max(1000, int(max_ink_points))
    if len(nz_y) > cap:
        stride = max(1, len(nz_y) // cap)
        nz_y = nz_y[::stride]
        nz_x = nz_x[::stride]
        nz_w = nz_w[::stride]

    yc = nz_y.astype(np.float32) - 0.5 * float(ch - 1)
    xc = nz_x.astype(np.float32) - 0.5 * float(cw - 1)
    max_ang = max(0.5, float(max_angle_deg))
    c_step_deg = max(0.1, float(coarse_step_deg))
    f_step_deg = max(0.02, min(c_step_deg, float(fine_step_deg)))
    max_rad = math.radians(max_ang)

    pad_h = int(math.ceil(0.5 * float(cw) * math.sin(max_rad))) + 4
    pad_w = int(math.ceil(0.5 * float(ch) * math.sin(max_rad))) + 4
    nb_h = ch + 2 * pad_h
    nb_w = cw + 2 * pad_w
    off_h = 0.5 * float(nb_h - 1)
    off_w = 0.5 * float(nb_w - 1)

    def _score_radon(deg: float) -> tuple[float, float]:
        rad = math.radians(deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        yi = np.clip(np.rint((-xc * sin_a + yc * cos_a) + off_h).astype(np.int32), 0, nb_h - 1)
        xi = np.clip(np.rint((xc * cos_a + yc * sin_a) + off_w).astype(np.int32), 0, nb_w - 1)
        hp = np.bincount(yi, weights=nz_w, minlength=nb_h)
        vp = np.bincount(xi, weights=nz_w, minlength=nb_w)
        return float(np.mean(np.diff(hp) ** 2)), float(np.mean(np.diff(vp) ** 2))

    h0_e, v0_e = _score_radon(0.0)
    n_coarse_half = max(1, int(round(max_ang / c_step_deg)))
    coarse_angles = [round(i * c_step_deg, 4) for i in range(-n_coarse_half, n_coarse_half + 1) if abs(i * c_step_deg) <= max_ang + 1e-6]
    if 0.0 not in coarse_angles:
        coarse_angles.append(0.0)
        coarse_angles.sort()

    coarse_h: list[float] = []
    coarse_v: list[float] = []
    best_h = (h0_e, 0.0)
    best_v = (v0_e, 0.0)
    for a in coarse_angles:
        he, ve = (h0_e, v0_e) if abs(a) < 1e-9 else _score_radon(a)
        coarse_h.append(he)
        coarse_v.append(ve)
        if he > best_h[0]:
            best_h = (he, a)
        if ve > best_v[0]:
            best_v = (ve, a)

    if best_h[0] >= best_v[0]:
        axis = "H"
        base0 = h0_e
        c_ang = best_h[1]
        med_c = float(np.median(np.asarray(coarse_h, dtype=np.float64)))
    else:
        axis = "V"
        base0 = v0_e
        c_ang = best_v[1]
        med_c = float(np.median(np.asarray(coarse_v, dtype=np.float64)))

    fine_lo = max(-max_ang, c_ang - c_step_deg)
    fine_hi = min(max_ang, c_ang + c_step_deg)
    n_fine = max(1, int(round((fine_hi - fine_lo) / f_step_deg)))
    fine_angles = [round(fine_lo + k * f_step_deg, 4) for k in range(n_fine + 1)]
    if fine_lo <= 0.0 <= fine_hi and all(abs(a) > 1e-9 for a in fine_angles):
        fine_angles.append(0.0)

    best_f = (base0, 0.0)
    for a in fine_angles:
        if abs(a) > max_ang + 1e-6:
            continue
        he, ve = (h0_e, v0_e) if abs(a) < 1e-9 else _score_radon(a)
        val = he if axis == "H" else ve
        if val > best_f[0]:
            best_f = (val, a)

    best_angle = 0.0 if abs(best_f[1]) < 1e-9 else round(float(best_f[1]), 2)
    energy_gain = (best_f[0] / max(1e-12, base0)) - 1.0
    peak_to_median = best_f[0] / max(1e-12, med_c)
    return {
        "angle_deg": best_angle,
        "axis": axis,
        "energy_gain": round(float(energy_gain), 4),
        "peak_to_median": round(float(peak_to_median), 2),
        "eligible": True,
        "reason": "ok",
    }


def deskew_archival_scan_image(
    source: str | Path | Image.Image | np.ndarray,
    *,
    min_angle_deg: float = 0.35,
    max_angle_deg: float = 5.0,
    min_energy_gain: float = 0.35,
    min_peak_to_median: float = 2.0,
    coarse_step_deg: float = 0.5,
    fine_step_deg: float = 0.1,
    max_dim: int = 800,
    min_edge_px: int = 350,
    min_pixels: int = 200_000,
    max_chroma_p75: float = 60.0,
    expand: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Gated sub-degree archival scan deskew leaving 0-degree digital pages byte-identical.

    Applies bicubic rotation with paper-background fill only when an eligible light-background
    page exhibits a sharp, interior sub-degree projection peak (`min_angle_deg <= |angle| < max_angle_deg`,
    `energy_gain >= min_energy_gain`, `peak_to_median >= min_peak_to_median`). Zero MLX dependencies.
    """
    from PIL import Image as _PILImage

    img = load_image(source)
    passthrough = (
        source
        if (isinstance(source, _PILImage.Image) and source.size == img.size and source.mode == "RGB")
        else img
    )
    est = estimate_scan_skew_angle(
        img,
        max_angle_deg=max_angle_deg,
        coarse_step_deg=coarse_step_deg,
        fine_step_deg=fine_step_deg,
        max_dim=max_dim,
        min_edge_px=min_edge_px,
        min_pixels=min_pixels,
        max_chroma_p75=max_chroma_p75,
    )
    if not est.get("eligible"):
        return passthrough, {
            "applied": False,
            "method": "subdegree_projection",
            "reason": str(est.get("reason", "ineligible")),
            "angle_deg": 0.0,
        }

    angle = float(est["angle_deg"])
    gain = float(est["energy_gain"])
    p2m = float(est["peak_to_median"])
    axis = str(est["axis"])

    def _skip(reason: str) -> tuple[Image.Image, dict[str, Any]]:
        return passthrough, {
            "applied": False,
            "method": "subdegree_projection",
            "reason": reason,
            "angle_deg": angle,
            "axis": axis,
            "energy_gain": gain,
            "peak_to_median": p2m,
        }

    if abs(angle) < float(min_angle_deg):
        return _skip("below_min_angle")
    if abs(angle) >= float(max_angle_deg) - 1e-6:
        return _skip("angle_at_boundary")
    if gain < float(min_energy_gain):
        return _skip("low_energy_gain")
    if p2m < float(min_peak_to_median):
        return _skip("weak_peak")

    arr_rgb = np.asarray(img, dtype=np.uint8)
    step = max(1, max(img.size) // 256)
    sub = arr_rgb[::step, ::step, :3]
    fill_rgb = tuple(int(round(float(np.percentile(sub[:, :, c], 85)))) for c in range(3))
    rotated = img.rotate(
        angle,
        resample=_PILImage.Resampling.BICUBIC,
        expand=bool(expand),
        fillcolor=fill_rgb,
    )
    return rotated, {
        "applied": True,
        "method": "subdegree_projection",
        "angle_deg": angle,
        "axis": axis,
        "energy_gain": gain,
        "peak_to_median": p2m,
        "fill_rgb": list(fill_rgb),
        "orig_size": list(img.size),
        "out_size": list(rotated.size),
    }


def compute_adaptive_render_dpi(
    width_pt: float,
    height_pt: float,
    *,
    dpi: int = 300,
    max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
    min_dpi: int = 36,
) -> int:
    """Clamp `dpi` down to keep rendered page pixels within `max_pixels`, flooring at `min_dpi`."""
    target_dpi = int(dpi)
    if max_pixels is None or max_pixels <= 0 or width_pt <= 0.0 or height_pt <= 0.0 or target_dpi <= 0:
        return target_dpi
    raw_px = (float(width_pt) * target_dpi / 72.0) * (float(height_pt) * target_dpi / 72.0)
    if raw_px <= float(max_pixels):
        return target_dpi
    scaled = int(math.floor(target_dpi * math.sqrt(float(max_pixels) / raw_px)))
    floor_dpi = min(int(min_dpi), target_dpi)
    return max(floor_dpi, min(target_dpi, scaled))


def _count_pdf_page_images(page: object) -> int:
    """Count embedded image objects on a `pypdfium2` page without failing on unsupported builds."""
    try:
        import pypdfium2.raw as pdfium_raw

        objs = page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_IMAGE])  # type: ignore[attr-defined]
        return sum(1 for _ in objs)
    except Exception:
        return 0


def _get_pdf_obj_bounds(obj: object, pdfium_raw: Any) -> tuple[float, float, float, float] | None:
    """Read `(left, bottom, right, top)` bounds of a `pypdfium2` page object across API versions."""
    for method_name in ("get_bounds", "get_pos"):
        fn = getattr(obj, method_name, None)
        if callable(fn):
            try:
                l, b, r, t = fn()
                return (float(l), float(b), float(r), float(t))
            except Exception:
                return None
    get_bounds_raw = getattr(pdfium_raw, "FPDFPageObj_GetBounds", None)
    if callable(get_bounds_raw):
        try:
            import ctypes

            l_c, b_c, r_c, t_c = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
            raw_obj = getattr(obj, "raw", obj)
            if get_bounds_raw(
                raw_obj,
                ctypes.byref(l_c),
                ctypes.byref(b_c),
                ctypes.byref(r_c),
                ctypes.byref(t_c),
            ):
                return (float(l_c.value), float(b_c.value), float(r_c.value), float(t_c.value))
        except Exception:
            return None
    return None


def _transform_bounds_through_containers(
    obj: object,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Transform `(left, bottom, right, top)` through nested Form XObject containers into page space."""
    l, b, r, t = bounds
    container = getattr(obj, "container", None)
    if container is None:
        return bounds
    pts: list[tuple[float, float]] = [(l, b), (r, b), (l, t), (r, t)]
    depth = 0
    while container is not None and depth < 32:
        get_matrix = getattr(container, "get_matrix", None)
        if callable(get_matrix):
            try:
                mat = get_matrix()
                on_point = getattr(mat, "on_point", None)
                if callable(on_point):
                    pts = [(float(px), float(py)) for px, py in (on_point(x, y) for x, y in pts)]
            except Exception:
                break
        container = getattr(container, "container", None)
        depth += 1
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _rect_union_area_normalized(rects: Sequence[tuple[float, float, float, float]]) -> float:
    """Compute union area of normalized rectangles in `[0, 1]^4`, clamped to `[0.0, 1.0]`."""
    if not rects:
        return 0.0
    if len(rects) == 1:
        x0, y0, x1, y1 = rects[0]
        return min(1.0, max(0.0, (x1 - x0) * (y1 - y0)))
    unique_rects = list(dict.fromkeys(rects))
    if len(unique_rects) == 1:
        x0, y0, x1, y1 = unique_rects[0]
        return min(1.0, max(0.0, (x1 - x0) * (y1 - y0)))
    if len(unique_rects) > 512:
        grid_n = 128
        grid = bytearray(grid_n * grid_n)
        for x0, y0, x1, y1 in unique_rects:
            ix0 = max(0, min(grid_n, int(math.ceil(x0 * grid_n - 0.5))))
            ix1 = max(0, min(grid_n, int(math.floor(x1 * grid_n - 0.5)) + 1))
            iy0 = max(0, min(grid_n, int(math.ceil(y0 * grid_n - 0.5))))
            iy1 = max(0, min(grid_n, int(math.floor(y1 * grid_n - 0.5)) + 1))
            span = ix1 - ix0
            if span <= 0 or iy1 <= iy0:
                continue
            ones = b"\x01" * span
            for iy in range(iy0, iy1):
                row_off = iy * grid_n + ix0
                grid[row_off : row_off + span] = ones
        return min(1.0, max(0.0, float(sum(grid)) / float(grid_n * grid_n)))

    events: list[tuple[float, int, float, float]] = []
    for x0, y0, x1, y1 in unique_rects:
        events.append((x0, 1, y0, y1))
        events.append((x1, -1, y0, y1))
    events.sort(key=lambda e: e[0])

    active: list[tuple[float, float]] = []
    union_area = 0.0
    i = 0
    n_events = len(events)
    prev_x = events[0][0]
    while i < n_events:
        cur_x = events[i][0]
        dx = cur_x - prev_x
        if dx > 0.0 and active:
            active_sorted = sorted(active)
            covered_y = 0.0
            seg_y0, seg_y1 = active_sorted[0]
            for ay0, ay1 in active_sorted[1:]:
                if ay0 <= seg_y1:
                    if ay1 > seg_y1:
                        seg_y1 = ay1
                else:
                    covered_y += seg_y1 - seg_y0
                    seg_y0, seg_y1 = ay0, ay1
            covered_y += seg_y1 - seg_y0
            union_area += dx * covered_y
        while i < n_events and events[i][0] == cur_x:
            _, kind, y0, y1 = events[i]
            if kind == 1:
                active.append((y0, y1))
            else:
                try:
                    active.remove((y0, y1))
                except ValueError:
                    pass
            i += 1
        prev_x = cur_x
    return min(1.0, max(0.0, union_area))


def _inspect_pdf_page_images(
    page: object,
    width_pt: float,
    height_pt: float,
) -> tuple[int, float, float]:
    """Return `(image_count, union_image_area_ratio, max_image_area_ratio)` safely on a `pypdfium2` page."""
    try:
        import pypdfium2.raw as pdfium_raw

        page_box: tuple[float, float, float, float] | None = None
        get_bbox = getattr(page, "get_bbox", None)
        if callable(get_bbox):
            try:
                bl, bb, br, bt = get_bbox()
                bl_f, bb_f, br_f, bt_f = float(bl), float(bb), float(br), float(bt)
                if (
                    math.isfinite(bl_f)
                    and math.isfinite(bb_f)
                    and math.isfinite(br_f)
                    and math.isfinite(bt_f)
                    and br_f > bl_f
                    and bt_f > bb_f
                ):
                    page_box = (bl_f, bb_f, br_f, bt_f)
            except Exception:
                page_box = None

        if page_box is None:
            w_f = float(width_pt)
            h_f = float(height_pt)
            if not (math.isfinite(w_f) and math.isfinite(h_f) and w_f > 0.0 and h_f > 0.0):
                return (0, 0.0, 0.0)
            rot = 0
            get_rot = getattr(page, "get_rotation", None)
            if callable(get_rot):
                try:
                    rot = int(get_rot()) % 360
                except Exception:
                    rot = 0
            page_box = (0.0, 0.0, h_f, w_f) if rot in (90, 270) else (0.0, 0.0, w_f, h_f)

        bx0, by0, bx1, by1 = page_box
        bw = bx1 - bx0
        bh = by1 - by0
        if bw <= 0.0 or bh <= 0.0:
            return (0, 0.0, 0.0)

        objs = page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_IMAGE])  # type: ignore[attr-defined]
        img_count = 0
        max_area = 0.0
        rects: list[tuple[float, float, float, float]] = []
        for obj in objs:
            img_count += 1
            raw_bounds = _get_pdf_obj_bounds(obj, pdfium_raw)
            if raw_bounds is None:
                continue
            l, b, r, t = _transform_bounds_through_containers(obj, raw_bounds)
            if not (math.isfinite(l) and math.isfinite(b) and math.isfinite(r) and math.isfinite(t)):
                continue
            x0 = max(0.0, min(1.0, (min(l, r) - bx0) / bw))
            x1 = max(0.0, min(1.0, (max(l, r) - bx0) / bw))
            y0 = max(0.0, min(1.0, (min(b, t) - by0) / bh))
            y1 = max(0.0, min(1.0, (max(b, t) - by0) / bh))
            if x1 > x0 and y1 > y0:
                area = (x1 - x0) * (y1 - y0)
                if area > max_area:
                    max_area = area
                rects.append((x0, y0, x1, y1))

        union_area = _rect_union_area_normalized(rects)
        return (img_count, union_area, min(1.0, max_area))
    except Exception:
        return (0, 0.0, 0.0)


def _count_pdf_page_paths(page: object) -> int:
    """Count vector path objects on a `pypdfium2` page (detects vector-outlined glyph streams)."""
    try:
        import pypdfium2.raw as pdfium_raw

        objs = page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_PATH])  # type: ignore[attr-defined]
        return sum(1 for _ in objs)
    except Exception:
        return 0


def _get_pdf_doc_formtype(doc: object) -> int:
    """Safely return the PDFium document form type constant (0 when unavailable or plain PDF)."""
    try:
        fn = getattr(doc, "get_formtype", None)
        return int(fn()) if callable(fn) else 0
    except Exception:
        return 0


def _count_pdf_page_form_widgets(page: object, *, doc_formtype: int = 0) -> int:
    """Count AcroForm/signature `/Widget` annotations on a `pypdfium2` page (and flag XFA documents)."""
    try:
        import pypdfium2.raw as pdfium_raw

        raw_page = getattr(page, "raw", None)
        widget_count = 0
        if raw_page is not None:
            widget_subtype = int(pdfium_raw.FPDF_ANNOT_WIDGET)
            n_annots = int(pdfium_raw.FPDFPage_GetAnnotCount(raw_page))
            for annot_idx in range(max(0, n_annots)):
                annot = pdfium_raw.FPDFPage_GetAnnot(raw_page, annot_idx)
                if not annot:
                    continue
                try:
                    if int(pdfium_raw.FPDFAnnot_GetSubtype(annot)) == widget_subtype:
                        widget_count += 1
                finally:
                    pdfium_raw.FPDFPage_CloseAnnot(annot)

        xfa_types = tuple(
            int(getattr(pdfium_raw, name))
            for name in ("FORMTYPE_XFA_FULL", "FORMTYPE_XFA_FOREGROUND")
            if hasattr(pdfium_raw, name)
        )
        if int(doc_formtype) in xfa_types:
            return max(1, widget_count)
        return widget_count
    except Exception:
        return 0


def _resolve_pdf_page_box(page: object, width_pt: float, height_pt: float) -> tuple[float, float, float, float] | None:
    """Resolve `(left, bottom, right, top)` PDFium page bounds cleanly across API versions and rotations."""
    get_bbox = getattr(page, "get_bbox", None)
    if callable(get_bbox):
        try:
            bl, bb, br, bt = get_bbox()
            bl_f, bb_f, br_f, bt_f = float(bl), float(bb), float(br), float(bt)
            if (
                math.isfinite(bl_f)
                and math.isfinite(bb_f)
                and math.isfinite(br_f)
                and math.isfinite(bt_f)
                and br_f > bl_f
                and bt_f > bb_f
            ):
                return (bl_f, bb_f, br_f, bt_f)
        except Exception:
            pass
    w_f = float(width_pt)
    h_f = float(height_pt)
    if not (math.isfinite(w_f) and math.isfinite(h_f) and w_f > 0.0 and h_f > 0.0):
        return None
    rot = 0
    get_rot = getattr(page, "get_rotation", None)
    if callable(get_rot):
        try:
            rot = int(get_rot()) % 360
        except Exception:
            rot = 0
    return (0.0, 0.0, h_f, w_f) if rot in (90, 270) else (0.0, 0.0, w_f, h_f)


def extract_pdf_horizontal_dividers(
    pdf_path: str | Path,
    *,
    page_indices: Sequence[int] | None = None,
    max_height_frac: float = 0.015,
    min_width_frac: float = 0.45,
) -> list[list[dict[str, Any]]]:
    """Extract normalized horizontal vector divider rules per PDF page via `pypdfium2` path bounds.

    Fail-safe: returns empty divider lists if `pdf_path` cannot be opened or path bounds are unavailable.
    """
    fallback_len = len(page_indices) if page_indices is not None else 0
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_raw

        doc = pdfium.PdfDocument(str(Path(pdf_path).expanduser()))
    except Exception:
        return [[] for _ in range(fallback_len)]

    try:
        n_pages = len(doc)
        indices = list(range(n_pages)) if page_indices is None else [int(i) for i in page_indices]
        out: list[list[dict[str, Any]]] = []
        max_h = max(0.0, float(max_height_frac))
        min_w = max(0.0, float(min_width_frac))
        for idx in indices:
            if idx < 0 or idx >= n_pages:
                out.append([])
                continue
            page = doc[idx]
            try:
                w_pt, h_pt = page.get_size()
                page_box = _resolve_pdf_page_box(page, float(w_pt), float(h_pt))
                if page_box is None:
                    out.append([])
                    continue
                bx0, by0, bx1, by1 = page_box
                bw = bx1 - bx0
                bh = by1 - by0
                if bw <= 0.0 or bh <= 0.0:
                    out.append([])
                    continue
                seen: set[tuple[float, float, float]] = set()
                divs: list[dict[str, Any]] = []
                objs = page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_PATH])  # type: ignore[attr-defined]
                for obj in objs:
                    raw_bounds = _get_pdf_obj_bounds(obj, pdfium_raw)
                    if raw_bounds is None:
                        continue
                    l, b, r, t = _transform_bounds_through_containers(obj, raw_bounds)
                    if not (math.isfinite(l) and math.isfinite(b) and math.isfinite(r) and math.isfinite(t)):
                        continue
                    nx0 = max(0.0, min(1.0, (min(l, r) - bx0) / bw))
                    nx1 = max(0.0, min(1.0, (max(l, r) - bx0) / bw))
                    ny0 = max(0.0, min(1.0, 1.0 - (max(b, t) - by0) / bh))
                    ny1 = max(0.0, min(1.0, 1.0 - (min(b, t) - by0) / bh))
                    if (ny1 - ny0) <= max_h and (nx1 - nx0) >= min_w:
                        cy = round(0.5 * (ny0 + ny1), 4)
                        sx0 = round(nx0, 4)
                        sx1 = round(nx1, 4)
                        key = (cy, sx0, sx1)
                        if key not in seen:
                            seen.add(key)
                            divs.append({"y": cy, "x_span": [sx0, sx1]})
                divs.sort(key=lambda d: (d["y"], d["x_span"][0]))
                out.append(divs)
            except Exception:
                out.append([])
            finally:
                page.close()
        return out
    except Exception:
        return [[] for _ in range(fallback_len)]
    finally:
        doc.close()


def _garbled_text_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = 0
    total = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        code = ord(ch)
        if ch == "\ufffd" or (code < 32 and ch not in "\r\n\t") or (0x7F <= code <= 0x9F):
            bad += 1
    return bad / max(1, total)


def extract_native_pdf_lines(
    textpage: object,
    width_pt: float,
    height_pt: float,
    *,
    merge_gap: float = DEFAULT_PDF_LINE_MERGE_GAP,
) -> tuple[OCRLine, ...]:
    """Extract baseline-merged normalized `OCRLine` boxes from a `pypdfium2` text page."""
    count_fn = getattr(textpage, "count_rects", None)
    rect_fn = getattr(textpage, "get_rect", None)
    bounded_fn = getattr(textpage, "get_text_bounded", None)
    if not callable(count_fn) or not callable(rect_fn) or not callable(bounded_fn):
        return ()
    w_pt = max(float(width_pt), 1.0)
    h_pt = max(float(height_pt), 1.0)
    raw_lines: list[OCRLine] = []
    n_rects = int(count_fn())
    for i in range(n_rects):
        l, b, r, t = rect_fn(i)
        raw = strip_invisible(bounded_fn(l, b, r, t) or "")
        parts = [_PDFIUM_LINE_END_SOFT_HYPHEN_RE.sub("-", ln.strip()) for ln in raw.splitlines() if ln.strip()]
        if not parts:
            continue
        clipped = clip_box((float(l) / w_pt, 1.0 - float(t) / h_pt, float(r) / w_pt, 1.0 - float(b) / h_pt))
        if clipped is None:
            continue
        x0, y0, x1, y1 = clipped
        step = (y1 - y0) / float(len(parts))
        for k, part in enumerate(parts):
            part_box = clip_box((x0, y0 + k * step, x1, y0 + (k + 1) * step))
            if part_box is None:
                continue
            raw_lines.append(OCRLine(text=part, box=OCRBox(*part_box), confidence=1.0))

    if len(raw_lines) <= 1:
        return tuple(raw_lines)

    # Group same-baseline lines (handling descender height differences) before sorting left-to-right by `x0`
    # so taller text on the left is never sorted after shorter numbers on the right and merged backwards.
    raw_lines.sort(key=lambda ln: (0.5 * (ln.box.y0 + ln.box.y1), ln.box.x0))
    gap_tol = max(0.0, float(merge_gap))
    bands: list[list[OCRLine]] = []
    for ln in raw_lines:
        cy = 0.5 * (ln.box.y0 + ln.box.y1)
        if bands:
            anchor = bands[-1][0]
            acy = 0.5 * (anchor.box.y0 + anchor.box.y1)
            y_tol = max(0.006, 0.5 * min(anchor.box.height, ln.box.height))
            if abs(cy - acy) <= y_tol:
                bands[-1].append(ln)
                continue
        bands.append([ln])

    merged: list[OCRLine] = []
    for band in bands:
        band.sort(key=lambda ln: ln.box.x0)
        band_merged: list[OCRLine] = []
        for ln in band:
            if band_merged:
                prev = band_merged[-1]
                dx = ln.box.x0 - prev.box.x1
                if -0.015 <= dx <= gap_tol:
                    if ln.text == "\x02" and prev.text and (prev.text[-1].isalnum() or prev.text[-1] == "_"):
                        merged_text = f"{prev.text}-"
                    else:
                        merged_text = f"{prev.text} {ln.text}"
                    band_merged[-1] = OCRLine(
                        text=merged_text,
                        box=OCRBox(
                            min(prev.box.x0, ln.box.x0),
                            min(prev.box.y0, ln.box.y0),
                            max(prev.box.x1, ln.box.x1),
                            max(prev.box.y1, ln.box.y1),
                        ),
                        confidence=1.0,
                    )
                    continue
            band_merged.append(ln)
        merged.extend(band_merged)
    return tuple(merged)


def extract_native_pdf_text(
    pdf_path: str | Path,
    *,
    page_indices: Sequence[int] | None = None,
    include_lines: bool = True,
) -> list[RenderedPDFPage]:
    """Extract per-page native text metadata and optional merged `OCRLine` boxes from a PDF without rasterizing."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(Path(pdf_path).expanduser()))
    try:
        doc_formtype = _get_pdf_doc_formtype(doc)
        n_pages = len(doc)
        indices = list(range(n_pages)) if page_indices is None else [int(i) for i in page_indices]
        out: list[RenderedPDFPage] = []
        for idx in indices:
            if idx < 0 or idx >= n_pages:
                raise IndexError(f"Page index {idx} out of range for {pdf_path} ({n_pages} pages)")
            page = doc[idx]
            try:
                w_pt, h_pt = page.get_size()
                tp = page.get_textpage()
                try:
                    raw_txt = strip_invisible(tp.get_text_bounded() or "")
                    stripped = raw_txt.strip()
                    body_stripped = strip_running_pdf_boilerplate(stripped)
                    char_count = sum(1 for c in stripped if not c.isspace())
                    garbled_ratio = _garbled_text_ratio(stripped)
                    ctrl_count = count_control_garble_chars(stripped)
                    body_count = sum(1 for c in body_stripped if not c.isspace())
                    page_lines: tuple[OCRLine, ...] = (
                        extract_native_pdf_lines(tp, float(w_pt), float(h_pt))
                        if (include_lines and ctrl_count == 0 and garbled_ratio < 0.02 and body_count > 0)
                        else ()
                    )
                finally:
                    tp.close()
                img_count, img_area_ratio, max_img_area_ratio = _inspect_pdf_page_images(
                    page,
                    float(w_pt),
                    float(h_pt),
                )
                out.append(
                    RenderedPDFPage(
                        page_index=idx,
                        width_pt=float(w_pt),
                        height_pt=float(h_pt),
                        native_text=stripped,
                        native_char_count=char_count,
                        native_garbled_ratio=garbled_ratio,
                        image=None,
                        image_count=img_count,
                        path_count=_count_pdf_page_paths(page),
                        native_control_char_count=ctrl_count,
                        native_body_char_count=body_count,
                        lines=page_lines,
                        image_area_ratio=img_area_ratio,
                        max_image_area_ratio=max_img_area_ratio,
                        form_widget_count=_count_pdf_page_form_widgets(page, doc_formtype=doc_formtype),
                    )
                )
            finally:
                page.close()
        return out
    finally:
        doc.close()


def render_pdf_pages(
    pdf_path: str | Path,
    *,
    dpi: int = 300,
    page_indices: Sequence[int] | None = None,
    include_native_text: bool = True,
    max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
) -> list[RenderedPDFPage]:
    """Render PDF pages to RGB `PIL.Image` at `dpi` (adaptively capped by `max_pixels`) via `pypdfium2`."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(Path(pdf_path).expanduser()))
    try:
        doc.init_forms()
        doc_formtype = _get_pdf_doc_formtype(doc)
        n_pages = len(doc)
        indices = list(range(n_pages)) if page_indices is None else [int(i) for i in page_indices]
        out: list[RenderedPDFPage] = []
        for idx in indices:
            if idx < 0 or idx >= n_pages:
                raise IndexError(f"Page index {idx} out of range for {pdf_path} ({n_pages} pages)")
            page = doc[idx]
            try:
                w_pt, h_pt = page.get_size()
                stripped = ""
                img_count = 0
                path_count = 0
                ctrl_count = 0
                body_count: int | None = None
                if include_native_text:
                    tp = page.get_textpage()
                    try:
                        stripped = strip_invisible(tp.get_text_bounded() or "").strip()
                    finally:
                        tp.close()
                    img_count = _count_pdf_page_images(page)
                    path_count = _count_pdf_page_paths(page)
                    ctrl_count = count_control_garble_chars(stripped)
                    body_count = sum(1 for c in strip_running_pdf_boilerplate(stripped) if not c.isspace())
                eff_dpi = compute_adaptive_render_dpi(
                    float(w_pt),
                    float(h_pt),
                    dpi=int(dpi),
                    max_pixels=max_pixels,
                )
                bmp = page.render(scale=float(eff_dpi) / 72.0, rotation=0, may_draw_forms=True)
                try:
                    raw_pil = bmp.to_pil()
                    try:
                        pil_img = ensure_rgb_white_background(raw_pil)
                        if pil_img is raw_pil:
                            pil_img = raw_pil.copy()
                    finally:
                        raw_pil.close()
                finally:
                    bmp.close()
                out.append(
                    RenderedPDFPage(
                        page_index=idx,
                        width_pt=float(w_pt),
                        height_pt=float(h_pt),
                        native_text=stripped,
                        native_char_count=sum(1 for c in stripped if not c.isspace()),
                        native_garbled_ratio=_garbled_text_ratio(stripped),
                        image=pil_img,
                        image_count=img_count,
                        path_count=path_count,
                        effective_dpi=eff_dpi,
                        native_control_char_count=ctrl_count,
                        native_body_char_count=body_count,
                        form_widget_count=_count_pdf_page_form_widgets(page, doc_formtype=doc_formtype),
                    )
                )
            finally:
                page.close()
        return out
    finally:
        try:
            if getattr(doc, "formenv", None) is not None:
                if hasattr(doc, "close_forms"):
                    doc.close_forms()
                else:
                    doc.formenv.close()
        finally:
            doc.close()
