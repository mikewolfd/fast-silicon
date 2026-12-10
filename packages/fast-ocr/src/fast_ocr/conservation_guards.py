"""Zero-MLX OCR conservation guard helpers (contraction-aware math exemption & optical Nyquist gate).

Provides read-only CPU primitives verified in ``fs-lzrb`` and consumed by ``fs-np6g``:
  1. Contraction- and part-number-aware Vision-side math exemption (``is_math_exempt_line``)
     that keeps English contractions/names (``Let's``, ``don't``, ``O'Brien's``) and
     alphanumeric part numbers (``10D180L``, ``T4789``) intact while preserving trailing math
     prime notation (``x' + y' = z'``, ``f'(x)``).
  2. Optical Nyquist pixel-height estimator (``compute_median_line_px_height``) and ANE OOD
     abstention gate (``evaluate_ane_ood_guard``) with IEEE-754 boundary tolerance
     (``med_line_px_h < (min_med_px_h - 1e-6)``).
  3. Read-only composite guard combiner (``evaluate_composite_ocr_guard``) ensuring ANE OOD
     abstention suppresses ONLY the ANE omission deficit (``D_clust``) and NEVER suppresses
     ``table_row_alignment_drift`` or ``flagged_truncation`` (``finish_reason == "length"``).

Zero MLX, zero GPU; uses Python stdlib + local ``fast_ocr`` table/type helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import re
import statistics
from typing import Any, Mapping, Sequence

from .table_qa import detect_row_alignment_drift
from .types import OCRBox, OCRLine

DEFAULT_ANE_CONF_THRESH: float = 0.90
DEFAULT_MAX_ANE_LOW_CONF_RATIO: float = 0.25
DEFAULT_MIN_ANE_OOD_LINES: int = 8
DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT: float = 9.0
OPTICAL_NYQUIST_EPS: float = 1e-6

_MATH_UNICODE_RE = re.compile(
    r"[∈∀∃∑∏∫√±×÷≤≥≠≈∞∂∇∪∩⊂⊃→←↔⇒⇔αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ□■]"
)
# Contraction-aware alphanumeric tokenizer: keeps English contractions/names (`Let's`, `don't`,
# `O'Brien`, `O'Brien's`, curly `’`) AND alphanumeric part numbers (`10D180L`, `T4789`) intact,
# while preserving trailing math prime notation (`x' + y' = z'`, `f'(x)`).
_ALL_TOK_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)*")
_NON_BENIGN_SYM_RE = re.compile(r"[^A-Za-z0-9\s.,;:!?'\u2019\-\"/()]")
_CARDINAL_ROTATIONS = frozenset({0, 90, 180, 270})


@dataclass(frozen=True)
class ANEOODGuardDecision:
    """Read-only ANE out-of-distribution & optical Nyquist abstention result."""

    ane_ood_abstained: bool
    ane_ood_reason: str | None
    ane_low_conf_ratio: float
    median_line_px_height: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ane_ood_abstained": bool(self.ane_ood_abstained),
            "ane_ood_reason": self.ane_ood_reason,
            "ane_low_conf_ratio": round(float(self.ane_low_conf_ratio), 4),
            "median_line_px_height": (
                None if self.median_line_px_height is None else round(float(self.median_line_px_height), 2)
            ),
        }


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    dtype = getattr(value, "dtype", None)
    if getattr(dtype, "kind", None) == "b":
        return True
    return type(value).__name__ in ("bool", "bool_")


def _require_finite_float(name: str, value: Any, *, min_value: float | None = None) -> float:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out!r}")
    return out


def _require_nonneg_int(name: str, value: Any) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return out


def _normalize_cardinal_rotation(line_rotation_cw: int) -> int:
    if _is_bool_like(line_rotation_cw) or not isinstance(line_rotation_cw, numbers.Integral):
        raise ValueError(f"line_rotation_cw must be a cardinal integer angle, got {line_rotation_cw!r}")
    rot = int(line_rotation_cw) % 360
    if rot not in _CARDINAL_ROTATIONS:
        raise ValueError(f"Unsupported clockwise rotation angle: {line_rotation_cw}")
    return rot


def _parse_optional_dim(value: Any) -> tuple[bool, float | None]:
    """Return ``(valid, float_value)`` for an optional image pixel dimension.

    Returns ``(False, None)`` for booleans, non-numeric, or non-finite values.
    Returns ``(True, float_value)`` for finite numeric values (caller checks ``> 0``).
    """
    if value is None:
        return True, None
    if _is_bool_like(value):
        return False, None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(parsed):
        return False, None
    return True, parsed


def is_math_exempt_line(line_text: str) -> bool:
    """Purely Vision-side math/equation line exemption (zero dependence on VLM output text).

    Because this depends strictly on Vision line text and never on rendered VLM text, adding
    LaTeX formulas to VLM output can never shrink ``|A_hi|`` or inflate ``D_clust``.
    """
    raw = line_text.strip()
    if not raw:
        return True
    if not raw.isascii() and _MATH_UNICODE_RE.search(raw):
        return True
    sym_chars = len(_NON_BENIGN_SYM_RE.findall(raw))
    if sym_chars > 0:
        n_non_space = len(raw) - raw.count(" ") - raw.count("\t")
        if n_non_space <= 0:
            return True
        if (sym_chars / float(n_non_space)) >= 0.25:
            return True
    if sym_chars > 0 or len(raw) <= 24:
        all_toks = _ALL_TOK_RE.findall(raw)
        if not all_toks:
            return True
        short_alpha = sum(1 for t in all_toks if len(t) == 1 and t.isalpha())
        if len(all_toks) >= 2 and (short_alpha / float(len(all_toks))) >= 0.50:
            return True
        if "=" in raw and any(op in raw for op in ("+", "-", "*", "/", "[", "]", "^", "_")):
            prose_words = sum(1 for t in all_toks if t.isalpha() and len(t) >= 5)
            if prose_words <= 1 and len(all_toks) <= 14:
                return True
    return False


def _extract_line_bbox(line: OCRLine | Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    raw_coords: tuple[Any, Any, Any, Any]
    if isinstance(line, OCRLine):
        box = getattr(line, "box", None)
        if not isinstance(box, OCRBox):
            return None
        raw_coords = (box.x0, box.y0, box.x1, box.y1)
    elif isinstance(line, Mapping):
        raw_bbox = line.get("bbox")
        if raw_bbox is None or isinstance(raw_bbox, (str, bytes, bytearray, Mapping)) or _is_bool_like(raw_bbox):
            return None
        try:
            if len(raw_bbox) != 4:
                return None
            raw_coords = (raw_bbox[0], raw_bbox[1], raw_bbox[2], raw_bbox[3])
        except (TypeError, ValueError, IndexError):
            return None
    else:
        return None

    coords_list: list[float] = []
    for c in raw_coords:
        if _is_bool_like(c):
            return None
        try:
            val = float(c)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        coords_list.append(val)
    return (coords_list[0], coords_list[1], coords_list[2], coords_list[3])


def _extract_line_confidence(line: OCRLine | Mapping[str, Any]) -> float:
    if isinstance(line, OCRLine):
        raw = line.confidence
    elif isinstance(line, Mapping):
        raw = line.get("confidence", 0.0)
    else:
        return 0.0
    if _is_bool_like(raw):
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return val if math.isfinite(val) else 0.0


def _coerce_ocr_lines(vision_lines: Sequence[OCRLine | Mapping[str, Any]]) -> list[OCRLine]:
    out: list[OCRLine] = []
    for ln in vision_lines:
        bbox = _extract_line_bbox(ln)
        if bbox is None:
            continue
        conf = _extract_line_confidence(ln)
        if isinstance(ln, OCRLine):
            raw_text = ln.text
            text = "" if raw_text is None else str(raw_text)
            if (
                text == ln.text
                and type(ln.confidence) is float
                and ln.confidence == conf
                and type(ln.box.x0) is float
                and type(ln.box.y0) is float
                and type(ln.box.x1) is float
                and type(ln.box.y1) is float
            ):
                out.append(ln)
            else:
                out.append(OCRLine(text=text, confidence=conf, box=OCRBox(*bbox)))
            continue
        if isinstance(ln, Mapping):
            raw_text = ln.get("text")
            text = "" if raw_text is None else str(raw_text)
            out.append(OCRLine(text=text, confidence=conf, box=OCRBox(*bbox)))
    return out


def compute_median_line_px_height(
    vision_lines: Sequence[OCRLine | Mapping[str, Any]],
    image_height: int | None,
    *,
    line_rotation_cw: int = 0,
    image_width: int | None = None,
) -> float | None:
    """Return median Vision line height in pixels (optical Nyquist resolution indicator).

    For 90°/270° clockwise-rotated Vision lines, line height spans the horizontal box axis
    (``x1 - x0``) scaled by ``image_width`` (falling back to ``image_height`` if
    ``image_width`` is omitted or non-positive). Returns ``None`` when image dimensions are
    missing/non-positive/invalid or no valid positive-span line boxes exist.
    """
    rot = _normalize_cardinal_rotation(line_rotation_cw)

    h_valid, h_val = _parse_optional_dim(image_height)
    if not h_valid:
        return None
    if h_val is not None and h_val <= 0.0:
        return None

    if rot in (90, 270):
        w_valid, w_val = _parse_optional_dim(image_width)
        if not w_valid:
            return None
        if w_val is not None and w_val > 0.0:
            eff_h = w_val
        elif h_val is not None and h_val > 0.0:
            eff_h = h_val
        else:
            return None
    else:
        if h_val is None:
            return None
        eff_h = h_val

    hs: list[float] = []
    for ln in vision_lines:
        bbox = _extract_line_bbox(ln)
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        span = (x1 - x0) if rot in (90, 270) else (y1 - y0)
        if span > 0.0:
            px_h = span * eff_h
            if math.isfinite(px_h):
                hs.append(px_h)
    if not hs:
        return None
    med = float(statistics.median(hs))
    return med if math.isfinite(med) else None


def evaluate_ane_ood_guard(
    vision_lines: Sequence[OCRLine | Mapping[str, Any]],
    *,
    image_height: int | None = None,
    image_width: int | None = None,
    line_rotation_cw: int = 0,
    conf_thresh: float = DEFAULT_ANE_CONF_THRESH,
    max_ane_low_conf_ratio: float = DEFAULT_MAX_ANE_LOW_CONF_RATIO,
    min_median_line_px_height: float = DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT,
    min_lines_for_low_conf: int = DEFAULT_MIN_ANE_OOD_LINES,
    enable_ane_ood_gate: bool = True,
) -> ANEOODGuardDecision:
    """Evaluate ANE low-confidence and optical Nyquist sub-9px OOD abstention gates.

    Uses ``med_line_px_h < (min_median_line_px_height - 1e-6)`` so exact IEEE-754 boundary
    heights such as ``(0.12 - 0.08) * 225 = 8.999999999999998`` (nominal ``9.0 px``) remain
    legible and are not falsely abstained.
    """
    rot = _normalize_cardinal_rotation(line_rotation_cw)
    conf_thresh_f = _require_finite_float("conf_thresh", conf_thresh, min_value=0.0)
    max_low_conf_f = _require_finite_float("max_ane_low_conf_ratio", max_ane_low_conf_ratio, min_value=0.0)
    min_med_px_f = _require_finite_float("min_median_line_px_height", min_median_line_px_height, min_value=0.0)
    min_lines_i = _require_nonneg_int("min_lines_for_low_conf", min_lines_for_low_conf)

    n_lines_total = len(vision_lines)
    n_low_conf = sum(1 for ln in vision_lines if _extract_line_confidence(ln) < conf_thresh_f)
    low_conf_ratio = (n_low_conf / float(n_lines_total)) if n_lines_total > 0 else 0.0
    med_line_px_h = compute_median_line_px_height(
        vision_lines,
        image_height,
        line_rotation_cw=rot,
        image_width=image_width,
    )

    ood_reasons: list[str] = []
    if enable_ane_ood_gate:
        if n_lines_total >= min_lines_i and low_conf_ratio > max_low_conf_f:
            ood_reasons.append("low_conf_ratio")
        if med_line_px_h is not None and med_line_px_h < (min_med_px_f - OPTICAL_NYQUIST_EPS):
            ood_reasons.append("optical_nyquist_sub9px")

    return ANEOODGuardDecision(
        ane_ood_abstained=bool(ood_reasons),
        ane_ood_reason="+".join(ood_reasons) if ood_reasons else None,
        ane_low_conf_ratio=low_conf_ratio,
        median_line_px_height=med_line_px_h,
    )


def evaluate_composite_ocr_guard(
    vision_lines: Sequence[OCRLine | Mapping[str, Any]],
    rendered_text: str,
    *,
    finish_reason: str = "stop",
    omission_flagged: bool = False,
    d_asym_clust: float = 0.0,
    image_height: int | None = None,
    image_width: int | None = None,
    line_rotation_cw: int = 0,
    conf_thresh: float = DEFAULT_ANE_CONF_THRESH,
    max_ane_low_conf_ratio: float = DEFAULT_MAX_ANE_LOW_CONF_RATIO,
    min_median_line_px_height: float = DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT,
    min_lines_for_low_conf: int = DEFAULT_MIN_ANE_OOD_LINES,
    enable_ane_ood_gate: bool = True,
    table_drift_tolerance: float = 0.02,
) -> dict[str, Any]:
    """Run strictly read-only composite OCR guard combining ANE OOD, omission, table drift, and truncation.

    ANE OOD abstention (``low_conf_ratio`` or optical Nyquist ``median_line_px_height < 9.0 px``)
    abstains ONLY the ANE omission deficit (``flagged_omission`` / ``d_asym_clust``) and NEVER
    suppresses ``table_row_alignment_drift`` or ``flagged_truncation`` (``finish_reason == "length"``).
    Zero text mutations are ever performed.
    """
    rot = _normalize_cardinal_rotation(line_rotation_cw)
    d_asym_clust_f = _require_finite_float("d_asym_clust", d_asym_clust, min_value=0.0)
    drift_tol_f = _require_finite_float("table_drift_tolerance", table_drift_tolerance, min_value=0.0)

    ood = evaluate_ane_ood_guard(
        vision_lines,
        image_height=image_height,
        image_width=image_width,
        line_rotation_cw=rot,
        conf_thresh=conf_thresh,
        max_ane_low_conf_ratio=max_ane_low_conf_ratio,
        min_median_line_px_height=min_median_line_px_height,
        min_lines_for_low_conf=min_lines_for_low_conf,
        enable_ane_ood_gate=enable_ane_ood_gate,
    )
    eff_flagged_omission = False if ood.ane_ood_abstained else bool(omission_flagged)
    eff_d_asym_clust = 0.0 if ood.ane_ood_abstained else d_asym_clust_f
    flagged_truncation = finish_reason == "length"

    ocr_lines = _coerce_ocr_lines(vision_lines)
    drift_issues = detect_row_alignment_drift(
        rendered_text,
        vision_lines=ocr_lines or None,
        line_rotation_cw=rot,
        tolerance=drift_tol_f,
    )
    table_row_alignment_drift = len(drift_issues) > 0

    out = ood.to_dict()
    out.update(
        {
            "d_asym_clust": round(eff_d_asym_clust, 6),
            "flagged_omission": eff_flagged_omission,
            "flagged_truncation": flagged_truncation,
            "table_row_alignment_drift": table_row_alignment_drift,
            "table_drift_issue_count": len(drift_issues),
            "triggered": bool(eff_flagged_omission or table_row_alignment_drift or flagged_truncation),
        }
    )
    return out


__all__ = [
    "ANEOODGuardDecision",
    "DEFAULT_ANE_CONF_THRESH",
    "DEFAULT_MAX_ANE_LOW_CONF_RATIO",
    "DEFAULT_MIN_ANE_OOD_LINES",
    "DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT",
    "OPTICAL_NYQUIST_EPS",
    "compute_median_line_px_height",
    "evaluate_ane_ood_guard",
    "evaluate_composite_ocr_guard",
    "is_math_exempt_line",
]
