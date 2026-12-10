"""Core data structures for `fast-ocr`."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Literal, Sequence

OCRBackend = Literal["apple-vision", "ovis", "auto"]
OutputFormat = Literal["markdown", "raw", "text"]
MarkdownTableMode = Literal["gfm", "html", "hybrid"]
# Default table rendering (fs-i1hm, 2026-12-04): GFM pipe tables, except tables with real colspan/rowspan,
# which stay HTML because GFM cannot express a spanned cell. Paired ABBA vs gfm on the base M5 (152 pages):
# table TEDS +3.1 pp (36 up, 2 down by <= 0.014), no text/order/formula change, wall 0.996x. Generation is
# identical across modes; only rendering and the HTML-only vertical-split retry (never fired) differ.
DEFAULT_TABLE_MODE: MarkdownTableMode = "hybrid"
SpeculativeMode = Literal["auto", "off", "self", "vision+self"]
ZoomRecoverMode = bool | Literal["metadata", "append", "auto", "confidence"]


def normalize_zoom_recover_mode(mode: ZoomRecoverMode | str | None) -> Literal["off", "append", "metadata", "auto"]:
    """Normalize `zoom_recover` (`False`/`True`/`'off'`/`'append'`/`'metadata'`/`'auto'`/`'confidence'`) to canonical literal."""
    if mode is None or isinstance(mode, bool):
        return "append" if mode else "off"
    low = str(mode).strip().lower()
    if low in ("off", "false", "0", "none"):
        return "off"
    if low in ("on", "true", "1", "append"):
        return "append"
    if low == "metadata":
        return "metadata"
    if low in ("auto", "confidence"):
        return "auto"
    raise ValueError(
        f"Unsupported zoom_recover mode {mode!r}; expected False, True, 'off', 'append', 'metadata', or 'auto'"
    )


def coerce_zoom_recover_setting(mode: ZoomRecoverMode | str | None) -> ZoomRecoverMode:
    """Validate and preserve `ZoomRecoverMode` setting semantics (`False`, `True`, `'append'`, `'metadata'`, `'auto'`)."""
    if mode is None or isinstance(mode, bool):
        return bool(mode)
    low = str(mode).strip().lower()
    if low in ("off", "false", "0", "none"):
        return False
    if low in ("on", "true", "1"):
        return True
    if low == "append":
        return "append"
    if low == "metadata":
        return "metadata"
    if low in ("auto", "confidence"):
        return "auto"
    raise ValueError(
        f"Unsupported zoom_recover mode {mode!r}; expected False, True, 'off', 'append', 'metadata', or 'auto'"
    )


@dataclass(frozen=True)
class OCRBox:
    """Normalized top-left image bounding box in `[0.0, 1.0]`."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class OCRLine:
    """Single recognized line of text with confidence and top-left bounding box."""

    text: str
    confidence: float
    box: OCRBox


@dataclass(frozen=True)
class PageAnalysis:
    """Lightweight layout, orientation, ink-crop, and complexity summary derived from Apple Vision."""

    width: int
    height: int
    line_count: int
    char_count: int
    digit_ratio: float
    currency_hits: int
    mean_confidence: float
    low_conf_line_ratio: float
    median_line_height: float
    inferred_rotation_cw: int  # 0, 90, 180, 270
    ink_crop_box_px: tuple[int, int, int, int] | None  # (left, top, right, bottom)
    ink_area_ratio: float
    estimated_columns: int
    table_score: float
    needs_vlm: bool
    escalation_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarkdownValidation:
    """Deterministic structural validation receipt for Markdown/HTML OCR output."""

    valid: bool
    table_count: int
    gfm_table_count: int
    html_table_count: int
    fence_balanced: bool
    math_balanced: bool
    html_tables_balanced: bool
    gfm_tables_rectangular: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class OCRTimings:
    """Stage-by-stage timing and throughput breakdown for one OCR page."""

    preprocess_ms: float = 0.0
    apple_vision_ms: float = 0.0
    vit_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0
    decode_tps: float = 0.0
    prompt_tokens: int = 0
    visual_tokens: int = 0
    generated_tokens: int = 0
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    verify_passes: int = 0
    peak_memory_gb: float = 0.0


@dataclass(frozen=True)
class OCRResult:
    """Result for a single OCR page across native PDF text, Apple Vision (ANE), or Qwen3.5 VLM."""

    text: str
    raw_text: str
    backend_used: str
    page_index: int = 0
    output_format: OutputFormat = "markdown"
    table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE
    rotation_applied_cw: int = 0
    cropped_box_px: tuple[int, int, int, int] | None = None
    lines: tuple[OCRLine, ...] = ()
    analysis: PageAnalysis | None = None
    markdown_validation: MarkdownValidation | None = None
    timings: OCRTimings = field(default_factory=OCRTimings)
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)


DEFAULT_CONFIDENCE_WINDOW: int = 16
DEFAULT_LOW_LOGPROB_THRESHOLD: float = -0.7
DEFAULT_LOW_MARGIN_THRESHOLD: float = 1.0

_POS_INF: float = float("inf")
_NEG_INF: float = float("-inf")
_FAST_WINDOW_MAX_ABS: float = 1e4
_FAST_WINDOW_MAX_W: int = 1024


@dataclass(frozen=True)
class LogprobConfidence:
    """Aggregated per-page token log-probability and greedy logit-margin statistics."""

    n_tokens: int
    mean_logprob: float
    mean_prob: float
    min_window_logprob: float
    p05_logprob: float
    low_conf_frac: float
    window_size: int = DEFAULT_CONFIDENCE_WINDOW
    low_logprob_threshold: float = DEFAULT_LOW_LOGPROB_THRESHOLD
    mean_margin: float | None = None
    min_window_margin: float | None = None
    low_margin_frac: float | None = None
    low_margin_threshold: float = DEFAULT_LOW_MARGIN_THRESHOLD
    mean_entropy: float | None = None
    p05_margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_tokens": int(self.n_tokens),
            "mean_logprob": round(float(self.mean_logprob), 6),
            "mean_prob": round(float(self.mean_prob), 6),
            "min_window_logprob": round(float(self.min_window_logprob), 6),
            "p05_logprob": round(float(self.p05_logprob), 6),
            "low_conf_frac": round(float(self.low_conf_frac), 6),
            "window_size": int(self.window_size),
            "low_logprob_threshold": float(self.low_logprob_threshold),
        }
        if self.mean_margin is not None:
            out["mean_margin"] = round(float(self.mean_margin), 6)
        if self.min_window_margin is not None:
            out["min_window_margin"] = round(float(self.min_window_margin), 6)
        if self.p05_margin is not None:
            out["p05_margin"] = round(float(self.p05_margin), 6)
        if self.low_margin_frac is not None:
            out["low_margin_frac"] = round(float(self.low_margin_frac), 6)
            out["low_margin_threshold"] = float(self.low_margin_threshold)
        if self.mean_entropy is not None:
            out["mean_entropy"] = round(float(self.mean_entropy), 6)
        return out


def _exact_min_sliding_window_mean(values: list[float], w: int) -> float:
    """Exact subtraction-free, overflow-free, NaN/Inf-exact sliding-window minimum mean.

    Uses pure Python stdlib (`itertools`, `math`):
    - Order-invariant `NaN` propagation (`any(isnan) -> nan`).
    - Exact `+-Inf` window semantics via O(n) integer counters (never evaluates `inf - inf`
      when `+inf` exits a window; returns `nan` iff a single window contains both `+inf`
      and `-inf`, `-inf` if any window contains `-inf` with no `nan` windows, `+inf` if
      every window contains `+inf`).
    - Uses exact Shewchuk `math.fsum` (with half-scaled `0.5 / w` `OverflowError` fallback
      so even `[sys.float_info.max] * w` never overflows) when `w <= 64` or
      `(n - w + 1) * w <= 2_000_000`.
    - For large `w > 64` windows exceeding `2_000_000` operations, uses O(n) subtraction-free
      and overflow-free Van Herk block prefix/suffix sums on half-scaled values.
    """
    n = len(values)
    if n == 0:
        return 0.0
    if any(math.isnan(x) for x in values):
        return float("nan")
    if w == 1:
        return min(values)

    pos_inf_cnt = 0
    neg_inf_cnt = 0
    for x in values[:w]:
        if x == _POS_INF:
            pos_inf_cnt += 1
        elif x == _NEG_INF:
            neg_inf_cnt += 1
    if pos_inf_cnt > 0 and neg_inf_cnt > 0:
        return float("nan")
    saw_neg = neg_inf_cnt > 0
    has_finite_win = (pos_inf_cnt == 0 and neg_inf_cnt == 0)

    for i in range(w, n):
        in_v = values[i]
        out_v = values[i - w]
        if in_v == _POS_INF:
            pos_inf_cnt += 1
        elif in_v == _NEG_INF:
            neg_inf_cnt += 1
        if out_v == _POS_INF:
            pos_inf_cnt -= 1
        elif out_v == _NEG_INF:
            neg_inf_cnt -= 1
        if pos_inf_cnt > 0 and neg_inf_cnt > 0:
            return float("nan")
        if neg_inf_cnt > 0:
            saw_neg = True
        elif pos_inf_cnt == 0:
            has_finite_win = True

    if saw_neg:
        return _NEG_INF
    if not has_finite_win:
        return _POS_INF

    wf = float(w)
    half_inv_w = 0.5 / wf
    if w <= 64 or (n - w + 1) * w <= 2_000_000:
        pos_inf_cnt = sum(1 for x in values[:w] if x == _POS_INF)
        min_mean = _POS_INF
        for s in range(n - w + 1):
            if pos_inf_cnt == 0:
                win = values[s : s + w]
                try:
                    w_mean = math.fsum(win) / wf
                except OverflowError:
                    w_mean = math.fsum(x * half_inv_w for x in win) * 2.0
                if w_mean < min_mean:
                    min_mean = w_mean
            if s + w < n:
                if values[s + w] == _POS_INF:
                    pos_inf_cnt += 1
                if values[s] == _POS_INF:
                    pos_inf_cnt -= 1
        return min_mean

    scaled = [x * half_inv_w if x != _POS_INF else _POS_INF for x in values]
    acc = itertools.accumulate
    prev_blk = scaled[:w]
    min_half = _POS_INF if _POS_INF in prev_blk else math.fsum(prev_blk)
    for b in range(w, n, w):
        cur_blk = scaled[b : b + w]
        suffs = list(acc(prev_blk[:0:-1]))[::-1]
        prefs = list(acc(cur_blk))
        m = len(prefs)
        if m == w:
            ws = prefs[w - 1]
            if ws < min_half:
                min_half = ws
            m = w - 1
        for k in range(m):
            ws = suffs[k] + prefs[k]
            if ws < min_half:
                min_half = ws
        prev_blk = cur_blk
    return min_half * 2.0


def _min_sliding_window_mean_floats(
    values: list[float],
    window: int,
    *,
    sum_val: float | None = None,
) -> float:
    """Compute minimum sliding-window mean over `list[float]` with exact overflow/Inf/NaN guards.

    Fast path runs only for finite `sum_val`, `values` within `[-1e4, 1e4]`, and `w <= 1024`,
    finishing with an exact `math.fsum` evaluation of the winning window. Non-finite or
    extreme inputs delegate to `_exact_min_sliding_window_mean` (exact Shewchuk `fsum` for
    `w <= 64` or `(n - w + 1) * w <= 2_000_000`, and subtraction-free, overflow-free O(n)
    Van Herk block prefix/suffix sums for larger `w > 64` windows).
    """
    n = len(values)
    if n == 0:
        return 0.0
    w = min(max(1, int(window)), n)
    if sum_val is None:
        sum_val = sum(values)
    if not math.isfinite(sum_val):
        return _exact_min_sliding_window_mean(values, w)
    if w == 1:
        return min(values)
    if w == n:
        try:
            return math.fsum(values) / float(w)
        except OverflowError:
            return _exact_min_sliding_window_mean(values, w)
    lo = min(values)
    hi = max(values)
    if lo < -_FAST_WINDOW_MAX_ABS or hi > _FAST_WINDOW_MAX_ABS or w > _FAST_WINDOW_MAX_W:
        return _exact_min_sliding_window_mean(values, w)

    cur_sum = sum(values[:w])
    min_sum = cur_sum
    min_end = w
    for i in range(w, n):
        cur_sum += values[i] - values[i - w]
        if cur_sum < min_sum:
            min_sum = cur_sum
            min_end = i + 1
    return math.fsum(values[min_end - w : min_end]) / float(w)


def _min_sliding_window_mean(values: Sequence[float], window: int) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    return _min_sliding_window_mean_floats([float(v) for v in values], window)


def _p05_and_low_frac(
    vals: list[float],
    sum_val: float,
    p05_idx: int,
    thresh: float,
) -> tuple[float, float]:
    """Compute exact `(sorted(vals)[p05_idx], count(x < thresh) / n)` in pure stdlib (`bisect`, `math`).

    Uses deterministic strided-sample pivot filtering for `n > 128` to avoid full O(n log n)
    Timsort while preserving bit-exact agreement with `sorted(vals)[p05_idx]` and order-invariant
    `NaN` propagation (detected in O(1) via `math.isnan(sum_val)`).
    """
    n = len(vals)
    if math.isnan(sum_val) and any(math.isnan(x) for x in vals):
        return float("nan"), len([x for x in vals if x < thresh]) / float(n)

    if n <= 128:
        s = sorted(vals)
        return s[p05_idx], bisect.bisect_left(s, thresh) / float(n)

    step = max(1, n >> 7)
    sample = vals[::step]
    sample.sort()
    s_len = len(sample)
    piv_i = min(s_len - 1, max(1, int(0.08 * s_len) + 2))
    pivot = sample[piv_i]

    low = [x for x in vals if x < pivot]
    n_low = len(low)
    if n_low > p05_idx:
        low.sort()
        p05_val = low[p05_idx]
        if pivot >= thresh:
            low_frac = bisect.bisect_left(low, thresh) / float(n)
        else:
            low_frac = len([x for x in vals if x < thresh]) / float(n)
        return p05_val, low_frac

    n_eq = vals.count(pivot)
    if n_low + n_eq > p05_idx:
        if n_low == 0 and n_eq == n:
            low_cnt = n if pivot < thresh else 0
        elif pivot > thresh:
            low_cnt = len([x for x in low if x < thresh]) if n_low else 0
        elif pivot == thresh:
            low_cnt = n_low
        else:
            low_cnt = len([x for x in vals if x < thresh])
        return pivot, low_cnt / float(n)

    s = sorted(vals)
    return s[p05_idx], bisect.bisect_left(s, thresh) / float(n)


def summarize_logprob_confidence(
    logprobs: Sequence[float],
    *,
    probs: Sequence[float] | None = None,
    margins: Sequence[float] | None = None,
    entropies: Sequence[float] | None = None,
    window_size: int = DEFAULT_CONFIDENCE_WINDOW,
    low_logprob_threshold: float = DEFAULT_LOW_LOGPROB_THRESHOLD,
    low_margin_threshold: float = DEFAULT_LOW_MARGIN_THRESHOLD,
) -> LogprobConfidence:
    """Compute per-page token confidence summary without requiring heavy numeric imports."""
    n = len(logprobs)
    w_eff = min(max(1, int(window_size)), max(1, n))
    if n == 0:
        return LogprobConfidence(
            n_tokens=0,
            mean_logprob=0.0,
            mean_prob=1.0,
            min_window_logprob=0.0,
            p05_logprob=0.0,
            low_conf_frac=0.0,
            window_size=int(window_size),
            low_logprob_threshold=float(low_logprob_threshold),
            mean_margin=0.0 if margins is not None else None,
            min_window_margin=0.0 if margins is not None else None,
            low_margin_frac=0.0 if margins is not None else None,
            low_margin_threshold=float(low_margin_threshold),
            mean_entropy=0.0 if entropies is not None else None,
            p05_margin=0.0 if margins is not None else None,
        )

    lps = [float(x) for x in logprobs]
    sum_lp = sum(lps)
    mean_lp = sum_lp / float(n)
    if probs is not None and len(probs) == n:
        mean_p = sum(float(p) for p in probs) / float(n)
    else:
        mean_p = sum(math.exp(max(-60.0, min(0.0, lp))) for lp in lps) / float(n)

    min_win_lp = _min_sliding_window_mean_floats(lps, w_eff, sum_val=sum_lp)
    p05_idx = min(n - 1, max(0, int(0.05 * (n - 1))))
    low_lp_thresh = float(low_logprob_threshold)
    p05_lp, low_conf_frac = _p05_and_low_frac(lps, sum_lp, p05_idx, low_lp_thresh)

    mean_m: float | None = None
    min_win_m: float | None = None
    p05_m: float | None = None
    low_m_frac: float | None = None
    low_m_thresh = float(low_margin_threshold)
    if margins is not None and len(margins) == n:
        m_vals = [float(m) for m in margins]
        sum_m = sum(m_vals)
        mean_m = sum_m / float(n)
        min_win_m = _min_sliding_window_mean_floats(m_vals, w_eff, sum_val=sum_m)
        p05_m, low_m_frac = _p05_and_low_frac(m_vals, sum_m, p05_idx, low_m_thresh)

    mean_ent: float | None = None
    if entropies is not None and len(entropies) == n:
        mean_ent = sum(float(e) for e in entropies) / float(n)

    return LogprobConfidence(
        n_tokens=n,
        mean_logprob=mean_lp,
        mean_prob=mean_p,
        min_window_logprob=min_win_lp,
        p05_logprob=p05_lp,
        low_conf_frac=low_conf_frac,
        window_size=int(window_size),
        low_logprob_threshold=low_lp_thresh,
        mean_margin=mean_m,
        min_window_margin=min_win_m,
        low_margin_frac=low_m_frac,
        low_margin_threshold=low_m_thresh,
        mean_entropy=mean_ent,
        p05_margin=p05_m,
    )
