"""Pure-CPU inline `logprob_confidence` and structural-conflict review queue (`ExtractConf`).

Combines zero-sync per-token/per-field logprob, top-2 margin, and entropy summaries
with JSON-schema `ExtractConf` risk features, printed-date role conflict checks,
unusable-OCR heuristics, set-disagreement router signals, and Clopper-Pearson
`fit_conformal_margin` safe-accept gating. Runs strictly on CPU using Python stdlib,
NumPy, `fast_shared.extractconf`, and `fast_decision_models.calibration`.
"""

from __future__ import annotations

import calendar
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
import json
import math
import re
import time
from typing import Any

import numpy as np

from fast_shared.extractconf import (
    ExtractConfCalibrator,
    compute_extractconf_risk,
    extract_extractconf_features,
    parse_json_schema_dict,
)

from .calibration import fit_conformal_margin

__all__ = [
    "DEFAULT_REVIEW_QUEUE_PROFILE",
    "REVIEW_QUEUE_FEATURE_NAMES",
    "DateRoleAnalysis",
    "FieldConfidenceSignals",
    "ReviewQueueBatchSummary",
    "ReviewQueueDecision",
    "ReviewQueueProfile",
    "align_token_logprobs_to_fields",
    "analyze_date_role_conflict",
    "calibrate_review_conformal_margin",
    "extract_printed_dates",
    "fit_review_queue_profile",
    "locate_json_field_value_spans",
    "score_review_candidate",
    "triage_review_queue",
]

_NEUTRAL_MARGIN: float = 4.0
_TYPOGRAPHIC_DASHES: str = chr(8211) + chr(8212) + r"\-"

_MONTHS: dict[str, int] = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
}
_MONTHS["sept"] = 9

_MONTH_RE = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_YEAR_RE = r"(?:19|20)\d{2}"
_DATES_RE = re.compile(
    rf"(?<!\w)(?:(?P<month>{_MONTH_RE})[ \t\n]+(?:(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:,[ \t\n]*|[ \t\n]+))?(?P<year>{_YEAR_RE})"
    rf"|(?P<us_m>\d{{1,2}})/(?P<us_d>\d{{1,2}})/(?P<us_y>{_YEAR_RE}|\d{{2}})"
    rf"|(?P<iso_y>{_YEAR_RE})(?:-(?P<iso_m>\d{{2}})(?:-(?P<iso_d>\d{{2}}))?)?)"
    rf"(?![\w/-])",
    re.IGNORECASE,
)
_LABEL_RE = re.compile(
    rf"^[ \t]*(?:(?:date[ \t]+issued|date)[ \t]*[:{_TYPOGRAPHIC_DASHES}]|"
    rf"(?:dated|issued|signed|submitted|adopted)(?:[ \t]+on)?"
    rf"(?:[ \t]*[:{_TYPOGRAPHIC_DASHES}]|[ \t]+))[ \t]*",
    re.MULTILINE | re.IGNORECASE,
)
_WEEKDAY_RE = (
    r"(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"Mon|Tue|Wed|Thu|Fri|Sat|Sun)\.?,?[ \t]*)?"
)
_LEADING_RE = re.compile(rf"^[ \t]*{_WEEKDAY_RE}$", re.IGNORECASE)
_COLLAPSED_HEADER_RE = re.compile(
    r"(?:^|\n)[ \t]*to[ \t]*:[ \t]*\n[ \t]*from[ \t]*:[ \t]*\n$",
    re.IGNORECASE,
)
_DAMAGED_DATE_RE = re.compile(r"\?|\ufffd|\d{1,4}[-/.]\s*[_?X]|[_]{2,}", re.IGNORECASE)

REVIEW_QUEUE_FEATURE_NAMES: tuple[str, ...] = (
    "extractconf_risk",
    "has_inline_logprobs",
    "overall_mean_logprob",
    "overall_p05_logprob",
    "overall_low_conf_frac",
    "overall_mean_top2_margin",
    "overall_min_top2_margin",
    "overall_mean_entropy",
    "status_mean_logprob",
    "status_min_top2_margin",
    "category_mean_logprob",
    "category_min_top2_margin",
    "multi_item_mean_logprob",
    "multi_item_min_top2_margin",
    "date_mean_logprob",
    "date_min_top2_margin",
    "worst_field_mean_logprob",
    "worst_field_min_top2_margin",
    "date_role_mismatch",
    "date_role_ambiguous",
    "date_not_in_source",
    "competing_dates_populated",
    "short_usable_stub",
    "low_alpha_ratio",
    "set_excluded",
    "router_top1_disagree",
    "router_prob_deficit",
    "set_size_norm",
    "auxiliary_conflict_score",
    "long_completion_tail",
)


def _sigmoid(z: float) -> float:
    clamped = max(-30.0, min(30.0, float(z)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return None


def _as_sequence_items(val: Any) -> list[Any]:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        return list(val)
    return []


@dataclass(frozen=True, slots=True)
class FieldConfidenceSignals:
    """Inline per-field (or overall) token logprob, margin, and entropy summary."""

    field_name: str
    n_tokens: int = 0
    mean_logprob: float = 0.0
    min_logprob: float = 0.0
    mean_top2_margin: float = _NEUTRAL_MARGIN
    min_top2_margin: float = _NEUTRAL_MARGIN
    mean_chosen_margin: float = _NEUTRAL_MARGIN
    min_chosen_margin: float = _NEUTRAL_MARGIN
    mean_entropy: float = 0.0
    max_entropy: float = 0.0
    p05_logprob: float | None = None
    low_conf_frac: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "field_name": self.field_name,
            "n_tokens": int(self.n_tokens),
            "mean_logprob": round(float(self.mean_logprob), 6),
            "min_logprob": round(float(self.min_logprob), 6),
            "mean_top2_margin": round(float(self.mean_top2_margin), 6),
            "min_top2_margin": round(float(self.min_top2_margin), 6),
            "mean_chosen_margin": round(float(self.mean_chosen_margin), 6),
            "min_chosen_margin": round(float(self.min_chosen_margin), 6),
            "mean_entropy": round(float(self.mean_entropy), 6),
            "max_entropy": round(float(self.max_entropy), 6),
        }
        if self.p05_logprob is not None:
            out["p05_logprob"] = round(float(self.p05_logprob), 6)
        if self.low_conf_frac is not None:
            out["low_conf_frac"] = round(float(self.low_conf_frac), 6)
        return out

    @classmethod
    def from_mapping(cls, field_name: str, raw: Mapping[str, Any]) -> FieldConfidenceSignals:
        n_tok_raw = _as_finite_float(raw.get("n_tokens"))
        n_tokens = max(0, int(round(n_tok_raw))) if n_tok_raw is not None else 0
        mean_lp = _as_finite_float(raw.get("mean_logprob"))
        min_lp = _as_finite_float(raw.get("min_logprob"))
        mean_t2 = _as_finite_float(raw.get("mean_top2_margin"))
        min_t2 = _as_finite_float(raw.get("min_top2_margin"))
        mean_cm = _as_finite_float(raw.get("mean_chosen_margin"))
        min_cm = _as_finite_float(raw.get("min_chosen_margin"))
        mean_ent = _as_finite_float(raw.get("mean_entropy"))
        max_ent = _as_finite_float(raw.get("max_entropy"))
        p05_lp = _as_finite_float(raw.get("p05_logprob"))
        low_cf = _as_finite_float(raw.get("low_conf_frac"))
        return cls(
            field_name=str(field_name),
            n_tokens=n_tokens,
            mean_logprob=0.0 if mean_lp is None else mean_lp,
            min_logprob=(0.0 if mean_lp is None else mean_lp) if min_lp is None else min_lp,
            mean_top2_margin=_NEUTRAL_MARGIN if mean_t2 is None else mean_t2,
            min_top2_margin=(_NEUTRAL_MARGIN if mean_t2 is None else mean_t2) if min_t2 is None else min_t2,
            mean_chosen_margin=(
                (_NEUTRAL_MARGIN if mean_t2 is None else mean_t2) if mean_cm is None else mean_cm
            ),
            min_chosen_margin=(
                (_NEUTRAL_MARGIN if min_t2 is None else min_t2) if min_cm is None else min_cm
            ),
            mean_entropy=0.0 if mean_ent is None else max(0.0, mean_ent),
            max_entropy=max(
                0.0 if mean_ent is None else max(0.0, mean_ent),
                0.0 if max_ent is None else max(0.0, max_ent),
            ),
            p05_logprob=p05_lp,
            low_conf_frac=None if low_cf is None else max(0.0, min(1.0, low_cf)),
        )


@dataclass(frozen=True, slots=True)
class DateRoleAnalysis:
    """Printed-date extraction and header dateline role conflict diagnostics."""

    printed_dates: tuple[str, ...]
    distinct_full_dates: tuple[str, ...]
    role_verdict: str
    supported_date: str | None
    competing_dates_populated: bool
    date_role_mismatch: bool
    date_role_ambiguous: bool
    date_not_in_source: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "printed_dates": list(self.printed_dates),
            "distinct_full_dates": list(self.distinct_full_dates),
            "role_verdict": self.role_verdict,
            "supported_date": self.supported_date,
            "competing_dates_populated": self.competing_dates_populated,
            "date_role_mismatch": self.date_role_mismatch,
            "date_role_ambiguous": self.date_role_ambiguous,
            "date_not_in_source": self.date_not_in_source,
        }


@dataclass(frozen=True, slots=True)
class ReviewQueueProfile:
    """Configuration, risk floors, optional L2 logistic weights, and conformal gate."""

    status_field: str = "extraction_status"
    usable_status_value: str = "usable"
    category_field: str = "category_label"
    multi_item_field: str = "is_multi_item"
    date_field: str = "document_date"
    tracked_fields: tuple[str, ...] = (
        "extraction_status",
        "category_label",
        "is_multi_item",
        "document_date",
    )
    min_usable_chars: int = 250
    min_alpha_ratio: float = 0.45
    completion_tail_threshold: int = 360
    max_router_set_size: int = 4
    low_conf_logprob_threshold: float = -0.5
    header_window_chars: int = 2000
    floor_invalid_schema: float = 10.0
    floor_truncated_length: float = 9.0
    floor_ungrounded_base: float = 4.5
    floor_ungrounded_step: float = 0.5
    floor_ungrounded_cap: int = 4
    floor_multi_item: float = 5.0
    floor_date_role_mismatch: float = 3.5
    floor_non_usable: float = 3.2
    floor_short_usable_stub: float = 3.0
    floor_risk_band: float = 0.85
    conformal_margin: float | None = None
    conformal_achieved: bool = False
    conformal_noise_band: float = 0.0
    conformal_target_error: float = 0.10
    conformal_delta: float = 0.05
    conformal_meta: dict[str, Any] = field(default_factory=dict)
    feature_names: tuple[str, ...] = REVIEW_QUEUE_FEATURE_NAMES
    feature_mean: tuple[float, ...] | None = None
    feature_std: tuple[float, ...] | None = None
    feature_weights: tuple[float, ...] | None = None
    feature_bias: float = 0.0

    def __post_init__(self) -> None:
        if self.min_usable_chars < 0:
            raise ValueError("min_usable_chars must be non-negative.")
        if not (0.0 <= self.min_alpha_ratio <= 1.0):
            raise ValueError("min_alpha_ratio must lie in [0, 1].")
        if self.max_router_set_size <= 0:
            raise ValueError("max_router_set_size must be positive.")
        if not (0.0 < self.floor_risk_band < 1.0):
            raise ValueError("floor_risk_band must lie strictly in (0, 1).")
        if self.conformal_margin is not None and (
            not math.isfinite(self.conformal_margin) or self.conformal_margin < 0.0
        ):
            raise ValueError("conformal_margin must be finite and non-negative.")
        if not math.isfinite(self.conformal_noise_band) or self.conformal_noise_band < 0.0:
            raise ValueError("conformal_noise_band must be finite and non-negative.")
        if self.feature_weights is not None:
            n = len(self.feature_names)
            if (
                self.feature_mean is None
                or self.feature_std is None
                or len(self.feature_weights) != n
                or len(self.feature_mean) != n
                or len(self.feature_std) != n
            ):
                raise ValueError("feature_mean, feature_std, and feature_weights must match feature_names length.")

    @property
    def is_calibrated(self) -> bool:
        return self.feature_weights is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_field": self.status_field,
            "usable_status_value": self.usable_status_value,
            "category_field": self.category_field,
            "multi_item_field": self.multi_item_field,
            "date_field": self.date_field,
            "tracked_fields": list(self.tracked_fields),
            "min_usable_chars": int(self.min_usable_chars),
            "min_alpha_ratio": float(self.min_alpha_ratio),
            "completion_tail_threshold": int(self.completion_tail_threshold),
            "max_router_set_size": int(self.max_router_set_size),
            "low_conf_logprob_threshold": float(self.low_conf_logprob_threshold),
            "header_window_chars": int(self.header_window_chars),
            "floor_invalid_schema": float(self.floor_invalid_schema),
            "floor_truncated_length": float(self.floor_truncated_length),
            "floor_ungrounded_base": float(self.floor_ungrounded_base),
            "floor_ungrounded_step": float(self.floor_ungrounded_step),
            "floor_ungrounded_cap": int(self.floor_ungrounded_cap),
            "floor_multi_item": float(self.floor_multi_item),
            "floor_date_role_mismatch": float(self.floor_date_role_mismatch),
            "floor_non_usable": float(self.floor_non_usable),
            "floor_short_usable_stub": float(self.floor_short_usable_stub),
            "floor_risk_band": float(self.floor_risk_band),
            "conformal_margin": None if self.conformal_margin is None else float(self.conformal_margin),
            "conformal_achieved": bool(self.conformal_achieved),
            "conformal_noise_band": float(self.conformal_noise_band),
            "conformal_target_error": float(self.conformal_target_error),
            "conformal_delta": float(self.conformal_delta),
            "conformal_meta": dict(self.conformal_meta),
            "feature_names": list(self.feature_names),
            "feature_mean": None if self.feature_mean is None else [float(x) for x in self.feature_mean],
            "feature_std": None if self.feature_std is None else [float(x) for x in self.feature_std],
            "feature_weights": None if self.feature_weights is None else [float(x) for x in self.feature_weights],
            "feature_bias": float(self.feature_bias),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewQueueProfile:
        return cls(
            status_field=str(data.get("status_field", "extraction_status")),
            usable_status_value=str(data.get("usable_status_value", "usable")),
            category_field=str(data.get("category_field", "category_label")),
            multi_item_field=str(data.get("multi_item_field", "is_multi_item")),
            date_field=str(data.get("date_field", "document_date")),
            tracked_fields=tuple(
                str(x)
                for x in data.get(
                    "tracked_fields",
                    ("extraction_status", "category_label", "is_multi_item", "document_date"),
                )
            ),
            min_usable_chars=int(data.get("min_usable_chars", 250)),
            min_alpha_ratio=float(data.get("min_alpha_ratio", 0.45)),
            completion_tail_threshold=int(data.get("completion_tail_threshold", 360)),
            max_router_set_size=int(data.get("max_router_set_size", 4)),
            low_conf_logprob_threshold=float(data.get("low_conf_logprob_threshold", -0.5)),
            header_window_chars=int(data.get("header_window_chars", 2000)),
            floor_invalid_schema=float(data.get("floor_invalid_schema", 10.0)),
            floor_truncated_length=float(data.get("floor_truncated_length", 9.0)),
            floor_ungrounded_base=float(data.get("floor_ungrounded_base", 4.5)),
            floor_ungrounded_step=float(data.get("floor_ungrounded_step", 0.5)),
            floor_ungrounded_cap=int(data.get("floor_ungrounded_cap", 4)),
            floor_multi_item=float(data.get("floor_multi_item", 5.0)),
            floor_date_role_mismatch=float(data.get("floor_date_role_mismatch", 3.5)),
            floor_non_usable=float(data.get("floor_non_usable", 3.2)),
            floor_short_usable_stub=float(data.get("floor_short_usable_stub", 3.0)),
            floor_risk_band=float(data.get("floor_risk_band", 0.85)),
            conformal_margin=(
                None if data.get("conformal_margin") is None else float(data["conformal_margin"])
            ),
            conformal_achieved=bool(data.get("conformal_achieved", False)),
            conformal_noise_band=float(data.get("conformal_noise_band", 0.0)),
            conformal_target_error=float(data.get("conformal_target_error", 0.10)),
            conformal_delta=float(data.get("conformal_delta", 0.05)),
            conformal_meta=dict(data.get("conformal_meta") or {}),
            feature_names=tuple(str(x) for x in data.get("feature_names", REVIEW_QUEUE_FEATURE_NAMES)),
            feature_mean=(
                None if data.get("feature_mean") is None else tuple(float(x) for x in data["feature_mean"])
            ),
            feature_std=(
                None if data.get("feature_std") is None else tuple(float(x) for x in data["feature_std"])
            ),
            feature_weights=(
                None if data.get("feature_weights") is None else tuple(float(x) for x in data["feature_weights"])
            ),
            feature_bias=float(data.get("feature_bias", 0.0)),
        )

    @classmethod
    def from_json(cls, payload: str) -> ReviewQueueProfile:
        return cls.from_dict(json.loads(payload))


DEFAULT_REVIEW_QUEUE_PROFILE = ReviewQueueProfile()


@dataclass(frozen=True, slots=True)
class ReviewQueueDecision:
    """Single scored record decision for human or high-tier review triage."""

    record_id: str
    priority_score: float
    risk_probability: float
    floor_risk: float
    normalized_risk: float
    conformal_distance: float
    escalate: bool
    hard_trigger: bool
    conformal_safe_accept: bool
    has_inline_logprobs: bool
    extractconf_risk: float
    completion_tokens: int
    reasons: tuple[str, ...]
    structural_flags: tuple[str, ...]
    worst_field: str | None
    overall_signals: FieldConfidenceSignals
    field_signals: tuple[FieldConfidenceSignals, ...]
    date_analysis: DateRoleAnalysis | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "priority_score": round(float(self.priority_score), 6),
            "risk_probability": round(float(self.risk_probability), 6),
            "floor_risk": round(float(self.floor_risk), 6),
            "normalized_risk": round(float(self.normalized_risk), 6),
            "conformal_distance": round(float(self.conformal_distance), 6),
            "escalate": bool(self.escalate),
            "hard_trigger": bool(self.hard_trigger),
            "conformal_safe_accept": bool(self.conformal_safe_accept),
            "has_inline_logprobs": bool(self.has_inline_logprobs),
            "extractconf_risk": round(float(self.extractconf_risk), 6),
            "completion_tokens": int(self.completion_tokens),
            "reasons": list(self.reasons),
            "structural_flags": list(self.structural_flags),
            "worst_field": self.worst_field,
            "overall_signals": self.overall_signals.to_dict(),
            "field_signals": {fs.field_name: fs.to_dict() for fs in self.field_signals},
            "date_analysis": None if self.date_analysis is None else self.date_analysis.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ReviewQueueBatchSummary:
    """Batch review-queue triage output with deterministic ranking and latency receipt."""

    total_records: int
    reviewed_count: int
    accepted_count: int
    review_rate: float
    hard_trigger_count: int
    conformal_safe_accept_count: int
    inline_logprob_count: int
    mode: str
    reason_counts: dict[str, int]
    escalated_ids: tuple[str, ...]
    accepted_ids: tuple[str, ...]
    decisions: tuple[ReviewQueueDecision, ...]
    elapsed_ms: float
    ms_per_record: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": int(self.total_records),
            "reviewed_count": int(self.reviewed_count),
            "accepted_count": int(self.accepted_count),
            "review_rate": round(float(self.review_rate), 6),
            "hard_trigger_count": int(self.hard_trigger_count),
            "conformal_safe_accept_count": int(self.conformal_safe_accept_count),
            "inline_logprob_count": int(self.inline_logprob_count),
            "mode": self.mode,
            "reason_counts": dict(self.reason_counts),
            "escalated_ids": list(self.escalated_ids),
            "accepted_ids": list(self.accepted_ids),
            "decisions": [d.to_dict() for d in self.decisions],
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "ms_per_record": round(float(self.ms_per_record), 4),
        }


def locate_json_field_value_spans(raw_text: str) -> dict[str, tuple[int, int]]:
    """Return exact `(start_char, end_char)` spans for every top-level JSON field value."""
    if not isinstance(raw_text, str) or not raw_text:
        return {}
    spans: dict[str, tuple[int, int]] = {}
    dec = json.JSONDecoder()
    n = len(raw_text)
    idx = 0
    while idx < n and raw_text[idx].isspace():
        idx += 1
    if idx >= n or raw_text[idx] != "{":
        return spans
    idx += 1
    while idx < n:
        while idx < n and raw_text[idx].isspace():
            idx += 1
        if idx >= n or raw_text[idx] == "}":
            break
        if raw_text[idx] == ",":
            idx += 1
            continue
        try:
            key, idx = dec.raw_decode(raw_text, idx)
        except json.JSONDecodeError:
            break
        while idx < n and raw_text[idx].isspace():
            idx += 1
        if idx >= n or raw_text[idx] != ":":
            break
        idx += 1
        while idx < n and raw_text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        val_start = idx
        try:
            _val, val_end = dec.raw_decode(raw_text, idx)
        except json.JSONDecodeError:
            break
        eff_start, eff_end = val_start, val_end
        if eff_end - eff_start >= 2 and raw_text[eff_start] == '"' and raw_text[eff_end - 1] == '"':
            eff_start += 1
            eff_end -= 1
            if eff_start == eff_end:
                eff_start, eff_end = val_start, val_end
        spans[str(key)] = (eff_start, eff_end)
        idx = val_end
    return spans


def _summarize_token_slice(
    field_name: str,
    logprobs: Sequence[float],
    top2_margins: Sequence[float],
    chosen_margins: Sequence[float],
    entropies: Sequence[float],
    indices: Sequence[int],
    *,
    include_tail_stats: bool = False,
    low_conf_threshold: float = -0.5,
) -> FieldConfidenceSignals:
    if not indices:
        return FieldConfidenceSignals(
            field_name=field_name,
            n_tokens=0,
            p05_logprob=0.0 if include_tail_stats else None,
            low_conf_frac=0.0 if include_tail_stats else None,
        )
    lps = [float(logprobs[i]) for i in indices]
    t2m = [float(top2_margins[i]) for i in indices]
    cm = [float(chosen_margins[i]) for i in indices]
    ents = [max(0.0, float(entropies[i])) for i in indices]
    n_tok = len(indices)
    p05_lp: float | None = None
    low_cf: float | None = None
    if include_tail_stats:
        p05_lp = float(np.percentile(np.asarray(lps, dtype=np.float64), 5))
        low_cf = sum(1 for x in lps if x < low_conf_threshold) / float(n_tok)
    return FieldConfidenceSignals(
        field_name=field_name,
        n_tokens=n_tok,
        mean_logprob=sum(lps) / float(n_tok),
        min_logprob=min(lps),
        mean_top2_margin=sum(t2m) / float(n_tok),
        min_top2_margin=min(t2m),
        mean_chosen_margin=sum(cm) / float(n_tok),
        min_chosen_margin=min(cm),
        mean_entropy=sum(ents) / float(n_tok),
        max_entropy=max(ents),
        p05_logprob=p05_lp,
        low_conf_frac=low_cf,
    )


def align_token_logprobs_to_fields(
    raw_text: str,
    token_offsets: Sequence[tuple[int, int]],
    logprobs: Sequence[float],
    top2_margins: Sequence[float] | None = None,
    chosen_margins: Sequence[float] | None = None,
    entropies: Sequence[float] | None = None,
    *,
    tracked_fields: Sequence[str] | None = None,
    low_conf_threshold: float = -0.5,
) -> dict[str, Any]:
    """Map inline per-token decode telemetry onto overall and per-field JSON value summaries."""
    n_tok = len(token_offsets)
    if len(logprobs) != n_tok:
        raise ValueError(f"token_offsets ({n_tok}) and logprobs ({len(logprobs)}) must have equal length.")
    t2m = [_NEUTRAL_MARGIN] * n_tok if top2_margins is None else [float(x) for x in top2_margins]
    if len(t2m) != n_tok:
        raise ValueError("top2_margins must match token_offsets length.")
    cm = list(t2m) if chosen_margins is None else [float(x) for x in chosen_margins]
    if len(cm) != n_tok:
        raise ValueError("chosen_margins must match token_offsets length.")
    ents = [0.0] * n_tok if entropies is None else [max(0.0, float(x)) for x in entropies]
    if len(ents) != n_tok:
        raise ValueError("entropies must match token_offsets length.")

    field_spans = locate_json_field_value_spans(raw_text)
    target_fields = list(field_spans.keys()) if tracked_fields is None else [str(f) for f in tracked_fields]
    per_field: dict[str, FieldConfidenceSignals] = {}
    for fname in target_fields:
        span = field_spans.get(fname)
        if span is None:
            continue
        s_ch, e_ch = span
        idxs = [i for i, (ts, te) in enumerate(token_offsets) if te > s_ch and ts < e_ch]
        if not idxs:
            idxs = [i for i, (ts, te) in enumerate(token_offsets) if te >= s_ch and ts <= e_ch]
        per_field[fname] = _summarize_token_slice(
            fname,
            logprobs,
            t2m,
            cm,
            ents,
            idxs,
        )

    all_idx = list(range(n_tok))
    overall = _summarize_token_slice(
        "overall",
        logprobs,
        t2m,
        cm,
        ents,
        all_idx,
        include_tail_stats=True,
        low_conf_threshold=low_conf_threshold,
    )
    telemetry = {
        "mean_h_pre": round(overall.mean_entropy, 6),
        "max_h_pre": round(overall.max_entropy, 6),
        "mean_neg_log_z_valid": 0.0,
        "max_neg_log_z_valid": 0.0,
        "mean_top2_margin": round(overall.mean_top2_margin, 6),
        "min_top2_margin": round(overall.min_top2_margin, 6),
        "mask_fallbacks": 0,
        "steps": max(1, n_tok),
    }
    return {
        "overall": overall,
        "fields": per_field,
        "telemetry": telemetry,
    }


def extract_printed_dates(text: str) -> list[tuple[str, str, int, int]]:
    """Extract calendar-validated printed dates as `(iso_value, verbatim, start, end)`."""
    if not isinstance(text, str) or not text:
        return []
    result: list[tuple[str, str, int, int]] = []
    for match in _DATES_RE.finditer(text):
        if match["month"]:
            year = int(match["year"])
            month = _MONTHS[match["month"].rstrip(".").casefold()]
            day = int(match["day"]) if match["day"] else None
        elif match["us_m"]:
            year = int(match["us_y"])
            if len(match["us_y"]) == 2:
                year += 1900 if year >= 69 else 2000
            month, day = int(match["us_m"]), int(match["us_d"])
        else:
            year = int(match["iso_y"])
            month = int(match["iso_m"]) if match["iso_m"] else None
            day = int(match["iso_d"]) if match["iso_d"] else None
        try:
            date(year, month or 1, day or 1)
            if month == 0 or day == 0:
                continue
        except ValueError:
            continue
        value = f"{year:04d}"
        if month is not None:
            value += f"-{month:02d}"
        if day is not None:
            value += f"-{day:02d}"
        result.append((value, match.group(), match.start(), match.end()))
    return result


def analyze_date_role_conflict(
    text: str,
    predicted_date: str | None = None,
    *,
    header_window_chars: int = 2000,
) -> DateRoleAnalysis:
    """Analyze printed dates and header datelines for competing-date and role conflicts."""
    dates = extract_printed_dates(text)
    header = text[: max(0, int(header_window_chars))] if isinstance(text, str) else ""
    supported: dict[str, str] = {}
    damaged = False

    for match in _LABEL_RE.finditer(header):
        following = header[match.end() :]
        direct = following.split("\n", 1)[0]
        line_start = match.end()
        line = direct
        if not direct.strip():
            next_lines = list(re.finditer(r"\n([^\n]*)", following))[:3]
            target_index = 2 if _COLLAPSED_HEADER_RE.search(header[: match.start()]) else 0
            if len(next_lines) <= target_index:
                continue
            value_line = next_lines[target_index]
            line = value_line.group(1)
            line_start += value_line.start(1)
        for val, quote, start_pos, end_pos in dates:
            if line_start <= start_pos < line_start + len(line) and end_pos <= len(header):
                if _LEADING_RE.fullmatch(text[line_start:start_pos]):
                    supported.setdefault(val, quote)
        damaged = damaged or bool(_DAMAGED_DATE_RE.search(line[:45]))

    if len(supported) > 1 or damaged:
        role_verdict = "ambiguous"
        supported_date: str | None = None
    elif not supported:
        role_verdict = "insufficient"
        supported_date = None
    else:
        role_verdict = "supported"
        supported_date = next(iter(supported))

    all_vals = tuple(dict.fromkeys(d[0] for d in dates))
    full_dates = tuple(dict.fromkeys(d[0] for d in dates if len(d[0]) == 10))
    pred_clean = str(predicted_date).strip() if predicted_date is not None and str(predicted_date).strip() else None

    return DateRoleAnalysis(
        printed_dates=all_vals,
        distinct_full_dates=full_dates,
        role_verdict=role_verdict,
        supported_date=supported_date,
        competing_dates_populated=bool(pred_clean is not None and len(full_dates) >= 2),
        date_role_mismatch=bool(
            pred_clean is not None and role_verdict == "supported" and supported_date != pred_clean
        ),
        date_role_ambiguous=bool(pred_clean is not None and role_verdict == "ambiguous"),
        date_not_in_source=bool(pred_clean is not None and pred_clean not in all_vals),
    )


def _normalize_inline_signals(
    *,
    raw_text: str | None,
    overall_signals: FieldConfidenceSignals | Mapping[str, Any] | None,
    field_signals: Mapping[str, FieldConfidenceSignals | Mapping[str, Any]] | None,
    token_offsets: Sequence[tuple[int, int]] | None,
    token_logprobs: Sequence[float] | None,
    token_top2_margins: Sequence[float] | None,
    token_chosen_margins: Sequence[float] | None,
    token_entropies: Sequence[float] | None,
    telemetry: Any,
    profile: ReviewQueueProfile,
) -> tuple[bool, FieldConfidenceSignals, dict[str, FieldConfidenceSignals], Any]:
    if token_offsets is not None and token_logprobs is not None:
        aligned = align_token_logprobs_to_fields(
            raw_text or "",
            token_offsets,
            token_logprobs,
            token_top2_margins,
            token_chosen_margins,
            token_entropies,
            tracked_fields=None,
            low_conf_threshold=profile.low_conf_logprob_threshold,
        )
        ov: FieldConfidenceSignals = aligned["overall"]
        fmap: dict[str, FieldConfidenceSignals] = dict(aligned["fields"])
        tel_out = aligned["telemetry"] if telemetry is None else telemetry
        return ov.n_tokens > 0, ov, fmap, tel_out

    fmap_norm: dict[str, FieldConfidenceSignals] = {}
    if isinstance(field_signals, Mapping):
        for fname, val in field_signals.items():
            if isinstance(val, FieldConfidenceSignals):
                fmap_norm[str(fname)] = val
            elif isinstance(val, Mapping):
                fmap_norm[str(fname)] = FieldConfidenceSignals.from_mapping(str(fname), val)

    ov_norm: FieldConfidenceSignals | None = None
    if isinstance(overall_signals, FieldConfidenceSignals):
        ov_norm = overall_signals
    elif isinstance(overall_signals, Mapping):
        ov_norm = FieldConfidenceSignals.from_mapping("overall", overall_signals)

    has_inline = False
    if ov_norm is not None and (
        ov_norm.n_tokens > 0
        or ov_norm.mean_logprob != 0.0
        or ov_norm.mean_entropy > 0.0
        or ov_norm.min_top2_margin != _NEUTRAL_MARGIN
    ):
        has_inline = True
    elif any(
        fs.n_tokens > 0 or fs.mean_logprob != 0.0 or fs.min_top2_margin != _NEUTRAL_MARGIN
        for fs in fmap_norm.values()
    ):
        has_inline = True

    if ov_norm is None:
        if fmap_norm:
            vals = list(fmap_norm.values())
            tot_tok = sum(max(0, v.n_tokens) for v in vals)
            mean_lp = sum(v.mean_logprob for v in vals) / float(len(vals))
            min_lp = min(v.min_logprob for v in vals)
            mean_t2 = sum(v.mean_top2_margin for v in vals) / float(len(vals))
            min_t2 = min(v.min_top2_margin for v in vals)
            mean_cm = sum(v.mean_chosen_margin for v in vals) / float(len(vals))
            min_cm = min(v.min_chosen_margin for v in vals)
            mean_ent = sum(v.mean_entropy for v in vals) / float(len(vals))
            max_ent = max(v.max_entropy for v in vals)
            low_cf = sum(1 for v in vals if v.mean_logprob < profile.low_conf_logprob_threshold) / float(len(vals))
            ov_norm = FieldConfidenceSignals(
                field_name="overall",
                n_tokens=tot_tok,
                mean_logprob=mean_lp,
                min_logprob=min_lp,
                mean_top2_margin=mean_t2,
                min_top2_margin=min_t2,
                mean_chosen_margin=mean_cm,
                min_chosen_margin=min_cm,
                mean_entropy=mean_ent,
                max_entropy=max_ent,
                p05_logprob=min_lp,
                low_conf_frac=low_cf,
            )
        else:
            ov_norm = FieldConfidenceSignals(
                field_name="overall",
                n_tokens=0,
                p05_logprob=0.0,
                low_conf_frac=0.0,
            )

    tel_eff = telemetry
    if tel_eff is None and has_inline:
        tel_eff = {
            "mean_h_pre": ov_norm.mean_entropy,
            "max_h_pre": ov_norm.max_entropy,
            "mean_neg_log_z_valid": 0.0,
            "max_neg_log_z_valid": 0.0,
            "mean_top2_margin": ov_norm.mean_top2_margin,
            "min_top2_margin": ov_norm.min_top2_margin,
            "mask_fallbacks": 0,
            "steps": max(1, ov_norm.n_tokens),
        }
    return has_inline, ov_norm, fmap_norm, tel_eff


def _heuristic_risk_probability(
    features: Mapping[str, float],
) -> float:
    has_lp = features["has_inline_logprobs"] > 0.5
    z = -2.4
    z += 2.4 * features["extractconf_risk"]
    if has_lp:
        z += 1.6 * max(0.0, -features["overall_mean_logprob"] - 0.15)
        z += 1.8 * max(0.0, -features["worst_field_mean_logprob"] - 0.25)
        z += 1.8 * features["overall_low_conf_frac"]
        z += 1.6 * max(0.0, 2.5 - features["worst_field_min_top2_margin"]) / 2.5
        z += 1.2 * min(features["overall_mean_entropy"], 3.0) / 3.0
    z += 1.8 * features["date_role_mismatch"]
    z += 1.2 * features["date_role_ambiguous"]
    z += 1.1 * features["date_not_in_source"]
    z += 0.7 * features["competing_dates_populated"]
    z += 1.6 * features["set_excluded"]
    z += 0.6 * features["router_top1_disagree"]
    z += 1.4 * features["router_prob_deficit"]
    z += 0.5 * features["set_size_norm"]
    z += 1.2 * features["auxiliary_conflict_score"]
    z += 1.2 * features["short_usable_stub"]
    z += 1.0 * features["low_alpha_ratio"]
    z += 0.8 * features["long_completion_tail"]
    return _sigmoid(z)


def _extract_candidate_components(
    *,
    record_id: str,
    parsed: Mapping[str, Any] | None = None,
    response_text: str | None = None,
    source_text: str | None = None,
    json_schema: Mapping[str, Any] | str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    max_tokens: int = 768,
    valid_json: bool = True,
    valid_schema: bool = True,
    finish_reason: str = "stop",
    repaired: bool = False,
    ungrounded_fields: Sequence[str] = (),
    overall_signals: FieldConfidenceSignals | Mapping[str, Any] | None = None,
    field_signals: Mapping[str, FieldConfidenceSignals | Mapping[str, Any]] | None = None,
    token_offsets: Sequence[tuple[int, int]] | None = None,
    token_logprobs: Sequence[float] | None = None,
    token_top2_margins: Sequence[float] | None = None,
    token_chosen_margins: Sequence[float] | None = None,
    token_entropies: Sequence[float] | None = None,
    telemetry: Any = None,
    allowed_label_set: Sequence[str] | None = None,
    router_top1_label: str | None = None,
    router_top1_prob: float | None = None,
    router_pred_prob: float | None = None,
    auxiliary_conflict_score: float = 0.0,
    predicted_status: str | None = None,
    predicted_category: str | None = None,
    predicted_multi_item: bool | None = None,
    predicted_date: str | None = None,
    extractconf_calibrator: ExtractConfCalibrator | None = None,
    profile: ReviewQueueProfile = DEFAULT_REVIEW_QUEUE_PROFILE,
    _parsed_schema: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], float, bool, list[str], list[str], float, bool, FieldConfidenceSignals, dict[str, FieldConfidenceSignals], str | None, DateRoleAnalysis | None]:
    parsed_obj: Mapping[str, Any] | None = parsed if isinstance(parsed, Mapping) else None
    if parsed_obj is None and isinstance(response_text, str) and response_text.strip() and valid_json:
        try:
            loaded = json.loads(response_text)
            if isinstance(loaded, Mapping):
                parsed_obj = loaded
        except json.JSONDecodeError:
            parsed_obj = None
            valid_json = False

    has_inline, ov_sig, fmap_sig, tel_eff = _normalize_inline_signals(
        raw_text=response_text,
        overall_signals=overall_signals,
        field_signals=field_signals,
        token_offsets=token_offsets,
        token_logprobs=token_logprobs,
        token_top2_margins=token_top2_margins,
        token_chosen_margins=token_chosen_margins,
        token_entropies=token_entropies,
        telemetry=telemetry,
        profile=profile,
    )

    ungr_list = [str(x) for x in _as_sequence_items(ungrounded_fields) if x]
    eff_repaired = bool(repaired or ungr_list)
    schema_obj = _parsed_schema if _parsed_schema is not None else parse_json_schema_dict(json_schema)

    ec_feats = extract_extractconf_features(
        parsed=parsed_obj,
        response_text=response_text,
        json_schema=schema_obj,
        prompt_tokens=int(prompt_tokens),
        completion_tokens=int(completion_tokens),
        max_tokens=int(max_tokens),
        valid_json=bool(valid_json),
        valid_schema=bool(valid_schema),
        finish_reason=str(finish_reason or "stop"),
        repaired=eff_repaired,
        telemetry=tel_eff,
        _already_parsed=True,
    )
    if extractconf_calibrator is not None:
        ec_risk = float(extractconf_calibrator.predict_risk(ec_feats))
    else:
        ec_risk = float(
            compute_extractconf_risk(
                parsed=parsed_obj,
                response_text=response_text,
                json_schema=schema_obj,
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                max_tokens=int(max_tokens),
                valid_json=bool(valid_json),
                valid_schema=bool(valid_schema),
                finish_reason=str(finish_reason or "stop"),
                repaired=eff_repaired,
                telemetry=tel_eff,
            )
        )

    eff_status = predicted_status
    if eff_status is None and parsed_obj is not None and profile.status_field in parsed_obj:
        raw_st = parsed_obj.get(profile.status_field)
        eff_status = None if raw_st is None else str(raw_st)

    eff_category = predicted_category
    if eff_category is None and parsed_obj is not None and profile.category_field in parsed_obj:
        raw_cat = parsed_obj.get(profile.category_field)
        eff_category = None if raw_cat is None else str(raw_cat)

    if predicted_multi_item is not None:
        eff_multi_item = bool(predicted_multi_item)
    elif parsed_obj is not None and profile.multi_item_field in parsed_obj:
        eff_multi_item = bool(parsed_obj.get(profile.multi_item_field))
    else:
        eff_multi_item = False

    eff_date = predicted_date
    if eff_date is None and parsed_obj is not None and profile.date_field in parsed_obj:
        raw_dt = parsed_obj.get(profile.date_field)
        eff_date = None if raw_dt is None else str(raw_dt)

    non_usable_pred = eff_status is not None and eff_status != profile.usable_status_value
    src_text = source_text if isinstance(source_text, str) else None
    short_usable_stub = False
    low_alpha_ratio = False
    date_analysis: DateRoleAnalysis | None = None
    if src_text is not None:
        stripped = src_text.strip()
        is_usable_pred = (eff_status is None) or (eff_status == profile.usable_status_value)
        short_usable_stub = bool(is_usable_pred and len(stripped) < profile.min_usable_chars)
        alpha_ratio = (sum(ch.isalpha() for ch in src_text) / float(len(src_text))) if src_text else 0.0
        low_alpha_ratio = alpha_ratio < profile.min_alpha_ratio
        date_analysis = analyze_date_role_conflict(
            src_text,
            eff_date,
            header_window_chars=profile.header_window_chars,
        )

    # Set-disagreement / router signals
    set_excluded = 0.0
    set_size_norm = 0.0
    router_top1_disagree = 0.0
    router_prob_deficit = 0.0
    eff_label = eff_category if (eff_category and not non_usable_pred) else "__non_usable__"
    if allowed_label_set is not None:
        allowed_tuple = tuple(str(x) for x in allowed_label_set)
        set_size_norm = min(1.0, len(allowed_tuple) / float(profile.max_router_set_size))
        if allowed_tuple and eff_category is not None:
            set_excluded = float(eff_label not in allowed_tuple)
        elif not allowed_tuple:
            set_excluded = 1.0
    if router_top1_label is not None and eff_category is not None:
        router_top1_disagree = float(eff_label != str(router_top1_label))
    top1_p = _as_finite_float(router_top1_prob)
    pred_p = _as_finite_float(router_pred_prob)
    if top1_p is not None and pred_p is not None:
        router_prob_deficit = max(0.0, min(1.0, top1_p - pred_p))
    aux_conflict = max(0.0, min(1.0, float(_as_finite_float(auxiliary_conflict_score) or 0.0)))
    long_tail = float(int(completion_tokens) > profile.completion_tail_threshold)

    def _fstat(fname: str, attr: str, fallback: float) -> float:
        fs = fmap_sig.get(fname)
        if fs is None or fs.n_tokens == 0:
            return fallback
        return float(getattr(fs, attr))

    tracked_present = [
        fmap_sig[f]
        for f in (profile.tracked_fields or tuple(fmap_sig.keys()))
        if f in fmap_sig and fmap_sig[f].n_tokens > 0
    ]
    if not tracked_present and fmap_sig:
        tracked_present = [fs for fs in fmap_sig.values() if fs.n_tokens > 0]

    worst_field: str | None = None
    if tracked_present:
        worst_fs = min(tracked_present, key=lambda fs: (fs.mean_logprob, fs.min_top2_margin, fs.field_name))
        worst_field = worst_fs.field_name
        worst_mean_lp = worst_fs.mean_logprob
        worst_min_t2 = min(fs.min_top2_margin for fs in tracked_present)
    else:
        worst_mean_lp = ov_sig.mean_logprob
        worst_min_t2 = ov_sig.min_top2_margin

    ov_p05 = ov_sig.min_logprob if ov_sig.p05_logprob is None else ov_sig.p05_logprob
    ov_lcf = 0.0 if ov_sig.low_conf_frac is None else ov_sig.low_conf_frac

    feature_map: dict[str, float] = {
        "extractconf_risk": ec_risk,
        "has_inline_logprobs": 1.0 if has_inline else 0.0,
        "overall_mean_logprob": ov_sig.mean_logprob,
        "overall_p05_logprob": ov_p05,
        "overall_low_conf_frac": ov_lcf,
        "overall_mean_top2_margin": ov_sig.mean_top2_margin,
        "overall_min_top2_margin": ov_sig.min_top2_margin,
        "overall_mean_entropy": ov_sig.mean_entropy,
        "status_mean_logprob": _fstat(profile.status_field, "mean_logprob", ov_sig.mean_logprob),
        "status_min_top2_margin": _fstat(profile.status_field, "min_top2_margin", ov_sig.min_top2_margin),
        "category_mean_logprob": _fstat(profile.category_field, "mean_logprob", ov_sig.mean_logprob),
        "category_min_top2_margin": _fstat(profile.category_field, "min_top2_margin", ov_sig.min_top2_margin),
        "multi_item_mean_logprob": _fstat(profile.multi_item_field, "mean_logprob", ov_sig.mean_logprob),
        "multi_item_min_top2_margin": _fstat(profile.multi_item_field, "min_top2_margin", ov_sig.min_top2_margin),
        "date_mean_logprob": _fstat(profile.date_field, "mean_logprob", ov_sig.mean_logprob),
        "date_min_top2_margin": _fstat(profile.date_field, "min_top2_margin", ov_sig.min_top2_margin),
        "worst_field_mean_logprob": worst_mean_lp,
        "worst_field_min_top2_margin": worst_min_t2,
        "date_role_mismatch": float(date_analysis.date_role_mismatch) if date_analysis else 0.0,
        "date_role_ambiguous": float(date_analysis.date_role_ambiguous) if date_analysis else 0.0,
        "date_not_in_source": float(date_analysis.date_not_in_source) if date_analysis else 0.0,
        "competing_dates_populated": float(date_analysis.competing_dates_populated) if date_analysis else 0.0,
        "short_usable_stub": float(short_usable_stub),
        "low_alpha_ratio": float(low_alpha_ratio),
        "set_excluded": set_excluded,
        "router_top1_disagree": router_top1_disagree,
        "router_prob_deficit": router_prob_deficit,
        "set_size_norm": set_size_norm,
        "auxiliary_conflict_score": aux_conflict,
        "long_completion_tail": long_tail,
    }

    floor_risk = 0.0
    hard_trigger = False
    reasons: list[str] = []
    structural_flags: list[str] = []

    if not valid_json or not valid_schema:
        floor_risk = max(floor_risk, profile.floor_invalid_schema)
        hard_trigger = True
        reasons.append("invalid_schema")
        structural_flags.append("invalid_schema")
    if str(finish_reason or "stop") == "length":
        floor_risk = max(floor_risk, profile.floor_truncated_length)
        hard_trigger = True
        reasons.append("finish_length")
        structural_flags.append("finish_length")
    if ungr_list:
        ungr_floor = profile.floor_ungrounded_base + profile.floor_ungrounded_step * min(
            len(ungr_list),
            profile.floor_ungrounded_cap,
        )
        floor_risk = max(floor_risk, ungr_floor)
        hard_trigger = True
        reasons.append("ungrounded_fields")
        structural_flags.append("ungrounded_fields")
    if eff_multi_item:
        floor_risk = max(floor_risk, profile.floor_multi_item)
        reasons.append("multi_item_predicted")
        structural_flags.append("multi_item_predicted")
    if date_analysis is not None and date_analysis.date_role_mismatch:
        floor_risk = max(floor_risk, profile.floor_date_role_mismatch)
        reasons.append("date_role_mismatch")
        structural_flags.append("date_role_mismatch")
    if non_usable_pred:
        floor_risk = max(floor_risk, profile.floor_non_usable)
        reasons.append("non_usable_predicted")
        structural_flags.append("non_usable_predicted")
    if short_usable_stub:
        floor_risk = max(floor_risk, profile.floor_short_usable_stub)
        reasons.append("short_usable_stub")
        structural_flags.append("short_usable_stub")

    if date_analysis is not None:
        if date_analysis.date_role_ambiguous:
            reasons.append("date_role_ambiguous")
            structural_flags.append("date_role_ambiguous")
        if date_analysis.date_not_in_source:
            reasons.append("date_not_in_source")
            structural_flags.append("date_not_in_source")
        if date_analysis.competing_dates_populated:
            reasons.append("competing_dates")
            structural_flags.append("competing_dates")
    if low_alpha_ratio:
        reasons.append("low_alpha_ratio")
        structural_flags.append("low_alpha_ratio")
    if set_excluded > 0.5:
        reasons.append("router_set_excluded")
        structural_flags.append("router_set_excluded")
    elif router_top1_disagree > 0.5 or router_prob_deficit >= 0.25:
        reasons.append("router_disagreement")
        structural_flags.append("router_disagreement")
    if aux_conflict >= 0.5:
        reasons.append("auxiliary_conflict")
        structural_flags.append("auxiliary_conflict")
    if long_tail > 0.5:
        reasons.append("long_completion_tail")
    if has_inline and (
        worst_mean_lp < profile.low_conf_logprob_threshold or worst_min_t2 < 1.0
    ):
        reasons.append("low_field_confidence")

    return (
        feature_map,
        floor_risk,
        hard_trigger,
        reasons,
        structural_flags,
        ec_risk,
        has_inline,
        ov_sig,
        fmap_sig,
        worst_field,
        date_analysis,
    )


def _predict_risk_probability(feature_map: Mapping[str, float], profile: ReviewQueueProfile) -> float:
    if (
        profile.feature_weights is not None
        and profile.feature_mean is not None
        and profile.feature_std is not None
    ):
        z = float(profile.feature_bias)
        for fname, mu, sd, w in zip(
            profile.feature_names,
            profile.feature_mean,
            profile.feature_std,
            profile.feature_weights,
            strict=True,
        ):
            val = float(feature_map.get(fname, 0.0))
            denom = sd if abs(sd) > 1e-8 else 1.0
            z += ((val - mu) / denom) * w
        return _sigmoid(z)
    return _heuristic_risk_probability(feature_map)


def _normalize_risk(floor_risk: float, risk_probability: float, *, band: float = 0.85) -> tuple[float, float]:
    p = max(0.0, min(1.0, float(risk_probability)))
    if floor_risk > 0.0:
        norm = min(1.0, band + (1.0 - band) * p)
    else:
        norm = band * p
    dist = max(0.0, 1.0 - norm)
    return norm, dist


def calibrate_review_conformal_margin(
    distances: Sequence[float] | Sequence[ReviewQueueDecision],
    is_correct: Sequence[bool],
    *,
    target_error: float = 0.10,
    delta: float = 0.05,
    noise_band: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Calibrate Clopper-Pearson safe-accept margin via `fast_decision_models.calibration.fit_conformal_margin`."""
    dist_vals = [
        float(item.conformal_distance) if isinstance(item, ReviewQueueDecision) else float(item)
        for item in distances
    ]
    return fit_conformal_margin(
        dist_vals,
        [bool(ok) for ok in is_correct],
        target_error=target_error,
        delta=delta,
        noise_band=noise_band,
    )


def _l2_logreg_fit(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    l2_reg: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = x_mat.mean(axis=0)
    raw_sd = x_mat.std(axis=0)
    sd = np.where(raw_sd > 1e-8, raw_sd, 1.0)
    z_mat = (x_mat - mu) / sd
    design = np.concatenate([z_mat, np.ones((len(z_mat), 1), dtype=np.float64)], axis=1)
    theta = np.zeros(design.shape[1], dtype=np.float64)
    reg = np.diag([float(l2_reg)] * z_mat.shape[1] + [1e-4])
    for _ in range(30):
        probs = 1.0 / (1.0 + np.exp(-np.clip(design @ theta, -30.0, 30.0)))
        weights = np.maximum(probs * (1.0 - probs), 1e-6)
        hess = (design.T * weights) @ design + reg
        grad = design.T @ (probs - y_vec) + reg @ theta
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return mu, sd, theta[:-1], float(theta[-1])


def score_review_candidate(
    record_id: str,
    *,
    parsed: Mapping[str, Any] | None = None,
    response_text: str | None = None,
    source_text: str | None = None,
    json_schema: Mapping[str, Any] | str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    max_tokens: int = 768,
    valid_json: bool = True,
    valid_schema: bool = True,
    finish_reason: str = "stop",
    repaired: bool = False,
    ungrounded_fields: Sequence[str] = (),
    overall_signals: FieldConfidenceSignals | Mapping[str, Any] | None = None,
    field_signals: Mapping[str, FieldConfidenceSignals | Mapping[str, Any]] | None = None,
    token_offsets: Sequence[tuple[int, int]] | None = None,
    token_logprobs: Sequence[float] | None = None,
    token_top2_margins: Sequence[float] | None = None,
    token_chosen_margins: Sequence[float] | None = None,
    token_entropies: Sequence[float] | None = None,
    telemetry: Any = None,
    allowed_label_set: Sequence[str] | None = None,
    router_top1_label: str | None = None,
    router_top1_prob: float | None = None,
    router_pred_prob: float | None = None,
    auxiliary_conflict_score: float = 0.0,
    predicted_status: str | None = None,
    predicted_category: str | None = None,
    predicted_multi_item: bool | None = None,
    predicted_date: str | None = None,
    extractconf_calibrator: ExtractConfCalibrator | None = None,
    profile: ReviewQueueProfile | None = None,
    _parsed_schema: Mapping[str, Any] | None = None,
) -> ReviewQueueDecision:
    """Score one extracted record into a deterministic `ReviewQueueDecision` on pure CPU."""
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record_id must be a non-empty string.")
    prof = DEFAULT_REVIEW_QUEUE_PROFILE if profile is None else profile

    (
        feature_map,
        floor_risk,
        hard_trigger,
        reasons,
        structural_flags,
        ec_risk,
        has_inline,
        ov_sig,
        fmap_sig,
        worst_field,
        date_analysis,
    ) = _extract_candidate_components(
        record_id=record_id,
        parsed=parsed,
        response_text=response_text,
        source_text=source_text,
        json_schema=json_schema,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        valid_json=valid_json,
        valid_schema=valid_schema,
        finish_reason=finish_reason,
        repaired=repaired,
        ungrounded_fields=ungrounded_fields,
        overall_signals=overall_signals,
        field_signals=field_signals,
        token_offsets=token_offsets,
        token_logprobs=token_logprobs,
        token_top2_margins=token_top2_margins,
        token_chosen_margins=token_chosen_margins,
        token_entropies=token_entropies,
        telemetry=telemetry,
        allowed_label_set=allowed_label_set,
        router_top1_label=router_top1_label,
        router_top1_prob=router_top1_prob,
        router_pred_prob=router_pred_prob,
        auxiliary_conflict_score=auxiliary_conflict_score,
        predicted_status=predicted_status,
        predicted_category=predicted_category,
        predicted_multi_item=predicted_multi_item,
        predicted_date=predicted_date,
        extractconf_calibrator=extractconf_calibrator,
        profile=prof,
        _parsed_schema=_parsed_schema,
    )

    risk_prob = _predict_risk_probability(feature_map, prof)
    priority_score = floor_risk + risk_prob
    norm_risk, conf_dist = _normalize_risk(floor_risk, risk_prob, band=prof.floor_risk_band)

    # Exact `calibration.fit_conformal_margin` boundary (`distance > noise_band + margin`),
    # and never safe-accept when conformal calibration was unachieved (`achieved=False`).
    conformal_safe = bool(
        prof.conformal_margin is not None
        and prof.conformal_achieved
        and not hard_trigger
        and conf_dist > (prof.conformal_noise_band + prof.conformal_margin)
    )
    escalate = bool(hard_trigger or (prof.conformal_margin is not None and not conformal_safe))

    ordered_fields = tuple(fmap_sig[k] for k in sorted(fmap_sig.keys()))
    return ReviewQueueDecision(
        record_id=record_id,
        priority_score=priority_score,
        risk_probability=risk_prob,
        floor_risk=floor_risk,
        normalized_risk=norm_risk,
        conformal_distance=conf_dist,
        escalate=escalate,
        hard_trigger=hard_trigger,
        conformal_safe_accept=conformal_safe,
        has_inline_logprobs=has_inline,
        extractconf_risk=ec_risk,
        completion_tokens=max(0, int(completion_tokens)),
        reasons=tuple(dict.fromkeys(reasons)),
        structural_flags=tuple(dict.fromkeys(structural_flags)),
        worst_field=worst_field,
        overall_signals=ov_sig,
        field_signals=ordered_fields,
        date_analysis=date_analysis,
    )


def _score_candidate_mapping(
    item: Mapping[str, Any],
    *,
    profile: ReviewQueueProfile,
    extractconf_calibrator: ExtractConfCalibrator | None = None,
    shared_schema: Mapping[str, Any] | None = None,
) -> ReviewQueueDecision:
    rid = item.get("record_id")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError("Each candidate mapping must include a non-empty string 'record_id'.")
    item_schema = item.get("json_schema")
    parsed_schema = shared_schema if item_schema is None else parse_json_schema_dict(item_schema)
    return score_review_candidate(
        rid,
        parsed=item.get("parsed"),
        response_text=item.get("response_text"),
        source_text=item.get("source_text"),
        json_schema=parsed_schema,
        prompt_tokens=int(item.get("prompt_tokens") or 0),
        completion_tokens=int(item.get("completion_tokens") or 0),
        max_tokens=int(item.get("max_tokens") or 768),
        valid_json=bool(item.get("valid_json", True)),
        valid_schema=bool(item.get("valid_schema", True)),
        finish_reason=str(item.get("finish_reason") or "stop"),
        repaired=bool(item.get("repaired", False)),
        ungrounded_fields=item.get("ungrounded_fields") or (),
        overall_signals=item.get("overall_signals"),
        field_signals=item.get("field_signals"),
        token_offsets=item.get("token_offsets"),
        token_logprobs=item.get("token_logprobs"),
        token_top2_margins=item.get("token_top2_margins"),
        token_chosen_margins=item.get("token_chosen_margins"),
        token_entropies=item.get("token_entropies"),
        telemetry=item.get("telemetry"),
        allowed_label_set=item.get("allowed_label_set"),
        router_top1_label=item.get("router_top1_label"),
        router_top1_prob=item.get("router_top1_prob"),
        router_pred_prob=item.get("router_pred_prob"),
        auxiliary_conflict_score=float(item.get("auxiliary_conflict_score") or 0.0),
        predicted_status=item.get("predicted_status"),
        predicted_category=item.get("predicted_category"),
        predicted_multi_item=item.get("predicted_multi_item"),
        predicted_date=item.get("predicted_date"),
        extractconf_calibrator=extractconf_calibrator,
        profile=profile,
        _parsed_schema=parsed_schema,
    )


def fit_review_queue_profile(
    candidates: Sequence[Mapping[str, Any]],
    has_error: Sequence[bool | int],
    *,
    base_profile: ReviewQueueProfile | None = None,
    json_schema: Mapping[str, Any] | str | None = None,
    extractconf_calibrator: ExtractConfCalibrator | None = None,
    l2_reg: float = 4.0,
    target_error: float = 0.10,
    delta: float = 0.05,
    noise_band: float = 0.0,
) -> ReviewQueueProfile:
    """Fit L2-regularized logistic risk scorer and Clopper-Pearson conformal margin on development data."""
    n = len(candidates)
    if n == 0 or len(has_error) != n:
        raise ValueError("candidates and has_error must be non-empty and have the same length.")
    if not math.isfinite(l2_reg) or l2_reg <= 0.0:
        raise ValueError("l2_reg must be finite and positive.")

    prof = DEFAULT_REVIEW_QUEUE_PROFILE if base_profile is None else base_profile
    shared_schema = parse_json_schema_dict(json_schema)
    y_err = np.array([1.0 if bool(v) else 0.0 for v in has_error], dtype=np.float64)

    rows: list[list[float]] = []
    floors: list[float] = []
    for item in candidates:
        rid = str(item.get("record_id") or "")
        if not rid.strip():
            raise ValueError("Each candidate mapping must include a non-empty string 'record_id'.")
        item_schema = item.get("json_schema")
        parsed_schema = shared_schema if item_schema is None else parse_json_schema_dict(item_schema)
        fmap, fl, *_ = _extract_candidate_components(
            record_id=rid,
            parsed=item.get("parsed"),
            response_text=item.get("response_text"),
            source_text=item.get("source_text"),
            json_schema=parsed_schema,
            prompt_tokens=int(item.get("prompt_tokens") or 0),
            completion_tokens=int(item.get("completion_tokens") or 0),
            max_tokens=int(item.get("max_tokens") or 768),
            valid_json=bool(item.get("valid_json", True)),
            valid_schema=bool(item.get("valid_schema", True)),
            finish_reason=str(item.get("finish_reason") or "stop"),
            repaired=bool(item.get("repaired", False)),
            ungrounded_fields=item.get("ungrounded_fields") or (),
            overall_signals=item.get("overall_signals"),
            field_signals=item.get("field_signals"),
            token_offsets=item.get("token_offsets"),
            token_logprobs=item.get("token_logprobs"),
            token_top2_margins=item.get("token_top2_margins"),
            token_chosen_margins=item.get("token_chosen_margins"),
            token_entropies=item.get("token_entropies"),
            telemetry=item.get("telemetry"),
            allowed_label_set=item.get("allowed_label_set"),
            router_top1_label=item.get("router_top1_label"),
            router_top1_prob=item.get("router_top1_prob"),
            router_pred_prob=item.get("router_pred_prob"),
            auxiliary_conflict_score=float(item.get("auxiliary_conflict_score") or 0.0),
            predicted_status=item.get("predicted_status"),
            predicted_category=item.get("predicted_category"),
            predicted_multi_item=item.get("predicted_multi_item"),
            predicted_date=item.get("predicted_date"),
            extractconf_calibrator=extractconf_calibrator,
            profile=prof,
            _parsed_schema=parsed_schema,
        )
        rows.append([float(fmap[name]) for name in prof.feature_names])
        floors.append(fl)

    x_mat = np.asarray(rows, dtype=np.float64)
    mu, sd, weights, bias = _l2_logreg_fit(x_mat, y_err, l2_reg=l2_reg)

    fitted = replace(
        prof,
        feature_mean=tuple(float(v) for v in mu.tolist()),
        feature_std=tuple(float(v) for v in sd.tolist()),
        feature_weights=tuple(float(v) for v in weights.tolist()),
        feature_bias=float(bias),
    )

    # Compute conformal distances using fitted weights and calibrate Clopper-Pearson margin.
    z_mat = (x_mat - mu) / sd
    probs = 1.0 / (1.0 + np.exp(-np.clip(z_mat @ weights + bias, -30.0, 30.0)))
    distances: list[float] = []
    for fl, pr in zip(floors, probs.tolist(), strict=True):
        _, dist = _normalize_risk(fl, float(pr), band=prof.floor_risk_band)
        distances.append(dist)

    margin, meta = calibrate_review_conformal_margin(
        distances,
        [not bool(v) for v in has_error],
        target_error=target_error,
        delta=delta,
        noise_band=noise_band,
    )
    return replace(
        fitted,
        conformal_margin=float(margin),
        conformal_achieved=bool(meta.get("achieved", False)),
        conformal_noise_band=float(noise_band),
        conformal_target_error=float(target_error),
        conformal_delta=float(delta),
        conformal_meta=dict(meta),
    )


def triage_review_queue(
    candidates: Sequence[ReviewQueueDecision | Mapping[str, Any]],
    *,
    profile: ReviewQueueProfile | None = None,
    json_schema: Mapping[str, Any] | str | None = None,
    extractconf_calibrator: ExtractConfCalibrator | None = None,
    review_budget_rate: float = 0.10,
    review_budget_count: int | None = None,
    use_conformal_margin: bool = False,
) -> ReviewQueueBatchSummary:
    """Rank and partition a batch into deterministic review vs auto-accept queues on CPU.

    Tie-breaking order is strictly deterministic regardless of input order:
    `(-priority_score, -normalized_risk, -completion_tokens, record_id)`.
    """
    t0 = time.perf_counter()
    prof = DEFAULT_REVIEW_QUEUE_PROFILE if profile is None else profile
    if review_budget_count is not None and review_budget_count < 0:
        raise ValueError("review_budget_count must be non-negative.")
    if not math.isfinite(review_budget_rate) or not (0.0 <= review_budget_rate <= 1.0):
        raise ValueError("review_budget_rate must lie in [0, 1].")

    shared_schema = parse_json_schema_dict(json_schema)
    scored: list[ReviewQueueDecision] = []
    seen_ids: set[str] = set()
    for item in candidates:
        if isinstance(item, ReviewQueueDecision):
            dec = item
        elif isinstance(item, Mapping):
            dec = _score_candidate_mapping(
                item,
                profile=prof,
                extractconf_calibrator=extractconf_calibrator,
                shared_schema=shared_schema,
            )
        else:
            raise TypeError(f"Expected ReviewQueueDecision or Mapping, got {type(item).__name__}")
        if dec.record_id in seen_ids:
            raise ValueError(f"Duplicate record_id {dec.record_id!r} in review queue batch.")
        seen_ids.add(dec.record_id)
        scored.append(dec)

    scored.sort(
        key=lambda d: (
            -float(d.priority_score),
            -float(d.normalized_risk),
            -int(d.completion_tokens),
            d.record_id,
        )
    )

    n = len(scored)
    if use_conformal_margin:
        mode = "conformal"
        final_decisions = [
            replace(
                d,
                escalate=bool(
                    d.hard_trigger
                    or not (
                        prof.conformal_margin is not None
                        and prof.conformal_achieved
                        and d.conformal_distance > (prof.conformal_noise_band + prof.conformal_margin)
                    )
                ),
                conformal_safe_accept=bool(
                    not d.hard_trigger
                    and prof.conformal_margin is not None
                    and prof.conformal_achieved
                    and d.conformal_distance > (prof.conformal_noise_band + prof.conformal_margin)
                ),
            )
            for d in scored
        ]
    else:
        mode = "budget"
        if review_budget_count is not None:
            k_budget = min(n, int(review_budget_count))
        else:
            k_budget = int(round(n * review_budget_rate)) if n > 0 else 0
            if review_budget_rate > 0.0 and n > 0 and k_budget == 0:
                k_budget = 1
            k_budget = min(n, k_budget)
        final_decisions = [
            replace(d, escalate=(idx < k_budget))
            for idx, d in enumerate(scored)
        ]

    escalated_ids = tuple(d.record_id for d in final_decisions if d.escalate)
    accepted_ids = tuple(d.record_id for d in final_decisions if not d.escalate)
    reason_counts = dict(sorted(Counter(r for d in final_decisions if d.escalate for r in d.reasons).items()))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_record = (elapsed_ms / float(n)) if n > 0 else 0.0

    return ReviewQueueBatchSummary(
        total_records=n,
        reviewed_count=len(escalated_ids),
        accepted_count=len(accepted_ids),
        review_rate=(len(escalated_ids) / float(n)) if n > 0 else 0.0,
        hard_trigger_count=sum(1 for d in final_decisions if d.hard_trigger),
        conformal_safe_accept_count=sum(1 for d in final_decisions if d.conformal_safe_accept),
        inline_logprob_count=sum(1 for d in final_decisions if d.has_inline_logprobs),
        mode=mode,
        reason_counts=reason_counts,
        escalated_ids=escalated_ids,
        accepted_ids=accepted_ids,
        decisions=tuple(final_decisions),
        elapsed_ms=elapsed_ms,
        ms_per_record=ms_per_record,
    )
