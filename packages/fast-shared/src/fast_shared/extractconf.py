"""Domain-generic `0 ms` CPU Extraction Risk Scorer (`ExtractConf`).

Combines pre-mask token telemetry (`h_pre`, `neg_log_z_valid` / `lse`, `top2_margin`, mask fallback rate)
with JSON Schema structural diagnostics (null density, empty strings, empty containers, missing required
fields, length outlier score, and repaired/fallback status) to output calibrated defect risk in `[0, 1]`.

Supports both zero-config heuristic scoring (`compute_extractconf_risk`) and supervised calibration
via L2-regularized logistic regression, Pool-Adjacent-Violators (PAVA) isotonic calibration, or
combined `logistic_isotonic` fitting (`ExtractConfCalibrator`).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from json.decoder import scanstring as _json_scanstring
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

CalibrationMethod = Literal["logistic", "isotonic", "logistic_isotonic", "heuristic"]
VALID_CALIBRATION_METHODS: tuple[CalibrationMethod, ...] = (
    "logistic",
    "isotonic",
    "logistic_isotonic",
    "heuristic",
)

EXTRACTCONF_FEATURE_NAMES: tuple[str, ...] = (
    "has_telemetry",
    "mean_h_pre",
    "max_h_pre",
    "mean_neg_log_z_valid",
    "max_neg_log_z_valid",
    "mean_top2_margin",
    "min_top2_margin",
    "mask_fallback_rate",
    "invalid_json",
    "invalid_schema",
    "truncated_length",
    "repaired_or_fallback",
    "null_density",
    "empty_string_density",
    "empty_container_density",
    "missing_required_rate",
    "length_outlier_score",
    "log1p_prompt_tokens",
)

_NEUTRAL_MARGIN: float = 4.0


def _sigmoid(z: float) -> float:
    clamped = max(-35.0, min(35.0, float(z)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _sigmoid_vec(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _as_finite_floats(val: Any) -> list[float]:
    if val is None or isinstance(val, bool):
        return []
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return [f] if math.isfinite(f) else []
    if hasattr(val, "tolist"):
        raw = val.tolist()
        if isinstance(raw, (int, float)):
            return [float(raw)] if math.isfinite(float(raw)) else []
        return [float(x) for x in raw if isinstance(x, (int, float)) and math.isfinite(float(x))]
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        out: list[float] = []
        for x in val:
            if isinstance(x, (int, float, np.number)) and not isinstance(x, bool):
                fx = float(x)
                if math.isfinite(fx):
                    out.append(fx)
        return out
    return []


@dataclass(frozen=True)
class ExtractionTelemetry:
    """Normalized pre-mask token uncertainty & grammar-conflict summary for one extracted item."""

    mean_h_pre: float = 0.0
    max_h_pre: float = 0.0
    mean_neg_log_z_valid: float = 0.0
    max_neg_log_z_valid: float = 0.0
    mean_top2_margin: float = _NEUTRAL_MARGIN
    min_top2_margin: float = _NEUTRAL_MARGIN
    mask_fallbacks: int = 0
    steps: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_h_pre": self.mean_h_pre,
            "max_h_pre": self.max_h_pre,
            "mean_neg_log_z_valid": self.mean_neg_log_z_valid,
            "max_neg_log_z_valid": self.max_neg_log_z_valid,
            "mean_top2_margin": self.mean_top2_margin,
            "min_top2_margin": self.min_top2_margin,
            "mask_fallbacks": self.mask_fallbacks,
            "steps": self.steps,
        }


_ISFINITE = math.isfinite


def _finite_number(val: Any) -> float | None:
    t = type(val)
    if t is float:
        return val if _ISFINITE(val) else None
    if t is int:
        return float(val)
    if val is None or t is bool:
        return None
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        f = float(val)
        return f if _ISFINITE(f) else None
    return None


def _aggregate_step_telemetry(steps_seq: Sequence[Any]) -> dict[str, Any] | None:
    """Collapse per-step telemetry dicts (`list[dict]`) or compact Qwen4 rows (`list[list[float]]`).

    Accepts:
      - Canonical / Gemma-4 / Qwen-4 / Qwen-3 step dicts (`h_pre`/`entropy`, `top2_margin`/`margin`,
        `lse_all`/`lse` + `lse_valid`, `neg_log_z_valid`/`neg_log_z`/`log_valid_mass`,
        `mask_fallback`/`was_masked`).
      - Compact Qwen-4 4- or 5-element numeric rows `[lse_all, h_pre, top2_margin, lse_valid(, mask_fallback)]`.
    """
    if not steps_seq:
        return None
    h_pre: list[float] = []
    top2_margin: list[float] = []
    lse_all: list[float] = []
    lse_valid: list[float] = []
    nlz: list[float] = []
    fb_cnt = 0
    saw_fb_key = False
    valid_steps = 0
    for step in steps_seq:
        if isinstance(step, Mapping):
            step_has_metric = False
            h_f = _finite_number(step.get("h_pre"))
            if h_f is None:
                h_f = _finite_number(step.get("entropy"))
            if h_f is not None:
                h_pre.append(h_f)
                step_has_metric = True

            m_f = _finite_number(step.get("top2_margin"))
            if m_f is None:
                m_f = _finite_number(step.get("margin"))
            if m_f is not None:
                top2_margin.append(m_f)
                step_has_metric = True

            la_f = _finite_number(step.get("lse_all"))
            if la_f is None:
                la_f = _finite_number(step.get("lse"))
            lv_f = _finite_number(step.get("lse_valid"))
            if la_f is not None and lv_f is not None:
                lse_all.append(la_f)
                lse_valid.append(lv_f)
                nlz.append(max(0.0, la_f - lv_f))
                step_has_metric = True
            else:
                nz_f = _finite_number(step.get("neg_log_z_valid"))
                if nz_f is None:
                    nz_f = _finite_number(step.get("neg_log_z"))
                if nz_f is not None:
                    nlz.append(max(0.0, nz_f))
                    step_has_metric = True
                else:
                    lvm_f = _finite_number(step.get("log_valid_mass"))
                    if lvm_f is not None:
                        nlz.append(max(0.0, -lvm_f))
                        step_has_metric = True

            has_fb_flag = ("mask_fallback" in step) or ("was_masked" in step)
            if has_fb_flag:
                saw_fb_key = True
                if step.get("mask_fallback") or step.get("was_masked"):
                    fb_cnt += 1
            if step_has_metric or has_fb_flag:
                valid_steps += 1
        elif (
            isinstance(step, Sequence)
            and not isinstance(step, (str, bytes, bytearray))
            and len(step) >= 4
        ):
            # Compact Qwen-4 step tuple/list: [lse_all, h_pre, top2_margin, lse_valid(, mask_fallback)]
            la_f = _finite_number(step[0])
            h_f = _finite_number(step[1])
            m_f = _finite_number(step[2])
            lv_f = _finite_number(step[3])
            step_has_metric = False
            if h_f is not None:
                h_pre.append(h_f)
                step_has_metric = True
            if m_f is not None:
                top2_margin.append(m_f)
                step_has_metric = True
            if la_f is not None and lv_f is not None:
                lse_all.append(la_f)
                lse_valid.append(lv_f)
                nlz.append(max(0.0, la_f - lv_f))
                step_has_metric = True
            has_fb_flag = False
            if len(step) >= 5:
                fb_raw = step[4]
                if isinstance(fb_raw, bool):
                    has_fb_flag = True
                    saw_fb_key = True
                    if fb_raw:
                        fb_cnt += 1
                else:
                    fb_f = _finite_number(fb_raw)
                    if fb_f is not None:
                        has_fb_flag = True
                        saw_fb_key = True
                        if fb_f > 0.0:
                            fb_cnt += 1
            if step_has_metric or has_fb_flag:
                valid_steps += 1

    if valid_steps == 0 or not (h_pre or top2_margin or nlz or saw_fb_key):
        return None
    out: dict[str, Any] = {
        "h_pre": h_pre,
        "top2_margin": top2_margin,
        "steps": valid_steps,
        "mask_fallbacks": fb_cnt,
    }
    if nlz:
        out["neg_log_z_valid"] = nlz
    if lse_all and len(lse_all) == len(lse_valid):
        out["lse_all"] = lse_all
        out["lse_valid"] = lse_valid
    return out


def normalize_extraction_telemetry(telemetry: Any) -> tuple[bool, ExtractionTelemetry]:
    """Normalize an `ExtractionTelemetry`, dict, or step-wise arrays into `ExtractionTelemetry`."""
    if telemetry is None:
        return False, ExtractionTelemetry()
    if isinstance(telemetry, ExtractionTelemetry):
        return True, telemetry

    if isinstance(telemetry, Sequence) and not isinstance(telemetry, (str, bytes)):
        agg = _aggregate_step_telemetry(telemetry)
        if agg is None:
            return False, ExtractionTelemetry()
        telemetry = agg

    if hasattr(telemetry, "to_flat_features") and callable(telemetry.to_flat_features):
        telemetry = telemetry.to_flat_features()
    elif not isinstance(telemetry, Mapping) and hasattr(telemetry, "__dict__"):
        telemetry = vars(telemetry)

    if not isinstance(telemetry, Mapping):
        return False, ExtractionTelemetry()

    h_seq = _as_finite_floats(telemetry.get("h_pre"))
    if not h_seq:
        h_seq = _as_finite_floats(telemetry.get("entropy"))
    mean_h_vals = _as_finite_floats(
        telemetry.get("mean_h_pre", telemetry.get("tel_mean_h_pre"))
    )
    max_h_vals = _as_finite_floats(
        telemetry.get("max_h_pre", telemetry.get("tel_max_h_pre"))
    )

    nlz_seq = _as_finite_floats(
        telemetry.get("neg_log_z_valid", telemetry.get("neg_log_z"))
    )
    if not nlz_seq:
        lse_all = _as_finite_floats(telemetry.get("lse_all", telemetry.get("lse")))
        lse_valid = _as_finite_floats(telemetry.get("lse_valid"))
        if lse_all and lse_valid and len(lse_all) == len(lse_valid):
            nlz_seq = [max(0.0, a - v) for a, v in zip(lse_all, lse_valid)]
    mean_nlz_vals = _as_finite_floats(
        telemetry.get("mean_neg_log_z_valid", telemetry.get("mean_neg_log_z", telemetry.get("tel_mean_neg_log_z")))
    )
    max_nlz_vals = _as_finite_floats(
        telemetry.get("max_neg_log_z_valid", telemetry.get("max_neg_log_z", telemetry.get("tel_max_neg_log_z")))
    )
    if not nlz_seq and not mean_nlz_vals and telemetry.get("min_z_valid") is not None:
        z_vals = _as_finite_floats(telemetry.get("min_z_valid"))
        if z_vals:
            nlz_from_z = max(0.0, -math.log(max(z_vals[0], 1e-12)))
            mean_nlz_vals = [nlz_from_z * 0.5]
            max_nlz_vals = [nlz_from_z]

    margin_seq = _as_finite_floats(telemetry.get("top2_margin"))
    if not margin_seq:
        margin_seq = _as_finite_floats(telemetry.get("margin"))
    mean_margin_vals = _as_finite_floats(telemetry.get("mean_top2_margin"))
    min_margin_vals = _as_finite_floats(telemetry.get("min_top2_margin"))

    has_any = bool(
        h_seq or mean_h_vals or max_h_vals or nlz_seq or mean_nlz_vals or max_nlz_vals or margin_seq or mean_margin_vals or min_margin_vals
    )
    if not has_any and telemetry.get("mask_fallbacks") is None:
        return False, ExtractionTelemetry()

    mean_h = max(0.0, mean_h_vals[0] if mean_h_vals else (sum(h_seq) / len(h_seq) if h_seq else 0.0))
    max_h = max(mean_h, max_h_vals[0] if max_h_vals else (max(h_seq) if h_seq else mean_h))

    mean_nlz = max(0.0, mean_nlz_vals[0] if mean_nlz_vals else (sum(nlz_seq) / len(nlz_seq) if nlz_seq else 0.0))
    max_nlz = max(mean_nlz, max_nlz_vals[0] if max_nlz_vals else (max(nlz_seq) if nlz_seq else mean_nlz))

    if mean_margin_vals:
        mean_m = max(0.0, mean_margin_vals[0])
    elif margin_seq:
        mean_m = max(0.0, sum(margin_seq) / len(margin_seq))
    else:
        mean_m = _NEUTRAL_MARGIN

    if min_margin_vals:
        min_m = max(0.0, min_margin_vals[0])
    elif margin_seq:
        min_m = max(0.0, min(margin_seq))
    else:
        min_m = mean_m

    steps_raw = telemetry.get("steps", telemetry.get("tel_steps", len(h_seq) or len(nlz_seq) or len(margin_seq) or 1))
    steps = max(1, int(steps_raw))
    fallbacks = max(0, int(telemetry.get("mask_fallbacks", telemetry.get("was_masked_count", 0)) or 0))
    return True, ExtractionTelemetry(
        mean_h_pre=mean_h,
        max_h_pre=max_h,
        mean_neg_log_z_valid=mean_nlz,
        max_neg_log_z_valid=max_nlz,
        mean_top2_margin=mean_m,
        min_top2_margin=min_m,
        mask_fallbacks=fallbacks,
        steps=steps,
    )


def _compute_structural_densities(
    parsed: Any,
    schema_obj: Mapping[str, Any] | None,
) -> tuple[float, float, float, float]:
    """Return `(null_density, empty_string_density, empty_container_density, missing_required_rate)`."""
    if not isinstance(parsed, Mapping):
        if parsed is None:
            return 1.0, 0.0, 0.0, 1.0
        return 0.0, 0.0, 0.0, 0.0

    required_keys: list[str] = []
    if isinstance(schema_obj, Mapping) and isinstance(schema_obj.get("required"), list):
        required_keys = [str(k) for k in schema_obj["required"]]
    missing_req = (
        sum(1 for k in required_keys if k not in parsed) / len(required_keys)
        if required_keys
        else 0.0
    )

    if isinstance(schema_obj, Mapping) and isinstance(schema_obj.get("properties"), Mapping):
        keys = list(schema_obj["properties"].keys())
    else:
        keys = list(parsed.keys())

    if not keys:
        return 0.0, 0.0, 0.0, missing_req

    n_null = 0
    n_str = 0
    n_empty_str = 0
    n_container = 0
    n_empty_container = 0

    for k in keys:
        val = parsed.get(k)
        if val is None:
            n_null += 1
        elif isinstance(val, str):
            n_str += 1
            if not val.strip():
                n_empty_str += 1
        elif isinstance(val, (list, tuple, Mapping)):
            n_container += 1
            if len(val) == 0:
                n_empty_container += 1

    null_density = n_null / len(keys)
    empty_str_density = (n_empty_str / n_str) if n_str > 0 else 0.0
    empty_cont_density = (n_empty_container / n_container) if n_container > 0 else 0.0
    return null_density, empty_str_density, empty_cont_density, missing_req


def _compute_length_outlier_score(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    max_tokens: int,
    response_text: str | None,
) -> float:
    score = 0.0
    eff_max = max(1, int(max_tokens))
    comp = max(0, int(completion_tokens))
    budget_ratio = comp / float(eff_max)
    if budget_ratio > 0.85:
        score = max(score, min(1.0, (budget_ratio - 0.85) / 0.15))
    if int(prompt_tokens) >= 16 and 0 < comp <= 2:
        score = max(score, 0.65)
    if isinstance(response_text, str) and len(response_text) >= 120:
        # Detect degenerate trailing character/ngram repetition
        tail = response_text[-120:]
        if len(set(tail)) <= 4:
            score = 1.0
    return float(max(0.0, min(1.0, score)))


def parse_json_schema_dict(
    json_schema: Mapping[str, Any] | str | None,
) -> Mapping[str, Any] | None:
    """Pre-parse a JSON Schema string into a `Mapping` once, or pass through an existing `Mapping`."""
    if isinstance(json_schema, Mapping):
        return json_schema
    if isinstance(json_schema, str) and json_schema.strip():
        try:
            loaded_s = json.loads(json_schema)
            if isinstance(loaded_s, Mapping):
                return loaded_s
        except Exception:
            return None
    return None


def extract_extractconf_features(
    *,
    parsed: Any = None,
    response_text: str | None = None,
    json_schema: Mapping[str, Any] | str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    max_tokens: int = 512,
    valid_json: bool = True,
    valid_schema: bool = True,
    finish_reason: str = "stop",
    repaired: bool = False,
    fallback_used: bool = False,
    telemetry: Any = None,
    _already_parsed: bool = False,
) -> list[float]:
    """Extract canonical 18-feature `ExtractConf` vector in ~0 ms pure Python."""
    eff_parsed = parsed
    eff_valid_json = bool(valid_json)
    if (
        not _already_parsed
        and eff_parsed is None
        and eff_valid_json
        and isinstance(response_text, str)
        and response_text.strip()
    ):
        try:
            eff_parsed = json.loads(response_text)
        except Exception:
            eff_valid_json = False

    schema_obj = parse_json_schema_dict(json_schema)

    has_tel, tel = normalize_extraction_telemetry(telemetry)
    denom_steps = max(1, tel.steps, int(completion_tokens))
    fallback_rate = min(1.0, float(tel.mask_fallbacks) / float(denom_steps))

    fr_norm = str(finish_reason or "stop").strip().lower()
    is_trunc = 1.0 if fr_norm == "length" else 0.0
    is_rep_fb = 1.0 if (repaired or fallback_used or fr_norm in ("repaired", "fallback")) else 0.0

    null_d, empty_str_d, empty_cont_d, miss_req = _compute_structural_densities(eff_parsed, schema_obj)
    len_outlier = _compute_length_outlier_score(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        response_text=response_text,
    )

    return [
        1.0 if has_tel else 0.0,
        float(tel.mean_h_pre),
        float(tel.max_h_pre),
        float(tel.mean_neg_log_z_valid),
        float(tel.max_neg_log_z_valid),
        float(tel.mean_top2_margin),
        float(tel.min_top2_margin),
        float(fallback_rate),
        0.0 if eff_valid_json else 1.0,
        0.0 if valid_schema else 1.0,
        is_trunc,
        is_rep_fb,
        float(null_d),
        float(empty_str_d),
        float(empty_cont_d),
        float(miss_req),
        float(len_outlier),
        math.log1p(max(0, int(prompt_tokens))),
    ]


def _heuristic_risk_from_features(feats: Sequence[float]) -> float:
    """Zero-config calibrated heuristic mapping `EXTRACTCONF_FEATURE_NAMES` -> `[0, 1]`."""
    (
        has_tel,
        mean_h,
        max_h,
        mean_nlz,
        max_nlz,
        mean_margin,
        min_margin,
        fallback_rate,
        inv_json,
        inv_schema,
        is_trunc,
        is_rep_fb,
        null_d,
        empty_str_d,
        empty_cont_d,
        miss_req,
        len_outlier,
        _log_prompt,
    ) = feats

    if inv_json > 0.5 or inv_schema > 0.5 or is_trunc > 0.5:
        hard = 0.88 + 0.05 * inv_json + 0.05 * inv_schema + 0.02 * is_trunc
        return float(min(1.0, max(0.85, hard)))

    z = -2.85
    if has_tel > 0.5:
        margin_deficit = max(0.0, 1.5 - min(1.5, float(mean_margin))) + 0.5 * max(0.0, 0.8 - min(0.8, float(min_margin)))
        z += (
            0.55 * min(4.0, float(mean_h))
            + 0.18 * min(6.0, float(max_h))
            + 0.45 * min(5.0, float(mean_nlz))
            + 0.16 * min(8.0, float(max_nlz))
            + 0.42 * margin_deficit
            + 1.60 * float(fallback_rate)
        )

    z += (
        1.45 * float(is_rep_fb)
        + 0.85 * float(null_d)
        + 1.15 * float(empty_str_d)
        + 0.55 * float(empty_cont_d)
        + 1.80 * float(miss_req)
        + 0.95 * float(len_outlier)
    )
    return float(max(0.0, min(1.0, _sigmoid(z))))


def _fit_pava_isotonic(scores: np.ndarray, targets: np.ndarray) -> tuple[list[float], list[float]]:
    """Pool-Adjacent-Violators Algorithm (PAVA) for monotone non-decreasing probability calibration."""
    order = np.argsort(scores, kind="mergesort")
    x_sorted = scores[order].astype(np.float64)
    y_sorted = np.clip(targets[order].astype(np.float64), 0.0, 1.0)

    # Blocks of [sum_y, count, x_min, x_max]
    blocks: list[list[float]] = []
    for xi, yi in zip(x_sorted.tolist(), y_sorted.tolist()):
        if blocks and abs(xi - blocks[-1][3]) <= 1e-12:
            blocks[-1][0] += yi
            blocks[-1][1] += 1.0
            blocks[-1][3] = xi
        else:
            blocks.append([yi, 1.0, xi, xi])
        while len(blocks) >= 2:
            mean_prev = blocks[-2][0] / blocks[-2][1]
            mean_curr = blocks[-1][0] / blocks[-1][1]
            if mean_prev <= mean_curr + 1e-15:
                break
            curr = blocks.pop()
            blocks[-1][0] += curr[0]
            blocks[-1][1] += curr[1]
            blocks[-1][3] = curr[3]

    knots_x: list[float] = []
    knots_y: list[float] = []
    for sum_y, cnt, x_lo, x_hi in blocks:
        val = max(0.0, min(1.0, sum_y / cnt))
        knots_x.append(0.5 * (x_lo + x_hi))
        knots_y.append(val)
    return knots_x, knots_y


def _predict_isotonic(scores: np.ndarray, knots_x: Sequence[float], knots_y: Sequence[float]) -> np.ndarray:
    if not knots_x:
        return np.clip(scores, 0.0, 1.0)
    if len(knots_x) == 1:
        return np.full_like(scores, float(knots_y[0]), dtype=np.float64)
    kx = np.asarray(knots_x, dtype=np.float64)
    ky = np.asarray(knots_y, dtype=np.float64)
    return np.clip(np.interp(scores, kx, ky, left=float(ky[0]), right=float(ky[-1])), 0.0, 1.0)


def _record_to_feature_vector(rec: Any) -> list[float]:
    if isinstance(rec, Mapping):
        if "features" in rec and isinstance(rec["features"], Sequence):
            vec = [float(x) for x in rec["features"]]
            if len(vec) != len(EXTRACTCONF_FEATURE_NAMES):
                raise ValueError(f"Expected {len(EXTRACTCONF_FEATURE_NAMES)} features, got {len(vec)}.")
            return vec
        return extract_extractconf_features(
            parsed=rec.get("parsed"),
            response_text=rec.get("response_text", rec.get("text")),
            json_schema=rec.get("json_schema"),
            prompt_tokens=int(rec.get("prompt_tokens", 0) or 0),
            completion_tokens=int(rec.get("completion_tokens", 0) or 0),
            max_tokens=int(rec.get("max_tokens", 512) or 512),
            valid_json=bool(rec.get("valid_json", True)),
            valid_schema=bool(rec.get("valid_schema", True)),
            finish_reason=str(rec.get("finish_reason", "stop")),
            repaired=bool(rec.get("repaired", False)),
            fallback_used=bool(rec.get("fallback_used", False)),
            telemetry=rec.get("telemetry"),
        )
    vec = [float(x) for x in rec]
    if len(vec) != len(EXTRACTCONF_FEATURE_NAMES):
        raise ValueError(f"Expected {len(EXTRACTCONF_FEATURE_NAMES)} features, got {len(vec)}.")
    return vec


class ExtractConfCalibrator:
    """Calibrated `ExtractConf` risk scorer supporting `logistic`, `isotonic`, and `logistic_isotonic`."""

    def __init__(
        self,
        *,
        method: CalibrationMethod = "logistic_isotonic",
        l2_reg: float = 1.0,
        risk_threshold: float = 0.50,
        mean: Sequence[float] | None = None,
        scale: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        bias: float = 0.0,
        iso_knots_x: Sequence[float] | None = None,
        iso_knots_y: Sequence[float] | None = None,
        fitted: bool = False,
    ) -> None:
        if method not in VALID_CALIBRATION_METHODS:
            raise ValueError(f"Unsupported method={method!r}; choose from {VALID_CALIBRATION_METHODS}")
        if l2_reg <= 0.0 or not math.isfinite(float(l2_reg)):
            raise ValueError(f"l2_reg must be finite and positive, got {l2_reg!r}")
        if not (0.0 <= float(risk_threshold) <= 1.0):
            raise ValueError(f"risk_threshold must lie in [0, 1], got {risk_threshold!r}")

        self.method: CalibrationMethod = method
        self.l2_reg: float = float(l2_reg)
        self.risk_threshold: float = float(risk_threshold)
        self.mean: np.ndarray = (
            np.asarray(mean, dtype=np.float64)
            if mean is not None
            else np.zeros(len(EXTRACTCONF_FEATURE_NAMES), dtype=np.float64)
        )
        self.scale: np.ndarray = (
            np.asarray(scale, dtype=np.float64)
            if scale is not None
            else np.ones(len(EXTRACTCONF_FEATURE_NAMES), dtype=np.float64)
        )
        self.weights: np.ndarray = (
            np.asarray(weights, dtype=np.float64)
            if weights is not None
            else np.zeros(len(EXTRACTCONF_FEATURE_NAMES), dtype=np.float64)
        )
        self.bias: float = float(bias)
        self.iso_knots_x: tuple[float, ...] = tuple(float(x) for x in (iso_knots_x or ()))
        self.iso_knots_y: tuple[float, ...] = tuple(float(y) for y in (iso_knots_y or ()))
        self.fitted: bool = bool(fitted)

    def fit(
        self,
        records_or_features: Sequence[Any] | np.ndarray,
        labels: Sequence[int | float],
    ) -> "ExtractConfCalibrator":
        """Fit logistic weights and/or PAVA isotonic calibration curve on labeled examples."""
        if isinstance(records_or_features, np.ndarray) and records_or_features.ndim == 2:
            x_mat = np.asarray(records_or_features, dtype=np.float64)
            if x_mat.shape[1] != len(EXTRACTCONF_FEATURE_NAMES):
                raise ValueError(
                    f"Expected feature matrix width {len(EXTRACTCONF_FEATURE_NAMES)}, got {x_mat.shape[1]}"
                )
        else:
            rows = [_record_to_feature_vector(r) for r in records_or_features]
            if not rows:
                raise ValueError("Training records cannot be empty.")
            x_mat = np.asarray(rows, dtype=np.float64)

        y_arr = np.asarray([float(v) for v in labels], dtype=np.float64)
        if x_mat.shape[0] == 0 or x_mat.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Feature count ({x_mat.shape[0]}) must match label count ({y_arr.shape[0]}).")
        if np.any(~np.isfinite(y_arr)) or np.any((y_arr < 0.0) | (y_arr > 1.0)):
            raise ValueError("Labels must be finite values in [0, 1].")

        if self.method == "heuristic":
            self.fitted = True
            return self

        if self.method in ("logistic", "logistic_isotonic"):
            mu = x_mat.mean(axis=0)
            sd = x_mat.std(axis=0)
            sd = np.where(sd > 1e-8, sd, 1.0)
            z_mat = (x_mat - mu) / sd

            n_samples, n_dim = z_mat.shape
            # Augment with intercept column at index n_dim (unpenalized intercept)
            design = np.concatenate([z_mat, np.ones((n_samples, 1), dtype=np.float64)], axis=1)
            theta = np.zeros(n_dim + 1, dtype=np.float64)
            pos_rate = float(np.clip(y_arr.mean(), 1e-4, 1.0 - 1e-4))
            theta[-1] = math.log(pos_rate / (1.0 - pos_rate))
            reg_diag = np.diag([self.l2_reg] * n_dim + [1e-6])

            for _ in range(30):
                logits = design @ theta
                probs = _sigmoid_vec(logits)
                w_irls = np.maximum(probs * (1.0 - probs), 1e-6)
                grad = design.T @ (probs - y_arr) + reg_diag @ theta
                hess = (design.T * w_irls) @ design + reg_diag
                try:
                    step = np.linalg.solve(hess, grad)
                except np.linalg.LinAlgError:
                    break
                theta -= step
                if float(np.max(np.abs(step))) < 1e-7:
                    break

            self.mean = mu
            self.scale = sd
            self.weights = theta[:n_dim]
            self.bias = float(theta[-1])

            if self.method == "logistic_isotonic":
                raw_logits = z_mat @ self.weights + self.bias
                kx, ky = _fit_pava_isotonic(raw_logits, y_arr)
                self.iso_knots_x = tuple(kx)
                self.iso_knots_y = tuple(ky)
            else:
                self.iso_knots_x = ()
                self.iso_knots_y = ()
        elif self.method == "isotonic":
            base_scores = np.asarray(
                [_heuristic_risk_from_features(row) for row in x_mat.tolist()],
                dtype=np.float64,
            )
            kx, ky = _fit_pava_isotonic(base_scores, y_arr)
            self.iso_knots_x = tuple(kx)
            self.iso_knots_y = tuple(ky)

        self.fitted = True
        return self

    def predict_risk(self, record_or_features: Any) -> float:
        """Predict calibrated defect risk in `[0, 1]` for one feature vector or record."""
        feats = _record_to_feature_vector(record_or_features)
        if not self.fitted or self.method == "heuristic":
            return _heuristic_risk_from_features(feats)

        x_vec = np.asarray(feats, dtype=np.float64)
        if self.method == "logistic":
            z_val = float(np.dot((x_vec - self.mean) / self.scale, self.weights) + self.bias)
            return float(_sigmoid(z_val))
        if self.method == "logistic_isotonic":
            z_val = float(np.dot((x_vec - self.mean) / self.scale, self.weights) + self.bias)
            return float(_predict_isotonic(np.asarray([z_val], dtype=np.float64), self.iso_knots_x, self.iso_knots_y)[0])
        base = _heuristic_risk_from_features(feats)
        return float(_predict_isotonic(np.asarray([base], dtype=np.float64), self.iso_knots_x, self.iso_knots_y)[0])

    def predict_risks(self, records_or_features: Sequence[Any] | np.ndarray) -> list[float]:
        """Predict calibrated defect risks in `[0, 1]` across a batch."""
        if isinstance(records_or_features, np.ndarray) and records_or_features.ndim == 2:
            return [self.predict_risk(row) for row in records_or_features.tolist()]
        return [self.predict_risk(r) for r in records_or_features]

    def score_item(
        self,
        item: Any,
        *,
        json_schema: Mapping[str, Any] | str | None = None,
        max_tokens: int = 512,
        telemetry: Any = None,
        repaired: bool | None = None,
        fallback_used: bool | None = None,
    ) -> dict[str, Any]:
        """Score an engine `GenerationItem` (or dict) and return risk + escalation flag."""
        eff_tel = telemetry if telemetry is not None else getattr(item, "telemetry", None)
        eff_rep = bool(getattr(item, "repaired", False)) if repaired is None else bool(repaired)
        eff_fb = bool(getattr(item, "fallback_used", False)) if fallback_used is None else bool(fallback_used)
        feats = extract_extractconf_features(
            parsed=getattr(item, "parsed", None),
            response_text=getattr(item, "text", None),
            json_schema=json_schema,
            prompt_tokens=int(getattr(item, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(item, "completion_tokens", 0) or 0),
            max_tokens=max_tokens,
            valid_json=bool(getattr(item, "valid_json", True)),
            valid_schema=bool(getattr(item, "valid_schema", True)),
            finish_reason=str(getattr(item, "finish_reason", "stop")),
            repaired=eff_rep,
            fallback_used=eff_fb,
            telemetry=eff_tel,
        )
        risk = self.predict_risk(feats)
        return {
            "risk": round(float(risk), 6),
            "escalate": bool(risk >= self.risk_threshold),
            "has_telemetry": bool(feats[0] > 0.5),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "feature_names": list(EXTRACTCONF_FEATURE_NAMES),
            "method": self.method,
            "l2_reg": self.l2_reg,
            "risk_threshold": self.risk_threshold,
            "mean": [float(x) for x in self.mean.tolist()],
            "scale": [float(x) for x in self.scale.tolist()],
            "weights": [float(x) for x in self.weights.tolist()],
            "bias": self.bias,
            "iso_knots_x": list(self.iso_knots_x),
            "iso_knots_y": list(self.iso_knots_y),
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExtractConfCalibrator":
        feat_names = tuple(payload.get("feature_names") or EXTRACTCONF_FEATURE_NAMES)
        if feat_names != EXTRACTCONF_FEATURE_NAMES:
            raise ValueError(
                f"ExtractConf feature schema mismatch: expected {len(EXTRACTCONF_FEATURE_NAMES)} features."
            )
        return cls(
            method=payload.get("method", "logistic_isotonic"),
            l2_reg=float(payload.get("l2_reg", 1.0)),
            risk_threshold=float(payload.get("risk_threshold", 0.50)),
            mean=payload.get("mean"),
            scale=payload.get("scale"),
            weights=payload.get("weights"),
            bias=float(payload.get("bias", 0.0)),
            iso_knots_x=payload.get("iso_knots_x"),
            iso_knots_y=payload.get("iso_knots_y"),
            fitted=bool(payload.get("fitted", True)),
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "ExtractConfCalibrator":
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        if not isinstance(payload, Mapping):
            raise ValueError("Expected JSON object for ExtractConfCalibrator.")
        return cls.from_dict(payload)

    def save_json(self, path: str | Path) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(self.to_json(indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_json(cls, path: str | Path) -> "ExtractConfCalibrator":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


_PRIM_MATCH = re.compile(r'[^\s,{}\[\]":]+').match
_WS_SET = frozenset(" \t\n\r")


def _scan_string_fallback(s: str, quote_pos: int, n: int) -> tuple[int, bool]:
    """Fallback unescaped-quote scanner when `_json_scanstring` encounters truncated/malformed escapes."""
    pos = quote_pos + 1
    while pos < n:
        q = s.find('"', pos)
        if q < 0:
            return n, False
        bs = q - 1
        while bs > quote_pos and s[bs] == "\\":
            bs -= 1
        if ((q - 1 - bs) & 1) == 0:
            return q + 1, True
        pos = q + 1
    return n, False


def _scan_balanced_container_end(s: str, start: int, n: int) -> tuple[int, bool]:
    """Scan a balanced `{...}` or `[...]` span using C `scanstring` for strings."""
    open_ch = s[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 1
    idx = start + 1
    sc = _json_scanstring
    while idx < n and depth > 0:
        ch = s[idx]
        if ch == '"':
            try:
                _, idx = sc(s, idx + 1, False)
            except Exception:
                idx, closed = _scan_string_fallback(s, idx, n)
                if not closed:
                    return n, False
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx + 1, True
        idx += 1
    return n, False


def locate_json_value_spans(
    raw_text: str,
    *,
    include_nested: bool = True,
    include_containers: bool = False,
    max_depth: int = 64,
) -> dict[str, tuple[int, int]]:
    """Locate exact `(start_char, end_char)` spans for JSON values in a single pure-CPU pass (`~0.02 ms/doc`).

    Handles nested objects (`a.b.c`), arrays (`items[0].name`, `[0]`), escaped strings, numbers,
    booleans, nulls, empty containers, and partial/malformed/truncated JSON gracefully without
    raising. Excludes JSON syntax tokens and keys; trims outer quotes on non-empty string values
    while retaining `(start, end)` on empty strings `""`.
    """
    if not isinstance(raw_text, str) or not raw_text:
        return {}
    s = raw_text
    n = len(s)
    ws = _WS_SET
    sc = _json_scanstring
    prim = _PRIM_MATCH

    idx = 0
    while idx < n and s[idx] in ws:
        idx += 1
    if idx >= n:
        return {}
    c0 = s[idx]
    if c0 == "{":
        # [kind, path_prefix, start_pos, child_count]
        stack: list[list[Any]] = [["obj", "", idx, 0]]
    elif c0 == "[":
        stack = [["arr", "", idx, 0]]
    else:
        return {}
    idx += 1

    spans: dict[str, tuple[int, int]] = {}
    eff_max_depth = max(1, int(max_depth))
    aborted = False

    while stack:
        while idx < n and s[idx] in ws:
            idx += 1
        if idx >= n:
            aborted = True
            break
        fr = stack[-1]
        ch = s[idx]
        if fr[0] == "obj":
            if ch == "}":
                idx += 1
                stack.pop()
                prefix = fr[1]
                if prefix and (include_containers or fr[3] == 0):
                    spans[prefix] = (fr[2], idx)
                continue
            if ch == ",":
                idx += 1
                continue
            if ch != '"':
                aborted = True
                break
            try:
                key_s, idx = sc(s, idx + 1, False)
            except Exception:
                key_end, closed = _scan_string_fallback(s, idx, n)
                if not closed:
                    aborted = True
                    break
                key_s = s[idx + 1 : key_end - 1]
                idx = key_end
            while idx < n and s[idx] in ws:
                idx += 1
            if idx >= n or s[idx] != ":":
                aborted = True
                break
            idx += 1
            while idx < n and s[idx] in ws:
                idx += 1
            if idx >= n:
                aborted = True
                break
            prefix = fr[1]
            cpath = f"{prefix}.{key_s}" if prefix else key_s
            fr[3] += 1
        else:
            if ch == "]":
                idx += 1
                stack.pop()
                prefix = fr[1]
                if prefix and (include_containers or fr[3] == 0):
                    spans[prefix] = (fr[2], idx)
                continue
            if ch == ",":
                idx += 1
                continue
            cpath = f"{fr[1]}[{fr[3]}]"
            fr[3] += 1

        vch = s[idx]
        if vch == '"':
            vs = idx
            try:
                _, ve = sc(s, vs + 1, False)
                spans[cpath] = (vs + 1, ve - 1) if (ve - vs > 2) else (vs, ve)
                idx = ve
            except Exception:
                ve, closed = _scan_string_fallback(s, vs, n)
                if closed:
                    spans[cpath] = (vs + 1, ve - 1) if (ve - vs > 2) else (vs, ve)
                    idx = ve
                else:
                    spans[cpath] = (vs + 1, n) if (n - vs > 1) else (vs, n)
                    idx = n
                    aborted = True
                    break
        elif vch == "{" or vch == "[":
            if include_nested and len(stack) < eff_max_depth:
                stack.append(["obj" if vch == "{" else "arr", cpath, idx, 0])
                idx += 1
            else:
                ve, closed = _scan_balanced_container_end(s, idx, n)
                spans[cpath] = (idx, ve)
                idx = ve
                if not closed:
                    aborted = True
                    break
        else:
            pm = prim(s, idx)
            if pm is None:
                aborted = True
                break
            ve = pm.end()
            spans[cpath] = (idx, ve)
            idx = ve

    if aborted and stack:
        end_pos = min(n, idx)
        for fr in reversed(stack):
            prefix = fr[1]
            if prefix and (include_containers or fr[3] == 0) and prefix not in spans:
                if end_pos > fr[2]:
                    spans[prefix] = (fr[2], end_pos)

    return spans


def _min_sliding_window_mean(values: Sequence[float], window: int) -> float:
    n = len(values)
    if n == 0:
        return _NEUTRAL_MARGIN
    w = max(1, min(int(window), n))
    cur = sum(values[:w])
    best = cur
    for i in range(w, n):
        cur += values[i] - values[i - w]
        if cur < best:
            best = cur
    return float(best / float(w))


def _extract_step_margin_and_entropy_arrays(
    telemetry: Any,
) -> tuple[list[float | None], list[float | None]]:
    """Extract per-step `(top2_margins, h_pres)` aligned 1:1 with decode steps (`None` for missing/NaN)."""
    if telemetry is None:
        return [], []
    if isinstance(telemetry, Mapping):
        m_raw = telemetry.get("top2_margin", telemetry.get("margin"))
        h_raw = telemetry.get("h_pre", telemetry.get("entropy"))
        margins = [
            _finite_number(x)
            for x in (m_raw if isinstance(m_raw, Sequence) and not isinstance(m_raw, (str, bytes)) else ())
        ]
        entropies = [
            _finite_number(x)
            for x in (h_raw if isinstance(h_raw, Sequence) and not isinstance(h_raw, (str, bytes)) else ())
        ]
        return margins, entropies
    if isinstance(telemetry, Sequence) and not isinstance(telemetry, (str, bytes, bytearray)):
        margins_out: list[float | None] = []
        h_out: list[float | None] = []
        for step in telemetry:
            if step is None:
                margins_out.append(None)
                h_out.append(None)
            elif isinstance(step, Mapping):
                mf = _finite_number(step.get("top2_margin"))
                if mf is None:
                    mf = _finite_number(step.get("margin"))
                hf = _finite_number(step.get("h_pre"))
                if hf is None:
                    hf = _finite_number(step.get("entropy"))
                margins_out.append(mf)
                h_out.append(hf)
            elif (
                isinstance(step, Sequence)
                and not isinstance(step, (str, bytes, bytearray))
                and len(step) >= 4
            ):
                margins_out.append(_finite_number(step[2]))
                h_out.append(_finite_number(step[1]))
            else:
                margins_out.append(None)
                h_out.append(None)
        return margins_out, h_out
    return [], []


def _offsets_from_token_texts(token_texts: Sequence[str]) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    pos = 0
    for piece in token_texts:
        s = str(piece)
        end = pos + len(s)
        offsets.append((pos, end))
        pos = end
    return offsets


@dataclass(frozen=True, slots=True)
class FieldValueSpanConfidence:
    """Localized token-margin & entropy summary for one semantic JSON leaf value."""

    path: str
    char_span: tuple[int, int]
    n_tokens: int
    mean_margin: float
    min_margin: float
    min_window_margin: float
    first_tok_margin: float
    mean_h_pre: float = 0.0
    max_h_pre: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "char_span": [int(self.char_span[0]), int(self.char_span[1])],
            "n_tokens": int(self.n_tokens),
            "mean_margin": round(float(self.mean_margin), 6),
            "min_margin": round(float(self.min_margin), 6),
            "min_window_margin": round(float(self.min_window_margin), 6),
            "first_tok_margin": round(float(self.first_tok_margin), 6),
            "mean_h_pre": round(float(self.mean_h_pre), 6),
            "max_h_pre": round(float(self.max_h_pre), 6),
        }


@dataclass(frozen=True, slots=True)
class JsonValueSpanConfidenceSummary:
    """Value-span localized confidence across semantic JSON values (syntax/keys excluded)."""

    has_value_spans: bool
    n_fields: int
    n_value_tokens: int
    val_min_window_margin: float
    val_min_field_margin: float
    val_min_first_tok_margin: float
    val_mean_margin: float
    val_min_tok_margin: float
    worst_field_path: str | None
    window_size: int = 4
    fields: dict[str, FieldValueSpanConfidence] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_value_spans": bool(self.has_value_spans),
            "n_fields": int(self.n_fields),
            "n_value_tokens": int(self.n_value_tokens),
            "val_min_window_margin": round(float(self.val_min_window_margin), 6),
            "val_min_field_margin": round(float(self.val_min_field_margin), 6),
            "val_min_first_tok_margin": round(float(self.val_min_first_tok_margin), 6),
            "val_mean_margin": round(float(self.val_mean_margin), 6),
            "val_min_tok_margin": round(float(self.val_min_tok_margin), 6),
            "worst_field_path": self.worst_field_path,
            "window_size": int(self.window_size),
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
        }


def compute_json_value_span_confidence(
    raw_text: str,
    *,
    token_offsets: Sequence[tuple[int, int]] | None = None,
    token_texts: Sequence[str] | None = None,
    telemetry: Any = None,
    top2_margins: Sequence[float | None] | None = None,
    h_pre: Sequence[float | None] | None = None,
    window_size: int = 4,
    include_nested: bool = True,
    tracked_paths: Sequence[str] | None = None,
) -> JsonValueSpanConfidenceSummary:
    """Score semantic JSON leaf values with localized sliding windows (`<= 0.05 ms/doc` pure CPU).

    Emits:
      - `val_min_window_margin`: minimum intra-value sliding-window mean margin across value spans
      - `val_min_field_margin`: minimum per-field mean margin across value spans
      - `val_min_first_tok_margin`: minimum first-token margin across value spans
      - `worst_field_path`: exact dotted/indexed path (`a.b[0].c`) of the lowest-margin value span
    """
    eff_w = max(1, int(window_size))
    empty = JsonValueSpanConfidenceSummary(
        has_value_spans=False,
        n_fields=0,
        n_value_tokens=0,
        val_min_window_margin=_NEUTRAL_MARGIN,
        val_min_field_margin=_NEUTRAL_MARGIN,
        val_min_first_tok_margin=_NEUTRAL_MARGIN,
        val_mean_margin=_NEUTRAL_MARGIN,
        val_min_tok_margin=_NEUTRAL_MARGIN,
        worst_field_path=None,
        window_size=eff_w,
        fields={},
    )
    if not isinstance(raw_text, str) or not raw_text:
        return empty

    if token_offsets is not None:
        raw_offsets = token_offsets
    elif token_texts is not None:
        raw_offsets = _offsets_from_token_texts(token_texts)
    else:
        return empty
    n_tok = len(raw_offsets)
    if n_tok == 0:
        return empty

    tel_margins: list[float | None]
    tel_h: list[float | None]
    if top2_margins is not None:
        _fn = _finite_number
        tel_margins = [x if (type(x) is float and _ISFINITE(x)) else _fn(x) for x in top2_margins]
        tel_h = (
            [x if (type(x) is float and _ISFINITE(x)) else _fn(x) for x in h_pre]
            if h_pre is not None
            else []
        )
    else:
        tel_margins, tel_h = _extract_step_margin_and_entropy_arrays(telemetry)
        if h_pre is not None:
            _fn = _finite_number
            tel_h = [x if (type(x) is float and _ISFINITE(x)) else _fn(x) for x in h_pre]

    if not tel_margins:
        return empty

    n_usable = min(n_tok, len(tel_margins))
    spans = locate_json_value_spans(
        raw_text,
        include_nested=include_nested,
        include_containers=(tracked_paths is not None),
    )
    if not spans:
        return empty

    target_paths = list(spans.keys()) if tracked_paths is None else [str(p) for p in tracked_paths]
    tok_starts: list[int] = [0] * n_usable
    tok_ends: list[int] = [0] * n_usable
    is_monotonic = True
    prev_s = -1
    prev_e = -1
    for i in range(n_usable):
        s_i, e_i = raw_offsets[i]
        tok_starts[i] = s_i
        tok_ends[i] = e_i
        if s_i < prev_s or e_i < prev_e:
            is_monotonic = False
        prev_s = s_i
        prev_e = e_i

    field_map: dict[str, FieldValueSpanConfidence] = {}
    all_val_margins: list[float] = []
    has_h = len(tel_h) >= n_usable

    for path in target_paths:
        span = spans.get(path)
        if span is None:
            continue
        s_ch, e_ch = span
        if is_monotonic:
            lo = bisect_right(tok_ends, s_ch)
            hi = bisect_left(tok_starts, e_ch)
            idxs = [i for i in range(lo, hi) if tok_ends[i] > s_ch and tok_starts[i] < e_ch]
            if not idxs:
                lo_b = bisect_left(tok_ends, s_ch)
                hi_b = bisect_right(tok_starts, e_ch)
                idxs = [i for i in range(lo_b, hi_b) if tok_ends[i] >= s_ch and tok_starts[i] <= e_ch]
        else:
            idxs = [i for i in range(n_usable) if tok_ends[i] > s_ch and tok_starts[i] < e_ch]
            if not idxs:
                idxs = [i for i in range(n_usable) if tok_ends[i] >= s_ch and tok_starts[i] <= e_ch]

        ms: list[float] = []
        hs: list[float] = []
        for i in idxs:
            mf = tel_margins[i]
            if mf is not None:
                m_clamped = max(0.0, mf)
                ms.append(m_clamped)
                if has_h and tel_h[i] is not None:
                    hs.append(max(0.0, tel_h[i]))  # type: ignore[arg-type]
        if not ms:
            continue
        all_val_margins.extend(ms)
        mean_m = sum(ms) / float(len(ms))
        min_m = min(ms)
        min_wm = _min_sliding_window_mean(ms, eff_w)
        first_m = ms[0]
        mean_h = (sum(hs) / float(len(hs))) if hs else 0.0
        max_h = max(hs) if hs else 0.0
        field_map[path] = FieldValueSpanConfidence(
            path=path,
            char_span=(s_ch, e_ch),
            n_tokens=len(ms),
            mean_margin=mean_m,
            min_margin=min_m,
            min_window_margin=min_wm,
            first_tok_margin=first_m,
            mean_h_pre=mean_h,
            max_h_pre=max_h,
        )

    if not field_map:
        return empty

    worst = min(
        field_map.values(),
        key=lambda f: (f.min_window_margin, f.mean_margin, f.first_tok_margin, f.path),
    )
    return JsonValueSpanConfidenceSummary(
        has_value_spans=True,
        n_fields=len(field_map),
        n_value_tokens=len(all_val_margins),
        val_min_window_margin=min(f.min_window_margin for f in field_map.values()),
        val_min_field_margin=min(f.mean_margin for f in field_map.values()),
        val_min_first_tok_margin=min(f.first_tok_margin for f in field_map.values()),
        val_mean_margin=sum(all_val_margins) / float(len(all_val_margins)),
        val_min_tok_margin=min(f.min_margin for f in field_map.values()),
        worst_field_path=worst.path,
        window_size=eff_w,
        fields=field_map,
    )


def compute_extractconf_risk(
    *,
    parsed: Any = None,
    response_text: str | None = None,
    json_schema: Mapping[str, Any] | str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    max_tokens: int = 512,
    valid_json: bool = True,
    valid_schema: bool = True,
    finish_reason: str = "stop",
    repaired: bool = False,
    fallback_used: bool = False,
    telemetry: Any = None,
    calibrator: ExtractConfCalibrator | None = None,
    _already_parsed: bool = False,
) -> float:
    """Compute `ExtractConf` extraction defect risk in `[0, 1]` at ~0 ms CPU overhead."""
    feats = extract_extractconf_features(
        parsed=parsed,
        response_text=response_text,
        json_schema=json_schema,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        valid_json=valid_json,
        valid_schema=valid_schema,
        finish_reason=finish_reason,
        repaired=repaired,
        fallback_used=fallback_used,
        telemetry=telemetry,
        _already_parsed=_already_parsed,
    )
    if calibrator is not None:
        return float(calibrator.predict_risk(feats))
    return _heuristic_risk_from_features(feats)


__all__ = [
    "CalibrationMethod",
    "EXTRACTCONF_FEATURE_NAMES",
    "ExtractConfCalibrator",
    "ExtractionTelemetry",
    "FieldValueSpanConfidence",
    "JsonValueSpanConfidenceSummary",
    "VALID_CALIBRATION_METHODS",
    "compute_extractconf_risk",
    "compute_json_value_span_confidence",
    "extract_extractconf_features",
    "locate_json_value_spans",
    "normalize_extraction_telemetry",
    "parse_json_schema_dict",
]
