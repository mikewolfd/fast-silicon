"""Zero-cost Conformal Risk Control (`Split-CRC`, `SCRC-PAC-RCPS`, `SCRC-PAC-DKW`) for `OvisOCR3` escalation (`fs-m03c`, `fs-dm3b`).

Reuses `fast_shared.croq.calibrate_split_crc`, `calibrate_scrc_pac`, and `calibrate_scrc_pac_dkw`
on the zero-overhead `LogprobConfidence.min_window_margin` (`w=16`) signal produced during normal
OvisOCR3 decoding:
  - `marginal_split_crc` (default, backward-compatible): Theorem 2 finite-sample exact Split-CRC
    with mandatory `+B/(n+1)` correction (`E[L_{n+1} * 1[not escalated]] <= alpha`). Does NOT
    bound conditional selective risk `P(bad page | auto-accepted)`.
  - `pac_conditional_rcps` (opt-in): finite-sample `(1 - delta)`-PAC conditional selective risk
    control (`P(1_A * E[L | accepted] <= alpha) >= 1 - delta`) over a pre-specified / deterministic
    order-statistic `G`-grid via exact Clopper-Pearson (binary) or Hoeffding-KL (bounded) UCB.
  - `pac_conditional_dkw` (opt-in): distribution-free zero-Fit-split simultaneous Massart-DKW
    ratio UCB (`P(1_A * E[L | accepted] <= alpha) >= 1 - delta`) over all thresholds simultaneously.

Sign & tie convention (exact IEEE-754 float64, zero rounding):
  - Risk score `S = -min_window_margin` (higher `S` <=> lower local token margin <=> higher risk).
  - Accepts (does NOT escalate) iff `S < hat_lam` (strict `<`), equivalently:
      `min_window_margin > -hat_lam`.
  - Escalates iff `not cal.accepts(-min_window_margin)`, equivalently:
      `S >= hat_lam`  <=>  `min_window_margin <= -hat_lam`.
  - Exact ties at `min_window_margin == -hat_lam` (`S == hat_lam`) MUST escalate so finite-sample
    risk bounds hold under tied scores.
  - Whenever `n_cal < min_n_required` (`feasible == False`) or no candidate threshold certifies
    the budget (`threshold_kind == "neg_inf"`), the rule fails closed and escalates every page.
  - Ovis results without page-level `logprob_confidence` (including `region_routing` /
    `hybrid_native` spliced pages) fail closed (escalate) by design; PAC modes additionally fail
    closed on ANY non-finite `min_window_margin` (`NaN`, `+inf`, `-inf`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
import warnings

if TYPE_CHECKING:
    from fast_shared._selective_risk import SelectiveRiskCalibration

_logger = logging.getLogger(__name__)

ConformalGuaranteeType = Literal["marginal_split_crc", "pac_conditional_rcps", "pac_conditional_dkw"]
VALID_CONFORMAL_GUARANTEE_TYPES: tuple[ConformalGuaranteeType, ...] = (
    "marginal_split_crc",
    "pac_conditional_rcps",
    "pac_conditional_dkw",
)
DEFAULT_CONFORMAL_GUARANTEE_TYPE: ConformalGuaranteeType = "marginal_split_crc"
DEFAULT_CONFORMAL_DELTA: float = 0.05
DEFAULT_CONFORMAL_GRID_SIZE: int = 8

_METHOD_TO_GUARANTEE_TYPE: dict[str, ConformalGuaranteeType] = {
    "split_crc": "marginal_split_crc",
    "scrc_pac_rcps": "pac_conditional_rcps",
    "scrc_pac_dkw": "pac_conditional_dkw",
}

CONFORMAL_CALIBRATION_SCHEMA_VERSION: int = 1
CONFORMAL_SCORE_NAME: Literal["neg_min_window_margin"] = "neg_min_window_margin"
DEFAULT_CONFORMAL_WINDOW_SIZE: int = 16
DEFAULT_CONFORMAL_MODEL: str = "OvisOCR3-x4v"
DEFAULT_CONFORMAL_LOSS_NAME: str = "binary_err_lt_085"
DEFAULT_CONFORMAL_CALIBRATION_SOURCE: str = "builtin:ovisocr3-x4v-stage0-n64"
DEFAULT_CONFORMAL_REFERENCE_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)

# Independent Stage-0 N=64 Markdown calibration pages for OvisOCR3-x4v (16/64 binary errors under
# `primary_score < 0.85 or not valid`, window_size=16; strictly disjoint from held-out evaluation).
# Stored losslessly as exact IEEE-754 float64 values sorted by descending `min_window_margin`
# (ascending risk score `S = -min_window_margin`).
_STAGE0_OVISOCR3_X4V_MIN_WINDOW_MARGINS: tuple[float, ...] = (
    10.953125,
    10.87207,
    10.847656,
    10.84375,
    10.8125,
    10.75,
    10.644531,
    10.59375,
    10.550781,
    10.336914,
    10.224609,
    10.208984,
    10.191406,
    10.091797,
    9.810547,
    9.770752,
    9.599609,
    9.586914,
    9.548828,
    9.50293,
    9.421875,
    9.403931,
    9.21875,
    9.151184,
    9.108521,
    8.983887,
    8.924805,
    8.868896,
    8.782715,
    8.78125,
    8.708984,
    8.617676,
    8.564453,
    8.373047,
    8.37207,
    8.34375,
    8.34375,
    8.332031,
    8.23645,
    8.193542,
    8.064453,
    7.938477,
    7.915771,
    7.890625,
    7.886719,
    7.816406,
    7.77832,
    7.581543,
    7.425781,
    7.220947,
    7.046875,
    6.990845,
    6.609375,
    6.30542,
    6.265625,
    6.165039,
    6.125,
    5.203125,
    4.671875,
    2.90625,
    2.609375,
    2.070312,
    1.695312,
    1.546875,
)

_STAGE0_OVISOCR3_X4V_BINARY_LOSSES: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    1.0,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    1.0,
    1.0,
    0.0,
    1.0,
    1.0,
)


def _is_bool_like(value: Any) -> bool:
    """Reject Python `bool` and NumPy `bool_` scalars without importing `numpy`."""
    return isinstance(value, bool) or type(value).__name__ in ("bool", "bool_")


def validate_target_unescalated_risk(alpha: float) -> float:
    """Validate `target_unescalated_risk` (`alpha`) as a non-bool finite float strictly in `(0, 1)`."""
    if _is_bool_like(alpha):
        raise ValueError(f"target_unescalated_risk cannot be bool, got {alpha!r}.")
    try:
        af = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"target_unescalated_risk must be a float in (0, 1), got {alpha!r}.") from exc
    if not math.isfinite(af) or not (0.0 < af < 1.0):
        raise ValueError(f"target_unescalated_risk must lie strictly in (0, 1), got {alpha!r}.")
    return af


def validate_conformal_guarantee_type(guarantee_type: str) -> ConformalGuaranteeType:
    """Validate conformal guarantee mode in `VALID_CONFORMAL_GUARANTEE_TYPES`."""
    if not isinstance(guarantee_type, str) or guarantee_type not in VALID_CONFORMAL_GUARANTEE_TYPES:
        raise ValueError(
            f"Unsupported guarantee_type={guarantee_type!r}; "
            f"expected one of {VALID_CONFORMAL_GUARANTEE_TYPES}."
        )
    return guarantee_type  # type: ignore[return-value]


def validate_conformal_delta(delta: float) -> float:
    """Validate PAC failure probability `delta` as a non-bool finite float strictly in `(0, 1)`."""
    if _is_bool_like(delta):
        raise ValueError(f"delta cannot be bool, got {delta!r}.")
    try:
        df = float(delta)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"delta must be a float in (0, 1), got {delta!r}.") from exc
    if not math.isfinite(df) or not (0.0 < df < 1.0):
        raise ValueError(f"delta must lie strictly in (0, 1), got {delta!r}.")
    return df


def validate_conformal_grid_size(grid_size: int) -> int:
    """Validate RCPS candidate grid size as a positive non-bool integer (`>= 1`)."""
    if _is_bool_like(grid_size) or not isinstance(grid_size, int) or grid_size < 1:
        raise ValueError(f"grid_size must be a positive int >= 1, got {grid_size!r}.")
    return grid_size


def _coerce_finite_float_tuple(values: Sequence[Any], *, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of finite numbers, got {type(values).__name__}.")
    raw = list(values)
    if not raw:
        raise ValueError(f"{name} must be non-empty.")
    out: list[float] = []
    for idx, item in enumerate(raw):
        if _is_bool_like(item):
            raise ValueError(f"{name}[{idx}] cannot be bool, got {item!r}.")
        try:
            fv = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}[{idx}] must be numeric, got {item!r}.") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] must be finite, got {item!r}.")
        out.append(fv)
    return tuple(out)


def _require_int_field(value: Any, *, name: str) -> int:
    if _is_bool_like(value) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool/float/str), got {value!r}.")
    return value


def _require_str_field(payload: Mapping[str, Any], key: str, default: str) -> str:
    if key not in payload:
        return default
    raw = payload[key]
    if not isinstance(raw, str):
        raise ValueError(f"{key} must be a str, got {raw!r}.")
    return raw


def _is_ovis_result(ocr_result: Any) -> bool:
    """Return True if `ocr_result` originated from an OvisOCR backend (or has no backend tag)."""
    raw_be = getattr(ocr_result, "backend_used", None)
    if raw_be is None:
        return True
    be = str(raw_be).strip().lower()
    if not be:
        return True
    return be == "ovis" or be.startswith("ovis:")


@dataclass(frozen=True)
class ConformalCalibrationDataset:
    """Lossless float64 calibration table for Split-CRC `OvisOCR3` `min_window_margin` escalation."""

    model: str
    min_window_margins: tuple[float, ...]
    losses: tuple[float, ...]
    score_name: Literal["neg_min_window_margin"] = CONFORMAL_SCORE_NAME
    loss_name: str = DEFAULT_CONFORMAL_LOSS_NAME
    window_size: int = DEFAULT_CONFORMAL_WINDOW_SIZE
    bound_b: float = 1.0
    strict_lt: bool = True
    calibration_split: str = "custom"
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"model must be a non-empty string, got {self.model!r}.")
        if self.score_name != CONFORMAL_SCORE_NAME:
            raise ValueError(
                f"Unsupported score_name={self.score_name!r}; expected {CONFORMAL_SCORE_NAME!r}."
            )
        if not isinstance(self.loss_name, str) or not self.loss_name.strip():
            raise ValueError(f"loss_name must be a non-empty string, got {self.loss_name!r}.")
        if _is_bool_like(self.window_size) or not isinstance(self.window_size, int) or self.window_size < 1:
            raise ValueError(f"window_size must be a positive int, got {self.window_size!r}.")
        if _is_bool_like(self.bound_b) or not math.isfinite(float(self.bound_b)) or float(self.bound_b) <= 0.0:
            raise ValueError(f"bound_b must be finite and > 0, got {self.bound_b!r}.")
        if self.strict_lt is not True:
            raise ValueError("Split-CRC requires strict_lt=True (left-continuous strict `<` acceptance).")

        mwms = _coerce_finite_float_tuple(self.min_window_margins, name="min_window_margins")
        losses = _coerce_finite_float_tuple(self.losses, name="losses")
        if len(mwms) != len(losses):
            raise ValueError(
                f"min_window_margins length ({len(mwms)}) != losses length ({len(losses)})."
            )
        b_val = float(self.bound_b)
        for idx, lv in enumerate(losses):
            if lv < 0.0 or lv > b_val:
                raise ValueError(f"losses[{idx}]={lv!r} lies outside [0, {b_val}].")
        object.__setattr__(self, "bound_b", b_val)
        object.__setattr__(self, "min_window_margins", mwms)
        object.__setattr__(self, "losses", losses)

    @property
    def n_cal(self) -> int:
        return len(self.min_window_margins)

    @property
    def cal_scores(self) -> tuple[float, ...]:
        """Exact IEEE-754 negated margin risk scores `S_i = -min_window_margin_i`."""
        return tuple(-m for m in self.min_window_margins)

    @property
    def empirical_loss_rate(self) -> float:
        return math.fsum(self.losses) / float(len(self.losses))

    def calibrate(
        self,
        target_unescalated_risk: float,
        *,
        calibration_source: str | None = None,
        guarantee_type: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
        delta: float = DEFAULT_CONFORMAL_DELTA,
        grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
        candidate_margins: Sequence[float] | None = None,
        is_binary: bool | None = None,
        warn: bool = True,
    ) -> ConformalEscalationRule:
        """Calibrate an exact conformal escalation rule (`marginal_split_crc`, `pac_conditional_rcps`, or `pac_conditional_dkw`)."""
        return calibrate_conformal_escalation(
            target_unescalated_risk,
            calibration=self,
            _calibration_source=calibration_source,
            guarantee_type=guarantee_type,
            delta=delta,
            grid_size=grid_size,
            candidate_margins=candidate_margins,
            is_binary=is_binary,
            warn=warn,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CONFORMAL_CALIBRATION_SCHEMA_VERSION,
            "model": self.model,
            "score_name": self.score_name,
            "loss_name": self.loss_name,
            "window_size": int(self.window_size),
            "bound_b": float(self.bound_b),
            "strict_lt": True,
            "n_cal": self.n_cal,
            "calibration_split": self.calibration_split,
            "notes": self.notes,
            "min_window_margins": [float(m) for m in self.min_window_margins],
            "losses": [float(lv) for lv in self.losses],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConformalCalibrationDataset:
        if not isinstance(payload, Mapping):
            raise ValueError("Expected JSON object for ConformalCalibrationDataset.")
        if "schema_version" in payload:
            ver = _require_int_field(payload["schema_version"], name="schema_version")
        else:
            ver = CONFORMAL_CALIBRATION_SCHEMA_VERSION
        if ver != CONFORMAL_CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported conformal calibration schema_version={ver!r}.")
        if "strict_lt" in payload and payload["strict_lt"] is not True:
            raise ValueError("Conformal calibration requires strict_lt=True.")

        has_mwm = "min_window_margins" in payload and payload["min_window_margins"] is not None
        has_scores = "cal_scores" in payload and payload["cal_scores"] is not None
        if not has_mwm and not has_scores:
            raise ValueError(
                "Conformal calibration payload must include 'min_window_margins' or 'cal_scores'."
            )
        if has_mwm:
            mwms = _coerce_finite_float_tuple(payload["min_window_margins"], name="min_window_margins")
        else:
            scores = _coerce_finite_float_tuple(payload["cal_scores"], name="cal_scores")
            mwms = tuple(-s for s in scores)
        if has_mwm and has_scores:
            scores = _coerce_finite_float_tuple(payload["cal_scores"], name="cal_scores")
            if len(scores) != len(mwms) or any((-m) != s for m, s in zip(mwms, scores)):
                raise ValueError(
                    "Inconsistent 'min_window_margins' and 'cal_scores': expected cal_scores[i] == -min_window_margins[i]."
                )

        has_losses = "losses" in payload and payload["losses"] is not None
        has_cal_losses = "cal_losses" in payload and payload["cal_losses"] is not None
        if not has_losses and not has_cal_losses:
            raise ValueError("Conformal calibration payload must include 'losses' or 'cal_losses'.")
        if has_losses:
            losses = _coerce_finite_float_tuple(payload["losses"], name="losses")
        else:
            losses = _coerce_finite_float_tuple(payload["cal_losses"], name="cal_losses")
        if has_losses and has_cal_losses:
            cal_losses = _coerce_finite_float_tuple(payload["cal_losses"], name="cal_losses")
            if len(cal_losses) != len(losses) or any(a != b for a, b in zip(losses, cal_losses)):
                raise ValueError("Inconsistent 'losses' and 'cal_losses' arrays in conformal calibration payload.")

        if "n_cal" in payload:
            n_cal_val = _require_int_field(payload["n_cal"], name="n_cal")
            if n_cal_val != len(mwms):
                raise ValueError(f"n_cal={n_cal_val!r} does not match len(min_window_margins)={len(mwms)}.")

        if "window_size" in payload:
            win_val = _require_int_field(payload["window_size"], name="window_size")
        else:
            win_val = DEFAULT_CONFORMAL_WINDOW_SIZE

        bound_raw = payload.get("bound_b", 1.0)
        if _is_bool_like(bound_raw) or not isinstance(bound_raw, (int, float)):
            raise ValueError(f"bound_b must be a finite number > 0, got {bound_raw!r}.")

        score_name_val = _require_str_field(payload, "score_name", CONFORMAL_SCORE_NAME)
        if score_name_val != CONFORMAL_SCORE_NAME:
            raise ValueError(
                f"Unsupported score_name={score_name_val!r}; expected {CONFORMAL_SCORE_NAME!r}."
            )

        model_val = _require_str_field(payload, "model", DEFAULT_CONFORMAL_MODEL)
        loss_name_val = _require_str_field(payload, "loss_name", DEFAULT_CONFORMAL_LOSS_NAME)
        split_val = _require_str_field(payload, "calibration_split", "custom")
        notes_val = _require_str_field(payload, "notes", "")
        for opt_str_key in ("prompt_mode", "source"):
            if opt_str_key in payload and not isinstance(payload[opt_str_key], str):
                raise ValueError(f"{opt_str_key} must be a str, got {payload[opt_str_key]!r}.")

        return cls(
            model=model_val,
            score_name=CONFORMAL_SCORE_NAME,
            loss_name=loss_name_val,
            window_size=win_val,
            bound_b=float(bound_raw),
            strict_lt=True,
            min_window_margins=mwms,
            losses=losses,
            calibration_split=split_val,
            notes=notes_val,
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize losslessly to strict RFC 8259 JSON (`allow_nan=False`)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str | bytes) -> ConformalCalibrationDataset:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        payload = json.loads(text)
        if not isinstance(payload, Mapping):
            raise ValueError("Expected JSON object for ConformalCalibrationDataset.")
        return cls.from_dict(payload)

    def save_json(self, path: str | Path) -> Path:
        dst = Path(path).expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(self.to_json(indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_json(cls, path: str | Path) -> ConformalCalibrationDataset:
        src = Path(path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"Conformal calibration JSON not found: {src}")
        return cls.from_json(src.read_text(encoding="utf-8"))


DEFAULT_OVISOCR3_X4V_CALIBRATION: ConformalCalibrationDataset = ConformalCalibrationDataset(
    model=DEFAULT_CONFORMAL_MODEL,
    score_name=CONFORMAL_SCORE_NAME,
    loss_name=DEFAULT_CONFORMAL_LOSS_NAME,
    window_size=DEFAULT_CONFORMAL_WINDOW_SIZE,
    bound_b=1.0,
    strict_lt=True,
    min_window_margins=_STAGE0_OVISOCR3_X4V_MIN_WINDOW_MARGINS,
    losses=_STAGE0_OVISOCR3_X4V_BINARY_LOSSES,
    calibration_split="stage0_markdown_n64",
    notes=(
        "Independent Stage-0 N=64 OvisOCR3-x4v Markdown calibration split "
        "(16/64 binary errors under primary_score < 0.85 or not valid; w=16 min_window_margin)."
    ),
)


@dataclass(frozen=True)
class ConformalEscalationDecision:
    """Per-page conformal escalation decision with RFC 8259 JSON-safe audit fields."""

    should_escalate: bool
    reason: str
    evaluated: bool
    alpha: float
    threshold_kind: str
    threshold: float | None
    min_window_margin_cutoff: float | None
    min_window_margin: float | None
    score: float | None
    n_cal: int
    feasible: bool
    min_n_required: int | None
    model: str
    loss_name: str
    method: str = "split_crc"
    guarantee_type: str = DEFAULT_CONFORMAL_GUARANTEE_TYPE
    risk_semantics: str = "expected_unconditional_risk_le_alpha"
    delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": str(self.method),
            "guarantee_type": str(self.guarantee_type),
            "risk_semantics": str(self.risk_semantics),
            "strict_lt": True,
            "should_escalate": bool(self.should_escalate),
            "reason": str(self.reason),
            "evaluated": bool(self.evaluated),
            "alpha": float(self.alpha),
            "delta": float(self.delta) if self.delta is not None else None,
            "threshold_kind": str(self.threshold_kind),
            "threshold": float(self.threshold) if self.threshold is not None else None,
            "min_window_margin_cutoff": (
                float(self.min_window_margin_cutoff) if self.min_window_margin_cutoff is not None else None
            ),
            "min_window_margin": float(self.min_window_margin) if self.min_window_margin is not None else None,
            "score": float(self.score) if self.score is not None else None,
            "n_cal": int(self.n_cal),
            "feasible": bool(self.feasible),
            "min_n_required": int(self.min_n_required) if self.min_n_required is not None else None,
            "model": str(self.model),
            "loss_name": str(self.loss_name),
        }


@dataclass(frozen=True)
class ConformalEscalationRule:
    """Calibrated conformal escalation rule wrapping `fast_shared.croq.SelectiveRiskCalibration`."""

    calibration: SelectiveRiskCalibration
    model: str
    score_name: Literal["neg_min_window_margin"]
    loss_name: str
    window_size: int
    calibration_split: str
    calibration_source: str
    calibration_sha256: str = ""
    guarantee_type: ConformalGuaranteeType | None = None
    grid_size: int | None = None
    candidate_thresholds: tuple[tuple[Literal["pos_inf", "finite"], float | None], ...] | None = None
    warnings: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        inferred = _METHOD_TO_GUARANTEE_TYPE.get(str(self.calibration.method))
        if inferred is None:
            raise ValueError(
                f"Unsupported calibration method={self.calibration.method!r} for ConformalEscalationRule."
            )
        if self.guarantee_type is None:
            object.__setattr__(self, "guarantee_type", inferred)
        else:
            gt = validate_conformal_guarantee_type(self.guarantee_type)
            if gt != inferred:
                raise ValueError(
                    f"guarantee_type={gt!r} does not match calibration.method={self.calibration.method!r} "
                    f"(expected {inferred!r})."
                )
            object.__setattr__(self, "guarantee_type", gt)

    @property
    def alpha(self) -> float:
        return float(self.calibration.alpha)

    @property
    def delta(self) -> float | None:
        return float(self.calibration.delta) if self.calibration.delta is not None else None

    @property
    def risk_semantics(self) -> str:
        """Exact mathematical risk guarantee semantics from `fast_shared.croq.SelectiveRiskCalibration`."""
        return str(self.calibration.guarantee_type)

    @property
    def pac_valid(self) -> bool:
        """True iff this rule provides a finite-sample `(1 - delta)`-PAC conditional selective risk guarantee."""
        return self.guarantee_type in ("pac_conditional_rcps", "pac_conditional_dkw")

    @property
    def empirical_conditional_risk(self) -> float | None:
        """Empirical conditional risk `P_hat(bad page | auto-accepted)` on the calibration split (or `None` if 0 accepted)."""
        if self.calibration.cal_empirical_selective_risk is None:
            return None
        val = float(self.calibration.cal_empirical_selective_risk)
        return 0.0 if val == 0.0 else val

    @property
    def bound_b(self) -> float:
        return float(self.calibration.bound_b)

    @property
    def n_cal(self) -> int:
        return int(self.calibration.n_cal)

    @property
    def threshold_kind(self) -> str:
        return str(self.calibration.threshold_kind)

    @property
    def threshold(self) -> float | None:
        """Exact threshold `hat_lam` in `S = -min_window_margin` space (or `None` for +-inf)."""
        if self.calibration.threshold is None:
            return None
        val = float(self.calibration.threshold)
        return 0.0 if val == 0.0 else val

    @property
    def feasible(self) -> bool:
        return bool(self.calibration.feasible)

    @property
    def min_n_required(self) -> int | None:
        return int(self.calibration.min_n_required) if self.calibration.min_n_required is not None else None

    @property
    def escalate_all(self) -> bool:
        """True iff the calibrated rule abstains on every page (`threshold_kind == 'neg_inf'`, fail-closed escalate all)."""
        return bool(self.calibration.abstained)

    @property
    def escalate_none(self) -> bool:
        """True iff the calibrated rule accepts every finite score (`threshold_kind == 'pos_inf'`)."""
        return self.calibration.threshold_kind == "pos_inf"

    @property
    def finite_min_window_margin_cutoff(self) -> float | None:
        """Exact IEEE-754 `-hat_lam` cutoff when finite, else `None` (RFC 8259 JSON-safe)."""
        if self.calibration.threshold_kind != "finite" or self.calibration.threshold is None:
            return None
        val = -float(self.calibration.threshold)
        return 0.0 if val == 0.0 else val

    @property
    def min_window_margin_cutoff(self) -> float:
        """Numeric `min_window_margin` cutoff (`+inf` escalate all, `-inf` escalate none, or exact `-hat_lam`).

        Escalation triggers iff `min_window_margin <= min_window_margin_cutoff` (equivalently
        `-min_window_margin >= hat_lam`, the exact complement of strict `<` acceptance).
        """
        if self.calibration.threshold_kind == "neg_inf":
            return float("inf")
        if self.calibration.threshold_kind == "pos_inf":
            return float("-inf")
        assert self.calibration.threshold is not None
        val = -float(self.calibration.threshold)
        return 0.0 if val == 0.0 else val

    def should_escalate_margin(self, min_window_margin: float | None) -> bool:
        """Exact escalation decision on `min_window_margin` (fail-closed on `None`, `NaN`, or `neg_inf`).

        Preserves exact IEEE-754 tie semantics:
          - Accept iff `-min_window_margin < hat_lam` (strict `<`).
          - Escalate iff `-min_window_margin >= hat_lam` (so exact ties `mwm == -hat_lam` escalate).
          - In PAC conditional modes (`pac_valid=True`), ALL non-finite margins (`NaN`, `+inf`, `-inf`)
            fail closed (`True`) so malformed signals can never fail open.
        """
        if _is_bool_like(min_window_margin):
            raise ValueError(f"min_window_margin cannot be bool, got {min_window_margin!r}.")
        if self.escalate_all:
            return True
        if min_window_margin is None:
            return True
        mf = float(min_window_margin)
        if math.isnan(mf):
            return True
        if self.pac_valid and not math.isfinite(mf):
            return True
        return not self.calibration.accepts(-mf)

    def _make_decision(
        self,
        *,
        should_escalate: bool,
        reason: str,
        evaluated: bool,
        min_window_margin: float | None = None,
    ) -> ConformalEscalationDecision:
        mwm_clean = (
            float(min_window_margin)
            if (min_window_margin is not None and math.isfinite(float(min_window_margin)))
            else None
        )
        if mwm_clean is not None and mwm_clean == 0.0:
            mwm_clean = 0.0
        score_clean = (0.0 if mwm_clean == 0.0 else -mwm_clean) if mwm_clean is not None else None
        return ConformalEscalationDecision(
            should_escalate=should_escalate,
            reason=reason,
            evaluated=evaluated,
            alpha=self.alpha,
            threshold_kind=self.threshold_kind,
            threshold=self.threshold,
            min_window_margin_cutoff=self.finite_min_window_margin_cutoff,
            min_window_margin=mwm_clean,
            score=score_clean,
            n_cal=self.n_cal,
            feasible=self.feasible,
            min_n_required=self.min_n_required,
            model=self.model,
            loss_name=self.loss_name,
            method=str(self.calibration.method),
            guarantee_type=str(self.guarantee_type),
            risk_semantics=self.risk_semantics,
            delta=self.delta,
        )

    def evaluate_result(
        self,
        ocr_result: Any,
        *,
        escalate_on_truncation: bool = True,
        require_ovis_backend: bool = True,
    ) -> ConformalEscalationDecision:
        """Evaluate an `OCRResult` using exact conformal (`strict <`) semantics.

        Ovis results lacking page-level `logprob_confidence` (e.g., `region_routing` or
        `hybrid_native` spliced pages) fail closed (escalate) by design to preserve risk control.
        """
        if require_ovis_backend and not _is_ovis_result(ocr_result):
            return self._make_decision(
                should_escalate=False,
                reason="non_ovis_backend",
                evaluated=False,
            )

        meta = getattr(ocr_result, "metadata", None) or {}
        conf = meta.get("logprob_confidence") if isinstance(meta, Mapping) else None
        raw_mwm = conf.get("min_window_margin") if isinstance(conf, Mapping) else None
        parsed_mwm: float | None = None
        if raw_mwm is not None and not _is_bool_like(raw_mwm):
            try:
                cand_mwm = float(raw_mwm)
                if math.isfinite(cand_mwm):
                    parsed_mwm = cand_mwm
            except (TypeError, ValueError):
                parsed_mwm = None

        method_tag = f"conformal_{self.calibration.method}"
        delta_str = f"{self.delta:g}" if self.delta is not None else "none"
        if self.escalate_all:
            if self.calibration.method == "split_crc":
                esc_all_reason = (
                    f"conformal_split_crc_escalate_all("
                    f"alpha={self.alpha:g},n_cal={self.n_cal},feasible={self.feasible})"
                )
            else:
                esc_all_reason = (
                    f"{method_tag}_escalate_all("
                    f"alpha={self.alpha:g},delta={delta_str},n_cal={self.n_cal},"
                    f"min_n_required={self.min_n_required},feasible={self.feasible})"
                )
            return self._make_decision(
                should_escalate=True,
                reason=esc_all_reason,
                evaluated=True,
                min_window_margin=parsed_mwm,
            )

        finish_reason = str(getattr(ocr_result, "finish_reason", "") or "").strip().lower()
        if escalate_on_truncation and finish_reason in ("length", "loop"):
            return self._make_decision(
                should_escalate=True,
                reason=f"finish_reason={finish_reason}",
                evaluated=True,
                min_window_margin=parsed_mwm,
            )

        if not isinstance(conf, Mapping):
            return self._make_decision(
                should_escalate=True,
                reason="conformal_missing_confidence_metadata",
                evaluated=True,
            )

        if "n_tokens" in conf:
            raw_nt = conf.get("n_tokens")
            if _is_bool_like(raw_nt):
                return self._make_decision(
                    should_escalate=True,
                    reason="conformal_invalid_n_tokens",
                    evaluated=True,
                )
            if isinstance(raw_nt, int):
                nt_val = raw_nt
            elif isinstance(raw_nt, float) and math.isfinite(raw_nt) and raw_nt.is_integer():
                nt_val = int(raw_nt)
            else:
                return self._make_decision(
                    should_escalate=True,
                    reason="conformal_invalid_n_tokens",
                    evaluated=True,
                )
            if nt_val < 0:
                return self._make_decision(
                    should_escalate=True,
                    reason="conformal_invalid_n_tokens",
                    evaluated=True,
                )
            if nt_val == 0:
                if self.pac_valid and raw_mwm is not None:
                    if _is_bool_like(raw_mwm):
                        return self._make_decision(
                            should_escalate=True,
                            reason="conformal_invalid_min_window_margin",
                            evaluated=True,
                        )
                    try:
                        mwm_nt0 = float(raw_mwm)
                    except (TypeError, ValueError):
                        return self._make_decision(
                            should_escalate=True,
                            reason="conformal_invalid_min_window_margin",
                            evaluated=True,
                        )
                    if not math.isfinite(mwm_nt0):
                        return self._make_decision(
                            should_escalate=True,
                            reason="conformal_non_finite_min_window_margin",
                            evaluated=True,
                        )
                return self._make_decision(
                    should_escalate=False,
                    reason="empty_confidence_metadata",
                    evaluated=True,
                )

        if raw_mwm is None or _is_bool_like(raw_mwm):
            return self._make_decision(
                should_escalate=True,
                reason="conformal_missing_min_window_margin",
                evaluated=True,
            )

        try:
            mwm_f = float(raw_mwm)
        except (TypeError, ValueError):
            return self._make_decision(
                should_escalate=True,
                reason="conformal_invalid_min_window_margin",
                evaluated=True,
            )

        if math.isnan(mwm_f):
            return self._make_decision(
                should_escalate=True,
                reason="conformal_nan_min_window_margin",
                evaluated=True,
            )

        if self.pac_valid and not math.isfinite(mwm_f):
            return self._make_decision(
                should_escalate=True,
                reason="conformal_non_finite_min_window_margin",
                evaluated=True,
            )

        escalate = not self.calibration.accepts(-mwm_f)
        if escalate:
            cutoff = self.finite_min_window_margin_cutoff
            params = (
                f"alpha={self.alpha:g}"
                if self.calibration.method == "split_crc"
                else f"alpha={self.alpha:g},delta={delta_str}"
            )
            if cutoff is not None and math.isfinite(mwm_f):
                reason = f"{method_tag}({params}):min_window_margin={mwm_f:.6f}<={cutoff:.6f}"
            else:
                reason = f"{method_tag}({params}):non_finite_margin"
            return self._make_decision(
                should_escalate=True,
                reason=reason,
                evaluated=True,
                min_window_margin=parsed_mwm,
            )

        acc_params = (
            f"alpha={self.alpha:g}"
            if self.calibration.method == "split_crc"
            else f"alpha={self.alpha:g},delta={delta_str}"
        )
        return self._make_decision(
            should_escalate=False,
            reason=f"{method_tag}_accepted({acc_params})",
            evaluated=True,
            min_window_margin=parsed_mwm,
        )

    def summary_dict(self) -> dict[str, Any]:
        """Return strict RFC 8259 JSON-serializable audit summary of this calibrated rule."""
        emp_cond = self.empirical_conditional_risk
        risk_bnd = (
            (0.0 if float(self.calibration.cal_risk_bound) == 0.0 else float(self.calibration.cal_risk_bound))
            if self.calibration.cal_risk_bound is not None
            else None
        )
        return {
            "schema_version": CONFORMAL_CALIBRATION_SCHEMA_VERSION,
            "method": self.calibration.method,
            "guarantee_type": str(self.guarantee_type),
            "risk_semantics": self.risk_semantics,
            "pac_valid": self.pac_valid,
            "strict_lt": True,
            "model": self.model,
            "score_name": self.score_name,
            "loss_name": self.loss_name,
            "window_size": int(self.window_size),
            "calibration_split": self.calibration_split,
            "calibration_source": self.calibration_source,
            "calibration_sha256": self.calibration_sha256,
            "alpha": self.alpha,
            "delta": self.delta,
            "grid_size": int(self.grid_size) if self.grid_size is not None else None,
            "bound_b": self.bound_b,
            "n_cal": self.n_cal,
            "feasible": self.feasible,
            "min_n_required": self.min_n_required,
            "threshold_kind": self.threshold_kind,
            "threshold": self.threshold,
            "min_window_margin_cutoff": self.finite_min_window_margin_cutoff,
            "escalate_all": self.escalate_all,
            "escalate_none": self.escalate_none,
            "cal_n_accepted": int(self.calibration.cal_n_accepted),
            "cal_coverage": float(self.calibration.cal_coverage),
            "cal_empirical_selective_risk": emp_cond,
            "empirical_conditional_risk": emp_cond,
            "cal_risk_bound": risk_bnd,
            "warnings": [dict(w) for w in self.warnings],
        }


def build_conformal_rcps_candidate_thresholds(
    cal_scores: Sequence[float],
    *,
    grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
) -> tuple[tuple[Literal["pos_inf", "finite"], float | None], ...]:
    """Build a deterministic order-statistic `G`-grid in `S = -min_window_margin` space (zero label peeking).

    Selects `("pos_inf", None)` plus up to `grid_size - 1` deterministic rank order statistics
    `S_{(r_j)}` at indices `(j * n) // grid_size` depending strictly on `(n, grid_size)` — never on
    calibration losses or `(alpha, delta)`. Under strict `<` acceptance, each `S_{(r_j)}` is excluded
    from `{i : S_i < S_{(r_j)}}`, so conditioned on `(S_{(r_j)}, |{i : S_i < S_{(r_j)}}| = k)`,
    accepted losses are exact i.i.d. draws from `P(L | S < S_{(r_j)})`.
    """
    g = validate_conformal_grid_size(grid_size)
    scores = _coerce_finite_float_tuple(cal_scores, name="cal_scores")
    n = len(scores)
    sorted_s = sorted(scores)
    out: list[tuple[Literal["pos_inf", "finite"], float | None]] = [("pos_inf", None)]
    if g > 1 and n > 1:
        if g >= n:
            rank_idxs = list(range(n - 1, 0, -1))
        else:
            rank_idxs = sorted(
                {(j * n) // g for j in range(1, g) if 1 <= (j * n) // g < n},
                reverse=True,
            )
        for idx in rank_idxs:
            val = float(sorted_s[idx])
            out.append(("finite", 0.0 if val == 0.0 else val))
    return tuple(out)


def _exact_min_n_pac_rcps_from_log_inv_dp(alpha: float, bound_b: float, log_inv_dp: float) -> int:
    if alpha >= bound_b:
        return 1
    p0 = alpha / bound_b
    use_exact = (not math.isfinite(p0)) or p0 < 1e-15
    ratio = math.inf
    if not use_exact:
        denom = -math.log1p(-p0)
        ratio = log_inv_dp / denom if denom > 0.0 else math.inf
        use_exact = (not math.isfinite(ratio)) or ratio >= float(1 << 53)
    if use_exact:
        frac = Fraction(str(log_inv_dp)) * Fraction(str(bound_b)) / Fraction(str(alpha))
        q, rem = divmod(frac.numerator, frac.denominator)
        return max(1, int(q + (1 if rem else 0)))
    return max(1, int(math.ceil(ratio)))


def _validate_optional_is_binary(is_binary: bool | None) -> bool | None:
    if is_binary is None:
        return None
    if not _is_bool_like(is_binary):
        raise ValueError(f"is_binary must be None or bool, got {is_binary!r}.")
    return bool(is_binary)


def _resolve_is_binary_losses(losses: Sequence[float], bound_b: float, is_binary: bool | None) -> bool:
    if is_binary is False:
        return False
    tol = 1e-12 * bound_b
    uniq_l = set(losses)
    if len(uniq_l) <= 2 and all((lv <= tol) or (abs(lv - bound_b) <= tol) for lv in uniq_l):
        return True
    if is_binary is True:
        raise ValueError(f"is_binary=True requires all losses in {{0, {bound_b}}}.")
    return False


def _make_subnormal_underflow_rcps_cal(
    *,
    cls_cal: type[SelectiveRiskCalibration],
    ds: ConformalCalibrationDataset,
    alpha: float,
    delta: float,
    k_unique: int,
    k_bonf: int,
    is_binary: bool | None,
) -> SelectiveRiskCalibration:
    log_inv_dp = -math.log(delta) + math.log(k_bonf)
    min_n_sub = _exact_min_n_pac_rcps_from_log_inv_dp(alpha, ds.bound_b, log_inv_dp)
    is_bin = _resolve_is_binary_losses(ds.losses, ds.bound_b, is_binary)
    return cls_cal(
        method="scrc_pac_rcps",
        guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
        threshold_kind="neg_inf",
        threshold=None,
        feasible=False,
        min_n_required=min_n_sub,
        coverage_gate_passed=False,
        alpha=alpha,
        delta=delta,
        xi=0.0,
        bound_b=ds.bound_b,
        n_cal=ds.n_cal,
        cal_n_accepted=0,
        cal_coverage=0.0,
        cal_empirical_selective_risk=None,
        cal_risk_bound=None,
        ucb_bound="clopper_pearson" if is_bin else "hoeffding_kl",
        details={
            "n_grid": k_unique,
            "n_grid_requested": k_bonf,
            "delta_per_grid": 0.0,
            "is_binary": is_bin,
            "min_accepted_required": min_n_sub,
            "subnormal_delta_underflow": True,
        },
    )


def _build_conformal_warnings(
    cal: SelectiveRiskCalibration,
    *,
    guarantee_type: ConformalGuaranteeType,
) -> tuple[dict[str, Any], ...]:
    items: list[dict[str, Any]] = []
    if cal.details.get("subnormal_delta_underflow"):
        n_grid_req = int(cal.details.get("n_grid_requested") or cal.details.get("n_grid") or 0)
        delta_str = f"{cal.delta:g}" if cal.delta is not None else "none"
        items.append(
            {
                "code": "subnormal_delta_underflow",
                "severity": "warning",
                "guarantee_type": str(guarantee_type),
                "n_cal": int(cal.n_cal),
                "min_n_required": int(cal.min_n_required) if cal.min_n_required is not None else None,
                "alpha": float(cal.alpha),
                "delta": float(cal.delta) if cal.delta is not None else None,
                "grid_size": n_grid_req,
                "message": (
                    f"{guarantee_type} underflowed IEEE-754 float64 when dividing delta={delta_str} "
                    f"across {n_grid_req} grid slots; failing closed (escalating all pages)."
                ),
            }
        )
    elif not cal.feasible:
        delta_part = f", delta={cal.delta:g}" if cal.delta is not None else ""
        items.append(
            {
                "code": "insufficient_calibration_samples",
                "severity": "warning",
                "guarantee_type": str(guarantee_type),
                "n_cal": int(cal.n_cal),
                "min_n_required": int(cal.min_n_required) if cal.min_n_required is not None else None,
                "alpha": float(cal.alpha),
                "delta": float(cal.delta) if cal.delta is not None else None,
                "message": (
                    f"{guarantee_type} requires at least min_n_required={cal.min_n_required} calibration pages "
                    f"for alpha={cal.alpha:g}{delta_part}, but only n_cal={cal.n_cal} were provided; "
                    f"failing closed (escalating all pages)."
                ),
            }
        )
    elif guarantee_type in ("pac_conditional_rcps", "pac_conditional_dkw") and cal.abstained:
        conf_pct = 1.0 - float(cal.delta) if cal.delta is not None else 0.0
        items.append(
            {
                "code": "pac_no_certified_threshold",
                "severity": "warning",
                "guarantee_type": str(guarantee_type),
                "n_cal": int(cal.n_cal),
                "min_n_required": int(cal.min_n_required) if cal.min_n_required is not None else None,
                "alpha": float(cal.alpha),
                "delta": float(cal.delta) if cal.delta is not None else None,
                "message": (
                    f"{guarantee_type} found no candidate threshold certifying P(bad | accepted) <= {cal.alpha:g} "
                    f"with probability >= {conf_pct:g} on n_cal={cal.n_cal} pages "
                    f"(zero-error floor min_n_required={cal.min_n_required}); "
                    f"failing closed (escalating all pages)."
                ),
            }
        )

    emp_cond = cal.cal_empirical_selective_risk
    if (
        guarantee_type == "marginal_split_crc"
        and emp_cond is not None
        and float(emp_cond) > float(cal.alpha) + 1e-12
    ):
        emp_f = float(emp_cond)
        items.append(
            {
                "code": "marginal_conditional_risk_exceeds_alpha",
                "severity": "warning",
                "guarantee_type": str(guarantee_type),
                "alpha": float(cal.alpha),
                "empirical_conditional_risk": emp_f,
                "excess_risk": float(emp_f - float(cal.alpha)),
                "n_cal": int(cal.n_cal),
                "cal_n_accepted": int(cal.cal_n_accepted),
                "message": (
                    f"marginal_split_crc bounds unconditional risk E[L * 1[accepted]] <= {cal.alpha:g}, "
                    f"NOT conditional risk P(bad | accepted): calibration empirical conditional error is "
                    f"{emp_f:.4f} > {cal.alpha:g} ({int(cal.cal_n_accepted)}/{int(cal.n_cal)} accepted). "
                    f"Use guarantee_type='pac_conditional_rcps' or 'pac_conditional_dkw' with sufficient "
                    f"calibration samples for a finite-sample conditional selective risk guarantee."
                ),
            }
        )
    return tuple(items)


def load_conformal_calibration(
    path: str | Path | None = None,
) -> tuple[ConformalCalibrationDataset, str]:
    """Load a custom conformal calibration JSON or return the built-in OvisOCR3-x4v Stage-0 table."""
    if path is None:
        return DEFAULT_OVISOCR3_X4V_CALIBRATION, DEFAULT_CONFORMAL_CALIBRATION_SOURCE
    src = Path(path).expanduser()
    return ConformalCalibrationDataset.load_json(src), str(src)


def calibrate_conformal_escalation(
    target_unescalated_risk: float,
    *,
    calibration: ConformalCalibrationDataset | None = None,
    calibration_path: str | Path | None = None,
    guarantee_type: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    delta: float = DEFAULT_CONFORMAL_DELTA,
    grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
    candidate_margins: Sequence[float] | None = None,
    is_binary: bool | None = None,
    warn: bool = True,
    _calibration_source: str | None = None,
) -> ConformalEscalationRule:
    """Calibrate an exact conformal escalation rule for `OvisOCR3` `min_window_margin`.

    Supports three finite-sample pure-stdlib modes on `S = -min_window_margin` for `target_unescalated_risk` in `(0, 1)`:
      - `marginal_split_crc` (default): `calibrate_split_crc` (`+B/(n+1)`, strict `<`).
      - `pac_conditional_rcps`: `calibrate_scrc_pac` over a fixed pre-specified
        (`candidate_margins`) or deterministic order-statistic `grid_size`-grid with exact
        Clopper-Pearson (binary) / Hoeffding-KL (bounded) UCB at Bonferroni level `delta / G`.
      - `pac_conditional_dkw`: `calibrate_scrc_pac_dkw` zero-Fit-split simultaneous
        Massart-DKW ratio UCB across all thresholds at level `delta`.

    Pass `is_binary=False` when continuous `[0, B]` losses can take exact `0` or `B` with
    non-negligible probability so PAC UCB bound selection never depends on `cal_losses`.
    """
    if calibration is not None and calibration_path is not None:
        raise ValueError("Pass at most one of 'calibration' or 'calibration_path', not both.")
    alpha = validate_target_unescalated_risk(target_unescalated_risk)
    gt = validate_conformal_guarantee_type(guarantee_type)
    d_val = validate_conformal_delta(delta)
    g_val = validate_conformal_grid_size(grid_size)
    is_bin_clean = _validate_optional_is_binary(is_binary)
    if candidate_margins is not None and gt != "pac_conditional_rcps":
        raise ValueError(
            f"candidate_margins is only valid when guarantee_type='pac_conditional_rcps', got {gt!r}."
        )

    if calibration is not None:
        ds = calibration
        source = _calibration_source or (
            DEFAULT_CONFORMAL_CALIBRATION_SOURCE
            if ds is DEFAULT_OVISOCR3_X4V_CALIBRATION
            else f"in_memory:{ds.calibration_split}"
        )
    else:
        ds, source = load_conformal_calibration(calibration_path)

    from fast_shared._selective_risk import (
        SelectiveRiskCalibration,
        calibrate_scrc_pac,
        calibrate_scrc_pac_dkw,
        calibrate_split_crc,
    )

    eff_grid_size: int | None = None
    eff_cands: tuple[tuple[Literal["pos_inf", "finite"], float | None], ...] | None = None

    if gt == "marginal_split_crc":
        if is_bin_clean is True:
            _resolve_is_binary_losses(ds.losses, ds.bound_b, True)
        cal = calibrate_split_crc(
            ds.cal_scores,
            ds.losses,
            alpha=alpha,
            bound_b=ds.bound_b,
        )
    elif gt == "pac_conditional_dkw":
        cal = calibrate_scrc_pac_dkw(
            ds.cal_scores,
            ds.losses,
            alpha=alpha,
            delta=d_val,
            bound_b=ds.bound_b,
            is_binary=is_bin_clean,
        )
    else:
        # `pac_conditional_rcps`
        if candidate_margins is not None:
            margins_clean = _coerce_finite_float_tuple(candidate_margins, name="candidate_margins")
            uniq_scores = sorted({0.0 if m == 0.0 else -m for m in margins_clean}, reverse=True)
            dedup_cands: tuple[tuple[Literal["pos_inf", "finite"], float | None], ...] = tuple(
                ("finite", s) for s in uniq_scores
            )
            k_bonf = len(dedup_cands)
        else:
            raw_cands = build_conformal_rcps_candidate_thresholds(ds.cal_scores, grid_size=g_val)
            uniq_finite = sorted(
                {v for knd, v in raw_cands if knd == "finite" and v is not None},
                reverse=True,
            )
            dedup_cands = (("pos_inf", None),) + tuple(("finite", v) for v in uniq_finite)
            # Always keep fixed pre-specified Bonferroni divisor `g_val` (zero tie-induced peeking
            # and consistent `min_n_required` even when `n_cal < grid_size` or ties collapse ranks).
            k_bonf = g_val

        k_unique = len(dedup_cands)
        eff_grid_size = k_bonf
        eff_cands = dedup_cands
        try:
            target_dp = d_val / float(k_bonf)
        except OverflowError:
            target_dp = 0.0

        if target_dp <= 0.0:
            cal = _make_subnormal_underflow_rcps_cal(
                cls_cal=SelectiveRiskCalibration,
                ds=ds,
                alpha=alpha,
                delta=d_val,
                k_unique=k_unique,
                k_bonf=k_bonf,
                is_binary=is_bin_clean,
            )
        elif k_unique == k_bonf:
            cal = calibrate_scrc_pac(
                ds.cal_scores,
                ds.losses,
                candidate_thresholds=dedup_cands,
                alpha=alpha,
                delta=d_val,
                bound_b=ds.bound_b,
                is_binary=is_bin_clean,
            )
        else:
            delta_adj = d_val * (float(k_unique) / float(k_bonf))
            while delta_adj > 0.0 and (delta_adj / float(k_unique)) > target_dp:
                delta_adj = math.nextafter(delta_adj, 0.0)
            if delta_adj <= 0.0 or (delta_adj / float(k_unique)) <= 0.0:
                cal = _make_subnormal_underflow_rcps_cal(
                    cls_cal=SelectiveRiskCalibration,
                    ds=ds,
                    alpha=alpha,
                    delta=d_val,
                    k_unique=k_unique,
                    k_bonf=k_bonf,
                    is_binary=is_bin_clean,
                )
            else:
                cal_raw = calibrate_scrc_pac(
                    ds.cal_scores,
                    ds.losses,
                    candidate_thresholds=dedup_cands,
                    alpha=alpha,
                    delta=delta_adj,
                    bound_b=ds.bound_b,
                    is_binary=is_bin_clean,
                )
                cal = replace(
                    cal_raw,
                    delta=d_val,
                    details={
                        **cal_raw.details,
                        "n_grid_requested": k_bonf,
                        "n_grid_unique": k_unique,
                        "tie_adjusted_bonferroni": True,
                    },
                )

    rule_warnings = _build_conformal_warnings(cal, guarantee_type=gt)
    if warn and rule_warnings:
        for w in rule_warnings:
            _logger.warning("%s: %s", w["code"], w["message"])
            warnings.warn(str(w["message"]), UserWarning, stacklevel=2)

    cal_sha256 = hashlib.sha256(ds.to_json(indent=None).encode("utf-8")).hexdigest()
    return ConformalEscalationRule(
        calibration=cal,
        model=ds.model,
        score_name=ds.score_name,
        loss_name=ds.loss_name,
        window_size=ds.window_size,
        calibration_split=ds.calibration_split,
        calibration_source=source,
        calibration_sha256=cal_sha256,
        guarantee_type=gt,
        grid_size=eff_grid_size,
        candidate_thresholds=eff_cands,
        warnings=rule_warnings,
    )


def build_conformal_threshold_table(
    alphas: Sequence[float] = DEFAULT_CONFORMAL_REFERENCE_ALPHAS,
    *,
    calibration: ConformalCalibrationDataset | None = None,
    calibration_path: str | Path | None = None,
    guarantee_type: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    delta: float = DEFAULT_CONFORMAL_DELTA,
    grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
    candidate_margins: Sequence[float] | None = None,
    is_binary: bool | None = None,
    warn: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build a JSON-serializable conformal threshold table across target risk levels `alphas`."""
    out: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        rule = calibrate_conformal_escalation(
            alpha,
            calibration=calibration,
            calibration_path=calibration_path,
            guarantee_type=guarantee_type,
            delta=delta,
            grid_size=grid_size,
            candidate_margins=candidate_margins,
            is_binary=is_binary,
            warn=warn,
        )
        out[str(rule.alpha)] = rule.summary_dict()
    return out


__all__ = [
    "CONFORMAL_CALIBRATION_SCHEMA_VERSION",
    "CONFORMAL_SCORE_NAME",
    "ConformalCalibrationDataset",
    "ConformalEscalationDecision",
    "ConformalEscalationRule",
    "ConformalGuaranteeType",
    "DEFAULT_CONFORMAL_CALIBRATION_SOURCE",
    "DEFAULT_CONFORMAL_DELTA",
    "DEFAULT_CONFORMAL_GRID_SIZE",
    "DEFAULT_CONFORMAL_GUARANTEE_TYPE",
    "DEFAULT_CONFORMAL_LOSS_NAME",
    "DEFAULT_CONFORMAL_MODEL",
    "DEFAULT_CONFORMAL_REFERENCE_ALPHAS",
    "DEFAULT_CONFORMAL_WINDOW_SIZE",
    "DEFAULT_OVISOCR3_X4V_CALIBRATION",
    "VALID_CONFORMAL_GUARANTEE_TYPES",
    "build_conformal_rcps_candidate_thresholds",
    "build_conformal_threshold_table",
    "calibrate_conformal_escalation",
    "load_conformal_calibration",
    "validate_conformal_delta",
    "validate_conformal_grid_size",
    "validate_conformal_guarantee_type",
    "validate_target_unescalated_risk",
]
