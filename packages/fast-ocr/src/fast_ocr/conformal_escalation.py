"""Zero-cost Split-Conformal Risk Control (`Split-CRC`) calibration for `OvisOCR3` escalation (`fs-m03c`).

Reuses `fast_shared.croq.calibrate_split_crc` (Theorem 2 finite-sample exact Split-CRC with
mandatory `+B/(n+1)` correction and left-continuous strict `<` acceptance) on the zero-overhead
`LogprobConfidence.min_window_margin` (`w=16`) signal produced during normal OvisOCR3 decoding.

Sign & tie convention (exact IEEE-754 float64, zero rounding):
  - Risk score `S = -min_window_margin` (higher `S` <=> lower local token margin <=> higher risk).
  - Split-CRC accepts (does NOT escalate) iff `S < hat_lam` (strict `<`), equivalently:
      `min_window_margin > -hat_lam`.
  - Split-CRC escalates iff `not cal.accepts(-min_window_margin)`, equivalently:
      `S >= hat_lam`  <=>  `min_window_margin <= -hat_lam`.
  - Exact ties at `min_window_margin == -hat_lam` (`S == hat_lam`) MUST escalate so the
    finite-sample risk bound `E[L_{n+1} * 1[not escalated]] <= alpha` holds under tied scores.
  - Whenever `alpha < B / (n_cal + 1)` (infeasible sample size) or no non-empty acceptance
    prefix meets the budget (`threshold_kind == "neg_inf"`), the rule fails closed and
    escalates every OvisOCR3 page.
  - Ovis results without page-level `logprob_confidence` (including `region_routing` /
    `hybrid_native` spliced pages) fail closed (escalate) by design so unmeasured Ovis
    pages never silently violate the conformal risk bound.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from fast_shared.croq import SelectiveRiskCalibration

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


def validate_target_unescalated_risk(alpha: float) -> float:
    """Validate `target_unescalated_risk` (`alpha`) as a non-bool finite float strictly in `(0, 1)`."""
    if isinstance(alpha, bool):
        raise ValueError(f"target_unescalated_risk cannot be bool, got {alpha!r}.")
    try:
        af = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"target_unescalated_risk must be a float in (0, 1), got {alpha!r}.") from exc
    if not math.isfinite(af) or not (0.0 < af < 1.0):
        raise ValueError(f"target_unescalated_risk must lie strictly in (0, 1), got {alpha!r}.")
    return af


def _coerce_finite_float_tuple(values: Sequence[Any], *, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of finite numbers, got {type(values).__name__}.")
    raw = list(values)
    if not raw:
        raise ValueError(f"{name} must be non-empty.")
    out: list[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool):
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
    if isinstance(value, bool) or not isinstance(value, int):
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
        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int) or self.window_size < 1:
            raise ValueError(f"window_size must be a positive int, got {self.window_size!r}.")
        if isinstance(self.bound_b, bool) or not math.isfinite(float(self.bound_b)) or float(self.bound_b) <= 0.0:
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
    ) -> ConformalEscalationRule:
        """Calibrate an exact Split-CRC escalation rule for `target_unescalated_risk` in `(0, 1)`."""
        return calibrate_conformal_escalation(
            target_unescalated_risk,
            calibration=self,
            _calibration_source=calibration_source,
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
        if isinstance(bound_raw, bool) or not isinstance(bound_raw, (int, float)):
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
    """Per-page Split-CRC escalation decision with RFC 8259 JSON-safe audit fields."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "split_crc",
            "strict_lt": True,
            "should_escalate": bool(self.should_escalate),
            "reason": str(self.reason),
            "evaluated": bool(self.evaluated),
            "alpha": float(self.alpha),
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
    """Calibrated Split-CRC escalation rule wrapping `fast_shared.croq.SelectiveRiskCalibration`."""

    calibration: SelectiveRiskCalibration
    model: str
    score_name: Literal["neg_min_window_margin"]
    loss_name: str
    window_size: int
    calibration_split: str
    calibration_source: str
    calibration_sha256: str = ""

    @property
    def alpha(self) -> float:
        return float(self.calibration.alpha)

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
        """Exact Split-CRC threshold `hat_lam` in `S = -min_window_margin` space (or `None` for +-inf)."""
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
        """True iff Split-CRC abstains on every page (`threshold_kind == 'neg_inf'`, fail-closed escalate all)."""
        return bool(self.calibration.abstained)

    @property
    def escalate_none(self) -> bool:
        """True iff Split-CRC accepts every finite score (`threshold_kind == 'pos_inf'`)."""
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
        `-min_window_margin >= hat_lam`, the exact complement of strict `<` Split-CRC acceptance).
        """
        if self.calibration.threshold_kind == "neg_inf":
            return float("inf")
        if self.calibration.threshold_kind == "pos_inf":
            return float("-inf")
        assert self.calibration.threshold is not None
        val = -float(self.calibration.threshold)
        return 0.0 if val == 0.0 else val

    def should_escalate_margin(self, min_window_margin: float | None) -> bool:
        """Exact Split-CRC decision on `min_window_margin` (fail-closed on `None`, `NaN`, or `neg_inf`).

        Preserves exact IEEE-754 tie semantics:
          - Accept iff `-min_window_margin < hat_lam` (strict `<`).
          - Escalate iff `-min_window_margin >= hat_lam` (so exact ties `mwm == -hat_lam` escalate).
        """
        if isinstance(min_window_margin, bool):
            raise ValueError(f"min_window_margin cannot be bool, got {min_window_margin!r}.")
        if self.escalate_all:
            return True
        if min_window_margin is None:
            return True
        mf = float(min_window_margin)
        if math.isnan(mf):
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
        )

    def evaluate_result(
        self,
        ocr_result: Any,
        *,
        escalate_on_truncation: bool = True,
        require_ovis_backend: bool = True,
    ) -> ConformalEscalationDecision:
        """Evaluate an `OCRResult` using exact Split-CRC (`+B/(n+1)`, strict `<`) semantics.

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
        if raw_mwm is not None and not isinstance(raw_mwm, bool):
            try:
                cand_mwm = float(raw_mwm)
                if math.isfinite(cand_mwm):
                    parsed_mwm = cand_mwm
            except (TypeError, ValueError):
                parsed_mwm = None

        if self.escalate_all:
            return self._make_decision(
                should_escalate=True,
                reason=(
                    f"conformal_split_crc_escalate_all("
                    f"alpha={self.alpha:g},n_cal={self.n_cal},feasible={self.feasible})"
                ),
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
            if isinstance(raw_nt, bool):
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
            if nt_val <= 0:
                return self._make_decision(
                    should_escalate=False,
                    reason="empty_confidence_metadata",
                    evaluated=True,
                )

        if raw_mwm is None or isinstance(raw_mwm, bool):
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

        escalate = not self.calibration.accepts(-mwm_f)
        if escalate:
            cutoff = self.finite_min_window_margin_cutoff
            if cutoff is not None and math.isfinite(mwm_f):
                reason = (
                    f"conformal_split_crc(alpha={self.alpha:g}):"
                    f"min_window_margin={mwm_f:.6f}<={cutoff:.6f}"
                )
            else:
                reason = f"conformal_split_crc(alpha={self.alpha:g}):non_finite_margin"
            return self._make_decision(
                should_escalate=True,
                reason=reason,
                evaluated=True,
                min_window_margin=parsed_mwm,
            )

        return self._make_decision(
            should_escalate=False,
            reason=f"conformal_split_crc_accepted(alpha={self.alpha:g})",
            evaluated=True,
            min_window_margin=parsed_mwm,
        )

    def summary_dict(self) -> dict[str, Any]:
        """Return strict RFC 8259 JSON-serializable audit summary of this calibrated rule."""
        return {
            "schema_version": CONFORMAL_CALIBRATION_SCHEMA_VERSION,
            "method": self.calibration.method,
            "guarantee_type": self.calibration.guarantee_type,
            "strict_lt": True,
            "model": self.model,
            "score_name": self.score_name,
            "loss_name": self.loss_name,
            "window_size": int(self.window_size),
            "calibration_split": self.calibration_split,
            "calibration_source": self.calibration_source,
            "calibration_sha256": self.calibration_sha256,
            "alpha": self.alpha,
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
            "cal_empirical_selective_risk": (
                float(self.calibration.cal_empirical_selective_risk)
                if self.calibration.cal_empirical_selective_risk is not None
                else None
            ),
            "cal_risk_bound": (
                float(self.calibration.cal_risk_bound)
                if self.calibration.cal_risk_bound is not None
                else None
            ),
        }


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
    _calibration_source: str | None = None,
) -> ConformalEscalationRule:
    """Calibrate an exact Split-CRC rule for `OvisOCR3` `min_window_margin` escalation.

    Uses `fast_shared.croq.calibrate_split_crc` with `+B/(n+1)` and strict `<` acceptance on
    `S = -min_window_margin` for any `target_unescalated_risk` strictly in `(0, 1)`.
    """
    if calibration is not None and calibration_path is not None:
        raise ValueError("Pass at most one of 'calibration' or 'calibration_path', not both.")
    alpha = validate_target_unescalated_risk(target_unescalated_risk)
    if calibration is not None:
        ds = calibration
        source = _calibration_source or (
            DEFAULT_CONFORMAL_CALIBRATION_SOURCE
            if ds is DEFAULT_OVISOCR3_X4V_CALIBRATION
            else f"in_memory:{ds.calibration_split}"
        )
    else:
        ds, source = load_conformal_calibration(calibration_path)

    from fast_shared.croq import calibrate_split_crc

    cal = calibrate_split_crc(
        ds.cal_scores,
        ds.losses,
        alpha=alpha,
        bound_b=ds.bound_b,
    )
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
    )


def build_conformal_threshold_table(
    alphas: Sequence[float] = DEFAULT_CONFORMAL_REFERENCE_ALPHAS,
    *,
    calibration: ConformalCalibrationDataset | None = None,
    calibration_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a JSON-serializable Split-CRC threshold table across target risk levels `alphas`."""
    out: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        rule = calibrate_conformal_escalation(
            alpha,
            calibration=calibration,
            calibration_path=calibration_path,
        )
        out[str(rule.alpha)] = rule.summary_dict()
    return out


__all__ = [
    "CONFORMAL_CALIBRATION_SCHEMA_VERSION",
    "CONFORMAL_SCORE_NAME",
    "ConformalCalibrationDataset",
    "ConformalEscalationDecision",
    "ConformalEscalationRule",
    "DEFAULT_CONFORMAL_CALIBRATION_SOURCE",
    "DEFAULT_CONFORMAL_LOSS_NAME",
    "DEFAULT_CONFORMAL_MODEL",
    "DEFAULT_CONFORMAL_REFERENCE_ALPHAS",
    "DEFAULT_CONFORMAL_WINDOW_SIZE",
    "DEFAULT_OVISOCR3_X4V_CALIBRATION",
    "build_conformal_threshold_table",
    "calibrate_conformal_escalation",
    "load_conformal_calibration",
    "validate_target_unescalated_risk",
]
