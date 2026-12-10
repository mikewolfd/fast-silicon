"""Domain-generic Conformal Risk-Controlling Per-Document Grammar Lock Router (`CROQ`).

Provides distribution-free split-conformal prediction sets (`aps_det`, `lac`, `raps_det`)
that narrow per-document JSON Schema enum fields to calibrated `singleton` or `compact_set`
(`<= max_lock_k`) grammars when confidence warrants, falling back cleanly to the open schema
whenever the conformal set is wider than `max_lock_k` (or empty under `lac`).
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

ScoreMode = Literal["aps_det", "lac", "raps_det"]
LockType = Literal["singleton", "compact_set", "open"]
OnlineControlMode = Literal["conformal_pid", "dtaci", "vanilla_aci", "weighted_crc"]
BatchGroupMode = Literal["batch_gcp", "batch_mvp"]
GroupConformalMode = Literal["none", "batch_gcp", "batch_mvp"]
VALID_SCORE_MODES: tuple[ScoreMode, ...] = ("aps_det", "lac", "raps_det")
VALID_ONLINE_CONTROL_MODES: tuple[OnlineControlMode, ...] = (
    "conformal_pid",
    "dtaci",
    "vanilla_aci",
    "weighted_crc",
)
VALID_GROUP_CONFORMAL_MODES: tuple[GroupConformalMode, ...] = ("none", "batch_gcp", "batch_mvp")
_LAC_MIN_PROB: float = 1e-6
_LAC_MAX_SMOOTH: float = -math.log(_LAC_MIN_PROB)


def split_conformal_quantile(scores: Sequence[float] | Any, alpha: float = 0.05) -> float:
    """Return exact finite-sample split-conformal quantile `ceil((n + 1)(1 - alpha))`-th order statistic.

    Uses exact `Decimal` arithmetic so binary floating-point rounding never under-selects the rank.
    Returns `+inf` when `ceil((n + 1)(1 - alpha)) > n` to preserve finite-sample coverage `>= 1 - alpha`.
    """
    if hasattr(scores, "ravel"):
        flat = [float(x) for x in scores.ravel().tolist()]
    else:
        flat = [float(x) for x in scores]
    n = len(flat)
    if n == 0:
        raise ValueError("Calibration score sequence must be non-empty.")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    if any(not math.isfinite(x) for x in flat):
        raise ValueError("Calibration scores must all be finite.")

    target = Decimal(n + 1) * (Decimal("1") - Decimal(str(alpha)))
    rank = int(math.ceil(target))
    if rank <= 0:
        return float("-inf")
    if rank > n:
        return float("inf")
    flat.sort()
    return float(flat[rank - 1])


def _normalize_prob_row(row: Sequence[float] | Any, n_classes: int | None = None) -> list[float]:
    vals = [float(x) for x in (row.tolist() if hasattr(row, "tolist") else row)]
    k = n_classes if n_classes is not None else len(vals)
    if len(vals) != k:
        raise ValueError(f"Expected probability vector of length {k}, got {len(vals)}.")
    if k == 0:
        raise ValueError("Probability vector must be non-empty.")
    clean = [v if (math.isfinite(v) and v > 0.0) else 0.0 for v in vals]
    s = sum(clean)
    if s > 0.0:
        return [v / s for v in clean]
    return [1.0 / k] * k


def _row_nonconformity_scores(
    probs_row: list[float],
    *,
    score_mode: ScoreMode = "aps_det",
    k_reg: int = 4,
    lam: float = 0.05,
) -> tuple[list[float], list[int]]:
    """Return `(scores_by_class_idx, order_desc_indices)` for one normalized probability vector."""
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode={score_mode!r}; choose from {VALID_SCORE_MODES}")
    n_c = len(probs_row)
    order = sorted(range(n_c), key=lambda idx: (-probs_row[idx], idx))
    scores = [0.0] * n_c
    cprev = 0.0
    for rank_0, cls_idx in enumerate(order):
        p = probs_row[cls_idx]
        if score_mode == "lac":
            s_val = 1.0 - p
        elif score_mode == "aps_det":
            s_val = cprev
        else:
            s_val = cprev + float(lam) * max(0.0, float(rank_0 + 1 - int(k_reg)))
        scores[cls_idx] = s_val
        cprev += p
    return scores, order


def compute_nonconformity_scores(
    probs: Sequence[Sequence[float]] | Any,
    *,
    score_mode: ScoreMode = "aps_det",
    k_reg: int = 4,
    lam: float = 0.05,
) -> np.ndarray:
    """Compute per-class nonconformity score matrix `(N, K)` for `probs`."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty probability matrix, got shape {arr.shape!r}.")
    out = np.empty_like(arr, dtype=np.float64)
    n_c = int(arr.shape[1])
    for i in range(int(arr.shape[0])):
        norm_r = _normalize_prob_row(arr[i], n_c)
        row_s, _ = _row_nonconformity_scores(norm_r, score_mode=score_mode, k_reg=k_reg, lam=lam)
        out[i] = row_s
    return out


def build_enum_locked_schema(
    base_schema: Mapping[str, Any] | str,
    field_name: str,
    allowed_values: Sequence[str],
) -> dict[str, Any] | None:
    """Return a deep-copied JSON Schema restricting `field_name` (or dotted path) to `allowed_values`."""
    deduped = list(dict.fromkeys(str(v) for v in allowed_values if str(v)))
    if not deduped:
        return None

    schema_obj: dict[str, Any] = (
        json.loads(base_schema) if isinstance(base_schema, str) else copy.deepcopy(dict(base_schema))
    )
    parts = [p for p in str(field_name).split(".") if p]
    if not parts:
        raise ValueError("`field_name` must be a non-empty property name.")

    cursor: dict[str, Any] = schema_obj
    for depth, part in enumerate(parts):
        props = cursor.get("properties")
        if not isinstance(props, dict) or part not in props or not isinstance(props[part], dict):
            raise KeyError(f"Schema property {'.'.join(parts[: depth + 1])!r} not found in base_schema.")
        cursor = props[part]

    existing_enum = cursor.get("enum")
    if isinstance(existing_enum, list):
        valid_set = {str(x) for x in existing_enum}
        unknown = [v for v in deduped if v not in valid_set]
        if unknown:
            raise ValueError(f"Allowed values {unknown!r} are not members of schema enum for {field_name!r}.")
    cursor["enum"] = deduped
    return schema_obj


@dataclass(frozen=True)
class CroqDecision:
    """Per-document conformal grammar routing decision."""

    allowed_set: tuple[str, ...]
    set_size: int
    lock_type: LockType
    lock_spec: str | None
    top1_label: str
    top1_prob: float
    set_prob_mass: float
    q_hat: float

    @property
    def conformal_set(self) -> list[str]:
        return list(self.allowed_set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_set": list(self.allowed_set),
            "set_size": self.set_size,
            "lock_type": self.lock_type,
            "lock_spec": self.lock_spec,
            "top1_label": self.top1_label,
            "top1_prob": self.top1_prob,
            "set_prob_mass": self.set_prob_mass,
            "q_hat": self.q_hat,
        }


class ConformalGrammarRouter:
    """Distribution-free conformal risk-controlling grammar router (`CROQ`)."""

    def __init__(
        self,
        labels: Sequence[str],
        *,
        field_name: str = "category",
        alpha: float = 0.05,
        score_mode: ScoreMode = "aps_det",
        max_lock_k: int = 4,
        k_reg: int = 4,
        lam: float = 0.05,
        allow_empty: bool = True,
        q_hat: float | None = None,
        n_cal: int = 0,
        cal_summary: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
        if score_mode not in VALID_SCORE_MODES:
            raise ValueError(f"Unsupported score_mode={score_mode!r}; choose from {VALID_SCORE_MODES}")
        if isinstance(max_lock_k, bool) or int(max_lock_k) < 1:
            raise ValueError(f"max_lock_k must be >= 1, got {max_lock_k!r}.")
        clean_labels = tuple(dict.fromkeys(str(lbl) for lbl in labels if str(lbl)))
        if not clean_labels:
            raise ValueError("`labels` must contain at least one non-empty label.")

        self.labels: tuple[str, ...] = clean_labels
        self.field_name: str = str(field_name)
        self.alpha: float = float(alpha)
        self.score_mode: ScoreMode = score_mode
        self.max_lock_k: int = int(max_lock_k)
        self.k_reg: int = int(k_reg)
        self.lam: float = float(lam)
        self.allow_empty: bool = bool(allow_empty)
        self._label_to_idx: dict[str, int] = {lbl: idx for idx, lbl in enumerate(self.labels)}
        self.q_hat: float | None = float(q_hat) if q_hat is not None else None
        self.n_cal: int = int(n_cal)
        self.cal_summary: dict[str, Any] = dict(cal_summary or {})

    def _resolve_label_indices(self, labels: Sequence[int | str]) -> list[int]:
        out: list[int] = []
        n_c = len(self.labels)
        for y in labels:
            if isinstance(y, str):
                if y not in self._label_to_idx:
                    raise KeyError(f"Unknown calibration label {y!r}")
                out.append(self._label_to_idx[y])
            else:
                if isinstance(y, bool):
                    raise TypeError(f"Boolean is not a valid class label: {y!r}")
                yi = int(y)
                if not (0 <= yi < n_c):
                    raise IndexError(f"Calibration label index {yi} out of bounds [0, {n_c}).")
                out.append(yi)
        return out

    def fit(
        self,
        cal_probs: Sequence[Sequence[float]] | Any,
        cal_labels: Sequence[int | str],
    ) -> "ConformalGrammarRouter":
        """Calibrate split-conformal threshold `q_hat` on held-out `(cal_probs, cal_labels)`."""
        rows = cal_probs.tolist() if hasattr(cal_probs, "tolist") else list(cal_probs)
        y_idx = self._resolve_label_indices(cal_labels)
        if len(rows) != len(y_idx):
            raise ValueError(f"cal_probs row count ({len(rows)}) != cal_labels count ({len(y_idx)}).")
        if not rows:
            raise ValueError("Calibration dataset cannot be empty.")

        cal_scores: list[float] = []
        for row, yi in zip(rows, y_idx):
            norm_r = _normalize_prob_row(row, len(self.labels))
            row_s, _ = _row_nonconformity_scores(
                norm_r,
                score_mode=self.score_mode,
                k_reg=self.k_reg,
                lam=self.lam,
            )
            cal_scores.append(row_s[yi])

        self.q_hat = split_conformal_quantile(cal_scores, alpha=self.alpha)
        self.n_cal = len(rows)
        self.cal_summary = self.evaluate(rows, y_idx)
        return self

    def predict_allowed_set(
        self,
        probs_1d: Sequence[float] | Any,
        *,
        q_hat_override: float | None = None,
    ) -> list[str]:
        """Predict ordered conformal label set `C(x)` (descending probability) for one input."""
        if q_hat_override is None:
            if self.q_hat is None:
                raise RuntimeError("ConformalGrammarRouter must be fit or loaded with `q_hat` before prediction.")
            eff_q = self.q_hat
        else:
            if isinstance(q_hat_override, bool) or math.isnan(float(q_hat_override)):
                raise ValueError(f"q_hat_override must be a non-NaN float or None, got {q_hat_override!r}.")
            eff_q = float(q_hat_override)
        norm_r = _normalize_prob_row(probs_1d, len(self.labels))
        row_s, order = _row_nonconformity_scores(
            norm_r,
            score_mode=self.score_mode,
            k_reg=self.k_reg,
            lam=self.lam,
        )
        allowed = [self.labels[idx] for idx in order if row_s[idx] <= eff_q + 1e-12]
        if not allowed and not self.allow_empty:
            allowed = [self.labels[order[0]]]
        return allowed

    def predict_allowed_sets(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        *,
        q_hat_overrides: Sequence[float | None] | None = None,
    ) -> list[list[str]]:
        """Predict ordered conformal label sets `C(x_i)` across a batch of probability vectors."""
        rows = probs_2d.tolist() if hasattr(probs_2d, "tolist") else list(probs_2d)
        if q_hat_overrides is None:
            return [self.predict_allowed_set(row) for row in rows]
        if len(q_hat_overrides) != len(rows):
            raise ValueError(f"q_hat_overrides length ({len(q_hat_overrides)}) != probs_2d rows ({len(rows)}).")
        return [self.predict_allowed_set(row, q_hat_override=qv) for row, qv in zip(rows, q_hat_overrides)]

    def route_one(
        self,
        probs_1d: Sequence[float] | Any,
        *,
        q_hat_override: float | None = None,
    ) -> CroqDecision:
        """Route one probability vector to `singleton`, `compact_set` (`<= max_lock_k`), or `open`."""
        if q_hat_override is None:
            if self.q_hat is None:
                raise RuntimeError("ConformalGrammarRouter must be fit or loaded with `q_hat` before routing.")
            eff_q = float(self.q_hat)
        else:
            if isinstance(q_hat_override, bool) or math.isnan(float(q_hat_override)):
                raise ValueError(f"q_hat_override must be a non-NaN float or None, got {q_hat_override!r}.")
            eff_q = float(q_hat_override)
        norm_r = _normalize_prob_row(probs_1d, len(self.labels))
        allowed = self.predict_allowed_set(norm_r, q_hat_override=eff_q)
        top1_idx = max(range(len(self.labels)), key=lambda i: (norm_r[i], -i))
        top1_label = self.labels[top1_idx]
        top1_prob = float(norm_r[top1_idx])
        set_mass = float(sum(norm_r[self._label_to_idx[lbl]] for lbl in allowed))
        n_set = len(allowed)

        if n_set == 1:
            lock_type: LockType = "singleton"
            lock_spec: str | None = allowed[0]
        elif 1 < n_set <= self.max_lock_k:
            lock_type = "compact_set"
            lock_spec = "|".join(sorted(allowed))
        else:
            lock_type = "open"
            lock_spec = None

        return CroqDecision(
            allowed_set=tuple(allowed),
            set_size=n_set,
            lock_type=lock_type,
            lock_spec=lock_spec,
            top1_label=top1_label,
            top1_prob=round(top1_prob, 6),
            set_prob_mass=round(set_mass, 6),
            q_hat=eff_q,
        )

    def route_batch(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        *,
        q_hat_overrides: Sequence[float | None] | None = None,
    ) -> list[CroqDecision]:
        """Route a 2D probability matrix into per-document `CroqDecision` records."""
        rows = probs_2d.tolist() if hasattr(probs_2d, "tolist") else list(probs_2d)
        if q_hat_overrides is None:
            return [self.route_one(row) for row in rows]
        if len(q_hat_overrides) != len(rows):
            raise ValueError(f"q_hat_overrides length ({len(q_hat_overrides)}) != probs_2d rows ({len(rows)}).")
        return [self.route_one(row, q_hat_override=qv) for row, qv in zip(rows, q_hat_overrides)]

    def lock_schema(
        self,
        base_schema: Mapping[str, Any] | str,
        probs_or_decision: CroqDecision | Sequence[float] | Any,
        *,
        field_name: str | None = None,
    ) -> dict[str, Any]:
        """Return enum-locked JSON Schema when `1 <= |C(x)| <= max_lock_k`, else open `base_schema`."""
        decision = (
            probs_or_decision
            if isinstance(probs_or_decision, CroqDecision)
            else self.route_one(probs_or_decision)
        )
        base_dict: dict[str, Any] = (
            json.loads(base_schema) if isinstance(base_schema, str) else copy.deepcopy(dict(base_schema))
        )
        if decision.lock_spec is None:
            return base_dict
        eff_field = self.field_name if field_name is None else str(field_name)
        locked = build_enum_locked_schema(base_dict, eff_field, sorted(decision.allowed_set))
        return locked if locked is not None else base_dict

    def evaluate(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        labels: Sequence[int | str],
    ) -> dict[str, Any]:
        """Evaluate empirical coverage, mean set size, and lock-regime rates."""
        rows = probs_2d.tolist() if hasattr(probs_2d, "tolist") else list(probs_2d)
        y_idx = self._resolve_label_indices(labels)
        if len(rows) != len(y_idx):
            raise ValueError(f"probs_2d rows ({len(rows)}) != labels ({len(y_idx)}).")
        if not rows:
            return {
                "n": 0,
                "empirical_coverage": 0.0,
                "target_coverage": round(1.0 - self.alpha, 6),
                "mean_set_size": 0.0,
                "singleton_rate": 0.0,
                "compact_rate": 0.0,
                "open_fallback_rate": 0.0,
            }

        covered = 0
        sizes: list[int] = []
        singletons = 0
        compacts = 0
        opens = 0
        for row, yi in zip(rows, y_idx):
            dec = self.route_one(row)
            if self.labels[yi] in dec.allowed_set:
                covered += 1
            sizes.append(dec.set_size)
            if dec.lock_type == "singleton":
                singletons += 1
            elif dec.lock_type == "compact_set":
                compacts += 1
            else:
                opens += 1

        n = len(rows)
        return {
            "n": n,
            "empirical_coverage": round(covered / n, 6),
            "target_coverage": round(1.0 - self.alpha, 6),
            "mean_set_size": round(sum(sizes) / n, 4),
            "singleton_rate": round(singletons / n, 6),
            "compact_rate": round((singletons + compacts) / n, 6),
            "open_fallback_rate": round(opens / n, 6),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "labels": list(self.labels),
            "field_name": self.field_name,
            "alpha": self.alpha,
            "score_mode": self.score_mode,
            "max_lock_k": self.max_lock_k,
            "k_reg": self.k_reg,
            "lam": self.lam,
            "allow_empty": self.allow_empty,
            "q_hat": self.q_hat,
            "n_cal": self.n_cal,
            "cal_summary": dict(self.cal_summary),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConformalGrammarRouter":
        q_raw = payload.get("q_hat")
        return cls(
            labels=tuple(payload["labels"]),
            field_name=str(payload.get("field_name", "category")),
            alpha=float(payload.get("alpha", 0.05)),
            score_mode=payload.get("score_mode", "aps_det"),
            max_lock_k=int(payload.get("max_lock_k", 4)),
            k_reg=int(payload.get("k_reg", 4)),
            lam=float(payload.get("lam", 0.05)),
            allow_empty=bool(payload.get("allow_empty", True)),
            q_hat=float(q_raw) if q_raw is not None else None,
            n_cal=int(payload.get("n_cal", 0)),
            cal_summary=dict(payload.get("cal_summary") or {}),
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "ConformalGrammarRouter":
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        if not isinstance(payload, Mapping):
            raise ValueError("Expected JSON object for ConformalGrammarRouter.")
        return cls.from_dict(payload)

    def save_json(self, path: str | Path) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(self.to_json(indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load_json(cls, path: str | Path) -> "ConformalGrammarRouter":
        src = Path(path)
        return cls.from_json(src.read_text(encoding="utf-8"))


CroqRouter = ConformalGrammarRouter


# ---------------------------------------------------------------------------
# Smooth Monotone LAC Score Transform, Finite-Sample Weighted CRC, Online PID/DtACI,
# and Pure-NumPy BatchGCP / BatchMVP Group-Conditional Conformal Routing
# ---------------------------------------------------------------------------


def _normalize_prob_matrix(probs: Sequence[Sequence[float]] | Any, n_classes: int | None = None) -> np.ndarray:
    """Normalize a 2D probability matrix cleanly matching `_normalize_prob_row`."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty probability matrix, got shape {arr.shape!r}.")
    k = int(arr.shape[1])
    if n_classes is not None and k != int(n_classes):
        raise ValueError(f"Expected probability matrix with {n_classes} columns, got {k}.")
    clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    sums = np.sum(clean, axis=1, keepdims=True)
    return np.where(sums > 0.0, clean / np.where(sums > 0.0, sums, 1.0), 1.0 / float(k))


def smooth_lac_to_raw_q(q_smooth: float) -> float:
    """Map a smooth `-log(clip(p, 1e-6, 1.0))` LAC threshold to its equivalent raw `1 - p` threshold."""
    if isinstance(q_smooth, bool) or math.isnan(float(q_smooth)):
        raise ValueError(f"q_smooth must be a non-NaN float, got {q_smooth!r}.")
    qs = float(q_smooth)
    if qs < -1e-12:
        return float("-inf")
    if qs >= _LAC_MAX_SMOOTH - 1e-12:
        return float("inf")
    return 1.0 - math.exp(-max(0.0, qs))


def raw_lac_to_smooth_q(q_raw: float) -> float:
    """Map a raw `1 - p` LAC threshold to its equivalent smooth `-log(clip(p, 1e-6, 1.0))` threshold."""
    if isinstance(q_raw, bool) or math.isnan(float(q_raw)):
        raise ValueError(f"q_raw must be a non-NaN float, got {q_raw!r}.")
    qr = float(q_raw)
    if qr < -1e-12:
        return float("-inf")
    if math.isinf(qr) and qr > 0.0:
        return float("inf")
    if qr >= 1.0 - _LAC_MIN_PROB:
        return _LAC_MAX_SMOOTH
    return -math.log(max(_LAC_MIN_PROB, 1.0 - max(0.0, qr)))


def compute_smooth_score_matrix(
    probs: Sequence[Sequence[float]] | Any,
    *,
    score_mode: ScoreMode = "lac",
    k_reg: int = 4,
    lam: float = 0.05,
) -> np.ndarray:
    """Compute per-class nonconformity score matrix `(N, K)` in well-conditioned monotone space.

    For `score_mode == "lac"`, maps `1 - p_y` strictly monotonically to `-log(clip(p_y, 1e-6, 1.0))`.
    This produces identical prediction sets to raw `lac` for static pooled CROQ while eliminating
    the `q >= 1.0` cliff where additive group or online shifts admit all `K` classes on high-`K` tasks.
    `aps_det` and `raps_det` operate natively without transformation.
    """
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode={score_mode!r}; choose from {VALID_SCORE_MODES}")
    norm_p = _normalize_prob_matrix(probs)
    if score_mode == "lac":
        return -np.log(np.clip(norm_p, _LAC_MIN_PROB, 1.0))
    return compute_nonconformity_scores(norm_p, score_mode=score_mode, k_reg=k_reg, lam=lam)


def _single_row_smooth_score(
    probs_1d: Sequence[float] | Any,
    class_idx: int,
    *,
    n_classes: int,
    score_mode: ScoreMode,
    k_reg: int = 4,
    lam: float = 0.05,
) -> float:
    norm_r = _normalize_prob_row(probs_1d, n_classes)
    if score_mode == "lac":
        p = min(1.0, max(_LAC_MIN_PROB, float(norm_r[class_idx])))
        return -math.log(p)
    row_s, _ = _row_nonconformity_scores(norm_r, score_mode=score_mode, k_reg=k_reg, lam=lam)
    return float(row_s[class_idx])


def weighted_crc_quantile(
    scores: Sequence[float] | Any,
    weights: Sequence[float] | Any,
    alpha: float,
    *,
    bound: float = 1.0,
) -> float:
    """Exact weighted Conformal Risk Control quantile with mandatory finite-sample `+B / (sum w_i + 1)`.

    Finds the smallest `q` in `scores` such that:
      `(sum_{i: s_i > q} w_i + B) / (sum_i w_i + 1) <= alpha`
    Returns `+inf` whenever `B / (sum w_i + 1) > alpha` (or `alpha <= 0`), and `-inf` when `alpha >= 1`.
    """
    if isinstance(alpha, bool) or math.isnan(float(alpha)):
        raise ValueError(f"alpha must be a non-NaN float, got {alpha!r}.")
    if isinstance(bound, bool) or not math.isfinite(float(bound)) or float(bound) <= 0.0:
        raise ValueError(f"bound must be finite and > 0, got {bound!r}.")

    s_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if s_arr.shape[0] != w_arr.shape[0]:
        raise ValueError(f"scores length ({s_arr.shape[0]}) != weights length ({w_arr.shape[0]}).")
    if s_arr.size > 0 and (not bool(np.all(np.isfinite(s_arr))) or not bool(np.all(np.isfinite(w_arr)))):
        raise ValueError("scores and weights must all be finite.")
    if w_arr.size > 0 and bool(np.any(w_arr < 0.0)):
        raise ValueError("weights must all be non-negative.")

    a_f = float(alpha)
    n = int(s_arr.size)
    if a_f <= 0.0 or n == 0:
        return float("inf")
    if a_f >= 1.0:
        return float("-inf")

    order = np.argsort(s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    w_sorted = w_arr[order]
    w_sum = float(np.sum(w_sorted))
    if w_sum <= 0.0:
        return float("inf")

    budget = a_f * (w_sum + 1.0) - float(bound)
    if budget < -1e-12:
        return float("inf")

    tail_w = 0.0
    idx = n - 1
    while idx >= 0:
        cur_s = float(s_sorted[idx])
        grp_w = float(w_sorted[idx])
        j = idx - 1
        while j >= 0 and abs(float(s_sorted[j]) - cur_s) <= 1e-15:
            grp_w += float(w_sorted[j])
            j -= 1
        if tail_w + grp_w > budget + 1e-12:
            return cur_s
        tail_w += grp_w
        idx = j
    return float(s_sorted[0])


def _pinball_loss_dtaci(beta: float, alpha_cand: float, alpha: float) -> float:
    """Exact DtACI pinball loss `rho_alpha(beta - alpha_cand)`."""
    diff = float(beta) - float(alpha_cand)
    if diff >= 0.0:
        return float(alpha) * diff
    return (float(alpha) - 1.0) * diff


class _FastWeightedScoreWindow:
    """O(log W) update, O(alpha * W) backward tail-scan finite-sample weighted CRC score buffer.

    Combines a pre-sorted calibration array (decayed uniformly by `rho^t` so calibration points
    remain exchangeable) with a bisect-maintained sorted online buffer of capacity `window_size`
    using O(1) multiplicative exponential decay `w_i = rho^(t - i)` and periodic renormalization.
    Always enforces the mandatory finite-sample `+B / (sum w_i + 1)` CRC correction.
    """

    def __init__(self, *, rho: float, window_size: int, use_recency: bool) -> None:
        self.rho: float = float(rho)
        self.window_size: int = int(window_size)
        self.use_recency: bool = bool(use_recency)

        self._cal_sorted: list[float] = []
        self._cal_base_w: float = 0.0
        self._cal_decay: float = 1.0
        self._cal_active: bool = False

        self._fifo: deque[tuple[float, float]] = deque()
        self._on_sorted: list[tuple[float, float]] = []
        self._on_scores_only: list[float] = []

        self._on_scale: float = 1.0
        self._on_stored_sum: float = 0.0

    def clear(self) -> None:
        self._cal_sorted = []
        self._cal_base_w = 0.0
        self._cal_decay = 1.0
        self._cal_active = False
        self._fifo.clear()
        self._on_sorted.clear()
        self._on_scores_only.clear()
        self._on_scale = 1.0
        self._on_stored_sum = 0.0

    def init_from_cal(self, cal_scores: np.ndarray) -> None:
        arr = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
        self.clear()
        if arr.size == 0:
            return

        if not self.use_recency:
            tail = arr[-self.window_size :]
            for s in tail.tolist():
                sf = float(s)
                self._fifo.append((sf, 1.0))
                pos = bisect.bisect_right(self._on_scores_only, sf)
                self._on_scores_only.insert(pos, sf)
                self._on_sorted.insert(pos, (sf, 1.0))
                self._on_stored_sum += 1.0
            return

        self._cal_sorted = sorted(float(x) for x in arr.tolist())
        n_cal = len(self._cal_sorted)
        if self.rho < 1.0:
            w_star = 1.0 / (1.0 - self.rho)
            self._cal_base_w = min(float(n_cal), w_star) / float(n_cal)
        else:
            self._cal_base_w = 1.0
        self._cal_decay = 1.0
        self._cal_active = n_cal > 0

    def push(self, score: float) -> None:
        sf = float(score)
        if not self.use_recency:
            if len(self._fifo) >= self.window_size:
                old_s, old_w = self._fifo.popleft()
                pos = bisect.bisect_left(self._on_scores_only, old_s)
                if pos < len(self._on_scores_only):
                    self._on_scores_only.pop(pos)
                    self._on_sorted.pop(pos)
                    self._on_stored_sum -= old_w
            self._fifo.append((sf, 1.0))
            pos = bisect.bisect_right(self._on_scores_only, sf)
            self._on_scores_only.insert(pos, sf)
            self._on_sorted.insert(pos, (sf, 1.0))
            self._on_stored_sum += 1.0
            return

        self._cal_decay *= self.rho
        if self._cal_active:
            cal_mass = self._cal_decay * self._cal_base_w * float(len(self._cal_sorted))
            if cal_mass == 0.0 or (cal_mass < 1e-4 and len(self._on_sorted) >= min(16, self.window_size)):
                self._cal_active = False

        self._on_scale *= self.rho
        if self._on_scale < 1e-100:
            sc = self._on_scale
            self._on_sorted = [(s, w * sc) for s, w in self._on_sorted]
            self._fifo = deque((s, w * sc) for s, w in self._fifo)
            self._on_stored_sum = sum(w for _, w in self._on_sorted)
            self._on_scale = 1.0

        if len(self._fifo) >= self.window_size:
            old_s, old_sw = self._fifo.popleft()
            pos_start = bisect.bisect_left(self._on_scores_only, old_s)
            pos = pos_start
            n_cur = len(self._on_sorted)
            found = -1
            while pos < n_cur and self._on_sorted[pos][0] == old_s:
                if self._on_sorted[pos][1] == old_sw:
                    found = pos
                    break
                pos += 1
            if found < 0 and pos_start < n_cur and self._on_sorted[pos_start][0] == old_s:
                found = pos_start
            if found >= 0:
                _, actual_sw = self._on_sorted.pop(found)
                self._on_scores_only.pop(found)
                self._on_stored_sum -= actual_sw
                if self._on_stored_sum < 0.0:
                    self._on_stored_sum = sum(w for _, w in self._on_sorted)

        new_sw = 1.0 / self._on_scale
        self._fifo.append((sf, new_sw))
        pos = bisect.bisect_right(self._on_scores_only, sf)
        self._on_scores_only.insert(pos, sf)
        self._on_sorted.insert(pos, (sf, new_sw))
        self._on_stored_sum += new_sw

    def push_batch(self, scores: Sequence[float]) -> None:
        """Insert a simultaneous batch of `B` scores with permutation-invariant recency mass."""
        b_sz = len(scores)
        if b_sz == 0:
            return
        if b_sz == 1:
            self.push(scores[0])
            return

        if not self.use_recency:
            for s in scores:
                self.push(s)
            return

        batch_decay = self.rho ** b_sz
        self._cal_decay *= batch_decay
        if self._cal_active:
            cal_mass = self._cal_decay * self._cal_base_w * float(len(self._cal_sorted))
            if cal_mass == 0.0 or (
                cal_mass < 1e-4 and (len(self._on_sorted) + b_sz) >= min(16, self.window_size)
            ):
                self._cal_active = False

        self._on_scale *= batch_decay
        if self._on_scale < 1e-100:
            sc = self._on_scale
            self._on_sorted = [(s, w * sc) for s, w in self._on_sorted]
            self._fifo = deque((s, w * sc) for s, w in self._fifo)
            self._on_stored_sum = sum(w for _, w in self._on_sorted)
            self._on_scale = 1.0

        # Equal weight per item summing to `(1 - rho^B) / (1 - rho)`, matching B sequential steps.
        if self.rho < 1.0:
            w_each = (1.0 - batch_decay) / (float(b_sz) * (1.0 - self.rho))
        else:
            w_each = 1.0
        new_sw = w_each / self._on_scale

        # If batch itself exceeds window_size, keep the last `window_size` items.
        eff_scores = scores[-self.window_size :] if b_sz > self.window_size else scores
        for s in eff_scores:
            sf = float(s)
            if len(self._fifo) >= self.window_size:
                old_s, old_sw = self._fifo.popleft()
                pos_start = bisect.bisect_left(self._on_scores_only, old_s)
                pos = pos_start
                n_cur = len(self._on_sorted)
                found = -1
                while pos < n_cur and self._on_sorted[pos][0] == old_s:
                    if self._on_sorted[pos][1] == old_sw:
                        found = pos
                        break
                    pos += 1
                if found < 0 and pos_start < n_cur and self._on_sorted[pos_start][0] == old_s:
                    found = pos_start
                if found >= 0:
                    _, actual_sw = self._on_sorted.pop(found)
                    self._on_scores_only.pop(found)
                    self._on_stored_sum -= actual_sw
                    if self._on_stored_sum < 0.0:
                        self._on_stored_sum = sum(w for _, w in self._on_sorted)
            self._fifo.append((sf, new_sw))
            pos = bisect.bisect_right(self._on_scores_only, sf)
            self._on_scores_only.insert(pos, sf)
            self._on_sorted.insert(pos, (sf, new_sw))
            self._on_stored_sum += new_sw

    def total_weight(self) -> float:
        w_on = self._on_stored_sum * self._on_scale
        if self._cal_active:
            return w_on + self._cal_decay * self._cal_base_w * float(len(self._cal_sorted))
        return w_on

    def quantile(self, alpha: float, *, bound: float = 1.0) -> float:
        """Exact finite-sample weighted CRC quantile via O(alpha * W) two-pointer backward scan."""
        if alpha <= 0.0:
            return float("inf")
        if alpha >= 1.0:
            return float("-inf")

        w_sum = self.total_weight()
        if w_sum <= 0.0:
            return float("inf")

        budget = float(alpha) * (w_sum + 1.0) - float(bound)
        if budget < -1e-12:
            return float("inf")

        cal = self._cal_sorted
        on = self._on_sorted
        i = (len(cal) - 1) if self._cal_active else -1
        j = len(on) - 1
        w_cal = self._cal_decay * self._cal_base_w
        sc_on = self._on_scale

        tail_w = 0.0
        last_s = float("inf")

        while i >= 0 or j >= 0:
            if i >= 0 and (j < 0 or cal[i] >= on[j][0]):
                cur_s = cal[i]
            else:
                cur_s = on[j][0]
            last_s = cur_s

            grp_w = 0.0
            while i >= 0 and abs(cal[i] - cur_s) <= 1e-15:
                grp_w += w_cal
                i -= 1
            while j >= 0 and abs(on[j][0] - cur_s) <= 1e-15:
                grp_w += on[j][1] * sc_on
                j -= 1

            if tail_w + grp_w > budget + 1e-12:
                return cur_s
            tail_w += grp_w

        return last_s

    def upper_tail_mass(self, s_obs: float, *, bound: float = 1.0) -> float:
        """Exact finite-sample critical level `beta_t = (sum_{s >= s_obs} w_i + B) / (W + 1)`."""
        w_sum = self.total_weight()
        if w_sum <= 0.0:
            return 1.0

        thresh = float(s_obs) - 1e-12
        w_ge = 0.0
        if self._cal_active:
            idx_c = bisect.bisect_left(self._cal_sorted, thresh)
            n_ge_c = len(self._cal_sorted) - idx_c
            if n_ge_c > 0:
                w_ge += float(n_ge_c) * (self._cal_decay * self._cal_base_w)

        idx_o = bisect.bisect_left(self._on_scores_only, thresh)
        on = self._on_sorted
        n_on = len(on)
        if idx_o < n_on:
            sc_on = self._on_scale
            s_w = 0.0
            for k in range(idx_o, n_on):
                s_w += on[k][1]
            w_ge += s_w * sc_on

        return min(1.0, max(0.0, (w_ge + float(bound)) / (w_sum + 1.0)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rho": self.rho,
            "window_size": self.window_size,
            "use_recency": self.use_recency,
            "cal_sorted": list(self._cal_sorted),
            "cal_base_w": self._cal_base_w,
            "cal_decay": self._cal_decay,
            "cal_active": self._cal_active,
            "fifo": [[s, w] for s, w in self._fifo],
            "on_scale": self._on_scale,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "_FastWeightedScoreWindow":
        win = cls(
            rho=float(payload["rho"]),
            window_size=int(payload["window_size"]),
            use_recency=bool(payload["use_recency"]),
        )
        win._cal_sorted = [float(x) for x in payload.get("cal_sorted", ())]
        win._cal_base_w = float(payload.get("cal_base_w", 0.0))
        win._cal_decay = float(payload.get("cal_decay", 1.0))
        win._cal_active = bool(payload.get("cal_active", False))
        win._on_scale = float(payload.get("on_scale", 1.0))
        fifo_pairs = [(float(s), float(w)) for s, w in payload.get("fifo", ())]
        win._fifo = deque(fifo_pairs)
        win._on_sorted = sorted(fifo_pairs, key=lambda pair: pair[0])
        win._on_scores_only = [s for s, _ in win._on_sorted]
        win._on_stored_sum = sum(w for _, w in win._on_sorted)
        return win


@dataclass(frozen=True)
class OnlineConformalConfig:
    """Configuration for pure-NumPy/stdlib Online Conformal PID / DtACI / ACI + FS-CRC control."""

    alpha: float = 0.05
    mode: OnlineControlMode = "conformal_pid"
    rho: float = 0.985
    loss_bound_b: float = 1.0
    window_size: int = 256
    # Conformal PID saturating tangent integrator in quantile-level alpha_t space
    k_i: float = 0.75
    c_sat: float = 0.30
    t0: float = 40.0
    k_d: float = 0.35
    ewma_fast: float = 0.85
    ewma_slow: float = 0.97
    # Vanilla ACI step size
    aci_gamma: float = 0.05
    # DtACI multi-step-size Fixed-Share hedge
    dtaci_gammas: tuple[float, ...] = (0.002, 0.008, 0.032, 0.128, 0.32)
    dtaci_horizon: int = 100
    dtaci_use_recency: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.alpha, bool) or not math.isfinite(float(self.alpha)) or not (0.0 < float(self.alpha) < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {self.alpha!r}.")
        if self.mode not in VALID_ONLINE_CONTROL_MODES:
            raise ValueError(f"Unsupported online mode={self.mode!r}; choose from {VALID_ONLINE_CONTROL_MODES}.")
        if isinstance(self.rho, bool) or not math.isfinite(float(self.rho)) or not (0.0 < float(self.rho) <= 1.0):
            raise ValueError(f"rho must lie in (0, 1], got {self.rho!r}.")
        if (
            isinstance(self.loss_bound_b, bool)
            or not math.isfinite(float(self.loss_bound_b))
            or float(self.loss_bound_b) <= 0.0
        ):
            raise ValueError(f"loss_bound_b must be finite and > 0, got {self.loss_bound_b!r}.")
        if isinstance(self.window_size, bool) or int(self.window_size) < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size!r}.")
        if not math.isfinite(float(self.k_i)) or float(self.k_i) < 0.0:
            raise ValueError(f"k_i must be finite and >= 0, got {self.k_i!r}.")
        if not math.isfinite(float(self.c_sat)) or float(self.c_sat) <= 0.0:
            raise ValueError(f"c_sat must be finite and > 0, got {self.c_sat!r}.")
        if not math.isfinite(float(self.t0)) or float(self.t0) < 0.0:
            raise ValueError(f"t0 must be finite and >= 0, got {self.t0!r}.")
        if not math.isfinite(float(self.k_d)) or float(self.k_d) < 0.0:
            raise ValueError(f"k_d must be finite and >= 0, got {self.k_d!r}.")
        if not (0.0 < float(self.ewma_fast) < 1.0) or not (0.0 < float(self.ewma_slow) < 1.0):
            raise ValueError("ewma_fast and ewma_slow must lie strictly in (0, 1).")
        if not math.isfinite(float(self.aci_gamma)) or float(self.aci_gamma) <= 0.0:
            raise ValueError(f"aci_gamma must be finite and > 0, got {self.aci_gamma!r}.")
        if not self.dtaci_gammas or any(
            isinstance(g, bool) or not math.isfinite(float(g)) or float(g) <= 0.0 for g in self.dtaci_gammas
        ):
            raise ValueError("dtaci_gammas must be a non-empty tuple of finite positive floats.")
        if isinstance(self.dtaci_horizon, bool) or int(self.dtaci_horizon) < 10:
            raise ValueError(f"dtaci_horizon must be >= 10, got {self.dtaci_horizon!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "mode": self.mode,
            "rho": float(self.rho),
            "loss_bound_b": float(self.loss_bound_b),
            "window_size": int(self.window_size),
            "k_i": float(self.k_i),
            "c_sat": float(self.c_sat),
            "t0": float(self.t0),
            "k_d": float(self.k_d),
            "ewma_fast": float(self.ewma_fast),
            "ewma_slow": float(self.ewma_slow),
            "aci_gamma": float(self.aci_gamma),
            "dtaci_gammas": [float(g) for g in self.dtaci_gammas],
            "dtaci_horizon": int(self.dtaci_horizon),
            "dtaci_use_recency": bool(self.dtaci_use_recency),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OnlineConformalConfig":
        return cls(
            alpha=float(payload.get("alpha", 0.05)),
            mode=payload.get("mode", "conformal_pid"),
            rho=float(payload.get("rho", 0.985)),
            loss_bound_b=float(payload.get("loss_bound_b", 1.0)),
            window_size=int(payload.get("window_size", 256)),
            k_i=float(payload.get("k_i", 0.75)),
            c_sat=float(payload.get("c_sat", 0.30)),
            t0=float(payload.get("t0", 40.0)),
            k_d=float(payload.get("k_d", 0.35)),
            ewma_fast=float(payload.get("ewma_fast", 0.85)),
            ewma_slow=float(payload.get("ewma_slow", 0.97)),
            aci_gamma=float(payload.get("aci_gamma", 0.05)),
            dtaci_gammas=tuple(float(g) for g in payload.get("dtaci_gammas", (0.002, 0.008, 0.032, 0.128, 0.32))),
            dtaci_horizon=int(payload.get("dtaci_horizon", 100)),
            dtaci_use_recency=bool(payload.get("dtaci_use_recency", True)),
        )


@dataclass(frozen=True)
class OnlineStepReceipt:
    """Causal per-step receipt produced by `OnlineConformalController.update_with_receipt`."""

    step: int
    q_t: float
    score: float
    err_t: float
    alpha_eff: float


class OnlineConformalController:
    """Pure-NumPy/stdlib Online Conformal PID / DtACI / ACI + finite-sample weighted CRC controller.

    Drives the saturating tangent integrator strictly in quantile-level `alpha_t` space
    (`t_eff = step + t0`, default `t0=40`, `C_sat=0.30`, `K_i=0.75`), coupled with exponential
    recency weights `w_i = rho^(t - i)`, mandatory finite-sample `+B / (sum w_i + 1)` CRC correction,
    and an `O(alpha * W)` sorted-buffer backward tail scan (~15-60 us/item).
    """

    def __init__(
        self,
        config: OnlineConformalConfig | None = None,
        *,
        init_q_hat: float | None = None,
    ) -> None:
        self.config: OnlineConformalConfig = config if config is not None else OnlineConformalConfig()
        if init_q_hat is not None and (isinstance(init_q_hat, bool) or math.isnan(float(init_q_hat))):
            raise ValueError(f"init_q_hat must be a non-NaN float or None, got {init_q_hat!r}.")
        self._init_q_hat: float | None = float(init_q_hat) if init_q_hat is not None else None

        cfg = self.config
        use_rec = cfg.mode in ("conformal_pid", "weighted_crc") or (cfg.mode == "dtaci" and cfg.dtaci_use_recency)
        self._window = _FastWeightedScoreWindow(
            rho=cfg.rho,
            window_size=cfg.window_size,
            use_recency=use_rec,
        )

        n_exp = len(cfg.dtaci_gammas)
        self._dtaci_sigma: float = 1.0 / float(2 * cfg.dtaci_horizon)
        denom = ((1.0 - cfg.alpha) ** 2) * (cfg.alpha ** 3) + (cfg.alpha ** 2) * ((1.0 - cfg.alpha) ** 3)
        self._dtaci_eta: float = min(
            35.0,
            math.sqrt(
                (3.0 / float(cfg.dtaci_horizon))
                * (math.log(max(2.0, float(n_exp * cfg.dtaci_horizon))) + 2.0)
                / max(denom, 1e-6)
            ),
        )

        self._step: int = 0
        self._max_batch_size: int = 1
        self._aci_alpha_t: float = cfg.alpha
        self._pid_err_sum: float = 0.0
        self._pid_fast: float = 0.0
        self._pid_slow: float = 0.0
        self._has_ewma_init: bool = False
        self._score_span: float = 1.0
        self._dtaci_alphas: list[float] = [cfg.alpha] * n_exp
        self._dtaci_weights: list[float] = [1.0 / float(n_exp)] * n_exp
        self._q_current: float = self._init_q_hat if self._init_q_hat is not None else float("inf")
        self._alpha_eff_current: float = cfg.alpha
        self.last_receipt_: OnlineStepReceipt | None = None

    @property
    def q_hat(self) -> float:
        return float(self._q_current)

    @property
    def step(self) -> int:
        return int(self._step)

    @property
    def alpha_eff(self) -> float:
        return float(self._alpha_eff_current)

    @property
    def pid_t0(self) -> float:
        """Effective Conformal PID saturation horizon `t0`, guarded by `max(40, 2*B)` for `B > 1`."""
        if self._max_batch_size > 1:
            return max(float(self.config.t0), float(max(40, 2 * self._max_batch_size)))
        return float(self.config.t0)

    def predict_threshold(self) -> float:
        """Return causal prediction threshold `q_t` for the next item."""
        return float(self._q_current)

    def current_threshold(self) -> float:
        """Alias for `predict_threshold()`."""
        return float(self._q_current)

    def reset(self, init_q_hat: float | None = None) -> None:
        """Reset online controller state and clear score window."""
        if init_q_hat is not None:
            if isinstance(init_q_hat, bool) or math.isnan(float(init_q_hat)):
                raise ValueError(f"init_q_hat must be a non-NaN float or None, got {init_q_hat!r}.")
            self._init_q_hat = float(init_q_hat)
        cfg = self.config
        n_exp = len(cfg.dtaci_gammas)
        self._window.clear()
        self._step = 0
        self._max_batch_size = 1
        self._aci_alpha_t = cfg.alpha
        self._pid_err_sum = 0.0
        self._pid_fast = 0.0
        self._pid_slow = 0.0
        self._has_ewma_init = False
        self._score_span = 1.0
        self._dtaci_alphas = [cfg.alpha] * n_exp
        self._dtaci_weights = [1.0 / float(n_exp)] * n_exp
        self._q_current = self._init_q_hat if self._init_q_hat is not None else float("inf")
        self._alpha_eff_current = cfg.alpha
        self.last_receipt_ = None

    def fit_initial(self, cal_scores: Sequence[float] | Any) -> "OnlineConformalController":
        """Initialize the score window and EWMA scale strictly from offline calibration scores."""
        arr = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("cal_scores must be non-empty.")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("cal_scores must all be finite.")

        cfg = self.config
        n_exp = len(cfg.dtaci_gammas)
        self._window.init_from_cal(arr)
        self._step = 0
        self._max_batch_size = 1
        self._aci_alpha_t = cfg.alpha
        self._pid_err_sum = 0.0
        cal_mean = float(np.mean(arr))
        self._pid_fast = cal_mean
        self._pid_slow = cal_mean
        self._has_ewma_init = True
        q05, q95 = np.quantile(arr, [0.05, 0.95])
        self._score_span = max(0.15, float(q95 - q05))
        self._dtaci_alphas = [cfg.alpha] * n_exp
        self._dtaci_weights = [1.0 / float(n_exp)] * n_exp
        self.last_receipt_ = None
        self._compute_current_threshold()
        return self

    def _compute_current_threshold(self) -> None:
        cfg = self.config
        mode = cfg.mode
        if self._window.total_weight() <= 0.0:
            self._alpha_eff_current = cfg.alpha
            self._q_current = self._init_q_hat if self._init_q_hat is not None else float("inf")
            return

        if mode == "vanilla_aci":
            a_t = self._aci_alpha_t
            self._alpha_eff_current = a_t
            self._q_current = self._window.quantile(a_t, bound=cfg.loss_bound_b)
            return

        if mode == "weighted_crc":
            self._alpha_eff_current = cfg.alpha
            self._q_current = self._window.quantile(cfg.alpha, bound=cfg.loss_bound_b)
            return

        if mode == "conformal_pid":
            if self._step == 0 or cfg.k_i == 0.0:
                u_i = 0.0
            else:
                t_eff = float(self._step) + self.pid_t0
                h_t = (t_eff * cfg.c_sat) / math.log(t_eff + 1.0)
                ratio = self._pid_err_sum / max(h_t, 1e-9)
                if ratio >= 0.99:
                    u_i = float("inf")
                elif ratio <= -0.99:
                    u_i = float("-inf")
                else:
                    u_i = cfg.k_i * cfg.alpha * math.tan(0.5 * math.pi * ratio)

            drift_norm = max(-1.0, min(1.0, (self._pid_fast - self._pid_slow) / self._score_span))
            u_d = cfg.k_d * cfg.alpha * drift_norm

            if math.isinf(u_i):
                a_eff = 0.0 if u_i > 0.0 else 1.0
            else:
                a_eff = cfg.alpha - u_i - u_d
            self._alpha_eff_current = a_eff
            self._q_current = self._window.quantile(a_eff, bound=cfg.loss_bound_b)
            return

        if mode == "dtaci":
            w_list = self._dtaci_weights
            a_list = self._dtaci_alphas
            w_sum = sum(w_list)
            inv_w = 1.0 / max(w_sum, 1e-15)
            a_t = sum(w * a for w, a in zip(w_list, a_list)) * inv_w
            self._alpha_eff_current = a_t
            self._q_current = self._window.quantile(a_t, bound=cfg.loss_bound_b)
            return

        raise ValueError(f"Unsupported online control mode: {mode!r}")

    def update_with_receipt(
        self,
        nonconformity_score: float,
        *,
        loss: float | None = None,
    ) -> OnlineStepReceipt:
        """Observe causal score `s_t` (and optional bounded loss in `[0, B]`), update state, return receipt."""
        if isinstance(nonconformity_score, bool) or not math.isfinite(float(nonconformity_score)):
            raise ValueError(f"nonconformity_score must be finite, got {nonconformity_score!r}.")
        s_t = float(nonconformity_score)
        cfg = self.config
        q_t = self._q_current
        if loss is None:
            err_val = 1.0 if (s_t > q_t + 1e-12) else 0.0
        else:
            if isinstance(loss, bool) or not math.isfinite(float(loss)):
                raise ValueError(f"loss must be finite when provided, got {loss!r}.")
            err_val = float(loss)
            if not (0.0 <= err_val <= cfg.loss_bound_b + 1e-12):
                raise ValueError(f"loss must lie in [0, {cfg.loss_bound_b}], got {loss!r}.")

        a_eff = self._alpha_eff_current
        self._step += 1

        mode = cfg.mode
        if mode == "vanilla_aci":
            self._aci_alpha_t += cfg.aci_gamma * (cfg.alpha - err_val)
            self._window.push(s_t)
        elif mode == "weighted_crc":
            self._window.push(s_t)
        elif mode == "conformal_pid":
            self._pid_err_sum += err_val - cfg.alpha
            if not self._has_ewma_init:
                self._pid_fast = s_t
                self._pid_slow = s_t
                self._has_ewma_init = True
            else:
                self._pid_fast = cfg.ewma_fast * self._pid_fast + (1.0 - cfg.ewma_fast) * s_t
                self._pid_slow = cfg.ewma_slow * self._pid_slow + (1.0 - cfg.ewma_slow) * s_t
            self._window.push(s_t)
        elif mode == "dtaci":
            beta_t = self._window.upper_tail_mass(s_t, bound=cfg.loss_bound_b)
            n_exp = len(cfg.dtaci_gammas)
            losses_k = [_pinball_loss_dtaci(beta_t, a_k, cfg.alpha) for a_k in self._dtaci_alphas]
            min_l = min(losses_k)
            eta = self._dtaci_eta
            w_bar = [w * math.exp(-eta * (lk - min_l)) for w, lk in zip(self._dtaci_weights, losses_k)]
            w_sum = sum(w_bar)
            if w_sum <= 1e-300:
                w_bar = [1.0 / float(n_exp)] * n_exp
            else:
                inv_s = 1.0 / w_sum
                w_bar = [w * inv_s for w in w_bar]
            sig = self._dtaci_sigma
            mix = sig / float(n_exp)
            keep = 1.0 - sig
            self._dtaci_weights = [keep * w + mix for w in w_bar]

            for k, gamma_k in enumerate(cfg.dtaci_gammas):
                a_k = self._dtaci_alphas[k]
                err_k = 1.0 if a_k > beta_t + 1e-12 else 0.0
                a_new = a_k + gamma_k * (cfg.alpha - err_k)
                self._dtaci_alphas[k] = 0.0 if a_new < 0.0 else (1.0 if a_new > 1.0 else a_new)
            self._window.push(s_t)

        self._compute_current_threshold()
        receipt = OnlineStepReceipt(step=self._step, q_t=q_t, score=s_t, err_t=err_val, alpha_eff=a_eff)
        self.last_receipt_ = receipt
        return receipt

    def update(self, nonconformity_score: float, *, loss: float | None = None) -> float:
        """Observe causal score `s_t` and return the updated threshold `q_{t+1}`."""
        self.update_with_receipt(nonconformity_score, loss=loss)
        return float(self._q_current)

    def update_batch_with_receipts(
        self,
        nonconformity_scores: Sequence[float] | Any,
        *,
        losses: Sequence[float] | None = None,
    ) -> list[OnlineStepReceipt]:
        """Apply a simultaneous batch update where all `B` items are scored against pre-batch `q_0`.

        Enforces `pid_t0 >= max(40, 2*B)` for `B > 1` so simultaneous batch shifts neither
        under-count miscoverage against mutated post-update quantiles nor saturate `tan` early.
        """
        scores_raw = (
            nonconformity_scores.ravel().tolist()
            if hasattr(nonconformity_scores, "ravel")
            else list(nonconformity_scores)
        )
        b_sz = len(scores_raw)
        if losses is not None and len(losses) != b_sz:
            raise ValueError(f"losses length ({len(losses)}) != nonconformity_scores length ({b_sz}).")
        if b_sz == 0:
            return []
        if b_sz == 1:
            lv = None if losses is None else losses[0]
            return [self.update_with_receipt(scores_raw[0], loss=lv)]

        cfg = self.config
        scores: list[float] = []
        for s_raw in scores_raw:
            if isinstance(s_raw, bool) or not math.isfinite(float(s_raw)):
                raise ValueError(f"nonconformity_score must be finite, got {s_raw!r}.")
            scores.append(float(s_raw))

        q_0 = self._q_current
        a_eff_0 = self._alpha_eff_current
        if losses is None:
            errs = [1.0 if (s > q_0 + 1e-12) else 0.0 for s in scores]
        else:
            errs = []
            for l_raw in losses:
                if isinstance(l_raw, bool) or not math.isfinite(float(l_raw)):
                    raise ValueError(f"loss must be finite when provided, got {l_raw!r}.")
                ev = float(l_raw)
                if not (0.0 <= ev <= cfg.loss_bound_b + 1e-12):
                    raise ValueError(f"loss must lie in [0, {cfg.loss_bound_b}], got {l_raw!r}.")
                errs.append(ev)

        mode = cfg.mode
        pre_betas: list[float] | None = None
        if mode == "dtaci":
            pre_betas = [self._window.upper_tail_mass(s, bound=cfg.loss_bound_b) for s in scores]

        step_start = self._step
        receipts = [
            OnlineStepReceipt(step=step_start + idx + 1, q_t=q_0, score=s_i, err_t=e_i, alpha_eff=a_eff_0)
            for idx, (s_i, e_i) in enumerate(zip(scores, errs))
        ]
        self._step += b_sz
        if b_sz > self._max_batch_size:
            self._max_batch_size = b_sz

        if mode == "vanilla_aci":
            self._aci_alpha_t += cfg.aci_gamma * sum(cfg.alpha - e for e in errs)
            self._window.push_batch(scores)
        elif mode == "weighted_crc":
            self._window.push_batch(scores)
        elif mode == "conformal_pid":
            self._pid_err_sum += sum(e - cfg.alpha for e in errs)
            s_mean = sum(scores) / float(b_sz)
            if not self._has_ewma_init:
                self._pid_fast = s_mean
                self._pid_slow = s_mean
                self._has_ewma_init = True
            else:
                ef = cfg.ewma_fast ** b_sz
                es = cfg.ewma_slow ** b_sz
                self._pid_fast = ef * self._pid_fast + (1.0 - ef) * s_mean
                self._pid_slow = es * self._pid_slow + (1.0 - es) * s_mean
            self._window.push_batch(scores)
        elif mode == "dtaci":
            assert pre_betas is not None
            n_exp = len(cfg.dtaci_gammas)
            losses_k = [
                sum(_pinball_loss_dtaci(b, a_k, cfg.alpha) for b in pre_betas) / float(b_sz)
                for a_k in self._dtaci_alphas
            ]
            min_l = min(losses_k)
            eta = self._dtaci_eta
            w_bar = [w * math.exp(-eta * (lk - min_l)) for w, lk in zip(self._dtaci_weights, losses_k)]
            w_sum = sum(w_bar)
            if w_sum <= 1e-300:
                w_bar = [1.0 / float(n_exp)] * n_exp
            else:
                inv_s = 1.0 / w_sum
                w_bar = [w * inv_s for w in w_bar]
            sig = self._dtaci_sigma
            mix = sig / float(n_exp)
            keep = 1.0 - sig
            self._dtaci_weights = [keep * w + mix for w in w_bar]

            inv_sqrt_b = 1.0 / math.sqrt(float(b_sz))
            for k, gamma_k in enumerate(cfg.dtaci_gammas):
                a_k = self._dtaci_alphas[k]
                err_sum_k = sum(1.0 if a_k > b + 1e-12 else 0.0 for b in pre_betas)
                a_new = a_k + gamma_k * (float(b_sz) * cfg.alpha - err_sum_k) * inv_sqrt_b
                self._dtaci_alphas[k] = -1.0 if a_new < -1.0 else (1.0 if a_new > 1.0 else a_new)
            self._window.push_batch(scores)

        self._compute_current_threshold()
        self.last_receipt_ = receipts[-1]
        return receipts

    def update_batch(
        self,
        nonconformity_scores: Sequence[float] | Any,
        *,
        losses: Sequence[float] | None = None,
    ) -> float:
        """Apply simultaneous causal pre-batch `q_0` online updates across a batch and return `q_hat`."""
        self.update_batch_with_receipts(nonconformity_scores, losses=losses)
        return float(self._q_current)

    def observe_feedback(
        self,
        nonconformity_scores: float | Sequence[float] | Any,
        *,
        losses: float | Sequence[float] | None = None,
    ) -> float:
        """Observe causal feedback (scalar or simultaneous batch `B`) evaluated against pre-batch `q_0`."""
        if isinstance(nonconformity_scores, (int, float, np.floating, np.integer)) and not isinstance(
            nonconformity_scores, bool
        ):
            if losses is not None and not isinstance(losses, (int, float, np.floating, np.integer)):
                raise ValueError("Scalar nonconformity_score requires scalar or None loss.")
            return self.update(float(nonconformity_scores), loss=None if losses is None else float(losses))
        if isinstance(nonconformity_scores, bool):
            raise ValueError(f"nonconformity_score must be finite, got {nonconformity_scores!r}.")
        if losses is not None and isinstance(losses, (int, float, bool, np.floating, np.integer)):
            raise ValueError("Batch nonconformity_scores requires a sequence of losses or None.")
        return self.update_batch(nonconformity_scores, losses=losses)

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_schema_version": 1,
            "config": self.config.to_dict(),
            "init_q_hat": self._init_q_hat,
            "step": self._step,
            "max_batch_size": self._max_batch_size,
            "aci_alpha_t": self._aci_alpha_t,
            "pid_err_sum": self._pid_err_sum,
            "pid_fast": self._pid_fast,
            "pid_slow": self._pid_slow,
            "has_ewma_init": self._has_ewma_init,
            "score_span": self._score_span,
            "dtaci_alphas": list(self._dtaci_alphas),
            "dtaci_weights": list(self._dtaci_weights),
            "q_current": self._q_current,
            "alpha_eff_current": self._alpha_eff_current,
            "window": self._window.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OnlineConformalController":
        ver = int(payload.get("controller_schema_version", 1))
        if ver != 1:
            raise ValueError(f"Unsupported OnlineConformalController schema version: {ver!r}")
        cfg = OnlineConformalConfig.from_dict(payload["config"])
        init_q = payload.get("init_q_hat")
        ctrl = cls(cfg, init_q_hat=float(init_q) if init_q is not None else None)
        ctrl._step = int(payload.get("step", 0))
        ctrl._max_batch_size = max(1, int(payload.get("max_batch_size", 1)))
        ctrl._aci_alpha_t = float(payload.get("aci_alpha_t", cfg.alpha))
        ctrl._pid_err_sum = float(payload.get("pid_err_sum", 0.0))
        ctrl._pid_fast = float(payload.get("pid_fast", 0.0))
        ctrl._pid_slow = float(payload.get("pid_slow", 0.0))
        ctrl._has_ewma_init = bool(payload.get("has_ewma_init", False))
        ctrl._score_span = max(1e-6, float(payload.get("score_span", 1.0)))
        ctrl._dtaci_alphas = [float(x) for x in payload.get("dtaci_alphas", [cfg.alpha] * len(cfg.dtaci_gammas))]
        ctrl._dtaci_weights = [
            float(x) for x in payload.get("dtaci_weights", [1.0 / len(cfg.dtaci_gammas)] * len(cfg.dtaci_gammas))
        ]
        ctrl._window = _FastWeightedScoreWindow.from_dict(payload["window"])
        ctrl._q_current = float(payload.get("q_current", ctrl._q_current))
        ctrl._alpha_eff_current = float(payload.get("alpha_eff_current", cfg.alpha))
        return ctrl


def _pinball_loss(residuals: np.ndarray, tau: float) -> float:
    r = np.asarray(residuals, dtype=np.float64)
    return float(np.mean(np.where(r >= 0.0, tau * r, (tau - 1.0) * r)))


def solve_pinball_regression_mm(
    phi: np.ndarray,
    scores: np.ndarray,
    tau: float,
    *,
    l2_reg: float = 0.07,
    eps_schedule: Sequence[float] = (5e-2, 1e-2, 2e-3, 4e-4),
    iters_per_stage: int = 18,
    tol: float = 1e-6,
) -> np.ndarray:
    """Solve scale-normalized L2-regularized `tau`-pinball quantile regression via Hunter-Lange MM.

    Pure NumPy (zero `scipy` imports). Column 0 of `phi` is treated as the unpenalized intercept
    to preserve the marginal KKT coverage condition.
    """
    x = np.asarray(phi, dtype=np.float64)
    y_raw = np.asarray(scores, dtype=np.float64).reshape(-1)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D design matrix phi, got shape {x.shape!r}.")
    n, d = x.shape
    if n == 0 or d == 0 or y_raw.shape[0] != n:
        raise ValueError(f"Invalid shapes phi={x.shape!r}, scores={y_raw.shape!r}.")
    if isinstance(tau, bool) or not math.isfinite(float(tau)) or not (0.0 < float(tau) < 1.0):
        raise ValueError(f"tau must lie strictly in (0, 1), got {tau!r}.")
    if isinstance(l2_reg, bool) or not math.isfinite(float(l2_reg)) or float(l2_reg) < 0.0:
        raise ValueError(f"l2_reg must be finite and >= 0, got {l2_reg!r}.")
    if isinstance(iters_per_stage, bool) or int(iters_per_stage) < 1:
        raise ValueError(f"iters_per_stage must be >= 1, got {iters_per_stage!r}.")
    if isinstance(tol, bool) or not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    if not bool(np.all(np.isfinite(x))) or not bool(np.all(np.isfinite(y_raw))):
        raise ValueError("phi and scores must all be finite.")

    q05, q95 = np.quantile(y_raw, [0.05, 0.95])
    scale = max(1e-3, float(q95 - q05))
    y = y_raw / scale

    theta = np.zeros(d, dtype=np.float64)
    theta[0] = float(np.quantile(y, float(tau)))

    reg_diag = np.full(d, float(l2_reg) * float(n), dtype=np.float64)
    reg_diag[0] = 1e-8
    reg_mat = np.diag(reg_diag)

    tau_shift = float(tau) - 0.5
    rhs_const = x.T @ np.full(n, tau_shift, dtype=np.float64)

    for eps in eps_schedule:
        eps_f = max(1e-6, float(eps))
        for _ in range(int(iters_per_stage)):
            res = y - x @ theta
            a = 0.5 / np.maximum(np.abs(res), eps_f)
            xa = x * a[:, None]
            lhs = xa.T @ x + reg_mat
            rhs = xa.T @ y + rhs_const
            try:
                theta_new = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                theta_new = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            delta = float(np.max(np.abs(theta_new - theta)))
            theta = theta_new
            if delta < tol:
                break

    return theta * scale


def _extract_prob_uncertainty_meta(probs_2d: np.ndarray) -> dict[str, np.ndarray]:
    """Extract calibration-free uncertainty signals `(top1_prob, margin, norm_entropy)` from `probs_2d`."""
    norm_p = _normalize_prob_matrix(probs_2d)
    n, k = norm_p.shape
    if k >= 2:
        part = np.partition(norm_p, k - 2, axis=1)
        top1 = part[:, -1]
        top2 = part[:, -2]
        margin = top1 - top2
        ent = -np.sum(norm_p * np.log(np.clip(norm_p, 1e-12, 1.0)), axis=1) / math.log(float(k))
    else:
        top1 = np.ones(n, dtype=np.float64)
        margin = np.ones(n, dtype=np.float64)
        ent = np.zeros(n, dtype=np.float64)
    return {
        "top1_prob": top1,
        "margin": margin,
        "norm_entropy": np.clip(ent, 0.0, 1.0),
    }


@dataclass(frozen=True)
class GroupBasisSpec:
    """Frozen calibration-derived thresholds defining interpretable overlapping groups `G(x)`."""

    feature_names: tuple[str, ...]
    cutpoints: dict[str, float]
    group_names: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "cutpoints": {k: float(v) for k, v in self.cutpoints.items()},
            "group_names": list(self.group_names),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GroupBasisSpec":
        return cls(
            feature_names=tuple(str(x) for x in payload["feature_names"]),
            cutpoints={str(k): float(v) for k, v in payload["cutpoints"].items()},
            group_names=tuple(str(x) for x in payload["group_names"]),
        )


class GroupBasisBuilder:
    """Fits interpretable overlapping group indicators `Phi(x)` strictly on calibration metadata."""

    def __init__(self, *, min_group_frac: float = 0.04, min_group_size: int = 10) -> None:
        self.min_group_frac: float = float(min_group_frac)
        self.min_group_size: int = max(2, int(min_group_size))
        self.spec_: GroupBasisSpec | None = None

    def fit(self, cal_meta: Mapping[str, np.ndarray]) -> "GroupBasisBuilder":
        cuts: dict[str, float] = {}
        n = len(next(iter(cal_meta.values())))

        def _q(key: str, q: float) -> float:
            return float(np.quantile(cal_meta[key], q))

        cuts["top1_prob_q25"] = _q("top1_prob", 0.25)
        cuts["top1_prob_q50"] = _q("top1_prob", 0.50)
        cuts["top1_prob_q75"] = _q("top1_prob", 0.75)
        cuts["margin_q25"] = _q("margin", 0.25)
        cuts["norm_entropy_q75"] = _q("norm_entropy", 0.75)

        if "length" in cal_meta:
            cuts["length_q25"] = _q("length", 0.25)
            cuts["length_q75"] = _q("length", 0.75)
        if "pred_support_count" in cal_meta:
            sc = cal_meta["pred_support_count"]
            if float(np.max(sc) - np.min(sc)) > 1.0:
                cuts["rare_cls_cut"] = _q("pred_support_count", 0.30)
                cuts["freq_cls_cut"] = _q("pred_support_count", 0.70)
        if "llm_entropy" in cal_meta:
            cuts["llm_entropy_q75"] = _q("llm_entropy", 0.75)
        if "ec_risk" in cal_meta:
            cuts["ec_risk_q75"] = _q("ec_risk", 0.75)
        if "ocr_or_stub_issue" in cal_meta and float(np.mean(cal_meta["ocr_or_stub_issue"] > 0.5)) >= 0.015:
            cuts["has_ocr_or_stub"] = 0.5
        if "oov_ratio" in cal_meta and float(np.mean(cal_meta["oov_ratio"] > 0.0)) >= self.min_group_frac:
            cuts["oov_q75"] = max(1e-6, _q("oov_ratio", 0.75))
        if "oos_prob" in cal_meta:
            cuts["oos_prob_q75"] = _q("oos_prob", 0.75)

        raw_groups = self._eval_group_dict(cal_meta, cuts)
        min_cnt = max(self.min_group_size, int(round(self.min_group_frac * n)))
        kept_groups: list[str] = []
        for gname, mask in raw_groups.items():
            cnt = int(np.sum(mask))
            if min_cnt <= cnt <= n - min_cnt:
                kept_groups.append(gname)

        feat_names = ("intercept",) + tuple(kept_groups)
        self.spec_ = GroupBasisSpec(
            feature_names=feat_names,
            cutpoints=cuts,
            group_names=tuple(kept_groups),
        )
        return self

    @staticmethod
    def _eval_group_dict(meta: Mapping[str, np.ndarray], cuts: Mapping[str, float]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        out["low_conf"] = (meta["top1_prob"] <= cuts["top1_prob_q25"]).astype(np.float64)
        out["mid_low_conf"] = (
            (meta["top1_prob"] > cuts["top1_prob_q25"]) & (meta["top1_prob"] <= cuts["top1_prob_q50"])
        ).astype(np.float64)
        out["high_conf"] = (meta["top1_prob"] >= cuts["top1_prob_q75"]).astype(np.float64)
        out["low_margin"] = (meta["margin"] <= cuts["margin_q25"]).astype(np.float64)
        out["high_entropy"] = (meta["norm_entropy"] >= cuts["norm_entropy_q75"]).astype(np.float64)

        if "length_q25" in cuts and "length" in meta:
            out["short_len"] = (meta["length"] <= cuts["length_q25"]).astype(np.float64)
            out["long_len"] = (meta["length"] >= cuts["length_q75"]).astype(np.float64)
        if "rare_cls_cut" in cuts and "pred_support_count" in meta:
            out["rare_pred_cls"] = (meta["pred_support_count"] <= cuts["rare_cls_cut"]).astype(np.float64)
            out["freq_pred_cls"] = (meta["pred_support_count"] >= cuts["freq_cls_cut"]).astype(np.float64)
        if "llm_entropy_q75" in cuts and "llm_entropy" in meta:
            out["high_llm_entropy"] = (meta["llm_entropy"] >= cuts["llm_entropy_q75"]).astype(np.float64)
        if "ec_risk_q75" in cuts and "ec_risk" in meta:
            out["high_ec_risk"] = (meta["ec_risk"] >= cuts["ec_risk_q75"]).astype(np.float64)
        if "has_ocr_or_stub" in cuts and "ocr_or_stub_issue" in meta:
            out["ocr_or_stub"] = (meta["ocr_or_stub_issue"] > 0.5).astype(np.float64)
        if "oov_q75" in cuts and "oov_ratio" in meta:
            out["high_oov"] = (meta["oov_ratio"] >= cuts["oov_q75"]).astype(np.float64)
        if "oos_prob_q75" in cuts and "oos_prob" in meta:
            out["high_oos_prob"] = (meta["oos_prob"] >= cuts["oos_prob_q75"]).astype(np.float64)
        return out

    def transform(self, meta: Mapping[str, np.ndarray], *, include_intercept: bool = True) -> np.ndarray:
        """Build design matrix `Phi(X)` of shape `[N, 1 + G]` (or `[N, G]` when `include_intercept=False`)."""
        if self.spec_ is None:
            raise RuntimeError("GroupBasisBuilder must be fitted before transform.")
        n = len(next(iter(meta.values())))
        gdict = self._eval_group_dict(meta, self.spec_.cutpoints)
        cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)] if include_intercept else []
        for gname in self.spec_.group_names:
            cols.append(gdict[gname])
        if not cols:
            return np.empty((n, 0), dtype=np.float64)
        return np.column_stack(cols)

    def group_masks(self, meta: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.spec_ is None:
            raise RuntimeError("GroupBasisBuilder must be fitted before group_masks.")
        gdict = self._eval_group_dict(meta, self.spec_.cutpoints)
        return {gname: (gdict[gname] > 0.5) for gname in self.spec_.group_names}


def _normalize_group_tags(entry: str | Sequence[str] | None) -> tuple[str, ...]:
    if entry is None:
        return ()
    if isinstance(entry, str):
        s = entry.strip()
        return (s,) if s else ()
    if isinstance(entry, bytes):
        raise TypeError("Group tag must be str or sequence of str, not bytes.")
    return tuple(dict.fromkeys(str(g).strip() for g in entry if g is not None and str(g).strip()))


def _validate_batch_groups_arg(
    groups: Sequence[str | Sequence[str] | None],
    expected_len: int,
    name: str,
) -> None:
    if isinstance(groups, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of per-item group IDs, not a single {type(groups).__name__}.")
    if len(groups) != expected_len:
        raise ValueError(f"{name} length ({len(groups)}) != input rows ({expected_len}).")


class BatchGroupConformalRouter:
    """Subgroup-conditional BatchGCP / marginally re-centered BatchMVP + optional OnlineConformalController.

    Uses pure-NumPy Hunter-Lange MM pinball regression (`BatchGCP`) with optional marginally
    re-centered multivalid patching (`BatchMVP`), operating `lac` strictly in monotone
    `-log(clip(p_y, 1e-6, 1.0))` space so high-`K` tasks never cross the `q >= 1.0` cliff.
    """

    def __init__(
        self,
        base_router: ConformalGrammarRouter | Sequence[str],
        *,
        mode: BatchGroupMode = "batch_gcp",
        online_config: OnlineConformalConfig | None = None,
        min_group_size: int = 10,
        l2_reg: float | None = None,
        mvp_n_bins: int = 4,
        mvp_max_rounds: int = 3,
        mvp_step_damp: float = 0.30,
        mvp_tol: float = 0.025,
        field_name: str = "category",
        alpha: float | None = None,
        score_mode: ScoreMode | None = None,
        max_lock_k: int | None = None,
        k_reg: int | None = None,
        lam: float | None = None,
        allow_empty: bool | None = None,
    ) -> None:
        if mode not in ("batch_gcp", "batch_mvp"):
            raise ValueError(f"Unsupported BatchGroupConformalRouter mode={mode!r}; choose 'batch_gcp' or 'batch_mvp'.")
        if isinstance(min_group_size, bool) or int(min_group_size) < 2:
            raise ValueError(f"min_group_size must be >= 2, got {min_group_size!r}.")
        if l2_reg is not None and (isinstance(l2_reg, bool) or not math.isfinite(float(l2_reg)) or float(l2_reg) < 0.0):
            raise ValueError(f"l2_reg must be finite and >= 0 (or None), got {l2_reg!r}.")
        if isinstance(mvp_n_bins, bool) or int(mvp_n_bins) < 0:
            raise ValueError(f"mvp_n_bins must be >= 0, got {mvp_n_bins!r}.")
        if isinstance(mvp_max_rounds, bool) or int(mvp_max_rounds) < 0:
            raise ValueError(f"mvp_max_rounds must be >= 0, got {mvp_max_rounds!r}.")
        if (
            isinstance(mvp_step_damp, bool)
            or not math.isfinite(float(mvp_step_damp))
            or not (0.0 < float(mvp_step_damp) <= 1.0)
        ):
            raise ValueError(f"mvp_step_damp must lie in (0, 1], got {mvp_step_damp!r}.")
        if isinstance(mvp_tol, bool) or not math.isfinite(float(mvp_tol)) or float(mvp_tol) < 0.0:
            raise ValueError(f"mvp_tol must be finite and >= 0, got {mvp_tol!r}.")
        if online_config is not None and not isinstance(online_config, OnlineConformalConfig):
            raise TypeError(f"online_config must be OnlineConformalConfig or None, got {type(online_config).__name__}.")

        if isinstance(base_router, ConformalGrammarRouter):
            eff_alpha = base_router.alpha if alpha is None else float(alpha)
            eff_score_mode: ScoreMode = base_router.score_mode if score_mode is None else score_mode
            eff_max_lock_k = base_router.max_lock_k if max_lock_k is None else int(max_lock_k)
            eff_k_reg = base_router.k_reg if k_reg is None else int(k_reg)
            eff_lam = base_router.lam if lam is None else float(lam)
            eff_allow_empty = base_router.allow_empty if allow_empty is None else bool(allow_empty)
            if (
                eff_alpha == base_router.alpha
                and eff_score_mode == base_router.score_mode
                and eff_max_lock_k == base_router.max_lock_k
                and eff_k_reg == base_router.k_reg
                and eff_lam == base_router.lam
                and eff_allow_empty == base_router.allow_empty
            ):
                self.base_router: ConformalGrammarRouter = base_router
            else:
                self.base_router = ConformalGrammarRouter(
                    base_router.labels,
                    field_name=base_router.field_name,
                    alpha=eff_alpha,
                    score_mode=eff_score_mode,
                    max_lock_k=eff_max_lock_k,
                    k_reg=eff_k_reg,
                    lam=eff_lam,
                    allow_empty=eff_allow_empty,
                    q_hat=base_router.q_hat if eff_score_mode == base_router.score_mode else None,
                    n_cal=base_router.n_cal,
                )
            self.labels: tuple[str, ...] = self.base_router.labels
            self.field_name: str = self.base_router.field_name
            self.alpha: float = self.base_router.alpha
            self.score_mode: ScoreMode = self.base_router.score_mode
            self.max_lock_k: int = self.base_router.max_lock_k
            self.k_reg: int = self.base_router.k_reg
            self.lam: float = self.base_router.lam
            self.allow_empty: bool = self.base_router.allow_empty
        else:
            if isinstance(base_router, (str, bytes)):
                raise TypeError("base_router must be a ConformalGrammarRouter or a sequence of label strings.")
            self.base_router = ConformalGrammarRouter(
                base_router,
                field_name=field_name,
                alpha=0.05 if alpha is None else float(alpha),
                score_mode="lac" if score_mode is None else score_mode,
                max_lock_k=4 if max_lock_k is None else int(max_lock_k),
                k_reg=4 if k_reg is None else int(k_reg),
                lam=0.05 if lam is None else float(lam),
                allow_empty=True if allow_empty is None else bool(allow_empty),
            )
            self.labels = self.base_router.labels
            self.field_name = self.base_router.field_name
            self.alpha = self.base_router.alpha
            self.score_mode = self.base_router.score_mode
            self.max_lock_k = self.base_router.max_lock_k
            self.k_reg = self.base_router.k_reg
            self.lam = self.base_router.lam
            self.allow_empty = self.base_router.allow_empty

        if online_config is not None and abs(float(online_config.alpha) - self.alpha) > 1e-12:
            raise ValueError(
                f"online_config.alpha ({online_config.alpha}) must match BatchGroupConformalRouter alpha ({self.alpha})."
            )

        self._label_to_idx: dict[str, int] = {lbl: idx for idx, lbl in enumerate(self.labels)}
        self.mode: BatchGroupMode = mode
        self.online_config: OnlineConformalConfig | None = online_config
        self.online_controller: OnlineConformalController | None = (
            OnlineConformalController(online_config) if online_config is not None else None
        )
        self.min_group_size: int = int(min_group_size)
        self.l2_reg: float | None = float(l2_reg) if l2_reg is not None else None
        self.mvp_n_bins: int = int(mvp_n_bins)
        self.mvp_max_rounds: int = int(mvp_max_rounds)
        self.mvp_step_damp: float = float(mvp_step_damp)
        self.mvp_tol: float = float(mvp_tol)

        # Fitted state
        self.theta_: np.ndarray | None = None
        self.bounds_: tuple[float, float] = (0.0, _LAC_MAX_SMOOTH if self.score_mode == "lac" else 1.0)
        self.mvp_bin_edges_: np.ndarray | None = None
        self.mvp_patches_: list[tuple[int, int, float]] = []
        self.marginal_shift_: float = 0.0
        self.group_names_: tuple[str, ...] = ()
        self._group_to_col: dict[str, int] = {}
        self.prob_basis_: GroupBasisBuilder | None = None
        self.fit_info_: dict[str, Any] = {}

    def _smooth_to_raw_q(self, q_smooth: float) -> float:
        if self.score_mode == "lac":
            return smooth_lac_to_raw_q(q_smooth)
        return float(q_smooth)

    def _raw_to_smooth_q(self, q_raw: float) -> float:
        if self.score_mode == "lac":
            return raw_lac_to_smooth_q(q_raw)
        return float(q_raw)

    def fit_scores(
        self,
        cal_true_scores: Sequence[float] | Any,
        cal_phi: np.ndarray,
    ) -> "BatchGroupConformalRouter":
        """Fit BatchGCP / two-sided BatchMVP directly on smooth calibration scores and design matrix `cal_phi`."""
        y_cal_s = np.asarray(cal_true_scores, dtype=np.float64).reshape(-1)
        phi = np.asarray(cal_phi, dtype=np.float64)
        if phi.ndim != 2:
            raise ValueError(f"Expected 2D cal_phi, got shape {phi.shape!r}.")
        n, d = phi.shape
        if n == 0 or d == 0 or y_cal_s.shape[0] != n:
            raise ValueError(f"cal_true_scores ({y_cal_s.shape[0]}) != cal_phi rows ({n}).")

        target = 1.0 - self.alpha
        tau_fs = min(1.0 - 1e-6, float(math.ceil((n + 1) * target)) / float(n))

        if self.l2_reg is None:
            max_active = float(np.max(np.sum(np.abs(phi[:, 1:]), axis=1))) if d > 1 else 0.0
            eff_l2 = 1e-4 if max_active <= 1.0 + 1e-9 else 0.07
        else:
            eff_l2 = float(self.l2_reg)

        if n >= 2:
            self.theta_ = solve_pinball_regression_mm(phi, y_cal_s, tau_fs, l2_reg=eff_l2)
        else:
            theta_only = np.zeros(d, dtype=np.float64)
            theta_only[0] = float(y_cal_s[0])
            self.theta_ = theta_only

        q_static = split_conformal_quantile(y_cal_s, alpha=self.alpha)
        s_lo = float(np.min(y_cal_s))
        y_max = float(np.max(y_cal_s))
        s_hi_cands: list[float] = [
            float(q_static) if math.isfinite(q_static) else y_max,
            float(np.quantile(y_cal_s, min(1.0 - 1e-6, 1.0 - 0.35 * self.alpha))),
        ]
        for j in range(1, d):
            g_mask = phi[:, j] > 0.5
            if int(np.sum(g_mask)) >= self.min_group_size:
                y_g = y_cal_s[g_mask]
                q_g = split_conformal_quantile(y_g, alpha=self.alpha)
                s_hi_cands.append(float(q_g) if math.isfinite(q_g) else float(np.max(y_g)))
                s_hi_cands.append(float(np.quantile(y_g, min(1.0 - 1e-6, 1.0 - 0.35 * self.alpha))))
        s_hi = min(y_max, max(s_hi_cands))
        self.bounds_ = (s_lo, s_hi)

        self.mvp_patches_ = []
        self.mvp_bin_edges_ = None
        self.marginal_shift_ = 0.0

        q_work = np.clip(phi @ self.theta_, s_lo, s_hi)
        if self.mode == "batch_mvp":
            if self.mvp_n_bins >= 2:
                qs = np.linspace(0.0, 1.0, self.mvp_n_bins + 1)[1:-1]
                self.mvp_bin_edges_ = np.unique(np.quantile(q_work, qs))
            else:
                self.mvp_bin_edges_ = np.empty(0, dtype=np.float64)

            min_cnt = (
                max(self.min_group_size, min(18, int(round(0.05 * n))))
                if n >= 40
                else max(self.min_group_size, int(round(0.05 * n)))
            )
            q_level_target = min(1.0 - 1e-6, target)
            for _ in range(self.mvp_max_rounds):
                best_err = self.mvp_tol
                best_patch: tuple[int, int, float] | None = None

                # Subgroup multivalidity patches (j >= 1)
                for j in range(1, d):
                    mask = phi[:, j] > 0.5
                    cnt = int(np.sum(mask))
                    if cnt < min_cnt:
                        continue
                    cov_g = float(np.mean(y_cal_s[mask] <= q_work[mask] + 1e-12))
                    err_g = target - cov_g
                    if err_g > best_err:
                        res_g = y_cal_s[mask] - q_work[mask]
                        q_del = float(np.quantile(res_g, q_level_target))
                        eff_damp = max(self.mvp_step_damp, 0.70) if err_g > 0.10 else self.mvp_step_damp
                        step = eff_damp * max(0.0, q_del)
                        if step > 1e-6:
                            q_cand = np.clip(np.where(mask, q_work + step, q_work), s_lo, s_hi)
                            if float(np.max(np.abs(q_cand - q_work))) > 1e-6:
                                best_err = err_g
                                best_patch = (j, -1, step)

                # Threshold-level bucket patches (multivalidity over level sets)
                if self.mvp_bin_edges_.size > 0:
                    bins = np.digitize(q_work, self.mvp_bin_edges_)
                    for b in range(int(self.mvp_bin_edges_.size) + 1):
                        mask = bins == b
                        cnt = int(np.sum(mask))
                        if cnt < min_cnt:
                            continue
                        cov_b = float(np.mean(y_cal_s[mask] <= q_work[mask] + 1e-12))
                        err_b = target - cov_b
                        if err_b > best_err + 0.01:
                            res_b = y_cal_s[mask] - q_work[mask]
                            q_del = float(np.quantile(res_b, q_level_target))
                            step = self.mvp_step_damp * max(0.0, q_del)
                            if step > 1e-6:
                                q_cand = np.clip(np.where(mask, q_work + step, q_work), s_lo, s_hi)
                                if float(np.max(np.abs(q_cand - q_work))) > 1e-6:
                                    best_err = err_b
                                    best_patch = (-1, b, step)

                if best_patch is None:
                    break
                g_col, b_idx, delta = best_patch
                if g_col >= 0:
                    q_work = np.clip(np.where(phi[:, g_col] > 0.5, q_work + delta, q_work), s_lo, s_hi)
                else:
                    bins = np.digitize(q_work, self.mvp_bin_edges_)
                    q_work = np.clip(np.where(bins == b_idx, q_work + delta, q_work), s_lo, s_hi)
                self.mvp_patches_.append(best_patch)

            # Two-sided marginal intercept re-centering (G_0 = all data) so positive group patches
            # do not inflate marginal set sizes and under-covered fits re-center onto tau_fs.
            cal_cov = float(np.mean(y_cal_s <= q_work + 1e-12))
            if cal_cov > tau_fs + 0.008:
                q_res = float(np.quantile(y_cal_s - q_work, tau_fs))
                if q_res < 0.0:
                    self.marginal_shift_ = 0.65 * q_res
            elif cal_cov < tau_fs - 0.005:
                q_res = float(np.quantile(y_cal_s - q_work, tau_fs))
                if q_res > 0.0:
                    self.marginal_shift_ = 0.65 * q_res

        q_base_cal = self.predict_thresholds(phi, include_online=False)
        if self.online_controller is not None:
            self.online_controller.fit_initial(y_cal_s - q_base_cal)

        self.fit_info_ = {
            "n_cal": n,
            "n_features": d,
            "mode": self.mode,
            "score_mode": self.score_mode,
            "eff_l2_reg": eff_l2,
            "pinball_loss_cal": round(_pinball_loss(y_cal_s - q_base_cal, target), 6),
            "n_mvp_patches": len(self.mvp_patches_),
            "marginal_shift": round(self.marginal_shift_, 6),
            "cal_bounds": [round(s_lo, 5), round(s_hi, 5)],
            "cal_in_sample_coverage": round(float(np.mean(y_cal_s <= q_base_cal + 1e-12)), 4),
            "named_groups": list(self.group_names_),
            "uses_prob_groups": self.prob_basis_ is not None,
        }
        return self

    def fit_phi(
        self,
        cal_probs: Sequence[Sequence[float]] | Any,
        cal_labels: Sequence[int | str],
        cal_phi: np.ndarray,
    ) -> "BatchGroupConformalRouter":
        """Fit BatchGCP / BatchMVP from probability matrix, labels, and explicit design matrix `cal_phi`."""
        self.group_names_ = ()
        self._group_to_col = {}
        self.prob_basis_ = None
        norm_p = _normalize_prob_matrix(cal_probs, n_classes=len(self.labels))
        y_idx = np.asarray(self.base_router._resolve_label_indices(cal_labels), dtype=np.int64)
        if norm_p.shape[0] != y_idx.shape[0]:
            raise ValueError(f"cal_probs rows ({norm_p.shape[0]}) != cal_labels ({y_idx.shape[0]}).")
        smat = compute_smooth_score_matrix(norm_p, score_mode=self.score_mode, k_reg=self.k_reg, lam=self.lam)
        cal_true = smat[np.arange(y_idx.shape[0]), y_idx]
        return self.fit_scores(cal_true, cal_phi)

    def fit_groups(
        self,
        cal_probs: Sequence[Sequence[float]] | Any,
        cal_labels: Sequence[int | str],
        cal_groups: Sequence[str | Sequence[str] | None] | None = None,
        *,
        include_prob_groups: bool | None = None,
    ) -> "BatchGroupConformalRouter":
        """Fit BatchGCP / BatchMVP on named (single or overlapping) groups and/or probability-uncertainty groups."""
        norm_p = _normalize_prob_matrix(cal_probs, n_classes=len(self.labels))
        y_idx = np.asarray(self.base_router._resolve_label_indices(cal_labels), dtype=np.int64)
        n = int(norm_p.shape[0])
        if n == 0 or y_idx.shape[0] != n:
            raise ValueError(f"cal_probs rows ({n}) != cal_labels ({y_idx.shape[0]}).")
        if cal_groups is not None:
            _validate_batch_groups_arg(cal_groups, n, "cal_groups")

        named_tags_per_row: list[tuple[str, ...]] = []
        kept_named: list[str] = []
        if cal_groups is not None:
            counts: dict[str, int] = {}
            for entry in cal_groups:
                tags = _normalize_group_tags(entry)
                named_tags_per_row.append(tags)
                for tag in tags:
                    counts[tag] = counts.get(tag, 0) + 1
            for tag in sorted(counts):
                cnt = counts[tag]
                if self.min_group_size <= cnt <= n - self.min_group_size:
                    kept_named.append(tag)

        self.group_names_ = tuple(kept_named)
        self._group_to_col = {g: idx + 1 for idx, g in enumerate(self.group_names_)}

        use_prob = (
            bool(include_prob_groups)
            if include_prob_groups is not None
            else (cal_groups is None or len(kept_named) == 0)
        )
        cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
        if kept_named:
            g_mat = np.zeros((n, len(kept_named)), dtype=np.float64)
            col_map = {g: i for i, g in enumerate(kept_named)}
            for row_i, tags in enumerate(named_tags_per_row):
                for tag in tags:
                    ci = col_map.get(tag)
                    if ci is not None:
                        g_mat[row_i, ci] = 1.0
            cols.append(g_mat)

        if use_prob:
            prob_meta = _extract_prob_uncertainty_meta(norm_p)
            basis = GroupBasisBuilder(
                min_group_frac=max(0.02, min(0.06, float(self.min_group_size) / float(max(1, n)))),
                min_group_size=self.min_group_size,
            ).fit(prob_meta)
            self.prob_basis_ = basis
            p_mat = basis.transform(prob_meta, include_intercept=False)
            if p_mat.shape[1] > 0:
                cols.append(p_mat)
        else:
            self.prob_basis_ = None

        cal_phi = np.column_stack(cols) if len(cols) > 1 else cols[0][:, None]
        smat = compute_smooth_score_matrix(norm_p, score_mode=self.score_mode, k_reg=self.k_reg, lam=self.lam)
        cal_true = smat[np.arange(n), y_idx]
        return self.fit_scores(cal_true, cal_phi)

    def _build_phi_for_inputs(
        self,
        n: int,
        *,
        probs_2d: np.ndarray | None = None,
        groups: Sequence[str | Sequence[str] | None] | None = None,
    ) -> np.ndarray:
        if groups is not None:
            _validate_batch_groups_arg(groups, n, "groups")
        cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
        if self.group_names_:
            g_mat = np.zeros((n, len(self.group_names_)), dtype=np.float64)
            if groups is not None:
                col_map = {g: i for i, g in enumerate(self.group_names_)}
                for row_i, entry in enumerate(groups):
                    for tag in _normalize_group_tags(entry):
                        ci = col_map.get(tag)
                        if ci is not None:
                            g_mat[row_i, ci] = 1.0
            cols.append(g_mat)
        if self.prob_basis_ is not None and self.prob_basis_.spec_ is not None:
            n_pcols = len(self.prob_basis_.spec_.group_names)
            if n_pcols > 0:
                if probs_2d is not None:
                    p_meta = _extract_prob_uncertainty_meta(probs_2d)
                    cols.append(self.prob_basis_.transform(p_meta, include_intercept=False))
                else:
                    cols.append(np.zeros((n, n_pcols), dtype=np.float64))
        return np.column_stack(cols) if len(cols) > 1 else cols[0][:, None]

    def predict_thresholds(
        self,
        phi: np.ndarray,
        *,
        include_online: bool = True,
    ) -> np.ndarray:
        """Predict per-item thresholds `q(x_i)` in smooth score space (`O(N * d)` dot product)."""
        if self.theta_ is None:
            raise RuntimeError("BatchGroupConformalRouter must be fitted before prediction.")
        x = np.asarray(phi, dtype=np.float64)
        was_1d = x.ndim == 1
        mat = x[None, :] if was_1d else x
        s_lo, s_hi = self.bounds_
        q = np.clip(mat @ self.theta_, s_lo, s_hi)
        if self.mvp_patches_:
            for g_col, b_idx, delta in self.mvp_patches_:
                if g_col >= 0:
                    q = np.clip(np.where(mat[:, g_col] > 0.5, q + delta, q), s_lo, s_hi)
                elif self.mvp_bin_edges_ is not None:
                    bins = np.digitize(q, self.mvp_bin_edges_)
                    q = np.clip(np.where(bins == b_idx, q + delta, q), s_lo, s_hi)
        if self.marginal_shift_ != 0.0:
            q = np.clip(q + self.marginal_shift_, s_lo, s_hi)
        if include_online and self.online_controller is not None:
            q = q + float(self.online_controller.predict_threshold())
        return q[0:1] if was_1d else q

    def effective_q_hat(
        self,
        group_id: str | Sequence[str] | None = None,
        *,
        probs_1d: Sequence[float] | Any | None = None,
        space: Literal["raw", "smooth"] = "raw",
    ) -> float:
        """Return effective threshold for one input (`space='raw'` plugs directly into `ConformalGrammarRouter`)."""
        if self.theta_ is None:
            if self.online_controller is not None:
                q_sm = self.online_controller.predict_threshold()
                return self._smooth_to_raw_q(q_sm) if space == "raw" else float(q_sm)
            if self.base_router.q_hat is None:
                raise RuntimeError("BatchGroupConformalRouter must be fitted before querying effective_q_hat.")
            return float(self.base_router.q_hat) if space == "raw" else self._raw_to_smooth_q(self.base_router.q_hat)

        p2d = None if probs_1d is None else _normalize_prob_matrix(probs_1d)
        phi = self._build_phi_for_inputs(1, probs_2d=p2d, groups=[group_id])
        q_sm = float(self.predict_thresholds(phi, include_online=True)[0])
        return self._smooth_to_raw_q(q_sm) if space == "raw" else q_sm

    def effective_q_hats(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        *,
        groups: Sequence[str | Sequence[str] | None] | None = None,
        phi: np.ndarray | None = None,
        space: Literal["raw", "smooth"] = "raw",
    ) -> list[float]:
        """Vectorized effective thresholds across a batch of inputs."""
        norm_p = _normalize_prob_matrix(probs_2d)
        n = int(norm_p.shape[0])
        if groups is not None:
            _validate_batch_groups_arg(groups, n, "groups")
        if self.theta_ is None:
            q_val = self.effective_q_hat(space=space)
            return [q_val] * n
        mat = phi if phi is not None else self._build_phi_for_inputs(n, probs_2d=norm_p, groups=groups)
        q_arr = self.predict_thresholds(mat, include_online=True)
        if space == "raw":
            return [self._smooth_to_raw_q(float(qv)) for qv in q_arr.tolist()]
        return [float(qv) for qv in q_arr.tolist()]

    def route_one(
        self,
        probs_1d: Sequence[float] | Any,
        *,
        group_id: str | Sequence[str] | None = None,
        phi_1d: np.ndarray | None = None,
    ) -> CroqDecision:
        """Route one probability vector using group-conditional + optional online threshold."""
        if phi_1d is not None:
            q_sm = float(self.predict_thresholds(np.asarray(phi_1d, dtype=np.float64), include_online=True)[0])
            q_raw = self._smooth_to_raw_q(q_sm)
        else:
            q_raw = self.effective_q_hat(group_id=group_id, probs_1d=probs_1d, space="raw")
        return self.base_router.route_one(probs_1d, q_hat_override=q_raw)

    def route_batch(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        *,
        groups: Sequence[str | Sequence[str] | None] | None = None,
        phi: np.ndarray | None = None,
    ) -> list[CroqDecision]:
        """Route a 2D probability matrix into per-item `CroqDecision` records."""
        norm_p = _normalize_prob_matrix(probs_2d, n_classes=len(self.labels))
        q_raws = self.effective_q_hats(norm_p, groups=groups, phi=phi, space="raw")
        return self.base_router.route_batch(norm_p, q_hat_overrides=q_raws)

    def route_with_thresholds(
        self,
        probs: Sequence[Sequence[float]] | Any,
        thresholds_smooth: Sequence[float] | Any,
    ) -> list[CroqDecision]:
        """Convert explicit smooth-space per-item thresholds and probabilities into `CroqDecision` records."""
        norm_p = _normalize_prob_matrix(probs, n_classes=len(self.labels))
        q_arr = np.asarray(thresholds_smooth, dtype=np.float64).reshape(-1)
        if q_arr.shape[0] != norm_p.shape[0]:
            raise ValueError(f"probs rows ({norm_p.shape[0]}) != thresholds ({q_arr.shape[0]}).")
        q_raws = [self._smooth_to_raw_q(float(qv)) for qv in q_arr.tolist()]
        return self.base_router.route_batch(norm_p, q_hat_overrides=q_raws)

    def update_online(
        self,
        probs_1d: Sequence[float] | Any,
        true_label: int | str,
        *,
        group_id: str | Sequence[str] | None = None,
        phi_1d: np.ndarray | None = None,
        loss: float | None = None,
    ) -> float:
        """Advance the attached `OnlineConformalController` causally on one verified observation."""
        if self.online_controller is None:
            raise RuntimeError(
                "OnlineConformalController is not configured on this BatchGroupConformalRouter; "
                "pass online_config=OnlineConformalConfig(...)."
            )
        yi = self.base_router._resolve_label_indices([true_label])[0]
        s_true = _single_row_smooth_score(
            probs_1d,
            yi,
            n_classes=len(self.labels),
            score_mode=self.score_mode,
            k_reg=self.k_reg,
            lam=self.lam,
        )
        if self.theta_ is not None:
            if phi_1d is not None:
                mat = np.asarray(phi_1d, dtype=np.float64)
            else:
                p2d = _normalize_prob_matrix(probs_1d, n_classes=len(self.labels))
                mat = self._build_phi_for_inputs(1, probs_2d=p2d, groups=[group_id])
            q_base = float(self.predict_thresholds(mat, include_online=False)[0])
        else:
            q_base = 0.0

        self.online_controller.update(s_true - q_base, loss=loss)
        if phi_1d is not None and self.theta_ is not None:
            q_sm = float(self.predict_thresholds(np.asarray(phi_1d, dtype=np.float64), include_online=True)[0])
            return self._smooth_to_raw_q(q_sm)
        return self.effective_q_hat(group_id=group_id, probs_1d=probs_1d, space="raw")

    def update_online_batch(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        true_labels: Sequence[int | str],
        *,
        groups: Sequence[str | Sequence[str] | None] | None = None,
        phi: np.ndarray | None = None,
        losses: Sequence[float] | None = None,
    ) -> float:
        """Advance the attached `OnlineConformalController` simultaneously against pre-batch `q_0`."""
        if self.online_controller is None:
            raise RuntimeError(
                "OnlineConformalController is not configured on this BatchGroupConformalRouter; "
                "pass online_config=OnlineConformalConfig(...)."
            )
        if isinstance(true_labels, (str, bytes)):
            raise TypeError(
                f"true_labels must be a sequence of labels, not a single {type(true_labels).__name__}."
            )
        rows_raw = probs_2d.tolist() if hasattr(probs_2d, "tolist") else list(probs_2d)
        n = len(rows_raw)
        if len(true_labels) != n:
            raise ValueError(f"probs_2d rows ({n}) != true_labels ({len(true_labels)}).")
        if groups is not None:
            _validate_batch_groups_arg(groups, n, "groups")
        if losses is not None and len(losses) != n:
            raise ValueError(f"losses length ({len(losses)}) != probs_2d rows ({n}).")
        if n == 0:
            return self.effective_q_hat(space="raw")

        norm_p = _normalize_prob_matrix(rows_raw, n_classes=len(self.labels))
        y_idx = np.asarray(self.base_router._resolve_label_indices(true_labels), dtype=np.int64)
        smat = compute_smooth_score_matrix(
            norm_p, score_mode=self.score_mode, k_reg=self.k_reg, lam=self.lam
        )
        s_true = smat[np.arange(n), y_idx]
        if self.theta_ is not None:
            mat = (
                np.asarray(phi, dtype=np.float64)
                if phi is not None
                else self._build_phi_for_inputs(n, probs_2d=norm_p, groups=groups)
            )
            q_base = self.predict_thresholds(mat, include_online=False)
        else:
            q_base = np.zeros(n, dtype=np.float64)

        self.online_controller.observe_feedback((s_true - q_base).tolist(), losses=losses)
        return self.effective_q_hat(space="raw")

    observe_feedback = update_online_batch

    def evaluate_groups(
        self,
        probs_2d: Sequence[Sequence[float]] | Any,
        labels: Sequence[int | str],
        groups: Sequence[str | Sequence[str] | None],
        *,
        phi: np.ndarray | None = None,
        min_eval_group_size: int = 1,
    ) -> dict[str, Any]:
        """Evaluate overall and per-subgroup empirical coverage, worst-group violation, and set sizes."""
        if isinstance(groups, (str, bytes)):
            raise TypeError(f"groups must be a sequence of per-item group IDs, not a single {type(groups).__name__}.")
        if isinstance(labels, (str, bytes)):
            raise TypeError(f"labels must be a sequence of labels, not a single {type(labels).__name__}.")
        rows_raw = probs_2d.tolist() if hasattr(probs_2d, "tolist") else list(probs_2d)
        target = 1.0 - self.alpha
        if len(rows_raw) == 0:
            if len(labels) != 0 or len(groups) != 0:
                raise ValueError(f"Mismatched lengths: probs=0, labels={len(labels)}, groups={len(groups)}.")
            return {
                "n": 0,
                "empirical_coverage": 0.0,
                "target_coverage": round(target, 6),
                "mean_set_size": 0.0,
                "singleton_rate": 0.0,
                "compact_rate": 0.0,
                "open_fallback_rate": 0.0,
                "worst_group_violation": 0.0,
                "worst_group_name": None,
                "per_group": {},
            }

        norm_p = _normalize_prob_matrix(rows_raw, n_classes=len(self.labels))
        y_idx = self.base_router._resolve_label_indices(labels)
        n = int(norm_p.shape[0])
        if len(y_idx) != n or len(groups) != n:
            raise ValueError(f"Mismatched lengths: probs={n}, labels={len(y_idx)}, groups={len(groups)}.")

        decs = self.route_batch(norm_p, groups=groups, phi=phi)
        covered_arr = np.array(
            [1.0 if self.labels[yi] in dec.allowed_set else 0.0 for dec, yi in zip(decs, y_idx)],
            dtype=np.float64,
        )
        sizes_arr = np.array([dec.set_size for dec in decs], dtype=np.float64)
        singletons = sum(1 for d in decs if d.lock_type == "singleton")
        compacts = sum(1 for d in decs if d.lock_type == "compact_set")
        opens = n - singletons - compacts

        group_indices: dict[str, list[int]] = {}
        for i, entry in enumerate(groups):
            for tag in _normalize_group_tags(entry):
                group_indices.setdefault(tag, []).append(i)

        per_group: dict[str, dict[str, Any]] = {}
        worst_viol = 0.0
        worst_name: str | None = None
        for gname in sorted(group_indices):
            idxs = group_indices[gname]
            if len(idxs) < int(min_eval_group_size):
                continue
            g_cov = float(np.mean(covered_arr[idxs]))
            g_viol = max(0.0, target - g_cov)
            g_sz = float(np.mean(sizes_arr[idxs]))
            per_group[gname] = {
                "n": len(idxs),
                "coverage": round(g_cov, 6),
                "violation": round(g_viol, 6),
                "mean_set_size": round(g_sz, 4),
            }
            if g_viol > worst_viol:
                worst_viol = g_viol
                worst_name = gname

        return {
            "n": n,
            "empirical_coverage": round(float(np.mean(covered_arr)), 6),
            "target_coverage": round(target, 6),
            "mean_set_size": round(float(np.mean(sizes_arr)), 4),
            "singleton_rate": round(singletons / n, 6),
            "compact_rate": round((singletons + compacts) / n, 6),
            "open_fallback_rate": round(opens / n, 6),
            "worst_group_violation": round(worst_viol, 6),
            "worst_group_name": worst_name,
            "per_group": per_group,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_router_schema_version": 1,
            "base_router": self.base_router.to_dict(),
            "mode": self.mode,
            "alpha": self.alpha,
            "score_mode": self.score_mode,
            "max_lock_k": self.max_lock_k,
            "k_reg": self.k_reg,
            "lam": self.lam,
            "allow_empty": self.allow_empty,
            "min_group_size": self.min_group_size,
            "l2_reg": float(self.l2_reg) if self.l2_reg is not None else None,
            "mvp_n_bins": self.mvp_n_bins,
            "mvp_max_rounds": self.mvp_max_rounds,
            "mvp_step_damp": self.mvp_step_damp,
            "mvp_tol": self.mvp_tol,
            "theta": self.theta_.tolist() if self.theta_ is not None else None,
            "bounds": [float(self.bounds_[0]), float(self.bounds_[1])],
            "mvp_bin_edges": self.mvp_bin_edges_.tolist() if self.mvp_bin_edges_ is not None else None,
            "mvp_patches": [[int(g), int(b), float(d)] for g, b, d in self.mvp_patches_],
            "marginal_shift": float(self.marginal_shift_),
            "group_names": list(self.group_names_),
            "prob_basis_spec": (
                self.prob_basis_.spec_.to_dict()
                if (self.prob_basis_ is not None and self.prob_basis_.spec_ is not None)
                else None
            ),
            "online_controller": self.online_controller.to_dict() if self.online_controller is not None else None,
            "fit_info": dict(self.fit_info_),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BatchGroupConformalRouter":
        ver = int(payload.get("group_router_schema_version", 1))
        if ver != 1:
            raise ValueError(f"Unsupported BatchGroupConformalRouter schema version: {ver!r}")
        base = ConformalGrammarRouter.from_dict(payload["base_router"])
        online_raw = payload.get("online_controller")
        online_ctrl = OnlineConformalController.from_dict(online_raw) if online_raw is not None else None
        l2_raw = payload.get("l2_reg")
        router = cls(
            base,
            mode=payload.get("mode", "batch_gcp"),
            online_config=online_ctrl.config if online_ctrl is not None else None,
            min_group_size=int(payload.get("min_group_size", 10)),
            l2_reg=float(l2_raw) if l2_raw is not None else None,
            mvp_n_bins=int(payload.get("mvp_n_bins", 4)),
            mvp_max_rounds=int(payload.get("mvp_max_rounds", 3)),
            mvp_step_damp=float(payload.get("mvp_step_damp", 0.30)),
            mvp_tol=float(payload.get("mvp_tol", 0.025)),
            alpha=float(payload.get("alpha", base.alpha)),
            score_mode=payload.get("score_mode", base.score_mode),
            max_lock_k=int(payload.get("max_lock_k", base.max_lock_k)),
            k_reg=int(payload.get("k_reg", base.k_reg)),
            lam=float(payload.get("lam", base.lam)),
            allow_empty=bool(payload.get("allow_empty", base.allow_empty)),
        )
        router.online_controller = online_ctrl
        theta_raw = payload.get("theta")
        router.theta_ = np.asarray(theta_raw, dtype=np.float64) if theta_raw is not None else None
        b_raw = payload.get("bounds")
        if b_raw is not None:
            router.bounds_ = (float(b_raw[0]), float(b_raw[1]))
        edges_raw = payload.get("mvp_bin_edges")
        router.mvp_bin_edges_ = np.asarray(edges_raw, dtype=np.float64) if edges_raw is not None else None
        router.mvp_patches_ = [(int(g), int(b), float(d)) for g, b, d in payload.get("mvp_patches", ())]
        router.marginal_shift_ = float(payload.get("marginal_shift", 0.0))
        router.group_names_ = tuple(str(g) for g in payload.get("group_names", ()))
        router._group_to_col = {g: idx + 1 for idx, g in enumerate(router.group_names_)}
        pb_raw = payload.get("prob_basis_spec")
        if pb_raw is not None:
            pb = GroupBasisBuilder(min_group_size=router.min_group_size)
            pb.spec_ = GroupBasisSpec.from_dict(pb_raw)
            router.prob_basis_ = pb
        router.fit_info_ = dict(payload.get("fit_info") or {})
        return router


from fast_shared._selective_risk import (
    DEFAULT_DKW_DELTA,
    DEFAULT_FIT_GRID_QUANTILES,
    SelectiveRiskCalibration,
    SelectiveRiskGuarantee,
    SelectiveRiskMethod,
    ThresholdKind,
    VALID_SELECTIVE_RISK_GUARANTEES,
    VALID_SELECTIVE_RISK_METHODS,
    VALID_THRESHOLD_KINDS,
    binom_cdf_le,
    build_fit_candidate_thresholds,
    calibrate_scrc_i_dkw,
    calibrate_scrc_pac,
    calibrate_scrc_pac_dkw,
    calibrate_split_crc,
    clopper_pearson_ucb,
    dkw_epsilon,
    dkw_epsilon_onesided,
    hoeffding_kl_ucb,
)


__all__ = [
    "BatchGroupConformalRouter",
    "BatchGroupMode",
    "ConformalGrammarRouter",
    "CroqDecision",
    "CroqRouter",
    "DEFAULT_DKW_DELTA",
    "DEFAULT_FIT_GRID_QUANTILES",
    "GroupBasisBuilder",
    "GroupBasisSpec",
    "GroupConformalMode",
    "LockType",
    "OnlineConformalConfig",
    "OnlineConformalController",
    "OnlineControlMode",
    "OnlineStepReceipt",
    "ScoreMode",
    "SelectiveRiskCalibration",
    "SelectiveRiskGuarantee",
    "SelectiveRiskMethod",
    "ThresholdKind",
    "VALID_GROUP_CONFORMAL_MODES",
    "VALID_ONLINE_CONTROL_MODES",
    "VALID_SCORE_MODES",
    "VALID_SELECTIVE_RISK_GUARANTEES",
    "VALID_SELECTIVE_RISK_METHODS",
    "VALID_THRESHOLD_KINDS",
    "binom_cdf_le",
    "build_enum_locked_schema",
    "build_fit_candidate_thresholds",
    "calibrate_scrc_i_dkw",
    "calibrate_scrc_pac",
    "calibrate_scrc_pac_dkw",
    "calibrate_split_crc",
    "clopper_pearson_ucb",
    "compute_nonconformity_scores",
    "compute_smooth_score_matrix",
    "dkw_epsilon",
    "dkw_epsilon_onesided",
    "hoeffding_kl_ucb",
    "raw_lac_to_smooth_q",
    "smooth_lac_to_raw_q",
    "solve_pinball_regression_mm",
    "split_conformal_quantile",
    "weighted_crc_quantile",
]
