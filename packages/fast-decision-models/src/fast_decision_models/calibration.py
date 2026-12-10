"""Pure-NumPy post-hoc calibration (Platt + multiclass temperature) and Laya-to-Kev confidence cascade."""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from ._common import compare_runtime_setup, margin_for_cutoff

if TYPE_CHECKING:
    import numpy as np
    from fast_shared.conformal_ltt import (
        CascadeCalibrationResult,
        CascadeRouteDecision,
        CrossoverLawDiagnostics,
        ExactBinomialPValueTable,
        ParetoLttFstResult,
        _ExactBinomialPValueTable,
        calibrate_cascade_fwer,
        clopper_pearson_upper,
        compute_cascade_crossover_law,
        evaluate_cascade_grid,
        evaluate_cascade_single,
        exact_binom_cdf,
        extract_pareto_frontier,
        mtp_bonferroni,
        mtp_cyclic_fallback,
        mtp_fixed_sequence,
        mtp_weighted_holm,
        pareto_ltt_fst,
        select_cascade_calibration_route,
        validate_disjoint_splits,
        verify_binomial_table_parity,
    )


def _np() -> Any:
    import numpy as np

    return np


def check_probability_validity(probs: Any, *, eps: float = 1e-12) -> np.ndarray:
    """Validate finite non-negative probability vectors/matrices and normalize cleanly."""
    np = _np()
    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Expected non-empty probability array.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Probability array contains NaN or Inf values.")
    if arr.ndim == 1:
        clipped = np.clip(arr, float(eps), 1.0 - float(eps) if arr.size == 1 else None)
        if arr.size == 1:
            return clipped
        total = float(np.sum(np.maximum(arr, 0.0)))
        if total <= 0.0:
            raise ValueError("Probability vector has non-positive sum.")
        normed = np.maximum(arr, 0.0) / total
        return normed
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return np.clip(arr, float(eps), 1.0 - float(eps))
        pos = np.maximum(arr, 0.0)
        row_sums = np.sum(pos, axis=1, keepdims=True)
        if not bool(np.all(row_sums > 0.0)):
            raise ValueError("Probability matrix contains a row with non-positive sum.")
        return pos / row_sums
    raise ValueError(f"Expected 1D or 2D probabilities, got shape={arr.shape}")


def fit_platt_scaling(
    scores: Any,
    y: Any,
    *,
    from_probs: bool = False,
    reg: float = 1e-2,
    max_iter: int = 60,
    eps: float = 1e-7,
) -> tuple[float, float]:
    """Fit damped-Newton L2-regularized 1D Platt scaling `sigmoid(a * z + b)`."""
    np = _np()
    raw = np.asarray(scores, dtype=np.float64).reshape(-1)
    lbl = np.asarray(y, dtype=np.float64).reshape(-1)
    if raw.shape != lbl.shape:
        raise ValueError(f"Shape mismatch between scores={raw.shape} and y={lbl.shape}")
    if raw.size == 0:
        raise ValueError("Cannot fit Platt scaling on empty data.")
    if not bool(np.all(np.isfinite(raw))) or not bool(np.all(np.isfinite(lbl))):
        raise ValueError("Platt inputs contain NaN or Inf.")
    if from_probs:
        p_clamped = np.clip(raw, float(eps), 1.0 - float(eps))
        logits = np.log(p_clamped / (1.0 - p_clamped))
    else:
        logits = raw

    a, b = 1.0, 0.0
    reg_f = max(1e-8, float(reg))
    for _ in range(max(1, int(max_iter))):
        z = np.clip(a * logits + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-4)
        diff = p - lbl
        ga = float(np.sum(diff * logits) + reg_f * a)
        gb = float(np.sum(diff) + reg_f * b)
        haa = float(np.sum(w * logits * logits) + reg_f)
        hab = float(np.sum(w * logits))
        hbb = float(np.sum(w) + reg_f)
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = float(np.clip((hbb * ga - hab * gb) / det, -1.0, 1.0))
        db = float(np.clip((-hab * ga + haa * gb) / det, -1.0, 1.0))
        a -= 0.5 * da
        b -= 0.5 * db
        if max(abs(da), abs(db)) < 1e-6:
            break
    return float(a), float(b)


def apply_platt_scaling(
    scores: Any,
    a: float,
    b: float,
    *,
    from_probs: bool = False,
    eps: float = 1e-7,
) -> np.ndarray:
    """Apply fitted `(a, b)` Platt parameters to logits or probabilities."""
    np = _np()
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    if from_probs:
        p_clamped = np.clip(arr, float(eps), 1.0 - float(eps))
        logits = np.log(p_clamped / (1.0 - p_clamped))
    else:
        logits = arr
    z = np.clip(float(a) * logits + float(b), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def apply_multiclass_temperature(
    probs_or_logp: Any,
    temperature: float,
    *,
    from_probs: bool = True,
    eps: float = 1e-30,
) -> np.ndarray:
    """Apply positive scalar temperature `T` to multiclass log-probs (`0` top-1 rank flips)."""
    np = _np()
    t = float(temperature)
    if t <= 0.0 or not np.isfinite(t):
        raise ValueError(f"Expected positive finite temperature, got {temperature}")
    arr = np.asarray(probs_or_logp, dtype=np.float64)
    was_1d = arr.ndim == 1
    mat = arr[None, :] if was_1d else arr
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError(f"Expected 2D [N, K>=2] multiclass inputs, got shape={arr.shape}")
    if from_probs:
        mat = check_probability_validity(mat, eps=eps)
        logp = np.log(np.clip(mat, float(eps), 1.0))
    else:
        if not bool(np.all(np.isfinite(mat))):
            raise ValueError("Multiclass logits/logp contain NaN or Inf.")
        logp = mat
    sc = logp / t
    sc = sc - np.max(sc, axis=1, keepdims=True)
    ex = np.exp(sc)
    out = ex / np.sum(ex, axis=1, keepdims=True)
    return out[0] if was_1d else out


def fit_multiclass_temperature(
    probs_or_logp: Any,
    y: Any,
    *,
    from_probs: bool = True,
    t_min: float = 0.25,
    t_max: float = 40.0,
    num_grid: int = 79,
    eps: float = 1e-30,
) -> float:
    """Fit NLL-optimal positive temperature scale over `[t_min, t_max]` via log-grid + golden-section."""
    np = _np()
    t_lo = float(t_min)
    t_hi = float(t_max)
    if t_lo <= 0.0 or not math.isfinite(t_lo) or not math.isfinite(t_hi) or t_hi < t_lo:
        raise ValueError(f"Expected positive finite temperature bounds t_min <= t_max, got [{t_min}, {t_max}]")
    labels = np.asarray(y, dtype=np.int64).reshape(-1)
    if labels.size == 0:
        raise ValueError("Cannot fit multiclass temperature on empty data.")
    arr = np.asarray(probs_or_logp, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != labels.shape[0]:
        raise ValueError(f"Shape mismatch: probs_or_logp={arr.shape} vs y={labels.shape}")
    if from_probs:
        arr = check_probability_validity(arr, eps=eps)
        logp = np.log(np.clip(arr, float(eps), 1.0))
    else:
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Multiclass logits contain NaN or Inf.")
        logp = arr
    if not bool(np.all((labels >= 0) & (labels < arr.shape[1]))):
        raise ValueError(f"Class labels out of bounds for K={arr.shape[1]}")

    row_idx = np.arange(labels.shape[0], dtype=np.int64)

    def _nll_for_t(cand_t: float) -> float:
        pr = apply_multiclass_temperature(logp, cand_t, from_probs=False, eps=eps)
        p_true = np.clip(pr[row_idx, labels], float(eps), 1.0)
        return float(-np.mean(np.log(p_true)))

    if t_hi == t_lo:
        return t_lo

    grid = np.geomspace(t_lo, t_hi, max(3, int(num_grid)))
    nlls = [_nll_for_t(float(cand_t)) for cand_t in grid]
    best_idx = int(np.argmin(np.asarray(nlls, dtype=np.float64)))
    left_t = float(grid[max(0, best_idx - 1)])
    right_t = float(grid[min(len(grid) - 1, best_idx + 1)])

    # Golden-section search in log(T) space (NLL is convex in 1/T).
    a = math.log(left_t)
    b = math.log(right_t)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _nll_for_t(math.exp(c))
    fd = _nll_for_t(math.exp(d))
    for _ in range(30):
        if abs(b - a) < 1e-6:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = _nll_for_t(math.exp(c))
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = _nll_for_t(math.exp(d))

    best_log_t = 0.5 * (a + b)
    best_t = math.exp(best_log_t)
    if nlls[best_idx] < _nll_for_t(best_t):
        return float(grid[best_idx])
    return float(best_t)


def _normalize_logp_rows(
    probs_or_logp: Any,
    *,
    from_probs: bool,
    eps: float,
) -> tuple[list[np.ndarray], bool]:
    """Normalize rectangular 2D `[N, K]` or ragged `Sequence[Sequence[float]]` inputs to float64 logp rows."""
    np = _np()
    if isinstance(probs_or_logp, np.ndarray):
        arr = np.asarray(probs_or_logp, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
            raise ValueError(f"Expected non-empty 2D [N, K>=2] multiclass inputs, got shape={arr.shape}")
        if from_probs:
            arr = check_probability_validity(arr, eps=eps)
            logp_mat = np.log(np.clip(arr, float(eps), 1.0))
        else:
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError("Multiclass logits/logp contain NaN or Inf.")
            logp_mat = arr
        return [logp_mat[i] for i in range(logp_mat.shape[0])], True

    raw_rows = list(probs_or_logp)
    if not raw_rows:
        raise ValueError("Cannot fit or apply multiclass temperature on empty data.")
    rows: list[np.ndarray] = []
    k_set: set[int] = set()
    for row in raw_rows:
        vec = np.asarray(row, dtype=np.float64)
        if vec.ndim != 1 or vec.size < 2:
            raise ValueError(f"Expected 1D row with K>=2 options, got shape={vec.shape}")
        if from_probs:
            vec = check_probability_validity(vec, eps=eps)
            logp_row = np.log(np.clip(vec, float(eps), 1.0))
        else:
            if not bool(np.all(np.isfinite(vec))):
                raise ValueError("Multiclass logits/logp contain NaN or Inf.")
            logp_row = vec
        rows.append(logp_row)
        k_set.add(int(vec.size))
    return rows, len(k_set) == 1


def _normalize_soft_target_rows(
    targets: Any,
    row_ks: Sequence[int],
    *,
    hard_labels: Any = None,
    soft_weight: float = 1.0,
    eps: float = 1e-12,
) -> list[np.ndarray]:
    """Normalize hard labels (`[N]`), soft distributions (`[N, K_i]`), or blended targets to simplex rows."""
    np = _np()
    n = len(row_ks)
    w_soft = float(soft_weight)
    if not math.isfinite(w_soft) or w_soft < 0.0 or w_soft > 1.0:
        raise ValueError(f"Expected finite soft_weight in [0, 1], got {soft_weight}")

    def _one_hot_rows(raw_lbls: Any) -> list[np.ndarray]:
        lbl = np.asarray(raw_lbls, dtype=np.int64).reshape(-1)
        if lbl.shape[0] != n:
            raise ValueError(f"Shape mismatch: hard_labels={lbl.shape[0]} vs N={n}")
        out_oh: list[np.ndarray] = []
        for i, k_i in enumerate(row_ks):
            cls_i = int(lbl[i])
            if cls_i < 0 or cls_i >= k_i:
                raise ValueError(f"Class label {cls_i} out of bounds for row {i} with K={k_i}")
            v = np.zeros((k_i,), dtype=np.float64)
            v[cls_i] = 1.0
            out_oh.append(v)
        return out_oh

    if targets is None:
        if hard_labels is None:
            raise ValueError("Must provide targets or hard_labels.")
        return _one_hot_rows(hard_labels)

    # Detect 1D integer hard labels passed directly as `targets`
    is_1d_hard = False
    if isinstance(targets, np.ndarray):
        if targets.ndim == 1:
            is_1d_hard = True
    else:
        t_seq = list(targets)
        if len(t_seq) != n:
            raise ValueError(f"Shape mismatch: targets={len(t_seq)} vs N={n}")
        if t_seq and isinstance(t_seq[0], (int, np.integer)) and not isinstance(t_seq[0], bool):
            is_1d_hard = True
        targets = t_seq

    if is_1d_hard:
        if hard_labels is not None:
            raise ValueError("Cannot pass both 1D hard targets and explicit hard_labels.")
        return _one_hot_rows(targets)

    # Soft probability distributions (2D array or ragged sequence of 1D probability vectors)
    if isinstance(targets, np.ndarray):
        if targets.ndim != 2 or targets.shape[0] != n:
            raise ValueError(f"Shape mismatch: targets={targets.shape} vs N={n}")
        soft_rows = [check_probability_validity(targets[i], eps=eps) for i in range(n)]
    else:
        soft_rows = [check_probability_validity(row, eps=eps) for row in targets]
    for i, (s_row, k_i) in enumerate(zip(soft_rows, row_ks, strict=True)):
        if s_row.ndim != 1 or s_row.size != k_i:
            raise ValueError(f"Target width mismatch at row {i}: expected K={k_i}, got shape={s_row.shape}")

    if hard_labels is not None and w_soft < 1.0:
        oh_rows = _one_hot_rows(hard_labels)
        if w_soft == 0.0:
            return oh_rows
        return [w_soft * s_row + (1.0 - w_soft) * h_row for s_row, h_row in zip(soft_rows, oh_rows, strict=True)]
    return soft_rows


def _optimize_log_temperature_rows(
    logp_rows: Sequence[np.ndarray],
    target_rows: Sequence[np.ndarray],
    *,
    is_rect: bool,
    t_min: float,
    t_max: float,
    num_grid: int,
) -> float:
    """Minimize soft cross-entropy over `[t_min, t_max]` via log-grid + golden-section search in log(T)."""
    np = _np()
    t_lo = float(t_min)
    t_hi = float(t_max)
    if t_lo <= 0.0 or not math.isfinite(t_lo) or not math.isfinite(t_hi) or t_hi < t_lo:
        raise ValueError(f"Expected positive finite temperature bounds t_min <= t_max, got [{t_min}, {t_max}]")
    if not logp_rows:
        raise ValueError("Cannot fit temperature on empty data.")
    if t_hi == t_lo:
        return t_lo

    if is_rect:
        logp_mat = np.stack(logp_rows, axis=0)
        tgt_mat = np.stack(target_rows, axis=0)

        def _loss_for_t(cand_t: float) -> float:
            sc = logp_mat / cand_t
            m = np.max(sc, axis=1, keepdims=True)
            lse = m + np.log(np.sum(np.exp(sc - m), axis=1, keepdims=True))
            return float(-np.mean(np.sum(tgt_mat * (sc - lse), axis=1)))
    else:
        n_rows = float(len(logp_rows))

        def _loss_for_t(cand_t: float) -> float:
            inv_t = 1.0 / cand_t
            total = 0.0
            for z_row, y_row in zip(logp_rows, target_rows, strict=True):
                sc = z_row * inv_t
                m = float(np.max(sc))
                lse = m + math.log(float(np.sum(np.exp(sc - m))))
                total -= float(np.dot(y_row, sc - lse))
            return total / n_rows

    grid = np.geomspace(t_lo, t_hi, max(5, int(num_grid)))
    losses = [_loss_for_t(float(cand_t)) for cand_t in grid]
    best_idx = int(np.argmin(np.asarray(losses, dtype=np.float64)))
    left_t = float(grid[max(0, best_idx - 1)])
    right_t = float(grid[min(len(grid) - 1, best_idx + 1)])

    a = math.log(left_t)
    b = math.log(right_t)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _loss_for_t(math.exp(c))
    fd = _loss_for_t(math.exp(d))
    for _ in range(40):
        if abs(b - a) < 1e-8:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = _loss_for_t(math.exp(c))
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = _loss_for_t(math.exp(d))

    best_t = min(t_hi, max(t_lo, math.exp(0.5 * (a + b))))
    if losses[best_idx] < _loss_for_t(best_t):
        return float(grid[best_idx])
    return float(best_t)


def fit_soft_multiclass_temperature(
    probs_or_logp: Any,
    targets: Any,
    *,
    from_probs: bool = True,
    hard_labels: Any = None,
    soft_weight: float = 1.0,
    t_min: float = 0.05,
    t_max: float = 20.0,
    num_grid: int = 81,
    eps: float = 1e-30,
) -> float:
    """Fit positive temperature minimizing soft/hard/blended cross-entropy over `[t_min, t_max]` (pure NumPy).

    Accepts rectangular 2D `[N, K]` arrays or ragged sequences of variable-`K` rows, and either 2D/ragged
    soft teacher probability distributions `P*` or 1D integer hard class indices (plus optional
    `soft_weight * soft + (1 - soft_weight) * one_hot(hard_labels)` blending).
    """
    logp_rows, is_rect = _normalize_logp_rows(probs_or_logp, from_probs=from_probs, eps=eps)
    target_rows = _normalize_soft_target_rows(
        targets,
        [int(r.size) for r in logp_rows],
        hard_labels=hard_labels,
        soft_weight=soft_weight,
    )
    return _optimize_log_temperature_rows(
        logp_rows,
        target_rows,
        is_rect=is_rect,
        t_min=t_min,
        t_max=t_max,
        num_grid=num_grid,
    )


def fit_two_level_temperature(
    probs_or_logp: Any,
    targets: Any,
    qtypes: Sequence[str],
    *,
    from_probs: bool = True,
    hard_labels: Any = None,
    soft_weight: float = 1.0,
    t_head_bounds: tuple[float, float] = (0.05, 20.0),
    t_type_bounds: tuple[float, float] = (0.5, 5.0),
    min_type_samples: int = 10,
    num_grid: int = 81,
    eps: float = 1e-30,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Fit two-level soft-label temperature calibration (`arXiv:2611.15592` Sec. 3.5 Eq. 7).

    Stage 1 fits global `t_head` in `t_head_bounds` (default `[0.05, 20.0]`) across all rows.
    Stage 2 holds `t_head` fixed and fits per-type relative multipliers `t_tau` in `t_type_bounds`
    (default `[0.5, 5.0]`) for every question type with at least `min_type_samples` rows (smaller
    groups default to `1.0`). Returns `(t_head, type_multipliers, effective_temperatures)` where
    `effective_temperatures[tau] = t_head * type_multipliers[tau]`.
    """
    logp_rows, is_rect = _normalize_logp_rows(probs_or_logp, from_probs=from_probs, eps=eps)
    n = len(logp_rows)
    qtype_list = [str(qt).strip() for qt in qtypes]
    if len(qtype_list) != n:
        raise ValueError(f"Shape mismatch: qtypes={len(qtype_list)} vs N={n}")
    if any(not qt for qt in qtype_list):
        raise ValueError("Expected non-empty question type keys in qtypes.")
    min_n = max(1, int(min_type_samples))

    target_rows = _normalize_soft_target_rows(
        targets,
        [int(r.size) for r in logp_rows],
        hard_labels=hard_labels,
        soft_weight=soft_weight,
    )

    t_head = _optimize_log_temperature_rows(
        logp_rows,
        target_rows,
        is_rect=is_rect,
        t_min=float(t_head_bounds[0]),
        t_max=float(t_head_bounds[1]),
        num_grid=num_grid,
    )
    scaled_rows = [r / t_head for r in logp_rows]

    type_multipliers: dict[str, float] = {}
    effective_temperatures: dict[str, float] = {}
    for tau in sorted(set(qtype_list)):
        idxs = [i for i, qt in enumerate(qtype_list) if qt == tau]
        if len(idxs) >= min_n:
            sub_logp = [scaled_rows[i] for i in idxs]
            sub_tgt = [target_rows[i] for i in idxs]
            sub_rect = len({int(r.size) for r in sub_logp}) == 1
            t_tau = _optimize_log_temperature_rows(
                sub_logp,
                sub_tgt,
                is_rect=sub_rect,
                t_min=float(t_type_bounds[0]),
                t_max=float(t_type_bounds[1]),
                num_grid=num_grid,
            )
        else:
            t_tau = 1.0
        type_multipliers[tau] = float(t_tau)
        effective_temperatures[tau] = float(t_head * t_tau)

    return float(t_head), type_multipliers, effective_temperatures


def apply_two_level_temperature(
    probs_or_logp: Any,
    qtypes: Sequence[str] | str,
    t_head: float,
    type_multipliers: Mapping[str, float] | None = None,
    *,
    from_probs: bool = True,
    eps: float = 1e-30,
) -> Any:
    """Apply `softmax(z / (t_head * t_tau))` per question type with guaranteed `0` top-1 rank flips."""
    np = _np()
    th = float(t_head)
    if th <= 0.0 or not math.isfinite(th):
        raise ValueError(f"Expected positive finite t_head, got {t_head}")
    mult_map: dict[str, float] = {}
    if type_multipliers is not None:
        for k, v in type_multipliers.items():
            key = str(k).strip()
            val = float(v)
            if not key or val <= 0.0 or not math.isfinite(val):
                raise ValueError(f"Expected positive finite type multiplier for {k!r}, got {v}")
            mult_map[key] = val

    if isinstance(qtypes, str):
        eff_t = th * mult_map.get(qtypes.strip(), 1.0)
        return apply_multiclass_temperature(probs_or_logp, eff_t, from_probs=from_probs, eps=eps)

    qtype_list = [str(qt).strip() for qt in qtypes]
    logp_rows, is_rect = _normalize_logp_rows(probs_or_logp, from_probs=from_probs, eps=eps)
    if len(qtype_list) != len(logp_rows):
        raise ValueError(f"Shape mismatch: qtypes={len(qtype_list)} vs N={len(logp_rows)}")

    out_rows = [
        apply_multiclass_temperature(row, th * mult_map.get(qt, 1.0), from_probs=False, eps=eps)
        for row, qt in zip(logp_rows, qtype_list, strict=True)
    ]
    if is_rect:
        return np.stack(out_rows, axis=0)
    return out_rows


def _sweep_binary_threshold(
    scores_in: Any,
    y_bin_in: Any,
    *,
    metric: str,
    fallback_threshold: float,
    prob_bounds: bool,
) -> float:
    """Maximize ``metric`` over exact distinct-score midpoints, optionally clipping to open probability bounds."""
    np = _np()
    scores = np.asarray(scores_in, dtype=np.float64).reshape(-1)
    lbl = np.asarray(y_bin_in, dtype=np.int64).reshape(-1)
    if scores.shape != lbl.shape:
        raise ValueError(f"Shape mismatch: scores={scores.shape} vs y={lbl.shape}")
    if scores.size == 0:
        raise ValueError("Cannot fit threshold on empty data.")
    if not bool(np.all(np.isfinite(scores))):
        raise ValueError("Threshold inputs contain NaN or Inf.")

    y_bin = (lbl != 0).astype(np.int64)
    n_total = int(y_bin.size)
    n_pos = int(np.sum(y_bin == 1))
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return float(fallback_threshold)

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y_bin[order]

    cum_pos = np.cumsum(y_sorted)
    cum_neg = np.cumsum(1 - y_sorted)

    def _bound(val: float) -> float:
        return float(np.clip(val, 1e-6, 1.0 - 1e-6)) if prob_bounds else float(val)

    # Candidate midpoints between distinct sorted score values plus extremes.
    diff_mask = np.diff(s_sorted) > 1e-12
    split_idxs = np.flatnonzero(diff_mask)
    cand_thresholds: list[float] = [_bound(float(s_sorted[0]) - 1e-6)]
    cand_metrics: list[float] = []

    def _eval_counts(tp: int, fp: int, fn: int, tn: int) -> float:
        if metric == "f1":
            denom = 2 * tp + fp + fn
            return (2.0 * tp / float(denom)) if denom > 0 else 0.0
        if metric == "macro_f1":
            d_pos = 2 * tp + fp + fn
            d_neg = 2 * tn + fn + fp
            f1_p = (2.0 * tp / float(d_pos)) if d_pos > 0 else 0.0
            f1_n = (2.0 * tn / float(d_neg)) if d_neg > 0 else 0.0
            return 0.5 * (f1_p + f1_n)
        return (float(tp) / float(n_pos)) - (float(fp) / float(n_neg))

    cand_metrics.append(_eval_counts(n_pos, n_neg, 0, 0))
    for i in split_idxs:
        fn = int(cum_pos[i])
        tn = int(cum_neg[i])
        tp = n_pos - fn
        fp = n_neg - tn
        t_mid = 0.5 * float(s_sorted[i] + s_sorted[i + 1])
        cand_thresholds.append(_bound(t_mid))
        cand_metrics.append(_eval_counts(tp, fp, fn, tn))
    cand_thresholds.append(_bound(float(s_sorted[-1]) + 1e-6))
    cand_metrics.append(_eval_counts(0, 0, n_pos, n_neg))

    best_val = max(cand_metrics)
    tied = [t for t, m in zip(cand_thresholds, cand_metrics) if m >= best_val - 1e-12]
    return float(tied[len(tied) // 2])


def fit_score_threshold(
    scores: Any,
    y_bin: Any,
    *,
    metric: str = "macro_f1",
    fallback_threshold: float = 0.0,
) -> float:
    """Fit exact threshold in unconstrained raw score units (e.g. log-odds) without probability clamping."""
    if metric not in ("f1", "macro_f1", "youden"):
        raise ValueError(f"Unsupported threshold metric {metric!r}; expected 'f1', 'macro_f1', or 'youden'")
    np = _np()
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D raw score sequence, got shape={arr.shape}")
    return _sweep_binary_threshold(
        arr, y_bin, metric=metric, fallback_threshold=fallback_threshold, prob_bounds=False,
    )


def fit_oos_threshold(
    scores_or_probs: Any,
    y_oos: Any,
    *,
    oos_index: int | None = None,
    metric: str = "f1",
    fallback_threshold: float = 0.5,
) -> float:
    """Fit exact threshold `tau_oos` on calibrated OOS probabilities without leakage."""
    np = _np()
    if metric not in ("f1", "macro_f1", "youden"):
        raise ValueError(f"Unsupported OOS threshold metric {metric!r}; expected 'f1', 'macro_f1', or 'youden'")
    arr = np.asarray(scores_or_probs, dtype=np.float64)
    if arr.ndim == 2:
        if oos_index is None:
            raise ValueError("oos_index is required when passing 2D probability matrix to fit_oos_threshold.")
        idx = int(oos_index)
        if idx < 0 or idx >= arr.shape[1]:
            raise ValueError(f"oos_index={idx} out of bounds for K={arr.shape[1]}")
        scores = arr[:, idx]
    elif arr.ndim == 1:
        scores = arr
    else:
        raise ValueError(f"Expected 1D scores or 2D probabilities, got shape={arr.shape}")

    return _sweep_binary_threshold(
        scores, y_oos, metric=metric, fallback_threshold=fallback_threshold, prob_bounds=True,
    )


def apply_oos_decision(
    probs: Any,
    *,
    oos_index: int,
    oos_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict `(is_oos_mask, stage1_pred_indices)` using calibrated `p[oos_index] >= oos_threshold`."""
    np = _np()
    mat = check_probability_validity(probs)
    was_1d = mat.ndim == 1
    arr2d = mat[None, :] if was_1d else mat
    k_dim = arr2d.shape[1]
    if k_dim < 2:
        raise ValueError(f"Expected K>=2 classes for OOS decision, got K={k_dim}")
    idx = int(oos_index)
    if idx < 0 or idx >= k_dim:
        raise ValueError(f"oos_index={idx} out of bounds for K={k_dim}")
    tau = float(oos_threshold)
    if not math.isfinite(tau) or tau <= 0.0 or tau >= 1.0:
        raise ValueError(f"Expected finite oos_threshold in (0, 1), got {oos_threshold}")

    is_oos = arr2d[:, idx] >= tau
    inscope_scores = arr2d.copy()
    inscope_scores[:, idx] = -1.0
    best_inscope = np.argmax(inscope_scores, axis=1)
    pred_indices = np.where(is_oos, idx, best_inscope)
    if was_1d:
        return is_oos[0:1], pred_indices[0:1]
    return is_oos, pred_indices


def align_oos_probabilities(
    probs: Any,
    *,
    oos_index: int,
    oos_threshold: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Monotonically align OOS mass so `p'[oos] >= 0.5` and `argmax(p') == oos` iff `p[oos] >= oos_threshold`.

    Maps `[0, tau_oos)` into `[0, 1/K - eps)` and `[tau_oos, 1]` into `[0.5 + eps, 1]` while scaling
    in-scope probabilities proportionally. Preserves exact `oos_auroc`, in-scope class order, and simplex sum.
    """
    np = _np()
    arr = np.asarray(probs, dtype=np.float64)
    was_1d = arr.ndim == 1
    mat = check_probability_validity(arr[None, :] if was_1d else arr)
    k_dim = mat.shape[1]
    if k_dim < 2:
        raise ValueError(f"Expected K>=2 classes for OOS alignment, got K={k_dim}")
    idx = int(oos_index)
    if idx < 0 or idx >= k_dim:
        raise ValueError(f"oos_index={idx} out of bounds for K={k_dim}")
    tau = float(oos_threshold)
    if not math.isfinite(tau) or tau <= 0.0 or tau >= 1.0:
        raise ValueError(f"Expected finite oos_threshold in (0, 1), got {oos_threshold}")

    eps_f = max(1e-9, min(1e-3, float(eps)))
    lo_cap = (1.0 / float(k_dim)) - eps_f
    hi_floor = 0.5 + eps_f

    p_oos = mat[:, idx]
    p_new_oos = np.where(
        p_oos < tau,
        lo_cap * (p_oos / tau),
        hi_floor + (1.0 - hi_floor) * ((p_oos - tau) / (1.0 - tau)),
    )
    p_new_oos = np.clip(p_new_oos, 0.0, 1.0)

    out = mat.copy()
    rem_old = 1.0 - p_oos
    rem_new = 1.0 - p_new_oos
    safe_scale = np.where(rem_old > 1e-12, rem_new / np.maximum(rem_old, 1e-12), 0.0)
    out = out * safe_scale[:, None]
    # Handle degenerate p_oos == 1.0 rows cleanly
    deg = rem_old <= 1e-12
    if bool(np.any(deg)):
        out[deg, :] = 0.0
        p_new_oos = np.where(deg, 1.0, p_new_oos)
    out[:, idx] = p_new_oos
    # Renormalize strictly to 1.0 against tiny float drift
    row_sums = np.sum(out, axis=1, keepdims=True)
    out = out / np.maximum(row_sums, 1e-12)
    return out[0] if was_1d else out


class Decision(NamedTuple):
    verdict: str | int
    reason: str | None = None
    refit_command: str | None = None


def _binom_cdf_stdlib(k: int, n: int, p: float) -> float:
    """Compute P(Binomial(n, p) <= k) in pure stdlib math via log-space summation."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    max_lt = max(log_terms)
    return min(1.0, math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms))


def _clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """Exact one-sided (1 - delta) binomial upper confidence bound for k errors in n trials."""
    if n <= 0 or k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - (delta ** (1.0 / n)))
    lo = float(k) / float(n)
    hi = 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_stdlib(k, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return float(hi)


def _is_bool_like(value: Any) -> bool:
    """Reject Python ``bool`` and NumPy 1.x/2.x ``bool_``/``bool`` scalars without importing ``numpy``."""
    return isinstance(value, bool) or type(value).__name__ in ("bool", "bool_")


def _coerce_correct_flag(value: Any, *, idx: int) -> bool:
    """Strictly parse a correctness label from bool / numpy.bool_ / exact {0, 1} int."""
    if _is_bool_like(value):
        return bool(value)
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"correct[{idx}] must be boolean or 0/1, got {value!r}.")
    # Support numpy integer scalars (e.g. np.int64(0/1)) without importing numpy.
    if hasattr(value, "__index__") and not isinstance(value, (str, bytes, bytearray)):
        iv = int(value.__index__())
        if iv in (0, 1):
            return bool(iv)
        raise ValueError(f"correct[{idx}] must be boolean or 0/1, got {value!r}.")
    raise ValueError(f"correct[{idx}] must be boolean or 0/1, got {type(value).__name__}: {value!r}.")


def _margin_at_least_cutoff(cutoff: float, *, noise_band: float = 0.0) -> float:
    """Return the smallest non-negative IEEE-754 margin keeping ``noise_band + margin >= cutoff``."""
    if cutoff <= noise_band:
        return 0.0
    margin = max(0.0, cutoff - noise_band)
    while noise_band + margin < cutoff and math.isfinite(margin):
        margin = math.nextafter(margin, math.inf)
    return float(margin)


def _min_n_exact_binom(target_error: float, delta: float) -> int:
    """Smallest integer ``n >= 1`` such that ``P(Binomial(n, target_error) == 0) <= delta``."""
    log_inv_d = -math.log(delta)
    use_exact = target_error < 1e-15
    ratio = math.inf
    if not use_exact:
        denom = -math.log1p(-target_error)
        ratio = log_inv_d / denom if denom > 0.0 else math.inf
        use_exact = (not math.isfinite(ratio)) or ratio >= float(1 << 53)
    if use_exact:
        # For tiny p = target_error, -log1p(-p) == p to 15+ digits -> ceil(-log(delta) / p).
        frac = Fraction(str(log_inv_d)) / Fraction(str(target_error))
        q, rem = divmod(frac.numerator, frac.denominator)
        return max(1, int(q + (1 if rem else 0)))
    k = max(1, int(math.ceil(ratio)))
    if k < (1 << 53):
        while k > 1 and _binom_cdf_stdlib(0, k - 1, target_error) <= delta:
            k -= 1
        while k < (1 << 53) and _binom_cdf_stdlib(0, k, target_error) > delta:
            k += 1
    return int(k)


def _order_stat_bonferroni_k_start(n_total: int, target_error: float, delta: float) -> int | None:
    """Unique deterministic smallest rank ``k in 1..n_total`` where ``BinomCDF(0, k, target_error) <= delta/(n_total-k+1)``.

    Depends strictly on ``(n_total, target_error, delta)`` (zero data peeking).
    """
    if n_total <= 0 or _binom_cdf_stdlib(0, n_total, target_error) > delta:
        return None
    lo, hi = 1, n_total
    while lo < hi:
        mid = (lo + hi) // 2
        if _binom_cdf_stdlib(0, mid, target_error) <= delta / float(n_total - mid + 1):
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def fit_conformal_margin(
    distances: Sequence[float],
    correct: Sequence[bool],
    *,
    target_error: float = 0.10,
    delta: float = 0.05,
    noise_band: float = 0.0,
    multiple_testing: Literal["bonferroni", "dkw", "rcps_grid", "legacy_unadjusted"] = "bonferroni",
    grid_cutoffs: Sequence[float] | None = None,
    rcps_ucb_method: Literal["clopper_pearson", "hoeffding_kl"] = "clopper_pearson",
) -> tuple[float, dict[str, Any]]:
    """Select minimum confidence margin above ``noise_band`` with PAC error UCB <= ``target_error``.

    Eliminates unadjusted data-dependent prefix-peeking (which violates nominal ``delta`` by up to
    4.5x under null distributions) via finite-sample multiple-testing control:

    - ``"bonferroni"`` (default): Exact order-statistic Clopper-Pearson Bonferroni over deterministic
      ranks ``k in [k_start, n]`` with threshold ``T_k = max(noise_band, D_(k+1))`` (zero Fit/Cal
      split, exact conditional Binomial distribution even under arbitrary ties or non-monotone risk).
    - ``"dkw"``: Zero-Fit-split simultaneous Massart-DKW ratio UCB via ``fast_shared._selective_risk``.
    - ``"rcps_grid"``: Fit-frozen fixed-grid RCPS Bonferroni via ``fast_shared._selective_risk``
      (requires explicit ``grid_cutoffs`` frozen on an independent split).
    - ``"legacy_unadjusted"``: Deprecated unadjusted prefix scan retained only for explicit opt-in
      reproduction (``pac_valid=False``).

    Returns ``(confidence_margin, metadata)`` using pure stdlib math so callers keep fast lazy imports.
    """
    if _is_bool_like(noise_band) or not math.isfinite(float(noise_band)) or float(noise_band) < 0.0:
        raise ValueError("Expected finite, non-negative noise_band.")
    if _is_bool_like(target_error) or not math.isfinite(float(target_error)) or not (0.0 < float(target_error) < 1.0):
        raise ValueError("target_error must lie strictly in (0, 1).")
    if _is_bool_like(delta) or not math.isfinite(float(delta)) or not (0.0 < float(delta) < 1.0):
        raise ValueError("delta must lie strictly in (0, 1).")
    if multiple_testing not in ("bonferroni", "dkw", "rcps_grid", "legacy_unadjusted"):
        raise ValueError(
            f"Unsupported multiple_testing={multiple_testing!r}; "
            "expected 'bonferroni', 'dkw', 'rcps_grid', or 'legacy_unadjusted'."
        )
    if rcps_ucb_method not in ("clopper_pearson", "hoeffding_kl"):
        raise ValueError(f"Unsupported rcps_ucb_method={rcps_ucb_method!r}; expected 'clopper_pearson' or 'hoeffding_kl'.")

    noise_band_f = float(noise_band)
    target_error_f = float(target_error)
    delta_f = float(delta)

    if multiple_testing == "rcps_grid":
        if grid_cutoffs is None:
            raise ValueError("grid_cutoffs is required when multiple_testing='rcps_grid' (must be Fit-frozen).")
        norm_cutoffs: list[float] = []
        for idx, val in enumerate(grid_cutoffs):
            if _is_bool_like(val):
                raise ValueError(f"grid_cutoffs[{idx}] cannot be bool.")
            vf = float(val)
            if not math.isfinite(vf) or vf < 0.0:
                raise ValueError(f"grid_cutoffs[{idx}] must be finite and non-negative, got {val!r}.")
            norm_cutoffs.append(vf)
        if not norm_cutoffs:
            raise ValueError("grid_cutoffs must be non-empty when multiple_testing='rcps_grid'.")
    elif grid_cutoffs is not None:
        raise ValueError("grid_cutoffs is only valid when multiple_testing='rcps_grid'.")
    else:
        norm_cutoffs = []

    raw_dists = list(distances)
    if any(_is_bool_like(d) for d in raw_dists):
        raise ValueError("Expected finite, non-negative decision distances (bool not allowed).")
    dists = [float(d) for d in raw_dists]
    raw_correct = list(correct)
    n_total = len(dists)
    if n_total == 0 or len(raw_correct) != n_total:
        raise ValueError("distances and correct must be non-empty and the same length.")
    flags = [_coerce_correct_flag(c, idx=idx) for idx, c in enumerate(raw_correct)]
    if not all(math.isfinite(d) and d >= 0.0 for d in dists):
        raise ValueError("Expected finite, non-negative decision distances.")

    # Sort descending by distance so each distinct distance cutoff admits a monotone prefix.
    paired = sorted(zip(dists, flags, strict=True), key=lambda row: row[0], reverse=True)
    neg_sorted_d = [-row[0] for row in paired]
    pref_errs = [0] * (n_total + 1)
    for i, (_, ok) in enumerate(paired):
        pref_errs[i + 1] = pref_errs[i] + (0 if ok else 1)
    total_above_band = bisect.bisect_left(neg_sorted_d, -noise_band_f)

    def _meta(
        *,
        n_answered: int,
        n_errors: int,
        error_ucb: float,
        achieved: bool,
        n_hypotheses: int,
        delta_adjusted: float,
        feasible: bool,
        min_n_required: int,
    ) -> dict[str, Any]:
        return {
            "n_total": n_total,
            "n_answered": n_answered,
            "n_errors": n_errors,
            "empirical_error": (float(n_errors) / float(n_answered)) if n_answered > 0 else None,
            "error_ucb": float(error_ucb),
            "target_error": target_error_f,
            "delta": delta_f,
            "achieved": achieved,
            "multiple_testing": multiple_testing,
            "pac_valid": multiple_testing != "legacy_unadjusted",
            "n_hypotheses": int(n_hypotheses),
            "delta_adjusted": float(delta_adjusted),
            "feasible": bool(feasible),
            "min_n_required": int(min_n_required),
        }

    if multiple_testing == "bonferroni":
        min_n_req = _min_n_exact_binom(target_error_f, delta_f)
        k_start = _order_stat_bonferroni_k_start(n_total, target_error_f, delta_f)
        if k_start is None:
            margin_fail = 0.0 if total_above_band == 0 else _margin_at_least_cutoff(paired[0][0], noise_band=noise_band_f)
            return float(margin_fail), _meta(
                n_answered=0,
                n_errors=0,
                error_ucb=1.0,
                achieved=False,
                n_hypotheses=0,
                delta_adjusted=delta_f,
                feasible=False,
                min_n_required=min_n_req,
            )
        n_hyp = n_total - k_start + 1
        delta_adj = delta_f / float(n_hyp)
        if total_above_band == 0:
            return 0.0, _meta(
                n_answered=0,
                n_errors=0,
                error_ucb=1.0,
                achieved=False,
                n_hypotheses=n_hyp,
                delta_adjusted=delta_adj,
                feasible=True,
                min_n_required=min_n_req,
            )

        # Scan descending from widest coverage (k = n_total) down to k_start and break on first pass.
        # For each fixed k, T_k = max(noise_band, D_(k+1)) (D_(n+1) := -inf) and t_eff = noise_band + margin(T_k)
        # is a deterministic function of (T_k, noise_band) alone, so conditioned on (T_k, |{i: d_i > t_eff}| = p),
        # accepted errors follow Binomial(p, R(t_eff)) exactly even under arbitrary ties or non-monotone risk.
        chosen: tuple[float, int, int] | None = None
        prev_margin: float | None = None
        for k in range(n_total, k_start - 1, -1):
            raw_t = noise_band_f if k == n_total else max(noise_band_f, paired[k][0])
            cand_margin = _margin_at_least_cutoff(raw_t, noise_band=noise_band_f)
            if prev_margin is not None and cand_margin == prev_margin:
                continue
            prev_margin = cand_margin
            t_eff = noise_band_f + cand_margin
            p = bisect.bisect_left(neg_sorted_d, -t_eff) if math.isfinite(t_eff) else 0
            errs_p = pref_errs[p]
            if (
                p > 0
                and (float(errs_p) / float(p)) < target_error_f
                and _binom_cdf_stdlib(errs_p, p, target_error_f) <= delta_adj
            ):
                chosen = (cand_margin, p, errs_p)
                break

        if chosen is not None:
            margin, n_ans, n_err = chosen
            ucb = min(target_error_f, _clopper_pearson_upper(n_err, n_ans, delta_adj))
            return float(margin), _meta(
                n_answered=n_ans,
                n_errors=n_err,
                error_ucb=ucb,
                achieved=True,
                n_hypotheses=n_hyp,
                delta_adjusted=delta_adj,
                feasible=True,
                min_n_required=min_n_req,
            )

        margin_fail = _margin_at_least_cutoff(paired[0][0], noise_band=noise_band_f)
        return float(margin_fail), _meta(
            n_answered=0,
            n_errors=0,
            error_ucb=1.0,
            achieved=False,
            n_hypotheses=n_hyp,
            delta_adjusted=delta_adj,
            feasible=True,
            min_n_required=min_n_req,
        )

    if multiple_testing == "dkw":
        from fast_shared._selective_risk import calibrate_scrc_pac_dkw

        scores = [-d for d in dists]
        losses = [0.0 if ok else 1.0 for ok in flags]
        cal = calibrate_scrc_pac_dkw(
            scores,
            losses,
            alpha=target_error_f,
            delta=delta_f,
            xi=0.0,
            bound_b=1.0,
            is_binary=True,
            max_threshold=-noise_band_f,
        )
        min_n_req = int(cal.min_n_required or 1)
        delta_adj = 0.5 * delta_f
        if total_above_band == 0:
            return 0.0, _meta(
                n_answered=0,
                n_errors=0,
                error_ucb=1.0,
                achieved=False,
                n_hypotheses=0,
                delta_adjusted=delta_adj,
                feasible=cal.feasible,
                min_n_required=min_n_req,
            )
        if not cal.abstained:
            eps_f = float(cal.details["dkw_eps"])
            eps_l = float(cal.details["dkw_eps_loss"])
            raw_cutoff = noise_band_f if cal.threshold is None else max(noise_band_f, -float(cal.threshold))
            # Check primary cutoff first; if 1-ULP rounding in `noise_band + margin` dropped a borderline
            # cluster, fall back cleanly to stricter cutoffs (still valid under simultaneous Massart-DKW).
            cand_cutoffs = [raw_cutoff]
            start_idx = bisect.bisect_left(neg_sorted_d, -raw_cutoff)
            if start_idx > 0:
                cand_cutoffs.extend(paired[i][0] for i in range(start_idx - 1, -1, -1))
            seen_margins: set[float] = set()
            for cand_c in cand_cutoffs:
                margin = _margin_at_least_cutoff(cand_c, noise_band=noise_band_f)
                if margin in seen_margins:
                    continue
                seen_margins.add(margin)
                t_eff = noise_band_f + margin
                actual_ans = bisect.bisect_left(neg_sorted_d, -t_eff) if math.isfinite(t_eff) else 0
                actual_err = pref_errs[actual_ans]
                c_lcb = (float(actual_ans) / float(n_total)) - eps_f
                if actual_ans > 0 and c_lcb > 0.0:
                    ucb = ((float(actual_err) / float(n_total)) + eps_l) / c_lcb
                    if ucb <= target_error_f:
                        return float(margin), _meta(
                            n_answered=actual_ans,
                            n_errors=actual_err,
                            error_ucb=min(1.0, ucb),
                            achieved=True,
                            n_hypotheses=0,
                            delta_adjusted=delta_adj,
                            feasible=cal.feasible,
                            min_n_required=min_n_req,
                        )
        margin_fail = _margin_at_least_cutoff(paired[0][0], noise_band=noise_band_f)
        return float(margin_fail), _meta(
            n_answered=0,
            n_errors=0,
            error_ucb=1.0,
            achieved=False,
            n_hypotheses=0,
            delta_adjusted=delta_adj,
            feasible=cal.feasible,
            min_n_required=min_n_req,
        )

    if multiple_testing == "rcps_grid":
        import sys
        from fast_shared._selective_risk import calibrate_scrc_pac

        # Deterministically normalize each Fit-frozen cutoff to exact IEEE-754 `noise_band + margin`
        # so `-d < -t_eff` matches `d > noise_band + margin` bit-for-bit without peeking at calibration data.
        # If `noise_band + margin` overflows float64 near FLT_MAX, cap to `sys.float_info.max` (strictly
        # rejects all finite distances under `-d < -FLT_MAX` while preserving the Bonferroni grid slot).
        eff_cutoffs: list[float] = []
        for c in norm_cutoffs:
            t_eff = noise_band_f + _margin_at_least_cutoff(c, noise_band=noise_band_f)
            eff_cutoffs.append(t_eff if math.isfinite(t_eff) else sys.float_info.max)
        cand_thresholds = [-t_eff for t_eff in eff_cutoffs]
        scores = [-d for d in dists]
        losses = [0.0 if ok else 1.0 for ok in flags]
        cal = calibrate_scrc_pac(
            scores,
            losses,
            candidate_thresholds=cand_thresholds,
            alpha=target_error_f,
            delta=delta_f,
            xi=0.0,
            bound_b=1.0,
            is_binary=(rcps_ucb_method == "clopper_pearson"),
        )
        n_hyp = int(cal.details["n_grid"])
        delta_adj = float(cal.details["delta_per_grid"])
        min_n_req = int(cal.min_n_required or 1)
        if total_above_band == 0:
            return 0.0, _meta(
                n_answered=0,
                n_errors=0,
                error_ucb=1.0,
                achieved=False,
                n_hypotheses=n_hyp,
                delta_adjusted=delta_adj,
                feasible=cal.feasible,
                min_n_required=min_n_req,
            )
        if not cal.abstained and cal.threshold is not None:
            raw_cutoff = max(noise_band_f, -float(cal.threshold))
            margin = _margin_at_least_cutoff(raw_cutoff, noise_band=noise_band_f)
            t_eff = noise_band_f + margin
            actual_ans = bisect.bisect_left(neg_sorted_d, -t_eff) if math.isfinite(t_eff) else 0
            actual_err = pref_errs[actual_ans]
            if actual_ans == cal.cal_n_accepted and cal.cal_risk_bound is not None:
                return float(margin), _meta(
                    n_answered=actual_ans,
                    n_errors=actual_err,
                    error_ucb=float(cal.cal_risk_bound),
                    achieved=True,
                    n_hypotheses=n_hyp,
                    delta_adjusted=delta_adj,
                    feasible=cal.feasible,
                    min_n_required=min_n_req,
                )
        margin_fail = _margin_at_least_cutoff(paired[0][0], noise_band=noise_band_f)
        return float(margin_fail), _meta(
            n_answered=0,
            n_errors=0,
            error_ucb=1.0,
            achieved=False,
            n_hypotheses=n_hyp,
            delta_adjusted=delta_adj,
            feasible=cal.feasible,
            min_n_required=min_n_req,
        )

    # Deprecated `multiple_testing == "legacy_unadjusted"` path (retained strictly for explicit opt-in).
    min_n_unadj = _min_n_exact_binom(target_error_f, delta_f)
    if total_above_band == 0:
        return 0.0, _meta(
            n_answered=0,
            n_errors=0,
            error_ucb=1.0,
            achieved=False,
            n_hypotheses=1,
            delta_adjusted=delta_f,
            feasible=n_total >= min_n_unadj,
            min_n_required=min_n_unadj,
        )

    blocks: list[tuple[float, int, int]] = []
    idx = 0
    errors_so_far = 0
    while idx < n_total:
        cur_d = paired[idx][0]
        if cur_d <= noise_band_f:
            break
        j = idx
        while j < n_total and paired[j][0] == cur_d:
            if not paired[j][1]:
                errors_so_far += 1
            j += 1
        blocks.append((cur_d, j, errors_so_far))
        idx = j

    chosen_leg: tuple[float, int, int] | None = None
    for cur_d, n_ans, n_err in blocks:
        if (float(n_err) / float(n_ans)) < target_error_f and _binom_cdf_stdlib(n_err, n_ans, target_error_f) <= delta_f:
            chosen_leg = (cur_d, n_ans, n_err)

    achieved = chosen_leg is not None
    if chosen_leg is not None:
        cutoff, _, _ = chosen_leg
        margin = margin_for_cutoff(cutoff, noise_band=noise_band_f)
        actual_ans = sum(1 for d in dists if d > noise_band_f + margin)
        actual_err = sum(1 for d, ok in paired if d > noise_band_f + margin and not ok)
        n_ans, n_err = actual_ans, actual_err
    else:
        max_d = blocks[0][0]
        margin = _margin_at_least_cutoff(max_d, noise_band=noise_band_f)
        actual_ans = sum(1 for d in dists if d > noise_band_f + margin)
        actual_err = sum(1 for d, ok in paired if d > noise_band_f + margin and not ok)
        n_ans, n_err = actual_ans, actual_err

    ucb = _clopper_pearson_upper(n_err, n_ans, delta_f) if n_ans > 0 else 1.0
    return float(margin), _meta(
        n_answered=n_ans,
        n_errors=n_err,
        error_ucb=ucb,
        achieved=achieved,
        n_hypotheses=1,
        delta_adjusted=delta_f,
        feasible=n_total >= min_n_unadj,
        min_n_required=min_n_unadj,
    )


def fit_noise_band(paired_scores: Any, *, score_step: float) -> float:
    """Fit half the largest paired movement plus one score step.
    For [setup, item, candidate] inputs, use signed differences between candidates.
    """
    np = _np()
    scores = np.asarray(paired_scores, dtype=np.float64)
    if scores.ndim not in (2, 3) or scores.shape[0] < 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for the same items in at least two setups.")
    if not math.isfinite(score_step) or score_step < 0:
        raise ValueError("Expected a finite, non-negative score step.")
    if scores.ndim == 2:
        spread = np.ptp(scores, axis=0).max()
    else:
        spread = max(np.ptp(a - b, axis=-1).max() for a, b in combinations(scores, 2))
    return float(spread) / 2 + score_step


_DECISION_FIELDS = (
    "threshold", "noise_band", "confidence_margin", "lead_confidence_margin", "fingerprint", "behaviour_digest",
    "verified_on", "fit_record", "on_mismatch", "refit_command", "lead_noise_band",
)
_SETUP_VARIANT_FIELDS = {"mlx_version", "chip_family"}


@dataclass(frozen=True)
class CalibrationProfile:
    """Opt-in calibration profile keyed by `(model_id, task_key)` with optional OOS threshold."""

    model_id: str
    task_key: str
    method: str
    platt_a: float = 1.0
    platt_b: float = 0.0
    temperature: float = 1.0
    type_temperatures: Mapping[str, float] | None = field(default=None, hash=False)
    oos_index: int | None = None
    oos_threshold: float | None = None
    threshold: float | None = None
    noise_band: float | None = None
    confidence_margin: float | None = None
    lead_confidence_margin: float | None = None
    fingerprint: Mapping[str, Any] | None = field(default=None, hash=False)
    behaviour_digest: str | None = None
    verified_on: tuple[Mapping[str, Any], ...] | None = field(default=None, hash=False)
    fit_record: Mapping[str, Any] | None = field(default=None, hash=False)
    on_mismatch: str | None = None
    refit_command: str | None = None
    lead_noise_band: float | None = None

    def __post_init__(self) -> None:
        if self.method not in ("platt", "temperature"):
            raise ValueError(f"Unsupported calibration method {self.method!r}")
        if self.method == "temperature" and (self.temperature <= 0.0 or not math.isfinite(self.temperature)):
            raise ValueError(f"Expected positive finite temperature, got {self.temperature}")
        if self.type_temperatures is not None:
            for q_key, t_val in self.type_temperatures.items():
                key_s = str(q_key).strip()
                tf = float(t_val)
                if not key_s or tf <= 0.0 or not math.isfinite(tf):
                    raise ValueError(
                        f"Expected positive finite type temperature for {q_key!r}, got {t_val}"
                    )
        if self.oos_index is not None and int(self.oos_index) < 0:
            raise ValueError(f"Expected non-negative oos_index, got {self.oos_index}")
        if self.oos_threshold is not None:
            tau = float(self.oos_threshold)
            if not math.isfinite(tau) or tau <= 0.0 or tau >= 1.0:
                raise ValueError(f"Expected finite oos_threshold in (0, 1), got {self.oos_threshold}")
        if self.threshold is not None and not math.isfinite(self.threshold):
            raise ValueError("Expected a finite decision threshold.")
        for width in (self.noise_band, self.lead_noise_band, self.confidence_margin, self.lead_confidence_margin):
            if width is not None and (not math.isfinite(width) or width < 0):
                raise ValueError("Expected finite, non-negative decision widths.")
        if self.on_mismatch not in (None, "uncertain", "answer", "error"):
            raise ValueError(f"Unsupported mismatch policy {self.on_mismatch!r}")
        if any(not _SETUP_VARIANT_FIELDS <= setup.keys() <= _SETUP_VARIANT_FIELDS | {"macos_build", "batch_size"}
               for setup in self.verified_on or ()):
            raise ValueError("Each verified setup must identify its MLX version and chip family.")

    def _setup_evidence(self, runtime: Mapping[str, Any] | None, digest: str | None) -> tuple[str | None, str | None]:
        pinned = self.fingerprint or {}
        exact = self.behaviour_digest is not None and digest == self.behaviour_digest
        digest_reason = None
        if self.behaviour_digest is not None and not exact:
            digest_reason = "behaviour digest missing" if digest is None else "behaviour digest differs"
        if not pinned and not self.verified_on:
            return digest_reason, None
        if runtime is None:
            return "runtime fingerprint unavailable", None
        setups = [({**pinned, **setup}, None) for setup in self.verified_on or ()]
        if pinned:
            setups.append((pinned, digest_reason))
        return compare_runtime_setup(runtime, setups, exact=exact)

    def _band_reason(
        self, score: float, threshold: float, band: float | None, *, margin: float | None = None,
    ) -> str | None:
        distance = abs(score - threshold)
        if band is not None and distance <= band:
            return "noise_band"
        eff_margin = self.confidence_margin if margin is None else margin
        width = (band or 0.0) + (eff_margin or 0.0)
        if eff_margin and distance <= width:
            return "confidence_margin"
        return None

    def _decision(self, verdict: str | int, reason: str | None, evidence: tuple[str | None, str | None]) -> Decision:
        mismatch, note = evidence
        refit = self.refit_command if mismatch else None
        if mismatch:
            if self.on_mismatch == "error":
                raise ValueError(mismatch)
            if self.on_mismatch != "answer":
                return Decision("uncertain", mismatch, refit)
        detail = mismatch or note
        message = f"{reason} ({detail})" if reason and detail else reason or detail
        return Decision("uncertain" if reason else verdict, message, refit)

    def decide(
        self, score: float, *, fingerprint: Mapping[str, Any] | None = None, behaviour_digest: str | None = None,
    ) -> Decision:
        """Compare a raw score to a threshold fitted in the same score units."""
        if not math.isfinite(score):
            raise ValueError("Expected a finite decision score.")
        threshold = self.threshold
        if threshold is None:
            raise ValueError("decide requires a fitted raw-score threshold.")
        return self._decision(
            "yes" if score >= threshold else "no",
            self._band_reason(score, threshold, self.noise_band),
            self._setup_evidence(fingerprint, behaviour_digest),
        )

    def decide_pick(
        self, scores: Sequence[float], *, floor_score: float | None = None,
        fingerprint: Mapping[str, Any] | None = None, behaviour_digest: str | None = None,
    ) -> Decision:
        """Choose the top candidate using its lead, with an optional out-of-scope floor."""
        if len(scores) == 0 or not all(math.isfinite(score) for score in scores):
            raise ValueError("Expected at least one finite candidate score.")
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        best = ranked[0]
        evidence = self._setup_evidence(fingerprint, behaviour_digest)
        if self.threshold is not None:
            observed = scores[best] if floor_score is None else floor_score
            if not math.isfinite(observed):
                raise ValueError("Expected a finite floor score.")
            floor_reason = self._band_reason(observed, self.threshold, self.noise_band, margin=self.confidence_margin)
            if observed < self.threshold or floor_reason:
                return self._decision("out_of_scope", floor_reason, evidence)
        lead = scores[best] - scores[ranked[1]] if len(ranked) > 1 else math.inf
        band = self.lead_noise_band
        if band is None and self.noise_band is not None:
            band = 2 * self.noise_band  # Two candidate scores can move in opposite directions.
        lead_margin = self.confidence_margin if self.lead_confidence_margin is None else self.lead_confidence_margin
        reason = self._band_reason(lead, 0.0, band, margin=lead_margin) or ("tie" if lead == 0 else None)
        return self._decision(best, reason, evidence)

    def resolve_type_temperature(self, qtype: str | None = None) -> float:
        """Resolve effective temperature for `qtype`, falling back cleanly to `self.temperature`."""
        if qtype is not None and self.type_temperatures is not None:
            key = str(qtype).strip()
            if key in self.type_temperatures:
                return float(self.type_temperatures[key])
        return float(self.temperature)

    def apply(self, values: Any, *, from_probs: bool = True, qtype: str | None = None) -> np.ndarray:
        if self.method == "platt":
            return apply_platt_scaling(values, self.platt_a, self.platt_b, from_probs=from_probs)
        return apply_multiclass_temperature(
            values, self.resolve_type_temperature(qtype), from_probs=from_probs
        )

    def predict_oos(self, values: Any, *, from_probs: bool = True) -> np.ndarray:
        """Apply calibration and evaluate the calibrated OOS decision rule."""
        np = _np()
        cal = self.apply(values, from_probs=from_probs)
        if self.method == "platt":
            tau = 0.5 if self.oos_threshold is None else float(self.oos_threshold)
            return np.asarray(cal, dtype=np.float64) >= tau
        if self.oos_index is None:
            raise ValueError("Cannot predict OOS on multiclass profile without oos_index.")
        if self.oos_threshold is not None:
            is_oos, _ = apply_oos_decision(cal, oos_index=int(self.oos_index), oos_threshold=float(self.oos_threshold))
            return is_oos
        mat = cal[None, :] if cal.ndim == 1 else cal
        return np.argmax(mat, axis=1) == int(self.oos_index)

    def apply_with_oos_alignment(self, values: Any, *, from_probs: bool = True) -> np.ndarray:
        """Return calibrated multiclass probs aligned to `oos_threshold` at 0.5/argmax when configured."""
        cal = self.apply(values, from_probs=from_probs)
        if self.method == "temperature" and self.oos_index is not None and self.oos_threshold is not None:
            return align_oos_probabilities(
                cal, oos_index=int(self.oos_index), oos_threshold=float(self.oos_threshold)
            )
        return cal

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_id": self.model_id,
            "task_key": self.task_key,
            "method": self.method,
            "platt_a": float(self.platt_a),
            "platt_b": float(self.platt_b),
            "temperature": float(self.temperature),
        }
        if self.type_temperatures is not None:
            payload["type_temperatures"] = {
                str(k).strip(): float(v) for k, v in self.type_temperatures.items()
            }
        if self.oos_index is not None:
            payload["oos_index"] = int(self.oos_index)
        if self.oos_threshold is not None:
            payload["oos_threshold"] = float(self.oos_threshold)
        decision = {key: getattr(self, key) for key in _DECISION_FIELDS if getattr(self, key) is not None}
        if decision:
            if self.verified_on is not None:
                decision["verified_on"] = [dict(setup) for setup in self.verified_on]
            payload.update(decision_profile_version=1, **deepcopy(decision))
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CalibrationProfile":
        raw_idx = raw.get("oos_index")
        raw_tau = raw.get("oos_threshold")
        raw_type_temps = raw.get("type_temperatures")
        if raw_type_temps is not None and not isinstance(raw_type_temps, Mapping):
            raise ValueError(f"Expected mapping for type_temperatures, got {type(raw_type_temps).__name__}")
        type_temps = (
            {str(k).strip(): float(v) for k, v in raw_type_temps.items()}
            if raw_type_temps is not None
            else None
        )
        decision_fields = {key: raw[key] for key in _DECISION_FIELDS if key in raw}
        if decision_fields.keys() == {"threshold"} and raw.get("decision_profile_version") != 1:
            decision_fields.clear()
        if decision_fields.get("verified_on") is not None:
            decision_fields["verified_on"] = tuple(decision_fields["verified_on"])
        return cls(
            model_id=str(raw["model_id"]),
            task_key=str(raw["task_key"]),
            method=str(raw["method"]),
            platt_a=float(raw.get("platt_a", 1.0)),
            platt_b=float(raw.get("platt_b", 0.0)),
            temperature=float(raw.get("temperature", 1.0)),
            type_temperatures=type_temps,
            oos_index=int(raw_idx) if raw_idx is not None else None,
            oos_threshold=float(raw_tau) if raw_tau is not None else None,
            **decision_fields,
        )


def fit_calibrated_profile(
    model_id: str,
    task_key: str,
    *,
    method: str,
    values: Any = None,
    labels: Any = None,
    from_probs: bool = True,
    oos_labels: Any = None,
    oos_index: int | None = None,
    oos_metric: str = "f1",
    reg: float = 1e-2,
    qtypes: Sequence[str] | None = None,
    soft_weight: float = 0.5,
    hard_labels: Any = None,
    logit_vectors: Any = None,
    soft_targets: Any = None,
    min_type_samples: int = 10,
) -> CalibrationProfile:
    """Fit a `CalibrationProfile` (Platt, scalar or two-level per-qtype temperature + optional OOS threshold)."""
    if values is not None and logit_vectors is not None:
        raise ValueError("Pass either values or logit_vectors, not both.")
    eff_values = logit_vectors if logit_vectors is not None else values
    eff_from_probs = False if logit_vectors is not None else from_probs
    if eff_values is None:
        raise ValueError("Must provide values or logit_vectors.")

    if method == "platt":
        if qtypes is not None or soft_targets is not None:
            raise ValueError("Two-level qtypes/soft_targets calibration requires method='temperature'.")
        eff_labels = hard_labels if hard_labels is not None else labels
        if eff_labels is None:
            raise ValueError("Must provide labels or hard_labels for Platt scaling.")
        a, b = fit_platt_scaling(eff_values, eff_labels, from_probs=eff_from_probs, reg=reg)
        tau_oos = None
        if oos_labels is not None:
            cal_p = apply_platt_scaling(eff_values, a, b, from_probs=eff_from_probs)
            tau_oos = fit_oos_threshold(cal_p, oos_labels, metric=oos_metric)
        return CalibrationProfile(
            model_id=model_id,
            task_key=task_key,
            method="platt",
            platt_a=a,
            platt_b=b,
            oos_threshold=tau_oos,
        )
    if method == "temperature":
        use_two_level = qtypes is not None
        use_soft_api = (
            use_two_level
            or soft_targets is not None
            or hard_labels is not None
            or logit_vectors is not None
        )
        type_mults: dict[str, float] | None = None
        eff_type_temps: dict[str, float] | None = None
        if use_soft_api:
            if soft_targets is not None:
                targets_arg = soft_targets
                eff_hard = hard_labels if hard_labels is not None else labels
            else:
                targets_arg = labels
                eff_hard = hard_labels
            if use_two_level:
                assert qtypes is not None
                temp, type_mults, eff_type_temps = fit_two_level_temperature(
                    eff_values,
                    targets_arg,
                    qtypes,
                    from_probs=eff_from_probs,
                    hard_labels=eff_hard,
                    soft_weight=soft_weight,
                    min_type_samples=min_type_samples,
                )
            else:
                temp = fit_soft_multiclass_temperature(
                    eff_values,
                    targets_arg,
                    from_probs=eff_from_probs,
                    hard_labels=eff_hard,
                    soft_weight=soft_weight,
                )
        else:
            if labels is None:
                raise ValueError("Must provide labels, hard_labels, or soft_targets for temperature scaling.")
            temp = fit_multiclass_temperature(eff_values, labels, from_probs=eff_from_probs)

        tau_oos = None
        if oos_labels is not None:
            if oos_index is None:
                raise ValueError("oos_index is required when oos_labels are provided for temperature scaling.")
            if use_two_level:
                assert qtypes is not None
                cal_p = apply_two_level_temperature(
                    eff_values, qtypes, temp, type_mults, from_probs=eff_from_probs
                )
            else:
                logp_rows_check, is_rect_check = _normalize_logp_rows(
                    eff_values, from_probs=eff_from_probs, eps=1e-30
                )
                if not is_rect_check:
                    raise ValueError(
                        "OOS thresholding with oos_labels/oos_index requires uniform class width K across all rows "
                        "(got ragged variable-K inputs)."
                    )
                cal_p = apply_multiclass_temperature(
                    _np().stack(logp_rows_check, axis=0), temp, from_probs=False
                )
            if isinstance(cal_p, list):
                raise ValueError(
                    "OOS thresholding with oos_labels/oos_index requires uniform class width K across all rows "
                    "(got ragged variable-K inputs)."
                )
            tau_oos = fit_oos_threshold(cal_p, oos_labels, oos_index=int(oos_index), metric=oos_metric)
        return CalibrationProfile(
            model_id=model_id,
            task_key=task_key,
            method="temperature",
            temperature=temp,
            type_temperatures=eff_type_temps,
            oos_index=int(oos_index) if oos_index is not None else None,
            oos_threshold=tau_oos,
        )
    raise ValueError(f"Unsupported calibration method {method!r}")


def stratified_kfold_indices(
    labels: Any,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold `(train_idx, val_idx)` split using pure NumPy."""
    np = _np()
    y = np.asarray(labels).reshape(-1)
    n = int(y.size)
    k = int(n_splits)
    if k < 2:
        raise ValueError(f"Expected n_splits >= 2, got {n_splits}")
    if n < k:
        raise ValueError(f"Cannot split {n} items into {k} folds.")

    rng = np.random.default_rng(int(seed))
    fold_bins: list[list[int]] = [[] for _ in range(k)]
    # Group deterministically by sorted unique label string/value
    unique_vals = sorted(set(y.tolist()), key=str)
    for cls_pos, val in enumerate(unique_vals):
        cls_idxs = np.flatnonzero(y == val)
        perm = cls_idxs[rng.permutation(cls_idxs.size)]
        for offset, item_idx in enumerate(perm.tolist()):
            fold_bins[(offset + cls_pos) % k].append(int(item_idx))

    all_idx = np.arange(n, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k):
        val_idx = np.asarray(sorted(fold_bins[f]), dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]
        splits.append((train_idx, val_idx))
    return splits


def fit_oof_calibrated_scores(
    values: Any,
    labels: Any,
    *,
    model_id: str,
    task_key: str,
    method: str,
    from_probs: bool = True,
    n_splits: int = 5,
    seed: int = 42,
    oos_labels: Any = None,
    oos_index: int | None = None,
    oos_metric: str = "f1",
    align_oos: bool = False,
    reg: float = 1e-2,
) -> dict[str, Any]:
    """Leakage-free out-of-fold calibration: every item is calibrated by a profile fit on other folds."""
    np = _np()
    arr = np.asarray(values, dtype=np.float64)
    lbl = np.asarray(labels).reshape(-1)
    if arr.shape[0] != lbl.shape[0]:
        raise ValueError(f"Shape mismatch: values={arr.shape} vs labels={lbl.shape}")
    oos_arr = np.asarray(oos_labels, dtype=np.int64).reshape(-1) if oos_labels is not None else None
    if oos_arr is not None and oos_arr.shape[0] != lbl.shape[0]:
        raise ValueError(f"Shape mismatch: oos_labels={oos_arr.shape} vs labels={lbl.shape}")

    folds = stratified_kfold_indices(lbl, n_splits=n_splits, seed=seed)
    cal_out = np.zeros_like(arr, dtype=np.float64)
    aligned_out = np.zeros_like(arr, dtype=np.float64)
    oos_preds = np.zeros(lbl.shape[0], dtype=bool)
    fold_profiles: list[CalibrationProfile] = []

    for train_idx, val_idx in folds:
        prof = fit_calibrated_profile(
            model_id,
            task_key,
            method=method,
            values=arr[train_idx],
            labels=lbl[train_idx],
            from_probs=from_probs,
            oos_labels=oos_arr[train_idx] if oos_arr is not None else None,
            oos_index=oos_index,
            oos_metric=oos_metric,
            reg=reg,
        )
        fold_profiles.append(prof)
        val_cal = prof.apply(arr[val_idx], from_probs=from_probs)
        cal_out[val_idx] = val_cal
        if align_oos and method == "temperature" and prof.oos_index is not None and prof.oos_threshold is not None:
            aligned_out[val_idx] = align_oos_probabilities(
                val_cal, oos_index=int(prof.oos_index), oos_threshold=float(prof.oos_threshold)
            )
        else:
            aligned_out[val_idx] = val_cal
        if oos_arr is not None or (method == "temperature" and oos_index is not None):
            oos_preds[val_idx] = prof.predict_oos(arr[val_idx], from_probs=from_probs)

    return {
        "calibrated": cal_out,
        "aligned": aligned_out,
        "oos_preds": oos_preds,
        "fold_profiles": fold_profiles,
    }


class DecisionCascadeScorer:
    """Task-aware 2-tier / 3-tier (`LayaHetero -> Kev-0.8B -> optional Kev-4B`) cascade with strict parity."""

    def __init__(
        self,
        primary: Any,
        escalation: Any | None = None,
        *,
        escalation_factory: Callable[[], Any] | None = None,
        tertiary: Any | None = None,
        tertiary_factory: Callable[[], Any] | None = None,
        binary_profile: CalibrationProfile | None = None,
        multiclass_profile: CalibrationProfile | None = None,
        escalation_binary_profile: CalibrationProfile | None = None,
        escalation_multiclass_profile: CalibrationProfile | None = None,
        tertiary_binary_profile: CalibrationProfile | None = None,
        tertiary_multiclass_profile: CalibrationProfile | None = None,
        stage2_profile: CalibrationProfile | None = None,
        escalation_stage2_profile: CalibrationProfile | None = None,
        tertiary_stage2_profile: CalibrationProfile | None = None,
        confidence_threshold: float = 0.50,
        tertiary_threshold: float = 0.50,
        stage3_abstain_threshold: float | None = None,
        binary_uncertainty_margin: float | None = None,
        binary_tertiary_margin: float | None = None,
        kev_batch_docs: int = 8,
        tertiary_batch_docs: int = 4,
    ) -> None:
        self.primary = primary
        self._escalation = escalation
        self._escalation_factory = escalation_factory
        self._owns_escalation = escalation is None and escalation_factory is not None
        self._tertiary = tertiary
        self._tertiary_factory = tertiary_factory
        self._owns_tertiary = tertiary is None and tertiary_factory is not None
        self.binary_profile = binary_profile
        self.multiclass_profile = multiclass_profile
        self.escalation_binary_profile = escalation_binary_profile
        self.escalation_multiclass_profile = escalation_multiclass_profile
        self.tertiary_binary_profile = tertiary_binary_profile
        self.tertiary_multiclass_profile = tertiary_multiclass_profile
        self.stage2_profile = stage2_profile
        self.escalation_stage2_profile = escalation_stage2_profile
        self.tertiary_stage2_profile = tertiary_stage2_profile
        self.confidence_threshold = float(confidence_threshold)
        self.tertiary_threshold = float(tertiary_threshold)
        self.stage3_abstain_threshold = self._validate_optional_threshold(
            stage3_abstain_threshold, name="stage3_abstain_threshold"
        )
        self.binary_uncertainty_margin = self._validate_optional_threshold(
            binary_uncertainty_margin, name="binary_uncertainty_margin"
        )
        self.binary_tertiary_margin = self._validate_optional_threshold(
            binary_tertiary_margin, name="binary_tertiary_margin"
        )
        self.kev_batch_docs = max(1, int(kev_batch_docs))
        self.tertiary_batch_docs = max(1, int(tertiary_batch_docs))
        self._closed = False

    @staticmethod
    def _validate_optional_threshold(val: float | None, *, name: str) -> float | None:
        if val is None:
            return None
        t = type(val)
        if isinstance(val, bool) or (t.__module__ == "numpy" and t.__name__ in ("bool", "bool_")):
            raise ValueError(f"{name} cannot be bool, got {val!r}.")
        fv = float(val)
        if math.isnan(fv):
            raise ValueError(f"{name} cannot be NaN.")
        return fv

    def apply_cascade_calibration(
        self,
        result: CascadeCalibrationResult,
        *,
        mode: str = "multiclass",
        strict: bool = False,
    ) -> None:
        """Apply FWER-certified thresholds from `calibrate_cascade_fwer` with strict fail-closed abstention."""
        if mode not in ("multiclass", "binary"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'multiclass' or 'binary'.")
        if not bool(getattr(result, "certified", False)):
            if strict:
                raise RuntimeError(
                    "Cascade calibration failed to certify any threshold tuple; "
                    "refusing to deploy uncertified thresholds."
                )
            # Fail-closed: escalate and abstain 100% of items across both multiclass and binary paths.
            self.confidence_threshold = math.inf
            self.tertiary_threshold = math.inf
            self.binary_uncertainty_margin = math.inf
            self.binary_tertiary_margin = math.inf
            self.stage3_abstain_threshold = math.inf
            return

        thresholds = getattr(result, "thresholds", None)
        if thresholds is None or len(thresholds) != 3:
            raise ValueError("Certified CascadeCalibrationResult must carry a 3-tuple of thresholds.")
        tau1 = self._validate_optional_threshold(thresholds[0], name="thresholds[0]")
        tau2 = self._validate_optional_threshold(thresholds[1], name="thresholds[1]")
        tau3 = self._validate_optional_threshold(thresholds[2], name="thresholds[2]")
        assert tau1 is not None and tau2 is not None and tau3 is not None

        has_esc = self._escalation is not None or self._escalation_factory is not None
        has_tert = self._tertiary is not None or self._tertiary_factory is not None
        tau2_is_pos_inf = math.isinf(tau2) and tau2 > 0.0
        tau3_is_pos_inf = math.isinf(tau3) and tau3 > 0.0

        if has_esc and has_tert:
            # 3-tier topology (`primary -> escalation -> tertiary -> abstain`)
            eff_primary, eff_secondary, eff_abstain = tau1, tau2, tau3
        elif has_esc and not has_tert:
            # 2-tier topology (`primary -> escalation -> abstain`): requires canonical `tau3 == +inf`
            if not tau3_is_pos_inf:
                raise ValueError(
                    "Cannot apply 3-stage thresholds with active tau3 to a 2-tier DecisionCascadeScorer "
                    "without a tertiary backend (use canonical 2-stage grid_t3=[math.inf])."
                )
            eff_primary, eff_secondary, eff_abstain = tau1, tau2, tau2
        elif (not has_esc) and has_tert:
            # 2-tier topology (`primary -> tertiary -> abstain`): primary escalates via `tertiary_threshold` / `binary_tertiary_margin`
            if not tau3_is_pos_inf:
                raise ValueError(
                    "Cannot apply 3-stage thresholds with active tau3 to a 2-tier (primary -> tertiary) "
                    "DecisionCascadeScorer (use canonical 2-stage grid_t3=[math.inf])."
                )
            eff_primary, eff_secondary, eff_abstain = tau1, tau1, tau2
        else:
            # 1-tier topology (`primary -> abstain`): requires canonical `tau2 == tau3 == +inf`
            if not (tau2_is_pos_inf and tau3_is_pos_inf):
                raise ValueError(
                    "Cannot apply multi-stage thresholds with active tau2/tau3 to a 1-tier "
                    "DecisionCascadeScorer (use canonical 1-stage grid_t2=[math.inf], grid_t3=[math.inf])."
                )
            eff_primary, eff_secondary, eff_abstain = tau1, math.inf, tau1

        if mode == "multiclass":
            self.confidence_threshold = eff_primary
            self.tertiary_threshold = eff_secondary
            self.stage3_abstain_threshold = eff_abstain
        else:
            self.binary_uncertainty_margin = eff_primary
            self.binary_tertiary_margin = eff_secondary
            self.stage3_abstain_threshold = eff_abstain

    def _get_escalation(self) -> Any | None:
        if self._escalation is None and self._escalation_factory is not None:
            self._escalation = self._escalation_factory()
        return self._escalation

    def _get_tertiary(self) -> Any | None:
        if self._tertiary is None and self._tertiary_factory is not None:
            self._tertiary = self._tertiary_factory()
        return self._tertiary

    @staticmethod
    def _extract_qtype(qdef: Mapping[str, Any] | None) -> str | None:
        if qdef is None:
            return None
        raw = qdef.get("type")
        if raw is None:
            return None
        key = str(raw).strip()
        return key or None

    @staticmethod
    def _backend_applied_type_temperature(backend: Any, qtype: str | None) -> bool:
        """Return True when `backend` already applied `type_temperatures[qtype]` during scoring."""
        if backend is None or qtype is None:
            return False
        type_temps = getattr(backend, "type_temperatures", None)
        if not isinstance(type_temps, Mapping):
            return False
        return str(qtype).strip() in type_temps

    @classmethod
    def _apply_multiclass_profile(
        cls,
        probs: Any,
        profile: CalibrationProfile | None,
        *,
        backend: Any,
        qtype: str | None,
    ) -> Any:
        if profile is None:
            return probs
        if profile.method == "temperature" and cls._backend_applied_type_temperature(backend, qtype):
            return probs
        return profile.apply(probs, from_probs=True, qtype=qtype)

    @staticmethod
    def _extract_noul_prob(raw_entry: Any) -> float:
        probs = raw_entry[0][0]
        if len(probs) >= 2:
            return float(probs[1])
        return float(probs[0])

    @staticmethod
    def _resolve_stage1_labels(
        stage1_qdef: Mapping[str, Any],
        stage1_labels: Sequence[str] | None,
        k_dim: int,
    ) -> list[str]:
        if stage1_labels is not None:
            return list(stage1_labels)
        opts = stage1_qdef.get("options")
        if opts is not None:
            return [str(opt) for opt in opts]
        crit = stage1_qdef.get("criteria")
        if isinstance(crit, Mapping):
            return [str(k) for k in crit.keys()]
        if isinstance(crit, Sequence) and not isinstance(crit, (str, bytes)):
            return [str(c) for c in crit]
        return [str(i) for i in range(k_dim)]

    @staticmethod
    def _finalize_tier_multiclass(
        p_cal_row: Any,
        profile: CalibrationProfile | None,
        labels: Sequence[str],
        oos_label: str,
        align_oos_probs: bool,
    ) -> tuple[list[float], list[float], str, bool]:
        np = _np()
        p_cal = np.asarray(p_cal_row, dtype=np.float64).reshape(-1)
        oos_idx: int | None = None
        if profile is not None and profile.oos_index is not None:
            oos_idx = int(profile.oos_index)
        elif oos_label in labels:
            oos_idx = list(labels).index(oos_label)

        if profile is not None and profile.oos_threshold is not None and oos_idx is not None:
            tau_oos = float(profile.oos_threshold)
            is_oos_arr, pred_idx_arr = apply_oos_decision(p_cal, oos_index=oos_idx, oos_threshold=tau_oos)
            is_oos = bool(is_oos_arr[0])
            dom = labels[int(pred_idx_arr[0])]
            p_out = (
                align_oos_probabilities(p_cal, oos_index=oos_idx, oos_threshold=tau_oos)
                if align_oos_probs
                else p_cal
            )
        else:
            pred_idx = int(np.argmax(p_cal))
            dom = labels[pred_idx]
            is_oos = dom == oos_label
            p_out = p_cal

        return (
            [float(x) for x in p_out.tolist()],
            [float(x) for x in p_cal.tolist()],
            str(dom),
            bool(is_oos),
        )

    def score_binary_batch(
        self,
        states: Sequence[Any],
        qdef: Mapping[str, Any],
        *,
        on_truncate: str = "ignore",
    ) -> list[float]:
        """Score binary (`noul`) tasks on primary with optional Platt calibration (no Kev escalation)."""
        if not states:
            return []
        np = _np()
        encoded = [self.primary.encode_item(st, qdef, on_truncate=on_truncate) for st in states]
        raw_probs = np.asarray(self.primary.score_noul_batch(encoded), dtype=np.float64)
        if self.binary_profile is not None:
            cal = self.binary_profile.apply(raw_probs, from_probs=True)
            return [float(x) for x in cal.tolist()]
        return [float(x) for x in raw_probs.tolist()]

    def score_binary_cascade(
        self,
        states: Sequence[Any],
        qdef: Mapping[str, Any],
        *,
        uncertainty_margin: float | None = None,
        tertiary_margin: float | None = None,
        on_truncate: str = "ignore",
    ) -> dict[str, Any]:
        """Score binary (`noul`) tasks across primary -> escalation -> optional tertiary with per-tier Platt parity."""
        n_items = len(states)
        raw_margin_esc = (
            uncertainty_margin
            if uncertainty_margin is not None
            else (self.binary_uncertainty_margin if self.binary_uncertainty_margin is not None else 0.0)
        )
        raw_margin_tert = (
            tertiary_margin
            if tertiary_margin is not None
            else (self.binary_tertiary_margin if self.binary_tertiary_margin is not None else 0.0)
        )
        validated_esc = self._validate_optional_threshold(raw_margin_esc, name="uncertainty_margin")
        validated_tert = self._validate_optional_threshold(raw_margin_tert, name="tertiary_margin")
        assert validated_esc is not None and validated_tert is not None
        margin_esc = max(0.0, validated_esc)
        margin_tert = max(0.0, validated_tert)
        if n_items == 0:
            out_empty: dict[str, Any] = {
                "probs": [],
                "escalated_indices": [],
                "tertiary_escalated_indices": [],
                "tier_counts": {"primary": 0, "escalation": 0, "tertiary": 0},
            }
            if self.stage3_abstain_threshold is not None:
                out_empty["abstained_indices"] = []
            return out_empty

        np = _np()
        encoded = [self.primary.encode_item(st, qdef, on_truncate=on_truncate) for st in states]
        raw_probs = np.asarray(self.primary.score_noul_batch(encoded), dtype=np.float64)
        prim_cal = (
            np.asarray(self.binary_profile.apply(raw_probs, from_probs=True), dtype=np.float64)
            if self.binary_profile is not None
            else np.clip(raw_probs, 1e-12, 1.0 - 1e-12)
        )
        final_probs = [float(x) for x in prim_cal.tolist()]

        has_esc = self._escalation is not None or self._escalation_factory is not None
        has_tert = self._tertiary is not None or self._tertiary_factory is not None
        esc_idx: list[int] = []
        tert_idx: list[int] = []
        if has_esc and margin_esc > 0.0:
            esc_idx = [
                i
                for i in range(n_items)
                if (not math.isfinite(final_probs[i])) or abs(final_probs[i] - 0.5) < margin_esc
            ]
        elif (not has_esc) and has_tert and margin_tert > 0.0:
            tert_idx = [
                i
                for i in range(n_items)
                if (not math.isfinite(final_probs[i])) or abs(final_probs[i] - 0.5) < margin_tert
            ]

        if esc_idx:
            esc_backend = self._get_escalation()
            if esc_backend is None:
                raise RuntimeError("Escalation items requested without an escalation backend.")
            esc_raw = esc_backend.score_multi_states(
                [(states[i], [qdef]) for i in esc_idx],
                batch_docs=self.kev_batch_docs,
            )
            esc_p_raw = np.asarray([self._extract_noul_prob(r) for r in esc_raw], dtype=np.float64)
            esc_cal = (
                np.asarray(self.escalation_binary_profile.apply(esc_p_raw, from_probs=True), dtype=np.float64)
                if self.escalation_binary_profile is not None
                else np.clip(esc_p_raw, 1e-12, 1.0 - 1e-12)
            )
            for idx, p_val in zip(esc_idx, esc_cal.tolist()):
                pv = float(p_val)
                final_probs[idx] = pv
                if has_tert and margin_tert > 0.0 and ((not math.isfinite(pv)) or abs(pv - 0.5) < margin_tert):
                    tert_idx.append(idx)

        if tert_idx:
            tert_backend = self._get_tertiary()
            if tert_backend is None:
                raise RuntimeError("Tertiary escalation items requested without a tertiary backend.")
            tert_raw = tert_backend.score_multi_states(
                [(states[i], [qdef]) for i in tert_idx],
                batch_docs=self.tertiary_batch_docs,
            )
            tert_p_raw = np.asarray([self._extract_noul_prob(r) for r in tert_raw], dtype=np.float64)
            tert_cal = (
                np.asarray(self.tertiary_binary_profile.apply(tert_p_raw, from_probs=True), dtype=np.float64)
                if self.tertiary_binary_profile is not None
                else np.clip(tert_p_raw, 1e-12, 1.0 - 1e-12)
            )
            for idx, p_val in zip(tert_idx, tert_cal.tolist()):
                final_probs[idx] = float(p_val)

        esc_set = set(esc_idx) - set(tert_idx)
        tert_set = set(tert_idx)
        prim_cnt = n_items - len(esc_set) - len(tert_set)
        out_bin: dict[str, Any] = {
            "probs": final_probs,
            "escalated_indices": esc_idx,
            "tertiary_escalated_indices": tert_idx,
            "tier_counts": {
                "primary": int(prim_cnt),
                "escalation": int(len(esc_set)),
                "tertiary": int(len(tert_set)),
            },
        }
        if self.stage3_abstain_threshold is not None:
            if has_tert:
                final_tier_indices = tert_idx
            elif has_esc:
                final_tier_indices = esc_idx
            else:
                final_tier_indices = list(range(n_items))
            out_bin["abstained_indices"] = sorted(
                i
                for i in final_tier_indices
                if (not math.isfinite(final_probs[i])) or abs(final_probs[i] - 0.5) < self.stage3_abstain_threshold
            )
        return out_bin

    def score_multiclass_cascade(
        self,
        states: Sequence[Any],
        stage1_qdef: Mapping[str, Any],
        *,
        stage1_labels: Sequence[str] | None = None,
        stage2_qdefs: Mapping[str, Mapping[str, Any]] | None = None,
        oos_label: str = "out_of_scope",
        tau: float | None = None,
        tertiary_tau: float | None = None,
        align_oos_probs: bool = True,
        calibrate_stage2: bool = False,
        on_truncate: str = "ignore",
    ) -> dict[str, Any]:
        """Run Stage-1 on primary, calibrate, and escalate uncertain items (`< tau` -> Kev-0.8B -> `< tertiary_tau` -> Kev-4B)."""
        n_items = len(states)
        eff_tau_raw = self.confidence_threshold if tau is None else tau
        eff_tert_raw = self.tertiary_threshold if tertiary_tau is None else tertiary_tau
        eff_tau_v = self._validate_optional_threshold(eff_tau_raw, name="tau")
        eff_tert_v = self._validate_optional_threshold(eff_tert_raw, name="tertiary_tau")
        assert eff_tau_v is not None and eff_tert_v is not None
        eff_tau = eff_tau_v
        eff_tert_tau = eff_tert_v
        if n_items == 0:
            out_mc_empty: dict[str, Any] = {
                "stage1_probs": [],
                "stage1_probs_calibrated": [],
                "stage1_pred_domains": [],
                "oos_preds": [],
                "stage2_preds": [],
                "escalated_indices": [],
                "tertiary_escalated_indices": [],
                "tier_counts": {"primary": 0, "escalation": 0, "tertiary": 0},
                "esc_count": 0,
                "esc_rate": 0.0,
                "tertiary_count": 0,
                "tertiary_rate": 0.0,
                "tau": eff_tau,
                "tertiary_tau": eff_tert_tau,
            }
            if self.stage3_abstain_threshold is not None:
                out_mc_empty["abstained_indices"] = []
            return out_mc_empty

        np = _np()
        s1_qtype = self._extract_qtype(stage1_qdef)
        s1_encs = [self.primary.encode_item(st, stage1_qdef, on_truncate=on_truncate) for st in states]
        s1_raw = check_probability_validity(self.primary.score_choice_batch(s1_encs))
        s1_cal = self._apply_multiclass_profile(
            s1_raw,
            self.multiclass_profile,
            backend=self.primary,
            qtype=s1_qtype,
        )

        labels = self._resolve_stage1_labels(stage1_qdef, stage1_labels, s1_cal.shape[1])
        top1_vals = np.max(s1_cal, axis=1)

        has_escalation = self._escalation is not None or self._escalation_factory is not None
        has_tertiary = self._tertiary is not None or self._tertiary_factory is not None
        esc_idx: list[int] = []
        tert_idx: list[int] = []
        if has_escalation and eff_tau > 0.0:
            keep_idx = [i for i in range(n_items) if float(top1_vals[i]) >= eff_tau]
            esc_idx = [i for i in range(n_items) if float(top1_vals[i]) < eff_tau]
        elif (not has_escalation) and has_tertiary and eff_tert_tau > 0.0:
            keep_idx = [i for i in range(n_items) if float(top1_vals[i]) >= eff_tert_tau]
            tert_idx = [i for i in range(n_items) if float(top1_vals[i]) < eff_tert_tau]
        else:
            keep_idx = list(range(n_items))

        s1_final: list[list[float]] = [[] for _ in range(n_items)]
        s1_cal_final: list[list[float]] = [[] for _ in range(n_items)]
        s1_domains: list[str] = ["" for _ in range(n_items)]
        oos_preds: list[bool] = [False] * n_items
        s2_final: list[tuple[str, list[float]] | None] = [None] * n_items
        abstained_indices: list[int] = []
        abstain_thresh = self.stage3_abstain_threshold
        primary_is_final = (not has_escalation) and (not has_tertiary)
        escalation_is_final = has_escalation and (not has_tertiary)

        # Primary Stage 2 for confident items
        prim_s2_idxs: list[int] = []
        prim_s2_doms: list[str] = []
        prim_s2_encs: list[Any] = []
        for idx in keep_idx:
            p_out, p_cal_row, dom, is_oos = self._finalize_tier_multiclass(
                s1_cal[idx], self.multiclass_profile, labels, oos_label, align_oos_probs
            )
            s1_final[idx] = p_out
            s1_cal_final[idx] = p_cal_row
            s1_domains[idx] = dom
            oos_preds[idx] = is_oos
            if primary_is_final and abstain_thresh is not None and float(top1_vals[idx]) < abstain_thresh:
                abstained_indices.append(idx)
                continue
            if stage2_qdefs is not None and not is_oos and dom in stage2_qdefs:
                prim_s2_idxs.append(idx)
                prim_s2_doms.append(dom)
                prim_s2_encs.append(
                    self.primary.encode_item(states[idx], stage2_qdefs[dom], on_truncate=on_truncate)
                )
        if prim_s2_encs:
            p2_batch = self.primary.score_choice_batch(prim_s2_encs)
            eff_prim_s2_prof = (
                self.stage2_profile
                if self.stage2_profile is not None
                else (self.multiclass_profile if calibrate_stage2 else None)
            )
            for idx, dom, p2 in zip(prim_s2_idxs, prim_s2_doms, p2_batch):
                p2_valid = check_probability_validity(p2)
                s2_qtype = self._extract_qtype(stage2_qdefs[dom]) if stage2_qdefs is not None else None
                p2_cal = self._apply_multiclass_profile(
                    p2_valid,
                    eff_prim_s2_prof,
                    backend=self.primary,
                    qtype=s2_qtype,
                )
                s2_final[idx] = (dom, [float(x) for x in p2_cal.tolist()])

        # Tier-2 lazy escalation (e.g. Kev-0.8B) for low-confidence primary items
        esc_kept_count = 0
        if esc_idx:
            esc_backend = self._get_escalation()
            if esc_backend is None:
                raise RuntimeError("Escalation items requested without an escalation backend.")
            esc_s1_raw = esc_backend.score_multi_states(
                [(states[i], [stage1_qdef]) for i in esc_idx],
                batch_docs=self.kev_batch_docs,
            )
            esc_s1_mat = check_probability_validity([r[0][0] for r in esc_s1_raw])
            esc_s1_cal = self._apply_multiclass_profile(
                esc_s1_mat,
                self.escalation_multiclass_profile,
                backend=esc_backend,
                qtype=s1_qtype,
            )

            esc_s2_idxs: list[int] = []
            esc_s2_doms: list[str] = []
            esc_s2_pairs: list[tuple[Any, list[Mapping[str, Any]]]] = []
            for row_pos, idx in enumerate(esc_idx):
                p_row = esc_s1_cal[row_pos]
                if has_tertiary and eff_tert_tau > 0.0 and float(np.max(p_row)) < eff_tert_tau:
                    tert_idx.append(idx)
                    continue
                esc_kept_count += 1
                p_out, p_cal_row, dom, is_oos = self._finalize_tier_multiclass(
                    p_row, self.escalation_multiclass_profile, labels, oos_label, align_oos_probs
                )
                s1_final[idx] = p_out
                s1_cal_final[idx] = p_cal_row
                s1_domains[idx] = dom
                oos_preds[idx] = is_oos
                if escalation_is_final and abstain_thresh is not None and float(np.max(p_row)) < abstain_thresh:
                    abstained_indices.append(idx)
                    continue
                if stage2_qdefs is not None and not is_oos and dom in stage2_qdefs:
                    esc_s2_idxs.append(idx)
                    esc_s2_doms.append(dom)
                    esc_s2_pairs.append((states[idx], [stage2_qdefs[dom]]))
            if esc_s2_pairs:
                esc_s2_raw = esc_backend.score_multi_states(
                    esc_s2_pairs, batch_docs=self.kev_batch_docs
                )
                eff_esc_s2_prof = (
                    self.escalation_stage2_profile
                    if self.escalation_stage2_profile is not None
                    else (self.escalation_multiclass_profile if calibrate_stage2 else None)
                )
                for idx, dom, r2 in zip(esc_s2_idxs, esc_s2_doms, esc_s2_raw):
                    p2_valid = check_probability_validity(r2[0][0])
                    s2_qtype = self._extract_qtype(stage2_qdefs[dom]) if stage2_qdefs is not None else None
                    p2_cal = self._apply_multiclass_profile(
                        p2_valid,
                        eff_esc_s2_prof,
                        backend=esc_backend,
                        qtype=s2_qtype,
                    )
                    s2_final[idx] = (dom, [float(x) for x in p2_cal.tolist()])

        # Tier-3 optional lazy escalation (e.g. Kev-4B) for items still uncertain after Tier 2
        if tert_idx:
            tert_backend = self._get_tertiary()
            if tert_backend is None:
                raise RuntimeError("Tertiary escalation items requested without a tertiary backend.")
            tert_s1_raw = tert_backend.score_multi_states(
                [(states[i], [stage1_qdef]) for i in tert_idx],
                batch_docs=self.tertiary_batch_docs,
            )
            tert_s1_mat = check_probability_validity([r[0][0] for r in tert_s1_raw])
            tert_s1_cal = self._apply_multiclass_profile(
                tert_s1_mat,
                self.tertiary_multiclass_profile,
                backend=tert_backend,
                qtype=s1_qtype,
            )

            tert_s2_idxs: list[int] = []
            tert_s2_doms: list[str] = []
            tert_s2_pairs: list[tuple[Any, list[Mapping[str, Any]]]] = []
            for row_pos, idx in enumerate(tert_idx):
                p_out, p_cal_row, dom, is_oos = self._finalize_tier_multiclass(
                    tert_s1_cal[row_pos], self.tertiary_multiclass_profile, labels, oos_label, align_oos_probs
                )
                s1_final[idx] = p_out
                s1_cal_final[idx] = p_cal_row
                s1_domains[idx] = dom
                oos_preds[idx] = is_oos
                if abstain_thresh is not None and float(np.max(tert_s1_cal[row_pos])) < abstain_thresh:
                    abstained_indices.append(idx)
                    continue
                if stage2_qdefs is not None and not is_oos and dom in stage2_qdefs:
                    tert_s2_idxs.append(idx)
                    tert_s2_doms.append(dom)
                    tert_s2_pairs.append((states[idx], [stage2_qdefs[dom]]))
            if tert_s2_pairs:
                tert_s2_raw = tert_backend.score_multi_states(
                    tert_s2_pairs, batch_docs=self.tertiary_batch_docs
                )
                eff_tert_s2_prof = (
                    self.tertiary_stage2_profile
                    if self.tertiary_stage2_profile is not None
                    else (self.tertiary_multiclass_profile if calibrate_stage2 else None)
                )
                for idx, dom, r2 in zip(tert_s2_idxs, tert_s2_doms, tert_s2_raw):
                    p2_valid = check_probability_validity(r2[0][0])
                    s2_qtype = self._extract_qtype(stage2_qdefs[dom]) if stage2_qdefs is not None else None
                    p2_cal = self._apply_multiclass_profile(
                        p2_valid,
                        eff_tert_s2_prof,
                        backend=tert_backend,
                        qtype=s2_qtype,
                    )
                    s2_final[idx] = (dom, [float(x) for x in p2_cal.tolist()])

        out_mc: dict[str, Any] = {
            "stage1_probs": s1_final,
            "stage1_probs_calibrated": s1_cal_final,
            "stage1_pred_domains": s1_domains,
            "oos_preds": oos_preds,
            "stage2_preds": s2_final,
            "escalated_indices": esc_idx,
            "tertiary_escalated_indices": tert_idx,
            "tier_counts": {
                "primary": len(keep_idx),
                "escalation": esc_kept_count,
                "tertiary": len(tert_idx),
            },
            "esc_count": len(esc_idx),
            "esc_rate": float(len(esc_idx)) / float(n_items),
            "tertiary_count": len(tert_idx),
            "tertiary_rate": float(len(tert_idx)) / float(n_items),
            "tau": eff_tau,
            "tertiary_tau": eff_tert_tau,
        }
        if abstain_thresh is not None:
            out_mc["abstained_indices"] = sorted(abstained_indices)
        return out_mc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_exc: BaseException | None = None
        for obj, owned in (
            (self.primary, True),
            (self._escalation, self._owns_escalation),
            (self._tertiary, self._owns_tertiary),
        ):
            if owned and obj is not None and hasattr(obj, "close") and callable(obj.close):
                try:
                    obj.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "DecisionCascadeScorer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def wilson_ci95(hits: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson confidence interval ``(low, high)`` in [0, 1]."""
    if total <= 0:
        return 0.0, 1.0
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    """Two-sided exact McNemar binomial p-value for paired discordant counts ``(b_only, c_only)``."""
    n = int(b_only) + int(c_only)
    if n <= 0:
        return 1.0
    k = min(int(b_only), int(c_only))
    lg_n1 = math.lgamma(n + 1)
    log_half_n = n * math.log(0.5)
    log_terms = [lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + log_half_n for j in range(k + 1)]
    max_lt = max(log_terms)
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def _extract_correct(row: Mapping[str, Any]) -> bool:
    for key in ("correct", "is_correct", "hit"):
        if key in row and row[key] is not None:
            return bool(row[key])
    if row.get("pick") is not None and row.get("gold") is not None:
        return row["pick"] == row["gold"]
    raise KeyError(f"No correctness key or pick/gold pair present in row {row!r}")


def _extract_truncated(row: Mapping[str, Any], flags: Sequence[str]) -> bool:
    for key in flags:
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, bool):
            if val:
                return True
        elif isinstance(val, (int, float)):
            if val > 0:
                return True
        elif val:
            return True
    return False


def analyze_c1_slice(
    skywork_rows: Mapping[str, Mapping[str, Any]],
    genrm_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired Skywork vs GenRM comparison on all shared items and on the untruncated intersection."""
    shared_ids = sorted(skywork_rows.keys() & genrm_rows.keys())
    if not shared_ids:
        raise ValueError("No overlapping item IDs between Skywork and GenRM inputs.")

    has_subsets = any(
        isinstance((skywork_rows[i].get("subset") or genrm_rows[i].get("subset")), str)
        and str(skywork_rows[i].get("subset") or genrm_rows[i].get("subset")).strip()
        for i in shared_ids
    )

    def _summarize(ids: Sequence[str], *, include_subsets: bool = False) -> dict[str, Any]:
        n = len(ids)
        sky_hits = 0
        gen_hits = 0
        sky_only = 0
        gen_only = 0
        by_sub_ids: dict[str, list[str]] = {}
        for ident in ids:
            s_ok = _extract_correct(skywork_rows[ident])
            g_ok = _extract_correct(genrm_rows[ident])
            sky_hits += int(s_ok)
            gen_hits += int(g_ok)
            if s_ok and not g_ok:
                sky_only += 1
            elif g_ok and not s_ok:
                gen_only += 1
            if include_subsets and has_subsets:
                sub = skywork_rows[ident].get("subset") or genrm_rows[ident].get("subset")
                if isinstance(sub, str) and sub.strip():
                    by_sub_ids.setdefault(sub.strip(), []).append(ident)
        sky_acc = (sky_hits / n) if n else None
        gen_acc = (gen_hits / n) if n else None
        summary: dict[str, Any] = {
            "n": n,
            "skywork_correct": sky_hits,
            "skywork_acc": sky_acc,
            "skywork_wilson95": list(wilson_ci95(sky_hits, n)) if n else None,
            "genrm_correct": gen_hits,
            "genrm_acc": gen_acc,
            "genrm_wilson95": list(wilson_ci95(gen_hits, n)) if n else None,
            "paired_diff": (sky_acc - gen_acc) if (sky_acc is not None and gen_acc is not None) else None,
            "skywork_only": sky_only,
            "genrm_only": gen_only,
            "exact_mcnemar_p": exact_mcnemar_p(sky_only, gen_only),
        }
        if include_subsets and by_sub_ids:
            summary["by_subset"] = {k: _summarize(v) for k, v in sorted(by_sub_ids.items())}
        return summary

    trunc_flags = (
        "truncated",
        "is_truncated",
        "context_truncated",
        "input_truncated",
        "prompt_truncated",
        "cand_truncated",
        "possibly_cropped",
        "truncated_candidates",
    )
    untruncated_ids: list[str] = []
    truncated_ids: list[str] = []
    sky_trunc = 0
    gen_trunc = 0
    for ident in shared_ids:
        st = _extract_truncated(skywork_rows[ident], trunc_flags)
        gt = _extract_truncated(genrm_rows[ident], trunc_flags)
        sky_trunc += int(st)
        gen_trunc += int(gt)
        if not st and not gt:
            untruncated_ids.append(ident)
        else:
            truncated_ids.append(ident)

    return {
        "all_shared": _summarize(shared_ids, include_subsets=True),
        "skywork_truncated": sky_trunc,
        "genrm_truncated": gen_trunc,
        "untruncated_intersection": _summarize(untruncated_ids, include_subsets=True),
        "truncated_only": _summarize(truncated_ids, include_subsets=True),
    }


# Lazy PEP-562 re-exports from `fast_shared.conformal_ltt` (zero duplicated LTT/Clopper-Pearson code,
# while preserving pure-stdlib import speed when `calibration.py` is imported without `numpy`).
_LAZY_CONFORMAL_LTT_EXPORTS: dict[str, str] = {
    "CascadeCalibrationResult": "CascadeCalibrationResult",
    "CascadeRouteDecision": "CascadeRouteDecision",
    "CrossoverLawDiagnostics": "CrossoverLawDiagnostics",
    "ExactBinomialPValueTable": "ExactBinomialPValueTable",
    "ParetoLttFstResult": "ParetoLttFstResult",
    "_ExactBinomialPValueTable": "ExactBinomialPValueTable",
    "calibrate_cascade_fwer": "calibrate_cascade_fwer",
    "clopper_pearson_upper": "clopper_pearson_upper",
    "compute_cascade_crossover_law": "compute_cascade_crossover_law",
    "evaluate_cascade_grid": "evaluate_cascade_grid",
    "evaluate_cascade_single": "evaluate_cascade_single",
    "exact_binom_cdf": "exact_binom_cdf",
    "extract_pareto_frontier": "extract_pareto_frontier",
    "mtp_bonferroni": "mtp_bonferroni",
    "mtp_cyclic_fallback": "mtp_cyclic_fallback",
    "mtp_fixed_sequence": "mtp_fixed_sequence",
    "mtp_weighted_holm": "mtp_weighted_holm",
    "pareto_ltt_fst": "pareto_ltt_fst",
    "select_cascade_calibration_route": "select_cascade_calibration_route",
    "validate_disjoint_splits": "validate_disjoint_splits",
    "verify_binomial_table_parity": "verify_binomial_table_parity",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_CONFORMAL_LTT_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    mod = import_module("fast_shared.conformal_ltt")
    val = getattr(mod, target)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "CalibrationProfile",
    "CascadeCalibrationResult",
    "CascadeRouteDecision",
    "CrossoverLawDiagnostics",
    "Decision",
    "DecisionCascadeScorer",
    "ExactBinomialPValueTable",
    "ParetoLttFstResult",
    "align_oos_probabilities",
    "analyze_c1_slice",
    "apply_multiclass_temperature",
    "apply_oos_decision",
    "apply_platt_scaling",
    "apply_two_level_temperature",
    "calibrate_cascade_fwer",
    "check_probability_validity",
    "clopper_pearson_upper",
    "compute_cascade_crossover_law",
    "evaluate_cascade_grid",
    "evaluate_cascade_single",
    "exact_binom_cdf",
    "exact_mcnemar_p",
    "extract_pareto_frontier",
    "fit_calibrated_profile",
    "fit_conformal_margin",
    "fit_multiclass_temperature",
    "fit_noise_band",
    "fit_oof_calibrated_scores",
    "fit_oos_threshold",
    "fit_platt_scaling",
    "fit_score_threshold",
    "fit_soft_multiclass_temperature",
    "fit_two_level_temperature",
    "mtp_bonferroni",
    "mtp_cyclic_fallback",
    "mtp_fixed_sequence",
    "mtp_weighted_holm",
    "pareto_ltt_fst",
    "select_cascade_calibration_route",
    "stratified_kfold_indices",
    "validate_disjoint_splits",
    "verify_binomial_table_parity",
    "wilson_ci95",
]
