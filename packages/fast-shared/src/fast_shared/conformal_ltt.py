"""Exact finite-sample Pareto-LTT-FST & Regime-Routed Cascade Calibration (Pure CPU / Stdlib + Lazy NumPy).

Canonical shared implementation (Theorem T3B-1 Part A) reused with zero duplication by both:
  - `fast_decision_models.calibration` (3-stage decision cascades & `DecisionCascadeScorer`), and
  - `fast_ocr.ocr_cascade_calibration` (3D OCR Split-CRC over `margin x D_clust x table_drift`).

Mathematical guarantees (all finite-sample exact, zero `scipy` or `mlx` dependencies):
  1. Exact Clopper-Pearson binomial p-values & upper confidence bounds reusing
     `fast_shared._selective_risk.{binom_cdf_le, clopper_pearson_ucb}` (conservatively super-uniform
     under arbitrary stage/threshold dependence, returning `1.0` strictly when `m == 0`).
  2. Berger's Intersection-Union Test (IUT) for simultaneous multi-risk control (`r_e2e` and `r_s1`)
     via `p_IUT = max(p_e2e, p_s1)` with zero Bonferroni tax across risk metrics.
  3. Disjoint two-split Pareto-LTT Fixed-Sequence Testing (`pareto_ltt_fst`):
     extracts the empirical Pareto frontier strictly on `D_design` (external dev proxy or
     data-independent split) and tests sequentially at full level `alpha` on strictly disjoint
     `D_cal` (zero post-selection leakage; exact finite-sample `FWER <= alpha`).
  4. Analytical crossover diagnostics (`compute_cascade_crossover_law`, Theorem A.2a / Prop A.2b /
     Design Rule A.2c) and zero-leakage pre-data router (`select_cascade_calibration_route`) plus
     exact union-bound `alpha_split_fallback` (`alpha_1 + alpha_2 = alpha`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import TYPE_CHECKING, Any

from ._selective_risk import binom_cdf_le, clopper_pearson_ucb

if TYPE_CHECKING:
    import numpy as np


def _np() -> Any:
    import numpy as np

    return np


# ---------------------------------------------------------------------------
# 1. Input & Disjoint-Split Validation Helpers (Fail-Closed)
# ---------------------------------------------------------------------------


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    t = type(val)
    return t.__module__ == "numpy" and t.__name__ in ("bool", "bool_")


def _validate_unit_open(val: Any, *, name: str) -> float:
    if _is_bool_like(val):
        raise ValueError(f"{name} cannot be bool, got {val!r}.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in (0, 1), got {val!r}.") from exc
    if not math.isfinite(fv) or not (0.0 < fv < 1.0):
        raise ValueError(f"{name} must lie strictly in (0, 1), got {val!r}.")
    return fv


def _validate_unit_closed(val: Any, *, name: str) -> float:
    if _is_bool_like(val):
        raise ValueError(f"{name} cannot be bool, got {val!r}.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in [0, 1], got {val!r}.") from exc
    if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {val!r}.")
    return fv


def _validate_positive_int(val: Any, *, name: str, minimum: int = 1) -> int:
    if _is_bool_like(val) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}.")
    iv = int(val)
    if iv < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}.")
    return iv


def _coerce_nonbool_int_array(values: Any, *, name: str) -> np.ndarray:
    """Coerce an array of counts to int64, strictly rejecting bools, NaN/Inf, and non-integral floats."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be an integer array, got {type(values).__name__}.")
    raw_arr = np.asarray(values)
    if raw_arr.dtype == np.bool_:
        raise ValueError(f"{name} cannot have boolean dtype.")
    if np.issubdtype(raw_arr.dtype, np.integer):
        return raw_arr.astype(np.int64, copy=False)
    if raw_arr.dtype == object:
        for item in raw_arr.reshape(-1).tolist():
            if _is_bool_like(item):
                raise ValueError(f"{name} cannot contain bool values, got {item!r}.")
    try:
        arr_f = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer values.") from exc
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if not bool(np.all(arr_f == np.trunc(arr_f))):
        raise ValueError(f"{name} must contain exact integer counts (got fractional floats).")
    if arr_f.size > 0 and (float(np.min(arr_f)) < -(1 << 62) or float(np.max(arr_f)) > (1 << 62)):
        raise ValueError(f"{name} values exceed safe int64 range.")
    return arr_f.astype(np.int64)


def _validate_unique_ids(
    ids: Sequence[Any],
    *,
    expected_len: int,
    name: str,
    context: str,
) -> list[Any]:
    """Validate sample/page IDs: non-string sequence, exact length, hashable, and intra-split unique."""
    if isinstance(ids, (str, bytes, bytearray)):
        raise ValueError(f"{context}: {name} must be a sequence of sample identifiers.")
    id_list = list(ids)
    if len(id_list) != expected_len:
        raise ValueError(f"{context}: {name} length ({len(id_list)}) != split length ({expected_len}).")
    try:
        uniq = set(id_list)
    except TypeError as exc:
        raise ValueError(f"{context}: {name} entries must be hashable identifiers.") from exc
    if len(uniq) != len(id_list):
        raise ValueError(
            f"{context}: {name} contains {len(id_list) - len(uniq)} duplicate sample identifiers; "
            "all identifiers within a split must be unique."
        )
    return id_list


def _coerce_finite_1d_float64(values: Any, *, name: str, allow_inf: bool = False) -> np.ndarray:
    """Coerce a 1D numeric sequence/array to lossless float64, rejecting bools and NaN (and Inf unless allowed)."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D numeric sequence, got {type(values).__name__}.")
    raw_arr = np.asarray(values)
    if raw_arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape={raw_arr.shape}.")
    if raw_arr.dtype == np.bool_:
        raise ValueError(f"{name} cannot have boolean dtype.")
    if raw_arr.dtype == object:
        for idx, item in enumerate(raw_arr.tolist()):
            if _is_bool_like(item):
                raise ValueError(f"{name}[{idx}] cannot be bool, got {item!r}.")
    try:
        arr = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if allow_inf:
        if bool(np.any(np.isnan(arr))):
            raise ValueError(f"{name} contains NaN values.")
    else:
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return arr


def _coerce_1d_bool(values: Any, *, name: str) -> np.ndarray:
    """Coerce a 1D correctness/flag array to bool, strictly rejecting NaN and non-binary values."""
    np = _np()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D boolean sequence, got {type(values).__name__}.")
    raw_arr = np.asarray(values)
    if raw_arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape={raw_arr.shape}.")
    if raw_arr.dtype == np.bool_:
        return raw_arr.copy()
    if raw_arr.dtype == object:
        out = np.empty(raw_arr.shape[0], dtype=bool)
        for idx, item in enumerate(raw_arr.tolist()):
            if _is_bool_like(item):
                out[idx] = bool(item)
            elif isinstance(item, numbers.Integral) and int(item) in (0, 1):
                out[idx] = bool(int(item))
            else:
                raise ValueError(f"{name}[{idx}] must be bool or binary 0/1, got {item!r}.")
        return out
    try:
        arr_f = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain boolean or binary 0/1 values.") from exc
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if not bool(np.all((arr_f == 0.0) | (arr_f == 1.0))):
        raise ValueError(f"{name} must contain only boolean or binary 0/1 values.")
    return arr_f == 1.0


def validate_disjoint_splits(
    dev_raw_arrays: Sequence[Any],
    cal_raw_arrays: Sequence[Any],
    *,
    dev_coerced_arrays: Sequence[np.ndarray] | None = None,
    cal_coerced_arrays: Sequence[np.ndarray] | None = None,
    n_design: int,
    n_cal: int,
    dev_ids: Sequence[Any] | None = None,
    cal_ids: Sequence[Any] | None = None,
    context: str = "pareto_ltt_fst",
    min_duplicate_check_len: int = 8,
    min_unique_for_duplicate_check: int = 4,
    check_value_duplicates: bool = True,
) -> None:
    """Enforce strict disjointness between design (`dev`) and calibration (`cal`) splits (fail-closed).

    Rejects:
      1. Any overlap between explicit `dev_ids` and `cal_ids`, intra-split duplicate IDs, mismatched lengths, or one-sided IDs.
      2. Object identity (`dev_arr is cal_arr`) or overlapping NumPy memory (`np.shares_memory`).
      3. Bit-for-bit identical copied non-degenerate arrays of identical length `>= min_duplicate_check_len`
         (when `check_value_duplicates=True` and explicit IDs were not supplied).
    """
    np = _np()
    if (dev_ids is None) != (cal_ids is None):
        raise ValueError(
            f"{context}: both dev_ids and cal_ids must be provided together (got only one)."
        )
    if dev_ids is not None and cal_ids is not None:
        d_list = _validate_unique_ids(dev_ids, expected_len=n_design, name="dev_ids", context=context)
        c_list = _validate_unique_ids(cal_ids, expected_len=n_cal, name="cal_ids", context=context)
        overlap = set(d_list) & set(c_list)
        if overlap:
            sample_preview = sorted(repr(x) for x in list(overlap)[:5])
            raise ValueError(
                f"{context}: design/dev and calibration splits must be strictly disjoint; "
                f"found {len(overlap)} overlapping sample IDs (e.g. {', '.join(sample_preview)})."
            )

    for idx, (d_raw, c_raw) in enumerate(zip(dev_raw_arrays, cal_raw_arrays, strict=True)):
        if d_raw is c_raw and n_design > 0 and n_cal > 0:
            raise ValueError(
                f"{context}: design and calibration splits must be strictly disjoint "
                f"(input[{idx}] refers to the exact same object; never order the Pareto frontier on the calibration split)."
            )
        if isinstance(d_raw, np.ndarray) and isinstance(c_raw, np.ndarray):
            if d_raw.size > 0 and c_raw.size > 0 and bool(np.shares_memory(d_raw, c_raw)):
                raise ValueError(
                    f"{context}: design and calibration split input[{idx}] share overlapping memory; "
                    "splits must be strictly disjoint."
                )

    if (
        check_value_duplicates
        and dev_ids is None
        and cal_ids is None
        and dev_coerced_arrays is not None
        and cal_coerced_arrays is not None
        and n_design == n_cal
        and n_design >= min_duplicate_check_len
        and len(dev_coerced_arrays) == len(cal_coerced_arrays)
        and len(dev_coerced_arrays) > 0
    ):
        all_equal = all(
            bool(np.array_equal(da, ca))
            for da, ca in zip(dev_coerced_arrays, cal_coerced_arrays, strict=True)
        )
        if all_equal:
            max_unique = max(
                int(np.unique(da).size)
                for da in dev_coerced_arrays
                if da.dtype != np.bool_
            ) if any(da.dtype != np.bool_ for da in dev_coerced_arrays) else 0
            if max_unique >= min_unique_for_duplicate_check:
                raise ValueError(
                    f"{context}: design/dev and calibration splits are bit-for-bit identical copies "
                    f"(n={n_design}); never order the Pareto frontier on the calibration split."
                )


# ---------------------------------------------------------------------------
# 2. Exact Binomial CDF & Clopper-Pearson UCB (Reusing `fast_shared._selective_risk`)
# ---------------------------------------------------------------------------


def exact_binom_cdf(k: int, n: int, p: float) -> float:
    """Exact super-uniform `P(Binomial(n, p) <= k)` reusing `fast_shared._selective_risk.binom_cdf_le`.

    Handles all boundary cases (`n <= 0 -> 1.0`, `k < 0 -> 0.0`, `k >= n -> 1.0`,
    `p == 0.0`, `p == 1.0`) without `NaN` or warnings.
    """
    if _is_bool_like(k) or _is_bool_like(n) or not isinstance(k, numbers.Integral) or not isinstance(n, numbers.Integral):
        raise ValueError(f"k and n must be non-bool integers, got k={k!r}, n={n!r}.")
    pf = _validate_unit_closed(p, name="p")
    ki = int(k)
    ni = int(n)
    if ni <= 0:
        return 1.0
    if ki < 0:
        return 0.0
    if ki >= ni:
        return 1.0
    if pf <= 0.0:
        return 1.0
    if pf >= 1.0:
        return 0.0
    return float(binom_cdf_le(ki, ni, pf))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """Exact one-sided `(1 - delta)` Clopper-Pearson upper confidence bound (lossless float64, zero scipy)."""
    return float(clopper_pearson_ucb(k, n, delta))


class ExactBinomialPValueTable:
    """Cached exact lookup table for `P(Binomial(m, r0) <= k)` for finite-sample selective-risk LTT.

    Delegates scalar computation directly to `fast_shared._selective_risk.binom_cdf_le` (exact
    mode-outward recurrence with conservative geometric tail bound, zero duplicate binomial logic)
    and deduplicates `(k, m)` pairs for fast vectorized grid evaluation.
    """

    def __init__(self, n_max: int, r0: float) -> None:
        self.n_max = _validate_positive_int(n_max, name="n_max", minimum=0)
        self.r0 = _validate_unit_closed(r0, name="r0")
        self._cache: dict[tuple[int, int], float] = {}

    def pvalue_scalar(self, k: int, m: int) -> float:
        """Return exact super-uniform p-value for `H0: R > r0` given `k` errors in `m` answered.

        Returns `1.0` strictly when `m <= 0` so zero-sample prefixes can never falsely reject `H0`.
        """
        if _is_bool_like(k) or _is_bool_like(m) or not isinstance(k, numbers.Integral) or not isinstance(m, numbers.Integral):
            raise ValueError(f"k and m must be non-bool integers, got k={k!r}, m={m!r}.")
        ki = int(k)
        mi = int(m)
        if mi <= 0:
            return 1.0
        if ki < 0:
            return 0.0
        if ki >= mi:
            return 1.0
        if self.r0 <= 0.0:
            return 1.0
        if self.r0 >= 1.0:
            return 0.0
        key = (ki, mi)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        val = float(binom_cdf_le(ki, mi, self.r0))
        self._cache[key] = val
        return val

    def pvalue_vec(self, k_arr: Any, m_arr: Any) -> np.ndarray:
        """Vectorized exact p-value lookup over unique `(k, m)` pairs."""
        np = _np()
        k_int = _coerce_nonbool_int_array(k_arr, name="k_arr")
        m_int = _coerce_nonbool_int_array(m_arr, name="m_arr")
        if k_int.shape != m_int.shape:
            raise ValueError(f"k_arr shape {k_int.shape} != m_arr shape {m_int.shape}.")
        out = np.ones(k_int.shape, dtype=np.float64)
        valid = m_int > 0
        if not bool(np.any(valid)):
            return out
        ks = k_int[valid]
        ms = m_int[valid]
        m_stride = int(np.max(ms)) + 1
        k_min = int(np.min(ks))
        k_max = int(np.max(ks))
        cache = self._cache
        if k_min >= 0 and k_max < (1 << 30) and m_stride < (1 << 30):
            keys = ks * m_stride + ms
            uniq_keys, inv = np.unique(keys, return_inverse=True)
            uniq_p = np.empty(uniq_keys.shape[0], dtype=np.float64)
            for idx, key_val in enumerate(uniq_keys.tolist()):
                k_i = key_val // m_stride
                m_i = key_val % m_stride
                hit = cache.get((k_i, m_i))
                uniq_p[idx] = hit if hit is not None else self.pvalue_scalar(k_i, m_i)
            out[valid] = uniq_p[inv]
            return out
        pairs = np.stack([ks, ms], axis=-1)
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        uniq_p = np.empty(uniq.shape[0], dtype=np.float64)
        for idx in range(uniq.shape[0]):
            uniq_p[idx] = self.pvalue_scalar(int(uniq[idx, 0]), int(uniq[idx, 1]))
        out[valid] = uniq_p[inv]
        return out


_ExactBinomialPValueTable = ExactBinomialPValueTable


def _reference_binom_cdf_lse(k: int, n: int, p: float) -> float:
    """Independent pure-stdlib log-sum-exp Binomial CDF reference used strictly for parity verification."""
    if n <= 0 or p <= 0.0:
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


def verify_binomial_table_parity(
    *,
    n_max: int = 200,
    r0_values: Sequence[float] = (0.0, 0.05, 0.10, 0.50, 1.0),
    reference_cdf: Callable[[int, int, float], float] | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify `ExactBinomialPValueTable` and `clopper_pearson_upper` parity to `< tol` (default `1e-12`)."""
    ref_fn = reference_cdf if reference_cdf is not None else _reference_binom_cdf_lse
    max_diff = 0.0
    checked = 0
    for r0 in r0_values:
        tbl = ExactBinomialPValueTable(n_max, float(r0))
        ms = tuple(m for m in (1, 5, 20, 50, 100, min(200, n_max)) if m <= n_max) if 0.0 < r0 < 1.0 else (1, 5, 10)
        for m in ms:
            for k in range(m + 1):
                a = tbl.pvalue_scalar(k, m)
                b = float(ref_fn(k, m, float(r0)))
                if not math.isfinite(a):
                    raise AssertionError(f"Non-finite pvalue at r0={r0}, k={k}, m={m}: {a!r}")
                diff = abs(a - b)
                if diff > max_diff:
                    max_diff = diff
                checked += 1

    cp_checked = 0
    cp_bracket_ok = True
    for delta in (0.01, 0.05, 0.10):
        for m in (1, 10, 59, 120, min(200, n_max)):
            for k in sorted({0, 1, min(3, m), m // 2, m}):
                ucb = clopper_pearson_upper(k, m, delta)
                if not (0.0 <= ucb <= 1.0 and math.isfinite(ucb)):
                    cp_bracket_ok = False
                elif k < m and exact_binom_cdf(k, m, ucb) > delta + 1e-12:
                    cp_bracket_ok = False
                cp_checked += 1

    passed = (max_diff < tol) and cp_bracket_ok
    return {
        "checked_pairs": checked,
        "clopper_pearson_checked": cp_checked,
        "max_abs_diff": max_diff,
        "boundary_r0_checked": [float(r) for r in r0_values],
        "clopper_pearson_bracket_ok": cp_bracket_ok,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 3. Exact Multiple Testing Procedures (Strict `<=`, Zero Floating-Point Drift)
# ---------------------------------------------------------------------------


def _validate_pvals(pvals: Any, *, name: str = "pvals") -> np.ndarray:
    np = _np()
    arr = _coerce_finite_1d_float64(pvals, name=name, allow_inf=False)
    if arr.size > 0 and (bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0))):
        raise ValueError(f"{name} must lie in [0, 1].")
    return arr


def _validate_mtp_weights(length: int, weights: Any) -> np.ndarray:
    np = _np()
    if weights is None:
        return np.full(length, 1.0 / float(length), dtype=np.float64)
    w = _coerce_finite_1d_float64(weights, name="weights", allow_inf=False).copy()
    if w.shape != (length,):
        raise ValueError(f"weights shape {w.shape} does not match L={length}.")
    if bool(np.any(w < 0.0)):
        raise ValueError("weights must be finite and non-negative.")
    total = float(np.sum(w))
    if not (total > 0.0):
        raise ValueError("weights must have strictly positive sum.")
    return w / total


def mtp_fixed_sequence(pvals: Any, alpha: float) -> np.ndarray:
    """Exact Fixed-Sequence Testing (FST) at full level `alpha` until first non-rejection (strict `<=`)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    rejected = np.zeros(length, dtype=bool)
    for i in range(length):
        if float(p[i]) <= af:
            rejected[i] = True
        else:
            break
    return rejected


def mtp_bonferroni(pvals: Any, alpha: float) -> np.ndarray:
    """Exact Bonferroni at `alpha / L` (strict `<=`, zero `+1e-15` slack)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    if length == 0:
        return np.zeros(0, dtype=bool)
    return p <= (af / float(length))


def mtp_weighted_holm(pvals: Any, alpha: float, weights: Any = None) -> np.ndarray:
    """Exact Weighted Holm-Bonferroni step-down procedure (FWER <= alpha under arbitrary dependence)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    if length == 0:
        return np.zeros(0, dtype=bool)
    rejected = np.zeros(length, dtype=bool)
    if weights is None:
        # Uniform Holm: exact step-down threshold alpha / (L - step) with zero subtraction drift.
        order = np.argsort(p, kind="mergesort")
        for step, idx in enumerate(order.tolist()):
            thresh = af / float(length - step)
            if float(p[idx]) <= thresh:
                rejected[idx] = True
            else:
                break
        return rejected

    w = _validate_mtp_weights(length, weights)
    ratios = np.where(w > 0.0, p / np.maximum(w, 1e-300), np.inf)
    order = np.argsort(ratios, kind="mergesort")
    w_ord = w[order]
    # Exact reverse suffix sums eliminate iterative floating-point subtraction drift in w_rem.
    w_rem_arr = np.cumsum(w_ord[::-1])[::-1]
    for step, idx in enumerate(order.tolist()):
        wi = float(w_ord[step])
        if wi <= 0.0:
            break
        w_rem = float(w_rem_arr[step])
        thresh = af * (wi / w_rem) if w_rem > wi else af
        if float(p[idx]) <= thresh:
            rejected[idx] = True
        else:
            break
    return rejected


def mtp_cyclic_fallback(pvals: Any, alpha: float, weights: Any = None) -> np.ndarray:
    """Exact Cyclic Pareto-Fallback (Bretz cyclic chain alpha-recycling; strict `<=`, zero upward weight drift)."""
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    p = _validate_pvals(pvals)
    length = int(p.shape[0])
    if length == 0:
        return np.zeros(0, dtype=bool)
    active = np.ones(length, dtype=bool)
    rejected = np.zeros(length, dtype=bool)

    if weights is None:
        # Exact integer weight counts eliminate iterative float64 drift completely.
        counts = [1] * length
        while True:
            progressed = False
            for i in range(length):
                if bool(active[i]) and float(p[i]) <= af * (float(counts[i]) / float(length)):
                    rejected[i] = True
                    active[i] = False
                    progressed = True
                    rem_indices = np.flatnonzero(active)
                    if rem_indices.size > 0:
                        after = rem_indices[rem_indices > i]
                        nxt = int(after[0]) if after.size > 0 else int(rem_indices[0])
                        counts[nxt] += counts[i]
                    counts[i] = 0
                    break
            if not progressed:
                break
        return rejected

    w = _validate_mtp_weights(length, weights)
    # Track exact recycled original weight buckets and sum with math.fsum (capped at 1.0).
    buckets: list[list[float]] = [[float(x)] for x in w.tolist()]
    while True:
        progressed = False
        for i in range(length):
            if bool(active[i]):
                wi = min(1.0, math.fsum(buckets[i]))
                if float(p[i]) <= wi * af:
                    rejected[i] = True
                    active[i] = False
                    progressed = True
                    rem_indices = np.flatnonzero(active)
                    if rem_indices.size > 0:
                        after = rem_indices[rem_indices > i]
                        nxt = int(after[0]) if after.size > 0 else int(rem_indices[0])
                        buckets[nxt].extend(buckets[i])
                    buckets[i].clear()
                    break
        if not progressed:
            break
    return rejected


# ---------------------------------------------------------------------------
# 4. Pareto Frontier Extraction & Shared `pareto_ltt_fst` Core
# ---------------------------------------------------------------------------


def extract_pareto_frontier(
    design_pvals: Any,
    design_utility: Any,
    *,
    max_frontier: int = 16,
    design_p_cap: float = 0.50,
) -> np.ndarray:
    """Extract compact empirical Pareto frontier over `(design_pval, -design_utility)` strictly on `D_design`.

    Returns candidate indices sorted by ascending `design_pval` (strongest safety evidence first ->
    highest utility last). Never inspect calibration-split data here!
    """
    np = _np()
    p_arr = _validate_pvals(design_pvals, name="design_pvals")
    u_arr = _coerce_finite_1d_float64(design_utility, name="design_utility", allow_inf=False)
    m = int(p_arr.shape[0])
    if m == 0:
        raise ValueError("design_pvals and design_utility must be non-empty.")
    if u_arr.shape != (m,):
        raise ValueError(f"design_utility shape {u_arr.shape} != design_pvals shape {p_arr.shape}.")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    p_cap = _validate_unit_closed(design_p_cap, name="design_p_cap")
    if p_cap <= 0.0:
        raise ValueError(f"design_p_cap must be in (0, 1], got {design_p_cap!r}.")

    order = np.lexsort((-u_arr, p_arr))
    frontier: list[int] = []
    best_u = -math.inf
    for idx in order.tolist():
        u = float(u_arr[idx])
        p = float(p_arr[idx])
        if p > p_cap and frontier:
            if len(frontier) >= max(4, k_max // 2):
                break
        if not frontier or u > best_u + 1e-12:
            frontier.append(int(idx))
            best_u = u

    if not frontier:
        return order[: min(k_max, m)].astype(np.int64)
    if len(frontier) <= k_max:
        return np.asarray(frontier, dtype=np.int64)

    pos = np.linspace(0, len(frontier) - 1, num=k_max)
    picked = sorted(set(int(round(x)) for x in pos.tolist()))
    return np.asarray([frontier[i] for i in picked], dtype=np.int64)


@dataclass(frozen=True)
class ParetoLttFstResult:
    """Result of disjoint two-split Pareto-LTT Fixed-Sequence Testing (exact `FWER <= alpha`)."""

    certified: bool
    chosen_index: int | None
    frontier_indices: tuple[int, ...]
    certified_indices: tuple[int, ...]
    n_certified_set: int
    frontier_size: int
    chosen_pvalue: float | None
    chosen_utility: float | None
    chosen_n_ans: int | None
    chosen_n_err: int | None
    chosen_error_ucb: float | None
    alpha: float
    r_target: float | None
    n_design: int
    n_cal: int
    feasible: bool
    min_n_required: int


def pareto_ltt_fst(
    design_pvals: Any,
    design_utility: Any,
    cal_pvals: Any,
    cal_utility: Any,
    *,
    alpha: float = 0.05,
    max_frontier: int = 16,
    design_p_cap: float = 0.50,
    r_target: float | None = None,
    n_design: int | None = None,
    n_cal: int | None = None,
    cal_n_ans: Any | None = None,
    cal_n_err: Any | None = None,
    dev_ids: Sequence[Any] | None = None,
    cal_ids: Sequence[Any] | None = None,
    _prevalidated_disjoint: bool = False,
) -> ParetoLttFstResult:
    """Run exact two-split Pareto-LTT Fixed-Sequence Testing at full level `alpha` on disjoint splits.

    Extracts the empirical Pareto frontier strictly from `(design_pvals, design_utility)` and tests
    that ordered frontier sequentially at full `alpha` on strictly disjoint `(cal_pvals, cal_utility)`.
    Selects the highest-`cal_utility` certified candidate (zero post-selection leakage; Theorem A.1).
    """
    np = _np()
    af = _validate_unit_open(alpha, name="alpha")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    rt = _validate_unit_open(r_target, name="r_target") if r_target is not None else None
    n_des_i = _validate_positive_int(n_design, name="n_design", minimum=1) if n_design is not None else 0
    n_cal_i = _validate_positive_int(n_cal, name="n_cal", minimum=1) if n_cal is not None else 0

    dp = _validate_pvals(design_pvals, name="design_pvals")
    du = _coerce_finite_1d_float64(design_utility, name="design_utility", allow_inf=False)
    cp = _validate_pvals(cal_pvals, name="cal_pvals")
    cu = _coerce_finite_1d_float64(cal_utility, name="cal_utility", allow_inf=False)
    m = int(dp.shape[0])
    if m == 0:
        raise ValueError("Candidate grid must be non-empty.")
    if du.shape != (m,) or cp.shape != (m,) or cu.shape != (m,):
        raise ValueError(
            f"All grid vectors must have matching shape ({m},); got "
            f"design_utility={du.shape}, cal_pvals={cp.shape}, cal_utility={cu.shape}."
        )

    # Enforce strict disjointness between design and calibration inputs (never order frontier on cal!)
    dev_id_list: list[Any] | None = None
    cal_id_list: list[Any] | None = None
    if dev_ids is not None or cal_ids is not None:
        if dev_ids is None or cal_ids is None:
            raise ValueError("pareto_ltt_fst: both dev_ids and cal_ids must be provided together.")
        if isinstance(dev_ids, (str, bytes, bytearray)) or isinstance(cal_ids, (str, bytes, bytearray)):
            raise ValueError("pareto_ltt_fst: dev_ids and cal_ids must be sequences of sample identifiers.")
        dev_id_list = list(dev_ids)
        cal_id_list = list(cal_ids)
        eff_nd = n_des_i if n_design is not None else len(dev_id_list)
        eff_nc = n_cal_i if n_cal is not None else len(cal_id_list)
    elif n_design is not None and n_cal is not None and n_design != n_cal:
        eff_nd = n_des_i
        eff_nc = n_cal_i
    else:
        eff_nd = m
        eff_nc = m
    validate_disjoint_splits(
        (design_pvals, design_utility),
        (cal_pvals, cal_utility),
        dev_coerced_arrays=(dp, du),
        cal_coerced_arrays=(cp, cu),
        n_design=eff_nd,
        n_cal=eff_nc,
        dev_ids=dev_id_list,
        cal_ids=cal_id_list,
        context="pareto_ltt_fst",
        check_value_duplicates=(not _prevalidated_disjoint),
    )

    n_ans_arr: np.ndarray | None = None
    n_err_arr: np.ndarray | None = None
    if (cal_n_ans is None) != (cal_n_err is None):
        raise ValueError("cal_n_ans and cal_n_err must either both be provided or both be None.")
    if cal_n_ans is not None and cal_n_err is not None:
        n_ans_arr = _coerce_nonbool_int_array(cal_n_ans, name="cal_n_ans")
        n_err_arr = _coerce_nonbool_int_array(cal_n_err, name="cal_n_err")
        if n_ans_arr.shape != (m,) or n_err_arr.shape != (m,):
            raise ValueError("cal_n_ans and cal_n_err must match candidate grid length.")
        if bool(np.any(n_ans_arr < 0)) or bool(np.any(n_err_arr < 0)):
            raise ValueError("cal_n_ans and cal_n_err must be non-negative.")
        if bool(np.any(n_err_arr > n_ans_arr)):
            raise ValueError("cal_n_err cannot exceed cal_n_ans.")

    min_n_req = (
        int(math.ceil(math.log(1.0 / af) / (-math.log1p(-rt))))
        if rt is not None
        else 1
    )
    feasible = (n_cal_i >= min_n_req) if (rt is not None and n_cal is not None) else True

    frontier_idx = extract_pareto_frontier(
        dp,
        du,
        max_frontier=k_max,
        design_p_cap=design_p_cap,
    )
    rej_mask = mtp_fixed_sequence(cp[frontier_idx], af)
    cert_local = np.flatnonzero(rej_mask)
    frontier_tuple = tuple(int(x) for x in frontier_idx.tolist())

    if cert_local.size == 0:
        return ParetoLttFstResult(
            certified=False,
            chosen_index=None,
            frontier_indices=frontier_tuple,
            certified_indices=(),
            n_certified_set=0,
            frontier_size=len(frontier_tuple),
            chosen_pvalue=None,
            chosen_utility=None,
            chosen_n_ans=None,
            chosen_n_err=None,
            chosen_error_ucb=None,
            alpha=af,
            r_target=rt,
            n_design=n_des_i,
            n_cal=n_cal_i,
            feasible=feasible,
            min_n_required=min_n_req,
        )

    cert_global = frontier_idx[cert_local]
    best_pos = int(np.argmax(cu[cert_global]))
    chosen_idx = int(cert_global[best_pos])
    chosen_n_ans: int | None = None
    chosen_n_err: int | None = None
    chosen_ucb: float | None = None
    if n_ans_arr is not None and n_err_arr is not None:
        chosen_n_ans = int(n_ans_arr[chosen_idx])
        chosen_n_err = int(n_err_arr[chosen_idx])
        chosen_ucb = clopper_pearson_upper(chosen_n_err, chosen_n_ans, af) if chosen_n_ans > 0 else 1.0

    return ParetoLttFstResult(
        certified=True,
        chosen_index=chosen_idx,
        frontier_indices=frontier_tuple,
        certified_indices=tuple(int(x) for x in cert_global.tolist()),
        n_certified_set=int(cert_global.size),
        frontier_size=len(frontier_tuple),
        chosen_pvalue=float(cp[chosen_idx]),
        chosen_utility=float(cu[chosen_idx]),
        chosen_n_ans=chosen_n_ans,
        chosen_n_err=chosen_n_err,
        chosen_error_ucb=chosen_ucb,
        alpha=af,
        r_target=rt,
        n_design=n_des_i,
        n_cal=n_cal_i,
        feasible=feasible,
        min_n_required=min_n_req,
    )


# ---------------------------------------------------------------------------
# 5. Analytical Crossover Law & Pre-Data Router (Theorem A.2a / Prop A.2b / Rule A.2c)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossoverLawDiagnostics:
    """Crossover diagnostics between split `Pareto-LTT-FST` and full-sample `Grid-Holm`/`Grid-Bonf`."""

    n_total: int
    grid_size_total: int
    alpha: float
    design_frac: float
    r_min: float
    max_frontier: int
    m_grid_min0: int
    m_fst_min0: int
    n_fst_min0: int
    m_crit_kl_fst: float
    m_crit_kl_cyclic: float
    n_grid_viable: int
    n_crit_design: int
    kl_sample_ratio_grid_over_fst: float
    feasible_grid: bool = True
    feasible_fst: bool = True
    min_n_required: int = 1
    feasible: bool = True


@dataclass(frozen=True)
class CascadeRouteDecision:
    """Pre-data (zero-leakage) regime route between `pareto_ltt_fst` and `grid_holm`."""

    route: str  # "pareto_ltt_fst" | "grid_holm"
    reason: str
    diagnostics: CrossoverLawDiagnostics
    feasible: bool = True
    min_n_required: int = 1


def compute_cascade_crossover_law(
    n_total: int,
    grid_size_total: int,
    *,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    r_min: float = 0.10,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
) -> CrossoverLawDiagnostics:
    """Compute exact analytical zero-error floors and crossover diagnostics (Theorem T3B-1 Part A)."""
    n_tot = _validate_positive_int(n_total, name="n_total", minimum=1)
    m_tot = _validate_positive_int(grid_size_total, name="grid_size_total", minimum=1)
    af = _validate_unit_open(alpha, name="alpha")
    rho = _validate_unit_open(design_frac, name="design_frac")
    rm = _validate_unit_open(r_min, name="r_min")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    if _is_bool_like(grid_viability_mult) or not math.isfinite(float(grid_viability_mult)) or float(grid_viability_mult) <= 0.0:
        raise ValueError(f"grid_viability_mult must be finite and > 0, got {grid_viability_mult!r}.")
    gvm = float(grid_viability_mult)

    neg_log_1mr = -math.log1p(-rm)
    m_grid_min0 = int(math.ceil(math.log(float(m_tot) / af) / neg_log_1mr))
    m_fst_min0 = int(math.ceil(math.log(1.0 / af) / neg_log_1mr))
    n_fst_min0 = int(math.ceil(float(m_fst_min0) / (1.0 - rho)))

    l_eff = max(1, min(m_tot, k_max))
    log_m_crit_fst = (rho / (1.0 - rho)) * math.log(1.0 / af)
    m_crit_kl_fst = math.inf if log_m_crit_fst >= 709.78 else float(math.exp(log_m_crit_fst))
    log_m_crit_cyclic = (1.0 / (1.0 - rho)) * math.log(float(l_eff)) + log_m_crit_fst
    m_crit_kl_cyclic = math.inf if log_m_crit_cyclic >= 709.78 else float(math.exp(log_m_crit_cyclic))

    m_design_sep = int(math.ceil(math.log(float(l_eff) / af) / neg_log_1mr))
    n_crit_design = int(math.ceil(float(m_design_sep) / rho))
    n_grid_viable = int(math.ceil(gvm * float(m_grid_min0)))

    kl_ratio = ((1.0 - rho) * math.log(float(m_tot) / af)) / math.log(1.0 / af)
    feasible_grid = n_tot >= m_grid_min0
    feasible_fst = n_tot >= n_fst_min0
    min_n_single_pool = min(m_grid_min0, n_fst_min0)

    return CrossoverLawDiagnostics(
        n_total=n_tot,
        grid_size_total=m_tot,
        alpha=af,
        design_frac=rho,
        r_min=rm,
        max_frontier=k_max,
        m_grid_min0=m_grid_min0,
        m_fst_min0=m_fst_min0,
        n_fst_min0=n_fst_min0,
        m_crit_kl_fst=m_crit_kl_fst,
        m_crit_kl_cyclic=m_crit_kl_cyclic,
        n_grid_viable=n_grid_viable,
        n_crit_design=n_crit_design,
        kl_sample_ratio_grid_over_fst=float(kl_ratio),
        feasible_grid=feasible_grid,
        feasible_fst=feasible_fst,
        min_n_required=min_n_single_pool,
        feasible=(n_tot >= min_n_single_pool),
    )


def select_cascade_calibration_route(
    *,
    n_total: int,
    grid_size_total: int,
    r_e2e: float,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    r_s1: float | None = None,
    has_dev_proxy: bool = False,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
) -> CascadeRouteDecision:
    """Pure pre-data (zero-leakage) regime router between `pareto_ltt_fst` and `grid_holm`.

    Evaluates strictly from experimental metadata in exact precedence order:
      1. `has_dev_proxy` -> `pareto_ltt_fst` (zero sample-split tax)
      2. `M <= M_crit_kl_fst` -> `grid_holm` (checked BEFORE `r_s1` so tiny grids never split)
      3. `r_s1 is not None` -> `pareto_ltt_fst` (multi-risk Berger IUT Stage-1 sub-pool)
      4. `N_grid_viable <= N <= N_crit_design` -> `grid_holm` (Design Rule A.2c window)
      5. Else (`N < N_grid_viable` or `N > N_crit_design`) -> `pareto_ltt_fst`
    """
    re = _validate_unit_open(r_e2e, name="r_e2e")
    rs1 = _validate_unit_open(r_s1, name="r_s1") if r_s1 is not None else None
    r_min = min(re, rs1) if rs1 is not None else re
    diag = compute_cascade_crossover_law(
        n_total,
        grid_size_total,
        alpha=alpha,
        design_frac=design_frac,
        r_min=r_min,
        max_frontier=max_frontier,
        grid_viability_mult=grid_viability_mult,
    )
    if has_dev_proxy:
        req = diag.m_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="external_dev_proxy_zero_split_tax",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if float(diag.grid_size_total) <= diag.m_crit_kl_fst:
        req = diag.m_grid_min0
        return CascadeRouteDecision(
            route="grid_holm",
            reason="tiny_grid_below_m_crit_kl",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if rs1 is not None:
        req = diag.n_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="multi_risk_iut_stage1_subpool",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if diag.n_grid_viable <= diag.n_total <= diag.n_crit_design:
        req = diag.m_grid_min0
        return CascadeRouteDecision(
            route="grid_holm",
            reason="small_pool_loose_risk_grid_holm_viable",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    if diag.n_total < diag.n_grid_viable:
        req = diag.n_fst_min0
        return CascadeRouteDecision(
            route="pareto_ltt_fst",
            reason="below_grid_holm_viability_wall",
            diagnostics=diag,
            feasible=(diag.n_total >= req),
            min_n_required=req,
        )
    req = diag.n_fst_min0
    return CascadeRouteDecision(
        route="pareto_ltt_fst",
        reason="above_n_crit_design_fst_dominates",
        diagnostics=diag,
        feasible=(diag.n_total >= req),
        min_n_required=req,
    )


# ---------------------------------------------------------------------------
# 6. 3-Stage Cascade Evaluation & Joint FWER Calibrator (`calibrate_cascade_fwer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CascadeCalibrationResult:
    """Joint FWER-certified multi-stage cascade thresholds and audit metadata."""

    certified: bool
    thresholds: tuple[float, float, float] | None  # (tau1, tau2, tau3); None iff not certified
    route: str
    route_reason: str
    routing_mode: str  # "pre_data" | "alpha_split_fallback"
    executed_branch: str
    n_certified_set: int
    frontier_size: int
    n_design_used: int
    n_cal_used: int
    alpha_spent_grid: float
    alpha_spent_fst: float
    diagnostics: CrossoverLawDiagnostics
    cal_summary: Mapping[str, float] | None = None
    feasible: bool = True
    min_n_required: int = 1
    error_ucb: float | None = None
    stage1_error_ucb: float | None = None


def _validate_stage_costs(stage_costs: Sequence[Any]) -> tuple[float, float, float]:
    if len(stage_costs) != 3:
        raise ValueError(f"stage_costs must have length 3, got {len(stage_costs)}.")
    out: list[float] = []
    for idx, c in enumerate(stage_costs):
        if _is_bool_like(c):
            raise ValueError(f"stage_costs[{idx}] cannot be bool, got {c!r}.")
        cf = float(c)
        if not math.isfinite(cf) or cf < 0.0:
            raise ValueError(f"stage_costs[{idx}] must be finite and >= 0, got {c!r}.")
        out.append(cf)
    if sum(out) <= 0.0:
        raise ValueError("stage_costs must have strictly positive total cost.")
    return (out[0], out[1], out[2])


def evaluate_cascade_single(
    stage_scores: Sequence[np.ndarray],
    stage_correct: Sequence[np.ndarray],
    tau: tuple[float, float, float],
    *,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    eot_eta: float = 0.5,
) -> dict[str, float]:
    """Evaluate a single 3-stage threshold tuple `(tau1, tau2, tau3)` losslessly in float64."""
    np = _np()
    s1, s2, s3 = stage_scores
    ok1, ok2, ok3 = stage_correct
    n = int(s1.shape[0])
    t1, t2, t3 = float(tau[0]), float(tau[1]), float(tau[2])
    c1, c2, c3 = stage_costs
    total_max_cost = c1 + c2 + c3

    exit1 = s1 >= t1
    esc1 = ~exit1
    exit2 = esc1 & (s2 >= t2)
    esc2 = esc1 & (~(s2 >= t2))
    exit3 = esc2 & (s3 >= t3)

    answered = exit1 | exit2 | exit3
    err1 = exit1 & (~ok1)
    err2 = exit2 & (~ok2)
    err3 = exit3 & (~ok3)
    err = err1 | err2 | err3

    n_ans = int(np.sum(answered))
    n_err = int(np.sum(err))
    n_ans1 = int(np.sum(exit1))
    n_err1 = int(np.sum(err1))
    n_ans2 = int(np.sum(exit2))
    n_err2 = int(np.sum(err2))
    n_ans3 = int(np.sum(exit3))
    n_err3 = int(np.sum(err3))

    cov = float(n_ans) / float(n) if n > 0 else 0.0
    cost_vec = c1 + esc1.astype(np.float64) * c2 + esc2.astype(np.float64) * c3
    norm_cost = float(np.mean(cost_vec)) / total_max_cost if n > 0 else 1.0
    sel_risk = (float(n_err) / float(n_ans)) if n_ans > 0 else 0.0
    s1_risk = (float(n_err1) / float(n_ans1)) if n_ans1 > 0 else 0.0
    far = float(n_err) / float(n) if n > 0 else 0.0
    eot = cov * (1.0 - float(eot_eta) * norm_cost)

    return {
        "n_ans": float(n_ans),
        "n_err": float(n_err),
        "n_ans1": float(n_ans1),
        "n_err1": float(n_err1),
        "n_ans2": float(n_ans2),
        "n_err2": float(n_err2),
        "n_ans3": float(n_ans3),
        "n_err3": float(n_err3),
        "coverage": cov,
        "norm_cost": norm_cost,
        "sel_risk": sel_risk,
        "s1_risk": s1_risk,
        "far": far,
        "eot": eot,
    }


def evaluate_cascade_grid(
    stage_scores: Sequence[np.ndarray],
    stage_correct: Sequence[np.ndarray],
    stage_grids: Sequence[np.ndarray],
    *,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    eot_eta: float = 0.5,
) -> dict[str, np.ndarray]:
    """Chunked vectorized exact evaluation over all `G1 * G2 * G3` 3-stage threshold tuples."""
    np = _np()
    s1, s2, s3 = stage_scores
    ok1, ok2, ok3 = stage_correct
    grid_t1, grid_t2, grid_t3 = stage_grids
    g1, g2, g3 = int(grid_t1.shape[0]), int(grid_t2.shape[0]), int(grid_t3.shape[0])
    n = int(s1.shape[0])
    c1, c2, c3 = stage_costs
    total_max_cost = c1 + c2 + c3

    n_ans1 = np.zeros(g1, dtype=np.int64)
    n_err1 = np.zeros(g1, dtype=np.int64)
    n_ans2 = np.zeros((g1, g2), dtype=np.int64)
    n_err2 = np.zeros((g1, g2), dtype=np.int64)
    n_esc2 = np.zeros((g1, g2), dtype=np.int64)
    n_ans3 = np.zeros((g1, g2, g3), dtype=np.int64)
    n_err3 = np.zeros((g1, g2, g3), dtype=np.int64)

    # Chunk size 4096 guarantees exact integer sums in IEEE-754 float64 (< 2^53) with tiny peak RSS.
    chunk_sz = 4096
    for start in range(0, n, chunk_sz):
        end = min(n, start + chunk_sz)
        s1_c = s1[start:end]
        s2_c = s2[start:end]
        s3_c = s3[start:end]
        bad1 = (~ok1[start:end]).astype(np.float64)
        bad2 = (~ok2[start:end]).astype(np.float64)
        bad3 = (~ok3[start:end]).astype(np.float64)

        ex1 = s1_c[None, :] >= grid_t1[:, None]
        esc1 = ~ex1
        p2_ge = s2_c[None, :] >= grid_t2[:, None]
        p2_lt = ~p2_ge
        p3_ge = s3_c[None, :] >= grid_t3[:, None]

        n_ans1 += np.sum(ex1, axis=1, dtype=np.int64)
        n_err1 += np.rint(ex1.astype(np.float64) @ bad1).astype(np.int64)

        esc1_f = esc1.astype(np.float64)
        p2_ge_f = p2_ge.astype(np.float64)
        p2_lt_f = p2_lt.astype(np.float64)
        n_ans2 += np.rint(esc1_f @ p2_ge_f.T).astype(np.int64)
        n_err2 += np.rint((esc1_f * bad2[None, :]) @ p2_ge_f.T).astype(np.int64)
        n_esc2 += np.rint(esc1_f @ p2_lt_f.T).astype(np.int64)

        esc2_3d = (esc1[:, None, :] & p2_lt[None, :, :]).reshape(g1 * g2, end - start).astype(np.float64)
        p3_ge_f = p3_ge.astype(np.float64)
        n_ans3 += np.rint(esc2_3d @ p3_ge_f.T).astype(np.int64).reshape(g1, g2, g3)
        n_err3 += np.rint((esc2_3d * bad3[None, :]) @ p3_ge_f.T).astype(np.int64).reshape(g1, g2, g3)

    n_esc1 = n - n_ans1
    tot_ans = (n_ans1[:, None, None] + n_ans2[:, :, None] + n_ans3).reshape(-1)
    tot_err = (n_err1[:, None, None] + n_err2[:, :, None] + n_err3).reshape(-1)
    tot_ans1 = np.broadcast_to(n_ans1[:, None, None], (g1, g2, g3)).reshape(-1)
    tot_err1 = np.broadcast_to(n_err1[:, None, None], (g1, g2, g3)).reshape(-1)

    cov = tot_ans.astype(np.float64) / float(n)
    mean_cost_3d = np.broadcast_to(
        c1
        + (n_esc1[:, None, None].astype(np.float64) / float(n)) * c2
        + (n_esc2[:, :, None].astype(np.float64) / float(n)) * c3,
        (g1, g2, g3),
    )
    norm_cost = mean_cost_3d.reshape(-1) / total_max_cost
    eot = cov * (1.0 - float(eot_eta) * norm_cost)

    return {
        "n_ans": tot_ans,
        "n_err": tot_err,
        "n_ans1": tot_ans1,
        "n_err1": tot_err1,
        "coverage": cov,
        "norm_cost": norm_cost,
        "eot": eot,
    }


def _compute_cascade_pvalues(
    stats: Mapping[str, np.ndarray],
    p_table_e2e: ExactBinomialPValueTable,
    *,
    p_table_s1: ExactBinomialPValueTable | None = None,
) -> np.ndarray:
    np = _np()
    p_e2e = p_table_e2e.pvalue_vec(stats["n_err"], stats["n_ans"])
    if p_table_s1 is None:
        return p_e2e
    p_s1 = p_table_s1.pvalue_vec(stats["n_err1"], stats["n_ans1"])
    return np.maximum(p_e2e, p_s1)


def _holm_effective_level(pvals: np.ndarray, chosen_idx: int, alpha: float) -> float:
    """Return exact uniform Holm step-down test level `alpha / (L - step)` at which `chosen_idx` rejected."""
    np = _np()
    order = np.argsort(pvals, kind="mergesort")
    length = int(pvals.shape[0])
    pos = int(np.flatnonzero(order == chosen_idx)[0])
    return float(alpha) / float(length - pos)


def calibrate_cascade_fwer(
    stage_scores: Sequence[Any],
    stage_correct: Sequence[Any],
    stage_grids: Sequence[Any],
    *,
    r_e2e: float = 0.10,
    r_s1: float | None = None,
    alpha: float = 0.05,
    stage_costs: tuple[float, float, float] = (1.0, 4.0, 16.0),
    dev_proxy_scores: Sequence[Any] | None = None,
    dev_proxy_correct: Sequence[Any] | None = None,
    dev_proxy_ids: Sequence[Any] | None = None,
    cal_ids: Sequence[Any] | None = None,
    design_frac: float = 0.25,
    max_frontier: int = 16,
    eot_eta: float = 0.5,
    routing: str = "pre_data",
    fallback_grid_alpha_frac: float = 0.20,
    split_seed: int = 42,
) -> CascadeCalibrationResult:
    """Joint finite-sample `FWER <= alpha` multi-stage cascade calibrator (Theorem T3B-1 Part A).

    Interprets higher score = higher confidence (`exit_k iff s_k >= tau_k`).
    All finite thresholds are returned losslessly in IEEE-754 float64 (`±math.inf` allowed in grids).
    """
    np = _np()
    if routing not in ("pre_data", "alpha_split_fallback"):
        raise ValueError(f"Unsupported routing={routing!r}; expected 'pre_data' or 'alpha_split_fallback'.")
    re = _validate_unit_open(r_e2e, name="r_e2e")
    rs1 = _validate_unit_open(r_s1, name="r_s1") if r_s1 is not None else None
    af = _validate_unit_open(alpha, name="alpha")
    rho = _validate_unit_open(design_frac, name="design_frac")
    k_max = _validate_positive_int(max_frontier, name="max_frontier", minimum=1)
    eta = _validate_unit_closed(eot_eta, name="eot_eta")
    fg_frac = _validate_unit_open(fallback_grid_alpha_frac, name="fallback_grid_alpha_frac")
    if _is_bool_like(split_seed) or not isinstance(split_seed, numbers.Integral):
        raise ValueError(f"split_seed must be an integer, got {split_seed!r}.")
    costs = _validate_stage_costs(stage_costs)

    if len(stage_scores) != 3 or len(stage_correct) != 3 or len(stage_grids) != 3:
        raise ValueError("stage_scores, stage_correct, and stage_grids must each have length 3.")

    cal_s = tuple(_coerce_finite_1d_float64(stage_scores[i], name=f"stage_scores[{i}]") for i in range(3))
    cal_ok = tuple(_coerce_1d_bool(stage_correct[i], name=f"stage_correct[{i}]") for i in range(3))
    grids = tuple(
        _coerce_finite_1d_float64(stage_grids[i], name=f"stage_grids[{i}]", allow_inf=True)
        for i in range(3)
    )

    n_total = int(cal_s[0].shape[0])
    if n_total < 2:
        raise ValueError(f"Calibration pool must have N >= 2 samples, got {n_total}.")
    for i in range(3):
        if int(cal_s[i].shape[0]) != n_total or int(cal_ok[i].shape[0]) != n_total:
            raise ValueError("All stage_scores and stage_correct arrays must have identical length N.")
        if int(grids[i].shape[0]) < 1:
            raise ValueError(f"stage_grids[{i}] must be non-empty.")

    if (dev_proxy_scores is None) != (dev_proxy_correct is None):
        raise ValueError("dev_proxy_scores and dev_proxy_correct must either both be None or both be provided.")

    has_dev = dev_proxy_scores is not None
    dev_s: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    dev_ok: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    n_dev = 0
    if has_dev:
        assert dev_proxy_scores is not None and dev_proxy_correct is not None
        if len(dev_proxy_scores) != 3 or len(dev_proxy_correct) != 3:
            raise ValueError("dev_proxy_scores and dev_proxy_correct must each have length 3.")
        if dev_proxy_scores is stage_scores or dev_proxy_correct is stage_correct:
            raise ValueError("dev_proxy and calibration splits must be strictly disjoint.")
        dev_s = tuple(
            _coerce_finite_1d_float64(dev_proxy_scores[i], name=f"dev_proxy_scores[{i}]") for i in range(3)
        )
        dev_ok = tuple(
            _coerce_1d_bool(dev_proxy_correct[i], name=f"dev_proxy_correct[{i}]") for i in range(3)
        )
        n_dev = int(dev_s[0].shape[0])
        if n_dev < 1:
            raise ValueError(f"dev_proxy pool must have N_dev >= 1, got {n_dev}.")
        for i in range(3):
            if int(dev_s[i].shape[0]) != n_dev or int(dev_ok[i].shape[0]) != n_dev:
                raise ValueError("All dev_proxy_scores and dev_proxy_correct arrays must have identical length N_dev.")
        validate_disjoint_splits(
            (*dev_proxy_scores, *dev_proxy_correct),
            (*stage_scores, *stage_correct),
            dev_coerced_arrays=(*dev_s, *dev_ok),
            cal_coerced_arrays=(*cal_s, *cal_ok),
            n_design=n_dev,
            n_cal=n_total,
            dev_ids=dev_proxy_ids,
            cal_ids=cal_ids,
            context="calibrate_cascade_fwer",
        )
    else:
        if dev_proxy_ids is not None:
            raise ValueError("dev_proxy_ids cannot be provided when dev_proxy_scores is None.")
        if cal_ids is not None:
            _validate_unique_ids(cal_ids, expected_len=n_total, name="cal_ids", context="calibrate_cascade_fwer")

    grid_tuples = [
        (float(t1), float(t2), float(t3))
        for t1 in grids[0].tolist()
        for t2 in grids[1].tolist()
        for t3 in grids[2].tolist()
    ]
    m_grid = len(grid_tuples)

    route_dec = select_cascade_calibration_route(
        n_total=n_total,
        grid_size_total=m_grid,
        r_e2e=re,
        r_s1=rs1,
        alpha=af,
        design_frac=rho,
        has_dev_proxy=has_dev,
        max_frontier=k_max,
    )

    def _split_pool() -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ]:
        if has_dev:
            assert dev_s is not None and dev_ok is not None
            return dev_s, dev_ok, cal_s, cal_ok
        # Exact `n_cal = floor(n_total * (1 - rho))` matches `n_fst_min0 = ceil(m_fst_min0 / (1 - rho))`.
        n_cal_split = max(1, min(n_total - 1, int(math.floor(float(n_total) * (1.0 - rho)))))
        n_design = n_total - n_cal_split
        perm = np.random.default_rng(int(split_seed)).permutation(n_total)
        d_idx = perm[:n_design]
        c_idx = perm[n_design:]
        return (
            tuple(arr[d_idx] for arr in cal_s),  # type: ignore[return-value]
            tuple(arr[d_idx] for arr in cal_ok),  # type: ignore[return-value]
            tuple(arr[c_idx] for arr in cal_s),  # type: ignore[return-value]
            tuple(arr[c_idx] for arr in cal_ok),  # type: ignore[return-value]
        )

    def _run_fst(
        d_s: tuple[np.ndarray, np.ndarray, np.ndarray],
        d_ok: tuple[np.ndarray, np.ndarray, np.ndarray],
        c_s: tuple[np.ndarray, np.ndarray, np.ndarray],
        c_ok: tuple[np.ndarray, np.ndarray, np.ndarray],
        eff_alpha: float,
    ) -> tuple[ParetoLttFstResult, Mapping[str, float] | None, float | None, float | None]:
        nd = int(d_s[0].shape[0])
        nc = int(c_s[0].shape[0])
        d_stats = evaluate_cascade_grid(d_s, d_ok, grids, stage_costs=costs, eot_eta=eta)
        d_pvals = _compute_cascade_pvalues(
            d_stats,
            ExactBinomialPValueTable(nd, re),
            p_table_s1=ExactBinomialPValueTable(nd, rs1) if rs1 is not None else None,
        )
        c_stats = evaluate_cascade_grid(c_s, c_ok, grids, stage_costs=costs, eot_eta=eta)
        c_pvals = _compute_cascade_pvalues(
            c_stats,
            ExactBinomialPValueTable(nc, re),
            p_table_s1=ExactBinomialPValueTable(nc, rs1) if rs1 is not None else None,
        )
        fst_res = pareto_ltt_fst(
            d_pvals,
            d_stats["eot"],
            c_pvals,
            c_stats["eot"],
            alpha=eff_alpha,
            max_frontier=k_max,
            r_target=min(re, rs1) if rs1 is not None else re,
            n_design=nd,
            n_cal=nc,
            cal_n_ans=c_stats["n_ans"],
            cal_n_err=c_stats["n_err"],
            _prevalidated_disjoint=True,
        )
        if not fst_res.certified or fst_res.chosen_index is None:
            return fst_res, None, None, None
        chosen_tau = grid_tuples[fst_res.chosen_index]
        summary = evaluate_cascade_single(c_s, c_ok, chosen_tau, stage_costs=costs, eot_eta=eta)
        n_ans_sel = int(summary["n_ans"])
        n_err_sel = int(summary["n_err"])
        err_ucb = clopper_pearson_upper(n_err_sel, n_ans_sel, eff_alpha) if n_ans_sel > 0 else 1.0
        s1_ucb: float | None = None
        if rs1 is not None:
            n_ans1_sel = int(summary["n_ans1"])
            n_err1_sel = int(summary["n_err1"])
            s1_ucb = clopper_pearson_upper(n_err1_sel, n_ans1_sel, eff_alpha) if n_ans1_sel > 0 else 1.0
        return fst_res, summary, err_ucb, s1_ucb

    def _run_grid_holm(
        eff_alpha: float,
    ) -> tuple[bool, tuple[float, float, float] | None, int, Mapping[str, float] | None, float | None, float | None]:
        f_stats = evaluate_cascade_grid(cal_s, cal_ok, grids, stage_costs=costs, eot_eta=eta)
        f_pvals = _compute_cascade_pvalues(
            f_stats,
            ExactBinomialPValueTable(n_total, re),
            p_table_s1=ExactBinomialPValueTable(n_total, rs1) if rs1 is not None else None,
        )
        rej = mtp_weighted_holm(f_pvals, eff_alpha)
        cert_ids = np.flatnonzero(rej)
        if cert_ids.size == 0:
            return False, None, 0, None, None, None
        best_pos = int(np.argmax(f_stats["eot"][cert_ids]))
        chosen_idx = int(cert_ids[best_pos])
        chosen_tau = grid_tuples[chosen_idx]
        summary = evaluate_cascade_single(cal_s, cal_ok, chosen_tau, stage_costs=costs, eot_eta=eta)
        eff_level = _holm_effective_level(f_pvals, chosen_idx, eff_alpha)
        n_ans_sel = int(summary["n_ans"])
        n_err_sel = int(summary["n_err"])
        err_ucb = clopper_pearson_upper(n_err_sel, n_ans_sel, eff_level) if n_ans_sel > 0 else 1.0
        s1_ucb: float | None = None
        if rs1 is not None:
            n_ans1_sel = int(summary["n_ans1"])
            n_err1_sel = int(summary["n_err1"])
            s1_ucb = clopper_pearson_upper(n_err1_sel, n_ans1_sel, eff_level) if n_ans1_sel > 0 else 1.0
        return True, chosen_tau, int(cert_ids.size), summary, err_ucb, s1_ucb

    if (
        routing == "alpha_split_fallback"
        and not has_dev
        and rs1 is None
        and float(m_grid) > route_dec.diagnostics.m_crit_kl_fst
    ):
        alpha_grid = af * fg_frac
        alpha_fst = af - alpha_grid
        diag_grid_fb = compute_cascade_crossover_law(
            n_total, m_grid, alpha=alpha_grid, design_frac=rho, r_min=re, max_frontier=k_max
        )
        diag_fst_fb = compute_cascade_crossover_law(
            n_total, m_grid, alpha=alpha_fst, design_frac=rho, r_min=re, max_frontier=k_max
        )
        min_n_fb = min(diag_grid_fb.m_grid_min0, diag_fst_fb.n_fst_min0)
        cert_g, tau_g, n_cert_g, sum_g, ucb_g, s1_ucb_g = _run_grid_holm(alpha_grid)
        if cert_g:
            return CascadeCalibrationResult(
                certified=True,
                thresholds=tau_g,
                route=route_dec.route,
                route_reason=route_dec.reason,
                routing_mode=routing,
                executed_branch="grid_holm_alpha_split",
                n_certified_set=n_cert_g,
                frontier_size=m_grid,
                n_design_used=0,
                n_cal_used=n_total,
                alpha_spent_grid=alpha_grid,
                alpha_spent_fst=0.0,
                diagnostics=route_dec.diagnostics,
                cal_summary=sum_g,
                feasible=(n_total >= min_n_fb),
                min_n_required=min_n_fb,
                error_ucb=ucb_g,
                stage1_error_ucb=s1_ucb_g,
            )
        d_s, d_ok, c_s, c_ok = _split_pool()
        fst_res, sum_f, ucb_f, s1_ucb_f = _run_fst(d_s, d_ok, c_s, c_ok, alpha_fst)
        return CascadeCalibrationResult(
            certified=fst_res.certified,
            thresholds=grid_tuples[fst_res.chosen_index] if fst_res.chosen_index is not None else None,
            route=route_dec.route,
            route_reason=route_dec.reason,
            routing_mode=routing,
            executed_branch="pareto_ltt_fst_fallback",
            n_certified_set=fst_res.n_certified_set,
            frontier_size=fst_res.frontier_size,
            n_design_used=fst_res.n_design,
            n_cal_used=fst_res.n_cal,
            alpha_spent_grid=alpha_grid,
            alpha_spent_fst=alpha_fst,
            diagnostics=route_dec.diagnostics,
            cal_summary=sum_f,
            feasible=(n_total >= min_n_fb),
            min_n_required=min_n_fb,
            error_ucb=ucb_f,
            stage1_error_ucb=s1_ucb_f,
        )

    if route_dec.route == "grid_holm":
        cert_g, tau_g, n_cert_g, sum_g, ucb_g, s1_ucb_g = _run_grid_holm(af)
        return CascadeCalibrationResult(
            certified=cert_g,
            thresholds=tau_g,
            route=route_dec.route,
            route_reason=route_dec.reason,
            routing_mode=routing,
            executed_branch="grid_holm",
            n_certified_set=n_cert_g,
            frontier_size=m_grid,
            n_design_used=0,
            n_cal_used=n_total,
            alpha_spent_grid=af,
            alpha_spent_fst=0.0,
            diagnostics=route_dec.diagnostics,
            cal_summary=sum_g,
            feasible=route_dec.feasible,
            min_n_required=route_dec.min_n_required,
            error_ucb=ucb_g,
            stage1_error_ucb=s1_ucb_g,
        )

    d_s, d_ok, c_s, c_ok = _split_pool()
    fst_res, sum_f, ucb_f, s1_ucb_f = _run_fst(d_s, d_ok, c_s, c_ok, af)
    return CascadeCalibrationResult(
        certified=fst_res.certified,
        thresholds=grid_tuples[fst_res.chosen_index] if fst_res.chosen_index is not None else None,
        route=route_dec.route,
        route_reason=route_dec.reason,
        routing_mode=routing,
        executed_branch="pareto_ltt_fst_devproxy" if has_dev else "pareto_ltt_fst_split",
        n_certified_set=fst_res.n_certified_set,
        frontier_size=fst_res.frontier_size,
        n_design_used=fst_res.n_design,
        n_cal_used=fst_res.n_cal,
        alpha_spent_grid=0.0,
        alpha_spent_fst=af,
        diagnostics=route_dec.diagnostics,
        cal_summary=sum_f,
        feasible=route_dec.feasible,
        min_n_required=route_dec.min_n_required,
        error_ucb=ucb_f,
        stage1_error_ucb=s1_ucb_f,
    )


__all__ = [
    "CascadeCalibrationResult",
    "CascadeRouteDecision",
    "CrossoverLawDiagnostics",
    "ExactBinomialPValueTable",
    "ParetoLttFstResult",
    "_ExactBinomialPValueTable",
    "calibrate_cascade_fwer",
    "clopper_pearson_upper",
    "compute_cascade_crossover_law",
    "evaluate_cascade_grid",
    "evaluate_cascade_single",
    "exact_binom_cdf",
    "extract_pareto_frontier",
    "mtp_bonferroni",
    "mtp_cyclic_fallback",
    "mtp_fixed_sequence",
    "mtp_weighted_holm",
    "pareto_ltt_fst",
    "select_cascade_calibration_route",
    "validate_disjoint_splits",
    "verify_binomial_table_parity",
]
