"""Pure-stdlib float64 Selective Risk Control (`Split-CRC`, `SCRC-I-DKW`, `SCRC-PAC-RCPS`, `SCRC-PAC-DKW`).

Pure-stdlib implementation re-exported from `fast_shared.croq` and importable
directly with zero `numpy`/`mlx` overhead by `fast_decision_models.calibration`.

Mathematical guarantees (all finite-sample exact, zero asymptotic approximations):
  1. `calibrate_split_crc`:
     Exchangeable Split Conformal Risk Control (Angelopoulos et al. 2024, Thm 2) with
     mandatory `+B/(n+1)` correction and left-continuous strict `<` acceptance:
       E[L_{n+1} * 1[S_{n+1} < hat_lam]] <= alpha.
  2. `calibrate_scrc_i_dkw`:
     Tightened Split-CRC + Massart-DKW empirical coverage gate (abstain -> risk 0):
       E[1_A * E[L | S < hat_lam, D_n]] <= alpha
     where A = {F_n(hat_lam_crc^-) >= xi}.
  3. `calibrate_scrc_pac`:
     Fit-frozen fixed-grid RCPS (Bates et al. 2021) with Bonferroni union bound over
     K Fit-frozen candidate thresholds and exact Clopper-Pearson (binary L in {0, B})
     or Hoeffding-Chernoff KL (bounded L in [0, B]) UCB — NO monotonicity assumption:
       P_{D_n}(1_A * E[L | S < hat_lam, D_n] <= alpha) >= 1 - delta.
  4. `calibrate_scrc_pac_dkw`:
     Zero-Fit-split simultaneous Massart (1990) one-sided DKW ratio UCB across ALL
     u in R union {+inf} simultaneously (2-component exact DKW for binary L in {0, B};
     M-slice layer-cake DKW union for bounded L in [0, B]) — NO monotonicity assumption:
       P_{D_n}(1_A * E[L | S < hat_lam, D_n] <= alpha) >= 1 - delta.

All finite thresholds are preserved as lossless IEEE-754 float64 values (never rounded)
and serialized cleanly as RFC 8259 JSON (`allow_nan=False`) via explicit
`threshold_kind in {"pos_inf", "finite", "neg_inf"}`.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import itertools
import json
import math
from operator import itemgetter
from typing import Any, Literal

ThresholdKind = Literal["pos_inf", "finite", "neg_inf"]
SelectiveRiskMethod = Literal["split_crc", "scrc_i_dkw", "scrc_pac_rcps", "scrc_pac_dkw"]
SelectiveRiskGuarantee = Literal[
    "expected_unconditional_risk_le_alpha",
    "unconditional_abstain0_expected_selective_risk_le_alpha",
    "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
]

VALID_THRESHOLD_KINDS: tuple[ThresholdKind, ...] = ("pos_inf", "finite", "neg_inf")
VALID_SELECTIVE_RISK_METHODS: tuple[SelectiveRiskMethod, ...] = (
    "split_crc",
    "scrc_i_dkw",
    "scrc_pac_rcps",
    "scrc_pac_dkw",
)
VALID_SELECTIVE_RISK_GUARANTEES: tuple[SelectiveRiskGuarantee, ...] = (
    "expected_unconditional_risk_le_alpha",
    "unconditional_abstain0_expected_selective_risk_le_alpha",
    "pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
)

DEFAULT_DKW_DELTA: float = 0.05
DEFAULT_FIT_GRID_QUANTILES: tuple[float, ...] = (
    0.99,
    0.95,
    0.90,
    0.85,
    0.80,
    0.75,
    0.70,
    0.65,
    0.60,
    0.55,
    0.50,
    0.45,
    0.40,
    0.35,
    0.30,
    0.25,
    0.20,
    0.15,
    0.10,
    0.05,
)

_BINARY_TOL: float = 1e-12
_EXACT_TIE_REL_BAND: float = 1e-12
_ITEM0 = itemgetter(0)
_ITEM1 = itemgetter(1)
_ITEM2 = itemgetter(2)


# ---------------------------------------------------------------------------
# Fast C-Speed Pure-Stdlib Validation & Prefix Helpers
# ---------------------------------------------------------------------------


def _materialize_list(values: Sequence[float] | Any) -> list[Any]:
    if type(values) is list:
        return values
    if hasattr(values, "ravel"):
        return values.ravel().tolist()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def _as_float_list(values: Sequence[float] | Any, *, name: str, allow_bool: bool = True) -> list[float]:
    raw = _materialize_list(values)
    if not raw:
        return []
    types = set(map(type, raw))
    if types == {float}:
        if math.isfinite(sum(raw)):
            return raw
    elif types <= {float, int}:
        out = list(map(float, raw))
        if math.isfinite(sum(out)):
            return out
    elif allow_bool and types <= {float, int, bool}:
        out = list(map(float, raw))
        if math.isfinite(sum(out)):
            return out

    # General fallback with strict per-element validation (handles NaN, inf, huge finite, custom numeric types)
    out = []
    for idx, x in enumerate(raw):
        if isinstance(x, bool):
            if not allow_bool:
                raise ValueError(f"{name}[{idx}] cannot be bool, got {x!r}.")
            xf = 1.0 if x else 0.0
        else:
            xf = float(x)
        if not math.isfinite(xf):
            raise ValueError(f"{name}[{idx}] must be finite, got {x!r}.")
        out.append(xf)
    return out


def _validate_scores_and_losses(
    cal_scores: Sequence[float] | Any,
    cal_losses: Sequence[float] | Any,
    *,
    bound_b: float,
) -> tuple[list[float], list[float], float]:
    if isinstance(bound_b, bool) or not math.isfinite(float(bound_b)) or float(bound_b) <= 0.0:
        raise ValueError(f"bound_b must be finite and > 0, got {bound_b!r}.")
    b_val = float(bound_b)

    scores = _as_float_list(cal_scores, name="cal_scores", allow_bool=False)
    losses = _as_float_list(cal_losses, name="cal_losses", allow_bool=True)
    n = len(scores)
    if n == 0:
        raise ValueError("cal_scores and cal_losses must be non-empty.")
    if len(losses) != n:
        raise ValueError(f"cal_scores length ({n}) != cal_losses length ({len(losses)}).")

    min_l = min(losses)
    max_l = max(losses)
    tol_hi = b_val * (1.0 + 1e-12)
    if min_l < 0.0 or max_l > tol_hi:
        for idx, lv in enumerate(losses):
            if lv < 0.0 or lv > tol_hi:
                raise ValueError(f"cal_losses[{idx}]={lv!r} lies outside [0, {b_val}].")
    if max_l > b_val:
        losses = [b_val if lv > b_val else lv for lv in losses]
    return scores, losses, b_val


def _validate_positive_float(val: float, *, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    return float(val)


def _validate_unit_open_float(val: float, *, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)) or not (0.0 < float(val) < 1.0):
        raise ValueError(f"{name} must lie strictly in (0, 1), got {val!r}.")
    return float(val)


def _validate_xi(xi: float, *, allow_zero: bool) -> float:
    if isinstance(xi, bool) or not math.isfinite(float(xi)):
        raise ValueError(f"xi must be finite, got {xi!r}.")
    xf = float(xi)
    if allow_zero:
        if not (0.0 <= xf <= 1.0):
            raise ValueError(f"xi must lie in [0, 1], got {xi!r}.")
    else:
        if not (0.0 < xf <= 1.0):
            raise ValueError(f"xi must lie in (0, 1], got {xi!r}.")
    return xf


def _validate_max_threshold(max_threshold: float | None) -> float | None:
    if max_threshold is None:
        return None
    if isinstance(max_threshold, bool) or not math.isfinite(float(max_threshold)):
        raise ValueError(f"max_threshold must be None or a finite float, got {max_threshold!r}.")
    return float(max_threshold)


def _min_accepted_for_xi(n: int, xi: float) -> int:
    """Exact smallest integer k >= 1 satisfying k / n >= xi (using exact Fraction arithmetic)."""
    if xi <= 0.0:
        return 1
    xi_frac = Fraction(str(float(xi)))
    num = n * xi_frac.numerator
    den = xi_frac.denominator
    k = (num + den - 1) // den
    return max(1, k)


def _exact_coverage_ge_xi(k_acc: int, n: int, xi: float) -> bool:
    """Exact unrounded predicate `k_acc / n >= xi` using rational arithmetic."""
    if n <= 0:
        return False
    if xi <= 0.0:
        return k_acc >= 0
    xi_frac = Fraction(str(float(xi)))
    return k_acc * xi_frac.denominator >= n * xi_frac.numerator


def _resolve_is_binary(losses: list[float], b_val: float, is_binary: bool | None) -> bool:
    if is_binary is False:
        return False
    tol = _BINARY_TOL * b_val
    # Fast C-speed check for exact {0.0, b_val} binary arrays (common case)
    uniq = set(losses)
    if len(uniq) <= 2 and all((lv <= tol) or (abs(lv - b_val) <= tol) for lv in uniq):
        return True
    if is_binary is True:
        raise ValueError(f"is_binary=True requires all cal_losses in {{0, {b_val}}}.")
    return False


def _sort_scores_and_prefix_sums(
    scores: list[float],
    losses: list[float],
) -> tuple[list[float], list[float], list[float]]:
    """Sort `(score, loss)` pairs at C speed and return `(sorted_scores, sorted_losses, prefix_loss)`.

    For any threshold `u`, `idx = bisect_left(sorted_scores, u)` gives exact:
      - `k_acc = idx` (number of items strictly `< u`, even under arbitrary ties)
      - `sum_lt = prefix_loss[idx]` (sum of losses for items with `S_i < u`).
    """
    pairs = list(zip(scores, losses))
    pairs.sort()
    sorted_s = list(map(_ITEM0, pairs))
    sorted_l = list(map(_ITEM1, pairs))
    pref_l = list(itertools.accumulate(sorted_l, initial=0.0))
    return sorted_s, sorted_l, pref_l


# ---------------------------------------------------------------------------
# Exact Concentration Primitives (Pure Stdlib Float64)
# ---------------------------------------------------------------------------


def dkw_epsilon(n: int, delta: float = DEFAULT_DKW_DELTA) -> float:
    """Two-sided Massart-DKW uniform CDF deviation bound `sqrt(ln(2/delta) / (2n))`."""
    if isinstance(n, bool) or int(n) <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    d = _validate_unit_open_float(delta, name="delta")
    return math.sqrt(math.log(2.0 / d) / (2.0 * float(int(n))))


def dkw_epsilon_onesided(n: int, delta: float) -> float:
    """One-sided Massart (1990) tight DKW bound `sqrt(ln(1/delta) / (2n))` (valid for `0 < delta <= 0.5`)."""
    if isinstance(n, bool) or int(n) <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    if isinstance(delta, bool) or not math.isfinite(float(delta)) or not (0.0 < float(delta) <= 0.5):
        raise ValueError(f"One-sided Massart DKW requires 0 < delta <= 0.5, got {delta!r}.")
    return math.sqrt(math.log(1.0 / float(delta)) / (2.0 * float(int(n))))


def _binom_lower_tail_from_mode(
    r: int,
    k: int,
    p: float,
    *,
    upper_bound_tail: bool = True,
) -> float:
    """Exact P(Binom(k, p) <= r) when `0 <= r < (k + 1) * p`.

    Walks strictly downward from the peak term `j = r` using the exact PMF recurrence
    `t_{j-1} = t_j * (j / (k - j + 1)) * ((1 - p) / p)`, where the step ratio is strictly
    decreasing in `(0, 1)`. When `upper_bound_tail=True`, any early stop adds the exact
    geometric-series upper bound on the omitted tail so the value never underestimates;
    when `upper_bound_tail=False` (used inside complement `1 - upper_tail`), early stop
    truncates strictly from below so `1 - upper_tail` stays conservatively upper-bounded.
    """
    q = 1.0 - p
    log_peak = (
        math.lgamma(k + 1)
        - math.lgamma(r + 1)
        - math.lgamma(k - r + 1)
        + r * math.log(p)
        + (k - r) * math.log1p(-p)
    )
    if log_peak + math.log(float(r + 1)) < -746.0:
        return 0.0
    qp = q / p
    term = 1.0
    total = 1.0
    for j in range(r, 0, -1):
        ratio = (float(j) / float(k - j + 1)) * qp
        term *= ratio
        total += term
        if term <= 1e-16 * total and ratio < 0.99:
            if upper_bound_tail:
                total += term * (ratio / (1.0 - ratio))
            break
    log_val = log_peak + math.log(total)
    if log_val < -745.0:
        return 0.0
    val = math.exp(log_val)
    return 1.0 if val > 1.0 else val


def binom_cdf_le(r: int, k: int, p: float) -> float:
    """Exact pure-stdlib Binomial CDF `P(Binom(k, p) <= r)` in O(min(r, k-r)) with log-space stability."""
    if isinstance(k, bool) or int(k) <= 0:
        raise ValueError(f"k must be >= 1, got {k!r}.")
    if isinstance(r, bool):
        raise ValueError(f"r cannot be bool, got {r!r}.")
    if isinstance(p, bool) or math.isnan(float(p)):
        raise ValueError(f"p must be a non-NaN float, got {p!r}.")
    ri = int(r)
    ki = int(k)
    pf = float(p)
    if ri < 0:
        return 0.0
    if ri >= ki or pf <= 0.0:
        return 1.0
    if pf >= 1.0:
        return 0.0
    if ri < (ki + 1) * pf:
        return _binom_lower_tail_from_mode(ri, ki, pf, upper_bound_tail=True)
    # Complement symmetry: P(Binom(k, p) <= r) = 1 - P(Binom(k, 1 - p) <= k - r - 1)
    upper_tail = _binom_lower_tail_from_mode(ki - ri - 1, ki, 1.0 - pf, upper_bound_tail=False)
    res = 1.0 - upper_tail
    return 0.0 if res < 0.0 else (1.0 if res > 1.0 else res)


def clopper_pearson_ucb(r: int, k: int, delta_level: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for `Binomial(k, p)` at level `delta_level`.

    Returns `p_ucb in [0, 1]` such that `P(Binom(k, p) <= r) <= delta_level` for all `p >= p_ucb`.
    Requires `r >= 0` (raises `ValueError` on `r < 0` or `bool` inputs); returns `1.0` for `k <= 0`
    or `r >= k`, and exact `-expm1(ln(delta_level) / k)` when `r == 0`.
    Uses safeguarded log-CDF secant-bisection maintaining the exact conservative bracket
    `binom_cdf_le(r, k, lo) > delta_level >= binom_cdf_le(r, k, hi)`.
    """
    d = _validate_unit_open_float(delta_level, name="delta_level")
    if isinstance(r, bool) or isinstance(k, bool):
        raise ValueError(f"r and k cannot be bool, got r={r!r}, k={k!r}.")
    ri = int(r)
    ki = int(k)
    if ri < 0:
        raise ValueError(f"r must be >= 0, got {r!r}.")
    if ki <= 0 or ri >= ki:
        return 1.0
    if ri == 0:
        return min(1.0, -math.expm1(math.log(d) / float(ki)))

    lo = float(ri) / float(ki)
    # Tight conservative initial upper bracket from Hoeffding-KL (exact Chernoff upper bound on Binom tail)
    hi_cand = hoeffding_kl_ucb(lo, ki, d)
    cdf_hi = binom_cdf_le(ri, ki, hi_cand)
    if cdf_hi <= d:
        hi = hi_cand
    else:
        hi = 1.0
        cdf_hi = 0.0

    cdf_lo = binom_cdf_le(ri, ki, lo)
    if cdf_lo <= d:
        return lo
    log_d = math.log(d)
    f_lo = math.log(cdf_lo) - log_d
    f_hi = (math.log(cdf_hi) - log_d) if cdf_hi > 0.0 else -1e300

    for step in range(56):
        span = hi - lo
        if span <= 1e-14:
            break
        # Safeguarded secant in log-CDF space (alternating with bisection every 4 steps for guaranteed halving)
        if (step & 3) != 3 and cdf_hi > 0.0 and f_lo > 0.0 > f_hi:
            denom = f_lo - f_hi
            cand = lo + span * (f_lo / denom)
            margin = 0.05 * span
            if cand < lo + margin or cand > hi - margin:
                mid = 0.5 * (lo + hi)
            else:
                mid = cand
        else:
            mid = 0.5 * (lo + hi)

        cdf_mid = binom_cdf_le(ri, ki, mid)
        if cdf_mid > d:
            lo = mid
            cdf_lo = cdf_mid
            f_lo = math.log(cdf_mid) - log_d
        else:
            hi = mid
            cdf_hi = cdf_mid
            f_hi = (math.log(cdf_mid) - log_d) if cdf_mid > 0.0 else -1e300
    return hi


def _bernoulli_kl(a: float, b: float) -> float:
    if a <= 0.0:
        return -math.log1p(-b) if b < 1.0 else math.inf
    if a >= 1.0:
        return -math.log(b) if b > 0.0 else math.inf
    if b <= 0.0 or b >= 1.0:
        return math.inf
    return a * math.log(a / b) + (1.0 - a) * (math.log1p(-a) - math.log1p(-b))


def hoeffding_kl_ucb(mu_hat_unit: float, k: int, delta_level: float) -> float:
    """Exact Hoeffding-Chernoff KL upper confidence bound (Hoeffding 1963 Thm 1; Bates et al. 2021 Prop 2).

    Valid non-asymptotically for ANY i.i.d. bounded random variables `L_1, ..., L_k in [0, 1]`:
      `P(mu > hoeffding_kl_ucb(mu_hat, k, delta_level)) <= delta_level`.
    Rejects `NaN` or `bool` inputs (`ValueError`); returns `1.0` for `k <= 0` or `mu_hat_unit >= 1.0`,
    and `-expm1(-ln(1 / delta_level) / k)` when `mu_hat_unit <= 0.0`.
    Uses safeguarded Newton-bisection preserving `KL(mu0 || lo) <= rhs < KL(mu0 || hi)`.
    """
    d = _validate_unit_open_float(delta_level, name="delta_level")
    if isinstance(k, bool):
        raise ValueError(f"k cannot be bool, got {k!r}.")
    if isinstance(mu_hat_unit, bool) or math.isnan(float(mu_hat_unit)):
        raise ValueError(f"mu_hat_unit must be a non-NaN float, got {mu_hat_unit!r}.")
    ki = int(k)
    mu_raw = float(mu_hat_unit)
    if ki <= 0 or mu_raw >= 1.0:
        return 1.0
    mu0 = max(0.0, min(1.0, mu_raw))
    rhs = math.log(1.0 / d) / float(ki)
    if mu0 <= 0.0:
        return min(1.0, -math.expm1(-rhs))

    lo = mu0
    hi = min(1.0, mu0 + math.sqrt(0.5 * rhs))  # Pinsker inequality: KL(mu0 || p) >= 2 (p - mu0)^2
    if hi < 1.0 and _bernoulli_kl(mu0, hi) <= rhs:
        hi = 1.0

    # Safeguarded Newton starting from midpoint (KL is strictly increasing & convex in p > mu0)
    x = 0.5 * (lo + hi)
    for _ in range(56):
        span = hi - lo
        if span <= 1e-14:
            break
        kl_x = _bernoulli_kl(mu0, x)
        if kl_x <= rhs:
            lo = x
        else:
            hi = x
        if hi - lo <= 1e-14:
            break
        # d/dp KL(mu0 || p) = (p - mu0) / (p * (1 - p))
        if 0.0 < x < 1.0 and x > mu0:
            deriv = (x - mu0) / (x * (1.0 - x))
            nxt = x - (kl_x - rhs) / deriv
            if lo < nxt < hi:
                x = nxt
                continue
        x = 0.5 * (lo + hi)
    return hi


# ---------------------------------------------------------------------------
# Fit-Frozen Candidate Grid Builder (Pure Stdlib)
# ---------------------------------------------------------------------------


def _linear_quantile_sorted(sorted_vals: list[float], q: float) -> float:
    m = len(sorted_vals)
    pos = q * float(m - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - float(lo)
    return (1.0 - frac) * sorted_vals[lo] + frac * sorted_vals[hi]


def build_fit_candidate_thresholds(
    fit_scores: Sequence[float] | Any,
    *,
    quantiles: Sequence[float] = DEFAULT_FIT_GRID_QUANTILES,
    max_threshold: float | None = None,
) -> list[tuple[ThresholdKind, float | None]]:
    """Build deterministic descending candidate thresholds strictly from independent Fit scores.

    Lossless float64 thresholds; never peeks at calibration data.
    When `max_threshold` is provided, caps the grid at `("finite", max_threshold)` instead of `pos_inf`
    and drops any Fit quantiles strictly greater than `max_threshold`.
    """
    max_t = _validate_max_threshold(max_threshold)
    raw = _as_float_list(fit_scores, name="fit_scores", allow_bool=False)
    qs_clean: list[float] = []
    for q in quantiles:
        if isinstance(q, bool) or not math.isfinite(float(q)) or not (0.0 <= float(q) <= 1.0):
            raise ValueError(f"Each quantile must lie in [0, 1], got {q!r}.")
        qs_clean.append(float(q))

    cands: list[tuple[ThresholdKind, float | None]] = []
    seen: set[float] = set()
    if max_t is None:
        cands.append(("pos_inf", None))
    else:
        cands.append(("finite", max_t))
        seen.add(max_t)

    if raw:
        sorted_fit = sorted(raw)
        vals = [_linear_quantile_sorted(sorted_fit, q) for q in qs_clean]
        for v in sorted(vals, reverse=True):
            if not math.isfinite(v):
                continue
            if max_t is not None and v > max_t:
                continue
            if v not in seen:
                seen.add(v)
                cands.append(("finite", float(v)))
    return cands


# ---------------------------------------------------------------------------
# Exact Minimum Sample-Size (`min_n_required`) Solvers
# ---------------------------------------------------------------------------


def _is_feasible_split_crc(n: int, alpha: float, bound_b: float) -> bool:
    if n <= 0:
        return False
    if alpha >= bound_b:
        return True
    if n < (1 << 53) and alpha >= 1e-290 and bound_b >= 1e-290:
        prod = alpha * float(n + 1)
        if math.isfinite(prod):
            if prod >= bound_b + 1e-11 * bound_b:
                return True
            if prod <= bound_b - 1e-11 * bound_b:
                return False
    return Fraction(str(bound_b)) <= Fraction(str(alpha)) * (n + 1)


def _min_n_split_crc(alpha: float, bound_b: float) -> int:
    if alpha >= bound_b:
        return 1
    # Exact rational ceiling: smallest n >= 1 with bound_b / (n + 1) <= alpha  <=>  n >= ceil(bound_b / alpha) - 1.
    fb = Fraction(str(bound_b))
    fa = Fraction(str(alpha))
    q, rem = divmod(fb.numerator * fa.denominator, fb.denominator * fa.numerator)
    return max(1, int(q + (1 if rem else 0) - 1))


def _is_feasible_scrc_i_dkw(n: int, alpha: float, xi: float, delta: float, bound_b: float) -> bool:
    if n <= 0:
        return False
    alpha_slack = alpha - bound_b * delta
    if alpha_slack <= 0.0:
        return False
    xi_lcb = xi - math.sqrt(math.log(2.0 / delta) / (2.0 * float(n)))
    if xi_lcb <= 0.0:
        return False
    return _is_feasible_split_crc(n, alpha_slack * xi_lcb, bound_b)


def _min_n_scrc_i_dkw(alpha: float, xi: float, delta: float, bound_b: float) -> int | None:
    alpha_slack = alpha - bound_b * delta
    if alpha_slack <= 0.0 or xi <= 0.0:
        return None
    # Analytic quadratic estimate for (t^2 + 1) * alpha_slack * (xi - sqrt(c/2) / t) = bound_b
    s_half_c = math.sqrt(0.5 * math.log(2.0 / delta))
    t0 = (s_half_c + math.sqrt(s_half_c * s_half_c + 4.0 * xi * (bound_b / alpha_slack))) / (2.0 * xi)
    est = max(1, int(math.floor(t0 * t0)) - 1)
    while est > 1 and _is_feasible_scrc_i_dkw(est - 1, alpha, xi, delta, bound_b):
        est -= 1
    while not _is_feasible_scrc_i_dkw(est, alpha, xi, delta, bound_b):
        est += 1
    return est


def _is_feasible_scrc_pac_rcps(
    n: int,
    alpha: float,
    delta_per: float,
    bound_b: float,
    is_binary: bool,
) -> bool:
    if n <= 0:
        return False
    if alpha >= bound_b:
        return True
    # Zero-error UCB is identical for Clopper-Pearson and Hoeffding-KL: -expm1(ln(delta_per)/n) * B
    ucb = min(1.0, -math.expm1(math.log(delta_per) / float(n))) * bound_b
    return ucb <= alpha


def _min_n_scrc_pac_rcps(alpha: float, delta_per: float, bound_b: float, is_binary: bool) -> int:
    if alpha >= bound_b:
        return 1
    log_inv_dp = -math.log(delta_per)
    p0 = alpha / bound_b
    use_exact = (not math.isfinite(p0)) or p0 < 1e-15
    if not use_exact:
        denom = -math.log1p(-p0)
        ratio = log_inv_dp / denom if denom > 0.0 else math.inf
        use_exact = (not math.isfinite(ratio)) or ratio >= float(1 << 53)
    if use_exact:
        # For tiny p0 = alpha / bound_b, -log1p(-p0) == p0 to 15+ digits -> ceil(log(1/delta_per) * B / alpha).
        frac = Fraction(str(log_inv_dp)) * Fraction(str(bound_b)) / Fraction(str(alpha))
        q, rem = divmod(frac.numerator, frac.denominator)
        return max(1, int(q + (1 if rem else 0)))
    est = max(1, int(math.ceil(ratio)))
    if est < (1 << 53):
        while est > 1 and _is_feasible_scrc_pac_rcps(est - 1, alpha, delta_per, bound_b, is_binary):
            est -= 1
        while est < (1 << 53) and not _is_feasible_scrc_pac_rcps(est, alpha, delta_per, bound_b, is_binary):
            est += 1
    return est


def _is_feasible_scrc_pac_dkw(
    n: int,
    alpha: float,
    delta: float,
    bound_b: float,
    m_slices: int,
) -> bool:
    if n <= 0:
        return False
    c_f = math.log(2.0) - math.log(delta)
    eps_f = math.sqrt(c_f / (2.0 * float(n)))
    if eps_f >= 1.0:
        return False
    c_l = c_f if m_slices == 1 else (math.log(2.0 * float(m_slices)) - math.log(delta))
    eps_l = eps_f if m_slices == 1 else math.sqrt(c_l / (2.0 * float(n)))
    return (bound_b * eps_l) / (1.0 - eps_f) <= alpha


def _min_n_scrc_pac_dkw(alpha: float, delta: float, bound_b: float, m_slices: int) -> int:
    c_f = math.log(2.0) - math.log(delta)
    c_l = c_f if m_slices == 1 else (math.log(2.0 * float(m_slices)) - math.log(delta))
    sqrt_cf = math.sqrt(c_f)
    sqrt_cl = math.sqrt(c_l)
    r_ba = bound_b / alpha
    if (not math.isfinite(r_ba)) or r_ba >= 1e7:
        # Exact Fraction quadratic ceiling: ceil(((B/alpha)*sqrt(c_l) + sqrt(c_f))^2 / 2)
        term = (Fraction(str(bound_b)) / Fraction(str(alpha))) * Fraction(str(sqrt_cl)) + Fraction(str(sqrt_cf))
        frac = (term * term) / 2
        q, rem = divmod(frac.numerator, frac.denominator)
        return max(1, int(q + (1 if rem else 0)))
    ratio = ((r_ba * sqrt_cl + sqrt_cf) ** 2) * 0.5
    if (not math.isfinite(ratio)) or ratio >= float(1 << 53):
        term = (Fraction(str(bound_b)) / Fraction(str(alpha))) * Fraction(str(sqrt_cl)) + Fraction(str(sqrt_cf))
        frac = (term * term) / 2
        q, rem = divmod(frac.numerator, frac.denominator)
        return max(1, int(q + (1 if rem else 0)))
    est = max(1, int(math.ceil(ratio)))
    if est < (1 << 53):
        while est > 1 and _is_feasible_scrc_pac_dkw(est - 1, alpha, delta, bound_b, m_slices):
            est -= 1
        while est < (1 << 53) and not _is_feasible_scrc_pac_dkw(est, alpha, delta, bound_b, m_slices):
            est += 1
    return est


# ---------------------------------------------------------------------------
# Frozen Result Dataclass & RFC 8259 JSON Serialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectiveRiskCalibration:
    """Audited selective risk control calibration artifact with lossless float64 threshold."""

    method: SelectiveRiskMethod
    guarantee_type: SelectiveRiskGuarantee
    threshold_kind: ThresholdKind
    threshold: float | None
    feasible: bool
    min_n_required: int | None
    coverage_gate_passed: bool
    alpha: float
    bound_b: float
    n_cal: int
    cal_n_accepted: int
    cal_coverage: float
    cal_empirical_selective_risk: float | None
    cal_risk_bound: float | None
    delta: float | None = None
    xi: float | None = None
    ucb_bound: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method not in VALID_SELECTIVE_RISK_METHODS:
            raise ValueError(f"Unsupported method={self.method!r}.")
        if self.guarantee_type not in VALID_SELECTIVE_RISK_GUARANTEES:
            raise ValueError(f"Unsupported guarantee_type={self.guarantee_type!r}.")
        if self.threshold_kind not in VALID_THRESHOLD_KINDS:
            raise ValueError(f"Unsupported threshold_kind={self.threshold_kind!r}.")
        if self.threshold_kind == "finite":
            if self.threshold is None or isinstance(self.threshold, bool) or not math.isfinite(float(self.threshold)):
                raise ValueError(f"Finite threshold requires a finite float, got {self.threshold!r}.")
        else:
            if self.threshold is not None:
                raise ValueError(f"threshold_kind={self.threshold_kind!r} requires threshold=None.")

    @property
    def numeric_threshold(self) -> float:
        """Return IEEE-754 numeric cutoff (`+inf`, `-inf`, or lossless float64) for strict `<` acceptance."""
        if self.threshold_kind == "pos_inf":
            return float("inf")
        if self.threshold_kind == "neg_inf":
            return float("-inf")
        assert self.threshold is not None
        return float(self.threshold)

    @property
    def abstained(self) -> bool:
        """True iff the calibrated rule abstains on every input (`threshold_kind == 'neg_inf'`)."""
        return self.threshold_kind == "neg_inf"

    def accepts(self, score: float) -> bool:
        """Left-continuous strict `<` acceptance decision (`score < numeric_threshold`)."""
        if isinstance(score, bool):
            raise ValueError(f"score cannot be bool, got {score!r}.")
        sf = float(score)
        if math.isnan(sf):
            return False
        return sf < self.numeric_threshold

    def accept_mask(self, scores: Sequence[float] | Any) -> list[bool]:
        """Vectorized pure-stdlib strict `<` acceptance mask over a score sequence."""
        thr = self.numeric_threshold
        raw = _materialize_list(scores)
        out: list[bool] = []
        for x in raw:
            if isinstance(x, bool):
                raise ValueError(f"score cannot be bool, got {x!r}.")
            xf = float(x)
            out.append(False if math.isnan(xf) else (xf < thr))
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "method": self.method,
            "guarantee_type": self.guarantee_type,
            "threshold_kind": self.threshold_kind,
            "threshold": float(self.threshold) if self.threshold is not None else None,
            "feasible": bool(self.feasible),
            "min_n_required": int(self.min_n_required) if self.min_n_required is not None else None,
            "coverage_gate_passed": bool(self.coverage_gate_passed),
            "alpha": float(self.alpha),
            "delta": float(self.delta) if self.delta is not None else None,
            "xi": float(self.xi) if self.xi is not None else None,
            "bound_b": float(self.bound_b),
            "n_cal": int(self.n_cal),
            "cal_n_accepted": int(self.cal_n_accepted),
            "cal_coverage": float(self.cal_coverage),
            "cal_empirical_selective_risk": (
                float(self.cal_empirical_selective_risk) if self.cal_empirical_selective_risk is not None else None
            ),
            "cal_risk_bound": float(self.cal_risk_bound) if self.cal_risk_bound is not None else None,
            "ucb_bound": self.ucb_bound,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SelectiveRiskCalibration":
        ver = int(payload.get("schema_version", 1))
        if ver != 1:
            raise ValueError(f"Unsupported SelectiveRiskCalibration schema_version={ver!r}.")
        thr_raw = payload.get("threshold")
        min_n_raw = payload.get("min_n_required")
        delta_raw = payload.get("delta")
        xi_raw = payload.get("xi")
        emp_raw = payload.get("cal_empirical_selective_risk")
        bnd_raw = payload.get("cal_risk_bound")
        return cls(
            method=payload["method"],
            guarantee_type=payload["guarantee_type"],
            threshold_kind=payload["threshold_kind"],
            threshold=float(thr_raw) if thr_raw is not None else None,
            feasible=bool(payload["feasible"]),
            min_n_required=int(min_n_raw) if min_n_raw is not None else None,
            coverage_gate_passed=bool(payload["coverage_gate_passed"]),
            alpha=float(payload["alpha"]),
            bound_b=float(payload["bound_b"]),
            n_cal=int(payload["n_cal"]),
            cal_n_accepted=int(payload["cal_n_accepted"]),
            cal_coverage=float(payload["cal_coverage"]),
            cal_empirical_selective_risk=float(emp_raw) if emp_raw is not None else None,
            cal_risk_bound=float(bnd_raw) if bnd_raw is not None else None,
            delta=float(delta_raw) if delta_raw is not None else None,
            xi=float(xi_raw) if xi_raw is not None else None,
            ucb_bound=str(payload["ucb_bound"]) if payload.get("ucb_bound") is not None else None,
            details=dict(payload.get("details") or {}),
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize losslessly to strict RFC 8259 JSON (`allow_nan=False`)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "SelectiveRiskCalibration":
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        if not isinstance(payload, Mapping):
            raise ValueError("Expected JSON object for SelectiveRiskCalibration.")
        return cls.from_dict(payload)


# ---------------------------------------------------------------------------
# 1. Exact Theorem 2 Split-CRC (`calibrate_split_crc`)
# ---------------------------------------------------------------------------


def _split_crc_exact_le(
    sum_lt: float,
    accepted_losses: Sequence[float],
    *,
    a_val: float,
    b_val: float,
    n: int,
    rhs_exact: float,
) -> bool:
    """Exact scale-invariant predicate `(sum(accepted_losses) + B) / (n + 1) <= alpha`.

    Assumes feasibility (`B <= alpha * (n + 1)`) has already been verified via exact `Fraction`.
    Zero anti-conservative slack: fast float64 check outside a relative `1e-12` boundary band,
    falling back to exact rational `Fraction` arithmetic whenever `sum_lt + B` lies near `alpha * (n + 1)`.
    """
    if sum_lt == 0.0:
        return True
    lhs = sum_lt + b_val
    rel_band = max(_EXACT_TIE_REL_BAND, 4.0 * float(n + 1) * 2.220446049250313e-16)
    band = rel_band * max(lhs, rhs_exact)
    if lhs < rhs_exact - band:
        return True
    if lhs > rhs_exact + band:
        return False
    exact_sum = sum((Fraction(str(lv)) for lv in accepted_losses), Fraction(0))
    return exact_sum + Fraction(str(b_val)) <= Fraction(str(a_val)) * (n + 1)


def _calibrate_split_crc_validated(
    scores: list[float],
    losses: list[float],
    *,
    a_val: float,
    b_val: float,
    max_t: float | None,
) -> SelectiveRiskCalibration:
    n = len(scores)
    denom = float(n + 1)
    feasible = _is_feasible_split_crc(n, a_val, b_val)
    min_n_req = _min_n_split_crc(a_val, b_val)

    if not feasible:
        return SelectiveRiskCalibration(
            method="split_crc",
            guarantee_type="expected_unconditional_risk_le_alpha",
            threshold_kind="neg_inf",
            threshold=None,
            feasible=False,
            min_n_required=min_n_req,
            coverage_gate_passed=False,
            alpha=a_val,
            bound_b=b_val,
            n_cal=n,
            cal_n_accepted=0,
            cal_coverage=0.0,
            cal_empirical_selective_risk=None,
            cal_risk_bound=b_val / denom,
            ucb_bound="split_crc_plus_b",
            details={"max_threshold": max_t},
        )

    rhs_exact = a_val * denom
    if max_t is None:
        total_l = math.fsum(losses)
        if _split_crc_exact_le(total_l, losses, a_val=a_val, b_val=b_val, n=n, rhs_exact=rhs_exact):
            return SelectiveRiskCalibration(
                method="split_crc",
                guarantee_type="expected_unconditional_risk_le_alpha",
                threshold_kind="pos_inf",
                threshold=None,
                feasible=True,
                min_n_required=min_n_req,
                coverage_gate_passed=True,
                alpha=a_val,
                bound_b=b_val,
                n_cal=n,
                cal_n_accepted=n,
                cal_coverage=1.0,
                cal_empirical_selective_risk=total_l / float(n),
                cal_risk_bound=(total_l + b_val) / denom,
                ucb_bound="split_crc_plus_b",
                details={"max_threshold": max_t},
            )

    sorted_s, sorted_l, pref_l = _sort_scores_and_prefix_sums(scores, losses)
    if max_t is None:
        top_idx = n
    else:
        top_idx = bisect.bisect_left(sorted_s, max_t)
        top_sum = pref_l[top_idx]
        if _split_crc_exact_le(top_sum, sorted_l[:top_idx], a_val=a_val, b_val=b_val, n=n, rhs_exact=rhs_exact):
            return SelectiveRiskCalibration(
                method="split_crc",
                guarantee_type="expected_unconditional_risk_le_alpha",
                threshold_kind="finite",
                threshold=max_t,
                feasible=True,
                min_n_required=min_n_req,
                coverage_gate_passed=True,
                alpha=a_val,
                bound_b=b_val,
                n_cal=n,
                cal_n_accepted=top_idx,
                cal_coverage=float(top_idx) / float(n),
                cal_empirical_selective_risk=(top_sum / float(top_idx)) if top_idx > 0 else None,
                cal_risk_bound=(top_sum + b_val) / denom,
                ucb_bound="split_crc_plus_b",
                details={"max_threshold": max_t},
            )

    idx = top_idx
    while idx > 0:
        u = sorted_s[idx - 1]
        idx -= 1
        while idx > 0 and sorted_s[idx - 1] == u:
            idx -= 1
        sum_lt = pref_l[idx]
        if _split_crc_exact_le(sum_lt, sorted_l[:idx], a_val=a_val, b_val=b_val, n=n, rhs_exact=rhs_exact):
            return SelectiveRiskCalibration(
                method="split_crc",
                guarantee_type="expected_unconditional_risk_le_alpha",
                threshold_kind="finite",
                threshold=u,
                feasible=True,
                min_n_required=min_n_req,
                coverage_gate_passed=True,
                alpha=a_val,
                bound_b=b_val,
                n_cal=n,
                cal_n_accepted=idx,
                cal_coverage=float(idx) / float(n),
                cal_empirical_selective_risk=(sum_lt / float(idx)) if idx > 0 else None,
                cal_risk_bound=(sum_lt + b_val) / denom,
                ucb_bound="split_crc_plus_b",
                details={"max_threshold": max_t},
            )

    return SelectiveRiskCalibration(
        method="split_crc",
        guarantee_type="expected_unconditional_risk_le_alpha",
        threshold_kind="neg_inf",
        threshold=None,
        feasible=True,
        min_n_required=min_n_req,
        coverage_gate_passed=False,
        alpha=a_val,
        bound_b=b_val,
        n_cal=n,
        cal_n_accepted=0,
        cal_coverage=0.0,
        cal_empirical_selective_risk=None,
        cal_risk_bound=b_val / denom,
        ucb_bound="split_crc_plus_b",
        details={"max_threshold": max_t},
    )


def calibrate_split_crc(
    cal_scores: Sequence[float] | Any,
    cal_losses: Sequence[float] | Any,
    *,
    alpha: float,
    bound_b: float = 1.0,
    max_threshold: float | None = None,
) -> SelectiveRiskCalibration:
    """Exact Theorem 2 Split-CRC threshold with mandatory `+B/(n+1)` and left-continuous strict `<`.

    Computes:
      `hat_lam = sup { lam <= max_threshold : (sum_{i: S_i < lam} L_i + B) / (n + 1) <= alpha }`
    in O(n log n) pure-stdlib float64 arithmetic with zero rounding of `hat_lam`.

    Guarantee (finite-sample exact under exchangeability):
      `E[L_{n+1} * 1[S_{n+1} < hat_lam]] <= alpha`.
    """
    scores, losses, b_val = _validate_scores_and_losses(cal_scores, cal_losses, bound_b=bound_b)
    a_val = _validate_positive_float(alpha, name="alpha")
    max_t = _validate_max_threshold(max_threshold)
    return _calibrate_split_crc_validated(scores, losses, a_val=a_val, b_val=b_val, max_t=max_t)


# ---------------------------------------------------------------------------
# 2. Tightened Split-CRC + Massart-DKW Coverage Gate (`calibrate_scrc_i_dkw`)
# ---------------------------------------------------------------------------


def calibrate_scrc_i_dkw(
    cal_scores: Sequence[float] | Any,
    cal_losses: Sequence[float] | Any,
    *,
    alpha: float,
    xi: float,
    delta: float = DEFAULT_DKW_DELTA,
    bound_b: float = 1.0,
    max_threshold: float | None = None,
) -> SelectiveRiskCalibration:
    """Tightened Split-CRC + Massart-DKW Coverage Gate (`SCRC-I-DKW`).

    Guarantee (finite-sample exact under i.i.d. Cal + Test):
      `E[1_A * SelRisk(hat_lam)] <= alpha`
    where `A = {F_n(hat_lam_crc^-) >= xi}` (exact rational empirical coverage gate)
    and `hat_lam = hat_lam_crc` on `A`, else `-inf` (abstain, selective risk = 0).
    """
    scores, losses, b_val = _validate_scores_and_losses(cal_scores, cal_losses, bound_b=bound_b)
    a_val = _validate_positive_float(alpha, name="alpha")
    xi_val = _validate_xi(xi, allow_zero=False)
    d_val = _validate_unit_open_float(delta, name="delta")
    max_t = _validate_max_threshold(max_threshold)

    n = len(scores)
    eps = math.sqrt(math.log(2.0 / d_val) / (2.0 * float(n)))
    xi_lcb = max(0.0, xi_val - eps)
    alpha_slack = max(0.0, a_val - b_val * d_val)
    alpha_eff = alpha_slack * xi_lcb
    feas_lhs = float(n + 1) * alpha_eff
    feasible = _is_feasible_scrc_i_dkw(n, a_val, xi_val, d_val, b_val)
    min_n_req = _min_n_scrc_i_dkw(a_val, xi_val, d_val, b_val)

    base_details: dict[str, Any] = {
        "dkw_eps": eps,
        "xi_lcb": xi_lcb,
        "alpha_slack": alpha_slack,
        "alpha_eff": alpha_eff,
        "feasibility_lhs": feas_lhs,
        "max_threshold": max_t,
    }
    if min_n_req is None:
        base_details["infeasibility_reason"] = "alpha <= bound_b * delta; reduce delta strictly below alpha / bound_b"

    if not feasible:
        return SelectiveRiskCalibration(
            method="scrc_i_dkw",
            guarantee_type="unconditional_abstain0_expected_selective_risk_le_alpha",
            threshold_kind="neg_inf",
            threshold=None,
            feasible=False,
            min_n_required=min_n_req,
            coverage_gate_passed=False,
            alpha=a_val,
            delta=d_val,
            xi=xi_val,
            bound_b=b_val,
            n_cal=n,
            cal_n_accepted=0,
            cal_coverage=0.0,
            cal_empirical_selective_risk=None,
            cal_risk_bound=None,
            ucb_bound="split_crc_dkw_gate",
            details={**base_details, "cal_n_accepted_unfiltered": 0, "cal_coverage_unfiltered": 0.0},
        )

    crc = _calibrate_split_crc_validated(
        scores,
        losses,
        a_val=alpha_eff,
        b_val=b_val,
        max_t=max_t,
    )
    n_acc = crc.cal_n_accepted
    raw_cov = float(n_acc) / float(n)
    if crc.abstained or not _exact_coverage_ge_xi(n_acc, n, xi_val):
        return SelectiveRiskCalibration(
            method="scrc_i_dkw",
            guarantee_type="unconditional_abstain0_expected_selective_risk_le_alpha",
            threshold_kind="neg_inf",
            threshold=None,
            feasible=True,
            min_n_required=min_n_req,
            coverage_gate_passed=False,
            alpha=a_val,
            delta=d_val,
            xi=xi_val,
            bound_b=b_val,
            n_cal=n,
            cal_n_accepted=0,
            cal_coverage=0.0,
            cal_empirical_selective_risk=None,
            cal_risk_bound=None,
            ucb_bound="split_crc_dkw_gate",
            details={**base_details, "cal_n_accepted_unfiltered": n_acc, "cal_coverage_unfiltered": raw_cov},
        )

    eff_bound = (crc.cal_risk_bound / xi_lcb + b_val * d_val) if crc.cal_risk_bound is not None else a_val
    return SelectiveRiskCalibration(
        method="scrc_i_dkw",
        guarantee_type="unconditional_abstain0_expected_selective_risk_le_alpha",
        threshold_kind=crc.threshold_kind,
        threshold=crc.threshold,
        feasible=True,
        min_n_required=min_n_req,
        coverage_gate_passed=True,
        alpha=a_val,
        delta=d_val,
        xi=xi_val,
        bound_b=b_val,
        n_cal=n,
        cal_n_accepted=n_acc,
        cal_coverage=raw_cov,
        cal_empirical_selective_risk=crc.cal_empirical_selective_risk,
        cal_risk_bound=eff_bound,
        ucb_bound="split_crc_dkw_gate",
        details={
            **base_details,
            "cal_n_accepted_unfiltered": n_acc,
            "cal_coverage_unfiltered": raw_cov,
            "crc_upper_risk": crc.cal_risk_bound,
        },
    )


# ---------------------------------------------------------------------------
# 3. Fit-Frozen Grid RCPS (`calibrate_scrc_pac`)
# ---------------------------------------------------------------------------


def _normalize_candidate_grid(
    candidate_thresholds: Sequence[float | tuple[str, float | None]],
) -> list[tuple[ThresholdKind, float | None]]:
    """Normalize and deduplicate Fit-frozen candidate thresholds in descending order."""
    has_pos_inf = False
    finite_seen: set[float] = set()
    finite_vals: list[float] = []

    for idx, entry in enumerate(candidate_thresholds):
        if isinstance(entry, tuple) and len(entry) == 2:
            kind_raw, val_raw = entry
            if kind_raw == "pos_inf":
                has_pos_inf = True
            elif kind_raw == "finite":
                if val_raw is None or isinstance(val_raw, bool) or not math.isfinite(float(val_raw)):
                    raise ValueError(f"candidate_thresholds[{idx}] finite entry invalid: {entry!r}.")
                vf = float(val_raw)
                if vf not in finite_seen:
                    finite_seen.add(vf)
                    finite_vals.append(vf)
            else:
                raise ValueError(f"candidate_thresholds[{idx}] unsupported kind: {entry!r}.")
        else:
            if isinstance(entry, bool):
                raise ValueError(f"candidate_thresholds[{idx}] cannot be bool: {entry!r}.")
            vf = float(entry)
            if math.isnan(vf):
                raise ValueError(f"candidate_thresholds[{idx}] cannot be NaN.")
            if math.isinf(vf):
                if vf > 0.0:
                    has_pos_inf = True
                else:
                    raise ValueError(f"candidate_thresholds[{idx}] cannot be -inf.")
            else:
                if vf not in finite_seen:
                    finite_seen.add(vf)
                    finite_vals.append(vf)

    ordered: list[tuple[ThresholdKind, float | None]] = []
    if has_pos_inf:
        ordered.append(("pos_inf", None))
    for vf in sorted(finite_vals, reverse=True):
        ordered.append(("finite", vf))
    if not ordered:
        raise ValueError("candidate_thresholds must contain at least one threshold.")
    return ordered


def calibrate_scrc_pac(
    cal_scores: Sequence[float] | Any,
    cal_losses: Sequence[float] | Any,
    *,
    candidate_thresholds: Sequence[float | tuple[str, float | None]],
    alpha: float,
    delta: float = DEFAULT_DKW_DELTA,
    xi: float = 0.0,
    bound_b: float = 1.0,
    is_binary: bool | None = None,
) -> SelectiveRiskCalibration:
    """True `(1 - delta)`-PAC Selective Risk Control on a Fit-frozen candidate grid (`SCRC-PAC-RCPS`).

    Uses Bonferroni union bound (`delta / K`) over `K` strictly independent Fit-frozen candidate
    thresholds (e.g., from `build_fit_candidate_thresholds(fit_scores)`) with exact:
      - Clopper-Pearson UCB for binary losses `L in {0, B}`, or
      - Hoeffding-Chernoff KL UCB for general bounded losses `L in [0, B]`.

    Guarantee (finite-sample exact under i.i.d. Cal + Test, NO monotonicity assumption on
    conditional risk `E[L | S < u]`):
      `P_{D_n}(1_A * E[L | S < hat_lam, D_n] <= alpha) >= 1 - delta`.

    Note: If continuous `[0, B]` losses can take exact `0` or `B` with non-negligible
    probability, pass `is_binary=False` explicitly so bound selection never depends on `cal_losses`.
    """
    scores, losses, b_val = _validate_scores_and_losses(cal_scores, cal_losses, bound_b=bound_b)
    a_val = _validate_positive_float(alpha, name="alpha")
    d_val = _validate_unit_open_float(delta, name="delta")
    xi_val = _validate_xi(xi, allow_zero=True)
    ordered = _normalize_candidate_grid(candidate_thresholds)

    n = len(scores)
    k_grid = len(ordered)
    delta_per = d_val / float(k_grid)
    is_binary_eff = _resolve_is_binary(losses, b_val, is_binary)
    ucb_kind = "clopper_pearson" if is_binary_eff else "hoeffding_kl"

    min_k_at_xi = _min_accepted_for_xi(n, xi_val)
    min_n_req = _min_n_scrc_pac_rcps(a_val, delta_per, b_val, is_binary_eff)
    feasible = n >= min_n_req
    log_dp = math.log(delta_per)
    min_ucb_at_n = min(1.0, -math.expm1(log_dp / float(n))) * b_val
    min_ucb_at_xi = min(1.0, -math.expm1(log_dp / float(min_k_at_xi))) * b_val
    min_n_at_xi: int | None = None
    if xi_val > 0.0:
        xi_frac = Fraction(str(xi_val))
        num_xi = min_n_req * xi_frac.denominator
        min_n_at_xi = (num_xi + xi_frac.numerator - 1) // xi_frac.numerator

    base_details: dict[str, Any] = {
        "n_grid": k_grid,
        "delta_per_grid": delta_per,
        "is_binary": is_binary_eff,
        "min_accepted_required": min_n_req,
        "min_n_required_at_xi": min_n_at_xi,
        "min_possible_ucb_at_n": min_ucb_at_n,
        "min_possible_ucb_at_xi": min_ucb_at_xi,
        "feasible_at_xi": min_ucb_at_xi <= a_val,
    }

    if not feasible:
        return SelectiveRiskCalibration(
            method="scrc_pac_rcps",
            guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
            threshold_kind="neg_inf",
            threshold=None,
            feasible=False,
            min_n_required=min_n_req,
            coverage_gate_passed=False,
            alpha=a_val,
            delta=d_val,
            xi=xi_val,
            bound_b=b_val,
            n_cal=n,
            cal_n_accepted=0,
            cal_coverage=0.0,
            cal_empirical_selective_risk=None,
            cal_risk_bound=None,
            ucb_bound=ucb_kind,
            details=base_details,
        )

    sorted_s, _, pref_l = _sort_scores_and_prefix_sums(scores, losses)
    p0 = a_val / b_val
    log_inv_dp = -log_dp
    min_k_needed = max(min_k_at_xi, min_n_req)

    for kind, u_val in ordered:
        if kind == "pos_inf":
            k_acc = n
        else:
            assert u_val is not None
            k_acc = bisect.bisect_left(sorted_s, u_val)
        if k_acc < min_k_needed:
            break

        sum_l = pref_l[k_acc]
        if is_binary_eff:
            r_err = int(round(sum_l / b_val))
            if r_err < 0:
                r_err = 0
            elif r_err > k_acc:
                r_err = k_acc
            if a_val < b_val:
                if (float(r_err) / float(k_acc)) >= p0:
                    continue
                if binom_cdf_le(r_err, k_acc, p0) > delta_per:
                    continue
            ucb = clopper_pearson_ucb(r_err, k_acc, delta_per) * b_val
            emp_risk = (float(r_err) * b_val) / float(k_acc)
        else:
            emp_risk = sum_l / float(k_acc)
            mu_unit = max(0.0, min(1.0, emp_risk / b_val))
            if a_val < b_val:
                if mu_unit >= p0:
                    continue
                if _bernoulli_kl(mu_unit, p0) < (log_inv_dp / float(k_acc)):
                    continue
            ucb = hoeffding_kl_ucb(mu_unit, k_acc, delta_per) * b_val

        if ucb <= a_val:
            return SelectiveRiskCalibration(
                method="scrc_pac_rcps",
                guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
                threshold_kind=kind,
                threshold=u_val,
                feasible=True,
                min_n_required=min_n_req,
                coverage_gate_passed=True,
                alpha=a_val,
                delta=d_val,
                xi=xi_val,
                bound_b=b_val,
                n_cal=n,
                cal_n_accepted=k_acc,
                cal_coverage=float(k_acc) / float(n),
                cal_empirical_selective_risk=emp_risk,
                cal_risk_bound=ucb,
                ucb_bound=ucb_kind,
                details=base_details,
            )

    return SelectiveRiskCalibration(
        method="scrc_pac_rcps",
        guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
        threshold_kind="neg_inf",
        threshold=None,
        feasible=True,
        min_n_required=min_n_req,
        coverage_gate_passed=False,
        alpha=a_val,
        delta=d_val,
        xi=xi_val,
        bound_b=b_val,
        n_cal=n,
        cal_n_accepted=0,
        cal_coverage=0.0,
        cal_empirical_selective_risk=None,
        cal_risk_bound=None,
        ucb_bound=ucb_kind,
        details=base_details,
    )


# ---------------------------------------------------------------------------
# 4. Zero-Fit-Split Simultaneous Massart-DKW Ratio UCB (`calibrate_scrc_pac_dkw`)
# ---------------------------------------------------------------------------


def _layer_cake_upper_losses(losses: list[float], b_val: float, m_slices: int) -> list[float]:
    """Deterministic upper step quantization `L_upper = (B/M) * ceil(M * L / B) >= L`."""
    scale = float(m_slices) / b_val
    use_scale = math.isfinite(scale)
    step = b_val / float(m_slices)
    ceil = math.ceil
    out: list[float] = []
    for lv in losses:
        if lv <= 0.0:
            out.append(0.0)
        elif lv >= b_val:
            out.append(b_val)
        else:
            k_step = ceil(lv * scale) if use_scale else ceil((lv / b_val) * float(m_slices))
            if k_step >= m_slices:
                out.append(b_val)
            else:
                up = step * float(k_step)
                if up < lv:
                    k_step += 1
                    up = b_val if k_step >= m_slices else (step * float(k_step))
                out.append(b_val if up > b_val else up)
    return out


def calibrate_scrc_pac_dkw(
    cal_scores: Sequence[float] | Any,
    cal_losses: Sequence[float] | Any,
    *,
    alpha: float,
    delta: float = DEFAULT_DKW_DELTA,
    xi: float = 0.0,
    bound_b: float = 1.0,
    is_binary: bool | None = None,
    cont_slices: int = 20,
    max_threshold: float | None = None,
) -> SelectiveRiskCalibration:
    """Zero-Fit-split `(1 - delta)`-PAC Selective Risk Control via simultaneous Massart-DKW ratio UCB.

    Bounds BOTH `F(u^-) >= F_n(u^-) - eps_F` AND `M(u^-) <= M_n^upper(u^-) + B * eps_L`
    simultaneously over ALL `u in R union {+inf}` in O(n log n) pure-stdlib float64:
      - Binary `L in {0, B}`: 2-component exact one-sided Massart-DKW (`delta/2` + `delta/2`).
      - Bounded `L in [0, B]`: `M`-slice layer-cake one-sided Massart-DKW union (`delta/2` + `M * delta/(2M)`).

    Guarantee (finite-sample exact under i.i.d. Cal + Test, NO Fit split, NO monotonicity assumption):
      `P_{D_n}(1_A * E[L | S < hat_lam, D_n] <= alpha) >= 1 - delta`.

    Note: If continuous `[0, B]` losses can take exact `0` or `B` with non-negligible
    probability, pass `is_binary=False` explicitly so bound selection never depends on `cal_losses`.
    """
    scores, losses, b_val = _validate_scores_and_losses(cal_scores, cal_losses, bound_b=bound_b)
    a_val = _validate_positive_float(alpha, name="alpha")
    d_val = _validate_unit_open_float(delta, name="delta")
    xi_val = _validate_xi(xi, allow_zero=True)
    max_t = _validate_max_threshold(max_threshold)
    if isinstance(cont_slices, bool) or int(cont_slices) < 1:
        raise ValueError(f"cont_slices must be an integer >= 1, got {cont_slices!r}.")

    n = len(scores)
    is_binary_eff = _resolve_is_binary(losses, b_val, is_binary)
    m_slices = 1 if is_binary_eff else int(cont_slices)

    c_f = math.log(2.0) - math.log(d_val)
    c_l = c_f if is_binary_eff else (math.log(2.0 * float(m_slices)) - math.log(d_val))
    inv_2n = 1.0 / (2.0 * float(n))
    eps_f = math.sqrt(c_f * inv_2n)
    eps_l = eps_f if is_binary_eff else math.sqrt(c_l * inv_2n)

    min_n_req = _min_n_scrc_pac_dkw(a_val, d_val, b_val, m_slices)
    feasible = n >= min_n_req
    c_lcb_at_xi = max(0.0, xi_val - eps_f)
    min_ucb_at_1 = (b_val * eps_l) / (1.0 - eps_f) if eps_f < 1.0 else None
    ucb_kind = (
        "simultaneous_massart_dkw_binary"
        if is_binary_eff
        else f"simultaneous_massart_dkw_{m_slices}slice"
    )
    min_n_at_xi: int | None = None
    if xi_val > 0.0:
        num_xi = (b_val * math.sqrt(c_l) + a_val * math.sqrt(c_f)) ** 2
        min_n_at_xi = max(1, int(math.ceil(num_xi / (2.0 * (a_val * xi_val) ** 2))))

    base_details: dict[str, Any] = {
        "is_binary": is_binary_eff,
        "cont_slices": m_slices,
        "dkw_eps": eps_f,
        "dkw_eps_loss": eps_l,
        "xi_lcb": c_lcb_at_xi,
        "min_n_required_at_xi": min_n_at_xi,
        "min_possible_ucb_at_full_coverage": min_ucb_at_1,
        "max_threshold": max_t,
    }

    if not feasible:
        return SelectiveRiskCalibration(
            method="scrc_pac_dkw",
            guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
            threshold_kind="neg_inf",
            threshold=None,
            feasible=False,
            min_n_required=min_n_req,
            coverage_gate_passed=False,
            alpha=a_val,
            delta=d_val,
            xi=xi_val,
            bound_b=b_val,
            n_cal=n,
            cal_n_accepted=0,
            cal_coverage=0.0,
            cal_empirical_selective_risk=None,
            cal_risk_bound=None,
            ucb_bound=ucb_kind,
            details={**base_details, "cal_c_lcb": 0.0},
        )

    if is_binary_eff:
        sorted_s, _, pref_l = _sort_scores_and_prefix_sums(scores, losses)
        pref_upper = pref_l
    else:
        up_losses = _layer_cake_upper_losses(losses, b_val, m_slices)
        triples = list(zip(scores, losses, up_losses))
        triples.sort()
        sorted_s = list(map(_ITEM0, triples))
        pref_l = list(itertools.accumulate(map(_ITEM1, triples), initial=0.0))
        pref_upper = list(itertools.accumulate(map(_ITEM2, triples), initial=0.0))

    min_k_req = max(_min_accepted_for_xi(n, xi_val), int(math.floor(eps_f * float(n))) + 1)
    inv_n = 1.0 / float(n)
    b_eps_l = b_val * eps_l

    if max_t is None:
        top_kind: ThresholdKind = "pos_inf"
        top_u: float | None = None
        top_idx = n
    else:
        top_kind = "finite"
        top_u = max_t
        top_idx = bisect.bisect_left(sorted_s, max_t)

    # Check top candidate (`pos_inf` or `max_threshold`) first
    if top_idx >= min_k_req:
        f_n = float(top_idx) * inv_n
        c_lcb = f_n - eps_f
        if c_lcb > 0.0:
            ucb = (pref_upper[top_idx] * inv_n + b_eps_l) / c_lcb
            if ucb <= a_val:
                return SelectiveRiskCalibration(
                    method="scrc_pac_dkw",
                    guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
                    threshold_kind=top_kind,
                    threshold=top_u,
                    feasible=True,
                    min_n_required=min_n_req,
                    coverage_gate_passed=True,
                    alpha=a_val,
                    delta=d_val,
                    xi=xi_val,
                    bound_b=b_val,
                    n_cal=n,
                    cal_n_accepted=top_idx,
                    cal_coverage=f_n,
                    cal_empirical_selective_risk=pref_l[top_idx] / float(top_idx),
                    cal_risk_bound=ucb,
                    ucb_bound=ucb_kind,
                    details={**base_details, "cal_c_lcb": c_lcb},
                )

    # Scan descending unique calibration scores strictly below top_idx
    idx = top_idx
    while idx >= min_k_req:
        u = sorted_s[idx - 1]
        idx -= 1
        while idx > 0 and sorted_s[idx - 1] == u:
            idx -= 1
        if idx < min_k_req:
            break
        f_n = float(idx) * inv_n
        c_lcb = f_n - eps_f
        if c_lcb <= 0.0:
            break
        ucb = (pref_upper[idx] * inv_n + b_eps_l) / c_lcb
        if ucb <= a_val:
            return SelectiveRiskCalibration(
                method="scrc_pac_dkw",
                guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
                threshold_kind="finite",
                threshold=u,
                feasible=True,
                min_n_required=min_n_req,
                coverage_gate_passed=True,
                alpha=a_val,
                delta=d_val,
                xi=xi_val,
                bound_b=b_val,
                n_cal=n,
                cal_n_accepted=idx,
                cal_coverage=f_n,
                cal_empirical_selective_risk=pref_l[idx] / float(idx),
                cal_risk_bound=ucb,
                ucb_bound=ucb_kind,
                details={**base_details, "cal_c_lcb": c_lcb},
            )

    return SelectiveRiskCalibration(
        method="scrc_pac_dkw",
        guarantee_type="pac_conditional_selective_risk_le_alpha_with_prob_ge_1_minus_delta",
        threshold_kind="neg_inf",
        threshold=None,
        feasible=True,
        min_n_required=min_n_req,
        coverage_gate_passed=False,
        alpha=a_val,
        delta=d_val,
        xi=xi_val,
        bound_b=b_val,
        n_cal=n,
        cal_n_accepted=0,
        cal_coverage=0.0,
        cal_empirical_selective_risk=None,
        cal_risk_bound=None,
        ucb_bound=ucb_kind,
        details={**base_details, "cal_c_lcb": 0.0},
    )


__all__ = [
    "DEFAULT_DKW_DELTA",
    "DEFAULT_FIT_GRID_QUANTILES",
    "SelectiveRiskCalibration",
    "SelectiveRiskGuarantee",
    "SelectiveRiskMethod",
    "ThresholdKind",
    "VALID_SELECTIVE_RISK_GUARANTEES",
    "VALID_SELECTIVE_RISK_METHODS",
    "VALID_THRESHOLD_KINDS",
    "binom_cdf_le",
    "build_fit_candidate_thresholds",
    "calibrate_scrc_i_dkw",
    "calibrate_scrc_pac",
    "calibrate_scrc_pac_dkw",
    "calibrate_split_crc",
    "clopper_pearson_ucb",
    "dkw_epsilon",
    "dkw_epsilon_onesided",
    "hoeffding_kl_ucb",
]
