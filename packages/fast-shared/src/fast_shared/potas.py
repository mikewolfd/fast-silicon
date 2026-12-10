"""PoTAS: Post-hoc Tail Alignment of Similarity Scores (`arXiv:2611.39198`, `fs-0hyg`).

Zero-reindex post-hoc calibration for merging similarity search results across
mixed old/new embedding partitions (e.g., gradual migration from `FastBgeSmall`
to `FastEmbeddingGemma2`, `FastEmbeddingGemma2` to `FastPplx`, or MRL
`256d/512d` to full-dim `768d`).

Key design principles (clean-room implementation of Tail-Matched Calibration):
  1. **Partition-size-aware exceedance quantiles:** Evaluates both partitions on
     the exact same shared upper-tail exceedance probability grid
     ``p in [p_lo, p_hi]`` (where rank ``r`` in partition ``g`` of size ``N_g``
     corresponds to exceedance ``(r + 0.5) / N_g``), eliminating the small-shard
     inflation bias that breaks naive equal-rank calibration and standard RRF.
  2. **Exact positive-head protection + 1-pass Huber IRLS:** Starts ``p_lo`` at
     ``(skip_head_ranks + 0.5) / min(N_old, N_new)`` so ranks
     ``0 .. skip_head_ranks - 1`` receive strictly ``0.0`` interpolation weight,
     preventing true relevant hits from distorting the hard-negative tail fit.
  3. **Zero extra vector storage, zero training data, < 1 ms/query CPU:**
     Operates directly on top-M candidate score lists returned by any index.
  4. **Thread-safe streaming EMA calibration (`PoTASCalibrator`):** Smoothly
     pools unsupervised `(slope, intercept)` estimates across queries to reduce
     single-query finite-sample variance on already-aligned spaces (e.g. MRL).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import threading
from typing import Literal

import numpy as np

DedupPolicy = Literal["prefer_target", "prefer_newest", "max_score"]
VALID_DEDUP_POLICIES: frozenset[str] = frozenset({"prefer_target", "prefer_newest", "max_score"})


@dataclass(frozen=True)
class PoTASConfig:
    """Configuration for PoTAS Partition-Size-Aware Tail-Matched Calibration."""

    tail_max_frac: float = 0.10
    n_grid: int = 24
    skip_head_ranks: int = 2
    slope_bounds: tuple[float, float] = (0.25, 4.0)
    slope_ridge: float = 12.0
    robust: bool = True
    ema_decay: float = 0.85
    ema_weight: float = 0.50
    ema_warmup_queries: int = 8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tail_max_frac) and 0.0 < self.tail_max_frac <= 1.0):
            raise ValueError(f"tail_max_frac must be finite and in (0, 1], got {self.tail_max_frac}")
        if self.n_grid < 4:
            raise ValueError(f"n_grid must be >= 4, got {self.n_grid}")
        if self.skip_head_ranks < 0:
            raise ValueError(f"skip_head_ranks must be >= 0, got {self.skip_head_ranks}")
        lo, hi = self.slope_bounds
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
            raise ValueError(
                f"slope_bounds must be finite and satisfy 0 < lo <= hi, got {self.slope_bounds}"
            )
        if not (math.isfinite(self.slope_ridge) and self.slope_ridge >= 0.0):
            raise ValueError(f"slope_ridge must be finite and >= 0, got {self.slope_ridge}")
        if not (math.isfinite(self.ema_decay) and 0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be finite and in [0, 1), got {self.ema_decay}")
        if not (math.isfinite(self.ema_weight) and 0.0 <= self.ema_weight <= 1.0):
            raise ValueError(f"ema_weight must be finite and in [0, 1], got {self.ema_weight}")
        if self.ema_warmup_queries < 1:
            raise ValueError(f"ema_warmup_queries must be >= 1, got {self.ema_warmup_queries}")


@dataclass(frozen=True)
class TailCalibrationParams:
    """Fitted affine tail mapping ``s_aligned = slope * s_old + intercept``."""

    slope: float
    intercept: float
    p_lo: float
    p_hi: float
    n_old: int
    n_new: int
    effective_tail_ranks: float
    used_fallback: bool
    ema_weight_applied: float = 0.0

    def apply(self, scores: np.ndarray) -> np.ndarray:
        arr = np.asarray(scores, dtype=np.float32)
        return (np.float32(self.slope) * arr + np.float32(self.intercept)).astype(np.float32)


@dataclass(frozen=True)
class MergedTopKResult:
    """Merged top-K retrieval result across mixed embedding partitions."""

    indices: np.ndarray
    scores: np.ndarray
    source_partition: np.ndarray
    calibration: TailCalibrationParams


@dataclass(frozen=True)
class MultiMergedTopKResult:
    """Merged top-K retrieval result across ``P >= 2`` embedding partitions."""

    indices: np.ndarray
    scores: np.ndarray
    source_partition: np.ndarray
    calibrations: tuple[TailCalibrationParams, ...]
    target_partition: int


_DEFAULT_CONFIG = PoTASConfig()
_UNIT_GRID_CACHE: dict[int, np.ndarray] = {24: np.linspace(0.0, 1.0, 24, dtype=np.float64)}
_UNIT_GRID_LOCK = threading.Lock()


def _get_unit_grid(n_grid: int) -> np.ndarray:
    arr = _UNIT_GRID_CACHE.get(n_grid)
    if arr is None:
        with _UNIT_GRID_LOCK:
            arr = _UNIT_GRID_CACHE.get(n_grid)
            if arr is None:
                arr = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
                _UNIT_GRID_CACHE[n_grid] = arr
    return arr


def _strip_nonfinite_1d(scores: np.ndarray) -> np.ndarray:
    sc = np.asarray(scores, dtype=np.float64).ravel()
    if sc.size == 0:
        return sc
    if not math.isfinite(float(sc[0])) or not math.isfinite(float(sc[-1])) or not bool(np.isfinite(sc).all()):
        return sc[np.isfinite(sc)]
    return sc


def _sanitize_sorted_candidates(
    indices: np.ndarray,
    scores: np.ndarray,
    *,
    assume_sorted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(indices, dtype=np.int64).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    if idx.shape[0] != sc.shape[0]:
        raise ValueError(f"indices length ({idx.shape[0]}) != scores length ({sc.shape[0]})")
    if sc.size == 0:
        return idx, sc
    if not math.isfinite(float(sc[0])) or not math.isfinite(float(sc[-1])) or not bool(np.isfinite(sc).all()):
        finite = np.isfinite(sc)
        idx = idx[finite]
        sc = sc[finite]
        if sc.size == 0:
            return idx, sc
    if not assume_sorted:
        order = np.argsort(-sc, kind="mergesort")
        idx = idx[order]
        sc = sc[order]
    return idx, sc


def _interp_tail_quantiles(sorted_desc: np.ndarray, n_part: int, p_grid: np.ndarray) -> np.ndarray:
    """Interpolate upper-tail score quantile ``Q(1 - p)`` from descending top-M scores."""
    m = int(sorted_desc.size)
    pos = np.clip(p_grid * float(n_part) - 0.5, 0.0, float(m - 1))
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, m - 1)
    frac = pos - lo
    return (1.0 - frac) * sorted_desc[lo] + frac * sorted_desc[hi]


def _safe_mean(x: np.ndarray) -> float:
    if x.size > 0 and (abs(float(x[0])) > 1e140 or abs(float(x[-1])) > 1e140):
        scale = float(np.max(np.abs(x)))
        if not math.isfinite(scale) or scale == 0.0:
            return 0.0
        return float(np.mean(x / scale)) * scale
    m = float(x.mean())
    if math.isfinite(m):
        return m
    scale = float(np.max(np.abs(x)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    return float(np.mean(x / scale)) * scale


def _safe_intercept(mu_n: float, slope: float, mu_o: float) -> tuple[float, bool]:
    """Compute ``mu_n - slope * mu_o`` avoiding spurious overflow on large finite values."""
    prod = slope * mu_o
    if math.isfinite(prod):
        b = mu_n - prod
        if math.isfinite(b):
            return b, True
    half_b = 0.5 * mu_n - slope * (0.5 * mu_o)
    if math.isfinite(half_b):
        b = 2.0 * half_b
        if math.isfinite(b):
            return b, True
    return 0.0, False


def fit_potas_tail_calibration(
    old_scores_desc: np.ndarray,
    n_old: int,
    new_scores_desc: np.ndarray,
    n_new: int,
    *,
    config: PoTASConfig | None = None,
    prior_slope: float | None = None,
    prior_intercept: float | None = None,
    prior_weight: float = 0.0,
) -> TailCalibrationParams:
    """Fit partition-size-aware PoTAS affine tail calibration mapping old -> new scores.

    Parameters
    ----------
    old_scores_desc:
        Descending top-M scores from the old embedding partition (non-finite values are stripped).
    n_old:
        Total number of documents indexed in the old embedding partition.
    new_scores_desc:
        Descending top-M scores from the new (target) embedding partition (non-finite values are stripped).
    n_new:
        Total number of documents indexed in the new embedding partition.
    config:
        Optional :class:`PoTASConfig`.
    prior_slope, prior_intercept, prior_weight:
        Optional cross-query EMA prior blended at ``prior_weight in [0, 1]``.
    """
    cfg = config if config is not None else _DEFAULT_CONFIG
    s_old = _strip_nonfinite_1d(old_scores_desc)
    s_new = _strip_nonfinite_1d(new_scores_desc)
    m_old = int(s_old.size)
    m_new = int(s_new.size)
    n_o = int(n_old)
    n_n = int(n_new)
    slope_lo, slope_hi = cfg.slope_bounds
    a_prior = float(prior_slope) if prior_slope is not None and math.isfinite(prior_slope) else 1.0
    a_prior = max(slope_lo, min(slope_hi, a_prior))
    b_prior = float(prior_intercept) if prior_intercept is not None and math.isfinite(prior_intercept) else 0.0
    has_valid_prior = (
        prior_slope is not None
        and prior_intercept is not None
        and math.isfinite(prior_slope)
        and math.isfinite(prior_intercept)
    )
    w_prior_clamped = (
        max(0.0, min(1.0, float(prior_weight)))
        if (has_valid_prior and math.isfinite(prior_weight) and prior_weight > 0.0)
        else 0.0
    )

    if m_old == 0 or m_new == 0 or n_o <= 0 or n_n <= 0:
        return TailCalibrationParams(
            slope=a_prior,
            intercept=b_prior,
            p_lo=0.0,
            p_hi=0.0,
            n_old=max(0, n_o),
            n_new=max(0, n_n),
            effective_tail_ranks=0.0,
            used_fallback=True,
            ema_weight_applied=w_prior_clamped,
        )

    # Ensure partition totals are at least as large as observed top-M candidate counts
    n_o_eff = max(n_o, m_old)
    n_n_eff = max(n_n, m_new)
    n_min = min(n_o_eff, n_n_eff)

    # Half-rank-aligned upper coverage matches rank r <-> (r + 0.5) / N, so p_grid never
    # exceeds the last observed candidate (m - 1) and never suffers boundary-clamp slope bias.
    p_cov_old = max(0.5, float(m_old) - 0.5) / float(n_o_eff)
    p_cov_new = max(0.5, float(m_new) - 0.5) / float(n_n_eff)
    p_cov = min(p_cov_old, p_cov_new)
    p_hi = min(cfg.tail_max_frac, p_cov)
    # Expand only as far as needed to secure ~4 distinct tail ranks in the smaller partition
    # without leaping all the way to p_cov (full score bulk).
    min_usable_hi = min(p_cov, max((float(cfg.skip_head_ranks) + 4.5) / float(n_min), 0.01))
    if p_hi < min_usable_hi:
        p_hi = min_usable_hi

    # Exact half-rank-aligned lower exceedance bound: rank r has exceedance (r + 0.5) / N,
    # so p_lo = (skip_head_ranks + 0.5) / n_min assigns strictly 0.0 weight to ranks < skip_head_ranks.
    p_lo = (float(cfg.skip_head_ranks) + 0.5) / float(n_min)
    head_protected = cfg.skip_head_ranks > 0
    if p_lo >= p_hi * 0.85:
        p_lo = 0.5 / float(n_min)
        head_protected = False
    if head_protected:
        # Guard against 1-ULP IEEE-754 rounding of (skip_head_ranks + 0.5) / n_min * n_min - 0.5
        # dipping below skip_head_ranks on non-dyadic n_min (e.g. 19, 77, 186).
        min_rank = float(cfg.skip_head_ranks)
        while p_lo * float(n_min) - 0.5 < min_rank:
            p_lo = math.nextafter(p_lo, math.inf)

    used_fallback = False
    eff_ranks = max(0.0, (p_hi - p_lo) * float(n_min))

    if p_lo >= p_hi or m_old < 2 or m_new < 2:
        used_fallback = True
        p_ref = max(0.5 / float(n_min), min(p_hi, 1.0))
        q_o = float(_interp_tail_quantiles(s_old, n_o_eff, np.array([p_ref], dtype=np.float64))[0])
        q_n = float(_interp_tail_quantiles(s_new, n_n_eff, np.array([p_ref], dtype=np.float64))[0])
        a_fit = a_prior
        b_fit, b_ok = _safe_intercept(q_n, a_fit, q_o)
        if not b_ok:
            b_fit = b_prior
    else:
        log_lo = math.log(p_lo)
        log_hi = math.log(p_hi)
        p_grid = np.exp(log_lo + (log_hi - log_lo) * _get_unit_grid(cfg.n_grid))
        p_grid = np.clip(p_grid, p_lo, p_hi)
        p_grid[0] = p_lo
        p_grid[-1] = p_hi
        q_old = _interp_tail_quantiles(s_old, n_o_eff, p_grid)
        q_new = _interp_tail_quantiles(s_new, n_n_eff, p_grid)

        mo = _safe_mean(q_old)
        mn = _safe_mean(q_new)
        xo = q_old - mo
        yn = q_new - mn
        den = float(np.dot(xo, xo))
        den_n = float(np.dot(yn, yn))
        xy = float(np.dot(xo, yn))
        if (
            not (
                math.isfinite(mo)
                and math.isfinite(mn)
                and math.isfinite(den)
                and math.isfinite(den_n)
                and math.isfinite(xy)
            )
            or den < 1e-12
            or den_n < 1e-12
        ):
            used_fallback = True
            a_fit = a_prior
            b_fit, b_ok = _safe_intercept(mn, a_fit, mo)
            if not b_ok:
                b_fit = b_prior
        elif cfg.robust:
            a0_raw = xy / den
            a0 = max(slope_lo, min(slope_hi, a0_raw)) if math.isfinite(a0_raw) else a_prior
            b0, b0_ok = _safe_intercept(mn, a0, mo)
            if not (math.isfinite(a0_raw) and b0_ok):
                used_fallback = True
                a_fit = a_prior
                b_fit, b_ok = _safe_intercept(mn, a_fit, mo)
                if not b_ok:
                    b_fit = b_prior
            else:
                # 1-pass Huber weighting resists any positive-tail outlier inside [p_lo, p_hi]
                res = np.abs(q_new - (a0 * q_old + b0))
                res_max = float(np.max(res))
                mad = (
                    float(np.partition(res, cfg.n_grid // 2)[cfg.n_grid // 2]) + 1e-6
                    if math.isfinite(res_max)
                    else math.nan
                )
                delta = 2.0 * mad
                w = np.minimum(1.0, delta / np.maximum(res, 1e-12)) if math.isfinite(delta) else np.zeros_like(res)
                sw = float(w.sum())
                if math.isfinite(mad) and math.isfinite(sw) and sw > 0.0:
                    mu_o = float(np.dot(w, q_old) / sw)
                    mu_n = float(np.dot(w, q_new) / sw)
                else:
                    mu_o = math.nan
                    mu_n = math.nan
                if math.isfinite(mu_o) and math.isfinite(mu_n):
                    dx = q_old - mu_o
                    dy = q_new - mu_n
                    wden = float(np.dot(w * dx, dx))
                    wden_n = float(np.dot(w * dy, dy))
                    wxy = float(np.dot(w * dx, dy))
                else:
                    wden = wden_n = wxy = math.nan

                if (
                    math.isfinite(wden)
                    and math.isfinite(wden_n)
                    and math.isfinite(wxy)
                    and wden > 1e-12
                    and wden_n > 1e-12
                ):
                    a_ols = wxy / wden
                    shrink = eff_ranks / (eff_ranks + cfg.slope_ridge) if cfg.slope_ridge > 0.0 else 1.0
                    a_cand = shrink * a_ols + (1.0 - shrink) * a_prior
                    if math.isfinite(a_cand):
                        a_fit = max(slope_lo, min(slope_hi, a_cand))
                        b_fit, b_ok = _safe_intercept(mu_n, a_fit, mu_o)
                        if not b_ok:
                            used_fallback = True
                            a_fit = a_prior
                            b_fit, b_ok2 = _safe_intercept(mn, a_fit, mo)
                            if not b_ok2:
                                b_fit = b_prior
                    else:
                        used_fallback = True
                        a_fit = a_prior
                        b_fit, b_ok = _safe_intercept(mu_n, a_fit, mu_o)
                        if not b_ok:
                            b_fit = b_prior
                else:
                    used_fallback = True
                    a_fit = a_prior
                    ref_n = mu_n if math.isfinite(mu_n) else mn
                    ref_o = mu_o if math.isfinite(mu_o) else mo
                    b_fit, b_ok = _safe_intercept(ref_n, a_fit, ref_o)
                    if not b_ok:
                        b_fit = b_prior
        else:
            sd_o = float(np.std(q_old))
            sd_n = float(np.std(q_new))
            if not (math.isfinite(sd_o) and math.isfinite(sd_n)) or sd_o < 1e-9 or sd_n < 1e-9:
                used_fallback = True
                a_fit = a_prior
            else:
                a_raw = sd_n / sd_o
                shrink = eff_ranks / (eff_ranks + cfg.slope_ridge) if cfg.slope_ridge > 0.0 else 1.0
                a_cand = shrink * a_raw + (1.0 - shrink) * a_prior
                if math.isfinite(a_cand):
                    a_fit = max(slope_lo, min(slope_hi, a_cand))
                else:
                    used_fallback = True
                    a_fit = a_prior
            b_fit, b_ok = _safe_intercept(mn, a_fit, mo)
            if not b_ok:
                used_fallback = True
                a_fit = a_prior
                b_fit = b_prior

    w_eff = w_prior_clamped
    if w_eff > 0.0:
        a_out = (1.0 - w_eff) * a_fit + w_eff * a_prior
        b_out = (1.0 - w_eff) * b_fit + w_eff * b_prior
        if not (math.isfinite(a_out) and math.isfinite(b_out)):
            a_out = a_prior
            b_out = b_prior
            used_fallback = True
    else:
        a_out = a_fit
        b_out = b_fit

    return TailCalibrationParams(
        slope=float(a_out),
        intercept=float(b_out),
        p_lo=float(p_lo),
        p_hi=float(p_hi),
        n_old=n_o_eff,
        n_new=n_n_eff,
        effective_tail_ranks=float(eff_ranks),
        used_fallback=used_fallback,
        ema_weight_applied=w_eff,
    )


def _merge_calibrated_lists(
    part_ids: list[np.ndarray],
    part_scores: list[np.ndarray],
    part_tags: list[int],
    *,
    top_k: int,
    target_tag: int,
    dedup_policy: DedupPolicy = "prefer_target",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dedup_policy not in VALID_DEDUP_POLICIES:
        raise ValueError(
            f"Unsupported dedup_policy={dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
        )
    if top_k <= 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    # Full-candidate deduplication without pre-cutting so heavy cross-shard overlap or
    # within-shard duplicate doc IDs never drop true top-K results or under-fill top_k.
    tgt_i = int(target_tag)
    dedup: dict[int, tuple[float, int]] = {}
    for ids, sc, tag in zip(part_ids, part_scores, part_tags):
        if ids.size == 0:
            continue
        id_list = ids.tolist()
        sc_list = sc.tolist()
        tag_i = int(tag)
        if dedup_policy == "prefer_target":
            prio_cur = (1 if tag_i == tgt_i else 0, tag_i)
            for did_i, sc_f in zip(id_list, sc_list):
                prev = dedup.get(did_i)
                if prev is None:
                    dedup[did_i] = (sc_f, tag_i)
                elif prev[1] == tag_i:
                    if sc_f > prev[0]:
                        dedup[did_i] = (sc_f, tag_i)
                else:
                    prio_prev = (1 if prev[1] == tgt_i else 0, prev[1])
                    if prio_cur > prio_prev:
                        dedup[did_i] = (sc_f, tag_i)
        elif dedup_policy == "prefer_newest":
            for did_i, sc_f in zip(id_list, sc_list):
                prev = dedup.get(did_i)
                if prev is None:
                    dedup[did_i] = (sc_f, tag_i)
                elif prev[1] == tag_i:
                    if sc_f > prev[0]:
                        dedup[did_i] = (sc_f, tag_i)
                elif tag_i > prev[1]:
                    dedup[did_i] = (sc_f, tag_i)
        else:  # "max_score"
            prio_cur = (1 if tag_i == tgt_i else 0, tag_i)
            for did_i, sc_f in zip(id_list, sc_list):
                prev = dedup.get(did_i)
                if prev is None:
                    dedup[did_i] = (sc_f, tag_i)
                elif sc_f > prev[0]:
                    dedup[did_i] = (sc_f, tag_i)
                elif sc_f == prev[0]:
                    prio_prev = (1 if prev[1] == tgt_i else 0, prev[1])
                    if prio_cur > prio_prev:
                        dedup[did_i] = (sc_f, tag_i)

    if not dedup:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    items = sorted(dedup.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
    out_ids = np.array([it[0] for it in items], dtype=np.int64)
    out_sc = np.array([it[1][0] for it in items], dtype=np.float32)
    out_tags = np.array([it[1][1] for it in items], dtype=np.int32)
    return out_ids, out_sc, out_tags


def potas_align_and_merge(
    old_indices: np.ndarray,
    old_scores: np.ndarray,
    n_old: int,
    new_indices: np.ndarray,
    new_scores: np.ndarray,
    n_new: int,
    *,
    top_k: int = 10,
    config: PoTASConfig | None = None,
    assume_sorted: bool = True,
    dedup_policy: DedupPolicy = "prefer_target",
) -> MergedTopKResult:
    """Align old-partition scores onto new-partition tail scale and return merged top-K."""
    if dedup_policy not in VALID_DEDUP_POLICIES:
        raise ValueError(
            f"Unsupported dedup_policy={dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
        )
    k_i = int(top_k)
    oi, os_clean = _sanitize_sorted_candidates(old_indices, old_scores, assume_sorted=assume_sorted)
    ni, ns_clean = _sanitize_sorted_candidates(new_indices, new_scores, assume_sorted=assume_sorted)

    cal = fit_potas_tail_calibration(os_clean, n_old, ns_clean, n_new, config=config)
    os_aligned = cal.apply(os_clean)
    ns_f32 = ns_clean.astype(np.float32, copy=False)

    out_ids, out_sc, out_src = _merge_calibrated_lists(
        [oi, ni],
        [os_aligned, ns_f32],
        [0, 1],
        top_k=k_i,
        target_tag=1,
        dedup_policy=dedup_policy,
    )
    return MergedTopKResult(
        indices=out_ids,
        scores=out_sc,
        source_partition=out_src,
        calibration=cal,
    )


def potas_align_and_merge_multi(
    partitions: Sequence[tuple[np.ndarray, np.ndarray, int]],
    *,
    top_k: int = 10,
    target_partition: int = -1,
    config: PoTASConfig | None = None,
    assume_sorted: bool = True,
    dedup_policy: DedupPolicy = "prefer_target",
) -> MultiMergedTopKResult:
    """Align ``P >= 2`` mixed-generation embedding partitions onto ``target_partition`` and merge.

    Each element of ``partitions`` is ``(doc_indices, scores, partition_total_docs)``.
    By default ``target_partition = -1`` selects the newest (last) partition as the target scale,
    and ``dedup_policy = "prefer_target"`` prefers ``target_partition`` on cross-shard duplicates.
    """
    if dedup_policy not in VALID_DEDUP_POLICIES:
        raise ValueError(
            f"Unsupported dedup_policy={dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
        )
    k_i = int(top_k)
    n_parts = len(partitions)
    if n_parts == 0:
        return MultiMergedTopKResult(
            indices=np.empty((0,), dtype=np.int64),
            scores=np.empty((0,), dtype=np.float32),
            source_partition=np.empty((0,), dtype=np.int32),
            calibrations=(),
            target_partition=0,
        )
    tgt = target_partition if target_partition >= 0 else n_parts + target_partition
    if not (0 <= tgt < n_parts):
        raise ValueError(f"target_partition={target_partition} out of range for {n_parts} partitions")

    cleaned: list[tuple[np.ndarray, np.ndarray, int]] = []
    for idx_arr, sc_arr, n_tot in partitions:
        ci, cs = _sanitize_sorted_candidates(idx_arr, sc_arr, assume_sorted=assume_sorted)
        cleaned.append((ci, cs, int(n_tot)))

    _, tgt_sc, tgt_n = cleaned[tgt]
    aligned_ids: list[np.ndarray] = []
    aligned_scores: list[np.ndarray] = []
    tags: list[int] = []
    cals: list[TailCalibrationParams] = []

    for pid, (ci, cs, n_tot) in enumerate(cleaned):
        if pid == tgt:
            cal = TailCalibrationParams(
                slope=1.0,
                intercept=0.0,
                p_lo=0.0,
                p_hi=0.0,
                n_old=max(0, n_tot),
                n_new=max(0, tgt_n),
                effective_tail_ranks=0.0,
                used_fallback=False,
            )
            aligned_scores.append(cs.astype(np.float32, copy=False))
        else:
            cal = fit_potas_tail_calibration(cs, n_tot, tgt_sc, tgt_n, config=config)
            aligned_scores.append(cal.apply(cs))
        aligned_ids.append(ci)
        tags.append(pid)
        cals.append(cal)

    out_ids, out_sc, out_src = _merge_calibrated_lists(
        aligned_ids,
        aligned_scores,
        tags,
        top_k=k_i,
        target_tag=tgt,
        dedup_policy=dedup_policy,
    )
    return MultiMergedTopKResult(
        indices=out_ids,
        scores=out_sc,
        source_partition=out_src,
        calibrations=tuple(cals),
        target_partition=tgt,
    )


class PoTASCalibrator:
    """Thread-safe stateful streaming PoTAS calibrator pooling cross-query EMA `(slope, intercept)`.

    Zero labels, zero reference corpus, zero extra vector storage. On query #1
    it behaves identically to stateless :func:`potas_align_and_merge`, then
    smoothly ramps in cross-query EMA regularization over ``ema_warmup_queries``
    to suppress single-query finite-sample variance (especially valuable when
    old and new spaces are close, such as MRL ``512d -> 768d``).
    """

    def __init__(self, config: PoTASConfig | None = None) -> None:
        self.config = config if config is not None else _DEFAULT_CONFIG
        self._lock = threading.Lock()
        self._slope_ema: float | None = None
        self._intercept_ema: float | None = None
        self._queries_seen: int = 0

    @property
    def slope_ema(self) -> float | None:
        with self._lock:
            return self._slope_ema

    @property
    def intercept_ema(self) -> float | None:
        with self._lock:
            return self._intercept_ema

    @property
    def queries_seen(self) -> int:
        with self._lock:
            return self._queries_seen

    def reset(self) -> None:
        with self._lock:
            self._slope_ema = None
            self._intercept_ema = None
            self._queries_seen = 0

    def align_and_merge(
        self,
        old_indices: np.ndarray,
        old_scores: np.ndarray,
        n_old: int,
        new_indices: np.ndarray,
        new_scores: np.ndarray,
        n_new: int,
        *,
        top_k: int = 10,
        assume_sorted: bool = True,
        update_state: bool = True,
        dedup_policy: DedupPolicy = "prefer_target",
    ) -> MergedTopKResult:
        """Calibrate old scores using current query tail + running EMA prior, then merge top-K."""
        # Validate arguments before reading or mutating EMA state so failed calls leave state untouched.
        if dedup_policy not in VALID_DEDUP_POLICIES:
            raise ValueError(
                f"Unsupported dedup_policy={dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
            )
        k_i = int(top_k)
        oi, os_clean = _sanitize_sorted_candidates(old_indices, old_scores, assume_sorted=assume_sorted)
        ni, ns_clean = _sanitize_sorted_candidates(new_indices, new_scores, assume_sorted=assume_sorted)

        with self._lock:
            snap_slope = self._slope_ema
            snap_intercept = self._intercept_ema
            snap_seen = self._queries_seen

        # Compute per-query fit; pass snap_intercept so empty-shard fallback preserves EMA intercept cleanly.
        raw_cal = fit_potas_tail_calibration(
            os_clean,
            n_old,
            ns_clean,
            n_new,
            config=self.config,
            prior_slope=snap_slope,
            prior_intercept=snap_intercept,
            prior_weight=0.0,
        )

        # Blend with running EMA prior when available
        if snap_slope is not None and snap_intercept is not None and self.config.ema_weight > 0.0:
            w_eff = self.config.ema_weight * min(1.0, float(snap_seen) / float(self.config.ema_warmup_queries))
            a_use = (1.0 - w_eff) * raw_cal.slope + w_eff * snap_slope
            b_use = (1.0 - w_eff) * raw_cal.intercept + w_eff * snap_intercept
            if not (math.isfinite(a_use) and math.isfinite(b_use)):
                a_use = snap_slope
                b_use = snap_intercept
            cal = TailCalibrationParams(
                slope=float(a_use),
                intercept=float(b_use),
                p_lo=raw_cal.p_lo,
                p_hi=raw_cal.p_hi,
                n_old=raw_cal.n_old,
                n_new=raw_cal.n_new,
                effective_tail_ranks=raw_cal.effective_tail_ranks,
                used_fallback=raw_cal.used_fallback,
                ema_weight_applied=float(w_eff),
            )
        else:
            cal = raw_cal

        if (
            update_state
            and not raw_cal.used_fallback
            and os_clean.size > 0
            and ns_clean.size > 0
            and math.isfinite(raw_cal.slope)
            and math.isfinite(raw_cal.intercept)
        ):
            with self._lock:
                if self._slope_ema is None or self._intercept_ema is None:
                    self._slope_ema = raw_cal.slope
                    self._intercept_ema = raw_cal.intercept
                else:
                    d = self.config.ema_decay
                    self._slope_ema = d * self._slope_ema + (1.0 - d) * raw_cal.slope
                    self._intercept_ema = d * self._intercept_ema + (1.0 - d) * raw_cal.intercept
                self._queries_seen += 1

        os_aligned = cal.apply(os_clean)
        ns_f32 = ns_clean.astype(np.float32, copy=False)
        out_ids, out_sc, out_src = _merge_calibrated_lists(
            [oi, ni],
            [os_aligned, ns_f32],
            [0, 1],
            top_k=k_i,
            target_tag=1,
            dedup_policy=dedup_policy,
        )
        return MergedTopKResult(
            indices=out_ids,
            scores=out_sc,
            source_partition=out_src,
            calibration=cal,
        )
