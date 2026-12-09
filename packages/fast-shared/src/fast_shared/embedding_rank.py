"""Zero-label embedding parity, cross-dim / codec drift gate & spectral rank diagnostic.

Pure-NumPy (`FP64`), zero-MLX, zero-SciPy implementation promoted from `fs-79mn` Part B:

  1. **`embedding_rank` (`arXiv:2612.02850` Eq. 3-4, Nemotron 3.5):**
     Zero-label, tie-aware Spearman rank correlation of all `C(n, 2)` pairwise cosine
     similarities between reference and candidate embeddings (or between two `[N, N]` /
     `[Q, D]` compressed similarity matrices when `input_is_similarity=True`, e.g.,
     `.vpack v3` codecs `gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`). Invariant to orthogonal
     rotations, positive global scaling, and dimension changes (e.g., MRL truncation).
  2. **Paired Cosine Fidelity (`compute_paired_cosine_stats`):**
     Per-vector cosine summary matching `evaluate_multi_batch_calibration_gate` semantics,
     returning `defined=False` (`min_cosine=None`) cleanly on cross-dim comparisons unless
     `allow_zero_pad_for_mrl=True`.
  3. **Combined Drift Gate (`evaluate_embedding_drift`):**
     Additive companion alongside `min_cosine` for quantized, MRL-truncated, rotated, or
     compressed embedding indexes, with optional single-matrix spectral effective-rank
     collapse gating (`max_spectral_rank_drop_pct`).
  4. **Spectral Effective Rank Companion (`compute_spectral_effective_rank`):**
     Single-matrix Gram-eigenvalue spectral effective rank (`exp(H(lambda / sum(lambda)))`)
     in `O(min(N, D)^2)` `FP64` for dimensional / anisotropic collapse telemetry.

Prior-Art Guardrail (`arXiv:2610.09227`, *Quantize by Drift*):
  Do NOT use `embedding_rank` drift to drive mixed-bit encoder weight PTQ (proven
  `-0.85..-1.01` pts worse than uniform quantization at main budgets across 3/3 held-out
  embedders). Use strictly as a zero-label parity and index-drift health diagnostic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

DEFAULT_MIN_EMBEDDING_RANK: float = 0.97
DEFAULT_MIN_COSINE_THRESHOLD: float = 0.90
_DEFAULT_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Frozen Report Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingRankReport:
    """Result of `arXiv:2612.02850` Eq. 3-4 pairwise-similarity rank correlation."""

    embedding_rank: float
    pairwise_pearson: float
    pairwise_cos_mae: float
    pairwise_cos_max_abs_diff: float
    num_samples: int
    num_pairs: int
    ref_dim: int | None
    cand_dim: int | None
    input_is_similarity: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "embedding_rank": self.embedding_rank,
            "pairwise_pearson": self.pairwise_pearson,
            "pairwise_cos_mae": self.pairwise_cos_mae,
            "pairwise_cos_max_abs_diff": self.pairwise_cos_max_abs_diff,
            "num_samples": self.num_samples,
            "num_pairs": self.num_pairs,
            "ref_dim": self.ref_dim,
            "cand_dim": self.cand_dim,
            "input_is_similarity": self.input_is_similarity,
        }


@dataclass(frozen=True)
class PairedCosineReport:
    """Paired per-vector cosine fidelity matching `evaluate_multi_batch_calibration_gate`."""

    defined: bool
    min_cosine: float | None
    p05_cosine: float | None
    mean_cosine: float | None
    cosine_std: float | None
    num_samples: int
    ref_dim: int
    cand_dim: int
    zero_padded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "defined": self.defined,
            "min_cosine": self.min_cosine,
            "p05_cosine": self.p05_cosine,
            "mean_cosine": self.mean_cosine,
            "cosine_std": self.cosine_std,
            "num_samples": self.num_samples,
            "ref_dim": self.ref_dim,
            "cand_dim": self.cand_dim,
            "zero_padded": self.zero_padded,
        }


@dataclass(frozen=True)
class SpectralRankReport:
    """Single-matrix Gram-eigenvalue spectral effective rank (dimensional-collapse telemetry)."""

    effective_rank: float
    normalized_rank: float
    spectral_entropy: float
    top1_variance_share: float
    num_samples: int
    dim: int
    centered: bool = True
    l2_normalized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_rank": self.effective_rank,
            "normalized_rank": self.normalized_rank,
            "spectral_entropy": self.spectral_entropy,
            "top1_variance_share": self.top1_variance_share,
            "num_samples": self.num_samples,
            "dim": self.dim,
            "centered": self.centered,
            "l2_normalized": self.l2_normalized,
        }


@dataclass(frozen=True)
class EmbeddingDriftGateReport:
    """Combined zero-label embedding parity & drift health gate report."""

    embedding_rank: float
    pairwise_pearson: float
    pairwise_cos_mae: float
    pairwise_cos_max_abs_diff: float
    num_samples: int
    num_pairs: int
    ref_dim: int | None
    cand_dim: int | None
    same_dim: bool
    input_is_similarity: bool
    min_cosine: float | None
    p05_cosine: float | None
    mean_cosine: float | None
    cosine_std: float | None
    ref_spectral_rank: SpectralRankReport | None
    cand_spectral_rank: SpectralRankReport | None
    spectral_rank_ratio: float | None
    spectral_rank_drop_pct: float | None
    passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "embedding_rank": self.embedding_rank,
            "pairwise_pearson": self.pairwise_pearson,
            "pairwise_cos_mae": self.pairwise_cos_mae,
            "pairwise_cos_max_abs_diff": self.pairwise_cos_max_abs_diff,
            "num_samples": self.num_samples,
            "num_pairs": self.num_pairs,
            "ref_dim": self.ref_dim,
            "cand_dim": self.cand_dim,
            "same_dim": self.same_dim,
            "input_is_similarity": self.input_is_similarity,
            "min_cosine": self.min_cosine,
            "p05_cosine": self.p05_cosine,
            "mean_cosine": self.mean_cosine,
            "cosine_std": self.cosine_std,
            "ref_spectral_rank": (
                self.ref_spectral_rank.to_dict() if self.ref_spectral_rank is not None else None
            ),
            "cand_spectral_rank": (
                self.cand_spectral_rank.to_dict() if self.cand_spectral_rank is not None else None
            ),
            "spectral_rank_ratio": self.spectral_rank_ratio,
            "spectral_rank_drop_pct": self.spectral_rank_drop_pct,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# Validation & Pure-NumPy Correlation Primitives
# ---------------------------------------------------------------------------


def _validate_eps(eps: float) -> float:
    if isinstance(eps, (bool, np.bool_)):
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")
    val = float(eps)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")
    return val


def _validate_unit_threshold(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite float in [-1.0, 1.0], got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < -1.0 or val > 1.0:
        raise ValueError(f"{name} must be a finite float in [-1.0, 1.0], got {value!r}")
    return val


def _as_2d_finite_f64(arr: Any, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be a real numeric 2D array, got dtype={raw.dtype}")
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D array for {name}, got shape {raw.shape}")
    out = np.ascontiguousarray(raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")
    return out


_F64_TINY: float = float(np.finfo(np.float64).tiny)


def _l2_normalize_rows_strict_f64(arr: np.ndarray, name: str, eps: float) -> np.ndarray:
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs <= _F64_TINY:
        raise ValueError(
            f"{name} contains {arr.shape[0]} zero-norm row(s); cosine similarity is undefined"
        )
    # Prescale by max_abs before squaring to prevent overflow/underflow across extreme global scales.
    scaled = arr / max_abs
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    zero_count = int(np.sum(norms <= eps))
    if zero_count > 0:
        raise ValueError(
            f"{name} contains {zero_count} zero-norm row(s) (relative norm <= {eps:g}); "
            "cosine similarity is undefined"
        )
    return np.ascontiguousarray(scaled / norms, dtype=np.float64)


def _average_ranks_f64(x: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks (midranks for ties) in vectorized pure NumPy."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if n == 1:
        return np.ones((1,), dtype=np.float64)

    # Introsort (NumPy's default quicksort) is O(n log n) worst-case and produces bit-identical
    # midranks to mergesort because every tied index within [st, ed) receives the exact same value.
    order = np.argsort(arr, kind="quicksort")
    sorted_vals = arr[order]
    diff = sorted_vals[1:] != sorted_vals[:-1]
    if bool(np.all(diff)):
        ranks_sorted = np.arange(1, n + 1, dtype=np.float64)
    else:
        is_start = np.empty(n, dtype=bool)
        is_start[0] = True
        is_start[1:] = diff
        run_id = np.cumsum(is_start) - 1
        starts = np.flatnonzero(is_start)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n
        run_midranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
        ranks_sorted = run_midranks[run_id]

    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def spearman_rank_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Exact tie-aware Spearman rank correlation in pure NumPy (returns NaN if constant or <2 pairs)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError(f"Mismatched lengths for Spearman correlation: {xa.size} vs {ya.size}")
    if xa.size < 2:
        return float("nan")
    mask = np.isfinite(xa) & np.isfinite(ya)
    if not bool(np.all(mask)):
        xa = xa[mask]
        ya = ya[mask]
        if xa.size < 2:
            return float("nan")
    rx = _average_ranks_f64(xa)
    ry = _average_ranks_f64(ya)
    rx -= float(np.mean(rx))
    ry -= float(np.mean(ry))
    nx = float(np.linalg.norm(rx))
    ny = float(np.linalg.norm(ry))
    if nx <= 1e-15 or ny <= 1e-15:
        return float("nan")
    return float(np.clip(np.dot(rx, ry) / (nx * ny), -1.0, 1.0))


def pearson_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Exact Pearson linear correlation in pure NumPy (returns NaN if constant or <2 pairs)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError(f"Mismatched lengths for Pearson correlation: {xa.size} vs {ya.size}")
    if xa.size < 2:
        return float("nan")
    mask = np.isfinite(xa) & np.isfinite(ya)
    if not bool(np.all(mask)):
        xa = xa[mask]
        ya = ya[mask]
        if xa.size < 2:
            return float("nan")
    xc = xa - float(np.mean(xa))
    yc = ya - float(np.mean(ya))
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx <= 1e-15 or ny <= 1e-15:
        return float("nan")
    return float(np.clip(np.dot(xc, yc) / (nx * ny), -1.0, 1.0))


# ---------------------------------------------------------------------------
# 1. `embedding_rank` Zero-Label Parity Diagnostic (arXiv:2612.02850 Eq. 3-4)
# ---------------------------------------------------------------------------


def _compute_embedding_rank_from_f64(
    a: np.ndarray,
    b: np.ndarray,
    *,
    input_is_similarity: bool,
    eps: float,
    a_unit: np.ndarray | None = None,
    b_unit: np.ndarray | None = None,
) -> tuple[EmbeddingRankReport, np.ndarray | None, np.ndarray | None]:
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Sample count mismatch: ref has {a.shape[0]} rows, cand has {b.shape[0]} rows")

    n = int(a.shape[0])
    if input_is_similarity:
        if a.shape != b.shape:
            raise ValueError(f"Similarity matrix shape mismatch: {a.shape} vs {b.shape}")
        if a.shape[0] == 0 or a.shape[1] == 0:
            raise ValueError(f"Similarity matrices must be non-empty, got shape {a.shape}")
        if a.shape[0] == a.shape[1]:
            if n < 3:
                raise ValueError(
                    f"Need at least 3 samples for square C(n, 2) pairwise rank correlation, got {n}"
                )
            tri = np.triu_indices(n, k=1)
            u_ref = a[tri]
            u_cand = b[tri]
        else:
            if a.size < 2:
                raise ValueError(
                    f"Need at least 2 similarity entries for rectangular rank correlation, got shape {a.shape}"
                )
            u_ref = a.reshape(-1)
            u_cand = b.reshape(-1)
        ref_dim: int | None = None
        cand_dim: int | None = None
        a_u: np.ndarray | None = None
        b_u: np.ndarray | None = None
    else:
        if n < 3:
            raise ValueError(
                f"Need at least 3 samples for pairwise C(n, 2) rank correlation, got {n}"
            )
        if a.shape[1] < 1 or b.shape[1] < 1:
            raise ValueError(
                f"Embedding matrices must have dim >= 1, got ref={a.shape} and cand={b.shape}"
            )
        a_u = _l2_normalize_rows_strict_f64(a, "ref", eps) if a_unit is None else a_unit
        b_u = _l2_normalize_rows_strict_f64(b, "cand", eps) if b_unit is None else b_unit
        sim_ref = a_u @ a_u.T
        sim_cand = b_u @ b_u.T
        tri = np.triu_indices(n, k=1)
        u_ref = sim_ref[tri]
        u_cand = sim_cand[tri]
        ref_dim = int(a.shape[1])
        cand_dim = int(b.shape[1])

    rho = spearman_rank_corr(u_ref, u_cand)
    r_lin = pearson_corr(u_ref, u_cand)
    diffs = np.abs(u_ref - u_cand)
    mae = float(np.mean(diffs))
    max_abs = float(np.max(diffs))
    report = EmbeddingRankReport(
        embedding_rank=float(rho),
        pairwise_pearson=float(r_lin),
        pairwise_cos_mae=mae,
        pairwise_cos_max_abs_diff=max_abs,
        num_samples=n,
        num_pairs=int(u_ref.size),
        ref_dim=ref_dim,
        cand_dim=cand_dim,
        input_is_similarity=bool(input_is_similarity),
    )
    return report, a_u, b_u


def _paired_cosine_from_unit_f64(
    a_u: np.ndarray,
    b_u: np.ndarray,
    *,
    allow_zero_pad_for_mrl: bool,
) -> PairedCosineReport:
    n = int(a_u.shape[0])
    ref_dim = int(a_u.shape[1])
    cand_dim = int(b_u.shape[1])
    zero_padded = False
    a_cmp = a_u
    b_cmp = b_u
    if ref_dim != cand_dim:
        if not allow_zero_pad_for_mrl:
            return PairedCosineReport(
                defined=False,
                min_cosine=None,
                p05_cosine=None,
                mean_cosine=None,
                cosine_std=None,
                num_samples=n,
                ref_dim=ref_dim,
                cand_dim=cand_dim,
                zero_padded=False,
            )
        zero_padded = True
        max_d = max(ref_dim, cand_dim)
        if ref_dim < max_d:
            a_cmp = np.pad(a_u, ((0, 0), (0, max_d - ref_dim)))
        if cand_dim < max_d:
            b_cmp = np.pad(b_u, ((0, 0), (0, max_d - cand_dim)))

    cos = np.clip(np.sum(a_cmp * b_cmp, axis=1), -1.0, 1.0)
    return PairedCosineReport(
        defined=True,
        min_cosine=float(np.min(cos)),
        p05_cosine=float(np.percentile(cos, 5.0)),
        mean_cosine=float(np.mean(cos)),
        cosine_std=float(np.std(cos)),
        num_samples=n,
        ref_dim=ref_dim,
        cand_dim=cand_dim,
        zero_padded=zero_padded,
    )


def compute_embedding_rank(
    ref: np.ndarray,
    cand: np.ndarray,
    *,
    input_is_similarity: bool = False,
    eps: float = _DEFAULT_EPS,
) -> EmbeddingRankReport:
    """Compute `embedding_rank` (`arXiv:2612.02850` Eq. 3-4): Spearman rank correlation of pairwise cosines.

    Works seamlessly across:
      - Same-dimension quantized / ANE / perturbed embeddings `[N, D]` vs `[N, D]`
      - Cross-dimension MRL / projected embeddings `[N, D_ref]` vs `[N, D_cand]`
      - Compressed similarity matrices (`input_is_similarity=True`) such as `.vpack v3` codecs
        (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`), supporting both square `[N, N]` probe matrices
        (strict upper triangle `C(N, 2)` pairs) and rectangular `[Q, D]` query-doc score matrices.

    Invariants:
      - Invariant to orthogonal rotations (`cand = ref @ Q`) and positive global scaling.
      - Strictly a parity/drift diagnostic; never use to drive mixed-bit PTQ (`arXiv:2610.09227`).
    """
    eff_eps = _validate_eps(eps)
    a = _as_2d_finite_f64(ref, "ref")
    b = _as_2d_finite_f64(cand, "cand")
    report, _, _ = _compute_embedding_rank_from_f64(
        a,
        b,
        input_is_similarity=input_is_similarity,
        eps=eff_eps,
    )
    return report


def compute_paired_cosine_stats(
    ref: np.ndarray,
    cand: np.ndarray,
    *,
    allow_zero_pad_for_mrl: bool = False,
    eps: float = _DEFAULT_EPS,
) -> PairedCosineReport:
    """Paired per-vector cosine fidelity matching `evaluate_multi_batch_calibration_gate` semantics.

    Returns `defined=False` with `None` statistics when `ref.shape[1] != cand.shape[1]` unless
    `allow_zero_pad_for_mrl=True`. Rejects NaN/Inf and zero-norm rows up front.
    """
    eff_eps = _validate_eps(eps)
    a = _as_2d_finite_f64(ref, "ref")
    b = _as_2d_finite_f64(cand, "cand")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Expected matching row counts, got {a.shape} vs {b.shape}")
    if a.shape[0] < 1 or a.shape[1] < 1 or b.shape[1] < 1:
        raise ValueError(
            f"Embedding matrices must be non-empty 2D arrays, got {a.shape} vs {b.shape}"
        )

    a_u = _l2_normalize_rows_strict_f64(a, "ref", eff_eps)
    b_u = _l2_normalize_rows_strict_f64(b, "cand", eff_eps)
    return _paired_cosine_from_unit_f64(
        a_u,
        b_u,
        allow_zero_pad_for_mrl=allow_zero_pad_for_mrl,
    )


# ---------------------------------------------------------------------------
# 2. Spectral Effective Rank Companion (Dimensional Collapse Telemetry)
# ---------------------------------------------------------------------------


def _spectral_effective_rank_from_f64(
    x64: np.ndarray,
    *,
    center: bool,
    l2_normalize: bool,
    eps: float,
    x_unit_rows: np.ndarray | None = None,
) -> SpectralRankReport:
    n, d = int(x64.shape[0]), int(x64.shape[1])
    if n < 1 or d < 1:
        raise ValueError(f"embeddings must be a non-empty 2D array, got shape {x64.shape}")

    if l2_normalize:
        x_base = _l2_normalize_rows_strict_f64(x64, "embeddings", eps) if x_unit_rows is None else x_unit_rows
        raw_frob = math.sqrt(float(n))
        owns_base = x_unit_rows is None
    else:
        max_abs = float(np.max(np.abs(x64)))
        if max_abs <= _F64_TINY:
            raise ValueError("embeddings have zero norm")
        # Prescale by max_abs before norm/Gram to prevent overflow/underflow at extreme global scales.
        x_base = x64 / max_abs
        raw_frob = float(np.linalg.norm(x_base))
        owns_base = True

    if center:
        x_work = x_base - np.mean(x_base, axis=0, keepdims=True)
        owns_work = True
    else:
        x_work = x_base
        owns_work = owns_base

    max_rank = max(1, min(n - 1, d)) if (center and n > 1) else max(1, min(n, d))

    work_frob = float(np.linalg.norm(x_work))
    if work_frob <= eps * raw_frob:
        # Constant non-zero rows collapsed to a single point after centering -> rank-1 collapse.
        return SpectralRankReport(
            effective_rank=1.0,
            normalized_rank=float(np.clip(1.0 / float(max_rank), 0.0, 1.0)),
            spectral_entropy=0.0,
            top1_variance_share=1.0,
            num_samples=n,
            dim=d,
            centered=bool(center),
            l2_normalized=bool(l2_normalize),
        )

    # Rescale by Frobenius norm before forming Gram so trace(G) == 1.0 regardless of input scale.
    if owns_work:
        x_work /= work_frob
        x_unit = x_work
    else:
        x_unit = x_work / work_frob
    gram = (x_unit @ x_unit.T) if n <= d else (x_unit.T @ x_unit)
    gram = 0.5 * (gram + gram.T)

    eigvals = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    total = float(np.sum(eigvals))
    if total <= eps:
        return SpectralRankReport(
            effective_rank=1.0,
            normalized_rank=float(np.clip(1.0 / float(max_rank), 0.0, 1.0)),
            spectral_entropy=0.0,
            top1_variance_share=1.0,
            num_samples=n,
            dim=d,
            centered=bool(center),
            l2_normalized=bool(l2_normalize),
        )

    probs = eigvals / total
    top1_share = float(np.max(probs))
    pos = probs[probs > eps]
    if pos.size <= 1:
        entropy = 0.0
        eff_rank = 1.0
    else:
        pos = pos / float(np.sum(pos))
        entropy = max(0.0, float(-np.sum(pos * np.log(pos))))
        eff_rank = float(math.exp(entropy))

    norm_rank = float(np.clip(eff_rank / float(max_rank), 0.0, 1.0))
    return SpectralRankReport(
        effective_rank=eff_rank,
        normalized_rank=norm_rank,
        spectral_entropy=entropy,
        top1_variance_share=top1_share,
        num_samples=n,
        dim=d,
        centered=bool(center),
        l2_normalized=bool(l2_normalize),
    )


def compute_spectral_effective_rank(
    embeddings: np.ndarray,
    *,
    center: bool = True,
    l2_normalize: bool = False,
    eps: float = _DEFAULT_EPS,
) -> SpectralRankReport:
    """Compute single-matrix Gram-eigenvalue spectral effective rank in `O(min(N, D)^2)` `FP64`.

    Computes the von Neumann / Roy-Vetterli effective rank of the (centered) Gram matrix
    `G in {X X^T, X^T X}`:
        `p_i = lambda_i / sum_j lambda_j`,
        `H = -sum_{p_i > eps} p_i * ln(p_i)`,
        `effective_rank = exp(H)`,
    alongside `top1_variance_share = max(p_i)` and `normalized_rank = effective_rank / max_rank`.

    Properties:
      - Exact `1.0` for rank-1 or constant-vector collapse.
      - Exact `k.0` for a uniform orthogonal basis of rank `k` (`center=False`, or zero-mean
        for `center=True`).
      - Strictly invariant to orthogonal rotations (`X @ Q`) and positive global scaling (`c * X`).
      - Runs in `O(min(N, D)^2)` via the smaller Gram matrix (`X X^T` when `N <= D`, else `X^T X`).
    """
    eff_eps = _validate_eps(eps)
    x64 = _as_2d_finite_f64(embeddings, "embeddings")
    return _spectral_effective_rank_from_f64(
        x64,
        center=center,
        l2_normalize=l2_normalize,
        eps=eff_eps,
    )


# ---------------------------------------------------------------------------
# 3. Combined Parity & Index Drift Health Gate
# ---------------------------------------------------------------------------


def evaluate_embedding_drift(
    ref: np.ndarray,
    cand: np.ndarray,
    *,
    min_embedding_rank: float | None = DEFAULT_MIN_EMBEDDING_RANK,
    min_cosine_threshold: float | None = DEFAULT_MIN_COSINE_THRESHOLD,
    input_is_similarity: bool = False,
    require_cosine_when_same_dim: bool = True,
    allow_zero_pad_for_mrl: bool = False,
    max_spectral_rank_drop_pct: float | None = None,
    include_spectral_rank: bool = False,
    spectral_center: bool = True,
    spectral_l2_normalize: bool = False,
    eps: float = _DEFAULT_EPS,
) -> EmbeddingDriftGateReport:
    """Evaluate additive `embedding_rank` + `min_cosine` (+ optional spectral rank) drift gate.

    - Same-dim embeddings (`input_is_similarity=False` and `ref.shape[1] == cand.shape[1]`):
      enforces both `embedding_rank >= min_embedding_rank` and (when `require_cosine_when_same_dim`
      is True) `min_cosine >= min_cosine_threshold`. Set `require_cosine_when_same_dim=False` or
      `min_cosine_threshold=None` when evaluating intentional orthogonal rotations.
    - Cross-dim MRL / projected embeddings (`ref.shape[1] != cand.shape[1]`):
      `min_cosine` is `None` (unless `allow_zero_pad_for_mrl=True` for telemetry) and the same-dim
      cosine check is cleanly skipped while `embedding_rank` enforces geometry preservation.
    - Compressed similarity codecs (`input_is_similarity=True`, e.g., `.vpack v3`):
      `min_cosine` is `None` and `embedding_rank` gates pairwise ranking fidelity directly on the
      similarity matrices.
    - Optional dimensional collapse guard: pass `max_spectral_rank_drop_pct` (e.g., `5.0`) or
      `include_spectral_rank=True` on embedding matrices to compute and optionally gate
      `compute_spectral_effective_rank` drop percentage.
    """
    eff_eps = _validate_eps(eps)
    eff_min_rank = _validate_unit_threshold(min_embedding_rank, "min_embedding_rank")
    eff_min_cos = _validate_unit_threshold(min_cosine_threshold, "min_cosine_threshold")

    eff_max_drop: float | None = None
    if max_spectral_rank_drop_pct is not None:
        if isinstance(max_spectral_rank_drop_pct, (bool, np.bool_)):
            raise ValueError(
                f"max_spectral_rank_drop_pct must be a non-negative finite float, got {max_spectral_rank_drop_pct!r}"
            )
        eff_max_drop = float(max_spectral_rank_drop_pct)
        if not math.isfinite(eff_max_drop) or eff_max_drop < 0.0:
            raise ValueError(
                f"max_spectral_rank_drop_pct must be a non-negative finite float, got {max_spectral_rank_drop_pct!r}"
            )
        if input_is_similarity:
            raise ValueError(
                "max_spectral_rank_drop_pct requires embedding matrices, not similarity matrices "
                "(input_is_similarity=True)"
            )
    if include_spectral_rank and input_is_similarity:
        raise ValueError(
            "include_spectral_rank requires embedding matrices, not similarity matrices "
            "(input_is_similarity=True)"
        )

    a = _as_2d_finite_f64(ref, "ref")
    b = _as_2d_finite_f64(cand, "cand")
    er, a_u, b_u = _compute_embedding_rank_from_f64(
        a,
        b,
        input_is_similarity=input_is_similarity,
        eps=eff_eps,
    )

    if input_is_similarity:
        same_dim = False
        min_cos: float | None = None
        p05_cos: float | None = None
        mean_cos: float | None = None
        cos_std: float | None = None
    else:
        assert a_u is not None and b_u is not None
        pc = _paired_cosine_from_unit_f64(
            a_u,
            b_u,
            allow_zero_pad_for_mrl=allow_zero_pad_for_mrl,
        )
        same_dim = pc.ref_dim == pc.cand_dim
        min_cos = pc.min_cosine
        p05_cos = pc.p05_cosine
        mean_cos = pc.mean_cosine
        cos_std = pc.cosine_std

    ref_sr: SpectralRankReport | None = None
    cand_sr: SpectralRankReport | None = None
    sr_ratio: float | None = None
    sr_drop_pct: float | None = None
    if not input_is_similarity and (include_spectral_rank or eff_max_drop is not None):
        ref_sr = _spectral_effective_rank_from_f64(
            a,
            center=spectral_center,
            l2_normalize=spectral_l2_normalize,
            eps=eff_eps,
            x_unit_rows=a_u if spectral_l2_normalize else None,
        )
        cand_sr = _spectral_effective_rank_from_f64(
            b,
            center=spectral_center,
            l2_normalize=spectral_l2_normalize,
            eps=eff_eps,
            x_unit_rows=b_u if spectral_l2_normalize else None,
        )
        sr_ratio = cand_sr.effective_rank / max(ref_sr.effective_rank, eff_eps)
        sr_drop_pct = 100.0 * (1.0 - sr_ratio)

    reasons: list[str] = []
    if eff_min_rank is not None:
        if not math.isfinite(er.embedding_rank):
            reasons.append(
                "embedding_rank is non-finite (constant or degenerate pairwise similarities)"
            )
        elif er.embedding_rank < eff_min_rank:
            reasons.append(
                f"embedding_rank={er.embedding_rank:.6f} < min_embedding_rank={eff_min_rank:.6f}"
            )

    if same_dim and require_cosine_when_same_dim and eff_min_cos is not None:
        if min_cos is None or not math.isfinite(min_cos):
            reasons.append("min_cosine is undefined or non-finite on same-dim embeddings")
        elif min_cos < eff_min_cos:
            reasons.append(
                f"min_cosine={min_cos:.6f} < min_cosine_threshold={eff_min_cos:.6f}"
            )

    if eff_max_drop is not None:
        assert sr_drop_pct is not None
        if not math.isfinite(sr_drop_pct):
            reasons.append("spectral_rank_drop_pct is non-finite")
        elif sr_drop_pct > eff_max_drop:
            reasons.append(
                f"spectral_rank_drop_pct={sr_drop_pct:.4f}% > "
                f"max_spectral_rank_drop_pct={eff_max_drop:.4f}%"
            )

    return EmbeddingDriftGateReport(
        embedding_rank=er.embedding_rank,
        pairwise_pearson=er.pairwise_pearson,
        pairwise_cos_mae=er.pairwise_cos_mae,
        pairwise_cos_max_abs_diff=er.pairwise_cos_max_abs_diff,
        num_samples=er.num_samples,
        num_pairs=er.num_pairs,
        ref_dim=er.ref_dim,
        cand_dim=er.cand_dim,
        same_dim=same_dim,
        input_is_similarity=bool(input_is_similarity),
        min_cosine=min_cos,
        p05_cosine=p05_cos,
        mean_cosine=mean_cos,
        cosine_std=cos_std,
        ref_spectral_rank=ref_sr,
        cand_spectral_rank=cand_sr,
        spectral_rank_ratio=sr_ratio,
        spectral_rank_drop_pct=sr_drop_pct,
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
    )


__all__ = [
    "DEFAULT_MIN_COSINE_THRESHOLD",
    "DEFAULT_MIN_EMBEDDING_RANK",
    "EmbeddingDriftGateReport",
    "EmbeddingRankReport",
    "PairedCosineReport",
    "SpectralRankReport",
    "compute_embedding_rank",
    "compute_paired_cosine_stats",
    "compute_spectral_effective_rank",
    "evaluate_embedding_drift",
    "pearson_corr",
    "spearman_rank_corr",
]
