"""Anti-forgetting subspace & residual-clamped adapter primitives (`fs-c3tf`).

Empirically validated on `Qwen3.5-4B-OptiQ-4bit` (`Base M5`, 9-arm controlled race):
  1. `StationaryProudClampedAdapter` (default): terminal-layer coordinate-stationary PROUD
     (`arXiv:2611.34078` Alg. 1 + Table S24 FP64 isometry verification) combined with a hard
     per-token residual norm clamp (`||delta||_rms <= 0.15 * ||y_base||_rms`), achieving
     93.3% of unconstrained LoRA target gain with 0 clean regressions, 4x fewer params,
     2.59x lower training RAM, and 1.56x faster steps.
  2. `NullspaceProjectedLoRAAdapter` (zero-inference-overhead mergeable PEFT): multi-layer
     LoRA constrained to the 95%-energy clean-anchor orthogonal complement `P_perp = I - U_k U_k^T`.
  3. `MolDisagreementClampedAdapter` (strictest multi-layer preset): PROUD + hard 0.15x norm
     clamp + stateless causal Mixture-of-Layers (`arXiv:2610.09440`) KL-disagreement reserve gate.

Top-level imports stay strictly pure-NumPy (zero eager `mlx` import); MLX adapter classes
and helpers load lazily on first access via PEP 562 module `__getattr__`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np

AntiForgettingMode = Literal["none", "proud_clamped", "nullspace_lora", "mol_proud_clamped"]
VALID_ANTI_FORGETTING_MODES: frozenset[str] = frozenset(
    {"none", "proud_clamped", "nullspace_lora", "mol_proud_clamped"}
)
ProudShrinkageMode = Literal["fixed", "oas"]
VALID_PROUD_SHRINKAGE_MODES: frozenset[str] = frozenset({"fixed", "oas"})

DEFAULT_PROUD_GAMMA: float = 0.01
DEFAULT_PROUD_LAMBDA: float = 0.01
DEFAULT_RESIDUAL_CLAMP_RATIO: float = 0.15
DEFAULT_NULLSPACE_ENERGY: float = 0.95
TABLE_S24_MAX_ERR: float = 5e-4
MAX_DEFAULT_PROUD_DIM: int = 4096

__all__ = [
    "AntiForgettingMode",
    "CleanAnchorCovarianceCollector",
    "DEFAULT_NULLSPACE_ENERGY",
    "DEFAULT_PROUD_GAMMA",
    "DEFAULT_PROUD_LAMBDA",
    "DEFAULT_RESIDUAL_CLAMP_RATIO",
    "MAX_DEFAULT_PROUD_DIM",
    "MolDisagreementClampedAdapter",
    "NullspaceProjectedLoRAAdapter",
    "OodEarlyAbortGuard",
    "OodForgettingAbortError",
    "OodGuardDecision",
    "ProudAdapterPayload",
    "ProudAdapterRuntime",
    "ProudClampedBypassModule",
    "ProudShrinkageMode",
    "StationaryProudClampedAdapter",
    "TABLE_S24_MAX_ERR",
    "VALID_ANTI_FORGETTING_MODES",
    "VALID_PROUD_SHRINKAGE_MODES",
    "apply_residual_norm_clamp",
    "apply_rms_normalize",
    "compute_nullspace_projector_fp64",
    "compute_oas_shrinkage_fp64",
    "compute_proud_basis_fp64",
    "evaluate_subspace_whitened_capture_fp64",
    "load_proud_adapter_npz",
    "project_lora_a_nullspace_np",
    "project_lora_grad_nullspace_mx",
    "save_proud_adapter_npz",
]


class CleanAnchorCovarianceCollector:
    """Streaming CPU FP64 per-sequence averaged second-moment collector (`arXiv:2611.34078` Eq. 5)."""

    def __init__(self, d_in: int) -> None:
        dim = int(d_in)
        if dim <= 0:
            raise ValueError(f"d_in must be positive, got {d_in}")
        self.d_in: int = dim
        self._accum: np.ndarray = np.zeros((dim, dim), dtype=np.float64)
        self._mean_accum: np.ndarray = np.zeros(dim, dtype=np.float64)
        self.num_sequences: int = 0
        self.num_tokens: int = 0

    def update(
        self,
        activations: Any,
        *,
        mask: np.ndarray | None = None,
        shared_prefix_tokens: int = 0,
    ) -> None:
        """Accumulate a `[T, d_in]` or `[B, T, d_in]` batch of clean-anchor activations.

        When ``shared_prefix_tokens > 0`` (``fs-xzgh``), drops repeated leading prefix tokens
        on sequences after the first seen sequence so B=16..32 shared prompts do not collapse
        covariance / ActGRA / PRISM / PROUD subspace rank.
        """
        x = np.asarray(activations, dtype=np.float64)
        if x.ndim == 2:
            x = x[None, :, :]
        if x.ndim != 3 or int(x.shape[2]) != self.d_in:
            raise ValueError(f"Expected activations shape [T, {self.d_in}] or [B, T, {self.d_in}], got {x.shape}")
        if not bool(np.all(np.isfinite(x))):
            raise ValueError("Clean-anchor activations contain NaN or Inf")

        mask_arr: np.ndarray | None = None
        if mask is not None:
            m = np.asarray(mask, dtype=np.bool_)
            if m.ndim == 1:
                m = m[None, :]
            if m.shape != x.shape[:2]:
                raise ValueError(f"Mask shape {m.shape} does not match activations batch/time {x.shape[:2]}")
            mask_arr = m

        pfx_skip = max(0, int(shared_prefix_tokens))
        for b in range(int(x.shape[0])):
            if mask_arr is None:
                seq = x[b]
                if self.num_sequences > 0 and pfx_skip > 0:
                    seq = seq[min(pfx_skip, max(0, int(seq.shape[0]) - 1)) :]
            else:
                row_mask = mask_arr[b]
                if self.num_sequences > 0 and pfx_skip > 0:
                    row_mask = row_mask.copy()
                    row_mask[: min(pfx_skip, max(0, int(row_mask.shape[0]) - 1))] = False
                seq = x[b][row_mask]
            t_len = int(seq.shape[0])
            if t_len == 0:
                continue
            self._accum += (seq.T @ seq) / float(t_len)
            self._mean_accum += np.mean(seq, axis=0)
            self.num_sequences += 1
            self.num_tokens += t_len

    def finalize(self) -> np.ndarray:
        """Return symmetric FP64 clean-anchor second-moment matrix `C_clean [d_in, d_in]`."""
        if self.num_sequences == 0:
            raise RuntimeError("CleanAnchorCovarianceCollector received zero valid sequences")
        cov = self._accum / float(self.num_sequences)
        return 0.5 * (cov + cov.T)

    def mean_activation(self) -> np.ndarray:
        """Return per-sequence averaged FP64 activation mean `[d_in]`."""
        if self.num_sequences == 0:
            raise RuntimeError("CleanAnchorCovarianceCollector received zero valid sequences")
        return (self._mean_accum / float(self.num_sequences)).copy()

    def finalize_centered(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(C_centered, mean_vec)` removing the rank-1 mean outer product in FP64."""
        c_clean = self.finalize()
        mean_vec = self.mean_activation()
        c_cent = c_clean - np.outer(mean_vec, mean_vec)
        c_cent = 0.5 * (c_cent + c_cent.T)
        return c_cent, mean_vec

    def reset(self) -> None:
        self._accum.fill(0.0)
        self._mean_accum.fill(0.0)
        self.num_sequences = 0
        self.num_tokens = 0


def compute_nullspace_projector_fp64(
    c_clean: np.ndarray,
    *,
    energy_threshold: float = DEFAULT_NULLSPACE_ENERGY,
) -> dict[str, Any]:
    """FP64 eigendecomposition of `C_clean` returning top-k basis `U_k` and `P_perp = I - U_k U_k^T`."""
    if not (0.0 < float(energy_threshold) < 1.0):
        raise ValueError(f"energy_threshold must be in (0, 1), got {energy_threshold}")
    c64 = np.asarray(c_clean, dtype=np.float64)
    if c64.ndim != 2 or c64.shape[0] != c64.shape[1] or c64.shape[0] < 2:
        raise ValueError(f"c_clean must be square [d, d] with d >= 2, got {c64.shape}")
    c64 = 0.5 * (c64 + c64.T)
    d = int(c64.shape[0])
    evals, evecs = np.linalg.eigh(c64)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]

    total_e = float(np.sum(evals))
    if total_e <= 1e-30:
        cum = np.linspace(1.0 / d, 1.0, d, dtype=np.float64)
    else:
        cum = np.cumsum(evals) / total_e

    def _k_for(tau: float) -> int:
        idx = int(np.searchsorted(cum, tau)) + 1
        return max(1, min(d - 1, idx))

    k_tau = _k_for(float(energy_threshold))
    u_k = evecs[:, :k_tau]
    p_perp = np.eye(d, dtype=np.float64) - (u_k @ u_k.T)
    p_perp = 0.5 * (p_perp + p_perp.T)

    return {
        "d": d,
        "trace": total_e,
        "energy_threshold": float(energy_threshold),
        "k_tau": k_tau,
        "null_dim": d - k_tau,
        "k_80": _k_for(0.80),
        "k_90": _k_for(0.90),
        "k_95": _k_for(0.95),
        "k_99": _k_for(0.99),
        "top5_evals": [float(x) for x in evals[:5]],
        "eval_ratio_top1_to_median": float(evals[0] / max(float(np.median(evals)), 1e-30)),
        "U_k": u_k.astype(np.float32),
        "P_perp": p_perp.astype(np.float32),
        "evals": evals,
        "evecs": evecs,
    }


def compute_oas_shrinkage_fp64(
    c_matrix: np.ndarray,
    n_samples: int,
) -> dict[str, float]:
    """Compute parameter-free Chen et al. (2010) Eq. (23) OAS shrinkage for a symmetric FP64 matrix."""
    if isinstance(n_samples, bool) or int(n_samples) < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}")
    c64 = np.asarray(c_matrix, dtype=np.float64)
    if c64.ndim != 2 or c64.shape[0] != c64.shape[1] or c64.shape[0] < 1:
        raise ValueError(f"c_matrix must be square [d, d] with d >= 1, got {c64.shape}")
    if not bool(np.all(np.isfinite(c64))):
        raise ValueError("c_matrix must be finite")
    c64 = 0.5 * (c64 + c64.T)
    d = int(c64.shape[0])
    n = float(int(n_samples))
    tr_c = float(np.trace(c64))
    tr_c2 = float(np.sum(c64 * c64))
    s0 = tr_c / float(d)
    r_eff = (tr_c * tr_c) / max(tr_c2, 1e-30) if tr_c > 0.0 else 0.0
    if d <= 1 or tr_c <= 0.0:
        rho_oas = 1.0
    else:
        p = float(d)
        denom_inner = tr_c2 - (tr_c * tr_c) / p
        if denom_inner <= 1e-30 * max(tr_c2, 1.0):
            rho_oas = 1.0
        else:
            num = (1.0 - 2.0 / p) * tr_c2 + tr_c * tr_c
            den = (n + 1.0 - 2.0 / p) * denom_inner
            rho_oas = 1.0 if den <= 0.0 else float(min(1.0, max(0.0, num / den)))
    return {
        "rho_oas": rho_oas,
        "s0": s0,
        "effective_rank": r_eff,
        "trace": tr_c,
        "trace_sq": tr_c2,
    }


def compute_proud_basis_fp64(
    c_clean: np.ndarray,
    g_preview: np.ndarray,
    *,
    rank: int,
    gamma: float = DEFAULT_PROUD_GAMMA,
    shrinkage_mode: ProudShrinkageMode = "fixed",
    n_samples: int | None = None,
    min_oas_rho: float = 0.0,
    max_isometry_err: float = TABLE_S24_MAX_ERR,
    max_dim: int = MAX_DEFAULT_PROUD_DIM,
    allow_large_dim: bool = False,
) -> dict[str, Any]:
    """Exact `arXiv:2611.34078` Algorithm 1 + mandatory Table S24 `<= 5e-4` verification in CPU FP64.

    Supports two whitening regularization modes:
      - ``shrinkage_mode="fixed"`` (default, backwards-compatible): ``M = C_clean + (gamma * s0) I``.
      - ``shrinkage_mode="oas"`` (parameter-free Chen et al. 2010 OAS, ``fs-ciex``):
        ``M = (1 - rho_OAS) * C_clean + (rho_OAS * s0) I`` using ``n_samples`` independent
        calibration units (e.g. ``collector.num_sequences``), preserving ``tr(M) == tr(C_clean)``
        and curbing small-sample ``||L^{-T}||_2`` whitening blowup while composing cleanly with
        ``StationaryProudClampedAdapter``'s mandatory ``0.15x`` RMS clamp.
    """
    if shrinkage_mode not in VALID_PROUD_SHRINKAGE_MODES:
        raise ValueError(
            f"Unsupported shrinkage_mode={shrinkage_mode!r}; choose from {sorted(VALID_PROUD_SHRINKAGE_MODES)}"
        )
    if shrinkage_mode == "fixed":
        if float(gamma) <= 0.0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
    else:
        if n_samples is None or isinstance(n_samples, bool) or int(n_samples) < 1:
            raise ValueError(f"n_samples must be an integer >= 1 when shrinkage_mode='oas', got {n_samples!r}")
        if not (0.0 <= float(min_oas_rho) <= 1.0):
            raise ValueError(f"min_oas_rho must lie in [0, 1], got {min_oas_rho!r}")
    c64 = np.asarray(c_clean, dtype=np.float64)
    g64 = np.asarray(g_preview, dtype=np.float64)
    if g64.ndim != 2:
        raise ValueError(f"g_preview must be 2D [d_out, d_in], got {g64.shape}")
    m_out, d_in = int(g64.shape[0]), int(g64.shape[1])
    if c64.shape != (d_in, d_in):
        raise ValueError(f"Shape mismatch: c_clean={c64.shape}, g_preview={g64.shape}")
    if not allow_large_dim and d_in > int(max_dim):
        raise ValueError(
            f"d_in={d_in} exceeds safe FP64 Cholesky limit max_dim={max_dim}; "
            "pass allow_large_dim=True only if O(d_in^3) CPU factorization is intentional"
        )
    if not bool(np.all(np.isfinite(c64))) or not bool(np.all(np.isfinite(g64))):
        raise ValueError("c_clean and g_preview must be finite")

    c64 = 0.5 * (c64 + c64.T)
    r = max(1, min(int(rank), min(m_out, d_in)))
    tr_c = float(np.trace(c64))
    tr_c2 = float(np.sum(c64 * c64))
    s0 = tr_c / float(d_in)
    r_eff = (tr_c * tr_c) / max(tr_c2, 1e-30) if tr_c > 0.0 else 0.0

    oas_rho: float | None = None
    eff_n_samples: int | None = None
    if shrinkage_mode == "oas":
        assert n_samples is not None
        eff_n_samples = int(n_samples)
        oas_info = compute_oas_shrinkage_fp64(c64, eff_n_samples)
        oas_rho = max(oas_info["rho_oas"], float(min_oas_rho))
        rho = max(oas_rho * s0, 1e-8)
        m_mat = (1.0 - oas_rho) * c64 + rho * np.eye(d_in, dtype=np.float64)
    else:
        rho = max(float(gamma) * s0, 1e-8)
        m_mat = c64 + rho * np.eye(d_in, dtype=np.float64)
    m_mat = 0.5 * (m_mat + m_mat.T)

    l_mat = np.linalg.cholesky(m_mat)
    k_mat = np.linalg.solve(l_mat, g64.T).T  # [m_out, d_in]
    _, svals, vt = np.linalg.svd(k_mat, full_matrices=False)
    v_r = vt[:r].T  # [d_in, r]

    p64 = np.linalg.solve(l_mat.T, v_r)  # [d_in, r]
    p32 = p64.astype(np.float32)

    # Table S24 Check 2: Metric Orthonormality evaluated in FP64 from stored FP32 P
    p32_as_64 = p32.astype(np.float64)
    gram = p32_as_64.T @ m_mat @ p32_as_64
    iso_max_err = float(np.max(np.abs(gram - np.eye(r, dtype=np.float64))))

    # Table S24 Check 3: Isometric Cost Identity on deterministic random probe B
    rng = np.random.default_rng(20261207)
    b_probe = rng.standard_normal((m_out, r)).astype(np.float32)
    b_f64 = b_probe.astype(np.float64)
    dw = b_f64 @ p32_as_64.T
    q_cost = float(np.sum((dw @ m_mat) * dw))
    b_sq = float(np.sum(b_f64 * b_f64))
    cost_rel_err = abs(q_cost - b_sq) / max(b_sq, 1e-30)

    if iso_max_err > float(max_isometry_err) or cost_rel_err > float(max_isometry_err):
        raise ValueError(
            f"PROUD Table S24 isometry check failed (iso_max_err={iso_max_err:.3e}, "
            f"cost_rel_err={cost_rel_err:.3e}, limit={max_isometry_err:.3e})"
        )

    total_k_sq = float(np.sum(svals * svals))
    top_r_k_sq = float(np.sum(svals[:r] * svals[:r]))
    whitened_capture = top_r_k_sq / max(total_k_sq, 1e-30)

    return {
        "P": p32,
        "rho": rho,
        "oas_rho": oas_rho,
        "shrinkage_mode": shrinkage_mode,
        "n_samples": eff_n_samples,
        "effective_rank": r_eff,
        "s0": s0,
        "rank": r,
        "iso_max_err": iso_max_err,
        "cost_rel_err": cost_rel_err,
        "whitened_capture": whitened_capture,
        "top5_whitened_svals": [float(x) for x in svals[:5]],
        "total_whitened_energy": total_k_sq,
        "L": l_mat,
        "M": m_mat,
        "K": k_mat,
    }


def evaluate_subspace_whitened_capture_fp64(
    k_mat: np.ndarray,
    l_mat: np.ndarray,
    q_basis: np.ndarray,
) -> float:
    """Whitened gradient capture ratio `||G P_Q||_F^2 / ||K||_F^2` (`arXiv:2611.34078` Table S5)."""
    q64 = np.asarray(q_basis, dtype=np.float64)
    w_q = l_mat.T @ q64
    u_w, _ = np.linalg.qr(w_q, mode="reduced")
    proj = k_mat @ u_w
    num = float(np.sum(proj * proj))
    den = float(np.sum(k_mat * k_mat))
    return num / max(den, 1e-30)


def project_lora_a_nullspace_np(
    a_matrix: np.ndarray,
    p_perp: np.ndarray,
    *,
    input_axis: Literal[0, 1] = 1,
) -> np.ndarray:
    """Project a LoRA `A` matrix onto `P_perp` (`input_axis=1` for `[r, d_in]`, `0` for `mlx_lm` `[d_in, r]`)."""
    a64 = np.asarray(a_matrix, dtype=np.float64)
    p64 = np.asarray(p_perp, dtype=np.float64)
    out = (p64 @ a64) if input_axis == 0 else (a64 @ p64)
    return out.astype(a_matrix.dtype, copy=False)


_RESIDUAL_CLAMP_OPS: dict[str, Any] | None = None
_RMS_NORM_OPS: dict[str, Any] | None = None
_CPU_RMS_NORM_D1_OP: Any | None = None
DEFAULT_CPU_CLAMP_CHUNK_ROWS: int = 4096


def _build_residual_norm_clamp_msl_sources() -> tuple[str, str]:
    """Return `(fwd_src, bwd_src)` fused zero-materialization Metal kernels for `apply_residual_norm_clamp`.

    Computes per-token FP32 RMS norms in registers (zero `[B, T, D]` FP32 buffers) and writes
    the clamped output directly in `delta.dtype` (`fs-6mte`: >=2x peak Metal RAM cut at B=32, T=4K).
    """
    fwd_src = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint D = params[0];
    float max_ratio = fparams[0];
    float eps = fparams[1];

    auto d_row = delta + (size_t)row * D;
    auto y_row = y_base + (size_t)row * D;
    device T_D* o_row = out + (size_t)row * D;

    float sum_d2 = 0.0f;
    float sum_y2 = 0.0f;
    uint d4 = D >> 2;
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        float4 dv = float4(float(d_row[off]), float(d_row[off + 1]), float(d_row[off + 2]), float(d_row[off + 3]));
        float4 yv = float4(float(y_row[off]), float(y_row[off + 1]), float(y_row[off + 2]), float(y_row[off + 3]));
        sum_d2 += dot(dv, dv);
        sum_y2 += dot(yv, yv);
    }
    uint tail = d4 << 2;
    for (uint i = tail + tid; i < D; i += tpg) {
        float dv = float(d_row[i]);
        float yv = float(y_row[i]);
        sum_d2 = fma(dv, dv, sum_d2);
        sum_y2 = fma(yv, yv, sum_y2);
    }

    sum_d2 = simd_sum(sum_d2);
    sum_y2 = simd_sum(sum_y2);
    threadgroup float tg_d2[8];
    threadgroup float tg_y2[8];
    uint sg = tid >> 5;
    uint lane = thread_index_in_simdgroup;
    uint num_sgs = tpg >> 5;
    if (lane == 0u) {
        tg_d2[sg] = sum_d2;
        tg_y2[sg] = sum_y2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vd = (lane < num_sgs) ? tg_d2[lane] : 0.0f;
        float vy = (lane < num_sgs) ? tg_y2[lane] : 0.0f;
        vd = simd_sum(vd);
        vy = simd_sum(vy);
        if (lane == 0u) {
            float inv_d = 1.0f / float(D);
            float base_rms = sqrt(vy * inv_d + eps);
            float delta_rms = sqrt(vd * inv_d + eps);
            float cap = max_ratio * base_rms;
            tg_d2[0] = min(1.0f, cap / (delta_rms + eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = tg_d2[0];
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        o_row[off]     = static_cast<T_D>(float(d_row[off]) * scale);
        o_row[off + 1] = static_cast<T_D>(float(d_row[off + 1]) * scale);
        o_row[off + 2] = static_cast<T_D>(float(d_row[off + 2]) * scale);
        o_row[off + 3] = static_cast<T_D>(float(d_row[off + 3]) * scale);
    }
    for (uint i = tail + tid; i < D; i += tpg) {
        o_row[i] = static_cast<T_D>(float(d_row[i]) * scale);
    }
    """
    bwd_src = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint D = params[0];
    float max_ratio = fparams[0];
    float eps = fparams[1];

    auto d_row = delta + (size_t)row * D;
    auto y_row = y_base + (size_t)row * D;
    auto g_row = grad_out + (size_t)row * D;
    device T_D* gd_row = grad_delta + (size_t)row * D;

    float sum_d2 = 0.0f;
    float sum_y2 = 0.0f;
    float sum_gd = 0.0f;
    uint d4 = D >> 2;
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        float4 dv = float4(float(d_row[off]), float(d_row[off + 1]), float(d_row[off + 2]), float(d_row[off + 3]));
        float4 yv = float4(float(y_row[off]), float(y_row[off + 1]), float(y_row[off + 2]), float(y_row[off + 3]));
        float4 gv = float4(float(g_row[off]), float(g_row[off + 1]), float(g_row[off + 2]), float(g_row[off + 3]));
        sum_d2 += dot(dv, dv);
        sum_y2 += dot(yv, yv);
        sum_gd += dot(gv, dv);
    }
    uint tail = d4 << 2;
    for (uint i = tail + tid; i < D; i += tpg) {
        float dv = float(d_row[i]);
        float yv = float(y_row[i]);
        float gv = float(g_row[i]);
        sum_d2 = fma(dv, dv, sum_d2);
        sum_y2 = fma(yv, yv, sum_y2);
        sum_gd = fma(gv, dv, sum_gd);
    }

    sum_d2 = simd_sum(sum_d2);
    sum_y2 = simd_sum(sum_y2);
    sum_gd = simd_sum(sum_gd);
    threadgroup float tg_d2[8];
    threadgroup float tg_y2[8];
    threadgroup float tg_gd[8];
    uint sg = tid >> 5;
    uint lane = thread_index_in_simdgroup;
    uint num_sgs = tpg >> 5;
    if (lane == 0u) {
        tg_d2[sg] = sum_d2;
        tg_y2[sg] = sum_y2;
        tg_gd[sg] = sum_gd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vd = (lane < num_sgs) ? tg_d2[lane] : 0.0f;
        float vy = (lane < num_sgs) ? tg_y2[lane] : 0.0f;
        float vgd = (lane < num_sgs) ? tg_gd[lane] : 0.0f;
        vd = simd_sum(vd);
        vy = simd_sum(vy);
        vgd = simd_sum(vgd);
        if (lane == 0u) {
            float inv_d = 1.0f / float(D);
            float base_rms = sqrt(vy * inv_d + eps);
            float delta_rms = sqrt(vd * inv_d + eps);
            float raw_scale = (max_ratio * base_rms) / (delta_rms + eps);
            if (raw_scale >= 1.0f) {
                tg_d2[0] = 1.0f;
                tg_y2[0] = 0.0f;
            } else {
                tg_d2[0] = raw_scale;
                tg_y2[0] = (vgd * inv_d) / (delta_rms * (delta_rms + eps));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = tg_d2[0];
    float coeff = tg_y2[0];
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        gd_row[off]     = static_cast<T_D>(scale * (float(g_row[off])     - coeff * float(d_row[off])));
        gd_row[off + 1] = static_cast<T_D>(scale * (float(g_row[off + 1]) - coeff * float(d_row[off + 1])));
        gd_row[off + 2] = static_cast<T_D>(scale * (float(g_row[off + 2]) - coeff * float(d_row[off + 2])));
        gd_row[off + 3] = static_cast<T_D>(scale * (float(g_row[off + 3]) - coeff * float(d_row[off + 3])));
    }
    for (uint i = tail + tid; i < D; i += tpg) {
        gd_row[i] = static_cast<T_D>(scale * (float(g_row[i]) - coeff * float(d_row[i])));
    }
    """
    return fwd_src, bwd_src


def _get_residual_norm_clamp_ops() -> dict[str, Any]:
    global _RESIDUAL_CLAMP_OPS
    if _RESIDUAL_CLAMP_OPS is not None:
        return _RESIDUAL_CLAMP_OPS

    import mlx.core as mx  # noqa: PLC0415

    fwd_src, bwd_src = _build_residual_norm_clamp_msl_sources()
    fwd_kern = mx.fast.metal_kernel(
        name="fs_residual_norm_clamp_fwd",
        input_names=["delta", "y_base", "params", "fparams"],
        output_names=["out"],
        source=fwd_src,
        ensure_row_contiguous=True,
    )
    bwd_kern = mx.fast.metal_kernel(
        name="fs_residual_norm_clamp_bwd",
        input_names=["delta", "y_base", "grad_out", "params", "fparams"],
        output_names=["grad_delta"],
        source=bwd_src,
        ensure_row_contiguous=True,
    )

    def _tpg_for_d(d_dim: int) -> int:
        if d_dim >= 1024:
            return 256
        if d_dim >= 256:
            return 128
        return 64

    @mx.custom_function
    def _fused_metal_clamp(delta: Any, y_base: Any, fparams: Any) -> Any:
        orig_shape = delta.shape
        d_dim = int(orig_shape[-1])
        rows = int(delta.size) // d_dim
        tpg = _tpg_for_d(d_dim)
        params = mx.array([d_dim], dtype=mx.uint32)
        (out,) = fwd_kern(
            inputs=[delta.reshape(rows, d_dim), y_base.reshape(rows, d_dim), params, fparams],
            template=[("T_D", delta.dtype), ("T_Y", y_base.dtype)],
            grid=(tpg, rows, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, d_dim)],
            output_dtypes=[delta.dtype],
        )
        return out.reshape(orig_shape)

    @_fused_metal_clamp.vjp
    def _fused_metal_clamp_vjp(primals: Any, cotangents: Any, _outputs: Any) -> Any:
        delta, y_base, fparams = primals
        grad_out = cotangents
        orig_shape = delta.shape
        d_dim = int(orig_shape[-1])
        rows = int(delta.size) // d_dim
        tpg = _tpg_for_d(d_dim)
        params = mx.array([d_dim], dtype=mx.uint32)
        g_in = grad_out if grad_out.dtype == delta.dtype else grad_out.astype(delta.dtype)
        (grad_delta,) = bwd_kern(
            inputs=[
                delta.reshape(rows, d_dim),
                y_base.reshape(rows, d_dim),
                g_in.reshape(rows, d_dim),
                params,
                fparams,
            ],
            template=[("T_D", delta.dtype), ("T_Y", y_base.dtype)],
            grid=(tpg, rows, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, d_dim)],
            output_dtypes=[delta.dtype],
        )
        return grad_delta.reshape(orig_shape), mx.zeros_like(y_base), mx.zeros_like(fparams)

    _RESIDUAL_CLAMP_OPS = {
        "fwd_kern": fwd_kern,
        "bwd_kern": bwd_kern,
        "fused_op": _fused_metal_clamp,
    }
    return _RESIDUAL_CLAMP_OPS


def apply_residual_norm_clamp(
    delta: Any,
    y_base: Any,
    *,
    max_ratio: float = DEFAULT_RESIDUAL_CLAMP_RATIO,
    eps: float = 1e-6,
) -> Any:
    """Hard per-token residual norm clamp: `||delta||_rms <= max_ratio * ||y_base||_rms` (lazy MLX).

    Preserves `delta.dtype` without materializing full `[B, T, D]` FP32 copies on Metal GPU
    (fused register-FP32 RMS kernel with exact analytical VJP, cutting peak Metal RAM >=2x at
    `B=32, T=4K`) and uses bounded-memory row chunking on large non-FP32 CPU inputs (`fs-6mte`).
    """
    mr = float(max_ratio)
    if not (math.isfinite(mr) and mr > 0.0):
        raise ValueError(f"max_ratio must be finite and > 0, got {max_ratio}")
    ep = float(eps)
    if not (math.isfinite(ep) and ep > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    import mlx.core as mx  # noqa: PLC0415

    orig_dt = delta.dtype
    if int(delta.size) == 0:
        return delta

    supported_dts = (mx.bfloat16, mx.float16, mx.float32)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and delta.ndim >= 1
        and delta.shape == y_base.shape
        and int(delta.shape[-1]) > 0
        and orig_dt in supported_dts
        and y_base.dtype in supported_dts
    ):
        ops = _get_residual_norm_clamp_ops()
        fparams = mx.array([mr, ep], dtype=mx.float32)  # guard: allow-fp32
        return ops["fused_op"](delta, mx.stop_gradient(y_base), fparams)

    def _clamp_block(d_blk: Any, y_blk: Any) -> Any:
        d_f32 = d_blk if d_blk.dtype == mx.float32 else d_blk.astype(mx.float32)  # guard: allow-fp32 (residual norm clamp stability)
        yb_raw = mx.stop_gradient(y_blk)
        yb = yb_raw if yb_raw.dtype == mx.float32 else yb_raw.astype(mx.float32)  # guard: allow-fp32
        base_rms = mx.sqrt(mx.mean(yb * yb, axis=-1, keepdims=True) + ep)
        delta_rms = mx.sqrt(mx.mean(d_f32 * d_f32, axis=-1, keepdims=True) + ep)
        cap = mx.array(mr, dtype=mx.float32) * base_rms  # guard: allow-fp32
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), cap / (delta_rms + ep))  # guard: allow-fp32
        out_f32 = d_f32 * scale
        return out_f32 if orig_dt == mx.float32 else out_f32.astype(orig_dt)

    if (
        delta.shape == y_base.shape
        and delta.ndim >= 2
        and (orig_dt != mx.float32 or y_base.dtype != mx.float32)
    ):
        d_dim = int(delta.shape[-1])
        rows = int(delta.size) // d_dim
        if rows > DEFAULT_CPU_CLAMP_CHUNK_ROWS:
            d_2d = delta.reshape(rows, d_dim)
            y_2d = y_base.reshape(rows, d_dim)
            chunks = [
                _clamp_block(d_2d[i : i + DEFAULT_CPU_CLAMP_CHUNK_ROWS], y_2d[i : i + DEFAULT_CPU_CLAMP_CHUNK_ROWS])
                for i in range(0, rows, DEFAULT_CPU_CLAMP_CHUNK_ROWS)
            ]
            return mx.concatenate(chunks, axis=0).reshape(delta.shape)

    return _clamp_block(delta, y_base)


def _build_rms_normalize_msl_sources() -> tuple[str, str]:
    """Return `(fwd_src, bwd_src)` fused zero-materialization Metal kernels for `apply_rms_normalize`.

    Computes per-token FP32 RMS normalization `x / sqrt(mean(x^2) + eps)` in registers (zero
    `[B, T, D]` FP32 activation copies) and exact analytical VJP preserving `x.dtype` (`fs-0z0j`).
    """
    fwd_src = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint D = params[0];
    float eps = fparams[0];

    auto x_row = x + (size_t)row * D;
    device T_X* o_row = out + (size_t)row * D;

    float sum_x2 = 0.0f;
    uint d4 = D >> 2;
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        float4 xv = float4(float(x_row[off]), float(x_row[off + 1]), float(x_row[off + 2]), float(x_row[off + 3]));
        sum_x2 += dot(xv, xv);
    }
    uint tail = d4 << 2;
    for (uint i = tail + tid; i < D; i += tpg) {
        float xv = float(x_row[i]);
        sum_x2 = fma(xv, xv, sum_x2);
    }

    sum_x2 = simd_sum(sum_x2);
    threadgroup float tg_x2[8];
    uint sg = tid >> 5;
    uint lane = thread_index_in_simdgroup;
    uint num_sgs = tpg >> 5;
    if (lane == 0u) {
        tg_x2[sg] = sum_x2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vx = (lane < num_sgs) ? tg_x2[lane] : 0.0f;
        vx = simd_sum(vx);
        if (lane == 0u) {
            float inv_d = 1.0f / float(D);
            tg_x2[0] = 1.0f / sqrt(vx * inv_d + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_x2[0];
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        o_row[off]     = static_cast<T_X>(float(x_row[off])     * inv_rms);
        o_row[off + 1] = static_cast<T_X>(float(x_row[off + 1]) * inv_rms);
        o_row[off + 2] = static_cast<T_X>(float(x_row[off + 2]) * inv_rms);
        o_row[off + 3] = static_cast<T_X>(float(x_row[off + 3]) * inv_rms);
    }
    for (uint i = tail + tid; i < D; i += tpg) {
        o_row[i] = static_cast<T_X>(float(x_row[i]) * inv_rms);
    }
    """
    bwd_src = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint D = params[0];
    float eps = fparams[0];

    auto x_row = x + (size_t)row * D;
    auto g_row = grad_out + (size_t)row * D;
    device T_X* gx_row = grad_x + (size_t)row * D;

    if (D == 1u) {
        if (tid == 0u) {
            float xv = float(x_row[0]);
            float gv = float(g_row[0]);
            float m2 = fma(xv, xv, eps);
            float inv_rms = 1.0f / sqrt(m2);
            float out_g = isfinite(xv) ? ((gv * inv_rms) * (eps / m2)) : (xv * inv_rms);
            gx_row[0] = static_cast<T_X>(out_g);
        }
        return;
    }

    float sum_x2 = 0.0f;
    float sum_gx = 0.0f;
    uint d4 = D >> 2;
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        float4 xv = float4(float(x_row[off]), float(x_row[off + 1]), float(x_row[off + 2]), float(x_row[off + 3]));
        float4 gv = float4(float(g_row[off]), float(g_row[off + 1]), float(g_row[off + 2]), float(g_row[off + 3]));
        sum_x2 += dot(xv, xv);
        sum_gx += dot(gv, xv);
    }
    uint tail = d4 << 2;
    for (uint i = tail + tid; i < D; i += tpg) {
        float xv = float(x_row[i]);
        float gv = float(g_row[i]);
        sum_x2 = fma(xv, xv, sum_x2);
        sum_gx = fma(gv, xv, sum_gx);
    }

    sum_x2 = simd_sum(sum_x2);
    sum_gx = simd_sum(sum_gx);
    threadgroup float tg_x2[8];
    threadgroup float tg_gx[8];
    uint sg = tid >> 5;
    uint lane = thread_index_in_simdgroup;
    uint num_sgs = tpg >> 5;
    if (lane == 0u) {
        tg_x2[sg] = sum_x2;
        tg_gx[sg] = sum_gx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vx = (lane < num_sgs) ? tg_x2[lane] : 0.0f;
        float vgx = (lane < num_sgs) ? tg_gx[lane] : 0.0f;
        vx = simd_sum(vx);
        vgx = simd_sum(vgx);
        if (lane == 0u) {
            float inv_d = 1.0f / float(D);
            float mean_x2_eps = vx * inv_d + eps;
            tg_x2[0] = 1.0f / sqrt(mean_x2_eps);
            tg_gx[0] = (vgx * inv_d) / mean_x2_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_x2[0];
    float coeff = tg_gx[0];
    for (uint i = tid; i < d4; i += tpg) {
        uint off = i << 2;
        gx_row[off]     = static_cast<T_X>(inv_rms * (float(g_row[off])     - coeff * float(x_row[off])));
        gx_row[off + 1] = static_cast<T_X>(inv_rms * (float(g_row[off + 1]) - coeff * float(x_row[off + 1])));
        gx_row[off + 2] = static_cast<T_X>(inv_rms * (float(g_row[off + 2]) - coeff * float(x_row[off + 2])));
        gx_row[off + 3] = static_cast<T_X>(inv_rms * (float(g_row[off + 3]) - coeff * float(x_row[off + 3])));
    }
    for (uint i = tail + tid; i < D; i += tpg) {
        gx_row[i] = static_cast<T_X>(inv_rms * (float(g_row[i]) - coeff * float(x_row[i])));
    }
    """
    return fwd_src, bwd_src


def _get_rms_normalize_ops() -> dict[str, Any]:
    global _RMS_NORM_OPS
    if _RMS_NORM_OPS is not None:
        return _RMS_NORM_OPS

    import mlx.core as mx  # noqa: PLC0415

    fwd_src, bwd_src = _build_rms_normalize_msl_sources()
    fwd_kern = mx.fast.metal_kernel(
        name="fs_rms_normalize_fwd",
        input_names=["x", "params", "fparams"],
        output_names=["out"],
        source=fwd_src,
        ensure_row_contiguous=True,
    )
    bwd_kern = mx.fast.metal_kernel(
        name="fs_rms_normalize_bwd",
        input_names=["x", "grad_out", "params", "fparams"],
        output_names=["grad_x"],
        source=bwd_src,
        ensure_row_contiguous=True,
    )

    def _tpg_for_d(d_dim: int) -> int:
        if d_dim >= 1024:
            return 256
        if d_dim >= 256:
            return 128
        return 64

    supported_g_dts = (mx.bfloat16, mx.float16, mx.float32)

    @mx.custom_function
    def _fused_metal_rms_normalize(x: Any, fparams: Any) -> Any:
        orig_shape = x.shape
        d_dim = int(orig_shape[-1])
        rows = int(x.size) // d_dim
        tpg = _tpg_for_d(d_dim)
        params = mx.array([d_dim], dtype=mx.uint32)
        (out,) = fwd_kern(
            inputs=[x.reshape(rows, d_dim), params, fparams],
            template=[("T_X", x.dtype)],
            grid=(tpg, rows, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, d_dim)],
            output_dtypes=[x.dtype],
        )
        return out.reshape(orig_shape)

    @_fused_metal_rms_normalize.vjp
    def _fused_metal_rms_normalize_vjp(primals: Any, cotangents: Any, _outputs: Any) -> Any:
        x, fparams = primals
        grad_out = cotangents
        orig_shape = x.shape
        d_dim = int(orig_shape[-1])
        rows = int(x.size) // d_dim
        tpg = _tpg_for_d(d_dim)
        params = mx.array([d_dim], dtype=mx.uint32)
        g_in = grad_out if grad_out.dtype in supported_g_dts else grad_out.astype(mx.float32)  # guard: allow-fp32
        (grad_x,) = bwd_kern(
            inputs=[x.reshape(rows, d_dim), g_in.reshape(rows, d_dim), params, fparams],
            template=[("T_X", x.dtype), ("T_G", g_in.dtype)],
            grid=(tpg, rows, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, d_dim)],
            output_dtypes=[x.dtype],
        )
        return grad_x.reshape(orig_shape), mx.zeros_like(fparams)

    _RMS_NORM_OPS = {
        "fwd_kern": fwd_kern,
        "bwd_kern": bwd_kern,
        "fused_op": _fused_metal_rms_normalize,
    }
    return _RMS_NORM_OPS


def _get_cpu_rms_norm_d1_op() -> Any:
    global _CPU_RMS_NORM_D1_OP
    if _CPU_RMS_NORM_D1_OP is not None:
        return _CPU_RMS_NORM_D1_OP

    import mlx.core as mx  # noqa: PLC0415

    @mx.custom_function
    def _cpu_rms_norm_d1(x: Any, fparams: Any) -> Any:
        orig_dt = x.dtype
        x_f32 = x if orig_dt == mx.float32 else x.astype(mx.float32)  # guard: allow-fp32 (D=1 RMS norm stability)
        out_f32 = x_f32 / mx.sqrt(x_f32 * x_f32 + fparams)
        return out_f32 if orig_dt == mx.float32 else out_f32.astype(orig_dt)

    @_cpu_rms_norm_d1.vjp
    def _cpu_rms_norm_d1_vjp(primals: Any, cotangents: Any, _outputs: Any) -> Any:
        x, fparams = primals
        grad_out = cotangents
        orig_dt = x.dtype
        x_f32 = x if orig_dt == mx.float32 else x.astype(mx.float32)  # guard: allow-fp32 (D=1 VJP stability)
        g_f32 = grad_out if grad_out.dtype == mx.float32 else grad_out.astype(mx.float32)  # guard: allow-fp32
        m2 = x_f32 * x_f32 + fparams
        inv_rms = mx.array(1.0, dtype=mx.float32) / mx.sqrt(m2)  # guard: allow-fp32
        gx_f32 = mx.where(mx.isfinite(x_f32), (g_f32 * inv_rms) * (fparams / m2), x_f32 * inv_rms)
        gx = gx_f32 if orig_dt == mx.float32 else gx_f32.astype(orig_dt)
        return gx, mx.zeros_like(fparams)

    _CPU_RMS_NORM_D1_OP = _cpu_rms_norm_d1
    return _CPU_RMS_NORM_D1_OP


def apply_rms_normalize(
    x: Any,
    *,
    eps: float = 1e-6,
) -> Any:
    """Zero-materialization per-token RMS normalization: `x / sqrt(mean(x^2) + eps)` (lazy MLX).

    Preserves `x.dtype` (`BF16`/`FP16`/`FP32`) without materializing intermediate `[B, T, D]` FP32
    activation copies on Metal GPU (fused register-FP32 `simd_sum` kernel with exact analytical VJP,
    `fs-0z0j`) and uses bounded-memory row chunking on large non-FP32 CPU inputs.
    """
    if isinstance(eps, (bool, np.bool_)):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    ep = float(eps)
    if not (math.isfinite(ep) and ep > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    with np.errstate(over="ignore", under="ignore"):
        ep32 = float(np.float32(ep))
    if not (math.isfinite(ep32) and ep32 > 0.0):
        raise ValueError(f"eps={eps!r} is not representable as a positive finite float32 (got {ep32!r})")
    import mlx.core as mx  # noqa: PLC0415

    orig_dt = x.dtype
    if not mx.issubdtype(orig_dt, mx.floating):
        raise TypeError(f"apply_rms_normalize requires a floating-point tensor, got dtype={orig_dt}")
    if int(x.ndim) < 1:
        raise ValueError(f"apply_rms_normalize requires x.ndim >= 1, got shape={x.shape}")
    if int(x.size) == 0:
        return x

    supported_dts = (mx.bfloat16, mx.float16, mx.float32)
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and int(x.shape[-1]) > 0
        and orig_dt in supported_dts
    ):
        ops = _get_rms_normalize_ops()
        fparams = mx.array([ep32], dtype=mx.float32)  # guard: allow-fp32
        return ops["fused_op"](x, fparams)

    if int(x.shape[-1]) == 1:
        fparams = mx.array(ep32, dtype=mx.float32)  # guard: allow-fp32
        return _get_cpu_rms_norm_d1_op()(x, fparams)

    def _norm_block(x_blk: Any) -> Any:
        x_f32 = x_blk if x_blk.dtype == mx.float32 else x_blk.astype(mx.float32)  # guard: allow-fp32 (RMS norm stability)
        out_f32 = x_f32 / mx.sqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + ep32)
        return out_f32 if orig_dt == mx.float32 else out_f32.astype(orig_dt)

    if x.ndim >= 2 and orig_dt != mx.float32:
        d_dim = int(x.shape[-1])
        rows = int(x.size) // d_dim
        if rows > DEFAULT_CPU_CLAMP_CHUNK_ROWS:
            x_2d = x.reshape(rows, d_dim)
            chunks = [
                _norm_block(x_2d[i : i + DEFAULT_CPU_CLAMP_CHUNK_ROWS])
                for i in range(0, rows, DEFAULT_CPU_CLAMP_CHUNK_ROWS)
            ]
            return mx.concatenate(chunks, axis=0).reshape(x.shape)

    return _norm_block(x)


def project_lora_grad_nullspace_mx(
    grad_a: Any,
    p_perp: Any,
    *,
    input_axis: Literal[0, 1] = 1,
) -> Any:
    """Project an MLX LoRA `A` gradient/weight onto `P_perp` (`input_axis=0` for `mlx_lm` `[d_in, r]`)."""
    import mlx.core as mx  # noqa: PLC0415

    orig_dt = grad_a.dtype
    g_f32 = grad_a.astype(mx.float32)  # guard: allow-fp32 (nullspace projection precision)
    p_f32 = mx.stop_gradient(p_perp.astype(mx.float32))  # guard: allow-fp32
    proj = mx.matmul(p_f32, g_f32) if input_axis == 0 else mx.matmul(g_f32, p_f32)
    return proj.astype(orig_dt)


_MLX_CLASSES: dict[str, Any] | None = None


def _build_mlx_adapter_classes() -> dict[str, Any]:
    global _MLX_CLASSES
    if _MLX_CLASSES is not None:
        return _MLX_CLASSES

    import mlx.core as mx  # noqa: PLC0415
    import mlx.nn as nn  # noqa: PLC0415

    class StationaryProudClampedAdapter(nn.Module):
        """Terminal-layer stationary PROUD subspace + mandatory hard residual norm clamp (`fs-c3tf` default)."""

        def __init__(
            self,
            p_fixed: np.ndarray,
            d_out: int,
            *,
            norm_clamp_ratio: float | None = DEFAULT_RESIDUAL_CLAMP_RATIO,
            allow_unclamped: bool = False,
        ) -> None:
            super().__init__()
            if norm_clamp_ratio is None:
                if not allow_unclamped:
                    raise ValueError(
                        "StationaryProudClampedAdapter requires norm_clamp_ratio > 0 "
                        "(unclamped PROUD failed clean retention in fs-c3tf); pass allow_unclamped=True to override"
                    )
            elif float(norm_clamp_ratio) <= 0.0:
                raise ValueError(f"norm_clamp_ratio must be > 0, got {norm_clamp_ratio}")
            p_arr = np.asarray(p_fixed, dtype=np.float32)
            if p_arr.ndim != 2:
                raise ValueError(f"p_fixed must be 2D [d_in, rank], got {p_arr.shape}")
            self.d_in = int(p_arr.shape[0])
            self.rank = int(p_arr.shape[1])
            self.d_out = int(d_out)
            self.norm_clamp_ratio = None if norm_clamp_ratio is None else float(norm_clamp_ratio)
            # Stored in a non-dict private tuple so trainable_parameters() exposes only B.
            self._frozen_basis = (mx.array(p_arr, dtype=mx.float32),)  # guard: allow-fp32
            self.B = mx.zeros((self.d_out, self.rank), dtype=mx.float32)  # guard: allow-fp32

        @property
        def P_fixed(self) -> Any:
            return self._frozen_basis[0]

        def __call__(self, u: Any, y_base: Any) -> tuple[Any, dict[str, Any]]:
            u_f32 = u.astype(mx.float32)  # guard: allow-fp32
            z = mx.matmul(u_f32, mx.stop_gradient(self.P_fixed))
            delta = mx.matmul(z, self.B.T)
            if self.norm_clamp_ratio is not None:
                delta = apply_residual_norm_clamp(delta, y_base, max_ratio=self.norm_clamp_ratio)
            return delta, {}

        def isometric_reg_sq(self) -> Any:
            """Exact PROUD isometric Frobenius penalty `||B||_F^2` (multiply by `lambda / 2`)."""
            return mx.sum(self.B * self.B)

    class NullspaceProjectedLoRAAdapter(nn.Module):
        """Zero-inference-overhead mergeable LoRA constrained to `P_perp = I - U_k U_k^T` (`fs-c3tf` Arm B1)."""

        def __init__(
            self,
            d_in: int,
            d_out: int,
            *,
            rank: int = 32,
            scale: float = 1.0,
            p_perp: np.ndarray | None = None,
            norm_clamp_ratio: float | None = None,
            seed: int = 42,
        ) -> None:
            super().__init__()
            self.d_in = int(d_in)
            self.d_out = int(d_out)
            self.rank = int(rank)
            self.scale = float(scale)
            if norm_clamp_ratio is not None and float(norm_clamp_ratio) <= 0.0:
                raise ValueError(f"norm_clamp_ratio must be > 0, got {norm_clamp_ratio}")
            self.norm_clamp_ratio = None if norm_clamp_ratio is None else float(norm_clamp_ratio)
            rng = np.random.default_rng(int(seed))
            a_init = (rng.standard_normal((self.rank, self.d_in)) / math.sqrt(float(self.d_in))).astype(np.float32)
            if p_perp is not None:
                p64 = np.asarray(p_perp, dtype=np.float64)
                if p64.shape != (self.d_in, self.d_in):
                    raise ValueError(f"p_perp shape {p64.shape} != ({self.d_in}, {self.d_in})")
                a_init = (a_init.astype(np.float64) @ p64).astype(np.float32)
                row_norms = np.linalg.norm(a_init, axis=-1, keepdims=True)
                a_init = a_init / np.maximum(row_norms, 1e-8)
                self._frozen_proj: tuple[Any, ...] = (mx.array(p_perp.astype(np.float32)),)  # guard: allow-fp32
            else:
                self._frozen_proj = ()
            self.A = mx.array(a_init, dtype=mx.float32)  # guard: allow-fp32
            self.B = mx.zeros((self.d_out, self.rank), dtype=mx.float32)  # guard: allow-fp32

        @property
        def p_perp(self) -> Any:
            return self._frozen_proj[0] if self._frozen_proj else None

        def __call__(self, u: Any, y_base: Any) -> tuple[Any, dict[str, Any]]:
            u_f32 = u.astype(mx.float32)  # guard: allow-fp32
            h = mx.matmul(u_f32, self.A.T)
            delta = mx.matmul(h, self.B.T) * self.scale
            if self.norm_clamp_ratio is not None:
                delta = apply_residual_norm_clamp(delta, y_base, max_ratio=self.norm_clamp_ratio)
            return delta, {}

        def project_grad_A(self, grad_a: Any) -> Any:
            pp = self.p_perp
            if pp is None:
                return grad_a
            return project_lora_grad_nullspace_mx(grad_a, pp, input_axis=1)

        def project_weight_A_inplace(self) -> None:
            pp = self.p_perp
            if pp is not None:
                self.A = project_lora_grad_nullspace_mx(self.A, pp, input_axis=1)

        def merged_delta_weight(self) -> Any:
            """Return dense `[d_out, d_in]` linear delta `scale * (B @ A)` for zero-overhead PEFT merging."""
            if self.norm_clamp_ratio is not None:
                raise ValueError("Cannot linearly merge NullspaceProjectedLoRAAdapter when norm_clamp_ratio is active")
            return mx.matmul(self.B, self.A) * self.scale

    class MolDisagreementClampedAdapter(nn.Module):
        """PROUD + hard `0.15x` clamp + stateless causal MoL (`arXiv:2610.09440`) KL-disagreement reserve gate."""

        def __init__(
            self,
            p_fixed: np.ndarray,
            d_out: int,
            *,
            num_groups: int = 4,
            norm_clamp_ratio: float = DEFAULT_RESIDUAL_CLAMP_RATIO,
            tau: float = 1.0,
            seed: int = 42,
        ) -> None:
            super().__init__()
            p_arr = np.asarray(p_fixed, dtype=np.float32)
            if p_arr.ndim != 2:
                raise ValueError(f"p_fixed must be 2D [d_in, rank], got {p_arr.shape}")
            if float(norm_clamp_ratio) <= 0.0:
                raise ValueError(f"norm_clamp_ratio must be > 0, got {norm_clamp_ratio}")
            self.d_in = int(p_arr.shape[0])
            raw_rank = int(p_arr.shape[1])
            self.num_groups = int(num_groups)
            if self.num_groups <= 0 or raw_rank % self.num_groups != 0:
                raise ValueError(f"rank={raw_rank} must be divisible by positive num_groups={self.num_groups}")
            self.rank = raw_rank
            self.group_dim = raw_rank // self.num_groups
            self.d_out = int(d_out)
            self.norm_clamp_ratio = float(norm_clamp_ratio)
            self.tau = float(tau)

            perm: list[int] = []
            for g in range(self.num_groups):
                perm.extend(range(g, raw_rank, self.num_groups))
            p_interleaved = p_arr[:, perm]
            self._frozen_basis = (mx.array(p_interleaved, dtype=mx.float32),)  # guard: allow-fp32
            self.B = mx.zeros((self.d_out, self.rank), dtype=mx.float32)  # guard: allow-fp32

            rng = np.random.default_rng(int(seed))
            r_scale = 0.02 / math.sqrt(float(self.d_in))
            self.w_in = mx.array(
                (rng.standard_normal((self.num_groups, self.d_in)) * r_scale).astype(np.float32)
            )  # guard: allow-fp32
            self.b_in = mx.zeros((self.num_groups,), dtype=mx.float32)  # guard: allow-fp32
            self.w_out = mx.array(
                (rng.standard_normal((self.num_groups, self.d_out)) * r_scale).astype(np.float32)
            )  # guard: allow-fp32
            self.b_out = mx.zeros((self.num_groups,), dtype=mx.float32)  # guard: allow-fp32
            self.w_beta = mx.zeros((self.d_in,), dtype=mx.float32)  # guard: allow-fp32
            self.b_beta = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
            self.w_d_raw = mx.array(0.54132485, dtype=mx.float32)  # guard: allow-fp32
            self.b_d = mx.array(-0.5, dtype=mx.float32)  # guard: allow-fp32

        @property
        def P_fixed(self) -> Any:
            return self._frozen_basis[0]

        def __call__(self, u: Any, y_base: Any) -> tuple[Any, dict[str, Any]]:
            """Compute clamped MoL residual delta and routing telemetry (`reserve_gamma`, `kl_disagreement`).

            Returns `delta_final` in `y_base.dtype` for `bfloat16`/`float32` inputs (using fused
            register-FP32 RMS normalization and residual clamping with zero full `[B, T, D]` FP32
            activation copies) and upcasts `float16` (or non-BF16/FP32) inputs to `float32` to
            prevent FP16 gradient underflow and pre-clamp overflow. Frozen `P_fixed` projection
            always executes in exact FP32 via bounded row chunks (`<= DEFAULT_CPU_CLAMP_CHUNK_ROWS`)
            to preserve Table S24 isometry (`<= 5e-4`).
            """
            # Keep native low-precision matmuls/output strictly to BF16/FP32 (FP16 overflows pre-clamp & collapses grads).
            native_dts = (mx.bfloat16, mx.float32)
            u_in = u if u.dtype in native_dts else u.astype(mx.float32)  # guard: allow-fp32 (FP16 safety)
            yb_raw = mx.stop_gradient(y_base)
            yb_in = yb_raw if yb_raw.dtype in native_dts else yb_raw.astype(mx.float32)  # guard: allow-fp32 (FP16 safety)
            u_dt = u_in.dtype
            y_dt = yb_in.dtype

            u_hat = apply_rms_normalize(u_in, eps=1e-6)
            y_hat = apply_rms_normalize(yb_in, eps=1e-6)

            w_in_dt = self.w_in if self.w_in.dtype == u_dt else self.w_in.astype(u_dt)
            w_out_dt = self.w_out if self.w_out.dtype == y_dt else self.w_out.astype(y_dt)
            w_beta_dt = self.w_beta if self.w_beta.dtype == u_dt else self.w_beta.astype(u_dt)

            logits_in = mx.matmul(u_hat, w_in_dt.T)
            if logits_in.dtype != mx.float32:
                logits_in = logits_in.astype(mx.float32)  # guard: allow-fp32 (tiny [..., G] gate logits)
            logits_in = (logits_in + self.b_in) / self.tau

            logits_out = mx.matmul(y_hat, w_out_dt.T)
            if logits_out.dtype != mx.float32:
                logits_out = logits_out.astype(mx.float32)  # guard: allow-fp32 (tiny [..., G] gate logits)
            logits_out = (logits_out + self.b_out) / self.tau

            log_p1 = logits_in - mx.logsumexp(logits_in, axis=-1, keepdims=True)
            log_p2 = logits_out - mx.logsumexp(logits_out, axis=-1, keepdims=True)
            p1 = mx.exp(log_p1)

            beta_dot = mx.matmul(u_hat, w_beta_dt[:, None])
            if beta_dot.dtype != mx.float32:
                beta_dot = beta_dot.astype(mx.float32)  # guard: allow-fp32 (tiny [..., 1] beta gate)
            beta = mx.sigmoid(beta_dot + self.b_beta)
            log_q_unnorm = (1.0 - beta) * log_p1 + beta * log_p2
            log_q = log_q_unnorm - mx.logsumexp(log_q_unnorm, axis=-1, keepdims=True)
            q = mx.exp(log_q)

            d_kl = mx.sum(p1 * (log_p1 - log_p2), axis=-1, keepdims=True)
            w_d = mx.logaddexp(mx.array(0.0, dtype=mx.float32), self.w_d_raw)  # guard: allow-fp32
            gamma = mx.sigmoid(w_d * d_kl + self.b_d)

            p_sg = mx.stop_gradient(self.P_fixed)
            if u_dt == mx.float32:
                z = mx.matmul(u_in, p_sg)
            else:
                lead_u = u_in.shape[:-1]
                d_in = int(u_in.shape[-1])
                n_rows = int(u_in.size) // d_in if d_in > 0 else 0
                if n_rows == 0:
                    z = mx.zeros((*lead_u, self.rank), dtype=mx.float32)  # guard: allow-fp32
                else:
                    u_2d = u_in.reshape(n_rows, d_in)
                    chunk_rows = DEFAULT_CPU_CLAMP_CHUNK_ROWS
                    if n_rows <= chunk_rows:
                        z_2d = mx.matmul(u_2d.astype(mx.float32), p_sg)  # guard: allow-fp32 (exact FP32 P_fixed isometry)
                    else:
                        z_chunks = [
                            mx.matmul(u_2d[i : i + chunk_rows].astype(mx.float32), p_sg)  # guard: allow-fp32 (bounded chunk FP32 P_fixed)
                            for i in range(0, n_rows, chunk_rows)
                        ]
                        z_2d = mx.concatenate(z_chunks, axis=0)
                    z = z_2d.reshape(*lead_u, self.rank)
            lead_shape = z.shape[:-1]
            z_grp = z.reshape(*lead_shape, self.num_groups, self.group_dim)
            z_routed = (z_grp * (q[..., :, None] * float(self.num_groups))).reshape(*lead_shape, self.rank)

            z_routed_dt = z_routed if z_routed.dtype == y_dt else z_routed.astype(y_dt)
            b_dt = self.B if self.B.dtype == y_dt else self.B.astype(y_dt)
            delta_raw = mx.matmul(z_routed_dt, b_dt.T)

            delta_clamped = apply_residual_norm_clamp(delta_raw, yb_in, max_ratio=self.norm_clamp_ratio)
            one_minus_gamma = 1.0 - gamma
            if one_minus_gamma.dtype != delta_clamped.dtype:
                one_minus_gamma = one_minus_gamma.astype(delta_clamped.dtype)
            delta_final = one_minus_gamma * delta_clamped
            return delta_final, {"reserve_gamma": gamma, "kl_disagreement": d_kl}

        def isometric_reg_sq(self) -> Any:
            return mx.sum(self.B * self.B)

    class ProudClampedBypassModule(nn.Module):
        """Zero-mutation clamped PROUD residual bypass wrapper around linear/quantized/MLP modules.

        Computes:
            y_base = base(x, *args, **kwargs)
            delta = (x_f32 @ P_fixed) @ B^T          (or x_f32 @ delta_w^T when only dense delta exists)
            delta = apply_residual_norm_clamp(delta, y_base, max_ratio=norm_clamp_ratio)
            return y_base + delta.astype(y_base.dtype)

        Strictly preserves 0-ULP immutability on `base.weight`, `base.scales`, and `base.biases`
        (no destructive dequantize -> add -> re-quantize RTN round-trip, and no in-place weight mutation).
        """

        def __init__(
            self,
            base: Any,
            *,
            p_fixed: Any | None = None,
            b_weight: Any | None = None,
            delta_weight: Any | None = None,
            norm_clamp_ratio: float | None = DEFAULT_RESIDUAL_CLAMP_RATIO,
        ) -> None:
            super().__init__()
            if norm_clamp_ratio is not None and float(norm_clamp_ratio) <= 0.0:
                raise ValueError(f"norm_clamp_ratio must be > 0, got {norm_clamp_ratio}")
            # Keep base module and frozen PROUD arrays in private tuples so MLX never mutates base state.
            self._base_box: tuple[Any] = (base,)
            if p_fixed is not None and b_weight is not None:
                p_mx = (
                    p_fixed
                    if isinstance(p_fixed, mx.array) and p_fixed.dtype == mx.float32
                    else mx.array(np.ascontiguousarray(p_fixed, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                )
                b_mx = (
                    b_weight
                    if isinstance(b_weight, mx.array) and b_weight.dtype == mx.float32
                    else mx.array(np.ascontiguousarray(b_weight, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                )
                self._factors: tuple[Any, ...] = (p_mx, b_mx)
                self._delta_box: tuple[Any, ...] = ()
            elif delta_weight is not None:
                d_mx = (
                    delta_weight
                    if isinstance(delta_weight, mx.array) and delta_weight.dtype == mx.float32
                    else mx.array(np.ascontiguousarray(delta_weight, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                )
                self._factors = ()
                self._delta_box = (d_mx,)
            else:
                raise ValueError("ProudClampedBypassModule requires (p_fixed, b_weight) or delta_weight")
            self.norm_clamp_ratio: float | None = None if norm_clamp_ratio is None else float(norm_clamp_ratio)

        @property
        def base(self) -> Any:
            return self._base_box[0]

        def _effective_delta_matrix(self) -> Any:
            if self._delta_box:
                return self._delta_box[0]
            p_mx, b_mx = self._factors
            return mx.matmul(b_mx, p_mx.T)

        @property
        def weight(self) -> Any:
            """Read-only weight view without mutating `base.weight`.

            For quantized modules (`nn.QuantizedLinear`), returns `base.weight` untouched (0-ULP).
            For dense `nn.Linear`, returns a non-mutating computed view `(base.weight + delta)` for
            backward compatibility with callers inspecting `.weight` while keeping `base.weight` immutable.
            """
            base = self._base_box[0]
            w_base = getattr(base, "weight", None)
            if w_base is None:
                raise AttributeError(f"{type(base).__name__} has no attribute 'weight'")
            if hasattr(base, "scales") and hasattr(base, "bits"):
                return w_base
            d_mx = self._effective_delta_matrix()
            return (w_base.astype(mx.float32) + d_mx).astype(w_base.dtype)  # guard: allow-fp32

        @property
        def bias(self) -> Any:
            return getattr(self._base_box[0], "bias", None)

        def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
            y_base = self._base_box[0](x, *args, **kwargs)
            x_f32 = x.astype(mx.float32)  # guard: allow-fp32
            if self._factors:
                p_mx, b_mx = self._factors
                z = mx.matmul(x_f32, mx.stop_gradient(p_mx))
                delta = mx.matmul(z, mx.stop_gradient(b_mx).T)
            else:
                delta = mx.matmul(x_f32, mx.stop_gradient(self._delta_box[0]).T)
            if self.norm_clamp_ratio is not None:
                delta = apply_residual_norm_clamp(delta, y_base, max_ratio=self.norm_clamp_ratio)
            return y_base + delta.astype(y_base.dtype)

    _MLX_CLASSES = {
        "StationaryProudClampedAdapter": StationaryProudClampedAdapter,
        "NullspaceProjectedLoRAAdapter": NullspaceProjectedLoRAAdapter,
        "MolDisagreementClampedAdapter": MolDisagreementClampedAdapter,
        "ProudClampedBypassModule": ProudClampedBypassModule,
    }
    return _MLX_CLASSES


def __getattr__(name: str) -> Any:
    if name in (
        "StationaryProudClampedAdapter",
        "NullspaceProjectedLoRAAdapter",
        "MolDisagreementClampedAdapter",
        "ProudClampedBypassModule",
    ):
        return _build_mlx_adapter_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# PROUD Inference Loader (`proud_basis.npz`) & Batch-Scoped Reversible Hot-Swap (`fs-bdfx`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProudAdapterPayload:
    """Pure-NumPy deserialized `proud_basis.npz` adapter bundle (zero MLX import required)."""

    adapter_id: str
    deltas: dict[str, np.ndarray]  # target key -> dense [d_out, d_in] float32 delta (or B @ P_fixed^T)
    p_fixed: dict[str, np.ndarray] = field(default_factory=dict)
    b_weights: dict[str, np.ndarray] = field(default_factory=dict)
    norm_clamp_ratio: float | None = DEFAULT_RESIDUAL_CLAMP_RATIO
    metadata: dict[str, Any] = field(default_factory=dict)


def save_proud_adapter_npz(
    path: str | Path,
    *,
    p_fixed: Mapping[str, np.ndarray],
    b_weights: Mapping[str, np.ndarray],
    adapter_id: str = "proud_v1",
    norm_clamp_ratio: float | None = DEFAULT_RESIDUAL_CLAMP_RATIO,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save PROUD adapter factors `(P_fixed [d_in, r], B [d_out, r])` into a portable `proud_basis.npz`."""
    dest = Path(path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    keys = sorted(set(p_fixed.keys()) | set(b_weights.keys()))
    if not keys:
        raise ValueError("save_proud_adapter_npz requires at least one target key")
    for k in keys:
        if k not in p_fixed or k not in b_weights:
            raise ValueError(f"Target key {k!r} must exist in both p_fixed and b_weights")
        p_arr = np.ascontiguousarray(np.asarray(p_fixed[k], dtype=np.float32))
        b_arr = np.ascontiguousarray(np.asarray(b_weights[k], dtype=np.float32))
        if p_arr.ndim != 2 or b_arr.ndim != 2 or p_arr.shape[1] != b_arr.shape[1]:
            raise ValueError(f"Incompatible PROUD shapes for {k!r}: P={p_arr.shape}, B={b_arr.shape}")
        arrays[f"P__{k}"] = p_arr
        arrays[f"B__{k}"] = b_arr
    meta_obj: dict[str, Any] = {
        "schema": "fast-silicon-proud-basis-v1",
        "adapter_id": str(adapter_id),
        "target_keys": keys,
        "norm_clamp_ratio": None if norm_clamp_ratio is None else float(norm_clamp_ratio),
        **(dict(metadata) if metadata is not None else {}),
    }
    arrays["__meta_json__"] = np.array(json.dumps(meta_obj, sort_keys=True), dtype=np.str_)
    np.savez(dest, **arrays)
    return dest


def load_proud_adapter_npz(path: str | Path) -> ProudAdapterPayload:
    """Load a `proud_basis.npz` file on pure CPU and materialize exact FP32 linear deltas `B @ P^T`."""
    src = Path(path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"PROUD basis file not found: {src}")
    with np.load(src, allow_pickle=False) as raw:
        meta: dict[str, Any] = {}
        if "__meta_json__" in raw:
            meta = json.loads(str(raw["__meta_json__"].item()))
        p_map: dict[str, np.ndarray] = {}
        b_map: dict[str, np.ndarray] = {}
        deltas: dict[str, np.ndarray] = {}
        for k in raw.files:
            if k.startswith("P__"):
                p_map[k[3:]] = np.ascontiguousarray(raw[k], dtype=np.float32)
            elif k.startswith("B__"):
                b_map[k[3:]] = np.ascontiguousarray(raw[k], dtype=np.float32)
            elif k.startswith("delta__"):
                deltas[k[7:]] = np.ascontiguousarray(raw[k], dtype=np.float32)
        if not p_map and "P_fixed" in raw and "B" in raw:
            p_map["default"] = np.ascontiguousarray(raw["P_fixed"], dtype=np.float32)
            b_map["default"] = np.ascontiguousarray(raw["B"], dtype=np.float32)
        for tgt, p_arr in p_map.items():
            if tgt not in b_map:
                raise ValueError(f"Missing B__{tgt} matching P__{tgt} in {src}")
            b_arr = b_map[tgt]
            if p_arr.ndim != 2 or b_arr.ndim != 2 or p_arr.shape[1] != b_arr.shape[1]:
                raise ValueError(f"Mismatched PROUD rank for {tgt!r}: P={p_arr.shape}, B={b_arr.shape}")
            deltas[tgt] = np.ascontiguousarray(b_arr @ p_arr.T, dtype=np.float32)
        if not deltas:
            raise ValueError(f"No PROUD adapter tensors found in {src}")
        return ProudAdapterPayload(
            adapter_id=str(meta.get("adapter_id", src.stem)),
            deltas=deltas,
            p_fixed=p_map,
            b_weights=b_map,
            norm_clamp_ratio=meta.get("norm_clamp_ratio", DEFAULT_RESIDUAL_CLAMP_RATIO),
            metadata=meta,
        )


def _resolve_model_target_single(root: Any, target_key: str) -> tuple[Any, str | int] | None:
    if target_key.startswith("l") and "_" in target_key:
        head, tail = target_key.split("_", 1)
        if head[1:].isdigit() and hasattr(root, "layers"):
            idx = int(head[1:])
            layers = root.layers
            if 0 <= idx < len(layers):
                layer = layers[idx]
                if isinstance(layer, Mapping) and tail in layer:
                    return layer, tail
                if hasattr(layer, tail):
                    return layer, tail
    cur: Any = root
    parts = target_key.split(".")
    for p in parts[:-1]:
        if isinstance(cur, (list, tuple)) and p.isdigit():
            idx = int(p)
            if not (0 <= idx < len(cur)):
                return None
            cur = cur[idx]
        elif isinstance(cur, Mapping) and p in cur:
            cur = cur[p]
        elif hasattr(cur, p):
            cur = getattr(cur, p)
        else:
            return None
    last = parts[-1]
    if isinstance(cur, Mapping) and last in cur:
        return cur, last
    if hasattr(cur, last):
        return cur, last
    return None


def _resolve_model_target(model: Any, target_key: str) -> tuple[Any, str | int] | None:
    """Resolve dotted/dict path (e.g. `layers.0.o_proj`, `layers.34.mlp`, or `l0_o_proj`) to `(parent, attr_or_key)`."""
    found = _resolve_model_target_single(model, target_key)
    if found is not None:
        return found
    for attr_chain in (("model",), ("language_model", "model"), ("language_model",)):
        sub: Any = model
        for attr in attr_chain:
            sub = getattr(sub, attr, None)
            if sub is None:
                break
        if sub is not None and sub is not model:
            found = _resolve_model_target_single(sub, target_key)
            if found is not None:
                return found
    return None


class ProudAdapterRuntime:
    """Reversible batch-scoped `proud_basis.npz` clamped residual bypass manager (0-ULP base immutability)."""

    def __init__(self, model: Any, payload: ProudAdapterPayload) -> None:
        self._model = model
        self.payload = payload
        self._saved: list[tuple[Any, str | int, Any, bool]] = []
        self._mlx_cache: dict[str, tuple[Any | None, Any | None, Any | None]] = {}
        self._is_merged: bool = False

    @property
    def is_merged(self) -> bool:
        return self._is_merged

    @property
    def adapter_id(self) -> str:
        return self.payload.adapter_id

    def _get_mlx_factors(self, key: str, delta_np: np.ndarray) -> tuple[Any | None, Any | None, Any | None]:
        cached = self._mlx_cache.get(key)
        if cached is not None:
            return cached
        import mlx.core as mx  # noqa: PLC0415

        p_np = self.payload.p_fixed.get(key)
        b_np = self.payload.b_weights.get(key)
        if p_np is not None and b_np is not None:
            p_mx = mx.array(np.ascontiguousarray(p_np, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
            b_mx = mx.array(np.ascontiguousarray(b_np, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
            entry: tuple[Any | None, Any | None, Any | None] = (p_mx, b_mx, None)
        else:
            d_mx = mx.array(np.ascontiguousarray(delta_np, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
            entry = (None, None, d_mx)
        self._mlx_cache[key] = entry
        return entry

    def merge_for_batch(self) -> int:
        """Install zero-mutation clamped PROUD bypass wrappers on matching target modules; returns count wrapped."""
        if self._is_merged:
            return len(self._saved)
        saved: list[tuple[Any, str | int, Any, bool]] = []
        bypass_cls: Any | None = None
        for key, delta_np in self.payload.deltas.items():
            loc = _resolve_model_target(self._model, key)
            if loc is None:
                continue
            parent, slot = loc
            is_mapping_slot = isinstance(parent, dict) and slot in parent
            mod = parent[slot] if is_mapping_slot else getattr(parent, str(slot))
            if isinstance(mod, np.ndarray):
                orig = mod.copy()
                updated = (mod.astype(np.float32) + delta_np).astype(mod.dtype)
                if is_mapping_slot:
                    parent[slot] = updated
                else:
                    setattr(parent, str(slot), updated)
                saved.append((parent, slot, orig, is_mapping_slot))
            elif (not callable(mod)) and hasattr(mod, "weight") and isinstance(mod.weight, np.ndarray):
                w_orig = mod.weight
                mod.weight = (w_orig.astype(np.float32) + delta_np).astype(w_orig.dtype)
                saved.append((mod, "weight", w_orig.copy(), False))
            elif callable(mod):
                if bypass_cls is None:
                    bypass_cls = _build_mlx_adapter_classes()["ProudClampedBypassModule"]
                p_mx, b_mx, d_mx = self._get_mlx_factors(key, delta_np)
                wrapper = bypass_cls(
                    mod,
                    p_fixed=p_mx,
                    b_weight=b_mx,
                    delta_weight=d_mx,
                    norm_clamp_ratio=self.payload.norm_clamp_ratio,
                )
                if is_mapping_slot:
                    parent[slot] = wrapper
                else:
                    setattr(parent, str(slot), wrapper)
                saved.append((parent, slot, mod, is_mapping_slot))
        self._saved = saved
        self._is_merged = True
        return len(saved)

    def unmerge_after_batch(self) -> int:
        """Unwrap bypass modules and restore exact 0-ULP original modules/tensors after a batch completes."""
        if not self._is_merged:
            return 0
        restored = 0
        for parent, slot, orig, is_mapping_slot in reversed(self._saved):
            if is_mapping_slot and isinstance(parent, dict):
                parent[slot] = orig
            else:
                setattr(parent, str(slot), orig)
            restored += 1
        self._saved = []
        self._is_merged = False
        return restored

    @contextmanager
    def batch_scope(self, *, enabled: bool = True) -> Iterator[int]:
        """Context manager applying reversible PROUD deltas strictly for one batch."""
        if not enabled:
            yield 0
            return
        n = self.merge_for_batch()
        try:
            yield n
        finally:
            self.unmerge_after_batch()


# ---------------------------------------------------------------------------
# Unified OOD / Anchor-Replay Early-Abort Training Guard (`fs-bdfx`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OodGuardDecision:
    """Audit decision returned by `OodEarlyAbortGuard.check_step(...)`."""

    step: int
    should_abort: bool
    reason: str
    ood_drop: float | None = None
    anchor_loss_ratio: float | None = None


class OodForgettingAbortError(RuntimeError):
    """Raised when `OodEarlyAbortGuard` aborts fine-tuning due to OOD or anchor-replay forgetting."""

    def __init__(self, decision: OodGuardDecision) -> None:
        self.decision = decision
        super().__init__(
            f"OOD early-abort at step {decision.step}: {decision.reason} "
            f"(ood_drop={decision.ood_drop}, anchor_loss_ratio={decision.anchor_loss_ratio})"
        )


class OodEarlyAbortGuard:
    """Unified OOD / anchor-replay early-abort training guard (`fs-bdfx`).

    Prevents silent narrow-SFT forgetting by aborting training when either:
      1. Held-out OOD accuracy drops more than `max_ood_drop` below `baseline_ood_score`, or
      2. Clean anchor-replay loss exceeds `max_anchor_loss_ratio * baseline_anchor_loss`
         for `patience` consecutive evaluations.
    """

    def __init__(
        self,
        *,
        baseline_ood_score: float | None = None,
        baseline_anchor_loss: float | None = None,
        max_ood_drop: float = 0.02,
        max_anchor_loss_ratio: float = 1.35,
        patience: int = 1,
        raise_on_abort: bool = False,
    ) -> None:
        if max_ood_drop < 0.0:
            raise ValueError(f"max_ood_drop must be >= 0, got {max_ood_drop}")
        if max_anchor_loss_ratio <= 1.0:
            raise ValueError(f"max_anchor_loss_ratio must be > 1.0, got {max_anchor_loss_ratio}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.baseline_ood_score: float | None = (
            None if baseline_ood_score is None else float(baseline_ood_score)
        )
        self.baseline_anchor_loss: float | None = (
            None if baseline_anchor_loss is None else float(baseline_anchor_loss)
        )
        self.max_ood_drop: float = float(max_ood_drop)
        self.max_anchor_loss_ratio: float = float(max_anchor_loss_ratio)
        self.patience: int = int(patience)
        self.raise_on_abort: bool = bool(raise_on_abort)
        self._bad_streak: int = 0
        self.history: list[OodGuardDecision] = []

    def check_step(
        self,
        step: int,
        *,
        ood_score: float | None = None,
        anchor_loss: float | None = None,
    ) -> OodGuardDecision:
        if ood_score is not None and self.baseline_ood_score is None:
            self.baseline_ood_score = float(ood_score)
        if anchor_loss is not None and self.baseline_anchor_loss is None:
            self.baseline_anchor_loss = max(float(anchor_loss), 1e-8)

        ood_drop: float | None = None
        anchor_ratio: float | None = None
        reasons: list[str] = []

        if ood_score is not None and self.baseline_ood_score is not None:
            ood_drop = float(self.baseline_ood_score) - float(ood_score)
            if ood_drop > self.max_ood_drop:
                reasons.append(f"ood_drop={ood_drop:.4f}>{self.max_ood_drop:.4f}")

        if anchor_loss is not None and self.baseline_anchor_loss is not None:
            anchor_ratio = float(anchor_loss) / max(float(self.baseline_anchor_loss), 1e-8)
            if anchor_ratio > self.max_anchor_loss_ratio:
                reasons.append(f"anchor_loss_ratio={anchor_ratio:.3f}>{self.max_anchor_loss_ratio:.3f}")

        if reasons:
            self._bad_streak += 1
        else:
            self._bad_streak = 0

        should_abort = self._bad_streak >= self.patience and bool(reasons)
        dec = OodGuardDecision(
            step=int(step),
            should_abort=should_abort,
            reason="; ".join(reasons) if reasons else "ok",
            ood_drop=ood_drop,
            anchor_loss_ratio=anchor_ratio,
        )
        self.history.append(dec)
        if should_abort and self.raise_on_abort:
            raise OodForgettingAbortError(dec)
        return dec
