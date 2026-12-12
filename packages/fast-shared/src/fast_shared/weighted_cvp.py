"""Diagonal-H_ii Weighted CVP & Lattice-Matched Energy-Stratified Grouping (`ESG_d`).

Self-contained zero-MLX-at-import-time encoder & shared utilities promoted from ticket
``fs-gsny`` for both 8D ``E_8`` (``E8-2b`` / ``E8-3b``) and 32D ``L_5`` (``L5-R4 + sub-gain``),
emitting exact unmodified bit-packed wire formats decoded directly by unmodified
``fast_shared.e8_lattice.gather_qmm_e8`` / ``gather_qmm_e8_cl1152`` and
``fast_shared.l5_metal.gather_qmm_l5``:

  1. ``validate_h_diag`` — fail-closed 1D finite non-negative diagonal curvature
     validation with safe epsilon floor and optional ``H_ii + damp * mean(H_ii)``
     calibration damping, returning contiguous ``float32``.
  2. ``normalize_h_diag_blocks`` — exact per-lattice-vector (``om_cvp``) and
     per-group (``om_ev``) mean-1 normalization shared by E8 (``vec_dim=8``)
     and L5 (``vec_dim=32``) weighted CVP encoders.
  3. ``compute_esg_permutation`` — exact SAGE Energy-Stratified Grouping
     (``ESG_d``: sorts channels by descending ``h_diag`` and stratifies across
     ``block_dim`` energy tiers so each ``block_dim``-D lattice vector spans all
     curvature tiers, maximizing intra-vector anisotropy for weighted CVP).
  4. ``apply_swiglu_esg_permutation`` — exact zero-runtime-cost offline SwiGLU
     intermediate-channel permutation (``w_gate[..., perm, :]``,
     ``w_up[..., perm, :]``, ``w_down[..., :, perm]``, ``h_diag_down[perm]``)
     preserving ``(SiLU(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T`` identically.
  5. ``weighted_group_scale`` — exact closed-form ``H_ii``-weighted optimal group
     gain ``sum(h * w * q) / sum(h * q^2)`` with safe unweighted fallback.
  6. ``select_fwht_vs_zero_fwht`` — per-layer adaptive zero-FWHT gate helper
     dropping runtime ``FWHT-64`` whenever zero-FWHT weighted CVP beats or
     matches ``FWHT-64`` on ``H_ii``-weighted error.
  7. ``WeightedHDiagAccumulator`` — streaming ``O(K)``-RAM ``mean(x^2)``
     accumulator supporting both NumPy arrays and lazy MLX arrays without
     importing ``mlx`` at module import time.
  8. ``quantize_e8_weighted_cvp`` — zero-FWHT diagonal-``H_ii`` weighted E8-2b /
     E8-3b encoder (exact CPU NumPy + 1-pass lazy Metal GPU kernel) with opt-in
     ``ESG_8`` (default ``False`` / natural order for E8-2b, opt-in ``True`` for
     E8-3b SwiGLU ``down_proj``).
  9. ``quantize_e8_2b_wc1_c_weighted`` — stacked zero-FWHT diagonal-``H_ii``
     weighted E8-2b ``WC1_C`` encoder (``bits=2`` ONLY; exact O(8) weighted
     warped ``D_8`` parity-flip + signed FP16 ``scales[g]`` bit-15 mirrored
     shift, zero ``0x8000`` scales, exact CPU NumPy + 1-pass lazy Metal GPU).
  10. ``quantize_l5_r4_weighted_cvp`` — zero-FWHT diagonal-``H_ii`` weighted
     L5-R4 + 6-bit sub-gain encoder (exact Plotkin-Dumer ``B2_4x2`` CPU NumPy +
     1-pass lazy Metal GPU kernel) emitting exact ``3.000 bpw`` fused-g64
     ``uint32`` weights with opt-in ``ESG_32``.
  11. ``quantize_l5_weighted_cvp_stacked`` — stacked zero-FWHT diagonal-``H_ii``
     weighted ``L5-R4`` / ``L5-R5`` + ``w3[15]`` dual-grid encoder (``s0 >= 0``,
     ``gauge_mode="rms"``, exact CPU NumPy + 1-pass lazy Metal GPU kernel).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import sys
from typing import Any

import numpy as np

DEFAULT_H_DIAG_EPS: float = 1e-12
DEFAULT_H_DIAG_DAMP_RATIO: float = 1e-2

_E8_DIM: int = 8
_E8_GROUP_SIZE: int = 64
_L5_DIM: int = 32
_L5_GROUP_SIZE: int = 64

# Promoted E8-2b WC1_C scalar parameters (duplicated here so weighted_cvp stays zero-MLX on CPU).
_E8_2B_WC1_C_CB1: float = 1.75
_E8_2B_WC1_C_SHIFT_OFFSET: float = 0.15625
_E8_2B_WC1_C_SHIFT0: float = -1.78125  # -0.5 * (1.0 + 1.75 + 0.5) - 0.15625
_E8_2B_WC1_C_SPAN_RATIO: float = 3.25 / 3.5

# Standard Euclidean Sabin-Gray alpha grids (matching e8_lattice / l5_lattice defaults).
_STD_E8_ALPHA_GRID_2B: tuple[float, ...] = (0.75, 0.85, 0.95, 1.05, 1.15, 1.25)
_STD_E8_ALPHA_GRID_3B: tuple[float, ...] = (1.45, 1.60, 1.75, 1.90, 2.05, 2.20)
_STD_L5_ALPHA_GRID_R4: tuple[float, ...] = (2.80, 3.15, 3.50, 3.85, 4.20, 4.60)
_STD_L5_ALPHA_GRID_R5: tuple[float, ...] = (5.00, 5.60, 6.20, 7.00, 7.80, 8.80)

# Empirically calibrated wide Sabin-Gray radial alpha grids for zero-FWHT weighted CVP (fs-gsny / fs-kg14).
DEFAULT_WEIGHTED_E8_ALPHA_GRID_2B: tuple[float, ...] = (
    0.30,
    0.42,
    0.55,
    0.65,
    0.75,
    0.85,
    0.95,
    1.05,
    1.15,
    1.25,
    1.45,
    1.70,
)
DEFAULT_WEIGHTED_E8_ALPHA_GRID_3B: tuple[float, ...] = (
    0.60,
    0.85,
    1.10,
    1.30,
    1.45,
    1.60,
    1.75,
    1.90,
    2.05,
    2.20,
    2.50,
    2.90,
)
DEFAULT_WEIGHTED_L5_ALPHA_GRID_R4: tuple[float, ...] = (
    1.20,
    1.60,
    2.00,
    2.45,
    2.80,
    3.15,
    3.50,
    3.85,
    4.20,
    4.60,
    5.20,
    6.00,
)
DEFAULT_WEIGHTED_L5_ALPHA_GRID_R5: tuple[float, ...] = (
    2.40,
    3.20,
    4.00,
    4.60,
    5.00,
    5.60,
    6.20,
    7.00,
    7.80,
    8.80,
    10.00,
    11.50,
)

# Lazily populated caches (strictly zero MLX import at module load time).
_POPCOUNT_LUT8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_IDX32_U32: np.ndarray = np.arange(_L5_DIM, dtype=np.uint32)
_SHIFTS8_U8: np.ndarray = np.arange(8, dtype=np.uint8)[:, None]
_SHIFTS8_U8.setflags(write=False)
_ANF_BIT_POS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 3, 5, 9, 17, 6, 10, 18, 12, 20, 24)
_ANF_MSG_LUTS_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_L5_PLOTKIN_TABLES_CACHE: dict[str, np.ndarray] | None = None
_E8_W_METAL_KERNELS: dict[int, Any] = {}
_E8_WC1C_W_METAL_KERNEL: Any = None
_L5_W_METAL_KERNELS: dict[tuple[bool, int], Any] = {}
_L5_STACKED_METAL_KERNELS: dict[tuple[int, bool, bool, bool, int], Any] = {}


# ---------------------------------------------------------------------------
# 1. Lazy MLX Interop Helpers (Zero Eager MLX Import)
# ---------------------------------------------------------------------------


def _get_loaded_mlx_core() -> Any | None:
    """Return ``mlx.core`` ONLY if already imported by the caller (zero eager import)."""
    return sys.modules.get("mlx.core")


def _is_mlx_array(x: Any) -> bool:
    mx_mod = _get_loaded_mlx_core()
    return mx_mod is not None and isinstance(x, mx_mod.array)


def _metal_active_if_loaded() -> bool:
    mx_mod = _get_loaded_mlx_core()
    if mx_mod is None:
        return False
    return bool(mx_mod.default_device() == mx_mod.gpu and mx_mod.metal.is_available())


def _validate_real_scalar(val: Any, name: str) -> float:
    """Validate a finite real scalar (rejecting bool, complex, 0-D ndarrays, strings, None)."""
    if not isinstance(val, (int, float, np.integer, np.floating)) or isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    return out


def _validate_alpha_grid(alpha_grid: Any) -> tuple[float, ...]:
    """Validate a non-empty sequence of finite real scale alphas."""
    vals = tuple(_validate_real_scalar(a, "alpha_grid element") for a in alpha_grid)
    if not vals:
        raise ValueError("alpha_grid must be non-empty")
    return vals


def _to_numpy_f64(arr: Any) -> np.ndarray:
    """Convert a NumPy array, sequence, or already-loaded MLX array to ``float64``."""
    mx_mod = _get_loaded_mlx_core()
    if mx_mod is not None and isinstance(arr, mx_mod.array):
        if arr.dtype == mx_mod.bool_ or arr.dtype == mx_mod.complex64:
            raise ValueError("Expected a real numeric array (bool and complex are not supported)")
        arr_f32 = arr.astype(mx_mod.float32)  # guard: allow-fp32
        mx_mod.eval(arr_f32)  # guard: allow-eval
        return np.asarray(arr_f32, dtype=np.float64)
    raw = np.asarray(arr)
    if raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"Expected a real numeric array, got dtype {raw.dtype}")
    return np.asarray(raw, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Shared Curvature Validation, ESG_d Permutation, Scale & Gate Helpers
# ---------------------------------------------------------------------------


def validate_h_diag(
    h_diag: Any,
    K: int,
    *,
    eps: float = DEFAULT_H_DIAG_EPS,
    damp_ratio: float = 0.0,
) -> np.ndarray:
    """Fail-closed validation of diagonal curvature ``h_diag`` -> contiguous ``float32[K]``.

    Checks:
      - ``K`` is a positive integer.
      - ``h_diag`` is 1D with exact length ``K``.
      - All elements are finite and non-negative (``>= 0``).
      - ``eps > 0`` and ``damp_ratio >= 0`` are finite.

    Applies optional calibration ridge floor ``h + damp_ratio * mean(h)`` when
    ``damp_ratio > 0``, followed by a safe lower floor ``max(h, eps)`` so all-zero
    or underflowing channels never produce ``0/0`` or NaN scales.
    """
    k_dim = int(K)
    if k_dim <= 0:
        raise ValueError(f"K must be a positive integer, got {K!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    damp_f = float(damp_ratio)
    if not math.isfinite(damp_f) or damp_f < 0.0:
        raise ValueError(f"damp_ratio must be finite and >= 0, got {damp_ratio!r}")

    h_arr = _to_numpy_f64(h_diag)
    if h_arr.ndim != 1 or h_arr.shape[0] != k_dim:
        raise ValueError(f"Expected 1D h_diag of length K={k_dim}, got shape {h_arr.shape}")
    if not bool(np.all(np.isfinite(h_arr))):
        raise ValueError("h_diag must contain only finite values (found NaN or Inf)")
    if bool(np.any(h_arr < 0.0)):
        min_val = float(np.min(h_arr))
        raise ValueError(f"h_diag must be non-negative, got minimum value {min_val}")

    mean_h = float(np.mean(h_arr))
    if damp_f > 0.0 and mean_h > 0.0:
        h_arr = h_arr + (damp_f * mean_h)

    h_floored = np.maximum(h_arr, eps_f)
    if float(np.max(h_floored)) > float(np.finfo(np.float32).max):
        raise ValueError("h_diag overflows float32 representation")
    h_f32 = np.ascontiguousarray(h_floored, dtype=np.float32)
    if not bool(np.all(np.isfinite(h_f32))):
        raise ValueError("h_diag overflows float32 representation")
    eps_f32 = np.float32(max(eps_f, float(np.finfo(np.float32).tiny)))
    if bool(np.any(h_f32 < eps_f32)):
        h_f32 = np.ascontiguousarray(np.maximum(h_f32, eps_f32), dtype=np.float32)
    return h_f32


def normalize_h_diag_blocks(
    h_diag: Any,
    *,
    group_size: int = 64,
    vec_dim: int = 8,
    eps: float = DEFAULT_H_DIAG_EPS,
    damp_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean-1 normalized ``(om_cvp, om_ev)`` diagonal weight tensors in ``float64``.

    Shapes:
      ``om_cvp``: ``(K // group_size, group_size // vec_dim, vec_dim)`` — mean 1 per
      ``vec_dim``-D lattice vector (scale-invariant CVP parity & coset weights).
      ``om_ev``:  ``(K // group_size, group_size // vec_dim, vec_dim)`` — mean 1 per
      ``group_size`` group (scale-invariant weighted RMS, gain, and alpha-selection weights).
    """
    g_sz = int(group_size)
    v_dim = int(vec_dim)
    if g_sz <= 0 or v_dim <= 0 or g_sz % v_dim != 0:
        raise ValueError(
            f"group_size={group_size} must be a positive multiple of vec_dim={vec_dim}"
        )
    raw = _to_numpy_f64(h_diag)
    if raw.ndim != 1 or raw.shape[0] == 0:
        raise ValueError(f"Expected non-empty 1D h_diag, got shape {raw.shape}")
    k_dim = int(raw.shape[0])
    if k_dim % g_sz != 0:
        raise ValueError(f"h_diag length K={k_dim} must be divisible by group_size={g_sz}")

    h_valid = validate_h_diag(raw, k_dim, eps=eps, damp_ratio=damp_ratio).astype(np.float64)
    num_groups = k_dim // g_sz
    vecs_per_group = g_sz // v_dim
    h_blk = h_valid.reshape(num_groups, vecs_per_group, v_dim)

    om_cvp = h_blk / np.maximum(np.mean(h_blk, axis=-1, keepdims=True), 1e-30)
    om_ev = h_blk / np.maximum(np.mean(h_blk, axis=(1, 2), keepdims=True), 1e-30)
    return (
        np.ascontiguousarray(om_cvp, dtype=np.float64),
        np.ascontiguousarray(om_ev, dtype=np.float64),
    )


def compute_esg_permutation(
    h_diag: Any,
    block_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact SAGE Energy-Stratified Grouping (``ESG_d``) permutation ``(perm, inv_perm)``.

    Sorts channels by descending ``h_diag`` (stable deterministic tie-breaking), partitions
    the sorted indices into ``block_dim`` energy tiers of length ``K // block_dim``, and
    interleaves one channel from each tier into every ``block_dim``-D lattice vector:
      ``perm = argsort(-h_diag, kind="stable").reshape(block_dim, K // block_dim).T.reshape(-1)``

    Use ``block_dim=8`` for 8D ``E_8`` (``E8-3b``) and ``block_dim=32`` for 32D ``L_5``
    (``L5-R4``). Per ``fs-gsny``, tier-matched ``ESG_d`` maximizes intra-vector curvature
    anisotropy so weighted CVP reallocates precision from low-curvature to high-curvature
    coordinates (unlike monotone Energy-Grouped ``EG``, which collapses anisotropy).

    Returns ``(perm, inv_perm)`` as contiguous ``int64[K]`` arrays satisfying
    ``perm[inv_perm] == arange(K)`` and ``inv_perm[perm] == arange(K)``.
    """
    b_dim = int(block_dim)
    if b_dim <= 0:
        raise ValueError(f"block_dim must be >= 1, got {block_dim!r}")
    raw = _to_numpy_f64(h_diag)
    if raw.ndim != 1 or raw.shape[0] == 0:
        raise ValueError(f"Expected non-empty 1D h_diag, got shape {raw.shape}")
    k_dim = int(raw.shape[0])
    if k_dim % b_dim != 0:
        raise ValueError(f"h_diag length K={k_dim} must be divisible by block_dim={b_dim}")

    h_valid = validate_h_diag(raw, k_dim)
    order = np.argsort(-h_valid.astype(np.float64), kind="stable").astype(np.int64)
    perm = np.ascontiguousarray(
        order.reshape(b_dim, k_dim // b_dim).T.reshape(k_dim), dtype=np.int64
    )
    inv_perm = np.empty(k_dim, dtype=np.int64)
    inv_perm[perm] = np.arange(k_dim, dtype=np.int64)
    return perm, inv_perm


def apply_swiglu_esg_permutation(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    h_diag_down: Any,
    *,
    block_dim: int = 8,
    return_perm: bool = False,
) -> tuple[Any, ...]:
    """Apply exact zero-runtime-cost ``ESG_d`` permutation to SwiGLU MLP weights.

    Permutes intermediate channels identically across ``w_gate``, ``w_up``, ``w_down``,
    and ``h_diag_down``:
      - 2D dense MLP: ``w_gate[perm, :]``, ``w_up[perm, :]``, ``w_down[:, perm]``
      - 3D MoE MLP:   ``w_gate[:, perm, :]``, ``w_up[:, perm, :]``, ``w_down[:, :, perm]``
      - Curvature:    ``h_diag_down[perm]``

    Strictly preserves ``(SiLU(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T`` with zero
    runtime ops. Supports both NumPy arrays and already-loaded MLX arrays (without
    importing ``mlx`` eagerly).

    Returns ``(w_gate_p, w_up_p, w_down_p, h_diag_p)`` by default, or
    ``(w_gate_p, w_up_p, w_down_p, h_diag_p, perm, inv_perm)`` if ``return_perm=True``.
    """
    mx_mod = _get_loaded_mlx_core()
    is_mlx = (
        mx_mod is not None
        and isinstance(w_gate, mx_mod.array)
        and isinstance(w_up, mx_mod.array)
        and isinstance(w_down, mx_mod.array)
    )
    if mx_mod is not None and not is_mlx and any(
        isinstance(t, mx_mod.array) for t in (w_gate, w_up, w_down)
    ):
        raise TypeError("w_gate, w_up, and w_down must all be NumPy arrays or all be MLX arrays")

    if is_mlx:
        g_shape = tuple(int(d) for d in w_gate.shape)
        u_shape = tuple(int(d) for d in w_up.shape)
        d_shape = tuple(int(d) for d in w_down.shape)
    else:
        w_gate = np.asarray(w_gate)
        w_up = np.asarray(w_up)
        w_down = np.asarray(w_down)
        g_shape = w_gate.shape
        u_shape = w_up.shape
        d_shape = w_down.shape

    if len(g_shape) not in (2, 3) or len(u_shape) != len(g_shape) or len(d_shape) != len(g_shape):
        raise ValueError(
            f"Expected matching 2D or 3D tensors, got gate={g_shape}, up={u_shape}, down={d_shape}"
        )
    if g_shape != u_shape:
        raise ValueError(f"w_gate shape {g_shape} must match w_up shape {u_shape}")
    if len(g_shape) == 3 and g_shape[0] != d_shape[0]:
        raise ValueError(f"Expert count mismatch: gate/up E={g_shape[0]} vs down E={d_shape[0]}")

    inter_dim = g_shape[-2]
    if d_shape[-1] != inter_dim:
        raise ValueError(
            f"Intermediate dim mismatch: gate/up out={inter_dim} vs down in={d_shape[-1]}"
        )

    h_valid = validate_h_diag(h_diag_down, inter_dim)
    perm, inv_perm = compute_esg_permutation(h_valid, block_dim)
    h_perm = np.ascontiguousarray(h_valid[perm], dtype=np.float32)

    if is_mlx:
        assert mx_mod is not None
        pi_mx = mx_mod.array(perm.astype(np.int32))
        w_gate_p = mx_mod.take(w_gate, pi_mx, axis=-2)
        w_up_p = mx_mod.take(w_up, pi_mx, axis=-2)
        w_down_p = mx_mod.take(w_down, pi_mx, axis=-1)
    else:
        w_gate_p = np.ascontiguousarray(np.take(w_gate, perm, axis=-2))
        w_up_p = np.ascontiguousarray(np.take(w_up, perm, axis=-2))
        w_down_p = np.ascontiguousarray(np.take(w_down, perm, axis=-1))

    if return_perm:
        return w_gate_p, w_up_p, w_down_p, h_perm, perm, inv_perm
    return w_gate_p, w_up_p, w_down_p, h_perm


def weighted_group_scale(
    w_grp: Any,
    q_grp: Any,
    h_grp: Any,
    *,
    axis: int | tuple[int, ...] = -1,
    min_denom: float = 1e-12,
    clamp_f16: bool = False,
) -> np.ndarray | np.float64 | np.float16:
    """Exact closed-form ``H_ii``-weighted optimal group scale ``sum(h * w * q) / sum(h * q^2)``.

    Falls back safely to unweighted ``sum(w * q) / sum(q^2)`` whenever the weighted
    denominator ``<= min_denom``, and to ``0.0`` if the unweighted denominator also
    ``<= min_denom``.
    """
    min_d = float(min_denom)
    if not math.isfinite(min_d) or min_d <= 0.0:
        raise ValueError(f"min_denom must be finite and > 0, got {min_denom!r}")

    w = _to_numpy_f64(w_grp)
    q = _to_numpy_f64(q_grp)
    h = _to_numpy_f64(h_grp)
    if w.shape != q.shape:
        raise ValueError(f"w_grp shape {w.shape} must match q_grp shape {q.shape}")
    try:
        h_bc = np.broadcast_to(h, w.shape)
    except ValueError as exc:
        raise ValueError(
            f"h_grp shape {h.shape} is not broadcastable to w_grp shape {w.shape}"
        ) from exc
    if not bool(np.all(np.isfinite(h_bc))) or bool(np.any(h_bc < 0.0)):
        raise ValueError("h_grp must be finite and non-negative")

    num_w = np.sum(h_bc * w * q, axis=axis)
    den_w = np.sum(h_bc * q * q, axis=axis)

    num_u = np.sum(w * q, axis=axis)
    den_u = np.sum(q * q, axis=axis)
    s_u = np.where(den_u > min_d, num_u / np.maximum(den_u, min_d), 0.0)
    s = np.where(den_w > min_d, num_w / np.maximum(den_w, min_d), s_u)

    if clamp_f16:
        s_f16 = np.clip(s, -65504.0, 65504.0).astype(np.float16)
        if np.ndim(s_f16) == 0:
            return np.float16(s_f16.item())
        return np.ascontiguousarray(s_f16, dtype=np.float16)

    if np.ndim(s) == 0:
        return np.float64(s.item())
    return np.ascontiguousarray(s, dtype=np.float64)


def weighted_h_error(w_ref: Any, w_approx: Any, h_diag: Any) -> float:
    """Exact diagonal-``H_ii`` weighted squared error ``sum((w_ref - w_approx)^2 * h_diag)``."""
    wr = _to_numpy_f64(w_ref)
    wa = _to_numpy_f64(w_approx)
    if wr.shape != wa.shape or wr.ndim < 1:
        raise ValueError(
            f"Expected matching >=1D tensors, got w_ref={wr.shape}, w_approx={wa.shape}"
        )
    k_dim = int(wr.shape[-1])
    h_valid = validate_h_diag(h_diag, k_dim).astype(np.float64)
    diff = wr - wa
    return float(np.sum((diff * diff) * h_valid))


@dataclass(frozen=True)
class FwhtGateDecision:
    """Result of per-layer zero-FWHT vs FWHT-64 selection on diagonal-``H_ii`` error."""

    use_zero_fwht: bool
    input_transform: str
    h_err_zero_fwht: float
    h_err_fwht: float
    err_ratio: float
    tie_margin: float

    def __bool__(self) -> bool:
        return self.use_zero_fwht

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_zero_fwht": self.use_zero_fwht,
            "input_transform": self.input_transform,
            "h_err_zero_fwht": self.h_err_zero_fwht,
            "h_err_fwht": self.h_err_fwht,
            "err_ratio": self.err_ratio,
            "tie_margin": self.tie_margin,
        }


def select_fwht_vs_zero_fwht(
    h_err_zero_fwht: float,
    h_err_fwht: float,
    *,
    tie_margin: float = 0.0,
) -> FwhtGateDecision:
    """Per-layer zero-FWHT gate helper.

    Drops runtime ``FWHT-64`` (``use_zero_fwht=True``, ``input_transform="none"``)
    whenever ``h_err_zero_fwht <= h_err_fwht * (1.0 + tie_margin)``. Truthiness
    (``bool(decision)``) equals ``decision.use_zero_fwht``.
    """
    e_zero = float(h_err_zero_fwht)
    e_fwht = float(h_err_fwht)
    margin = float(tie_margin)
    if not math.isfinite(e_zero) or e_zero < 0.0:
        raise ValueError(f"h_err_zero_fwht must be finite and >= 0, got {h_err_zero_fwht!r}")
    if not math.isfinite(e_fwht) or e_fwht < 0.0:
        raise ValueError(f"h_err_fwht must be finite and >= 0, got {h_err_fwht!r}")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"tie_margin must be finite and >= 0, got {tie_margin!r}")

    threshold = e_fwht * (1.0 + margin)
    use_zero = e_zero <= threshold
    if e_fwht == 0.0:
        ratio = 1.0 if e_zero == 0.0 else float("inf")
    else:
        ratio = e_zero / e_fwht
    return FwhtGateDecision(
        use_zero_fwht=use_zero,
        input_transform="none" if use_zero else "fwht64",
        h_err_zero_fwht=e_zero,
        h_err_fwht=e_fwht,
        err_ratio=ratio,
        tie_margin=margin,
    )


class WeightedHDiagAccumulator:
    """Streaming ``O(K)``-RAM diagonal curvature accumulator ``H_ii = mean(x_i^2)``.

    Supports NumPy arrays and lazy MLX arrays (reducing ``sum(x^2)`` on device when
    an ``mx.array`` is passed without importing ``mlx`` at module import time).
    """

    def __init__(self, k_dim: int) -> None:
        k = int(k_dim)
        if k <= 0:
            raise ValueError(f"k_dim must be a positive integer, got {k_dim!r}")
        self._k_dim: int = k
        self._sum_sq: np.ndarray = np.zeros((k,), dtype=np.float64)
        self._count: int = 0

    @property
    def k_dim(self) -> int:
        return self._k_dim

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._sum_sq.fill(0.0)
        self._count = 0

    def update(self, x_batch: Any) -> int:
        """Accumulate ``sum(x^2)`` across all leading token/batch dimensions of ``x_batch``."""
        mx_mod = _get_loaded_mlx_core()
        if mx_mod is not None and isinstance(x_batch, mx_mod.array):
            if x_batch.ndim < 1 or int(x_batch.shape[-1]) != self._k_dim:
                raise ValueError(
                    f"Expected x_batch last dim K={self._k_dim}, got shape {tuple(int(d) for d in x_batch.shape)}"
                )
            n_tok = int(x_batch.size) // self._k_dim
            if n_tok == 0:
                return self._count
            x2 = x_batch.reshape(n_tok, self._k_dim).astype(mx_mod.float32)  # guard: allow-fp32
            sq_sum_mx = mx_mod.sum(x2 * x2, axis=0)
            mx_mod.eval(sq_sum_mx)  # guard: allow-eval
            sq_sum = np.asarray(sq_sum_mx, dtype=np.float64)
            if not bool(np.all(np.isfinite(sq_sum))):
                raise ValueError("Non-finite values encountered in x_batch during H_ii accumulation")
            self._sum_sq += sq_sum
            self._count += n_tok
            return self._count

        x_arr = np.asarray(x_batch, dtype=np.float64)
        if x_arr.ndim < 1 or x_arr.shape[-1] != self._k_dim:
            raise ValueError(
                f"Expected x_batch last dim K={self._k_dim}, got shape {x_arr.shape}"
            )
        if x_arr.size == 0:
            return self._count
        x2_np = x_arr.reshape(-1, self._k_dim)
        if not bool(np.all(np.isfinite(x2_np))):
            raise ValueError("Non-finite values encountered in x_batch during H_ii accumulation")
        self._sum_sq += np.einsum("ij,ij->j", x2_np, x2_np)
        self._count += int(x2_np.shape[0])
        return self._count

    def finalize(
        self,
        *,
        damp_ratio: float = 0.0,
        eps: float = DEFAULT_H_DIAG_EPS,
    ) -> np.ndarray:
        """Return validated contiguous ``float32[K]`` diagonal curvature ``mean(x^2)``."""
        if self._count <= 0:
            raise ValueError("Cannot finalize WeightedHDiagAccumulator with 0 accumulated tokens")
        mean_sq = self._sum_sq / float(self._count)
        return validate_h_diag(mean_sq, self._k_dim, eps=eps, damp_ratio=damp_ratio)


# ---------------------------------------------------------------------------
# 3. Exact Diagonal-H_ii Weighted E8-2b / E8-3b Encoder (CPU NumPy + Lazy Metal)
# ---------------------------------------------------------------------------


def _e8_shift_base(bits: int, symmetric: bool) -> float:
    half_m = float(1 << (bits - 1))
    return -half_m + (0.25 if symmetric else 0.0)


def nearest_d8_bounded_weighted(
    v: np.ndarray,
    lo: int,
    hi: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Exact global minimum in ``D_8 cap [lo, hi]^8`` under diagonal weights ``weights > 0``.

    Minimizes ``sum_{i=0}^7 omega_i * (u_i - v_i)^2`` over ``u in {lo..hi}^8`` with
    ``sum(u) == 0 (mod 2)`` via separable convex single-coordinate parity repair.
    """
    v2 = np.asarray(v, dtype=np.float64).reshape(-1, _E8_DIM)
    f = np.clip(np.rint(v2), float(lo), float(hi))
    parity_odd = (np.sum(f.astype(np.int64), axis=-1) & 1) != 0
    if np.any(parity_odd):
        vp = v2[parity_odd]
        fp = f[parity_odd].copy()
        cost_plus = np.where(fp + 1.0 <= hi, 1.0 + 2.0 * (fp - vp), np.inf)
        cost_minus = np.where(fp - 1.0 >= lo, 1.0 - 2.0 * (fp - vp), np.inf)
        if weights is not None:
            w_arr = np.broadcast_to(np.asarray(weights, dtype=np.float64), v.shape).reshape(
                -1, _E8_DIM
            )
            wp = w_arr[parity_odd]
            cost_plus = np.where(np.isfinite(cost_plus), wp * cost_plus, np.inf)
            cost_minus = np.where(np.isfinite(cost_minus), wp * cost_minus, np.inf)
        use_plus = cost_plus <= cost_minus
        best_cost = np.minimum(cost_plus, cost_minus)
        j = np.argmin(best_cost, axis=-1)
        rows = np.arange(vp.shape[0])
        fp[rows, j] += np.where(use_plus[rows, j], 1.0, -1.0)
        f[parity_odd] = fp
    return f.astype(np.int32)


def nearest_e8_bounded_weighted(
    v: np.ndarray,
    *,
    bits: int,
    symmetric: bool = True,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact global minimum in algebraic bounded ``E_8`` codebook under diagonal ``weights``.

    Returns ``(y, u, coset)`` matching ``e8_lattice.nearest_e8_bounded`` wire semantics:
    ``y = u + (shift_base + 0.5 * coset)``, ``u in {0..2^bits-1}^8``, ``sum(u)`` even.
    """
    if bits not in (2, 3):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    hi = (1 << bits) - 1
    shift_base = _e8_shift_base(bits, symmetric)
    v_arr = np.asarray(v, dtype=np.float64)
    if v_arr.shape[-1] != _E8_DIM:
        raise ValueError(f"Expected last dim {_E8_DIM}, got {v_arr.shape}")
    v2 = v_arr.reshape(-1, _E8_DIM)
    w2 = (
        None
        if weights is None
        else np.broadcast_to(np.asarray(weights, dtype=np.float64), v_arr.shape).reshape(
            -1, _E8_DIM
        )
    )

    u0 = nearest_d8_bounded_weighted(v2 - shift_base, 0, hi, weights=w2)
    y0 = u0.astype(np.float64) + shift_base

    u1 = nearest_d8_bounded_weighted(v2 - (shift_base + 0.5), 0, hi, weights=w2)
    y1 = u1.astype(np.float64) + (shift_base + 0.5)

    if w2 is None:
        d0 = np.sum((v2 - y0) ** 2, axis=-1)
        d1 = np.sum((v2 - y1) ** 2, axis=-1)
    else:
        d0 = np.sum(w2 * ((v2 - y0) ** 2), axis=-1)
        d1 = np.sum(w2 * ((v2 - y1) ** 2), axis=-1)
    coset = (d1 < d0).astype(np.uint32)
    u = np.where(coset[:, None] == 1, u1, u0).astype(np.uint32)
    y = np.where(coset[:, None] == 1, y1, y0)
    return y, u, coset


def _pack_e8_codes_np(u: np.ndarray, coset: np.ndarray, *, bits: int) -> np.ndarray:
    """Bit-exact pure-NumPy mirror of ``e8_lattice.pack_e8_codes`` (zero MLX import)."""
    u_u32 = np.asarray(u, dtype=np.uint32)
    c_u32 = np.asarray(coset, dtype=np.uint32)
    prefix = u_u32.shape[:-1]
    if u_u32.shape[-1] != _E8_DIM:
        raise ValueError(f"Expected last dim {_E8_DIM}, got {u_u32.shape}")
    if not bool(np.all((np.sum(u_u32, axis=-1) & 1) == 0)):
        raise ValueError("Non-D8 odd-parity vector passed to _pack_e8_codes_np")

    if bits == 2:
        code16 = (
            (u_u32[..., 0] & np.uint32(3))
            | ((u_u32[..., 1] & np.uint32(3)) << np.uint32(2))
            | ((u_u32[..., 2] & np.uint32(3)) << np.uint32(4))
            | ((u_u32[..., 3] & np.uint32(3)) << np.uint32(6))
            | ((u_u32[..., 4] & np.uint32(3)) << np.uint32(8))
            | ((u_u32[..., 5] & np.uint32(3)) << np.uint32(10))
            | ((u_u32[..., 6] & np.uint32(3)) << np.uint32(12))
            | (((u_u32[..., 7] >> np.uint32(1)) & np.uint32(1)) << np.uint32(14))
            | ((c_u32 & np.uint32(1)) << np.uint32(15))
        ).astype(np.uint32)
        pairs = code16.reshape(*prefix[:-1], prefix[-1] // 2, 2)
        return np.ascontiguousarray(
            (pairs[..., 0] | (pairs[..., 1] << np.uint32(16))).astype(np.uint32)
        )

    if bits == 3:
        code24 = (
            (u_u32[..., 0] & np.uint32(7))
            | ((u_u32[..., 1] & np.uint32(7)) << np.uint32(3))
            | ((u_u32[..., 2] & np.uint32(7)) << np.uint32(6))
            | ((u_u32[..., 3] & np.uint32(7)) << np.uint32(9))
            | ((u_u32[..., 4] & np.uint32(7)) << np.uint32(12))
            | ((u_u32[..., 5] & np.uint32(7)) << np.uint32(15))
            | ((u_u32[..., 6] & np.uint32(7)) << np.uint32(18))
            | (((u_u32[..., 7] >> np.uint32(1)) & np.uint32(3)) << np.uint32(21))
            | ((c_u32 & np.uint32(1)) << np.uint32(23))
        ).astype(np.uint32)
        quads = code24.reshape(*prefix[:-1], prefix[-1] // 4, 4)
        c0, c1, c2, c3 = quads[..., 0], quads[..., 1], quads[..., 2], quads[..., 3]
        w0 = c0 | ((c1 & np.uint32(0xFF)) << np.uint32(24))
        w1 = (c1 >> np.uint32(8)) | ((c2 & np.uint32(0xFFFF)) << np.uint32(16))
        w2 = (c2 >> np.uint32(16)) | (c3 << np.uint32(8))
        triples = np.stack([w0, w1, w2], axis=-1)
        return np.ascontiguousarray(
            triples.reshape(*prefix[:-1], (prefix[-1] // 4) * 3).astype(np.uint32)
        )

    raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")


_D8_HEADER_TEMPLATE = r"""
#include <metal_stdlib>
using namespace metal;

inline void nearest_d8_bounded_w(
    const thread float v[8],
    const thread float om[8],
    float shift,
    float hi, EXTRA_ARG
    thread uint u_out[8],
    thread float& d2_out
) {
    float f[8];
    uint parity = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float x = v[i] - shift;
        float r = clamp(metal::rint(x), 0.0f, hi);
        f[i] = r;
        parity ^= uint(int(r)) & 1u;
    }
    if (parity != 0u) {
        float best_cost = INFINITY;
        uint best_j = 0u;
        float best_step = 1.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float vp = v[i] - shift;
            float fp = f[i];
            float c_plus  = (fp + 1.0f <= hi) ? (om[i] * (1.0f + 2.0f * (fp - vp))) : INFINITY;
            float c_minus = (fp - 1.0f >= 0.0f) ? (om[i] * (1.0f - 2.0f * (fp - vp))) : INFINITY;
            bool use_p = (c_plus <= c_minus);
            float c = use_p ? c_plus : c_minus;
            if (c < best_cost) {
                best_cost = c;
                best_j = i;
                best_step = use_p ? 1.0f : -1.0f;
            }
        }
        APPLY_PARITY_STEP
    }
    float d2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        u_out[i] = uint(int(f[i]));
        float diff = v[i] - (f[i] + shift);
        DISTANCE_TERM
    }
    d2_out = d2;
}

inline float g8_sum_w(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}
"""

def _d8_metal_header(*, vpack_exact_distance: bool | None = None) -> str:
    """Build a weighted or VPack D8 lattice search with the same bounded parity correction."""
    unroll = vpack_exact_distance is not None
    # Avoid dynamic indexing of a local eight-element array in the VPack kernels.
    fix_parity = ("#pragma unroll\n        for (uint i=0; i<8; ++i) if (i==best_j) f[i] += best_step;"
                  if unroll else "f[best_j] += best_step;")
    distance = ("d2 = metal::precise::fma(1.f, metal::precise::pow(diff, exponent), d2);"
                if vpack_exact_distance else "d2 = fma(om[i] * diff, diff, d2);")
    return (_D8_HEADER_TEMPLATE.replace(" EXTRA_ARG", " float exponent," if unroll else "")
            .replace("APPLY_PARITY_STEP", fix_parity).replace("DISTANCE_TERM", distance))


_E8_W_METAL_HEADER = _d8_metal_header()


def _get_e8_weighted_metal_kernel(bits: int) -> Any:
    kern = _E8_W_METAL_KERNELS.get(bits)
    if kern is not None:
        return kern

    import mlx.core as mx

    hi_lit = "3.0f" if bits == 2 else "7.0f"
    if bits == 2:
        code_expr = """
        best_code =
            (u[0] & 3u)
            | ((u[1] & 3u) << 2)
            | ((u[2] & 3u) << 4)
            | ((u[3] & 3u) << 6)
            | ((u[4] & 3u) << 8)
            | ((u[5] & 3u) << 10)
            | ((u[6] & 3u) << 12)
            | (((u[7] >> 1) & 1u) << 14)
            | ((coset & 1u) << 15);
"""
        pack_stmt = """
    uint lane_in_sg = thread_index_in_simdgroup;
    uint pair_base = lane_in_sg & ~1u;
    uint c0 = simd_shuffle(best_code, ushort(pair_base + 0u));
    uint c1 = simd_shuffle(best_code, ushort(pair_base + 1u));
    if ((lane8 & 1u) == 0u) {
        uint p = lane8 >> 1;
        codes[(size_t)g * 4u + p] = c0 | (c1 << 16);
    }
"""
    else:
        code_expr = """
        best_code =
            (u[0] & 7u)
            | ((u[1] & 7u) << 3)
            | ((u[2] & 7u) << 6)
            | ((u[3] & 7u) << 9)
            | ((u[4] & 7u) << 12)
            | ((u[5] & 7u) << 15)
            | ((u[6] & 7u) << 18)
            | (((u[7] >> 1) & 3u) << 21)
            | ((coset & 1u) << 23);
"""
        pack_stmt = """
    uint lane_in_sg = thread_index_in_simdgroup;
    uint quad_base = lane_in_sg & ~3u;
    uint c0 = simd_shuffle(best_code, ushort(quad_base + 0u));
    uint c1 = simd_shuffle(best_code, ushort(quad_base + 1u));
    uint c2 = simd_shuffle(best_code, ushort(quad_base + 2u));
    uint c3 = simd_shuffle(best_code, ushort(quad_base + 3u));
    if ((lane8 & 3u) == 0u) {
        uint q = lane8 >> 2;
        size_t off = (size_t)g * 6u + q * 3u;
        codes[off + 0u] = c0 | ((c1 & 0xFFu) << 24);
        codes[off + 1u] = (c1 >> 8) | ((c2 & 0xFFFFu) << 16);
        codes[off + 2u] = (c2 >> 16) | (c3 << 8);
    }
"""

    src = f"""
    uint n_groups = params[0];
    uint n_alphas = params[1];
    float shift0 = as_type<float>(params[2]);
    uint groups_per_row = params[3];
    float shift1 = shift0 + 0.5f;

    uint tid = thread_position_in_grid.x;
    uint g = tid >> 3u;
    uint lane8 = tid & 7u;
    if (g >= n_groups) return;

    uint g_col = g % groups_per_row;
    auto wp = w + (size_t)g * 64u + lane8 * 8u;
    auto ocp = om_cvp + (size_t)g_col * 64u + lane8 * 8u;
    auto oep = om_ev + (size_t)g_col * 64u + lane8 * 8u;

    float wv[8], oc[8], oe[8];
    float w_ss = 0.0f;
    float oe_s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        float val = float(wp[i]);
        wv[i] = val;
        oc[i] = ocp[i];
        oe[i] = oep[i];
        w_ss = fma(oe[i] * val, val, w_ss);
        oe_s += oe[i];
    }}
    float g_wss = g8_sum_w(w_ss);
    float g_oes = g8_sum_w(oe_s);
    float g_rms = metal::sqrt((g_oes > 1e-30f) ? (g_wss / g_oes) : (g_wss * (1.0f / 64.0f))) + 1e-12f;

    float wn[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        wn[i] = wv[i] / g_rms;
    }}

    float best_err = INFINITY;
    uint best_code = 0u;
    half best_s = half(0.0f);

    for (uint ai = 0u; ai < n_alphas; ++ai) {{
        float alpha = alphas[ai];
        float vv[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            vv[i] = wn[i] * alpha;
        }}

        uint u0[8], u1[8];
        float d0, d1;
        nearest_d8_bounded_w(vv, oc, shift0, {hi_lit}, u0, d0);
        nearest_d8_bounded_w(vv, oc, shift1, {hi_lit}, u1, d1);

        uint coset = (d1 < d0) ? 1u : 0u;
        float sh = (coset != 0u) ? shift1 : shift0;
        uint u[8];
        float y[8];
        float num_w = 0.0f, den_w = 0.0f;
        float num_u = 0.0f, den_u = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            u[i] = (coset != 0u) ? u1[i] : u0[i];
            y[i] = float(u[i]) + sh;
            num_w = fma(oe[i] * wv[i], y[i], num_w);
            den_w = fma(oe[i] * y[i], y[i], den_w);
            num_u = fma(wv[i], y[i], num_u);
            den_u = fma(y[i], y[i], den_u);
        }}
        float nw = g8_sum_w(num_w);
        float dw = g8_sum_w(den_w);
        float nu = g8_sum_w(num_u);
        float du = g8_sum_w(den_u);
        float s_opt = (dw > 1e-12f) ? (nw / dw) : ((du > 1e-12f) ? (nu / du) : 0.0f);
        half s_h = half(clamp(s_opt, -65504.0f, 65504.0f));
        float s_f = float(s_h);

        float err_l = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            float diff = wv[i] - y[i] * s_f;
            err_l = fma(oe[i] * diff, diff, err_l);
        }}
        float err = g8_sum_w(err_l);
        if (err < best_err) {{
            best_err = err;
            best_s = s_h;
{code_expr}
        }}
    }}
{pack_stmt}
    if (lane8 == 0u) {{
        scales[g] = best_s;
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"e8_weighted_cvp_{bits}b_g64",
        input_names=["w", "om_cvp", "om_ev", "alphas", "params"],
        output_names=["codes", "scales"],
        source=src,
        header=_E8_W_METAL_HEADER,
        ensure_row_contiguous=True,
    )
    _E8_W_METAL_KERNELS[bits] = kern
    return kern


def _quantize_e8_weighted_cpu(
    w_f64: np.ndarray,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    bits: int,
    symmetric: bool,
    alpha_grid: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    row_prefix = w_f64.shape[:-1]
    k_dim = int(w_f64.shape[-1])
    num_groups = k_dim // _E8_GROUP_SIZE
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    packed_words = (k_dim // 16) if bits == 2 else ((k_dim * 3) // 32)
    if n_rows == 0:
        return (
            np.zeros((*row_prefix, packed_words), dtype=np.uint32),
            np.zeros((*row_prefix, num_groups), dtype=np.float16),
        )

    wg = w_f64.reshape(n_rows, num_groups, 8, _E8_DIM)
    om_e_bc = om_ev[None, :, :, :]
    om_c_bc = np.broadcast_to(om_cvp[None, :, :, :], wg.shape)

    om_e_sum = np.sum(om_e_bc, axis=(2, 3), keepdims=True)
    w_ss = np.sum(om_e_bc * (wg * wg), axis=(2, 3), keepdims=True)
    g_rms = np.sqrt(w_ss / np.maximum(om_e_sum, 1e-30)) + 1e-12
    wn = wg / g_rms

    best_err = np.full((n_rows, num_groups), np.inf, dtype=np.float64)
    best_u = np.zeros((n_rows, num_groups, 8, _E8_DIM), dtype=np.uint32)
    best_c = np.zeros((n_rows, num_groups, 8), dtype=np.uint32)
    best_s = np.zeros((n_rows, num_groups), dtype=np.float16)

    for alpha in alpha_grid:
        y_flat, u_flat, c_flat = nearest_e8_bounded_weighted(
            wn * float(alpha),
            bits=bits,
            symmetric=symmetric,
            weights=om_c_bc,
        )
        yg = y_flat.reshape(n_rows, num_groups, 8, _E8_DIM)
        s_opt = weighted_group_scale(wg, yg, om_e_bc, axis=(2, 3), clamp_f16=True)
        s_f16 = np.asarray(s_opt, dtype=np.float16)
        xh = yg * s_f16.astype(np.float64)[:, :, None, None]
        err = np.sum(om_e_bc * ((wg - xh) ** 2), axis=(2, 3))
        better = err < best_err
        if bool(np.any(better)):
            best_err = np.where(better, err, best_err)
            best_u[better] = u_flat.reshape(n_rows, num_groups, 8, _E8_DIM)[better]
            best_c[better] = c_flat.reshape(n_rows, num_groups, 8)[better]
            best_s[better] = s_f16[better]

    u_full = best_u.reshape(*row_prefix, num_groups * 8, _E8_DIM)
    c_full = best_c.reshape(*row_prefix, num_groups * 8)
    packed = _pack_e8_codes_np(u_full, c_full, bits=bits)
    scales = np.ascontiguousarray(best_s.reshape(*row_prefix, num_groups), dtype=np.float16)
    return packed, scales


def _quantize_e8_weighted_gpu(
    w_mx: Any,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    bits: int,
    symmetric: bool,
    alpha_grid: tuple[float, ...],
) -> tuple[Any, Any]:
    import mlx.core as mx

    row_prefix = tuple(int(d) for d in w_mx.shape[:-1])
    k_dim = int(w_mx.shape[-1])
    num_groups_per_row = k_dim // _E8_GROUP_SIZE
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    packed_words = (k_dim // 16) if bits == 2 else ((k_dim * 3) // 32)
    if n_rows == 0:
        return (
            mx.zeros((*row_prefix, packed_words), dtype=mx.uint32),
            mx.zeros((*row_prefix, num_groups_per_row), dtype=mx.float16),
        )

    total_groups = n_rows * num_groups_per_row
    shift0 = float(_e8_shift_base(bits, symmetric))
    shift_bits = struct.unpack("I", struct.pack("f", shift0))[0]

    om_c_mx = mx.array(np.ascontiguousarray(om_cvp.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    om_e_mx = mx.array(np.ascontiguousarray(om_ev.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    alphas_mx = mx.array([float(a) for a in alpha_grid], dtype=mx.float32)  # guard: allow-fp32
    params_mx = mx.array(
        [total_groups, len(alpha_grid), shift_bits, num_groups_per_row], dtype=mx.uint32
    )

    w_in = w_mx
    if w_in.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        w_in = w_in.astype(mx.float32)  # guard: allow-fp32
    w_contig = mx.contiguous(w_in).reshape(total_groups, _E8_GROUP_SIZE)

    grid_x = ((total_groups * 8 + 255) // 256) * 256
    kern = _get_e8_weighted_metal_kernel(bits)
    codes, scales = kern(
        inputs=[w_contig, om_c_mx, om_e_mx, alphas_mx, params_mx],
        template=[("T", w_contig.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*row_prefix, packed_words), (*row_prefix, num_groups_per_row)],
        output_dtypes=[mx.uint32, mx.float16],
    )
    return codes, scales


def quantize_e8_weighted_cvp(
    w: Any,
    h_diag: Any | None = None,
    *,
    bits: int = 2,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
    use_gpu: bool | None = None,
    return_mlx: bool | None = None,
) -> tuple[Any, Any]:
    """Zero-FWHT diagonal-``H_ii`` weighted E8-2b / E8-3b encoder (unmodified decode format).

    Emits standard ``(codes_u32, scales_f16)`` bit-exact compatible with unmodified
    ``fast_shared.e8_lattice.gather_qmm_e8``, ``gather_qmm_e8_cl1152``, and
    ``dequantize_e8_np``.

    Parameters
    ----------
    w:
        2D ``(N, K)`` or 3D ``(E, N, K)`` (or arbitrary ``(..., K)``) weight tensor
        with ``K % 64 == 0`` (NumPy array or MLX array).
    h_diag:
        Optional 1D diagonal curvature ``H_ii`` of length ``K``. When ``None``, uses
        exact unweighted Euclidean E8 encoding.
    bits:
        ``2`` (E8-2b, 2.250 bpw) or ``3`` (E8-3b, 3.250 bpw).
    use_esg:
        When ``True``, applies ``ESG_8`` (``block_dim=8``) column stratification prior to
        quantization (requires ``h_diag``). Recommended ``True`` for ``E8-3b`` SwiGLU
        ``down_proj`` paired with ``apply_swiglu_esg_permutation``, and ``False`` (natural
        order) by default for ``E8-2b`` per ``fs-gsny`` receipt.
    damp_ratio:
        Optional ridge floor ``H_ii + damp_ratio * mean(H_ii)`` applied to ``h_diag``
        (pass ``DEFAULT_H_DIAG_DAMP_RATIO = 1e-2`` for raw unfloored calibration ``H_ii``).
    use_gpu:
        ``None`` (auto: use Metal GPU when an ``mx.array`` is passed and Metal GPU is
        active), ``True`` (force Metal GPU), or ``False`` (force pure-NumPy CPU).
    return_mlx:
        ``None`` (match input type / GPU mode), ``True`` (return MLX arrays), or
        ``False`` (return NumPy arrays).
    """
    if bits not in (2, 3):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")
    if use_esg and h_diag is None:
        raise ValueError("use_esg=True requires h_diag to be provided")

    w_is_mlx = _is_mlx_array(w)
    if w_is_mlx:
        w_shape = tuple(int(d) for d in w.shape)
    else:
        w = np.asarray(w)
        w_shape = w.shape
    if len(w_shape) < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_shape}")
    k_dim = w_shape[-1]
    if k_dim == 0 or k_dim % _E8_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be a positive multiple of {_E8_GROUP_SIZE}")

    if alpha_grid is not None:
        eff_grid = tuple(float(a) for a in alpha_grid)
        if not eff_grid:
            raise ValueError("alpha_grid must be non-empty")
    elif h_diag is not None:
        eff_grid = DEFAULT_WEIGHTED_E8_ALPHA_GRID_2B if bits == 2 else DEFAULT_WEIGHTED_E8_ALPHA_GRID_3B
    else:
        eff_grid = _STD_E8_ALPHA_GRID_2B if bits == 2 else _STD_E8_ALPHA_GRID_3B

    num_groups = k_dim // _E8_GROUP_SIZE
    perm: np.ndarray | None = None
    if h_diag is None:
        om_cvp = np.ones((num_groups, 8, _E8_DIM), dtype=np.float64)
        om_ev = om_cvp
    else:
        h_valid = validate_h_diag(h_diag, k_dim, damp_ratio=damp_ratio)
        if use_esg:
            perm, _ = compute_esg_permutation(h_valid, _E8_DIM)
            h_work = h_valid[perm]
        else:
            h_work = h_valid
        om_cvp, om_ev = normalize_h_diag_blocks(h_work, group_size=_E8_GROUP_SIZE, vec_dim=_E8_DIM)

    want_gpu = (w_is_mlx and _metal_active_if_loaded()) if use_gpu is None else bool(use_gpu)
    want_mlx = (w_is_mlx or want_gpu) if return_mlx is None else bool(return_mlx)

    if want_gpu:
        import mlx.core as mx

        if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
            raise RuntimeError("use_gpu=True requested for quantize_e8_weighted_cvp, but Metal GPU is unavailable")
        w_mx = w if isinstance(w, mx.array) else mx.array(np.ascontiguousarray(w, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        if perm is not None:
            pi_mx = mx.array(perm.astype(np.int32))
            w_mx = mx.take(w_mx, pi_mx, axis=-1)
        codes_mx, scales_mx = _quantize_e8_weighted_gpu(
            w_mx, om_cvp, om_ev, bits=bits, symmetric=symmetric, alpha_grid=eff_grid
        )
        if want_mlx:
            return codes_mx, scales_mx
        mx.eval(codes_mx, scales_mx)  # guard: allow-eval
        return (
            np.ascontiguousarray(np.asarray(codes_mx), dtype=np.uint32),
            np.ascontiguousarray(np.asarray(scales_mx), dtype=np.float16),
        )

    w_f64 = _to_numpy_f64(w)
    if perm is not None:
        w_f64 = np.ascontiguousarray(np.take(w_f64, perm, axis=-1))
    codes_np, scales_np = _quantize_e8_weighted_cpu(
        w_f64, om_cvp, om_ev, bits=bits, symmetric=symmetric, alpha_grid=eff_grid
    )
    if want_mlx:
        import mlx.core as mx

        return mx.array(codes_np, dtype=mx.uint32), mx.array(scales_np, dtype=mx.float16)
    return codes_np, scales_np


# ---------------------------------------------------------------------------
# 3b. Exact O(8) Diagonal-H_ii Weighted E8-2b WC1_C Encoder (CPU + Lazy Metal)
# ---------------------------------------------------------------------------


def _e8_wc1_c_levels_np() -> tuple[np.ndarray, np.ndarray]:
    l0 = np.array(
        [
            _E8_2B_WC1_C_SHIFT0,
            _E8_2B_WC1_C_SHIFT0 + 1.0,
            _E8_2B_WC1_C_SHIFT0 + _E8_2B_WC1_C_CB1,
            _E8_2B_WC1_C_SHIFT0 + 1.0 + _E8_2B_WC1_C_CB1,
        ],
        dtype=np.float64,
    )
    return l0, l0 + 0.5


def nearest_d8_warped_4_weighted(
    v2: np.ndarray,
    levels: np.ndarray,
    om_cvp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact global minimum in parity-constrained ``{u in {0..3}^8 : sum(u) even}``.

    Minimizes ``sum_{i=0}^7 om_i * (v_i - levels[u_i])^2`` in exact O(8) time:
    for each coordinate i, computes the optimal even level u_e in {0, 2} (cost c_e)
    and odd level u_o in {1, 3} (cost c_o). If unconstrained parity is odd, flipping
    ``j* = argmin_i |c_o[i] - c_e[i]|`` is provably globally optimal for any arbitrary
    4-level table and any strictly positive diagonal weights.
    """
    v_in = np.asarray(v2, dtype=np.float64)
    if v_in.shape[-1] != _E8_DIM:
        raise ValueError(f"Expected last dim {_E8_DIM}, got {v_in.shape}")
    levels_arr = np.asarray(levels, dtype=np.float64)
    if levels_arr.shape != (4,):
        raise ValueError(f"Expected 4 warped levels, got shape {levels_arr.shape}")
    v_arr = v_in.reshape(-1, _E8_DIM)
    w_arr = np.broadcast_to(np.asarray(om_cvp, dtype=np.float64), v_in.shape).reshape(-1, _E8_DIM)
    l0, l1, l2, l3 = float(levels_arr[0]), float(levels_arr[1]), float(levels_arr[2]), float(levels_arr[3])

    d_e0 = w_arr * ((v_arr - l0) ** 2)
    d_e2 = w_arr * ((v_arr - l2) ** 2)
    u_e = np.where(d_e2 < d_e0, np.int32(2), np.int32(0))
    c_e = np.minimum(d_e0, d_e2)

    d_o1 = w_arr * ((v_arr - l1) ** 2)
    d_o3 = w_arr * ((v_arr - l3) ** 2)
    u_o = np.where(d_o3 < d_o1, np.int32(3), np.int32(1))
    c_o = np.minimum(d_o1, d_o3)

    pick_odd = c_o < c_e
    u = np.where(pick_odd, u_o, u_e)
    d2 = np.sum(np.minimum(c_e, c_o), axis=-1)

    parity_odd = (np.sum(pick_odd, axis=-1) & 1) != 0
    if bool(np.any(parity_odd)):
        delta = np.abs(c_o[parity_odd] - c_e[parity_odd])
        j = np.argmin(delta, axis=-1)
        rows = np.arange(j.shape[0])
        u_p = u[parity_odd].copy()
        u_p[rows, j] = np.where(
            pick_odd[parity_odd][rows, j],
            u_e[parity_odd][rows, j],
            u_o[parity_odd][rows, j],
        )
        u[parity_odd] = u_p
        d2[parity_odd] += delta[rows, j]

    y = levels_arr[u]
    return y, u.astype(np.uint32), d2


def nearest_e8_warped_2b_weighted(
    v: np.ndarray,
    l0: np.ndarray,
    l1: np.ndarray,
    om_cvp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact global minimum in warped 2-bit ``E_8`` codebook ``L0 U L1`` under diagonal weights."""
    v_arr = np.asarray(v, dtype=np.float64)
    if v_arr.shape[-1] != _E8_DIM:
        raise ValueError(f"Expected last dim {_E8_DIM}, got {v_arr.shape}")
    w_arr = np.broadcast_to(np.asarray(om_cvp, dtype=np.float64), v_arr.shape)
    y0, u0, d0 = nearest_d8_warped_4_weighted(v_arr, l0, w_arr)
    y1, u1, d1 = nearest_d8_warped_4_weighted(v_arr, l1, w_arr)
    coset = (d1 < d0).astype(np.uint32)
    u = np.where(coset[:, None] == 1, u1, u0).astype(np.uint32)
    y = np.where(coset[:, None] == 1, y1, y0)
    return y, u, coset


def _quantize_e8_2b_wc1_c_weighted_cpu(
    w_f64: np.ndarray,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    alpha_grid: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    row_prefix = w_f64.shape[:-1]
    k_dim = int(w_f64.shape[-1])
    num_groups = k_dim // _E8_GROUP_SIZE
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    packed_words = k_dim // 16
    if n_rows == 0:
        return (
            np.zeros((*row_prefix, packed_words), dtype=np.uint32),
            np.zeros((*row_prefix, num_groups), dtype=np.float16),
        )

    wg = w_f64.reshape(n_rows, num_groups, 8, _E8_DIM)
    om_e_bc = np.broadcast_to(om_ev[None, :, :, :], wg.shape)
    om_c_bc = np.broadcast_to(om_cvp[None, :, :, :], wg.shape)

    om_e_sum = np.sum(om_e_bc, axis=(2, 3), keepdims=True)
    w_ss = np.sum(om_e_bc * (wg * wg), axis=(2, 3), keepdims=True)
    g_rms = np.sqrt(w_ss / np.maximum(om_e_sum, 1e-30)) + 1e-12
    wn = wg / g_rms

    l0, l1 = _e8_wc1_c_levels_np()
    eff_alphas = tuple(float(a) * _E8_2B_WC1_C_SPAN_RATIO for a in alpha_grid)

    best_err = np.full((n_rows, num_groups), np.inf, dtype=np.float64)
    best_u = np.zeros((n_rows, num_groups, 8, _E8_DIM), dtype=np.uint32)
    best_c = np.zeros((n_rows, num_groups, 8), dtype=np.uint32)
    best_s = np.zeros((n_rows, num_groups), dtype=np.float16)

    for sign in (1.0, -1.0):
        wg_s = wg if sign > 0.0 else -wg
        wn_s = wn if sign > 0.0 else -wn
        for alpha in eff_alphas:
            y_flat, u_flat, c_flat = nearest_e8_warped_2b_weighted(
                wn_s * alpha, l0, l1, om_c_bc
            )
            yg = y_flat.reshape(n_rows, num_groups, 8, _E8_DIM)
            # Optimal non-negative magnitude via weighted_group_scale(clamp_f16=True);
            # mirrored grid sign is encoded strictly in IEEE-754 FP16 scales[g] bit 15.
            s_raw = weighted_group_scale(wg_s, yg, om_e_bc, axis=(2, 3), clamp_f16=True)
            s_mag_f16 = np.maximum(np.asarray(s_raw, dtype=np.float16), np.float16(0.0))
            s_signed = s_mag_f16 if sign > 0.0 else (-s_mag_f16)
            # Never emit -0.0 (0x8000) for zero scale.
            s_f16 = np.where(
                s_mag_f16 == np.float16(0.0), np.float16(0.0), s_signed
            ).astype(np.float16)

            xh = yg * s_f16.astype(np.float64)[:, :, None, None]
            err = np.sum(om_e_bc * ((wg - xh) ** 2), axis=(2, 3))
            better = err < best_err
            if bool(np.any(better)):
                best_err = np.where(better, err, best_err)
                best_u[better] = u_flat.reshape(n_rows, num_groups, 8, _E8_DIM)[better]
                best_c[better] = c_flat.reshape(n_rows, num_groups, 8)[better]
                best_s[better] = s_f16[better]

    u_full = best_u.reshape(*row_prefix, num_groups * 8, _E8_DIM)
    c_full = best_c.reshape(*row_prefix, num_groups * 8)
    packed = _pack_e8_codes_np(u_full, c_full, bits=2)
    scales = np.ascontiguousarray(best_s.reshape(*row_prefix, num_groups), dtype=np.float16)
    return packed, scales


_E8_WC1C_W_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline void nearest_d8_warped4_w(
    const thread float v[8],
    const thread float om[8],
    const thread float lv[4],
    thread uint u_out[8],
    thread float& d2_out
) {
    uint u_e[8], u_o[8];
    float c_e[8], c_o[8];
    bool pick_odd[8];
    uint parity = 0u;
    float d2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        float vi = v[i];
        float wi = om[i];
        float r0 = vi - lv[0];
        float r2 = vi - lv[2];
        float de0 = wi * (r0 * r0);
        float de2 = wi * (r2 * r2);
        bool e2 = (de2 < de0);
        u_e[i] = e2 ? 2u : 0u;
        c_e[i] = e2 ? de2 : de0;

        float r1 = vi - lv[1];
        float r3 = vi - lv[3];
        float do1 = wi * (r1 * r1);
        float do3 = wi * (r3 * r3);
        bool o3 = (do3 < do1);
        u_o[i] = o3 ? 3u : 1u;
        c_o[i] = o3 ? do3 : do1;

        bool po = (c_o[i] < c_e[i]);
        pick_odd[i] = po;
        u_out[i] = po ? u_o[i] : u_e[i];
        d2 += po ? c_o[i] : c_e[i];
        parity ^= po ? 1u : 0u;
    }
    if (parity != 0u) {
        float best_delta = INFINITY;
        uint best_j = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float delta = metal::fabs(c_o[i] - c_e[i]);
            if (delta < best_delta) {
                best_delta = delta;
                best_j = i;
            }
        }
        u_out[best_j] = pick_odd[best_j] ? u_e[best_j] : u_o[best_j];
        d2 += best_delta;
    }
    d2_out = d2;
}

inline float g8_sum_wc1c(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}
"""


def _get_e8_wc1_c_weighted_metal_kernel() -> Any:
    global _E8_WC1C_W_METAL_KERNEL
    if _E8_WC1C_W_METAL_KERNEL is not None:
        return _E8_WC1C_W_METAL_KERNEL

    import mlx.core as mx

    s0 = _E8_2B_WC1_C_SHIFT0
    cb1 = _E8_2B_WC1_C_CB1
    src = f"""
    constexpr float L0[4] = {{ {s0:.8f}f, {s0 + 1.0:.8f}f, {s0 + cb1:.8f}f, {s0 + 1.0 + cb1:.8f}f }};
    constexpr float L1[4] = {{ {s0 + 0.5:.8f}f, {s0 + 1.5:.8f}f, {s0 + 0.5 + cb1:.8f}f, {s0 + 1.5 + cb1:.8f}f }};

    uint n_groups = params[0];
    uint n_alphas = params[1];
    uint groups_per_row = params[2];

    uint tid = thread_position_in_grid.x;
    uint g = tid >> 3u;
    uint lane8 = tid & 7u;
    if (g >= n_groups) return;

    uint g_col = g % groups_per_row;
    size_t w_base = (size_t)g * 64u + (size_t)lane8 * 8u;
    size_t o_base = (size_t)g_col * 64u + (size_t)lane8 * 8u;

    float wv[8], oc[8], oe[8];
    float w_ss = 0.0f;
    float oe_s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        float val = float(w[w_base + i]);
        wv[i] = val;
        oc[i] = om_cvp[o_base + i];
        oe[i] = om_ev[o_base + i];
        w_ss = fma(oe[i] * val, val, w_ss);
        oe_s += oe[i];
    }}
    float g_wss = g8_sum_wc1c(w_ss);
    float g_oes = g8_sum_wc1c(oe_s);
    float g_rms = metal::sqrt((g_oes > 1e-30f) ? (g_wss / g_oes) : (g_wss * (1.0f / 64.0f))) + 1e-12f;

    float wn[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        wn[i] = wv[i] / g_rms;
    }}

    float lv0[4] = {{ L0[0], L0[1], L0[2], L0[3] }};
    float lv1[4] = {{ L1[0], L1[1], L1[2], L1[3] }};

    float best_err = INFINITY;
    uint best_code = 0u;
    half best_s = half(0.0h);

    for (uint si = 0u; si < 2u; ++si) {{
        float sgn = (si == 0u) ? 1.0f : -1.0f;
        for (uint ai = 0u; ai < n_alphas; ++ai) {{
            float alpha = alphas[ai];
            float vv[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {{
                vv[i] = (sgn * wn[i]) * alpha;
            }}

            uint u0[8], u1[8];
            float d0, d1;
            nearest_d8_warped4_w(vv, oc, lv0, u0, d0);
            nearest_d8_warped4_w(vv, oc, lv1, u1, d1);

            uint coset = (d1 < d0) ? 1u : 0u;
            uint u[8];
            float y[8];
            float num_w = 0.0f, den_w = 0.0f;
            float num_u = 0.0f, den_u = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {{
                uint ui = (coset != 0u) ? u1[i] : u0[i];
                u[i] = ui;
                float yi = (coset != 0u) ? lv1[ui] : lv0[ui];
                y[i] = yi;
                float wvi = sgn * wv[i];
                num_w = fma(oe[i] * wvi, yi, num_w);
                den_w = fma(oe[i] * yi, yi, den_w);
                num_u = fma(wvi, yi, num_u);
                den_u = fma(yi, yi, den_u);
            }}
            float nw = g8_sum_wc1c(num_w);
            float dw = g8_sum_wc1c(den_w);
            float nu = g8_sum_wc1c(num_u);
            float du = g8_sum_wc1c(den_u);
            float s_opt = (dw > 1e-12f) ? (nw / dw) : ((du > 1e-12f) ? (nu / du) : 0.0f);
            half s_mag = half(clamp(s_opt, 0.0f, 65504.0f));
            half s_h = (s_mag == half(0.0h)) ? half(0.0h) : ((si == 0u) ? s_mag : -s_mag);
            float s_f = float(s_h);

            float err_l = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {{
                float diff = wv[i] - y[i] * s_f;
                err_l = fma(oe[i] * diff, diff, err_l);
            }}
            float err = g8_sum_wc1c(err_l);
            if (err < best_err) {{
                best_err = err;
                best_s = s_h;
                best_code =
                    (u[0] & 3u)
                    | ((u[1] & 3u) << 2)
                    | ((u[2] & 3u) << 4)
                    | ((u[3] & 3u) << 6)
                    | ((u[4] & 3u) << 8)
                    | ((u[5] & 3u) << 10)
                    | ((u[6] & 3u) << 12)
                    | (((u[7] >> 1) & 1u) << 14)
                    | ((coset & 1u) << 15);
            }}
        }}
    }}

    uint lane_in_sg = thread_index_in_simdgroup;
    uint pair_base = lane_in_sg & ~1u;
    uint c0 = simd_shuffle(best_code, ushort(pair_base + 0u));
    uint c1 = simd_shuffle(best_code, ushort(pair_base + 1u));
    if ((lane8 & 1u) == 0u) {{
        uint p = lane8 >> 1;
        codes[(size_t)g * 4u + p] = c0 | (c1 << 16);
    }}
    if (lane8 == 0u) {{
        scales[g] = best_s;
    }}
"""
    _E8_WC1C_W_METAL_KERNEL = mx.fast.metal_kernel(
        name="e8_2b_wc1_c_weighted_cvp_g64",
        input_names=["w", "om_cvp", "om_ev", "alphas", "params"],
        output_names=["codes", "scales"],
        source=src,
        header=_E8_WC1C_W_METAL_HEADER,
        ensure_row_contiguous=True,
    )
    return _E8_WC1C_W_METAL_KERNEL


def _quantize_e8_2b_wc1_c_weighted_gpu(
    w_mx: Any,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    alpha_grid: tuple[float, ...],
) -> tuple[Any, Any]:
    import mlx.core as mx

    row_prefix = tuple(int(d) for d in w_mx.shape[:-1])
    k_dim = int(w_mx.shape[-1])
    num_groups_per_row = k_dim // _E8_GROUP_SIZE
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    packed_words = k_dim // 16
    if n_rows == 0:
        return (
            mx.zeros((*row_prefix, packed_words), dtype=mx.uint32),
            mx.zeros((*row_prefix, num_groups_per_row), dtype=mx.float16),
        )

    total_groups = n_rows * num_groups_per_row
    om_c_mx = mx.array(np.ascontiguousarray(om_cvp.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    om_e_mx = mx.array(np.ascontiguousarray(om_ev.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    alphas_mx = mx.array(
        [float(a) * _E8_2B_WC1_C_SPAN_RATIO for a in alpha_grid], dtype=mx.float32
    )  # guard: allow-fp32
    params_mx = mx.array([total_groups, len(alpha_grid), num_groups_per_row], dtype=mx.uint32)

    w_in = w_mx
    if w_in.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        w_in = w_in.astype(mx.float32)  # guard: allow-fp32
    w_contig = mx.contiguous(w_in).reshape(total_groups, _E8_GROUP_SIZE)

    grid_x = ((total_groups * 8 + 255) // 256) * 256
    kern = _get_e8_wc1_c_weighted_metal_kernel()
    codes, scales = kern(
        inputs=[w_contig, om_c_mx, om_e_mx, alphas_mx, params_mx],
        template=[("T", w_contig.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*row_prefix, packed_words), (*row_prefix, num_groups_per_row)],
        output_dtypes=[mx.uint32, mx.float16],
    )
    return codes, scales


def quantize_e8_2b_wc1_c_weighted(
    w: Any,
    h_diag: Any | None = None,
    *,
    alpha_grid: tuple[float, ...] | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
    use_gpu: bool | None = None,
    return_mlx: bool | None = None,
) -> tuple[Any, Any]:
    """Stacked zero-FWHT diagonal-``H_ii`` weighted E8-2b ``WC1_C`` encoder (``2.250 bpw``, 0 extra bytes).

    Strictly ``bits=2, symmetric=True`` (``E8-3b`` companding remains blocked per Dead-End Row 70).
    Encodes the mirrored sign strictly in IEEE-754 FP16 ``scales[g]`` bit 15 (never emitting ``-0.0`` /
    ``0x8000``) for exact ``0.0`` decode parity with unmodified ``dequantize_e8_np``, ``gather_qmm_e8``,
    ``qmm_e8``, and ``qmm_e8_cl1152``.
    """
    if use_esg and h_diag is None:
        raise ValueError("use_esg=True requires h_diag to be provided")

    w_is_mlx = _is_mlx_array(w)
    if w_is_mlx:
        w_shape = tuple(int(d) for d in w.shape)
    else:
        w = np.asarray(w)
        w_shape = w.shape
    if len(w_shape) < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_shape}")
    k_dim = w_shape[-1]
    if k_dim == 0 or k_dim % _E8_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be a positive multiple of {_E8_GROUP_SIZE}")

    if alpha_grid is not None:
        eff_grid = tuple(float(a) for a in alpha_grid)
        if not eff_grid:
            raise ValueError("alpha_grid must be non-empty")
    elif h_diag is not None:
        eff_grid = DEFAULT_WEIGHTED_E8_ALPHA_GRID_2B
    else:
        eff_grid = _STD_E8_ALPHA_GRID_2B

    num_groups = k_dim // _E8_GROUP_SIZE
    perm: np.ndarray | None = None
    if h_diag is None:
        om_cvp = np.ones((num_groups, 8, _E8_DIM), dtype=np.float64)
        om_ev = om_cvp
    else:
        h_valid = validate_h_diag(h_diag, k_dim, damp_ratio=damp_ratio)
        if use_esg:
            perm, _ = compute_esg_permutation(h_valid, _E8_DIM)
            h_work = h_valid[perm]
        else:
            h_work = h_valid
        om_cvp, om_ev = normalize_h_diag_blocks(h_work, group_size=_E8_GROUP_SIZE, vec_dim=_E8_DIM)

    want_gpu = (w_is_mlx and _metal_active_if_loaded()) if use_gpu is None else bool(use_gpu)
    want_mlx = (w_is_mlx or want_gpu) if return_mlx is None else bool(return_mlx)

    if want_gpu:
        import mlx.core as mx

        if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
            raise RuntimeError(
                "use_gpu=True requested for quantize_e8_2b_wc1_c_weighted, but Metal GPU is unavailable"
            )
        w_mx = (
            w
            if isinstance(w, mx.array)
            else mx.array(np.ascontiguousarray(w, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        )
        if perm is not None:
            pi_mx = mx.array(perm.astype(np.int32))
            w_mx = mx.take(w_mx, pi_mx, axis=-1)
        codes_mx, scales_mx = _quantize_e8_2b_wc1_c_weighted_gpu(
            w_mx, om_cvp, om_ev, alpha_grid=eff_grid
        )
        if want_mlx:
            return codes_mx, scales_mx
        mx.eval(codes_mx, scales_mx)  # guard: allow-eval
        return (
            np.ascontiguousarray(np.asarray(codes_mx), dtype=np.uint32),
            np.ascontiguousarray(np.asarray(scales_mx), dtype=np.float16),
        )

    w_f64 = _to_numpy_f64(w)
    if perm is not None:
        w_f64 = np.ascontiguousarray(np.take(w_f64, perm, axis=-1))
    codes_np, scales_np = _quantize_e8_2b_wc1_c_weighted_cpu(
        w_f64, om_cvp, om_ev, alpha_grid=eff_grid
    )
    if want_mlx:
        import mlx.core as mx

        return mx.array(codes_np, dtype=mx.uint32), mx.array(scales_np, dtype=mx.float16)
    return codes_np, scales_np


# ---------------------------------------------------------------------------
# 4. Exact Diagonal-H_ii Weighted L5-R4 (+ Sub-Gain) Encoder (CPU + Lazy Metal)
# ---------------------------------------------------------------------------


def _bitmask_parity_u32(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=np.uint32)
    pc = (
        _POPCOUNT_LUT8[m & np.uint32(0xFF)]
        + _POPCOUNT_LUT8[(m >> np.uint32(8)) & np.uint32(0xFF)]
        + _POPCOUNT_LUT8[(m >> np.uint32(16)) & np.uint32(0xFF)]
        + _POPCOUNT_LUT8[(m >> np.uint32(24)) & np.uint32(0xFF)]
    )
    return (pc & np.uint8(1)).astype(np.uint8)


def _get_anf_msg_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lazily cache compact 3x256-entry (1.5 KB) byte-gather LUTs for ``RM(2,5)`` ANF extraction."""
    global _ANF_MSG_LUTS_CACHE
    if _ANF_MSG_LUTS_CACHE is not None:
        return _ANF_MSG_LUTS_CACHE
    luts = [np.zeros(256, dtype=np.uint16) for _ in range(3)]
    vals = np.arange(256, dtype=np.uint16)
    for out_bit, anf_bit in enumerate(_ANF_BIT_POS):
        byte_idx = anf_bit >> 3
        if byte_idx < 3:
            bit_in_byte = anf_bit & 7
            luts[byte_idx] |= ((vals >> np.uint16(bit_in_byte)) & np.uint16(1)) << np.uint16(out_bit)
    for arr in luts:
        arr.setflags(write=False)
    _ANF_MSG_LUTS_CACHE = (luts[0], luts[1], luts[2])
    return _ANF_MSG_LUTS_CACHE


def _u32_masks_to_bits_u8(masks: np.ndarray) -> np.ndarray:
    """Unpack arbitrary-shape ``uint32`` bitmasks into ``(..., 32)`` ``uint8`` bits (LSB-first)."""
    arr = np.ascontiguousarray(masks, dtype="<u4")
    if arr.size == 0:
        return np.zeros((*arr.shape, _L5_DIM), dtype=np.uint8)
    return np.unpackbits(arr[..., None].view(np.uint8), axis=-1, bitorder="little")


def _pack_lsb_u32(z_i: np.ndarray) -> np.ndarray:
    """Pack ``(B, 32)`` integer LSBs into ``(B,)`` ``uint32`` bitmasks (LSB-first)."""
    if z_i.shape[0] == 0:
        return np.zeros((0,), dtype=np.uint32)
    packed = np.ascontiguousarray(
        np.packbits(z_i.astype(np.uint8, order="C") & np.uint8(1), axis=-1, bitorder="little")
    )
    return packed.view("<u4").ravel().astype(np.uint32, copy=False)


def _c_mask_to_rm_msg_u16(c_mask: np.ndarray) -> np.ndarray:
    """Canonical 16-bit ``RM(2,5)`` message extraction via 5-stage bitwise Mobius + 1.5 KB byte LUTs."""
    anf = np.asarray(c_mask, dtype=np.uint32).copy()
    anf ^= (anf & np.uint32(0x55555555)) << np.uint32(1)
    anf ^= (anf & np.uint32(0x33333333)) << np.uint32(2)
    anf ^= (anf & np.uint32(0x0F0F0F0F)) << np.uint32(4)
    anf ^= (anf & np.uint32(0x00FF00FF)) << np.uint32(8)
    anf ^= (anf & np.uint32(0x0000FFFF)) << np.uint32(16)
    lut0, lut1, lut2 = _get_anf_msg_luts()
    return (
        lut0[anf & np.uint32(0xFF)]
        | lut1[(anf >> np.uint32(8)) & np.uint32(0xFF)]
        | lut2[(anf >> np.uint32(16)) & np.uint32(0xFF)]
        | (((anf >> np.uint32(24)) & np.uint32(1)).astype(np.uint16) << np.uint16(15))
    )


def _sylvester_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _get_l5_plotkin_tables() -> dict[str, np.ndarray]:
    """Lazily build tiny (< 8 KB) self-contained Plotkin-Dumer B2_4x2 tables (pure NumPy)."""
    global _L5_PLOTKIN_TABLES_CACHE
    if _L5_PLOTKIN_TABLES_CACHE is not None:
        return _L5_PLOTKIN_TABLES_CACHE

    from .l5_lattice import L5_MAX_LEVEL, l5_coset_table

    idx16 = np.arange(16, dtype=np.uint32)
    idx8 = np.arange(8, dtype=np.uint32)
    lin16 = np.array([int(np.sum(((idx16 >> b) & 1) << idx16)) for b in range(4)], dtype=np.uint32)
    lin8 = np.array([int(np.sum(((idx8 >> b) & 1) << idx8)) for b in range(3)], dtype=np.uint32)

    rm14_mask_inter = np.zeros(32, dtype=np.uint32)
    for idx in range(32):
        a0 = idx & 1
        k = idx >> 1
        m16 = 0xFFFF if a0 else 0
        for b in range(4):
            if (k >> b) & 1:
                m16 ^= int(lin16[b])
        rm14_mask_inter[idx] = m16

    rm13_mask = np.zeros(16, dtype=np.uint8)
    for idx in range(16):
        a0 = idx & 1
        k = idx >> 1
        m8 = 0xFF if a0 else 0
        for b in range(3):
            if (k >> b) & 1:
                m8 ^= int(lin8[b])
        rm13_mask[idx] = m8

    u_bin, u_masks, _, p_bits = l5_coset_table(L5_MAX_LEVEL)
    u_sgn_t_f32 = np.ascontiguousarray(
        np.where(u_bin == 1, -1.0, 1.0).astype(np.float32).T
    )

    tables = {
        "rm14_mask_inter": rm14_mask_inter,
        "rm13_mask": rm13_mask,
        "h8_f32": _sylvester_hadamard(8),
        "h16_f32": _sylvester_hadamard(16),
        "u_masks": u_masks,
        "p_bits": p_bits,
        "u_sgn_t_f32": u_sgn_t_f32,
    }
    for arr in tables.values():
        arr.setflags(write=False)
    _L5_PLOTKIN_TABLES_CACHE = tables
    return tables


def _minsum_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.copysign(np.minimum(np.abs(a), np.abs(b)), a * b)


def _top1_8_u8(af: np.ndarray) -> np.ndarray:
    """Vectorized 3-stage binary tournament argmax along axis 0 for shape ``(8, N)``."""
    a0, a1, a2, a3, a4, a5, a6, a7 = af
    c01 = a1 > a0
    w01, i01 = np.where(c01, a1, a0), np.where(c01, np.uint8(1), np.uint8(0))
    c23 = a3 > a2
    w23, i23 = np.where(c23, a3, a2), np.where(c23, np.uint8(3), np.uint8(2))
    c45 = a5 > a4
    w45, i45 = np.where(c45, a5, a4), np.where(c45, np.uint8(5), np.uint8(4))
    c67 = a7 > a6
    w67, i67 = np.where(c67, a7, a6), np.where(c67, np.uint8(7), np.uint8(6))
    c03 = w23 > w01
    w03, i03 = np.where(c03, w23, w01), np.where(c03, i23, i01)
    c47 = w67 > w45
    w47, i47 = np.where(c47, w67, w45), np.where(c47, i67, i45)
    return np.where(w47 > w03, i47, i03)


def _top1_16_u8(af: np.ndarray) -> np.ndarray:
    """Vectorized 4-stage binary tournament argmax along axis 0 for shape ``(16, N)``."""
    c = af[1::2] > af[0::2]
    w = np.where(c, af[1::2], af[0::2])
    idx_hi = _top1_8_u8(w)
    ar = np.arange(af.shape[1])
    lsb = c[idx_hi, ar].astype(np.uint8)
    return (idx_hi << np.uint8(1)) | lsb


def _top2_8_u8(af: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a0, a1, a2, a3, a4, a5, a6, a7 = af
    c01 = a1 > a0
    w01, l01 = np.where(c01, a1, a0), np.where(c01, a0, a1)
    iw01, il01 = np.where(c01, np.uint8(1), np.uint8(0)), np.where(c01, np.uint8(0), np.uint8(1))
    c23 = a3 > a2
    w23, l23 = np.where(c23, a3, a2), np.where(c23, a2, a3)
    iw23, il23 = np.where(c23, np.uint8(3), np.uint8(2)), np.where(c23, np.uint8(2), np.uint8(3))
    c45 = a5 > a4
    w45, l45 = np.where(c45, a5, a4), np.where(c45, a4, a5)
    iw45, il45 = np.where(c45, np.uint8(5), np.uint8(4)), np.where(c45, np.uint8(4), np.uint8(5))
    c67 = a7 > a6
    w67, l67 = np.where(c67, a7, a6), np.where(c67, a6, a7)
    iw67, il67 = np.where(c67, np.uint8(7), np.uint8(6)), np.where(c67, np.uint8(6), np.uint8(7))

    c03 = w23 > w01
    w03, iw03 = np.where(c03, w23, w01), np.where(c03, iw23, iw01)
    c1, ic1 = np.where(c03, w01, w23), np.where(c03, iw01, iw23)
    c2, ic2 = np.where(c03, l23, l01), np.where(c03, il23, il01)
    cb = c2 > c1
    s03, is03 = np.where(cb, c2, c1), np.where(cb, ic2, ic1)

    c47 = w67 > w45
    w47, iw47 = np.where(c47, w67, w45), np.where(c47, iw67, iw45)
    c1, ic1 = np.where(c47, w45, w67), np.where(c47, iw45, iw67)
    c2, ic2 = np.where(c47, l67, l45), np.where(c47, il67, il45)
    cb = c2 > c1
    s47, is47 = np.where(cb, c2, c1), np.where(cb, ic2, ic1)

    c07 = w47 > w03
    k0 = np.where(c07, iw47, iw03)
    c1, ic1 = np.where(c07, w03, w47), np.where(c07, iw03, iw47)
    c2, ic2 = np.where(c07, s47, s03), np.where(c07, is47, is03)
    k1 = np.where(c2 > c1, ic2, ic1)
    return k0, k1


def _fold_l1_xor(d_l: np.ndarray, d_r: np.ndarray, vid1: np.ndarray) -> np.ndarray:
    v = vid1.astype(np.uint32)
    p0 = (v & np.uint32(1)) << np.uint32(31)
    sk0 = ((v >> np.uint32(1)) & np.uint32(1)) << np.uint32(31)
    sk1 = ((v >> np.uint32(2)) & np.uint32(1)) << np.uint32(31)
    sk2 = ((v >> np.uint32(3)) & np.uint32(1)) << np.uint32(31)
    sk3 = ((v >> np.uint32(4)) & np.uint32(1)) << np.uint32(31)
    ps_lo = (p0, p0 ^ sk0, p0 ^ sk1, p0 ^ sk0 ^ sk1, p0 ^ sk2, p0 ^ sk0 ^ sk2, p0 ^ sk1 ^ sk2, p0 ^ sk0 ^ sk1 ^ sk2)
    ub = np.ascontiguousarray(d_r).view(np.uint32)
    out = np.empty_like(d_l)
    for idx in range(8):
        pi = ps_lo[idx]
        out[idx] = d_l[idx] + (ub[idx] ^ pi).view(np.float32)
        out[idx + 8] = d_l[idx + 8] + (ub[idx + 8] ^ pi ^ sk3).view(np.float32)
    return out


def _fold_l2_xor(du_l: np.ndarray, du_r: np.ndarray, vid2: np.ndarray) -> np.ndarray:
    v = vid2.astype(np.uint32)
    p0 = (v & np.uint32(1)) << np.uint32(31)
    sk0 = ((v >> np.uint32(1)) & np.uint32(1)) << np.uint32(31)
    sk1 = ((v >> np.uint32(2)) & np.uint32(1)) << np.uint32(31)
    sk2 = ((v >> np.uint32(3)) & np.uint32(1)) << np.uint32(31)
    ps = (p0, p0 ^ sk0, p0 ^ sk1, p0 ^ sk0 ^ sk1)
    ub = np.ascontiguousarray(du_r).view(np.uint32)
    out = np.empty_like(du_l)
    for idx in range(4):
        pi = ps[idx]
        out[idx] = du_l[idx] + (ub[idx] ^ pi).view(np.float32)
        out[idx + 4] = du_l[idx + 4] + (ub[idx + 4] ^ pi ^ sk2).view(np.float32)
    return out


def _prep_l5_half_weighted(
    y_half: np.ndarray,
    om_c: np.ndarray,
    *,
    z_max: int = 3,
) -> tuple[np.ndarray, ...]:
    """Exact diagonal-weighted float64 preparation for half ``h in {0, 1}``."""
    z_hi = float(z_max)
    with np.errstate(over="ignore", invalid="ignore"):
        u0 = 0.25 * y_half
        u1 = u0 - 0.5
        z0 = np.clip(np.rint(u0), 0.0, z_hi)
        z1 = np.clip(np.rint(u1), 0.0, z_hi)
        res0 = 4.0 * z0 - y_half
        res1 = (2.0 + 4.0 * z1) - y_half

        e0 = om_c * (res0 * res0)
        e1 = om_c * (res1 * res1)

        can0_p = z0 + 1.0 <= z_hi
        can0_m = z0 - 1.0 >= 0.0
        c0_p = np.where(can0_p, om_c * (16.0 + 8.0 * res0), np.inf)
        c0_m = np.where(can0_m, om_c * (16.0 - 8.0 * res0), np.inf)
        use0_p = can0_p & ((~can0_m) | (c0_p <= c0_m))
        d0 = np.maximum(0.0, np.minimum(c0_p, c0_m))
        step0 = np.where(use0_p, 1, -1).astype(np.int64)

        can1_p = z1 + 1.0 <= z_hi
        can1_m = z1 - 1.0 >= 0.0
        c1_p = np.where(can1_p, om_c * (16.0 + 8.0 * res1), np.inf)
        c1_m = np.where(can1_m, om_c * (16.0 - 8.0 * res1), np.inf)
        use1_p = can1_p & ((~can1_m) | (c1_p <= c1_m))
        d1 = np.maximum(0.0, np.minimum(c1_p, c1_m))
        step1 = np.where(use1_p, 1, -1).astype(np.int64)

        base_f64 = 0.5 * np.sum(e0 + e1, axis=1)
        diff_f64 = 0.5 * (e1 - e0)
        d_lo = np.min(np.minimum(d0, d1), axis=1)
        sum_abs_diff = np.sum(np.abs(diff_f64), axis=1)

    if (
        not bool(np.all(np.isfinite(base_f64)))
        or not bool(np.all(np.isfinite(diff_f64)))
        or not bool(np.all(np.isfinite(d0)))
        or not bool(np.all(np.isfinite(d1)))
    ):
        raise ValueError("Weighted squared distance overflows float64 representation")

    z0_i = z0.astype(np.int64)
    z1_i = z1.astype(np.int64)
    p0_mask = _pack_lsb_u32(z0_i)
    p1_mask = _pack_lsb_u32(z1_i)
    dp_mask = p0_mask ^ p1_mask
    p0_par = _bitmask_parity_u32(p0_mask)
    return (
        y_half,
        om_c,
        z0_i,
        z1_i,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        diff_f64,
        d_lo,
        sum_abs_diff,
    )


def _l0_half_lb_both_weighted(
    yb: np.ndarray,
    omb: np.ndarray,
    *,
    z_max: int,
    z_coords: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact diagonal-weighted unconstrained ``L_0`` lower bounds for halves ``h in {0, 1}``."""
    yb1 = yb - 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        if z_coords is not None:
            g_all = np.concatenate([z_coords, 2.0 + z_coords])
            e_min0 = np.min((yb[:, :, None] - g_all[None, None, :]) ** 2, axis=2)
            e_min1 = np.min((yb1[:, :, None] - g_all[None, None, :]) ** 2, axis=2)
            return np.sum(omb * e_min0, axis=1), np.sum(omb * e_min1, axis=1)
        hi_e = float(2 * z_max + 1)
        d0 = yb - 2.0 * np.clip(np.rint(0.5 * yb), 0.0, hi_e)
        d1 = yb1 - 2.0 * np.clip(np.rint(0.5 * yb1), 0.0, hi_e)
        return np.sum(omb * (d0 * d0), axis=1), np.sum(omb * (d1 * d1), axis=1)


def _prep_l1_fht_weighted(
    prep: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute SoA coset-signed ``(d_l, d_r)``, Level-1 ``RM(1,4)`` FHT ``fv``, and ``m_base``."""
    tab = _get_l5_plotkin_tables()
    diff_f64 = prep[11]
    b_dim = diff_f64.shape[0]
    m_cnt = 32
    bm_cnt = b_dim * m_cnt

    row_max = np.max(np.abs(diff_f64), axis=1)
    if float(np.max(row_max)) > 1e15:
        scale_1d: np.ndarray | None = np.maximum(row_max, 1e-30)
        diff_t = np.ascontiguousarray((diff_f64 / scale_1d[:, None]).T, dtype=np.float32)
    else:
        scale_1d = None
        diff_t = np.ascontiguousarray(diff_f64.T, dtype=np.float32)

    m_base = np.sum(np.maximum(np.abs(diff_t[:16]), np.abs(diff_t[16:])), axis=0)
    xd = (diff_t[:, :, None] * tab["u_sgn_t_f32"][:, None, :]).reshape(_L5_DIM, bm_cnt)
    d_l = xd[:16]
    d_r = xd[16:]
    dv = _minsum_f32(d_l, d_r)
    fv = tab["h16_f32"] @ dv
    abs_fv = np.abs(fv)
    return d_l, d_r, fv, abs_fv, m_base, scale_1d


def _p_half_f64(b_bits_u8: np.ndarray, z_sel: np.ndarray, z_coords: np.ndarray | None) -> np.ndarray:
    if z_coords is None:
        return ((b_bits_u8.astype(np.int64) << 1) + (z_sel << 2)).astype(np.float64)
    return 2.0 * b_bits_u8.astype(np.float64) + z_coords[z_sel]


def _scatter_best_weighted(
    vi: np.ndarray,
    d2: np.ndarray,
    z_sel: np.ndarray,
    vm: np.ndarray,
    cm: np.ndarray,
    *,
    half_val: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
) -> None:
    """Zero-Python-loop per-vector argmin scatter preserving exact first-tie semantics."""
    imp = np.nonzero(d2 < cur_best_d2[vi])[0]
    n_imp = len(imp)
    if n_imp == 0:
        return
    if n_imp == 1:
        pos = imp[0]
        v_i = vi[pos]
        cur_best_d2[v_i] = d2[pos]
        cur_best_z[v_i] = z_sel[pos]
        cur_best_h[v_i] = half_val
        cur_best_m[v_i] = vm[pos]
        cur_best_cmask[v_i] = cm[pos]
        return
    vi_i = vi[imp]
    d2_i = d2[imp]
    if bool(np.all(vi_i[1:] > vi_i[:-1])):
        win = imp
        bi = vi_i
    else:
        order = np.lexsort((d2_i, vi_i))
        vi_s = vi_i[order]
        first = np.empty(n_imp, dtype=bool)
        first[0] = True
        first[1:] = vi_s[1:] != vi_s[:-1]
        sel = order[first]
        win = imp[sel]
        bi = vi_i[sel]
    cur_best_d2[bi] = d2[win]
    cur_best_z[bi] = z_sel[win]
    cur_best_h[bi] = half_val
    cur_best_m[bi] = vm[win]
    cur_best_cmask[bi] = cm[win]


def _seed_weighted_cosets_1x1(
    prep: tuple[np.ndarray, ...],
    l1_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    *,
    half_val: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    z_coords: np.ndarray | None = None,
    k_seed: int = 32,
    prune_by_best: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-Python-loop vectorized ``L1=1, L2=1`` weighted Plotkin warmup across up to ``k_seed`` cosets."""
    (
        y_half,
        om_c,
        z0_i,
        z1_i,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        _diff_f64,
        d_lo,
        sum_abs_diff,
    ) = prep
    d_l, d_r, fv, abs_fv, m_base, scale_1d = l1_data
    tab = _get_l5_plotkin_tables()
    u_masks = tab["u_masks"]
    p_bits = tab["p_bits"]
    b_dim = y_half.shape[0]
    m_cnt = 32
    bm_cnt = b_dim * m_cnt
    ar_bm = np.arange(bm_cnt)

    k1_0 = _top1_16_u8(abs_fv)
    fv_0 = fv[k1_0, ar_bm]
    af_0 = abs_fv[k1_0, ar_bm].reshape(b_dim, m_cnt)

    ks = min(k_seed, m_cnt)
    if prune_by_best:
        cush_all = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
        thresh_f64 = base_f64 - cur_best_d2 - cush_all
        with np.errstate(over="ignore"):
            thresh_b = (
                (thresh_f64 / scale_1d).astype(np.float32)
                if scale_1d is not None
                else thresh_f64.astype(np.float32)
            )
        need_af = thresh_b - m_base
        active_v: np.ndarray | None = np.nonzero(np.max(af_0, axis=1) > need_af)[0]
        if len(active_v) == 0:
            return k1_0, fv_0, af_0
    else:
        active_v = None

    if active_v is None and ks == m_cnt:
        v_idx = np.arange(b_dim, dtype=np.intp)
        n_act = b_dim
        top_m: np.ndarray | None = None
        vid1 = (k1_0 << np.uint8(1)) | (fv_0 < 0.0).astype(np.uint8)
        du = _fold_l1_xor(d_l, d_r, vid1)
        n_cols = bm_cnt
    else:
        v_idx = np.arange(b_dim, dtype=np.intp) if active_v is None else active_v
        n_act = len(v_idx)
        af_act = af_0 if active_v is None else af_0[active_v]
        if ks == m_cnt:
            top_m = np.broadcast_to(np.arange(m_cnt, dtype=np.intp)[None, :], (n_act, m_cnt))
        else:
            top_m = np.argpartition(af_act, -ks, axis=1)[:, -ks:]
        sbm = (v_idx[:, None] * m_cnt + top_m).reshape(-1)
        vid1 = (k1_0[sbm] << np.uint8(1)) | (fv_0[sbm] < 0.0).astype(np.uint8)
        du = _fold_l1_xor(d_l[:, sbm], d_r[:, sbm], vid1)
        n_cols = len(sbm)

    du_l = du[:8]
    du_r = du[8:]
    dv2 = _minsum_f32(du_l, du_r)
    fv2 = tab["h8_f32"] @ dv2
    k2 = _top1_8_u8(np.abs(fv2))
    fv2_sel = fv2[k2, np.arange(n_cols)]
    vid2 = (k2 << np.uint8(1)) | (fv2_sel < 0.0).astype(np.uint8)
    du2 = _fold_l2_xor(du_l, du_r, vid2)

    a0, a1, a2, a3, a4, a5, a6, a7 = np.abs(du2)
    corr = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
    b0, b1, b2, b3, b4, b5, b6, b7 = du2 < 0.0
    odd = b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7
    u8 = (
        b0.astype(np.uint8)
        | (b1.astype(np.uint8) << np.uint8(1))
        | (b2.astype(np.uint8) << np.uint8(2))
        | (b3.astype(np.uint8) << np.uint8(3))
        | (b4.astype(np.uint8) << np.uint8(4))
        | (b5.astype(np.uint8) << np.uint8(5))
        | (b6.astype(np.uint8) << np.uint8(6))
        | (b7.astype(np.uint8) << np.uint8(7))
    )
    c01 = a1 < a0
    m01, i01 = np.where(c01, a1, a0), np.where(c01, np.uint8(2), np.uint8(1))
    c23 = a3 < a2
    m23, i23 = np.where(c23, a3, a2), np.where(c23, np.uint8(8), np.uint8(4))
    c45 = a5 < a4
    m45, i45 = np.where(c45, a5, a4), np.where(c45, np.uint8(32), np.uint8(16))
    c67 = a7 < a6
    m67, i67 = np.where(c67, a7, a6), np.where(c67, np.uint8(128), np.uint8(64))
    c03 = m23 < m01
    m03, i03 = np.where(c03, m23, m01), np.where(c03, i23, i01)
    c47 = m67 < m45
    m47, i47 = np.where(c47, m67, m45), np.where(c47, i67, i45)
    c07 = m47 < m03
    min_a, min_bit = np.where(c07, m47, m03), np.where(c07, i47, i03)
    corr_bm = np.where(odd, corr - 2.0 * min_a, corr).reshape(n_act, ks)
    u8_32 = np.where(odd, u8 ^ min_bit, u8).astype(np.uint32)

    vm8 = tab["rm13_mask"][vid2].astype(np.uint32)
    vm16 = tab["rm14_mask_inter"][vid1]
    c_l = u8_32 | ((u8_32 ^ vm8) << np.uint32(8))
    c_mask = (c_l | ((c_l ^ vm16) << np.uint32(16))).reshape(n_act, ks)

    if top_m is None:
        um = u_masks[None, :]
        pb_m = p_bits[None, :]
    else:
        um = u_masks[top_m]
        pb_m = p_bits[top_m]
    dp_a = dp_mask[v_idx][:, None]
    mu = dp_a ^ um
    pi_m = (p0_par[v_idx][:, None] ^ pb_m ^ _bitmask_parity_u32(um & dp_a)).astype(np.uint8)
    nf = pi_m ^ _bitmask_parity_u32(c_mask & mu)

    base_a = base_f64[v_idx]
    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff[v_idx] + 1e-11 * np.abs(base_a))
    sc_a = scale_1d[v_idx] if scale_1d is not None else None
    row_idx = np.arange(n_act)

    # Best zero-flip coset per active vector (strictly unique vector indices, zero loops)
    corr_zf = np.where(nf == 0, corr_bm, -np.inf)
    j_zf = np.argmax(corr_zf, axis=1)
    best_c_zf = corr_zf[row_idx, j_zf].astype(np.float64)
    if sc_a is not None:
        best_c_zf = best_c_zf * sc_a
    imp_zf = (base_a - best_c_zf) < (cur_best_d2[v_idx] + cush)
    if bool(np.any(imp_zf)):
        ri = np.nonzero(imp_zf)[0]
        vi = v_idx[ri]
        jj = j_zf[ri]
        mm = (jj if top_m is None else top_m[ri, jj]).astype(np.uint8)
        cm = c_mask[ri, jj]
        bm = cm ^ u_masks[mm]
        b_bits = _u32_masks_to_bits_u8(bm)
        z_sel = np.where(b_bits == 1, z1_i[vi], z0_i[vi])
        diff_ex = y_half[vi] - _p_half_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(om_c[vi] * (diff_ex * diff_ex), axis=1)
        better = d2_ex < cur_best_d2[vi]
        if bool(np.any(better)):
            bi = vi[better]
            cur_best_d2[bi] = d2_ex[better]
            cur_best_z[bi] = z_sel[better]
            cur_best_h[bi] = half_val
            cur_best_m[bi] = mm[better]
            cur_best_cmask[bi] = cm[better]

    # Best one-flip coset per active vector if its lower bound beats cur_best_d2
    corr_of = np.where(nf == 1, corr_bm, -np.inf)
    j_of = np.argmax(corr_of, axis=1)
    best_c_of = corr_of[row_idx, j_of].astype(np.float64)
    if sc_a is not None:
        best_c_of = best_c_of * sc_a
    need_of = (base_a - best_c_of + d_lo[v_idx]) < (cur_best_d2[v_idx] + cush)
    if bool(np.any(need_of)):
        ri = np.nonzero(need_of)[0]
        vi = v_idx[ri]
        jj = j_of[ri]
        mm = (jj if top_m is None else top_m[ri, jj]).astype(np.uint8)
        cm = c_mask[ri, jj]
        bm = cm ^ u_masks[mm]
        b_bits = _u32_masks_to_bits_u8(bm)
        b_is1 = b_bits == 1
        d_sel = np.where(b_is1, d1[vi], d0[vi])
        s_sel = np.where(b_is1, step1[vi], step0[vi])
        fidx = np.argmin(d_sel, axis=1)
        z_sel = np.where(b_is1, z1_i[vi], z0_i[vi]).copy()
        ar_v = np.arange(len(vi))
        z_sel[ar_v, fidx] += s_sel[ar_v, fidx]
        diff_ex = y_half[vi] - _p_half_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(om_c[vi] * (diff_ex * diff_ex), axis=1)
        better = d2_ex < cur_best_d2[vi]
        if bool(np.any(better)):
            bi = vi[better]
            cur_best_d2[bi] = d2_ex[better]
            cur_best_z[bi] = z_sel[better]
            cur_best_h[bi] = half_val
            cur_best_m[bi] = mm[better]
            cur_best_cmask[bi] = cm[better]

    return k1_0, fv_0, af_0


def _eval_weighted_plotkin_branches(
    prep: tuple[np.ndarray, ...],
    *,
    half_val: int,
    vi: np.ndarray,
    vm: np.ndarray,
    vid1: np.ndarray,
    d_l: np.ndarray,
    d_r: np.ndarray,
    scale_1d: np.ndarray | None,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    z_coords: np.ndarray | None = None,
) -> None:
    """Evaluate sparse surviving Level-1 weighted Plotkin branches through L2 + exact ``RM(2,3)`` leaf."""
    s_cnt = len(vi)
    if s_cnt == 0:
        return

    (
        y_half,
        om_c,
        z0_i,
        z1_i,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        _diff_f64,
        d_lo,
        sum_abs_diff,
    ) = prep

    tab = _get_l5_plotkin_tables()
    u_masks = tab["u_masks"]
    p_bits = tab["p_bits"]
    rm13_mask = tab["rm13_mask"]
    rm14_mask = tab["rm14_mask_inter"]
    m_cnt = 32

    sbm = vi * m_cnt + vm
    du = _fold_l1_xor(d_l[:, sbm], d_r[:, sbm], vid1)
    du_l = du[:8]
    du_r = du[8:]

    m2 = np.sum(np.maximum(np.abs(du_l), np.abs(du_r)), axis=0)
    dv2 = _minsum_f32(du_l, du_r)
    fv2 = tab["h8_f32"] @ dv2
    abs_fv2 = np.abs(fv2)

    k2_0, k2_1 = _top2_8_u8(abs_fv2)
    k2 = np.stack((k2_0, k2_1), axis=0)
    ar_s = np.arange(s_cnt)
    fv2_sel = fv2[k2, ar_s[None, :]]
    af2_sel = abs_fv2[k2, ar_s[None, :]]

    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
    thresh_f64 = base_f64 - cur_best_d2 - cush
    with np.errstate(over="ignore"):
        thresh_s = (
            (thresh_f64[vi] / scale_1d[vi]).astype(np.float32)
            if scale_1d is not None
            else thresh_f64[vi].astype(np.float32)
        )
    keep_l2, keep_s = np.nonzero((m2[None, :] + af2_sel) > thresh_s[None, :])
    if len(keep_s) == 0:
        return

    vi_f = vi[keep_s]
    vm_f = vm[keep_s]
    vid1_f = vid1[keep_s]
    vid2_f = (k2[keep_l2, keep_s] << np.uint8(1)) | (fv2_sel[keep_l2, keep_s] < 0.0).astype(np.uint8)
    du2 = _fold_l2_xor(du_l[:, keep_s], du_r[:, keep_s], vid2_f)

    # Exact RM(2,3) even-parity 8-bit leaf
    a0, a1, a2, a3, a4, a5, a6, a7 = np.abs(du2)
    corr = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
    b0, b1, b2, b3, b4, b5, b6, b7 = du2 < 0.0
    odd = b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7
    u8 = (
        b0.astype(np.uint8)
        | (b1.astype(np.uint8) << np.uint8(1))
        | (b2.astype(np.uint8) << np.uint8(2))
        | (b3.astype(np.uint8) << np.uint8(3))
        | (b4.astype(np.uint8) << np.uint8(4))
        | (b5.astype(np.uint8) << np.uint8(5))
        | (b6.astype(np.uint8) << np.uint8(6))
        | (b7.astype(np.uint8) << np.uint8(7))
    )

    c01 = a1 < a0
    m01, i01 = np.where(c01, a1, a0), np.where(c01, np.uint8(2), np.uint8(1))
    c23 = a3 < a2
    m23, i23 = np.where(c23, a3, a2), np.where(c23, np.uint8(8), np.uint8(4))
    c45 = a5 < a4
    m45, i45 = np.where(c45, a5, a4), np.where(c45, np.uint8(32), np.uint8(16))
    c67 = a7 < a6
    m67, i67 = np.where(c67, a7, a6), np.where(c67, np.uint8(128), np.uint8(64))
    c03 = m23 < m01
    m03, i03 = np.where(c03, m23, m01), np.where(c03, i23, i01)
    c47 = m67 < m45
    m47, i47 = np.where(c47, m67, m45), np.where(c47, i67, i45)
    c07 = m47 < m03
    min_a, min_bit = np.where(c07, m47, m03), np.where(c07, i47, i03)

    corr = np.where(odd, corr - 2.0 * min_a, corr)
    u8 = np.where(odd, u8 ^ min_bit, u8)

    with np.errstate(over="ignore"):
        thresh_f = (
            (thresh_f64[vi_f] / scale_1d[vi_f]).astype(np.float32)
            if scale_1d is not None
            else thresh_f64[vi_f].astype(np.float32)
        )
    surv = np.nonzero(corr > thresh_f)[0]
    if len(surv) == 0:
        return

    vi_w = vi_f[surv]
    vm_w = vm_f[surv].astype(np.uint8)
    u8_w = u8[surv].astype(np.uint32)
    vm8_w = rm13_mask[vid2_f[surv]].astype(np.uint32)
    vm16_w = rm14_mask[vid1_f[surv]]
    c_l_w = u8_w | ((u8_w ^ vm8_w) << np.uint32(8))
    cm_w = c_l_w | ((c_l_w ^ vm16_w) << np.uint32(16))

    um_w = u_masks[vm_w]
    dp_w = dp_mask[vi_w]
    mu_w = dp_w ^ um_w
    pi_m_w = (p0_par[vi_w] ^ p_bits[vm_w] ^ _bitmask_parity_u32(um_w & dp_w)).astype(np.uint8)
    nf_w = pi_m_w ^ _bitmask_parity_u32(cm_w & mu_w)

    # 1. Zero-flip exact weighted float64 evaluation (zero-loop scatter)
    zf_pos = np.nonzero(nf_w == 0)[0]
    if len(zf_pos) > 0:
        vi_z = vi_w[zf_pos]
        vm_z = vm_w[zf_pos]
        cm_z = cm_w[zf_pos]
        bm_z = cm_z ^ um_w[zf_pos]
        b_bits = _u32_masks_to_bits_u8(bm_z)
        z_sel = np.where(b_bits == 1, z1_i[vi_z], z0_i[vi_z])
        diff_ex = y_half[vi_z] - _p_half_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(om_c[vi_z] * (diff_ex * diff_ex), axis=1)
        _scatter_best_weighted(
            vi_z,
            d2_ex,
            z_sel,
            vm_z,
            cm_z,
            half_val=half_val,
            cur_best_d2=cur_best_d2,
            cur_best_z=cur_best_z,
            cur_best_h=cur_best_h,
            cur_best_m=cur_best_m,
            cur_best_cmask=cur_best_cmask,
        )

    # 2. One-flip + 2-bit leaf_alt parity toggle exact weighted float64 evaluation
    of_cand = np.nonzero(nf_w == 1)[0]
    if len(of_cand) == 0:
        return

    vi_o = vi_w[of_cand]
    corr_o = corr[surv[of_cand]].astype(np.float64)
    if scale_1d is not None:
        corr_o = corr_o * scale_1d[vi_o]
    keep_o = np.nonzero((base_f64[vi_o] - corr_o + d_lo[vi_o]) < (cur_best_d2[vi_o] + cush[vi_o]))[0]
    if len(keep_o) > 0:
        oc = of_cand[keep_o]
        vi_k = vi_w[oc]
        vm_k = vm_w[oc]
        cm_k = cm_w[oc]
        bm_k = cm_k ^ um_w[oc]
        b_bits = _u32_masks_to_bits_u8(bm_k)
        b_is1 = b_bits == 1
        d_sel = np.where(b_is1, d1[vi_k], d0[vi_k])
        s_sel = np.where(b_is1, step1[vi_k], step0[vi_k])
        fidx = np.argmin(d_sel, axis=1)
        z_sel = np.where(b_is1, z1_i[vi_k], z0_i[vi_k]).copy()
        ar_k = np.arange(len(oc))
        z_sel[ar_k, fidx] += s_sel[ar_k, fidx]
        diff_ex = y_half[vi_k] - _p_half_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(om_c[vi_k] * (diff_ex * diff_ex), axis=1)
        _scatter_best_weighted(
            vi_k,
            d2_ex,
            z_sel,
            vm_k,
            cm_k,
            half_val=half_val,
            cur_best_d2=cur_best_d2,
            cur_best_z=cur_best_z,
            cur_best_h=cur_best_h,
            cur_best_m=cur_best_m,
            cur_best_cmask=cur_best_cmask,
        )

    # 2-bit leaf parity toggle
    mu_o = mu_w[of_cand]
    par_tog = (
        (mu_o ^ (mu_o >> np.uint32(8)) ^ (mu_o >> np.uint32(16)) ^ (mu_o >> np.uint32(24)))
        & np.uint32(0xFF)
    ).astype(np.uint8)
    ok_alt = np.nonzero((par_tog != 0) & (par_tog != 255))[0]
    if len(ok_alt) > 0:
        oa = of_cand[ok_alt]
        du2_a = du2[:, surv[oa]]
        u8_a = u8[surv[oa]]
        pt_a = par_tog[ok_alt]
        bit_is_1 = ((u8_a[None, :] >> _SHIFTS8_U8) & np.uint8(1)) == 1
        cost = np.where(bit_is_1, -2.0 * du2_a, 2.0 * du2_a)
        tog_1 = ((pt_a[None, :] >> _SHIFTS8_U8) & np.uint8(1)) == 1
        c1 = np.where(tog_1, cost, np.inf)
        c0 = np.where(~tog_1, cost, np.inf)
        i1 = np.argmin(c1, axis=0)
        i0 = np.argmin(c0, axis=0)
        ar_a = np.arange(len(oa))
        new_corr = corr[surv[oa]] - (c1[i1, ar_a] + c0[i0, ar_a])
        vi_a = vi_w[oa]
        new_corr_f64 = new_corr.astype(np.float64) * (scale_1d[vi_a] if scale_1d is not None else 1.0)
        keep_a = np.nonzero((base_f64[vi_a] - new_corr_f64) < (cur_best_d2[vi_a] + cush[vi_a]))[0]
        if len(keep_a) > 0:
            oa2 = oa[keep_a]
            vi_k = vi_w[oa2]
            vm_k = vm_w[oa2]
            u8_new = (
                u8_a[keep_a].astype(np.uint32)
                ^ (np.uint32(1) << i1[keep_a].astype(np.uint32))
                ^ (np.uint32(1) << i0[keep_a].astype(np.uint32))
            )
            vm8_k = rm13_mask[vid2_f[surv[oa2]]].astype(np.uint32)
            vm16_k = rm14_mask[vid1_f[surv[oa2]]]
            c_l_k = u8_new | ((u8_new ^ vm8_k) << np.uint32(8))
            cm_k = c_l_k | ((c_l_k ^ vm16_k) << np.uint32(16))
            bm_k = cm_k ^ u_masks[vm_k]
            b_bits = _u32_masks_to_bits_u8(bm_k)
            z_sel = np.where(b_bits == 1, z1_i[vi_k], z0_i[vi_k])
            diff_ex = y_half[vi_k] - _p_half_f64(b_bits, z_sel, z_coords)
            d2_ex = np.sum(om_c[vi_k] * (diff_ex * diff_ex), axis=1)
            _scatter_best_weighted(
                vi_k,
                d2_ex,
                z_sel,
                vm_k,
                cm_k,
                half_val=half_val,
                cur_best_d2=cur_best_d2,
                cur_best_z=cur_best_z,
                cur_best_h=cur_best_h,
                cur_best_m=cur_best_m,
                cur_best_cmask=cur_best_cmask,
            )


def _weighted_plotkin2_cascade_half(
    prep: tuple[np.ndarray, ...],
    l1_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    k1_seed_info: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    half_val: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    z_coords: np.ndarray | None = None,
) -> None:
    """Lossless exact-bound-pruned cascading ``B2_4x2`` (``L1=4, L2=2``) pass across all 32 cosets."""
    d_l, d_r, fv, abs_fv, m_base, scale_1d = l1_data
    k1_0, fv_0, af_0 = k1_seed_info
    base_f64 = prep[10]
    sum_abs_diff = prep[13]
    m_cnt = 32

    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
    thresh_f64 = base_f64 - cur_best_d2 - cush
    with np.errstate(over="ignore"):
        thresh_b = (
            (thresh_f64 / scale_1d).astype(np.float32)
            if scale_1d is not None
            else thresh_f64.astype(np.float32)
        )
    need_af = thresh_b - m_base

    # Exact Level-0 coset pre-filter: m_base + af_0 >= max_{c in RM(2,5)} <c, xd>
    pi_cur, pm_cur = np.nonzero(af_0 > need_af[:, None])
    if len(pi_cur) == 0:
        return
    pbm_cur = pi_cur * m_cnt + pm_cur
    k_cur = k1_0[pbm_cur]
    fv_cur = fv_0[pbm_cur]

    vi_parts = [pi_cur]
    vm_parts = [pm_cur]
    vid1_parts = [(k_cur << np.uint8(1)) | (fv_cur < 0.0).astype(np.uint8)]

    # Progressive L1=4 cascade: shrink active coset columns as |fv| descends below need_af
    abs_cur = abs_fv[:, pbm_cur]
    fv_mat = fv[:, pbm_cur]
    need_cur = need_af[pi_cur]
    for _rank in range(1, 4):
        ar_c = np.arange(len(pi_cur))
        abs_cur[k_cur, ar_c] = -1.0
        k_next = _top1_16_u8(abs_cur)
        af_next = abs_cur[k_next, ar_c]
        keep = np.nonzero(af_next > need_cur)[0]
        if len(keep) == 0:
            break
        pi_cur = pi_cur[keep]
        pm_cur = pm_cur[keep]
        k_cur = k_next[keep]
        abs_cur = abs_cur[:, keep]
        fv_mat = fv_mat[:, keep]
        need_cur = need_cur[keep]
        fv_next = fv_mat[k_cur, np.arange(len(keep))]
        vi_parts.append(pi_cur)
        vm_parts.append(pm_cur)
        vid1_parts.append((k_cur << np.uint8(1)) | (fv_next < 0.0).astype(np.uint8))

    _eval_weighted_plotkin_branches(
        prep,
        half_val=half_val,
        vi=np.concatenate(vi_parts),
        vm=np.concatenate(vm_parts),
        vid1=np.concatenate(vid1_parts),
        d_l=d_l,
        d_r=d_r,
        scale_1d=scale_1d,
        cur_best_d2=cur_best_d2,
        cur_best_z=cur_best_z,
        cur_best_h=cur_best_h,
        cur_best_m=cur_best_m,
        cur_best_cmask=cur_best_cmask,
        z_coords=z_coords,
    )


def _eval_weighted_b2_4x2_half(
    prep: tuple[np.ndarray, ...],
    *,
    half_val: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    z_coords: np.ndarray | None = None,
) -> None:
    """Vectorized weighted Plotkin-Dumer ``B2_4x2`` (``L1=4, L2=2``) over all 32 ``L_5`` cosets."""
    if prep[0].shape[0] == 0:
        return
    l1_data = _prep_l1_fht_weighted(prep)
    k1_info = _seed_weighted_cosets_1x1(
        prep,
        l1_data,
        half_val=half_val,
        cur_best_d2=cur_best_d2,
        cur_best_z=cur_best_z,
        cur_best_h=cur_best_h,
        cur_best_m=cur_best_m,
        cur_best_cmask=cur_best_cmask,
        z_coords=z_coords,
        k_seed=32,
        prune_by_best=False,
    )
    _weighted_plotkin2_cascade_half(
        prep,
        l1_data,
        k1_info,
        half_val=half_val,
        cur_best_d2=cur_best_d2,
        cur_best_z=cur_best_z,
        cur_best_h=cur_best_h,
        cur_best_m=cur_best_m,
        cur_best_cmask=cur_best_cmask,
        z_coords=z_coords,
    )


def _decode_l5_weighted_batch(
    v: np.ndarray,
    om_c: np.ndarray,
    *,
    z_max: int,
    z_coords: np.ndarray | None,
    sh0: float,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """L0-half-ordered, 1x1-seeded, coset-pre-filtered weighted ``B2_4x2`` ``L_5`` CPU CVP solver."""
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    b_sz = int(batch_size)
    if b_sz <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    sh0_f = _validate_real_scalar(sh0, "sh0")

    v_raw = np.asarray(v)
    if v_raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"v must be a real numeric array, got dtype {v_raw.dtype}")
    v_arr = np.asarray(v_raw, dtype=np.float64)
    if v_arr.ndim < 1 or v_arr.shape[-1] != _L5_DIM:
        raise ValueError(f"Expected last dim {_L5_DIM}, got {v_arr.shape}")
    if not bool(np.all(np.isfinite(v_arr))):
        raise ValueError("v must contain only finite values (found NaN or Inf)")

    om_raw = np.asarray(om_c)
    if om_raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"om_c must be a real numeric array, got dtype {om_raw.dtype}")
    om_f64 = np.asarray(om_raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(om_f64))) or bool(np.any(om_f64 < 0.0)):
        raise ValueError("om_c must contain only finite non-negative values")

    with np.errstate(over="ignore"):
        v2 = v_arr.reshape(-1, _L5_DIM) - sh0_f
    if not bool(np.all(np.isfinite(v2))):
        raise ValueError("v must contain only finite values (v - sh0 overflows float64)")
    try:
        om2 = np.broadcast_to(om_f64, v_arr.shape).reshape(-1, _L5_DIM)
    except ValueError as exc:
        raise ValueError(f"om_c shape {om_raw.shape} is not broadcastable to v shape {v_arr.shape}") from exc

    n_vecs = v2.shape[0]
    if n_vecs == 0:
        return (
            np.zeros((0, _L5_DIM), dtype=np.float64),
            np.zeros((0, _L5_DIM), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint16),
        )

    tab = _get_l5_plotkin_tables()
    u_masks = tab["u_masks"]

    best_d2 = np.full((n_vecs,), np.inf, dtype=np.float64)
    best_z = np.zeros((n_vecs, _L5_DIM), dtype=np.int64)
    best_h = np.zeros((n_vecs,), dtype=np.uint8)
    best_m = np.zeros((n_vecs,), dtype=np.uint8)
    best_cmask = np.zeros((n_vecs,), dtype=np.uint32)

    for start in range(0, n_vecs, b_sz):
        end = min(start + b_sz, n_vecs)
        yb = v2[start:end]
        omb = om2[start:end]
        b_len = yb.shape[0]
        d2_b = best_d2[start:end]
        z_b = best_z[start:end]
        h_b = best_h[start:end]
        m_b = best_m[start:end]
        cm_b = best_cmask[start:end]

        # 1. Exact weighted L0 half ordering: put each vector's lower-L0 half in Pass 1.
        l0_0, l0_1 = _l0_half_lb_both_weighted(yb, omb, z_max=z_max, z_coords=z_coords)
        if not bool(np.all(np.isfinite(l0_0))) or not bool(np.all(np.isfinite(l0_1))):
            raise ValueError("Weighted squared distance overflows float64 representation")
        h_pri = (l0_1 < l0_0).astype(np.uint8)
        l0_sec = np.where(h_pri == 0, l0_1, l0_0)
        h_sec = (np.uint8(1) - h_pri).astype(np.uint8)

        # 2. Primary half: contiguous full-coset vectorized 1x1 seed establishes tight d2_b.
        prep_pri = _prep_l5_half_weighted_warped(
            yb - h_pri.astype(np.float64)[:, None], omb, z_max=z_max, z_coords=z_coords
        )
        l1_pri = _prep_l1_fht_weighted(prep_pri)
        h_tag = np.zeros((b_len,), dtype=np.uint8)
        k1_info_p = _seed_weighted_cosets_1x1(
            prep_pri,
            l1_pri,
            half_val=1,
            cur_best_d2=d2_b,
            cur_best_z=z_b,
            cur_best_h=h_tag,
            cur_best_m=m_b,
            cur_best_cmask=cm_b,
            z_coords=z_coords,
            k_seed=32,
            prune_by_best=False,
        )
        imp_p0 = h_tag == 1
        if bool(np.any(imp_p0)):
            h_b[imp_p0] = h_pri[imp_p0]

        # 3. Secondary half: L0-prune (~86-97% eliminated under anisotropic H_ii), then cross-seed.
        eps_l0 = np.maximum(1e-9, 1e-11 * np.maximum(d2_b, 1.0))
        surv = np.nonzero(l0_sec <= d2_b + eps_l0)[0]
        prep_sec: tuple[np.ndarray, ...] | None = None
        l1_sec: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None
        k1_info_s: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        z_s: np.ndarray | None = None
        h_s: np.ndarray | None = None
        m_s: np.ndarray | None = None
        cm_s: np.ndarray | None = None
        if len(surv) > 0:
            prep_sec = _prep_l5_half_weighted_warped(
                yb[surv] - h_sec[surv].astype(np.float64)[:, None],
                omb[surv],
                z_max=z_max,
                z_coords=z_coords,
            )
            l1_sec = _prep_l1_fht_weighted(prep_sec)
            d2_s = d2_b[surv].copy()
            z_s = np.empty((len(surv), _L5_DIM), dtype=np.int64)
            h_s = np.zeros((len(surv),), dtype=np.uint8)
            m_s = np.empty((len(surv),), dtype=np.uint8)
            cm_s = np.empty((len(surv),), dtype=np.uint32)
            k1_info_s = _seed_weighted_cosets_1x1(
                prep_sec,
                l1_sec,
                half_val=1,
                cur_best_d2=d2_s,
                cur_best_z=z_s,
                cur_best_h=h_s,
                cur_best_m=m_s,
                cur_best_cmask=cm_s,
                z_coords=z_coords,
                k_seed=8,
                prune_by_best=True,
            )
            imp_s0 = h_s == 1
            if bool(np.any(imp_s0)):
                idx_imp = surv[imp_s0]
                d2_b[idx_imp] = d2_s[imp_s0]
                z_b[idx_imp] = z_s[imp_s0]
                h_b[idx_imp] = h_sec[idx_imp]
                m_b[idx_imp] = m_s[imp_s0]
                cm_b[idx_imp] = cm_s[imp_s0]

        # 4. Refine primary half via lossless coset-pre-filtered B2_4x2 cascade.
        h_tag.fill(0)
        _weighted_plotkin2_cascade_half(
            prep_pri,
            l1_pri,
            k1_info_p,
            half_val=1,
            cur_best_d2=d2_b,
            cur_best_z=z_b,
            cur_best_h=h_tag,
            cur_best_m=m_b,
            cur_best_cmask=cm_b,
            z_coords=z_coords,
        )
        imp_p1 = h_tag == 1
        if bool(np.any(imp_p1)):
            h_b[imp_p1] = h_pri[imp_p1]

        # 5. Refine surviving secondary half with final tightened d2_b.
        if len(surv) > 0:
            assert (
                prep_sec is not None
                and l1_sec is not None
                and k1_info_s is not None
                and z_s is not None
                and h_s is not None
                and m_s is not None
                and cm_s is not None
            )
            d2_s = d2_b[surv].copy()
            h_s.fill(0)
            _weighted_plotkin2_cascade_half(
                prep_sec,
                l1_sec,
                k1_info_s,
                half_val=1,
                cur_best_d2=d2_s,
                cur_best_z=z_s,
                cur_best_h=h_s,
                cur_best_m=m_s,
                cur_best_cmask=cm_s,
                z_coords=z_coords,
            )
            imp_s1 = h_s == 1
            if bool(np.any(imp_s1)):
                idx_imp = surv[imp_s1]
                d2_b[idx_imp] = d2_s[imp_s1]
                z_b[idx_imp] = z_s[imp_s1]
                h_b[idx_imp] = h_sec[idx_imp]
                m_b[idx_imp] = m_s[imp_s1]
                cm_b[idx_imp] = cm_s[imp_s1]

    best_a = _c_mask_to_rm_msg_u16(best_cmask)
    b_masks = best_cmask ^ u_masks[best_m.astype(np.int64)]
    b_bits = _u32_masks_to_bits_u8(b_masks)
    if z_coords is None:
        p_val = (best_h.astype(np.int64)[:, None] + (b_bits.astype(np.int64) << 1) + (best_z << 2)).astype(
            np.float64
        )
    else:
        p_val = best_h.astype(np.float64)[:, None] + 2.0 * b_bits.astype(np.float64) + z_coords[best_z]
    y_out = p_val + sh0_f
    return y_out, best_z.astype(np.uint8), best_h, best_m, best_a


def _nearest_l5_r4_bounded_weighted_cpu(
    v: np.ndarray,
    om_c: np.ndarray,
    *,
    symmetric: bool = True,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted ``B2_4x2`` bounded ``L_5`` (``box_bits=4``) CVP solver on pure-NumPy CPU."""
    shift_base = -7.5 if symmetric else 0.0
    return _decode_l5_weighted_batch(
        v, om_c, z_max=3, z_coords=None, sh0=shift_base, batch_size=batch_size
    )


def _quantize_l5_r4_weighted_cpu(
    w_f64: np.ndarray,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    symmetric: bool,
    alpha_grid: tuple[float, ...],
    use_subgain: bool,
) -> np.ndarray:
    from .l5_lattice import (
        L5_FUSED_WORDS_PER_G64,
        L5_SUBGAIN_LUT,
        L5_SUBGAIN_STEP,
        pack_l5_fused_g64,
    )

    row_prefix = w_f64.shape[:-1]
    k_dim = int(w_f64.shape[-1])
    num_groups = k_dim // _L5_GROUP_SIZE
    num_vecs = num_groups * 2
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    wpg = L5_FUSED_WORDS_PER_G64[4]
    if n_rows == 0:
        return np.zeros((*row_prefix, num_groups * wpg), dtype=np.uint32)
    if not bool(np.all(np.isfinite(w_f64))):
        raise ValueError("w must contain only finite values (found NaN or Inf)")

    wg = w_f64.reshape(n_rows, num_groups, 2, _L5_DIM)
    om_e_bc = np.broadcast_to(om_ev[None, :, :, :], wg.shape)
    om_c_bc = np.broadcast_to(om_cvp[None, :, :, :], wg.shape)

    if use_subgain:
        wv = wg.reshape(n_rows * num_vecs, _L5_DIM)
        om_ev_v = om_e_bc.reshape(n_rows * num_vecs, _L5_DIM)
        om_cv_v = om_c_bc.reshape(n_rows * num_vecs, _L5_DIM)
        v_tot = wv.shape[0]

        om_e_sum = np.sum(om_ev_v, axis=1, keepdims=True)
        v_ss = np.sum(om_ev_v * (wv * wv), axis=1, keepdims=True)
        v_rms = np.sqrt(v_ss / np.maximum(om_e_sum, 1e-30)) + 1e-12
        wn = wv / v_rms

        best_v_err = np.full((v_tot,), np.inf, dtype=np.float64)
        best_y = np.zeros((v_tot, _L5_DIM), dtype=np.float64)
        best_z = np.zeros((v_tot, _L5_DIM), dtype=np.uint8)
        best_h = np.zeros((v_tot,), dtype=np.uint8)
        best_m = np.zeros((v_tot,), dtype=np.uint8)
        best_a = np.zeros((v_tot,), dtype=np.uint16)
        best_s_id = np.zeros((v_tot,), dtype=np.float64)

        for alpha in alpha_grid:
            y_v, z_v, h_v, m_v, a_v = _nearest_l5_r4_bounded_weighted_cpu(
                wn * float(alpha), om_cv_v, symmetric=symmetric
            )
            s_opt = np.asarray(
                weighted_group_scale(wv, y_v, om_ev_v, axis=1), dtype=np.float64
            )
            s_f16 = np.clip(s_opt, -65504.0, 65504.0).astype(np.float16).astype(np.float64)
            err = np.sum(om_ev_v * ((wv - y_v * s_f16[:, None]) ** 2), axis=1)
            better = err < best_v_err
            if bool(np.any(better)):
                best_v_err = np.where(better, err, best_v_err)
                best_y[better] = y_v[better]
                best_z[better] = z_v[better]
                best_h[better] = h_v[better]
                best_m[better] = m_v[better]
                best_a[better] = a_v[better]
                best_s_id[better] = s_opt[better]

        g_tot = n_rows * num_groups
        y_pair = best_y.reshape(g_tot, 2, _L5_DIM)
        wg_flat = wg.reshape(g_tot, 2, _L5_DIM)
        oe_flat = om_e_bc.reshape(g_tot, 2, _L5_DIM)
        w0, w1 = wg_flat[:, 0, :], wg_flat[:, 1, :]
        y0, y1 = y_pair[:, 0, :], y_pair[:, 1, :]
        oe0, oe1 = oe_flat[:, 0, :], oe_flat[:, 1, :]
        s_pair = best_s_id.reshape(g_tot, 2)
        s0_id, s1_id = s_pair[:, 0], s_pair[:, 1]

        wy0 = np.sum(oe0 * w0 * y0, axis=1)
        wy1 = np.sum(oe1 * w1 * y1, axis=1)
        yy0 = np.sum(oe0 * y0 * y0, axis=1)
        yy1 = np.sum(oe1 * y1 * y1, axis=1)
        ww_tot = np.sum(oe_flat * (wg_flat * wg_flat), axis=(1, 2))

        both_pos = (s0_id > 1e-12) & (s1_id > 1e-12)
        log2_r = np.where(
            both_pos,
            np.log2(np.maximum(s1_id, 1e-30) / np.maximum(s0_id, 1e-30)),
            0.0,
        )
        q_c = np.clip(np.rint(log2_r / L5_SUBGAIN_STEP), -32.0, 31.0).astype(np.int32)
        q_c = np.where((s0_id <= 1e-12) & (s1_id > 1e-12), 31, q_c)
        q_c = np.where((s0_id > 1e-12) & (s1_id <= 1e-12), -32, q_c)

        best_g_err = np.full((g_tot,), np.inf, dtype=np.float64)
        best_s0 = np.zeros((g_tot,), dtype=np.float16)
        best_q = np.zeros((g_tot,), dtype=np.int8)

        lut_f64 = L5_SUBGAIN_LUT.astype(np.float64)
        for cand_q in (
            np.clip(q_c - 2, -32, 31),
            np.clip(q_c - 1, -32, 31),
            q_c,
            np.clip(q_c + 1, -32, 31),
            np.clip(q_c + 2, -32, 31),
            np.zeros((g_tot,), dtype=np.int32),
        ):
            ratio = lut_f64[cand_q & 0x3F]
            num = wy0 + ratio * wy1
            den = yy0 + (ratio * ratio) * yy1
            s0_opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
            s0_h = np.clip(s0_opt, -65504.0, 65504.0).astype(np.float16)
            s0_f = s0_h.astype(np.float64)
            err = np.maximum(0.0, ww_tot - 2.0 * s0_f * num + (s0_f * s0_f) * den)
            better = err < best_g_err
            if bool(np.any(better)):
                best_g_err = np.where(better, err, best_g_err)
                best_s0 = np.where(better, s0_h, best_s0)
                best_q = np.where(better, cand_q.astype(np.int8), best_q)

        return pack_l5_fused_g64(
            best_z.reshape(*row_prefix, num_vecs, _L5_DIM),
            best_h.reshape(*row_prefix, num_vecs),
            best_m.reshape(*row_prefix, num_vecs),
            best_a.reshape(*row_prefix, num_vecs),
            best_s0.reshape(*row_prefix, num_groups),
            box_bits=4,
            subgain_q=best_q.reshape(*row_prefix, num_groups),
        )

    # Plain g64 shared scale (subgain_q = 0)
    g_tot = n_rows * num_groups
    wg_flat = wg.reshape(g_tot, 2, _L5_DIM)
    oe_flat = om_e_bc.reshape(g_tot, 2, _L5_DIM)
    oc_flat = om_c_bc.reshape(g_tot, 2, _L5_DIM)
    g_rms = np.sqrt(
        np.sum(oe_flat * (wg_flat * wg_flat), axis=(1, 2), keepdims=True)
        / np.maximum(np.sum(oe_flat, axis=(1, 2), keepdims=True), 1e-30)
    ) + 1e-12
    wn_g = wg_flat / g_rms

    best_err = np.full((g_tot,), np.inf, dtype=np.float64)
    best_z_g = np.zeros((g_tot, 2, _L5_DIM), dtype=np.uint8)
    best_h_g = np.zeros((g_tot, 2), dtype=np.uint8)
    best_m_g = np.zeros((g_tot, 2), dtype=np.uint8)
    best_a_g = np.zeros((g_tot, 2), dtype=np.uint16)
    best_s_g = np.zeros((g_tot,), dtype=np.float16)

    for alpha in alpha_grid:
        y_f, z_f, h_f, m_f, a_f = _nearest_l5_r4_bounded_weighted_cpu(
            (wn_g * float(alpha)).reshape(-1, _L5_DIM),
            oc_flat.reshape(-1, _L5_DIM),
            symmetric=symmetric,
        )
        yg = y_f.reshape(g_tot, 2, _L5_DIM)
        s_h = np.asarray(
            weighted_group_scale(wg_flat, yg, oe_flat, axis=(1, 2), clamp_f16=True),
            dtype=np.float16,
        )
        err = np.sum(oe_flat * ((wg_flat - yg * s_h.astype(np.float64)[:, None, None]) ** 2), axis=(1, 2))
        better = err < best_err
        if bool(np.any(better)):
            best_err = np.where(better, err, best_err)
            best_z_g[better] = z_f.reshape(g_tot, 2, _L5_DIM)[better]
            best_h_g[better] = h_f.reshape(g_tot, 2)[better]
            best_m_g[better] = m_f.reshape(g_tot, 2)[better]
            best_a_g[better] = a_f.reshape(g_tot, 2)[better]
            best_s_g[better] = s_h[better]

    return pack_l5_fused_g64(
        best_z_g.reshape(*row_prefix, num_vecs, _L5_DIM),
        best_h_g.reshape(*row_prefix, num_vecs),
        best_m_g.reshape(*row_prefix, num_vecs),
        best_a_g.reshape(*row_prefix, num_vecs),
        best_s_g.reshape(*row_prefix, num_groups),
        box_bits=4,
        subgain_q=None,
    )


def _emit_l5_weighted_cvp_32d_metal_block(body_code: str) -> str:
    return f"""
        uchar z0_h[2], z1_h[2];
        char s0_h[2], s1_h[2];
        float best_err = INFINITY;
        uint best_h = 0u;
        uint best_cmask = 0u;
        int best_fidx = -1;

        for (uint h = 0u; h < 2u; ++h) {{
            float y = v_my - float(h);
            float u0 = 0.25f * y;
            float u1 = u0 - 0.5f;
            float z0f = clamp(metal::rint(u0), 0.0f, z_hi);
            float z1f = clamp(metal::rint(u1), 0.0f, z_hi);
            float res0 = 4.0f * z0f - y;
            float res1 = (2.0f + 4.0f * z1f) - y;
            float e0_my = om_c_my * (res0 * res0);
            float e1_my = om_c_my * (res1 * res1);

            float c0_p = (z0f + 1.0f <= z_hi) ? (om_c_my * (16.0f + 8.0f * res0)) : INFINITY;
            float c0_m = (z0f - 1.0f >= 0.0f) ? (om_c_my * (16.0f - 8.0f * res0)) : INFINITY;
            bool u0_p = (c0_p <= c0_m);
            float d0_my = max(0.0f, u0_p ? c0_p : c0_m);

            float c1_p = (z1f + 1.0f <= z_hi) ? (om_c_my * (16.0f + 8.0f * res1)) : INFINITY;
            float c1_m = (z1f - 1.0f >= 0.0f) ? (om_c_my * (16.0f - 8.0f * res1)) : INFINITY;
            bool u1_p = (c1_p <= c1_m);
            float d1_my = max(0.0f, u1_p ? c1_p : c1_m);

            uchar z0i = uchar(int(z0f));
            uchar z1i = uchar(int(z1f));
            z0_h[h] = z0i;
            z1_h[h] = z1i;
            s0_h[h] = u0_p ? char(1) : char(-1);
            s1_h[h] = u1_p ? char(1) : char(-1);

            tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
            tg_e0[sg][lane] = e0_my;
            tg_e1[sg][lane] = e1_my;
            tg_d0[sg][lane] = d0_my;
            tg_d1[sg][lane] = d1_my;

            float base = simd_sum(0.5f * (e0_my + e1_my));
            float d_lo = simd_min(min(d0_my, d1_my));
            uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
            uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint dp_mask = p0_mask ^ p1_mask;
            uint mu = dp_mask ^ um;
            uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);
{body_code}
        }}

        float g_min_err = simd_min(best_err);
        uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
        uint win_lane = ctz(win_mask);
        uint wh = simd_shuffle(best_h, win_lane);
        uint wcm = simd_shuffle(best_cmask, win_lane);
        int wfidx = simd_shuffle(best_fidx, win_lane);

        uint wbm = wcm ^ U_MASKS[win_lane];
        uint my_b = (wbm >> lane) & 1u;
        int my_z = int(my_b ? z1_h[wh] : z0_h[wh]);
        if (int(lane) == wfidx) {{
            my_z += int(my_b ? s1_h[wh] : s0_h[wh]);
        }}
        float cur_y = float(int(wh) + 2 * int(my_b) + 4 * my_z) + shift_base;
"""


def _get_l5_r4_weighted_metal_kernel(use_subgain: bool = True, num_sg: int = 4) -> Any:
    key = (bool(use_subgain), int(num_sg))
    kern = _L5_W_METAL_KERNELS.get(key)
    if kern is not None:
        return kern

    import mlx.core as mx
    from .l5_metal import _ENC_B2_4X2_BODY, _build_enc_metal_header

    cvp_blk = _emit_l5_weighted_cvp_32d_metal_block(_ENC_B2_4X2_BODY)
    if use_subgain:
        gain_block = """
    float best_g_err = INFINITY;
    half win_s0 = half(0.0h);
    uint win_qu = 0u;
    if (lane == 0u) {
        int qc_base = 0;
        if (win_sid[0] > 1e-12f && win_sid[1] > 1e-12f) {
            float lr = metal::log2(win_sid[1] / win_sid[0]);
            qc_base = clamp(int(metal::rint(lr * 16.0f)), -32, 31);
        } else if (win_sid[0] <= 1e-12f && win_sid[1] > 1e-12f) {
            qc_base = 31;
        } else if (win_sid[0] > 1e-12f && win_sid[1] <= 1e-12f) {
            qc_base = -32;
        }
        int cands[6] = {
            clamp(qc_base - 2, -32, 31),
            clamp(qc_base - 1, -32, 31),
            qc_base,
            clamp(qc_base + 1, -32, 31),
            clamp(qc_base + 2, -32, 31),
            0
        };
        for (uint ci = 0u; ci < 6u; ++ci) {
            uint qu = uint(cands[ci] & 63);
            float r = SUBGAIN_LUT[qu];
            float num = win_wy[0] + r * win_wy[1];
            float den = win_yy[0] + (r * r) * win_yy[1];
            float s0_opt = (den > 1e-12f) ? (num / den) : 0.0f;
            half s0_h = half(clamp(s0_opt, -65504.0f, 65504.0f));
            float s0_f = float(s0_h);
            float err_g = max(0.0f, ww_tot - 2.0f * s0_f * num + (s0_f * s0_f) * den);
            if (err_g < best_g_err) {
                best_g_err = err_g;
                win_s0 = s0_h;
                win_qu = qu;
            }
        }
    }
"""
    else:
        gain_block = """
    half win_s0 = half(0.0h);
    uint win_qu = 0u;
    if (lane == 0u) {
        float num = win_wy[0] + win_wy[1];
        float den = win_yy[0] + win_yy[1];
        float s0_opt = (den > 1e-12f) ? (num / den) : 0.0f;
        win_s0 = half(clamp(s0_opt, -65504.0f, 65504.0f));
    }
"""

    src = f"""
    constexpr uint NUM_SG = {num_sg}u;
    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_groups = params[0];
    float z_hi = float(params[1]);
    float shift_base = as_type<float>(params[2]);
    uint n_alphas = params[3];
    uint groups_per_row = params[4];

    uint tid = thread_position_in_grid.x;
    uint g = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (g >= n_groups) return;

    float w0 = float(w_in[(size_t)g * 64u + lane]);
    float w1 = float(w_in[(size_t)g * 64u + 32u + lane]);

    uint g_col = g % groups_per_row;
    float omc0 = om_cvp[(size_t)g_col * 64u + lane];
    float omc1 = om_cvp[(size_t)g_col * 64u + 32u + lane];
    float ome0 = om_ev[(size_t)g_col * 64u + lane];
    float ome1 = om_ev[(size_t)g_col * 64u + 32u + lane];

    float ww_tot = simd_sum(ome0 * w0 * w0 + ome1 * w1 * w1);

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;

    uchar win_z[2];
    uint win_h[2], win_m[2], win_a[2];
    float win_wy[2], win_yy[2], win_sid[2];

    for (uint vi = 0u; vi < 2u; ++vi) {{
        float wv = (vi == 0u) ? w0 : w1;
        float om_c_my = (vi == 0u) ? omc0 : omc1;
        float om_e_my = (vi == 0u) ? ome0 : ome1;
        float om_e_sum = simd_sum(om_e_my);
        float v_ss = simd_sum(om_e_my * wv * wv);
        float v_rms = metal::sqrt((om_e_sum > 1e-30f) ? (v_ss / om_e_sum) : (simd_sum(wv * wv) * (1.0f / 32.0f))) + 1e-12f;
        float wn = wv / v_rms;

        float best_v_err = INFINITY;
        uchar bz = 0u;
        uint bh = 0u, bm = 0u, bcm = 0u;
        float bwy = 0.0f, byy = 0.0f, bsid = 0.0f;

        for (uint ai = 0u; ai < n_alphas; ++ai) {{
            float alpha = alphas[ai];
            float v_my = wn * alpha - shift_base;
{cvp_blk}
            float wy = simd_sum(om_e_my * wv * cur_y);
            float yy = simd_sum(om_e_my * cur_y * cur_y);
            float wy_u = simd_sum(wv * cur_y);
            float yy_u = simd_sum(cur_y * cur_y);
            float s_opt = (yy > 1e-12f) ? (wy / yy) : ((yy_u > 1e-12f) ? (wy_u / yy_u) : 0.0f);
            float s_h = float(half(clamp(s_opt, -65504.0f, 65504.0f)));
            float diff_v = wv - s_h * cur_y;
            float err_v = simd_sum(om_e_my * diff_v * diff_v);
            if (err_v < best_v_err) {{
                best_v_err = err_v;
                bz = uchar(my_z);
                bh = wh;
                bm = win_lane;
                bcm = wcm;
                bwy = wy;
                byy = yy;
                bsid = s_opt;
            }}
        }}
        win_z[vi] = bz;
        win_h[vi] = bh;
        win_m[vi] = bm;
        win_a[vi] = (lane == 0u) ? c_mask_to_rm_msg(bcm) : 0u;
        win_wy[vi] = bwy;
        win_yy[vi] = byy;
        win_sid[vi] = bsid;
    }}
{gain_block}
    uint z0_val = uint(win_z[0]);
    uint z1_val = uint(win_z[1]);
    uint z0_lsb_31 = simd_or(((z0_val & 1u) != 0u && lane < 31u) ? (1u << lane) : 0u);
    uint z1_lsb_31 = simd_or(((z1_val & 1u) != 0u && lane < 31u) ? (1u << lane) : 0u);
    uint z0_msb = simd_or(((z0_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z1_msb = simd_or(((z1_val & 2u) != 0u) ? (1u << lane) : 0u);
    if (lane == 0u) {{
        uint w0_o = z0_lsb_31 | ((win_h[0] & 1u) << 31u);
        uint w1_o = z1_lsb_31 | ((win_h[1] & 1u) << 31u);
        uint w2_o = (win_a[0] & 0xFFFFu) | ((win_a[1] & 0xFFFFu) << 16u);
        uint w3_o = uint(as_type<ushort>(win_s0))
                  | ((win_m[0] & 31u) << 16u)
                  | ((win_m[1] & 31u) << 21u)
                  | ((win_qu & 63u) << 26u);
        size_t off = (size_t)g * 6u;
        out_fused[off + 0u] = w0_o;
        out_fused[off + 1u] = w1_o;
        out_fused[off + 2u] = w2_o;
        out_fused[off + 3u] = w3_o;
        out_fused[off + 4u] = z0_msb;
        out_fused[off + 5u] = z1_msb;
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"l5_r4_weighted_cvp_sub{int(use_subgain)}_sg{num_sg}",
        input_names=["w_in", "om_cvp", "om_ev", "alphas", "params"],
        output_names=["out_fused"],
        source=src,
        header=_build_enc_metal_header(),
        ensure_row_contiguous=True,
    )
    _L5_W_METAL_KERNELS[key] = kern
    return kern


def _quantize_l5_r4_weighted_gpu(
    w_mx: Any,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    symmetric: bool,
    alpha_grid: tuple[float, ...],
    use_subgain: bool,
) -> Any:
    import mlx.core as mx

    row_prefix = tuple(int(d) for d in w_mx.shape[:-1])
    k_dim = int(w_mx.shape[-1])
    num_groups_per_row = k_dim // _L5_GROUP_SIZE
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    wpg = 6  # L5-R4 exact 3.000 bpw fused-g64
    if n_rows == 0:
        return mx.zeros((*row_prefix, num_groups_per_row * wpg), dtype=mx.uint32)

    total_groups = n_rows * num_groups_per_row
    shift0 = -7.5 if symmetric else 0.0
    shift_bits = struct.unpack("I", struct.pack("f", float(shift0)))[0]

    om_c_mx = mx.array(np.ascontiguousarray(om_cvp.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    om_e_mx = mx.array(np.ascontiguousarray(om_ev.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    alphas_mx = mx.array([float(a) for a in alpha_grid], dtype=mx.float32)  # guard: allow-fp32
    params_mx = mx.array(
        [total_groups, 3, shift_bits, len(alpha_grid), num_groups_per_row], dtype=mx.uint32
    )

    w_in = w_mx
    if w_in.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        w_in = w_in.astype(mx.float32)  # guard: allow-fp32
    w_contig = mx.contiguous(w_in).reshape(total_groups, _L5_GROUP_SIZE)

    num_sg = 4
    tg = num_sg * 32
    grid_x = ((total_groups * 32 + tg - 1) // tg) * tg
    kern = _get_l5_r4_weighted_metal_kernel(use_subgain=use_subgain, num_sg=num_sg)
    (out_fused,) = kern(
        inputs=[w_contig, om_c_mx, om_e_mx, alphas_mx, params_mx],
        template=[("T", w_contig.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(*row_prefix, num_groups_per_row * wpg)],
        output_dtypes=[mx.uint32],
    )
    return out_fused


def quantize_l5_r4_weighted_cvp(
    w: Any,
    h_diag: Any | None = None,
    *,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] | None = None,
    use_subgain: bool = True,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
    use_gpu: bool | None = None,
    return_mlx: bool | None = None,
) -> Any:
    """Zero-FWHT diagonal-``H_ii`` weighted ``L5-R4`` (``box_bits=4``, ``3.000 bpw``) encoder.

    Emits standard fused-g64 ``uint32`` weights of shape ``(..., (K // 64) * 6)`` bit-exact
    compatible with unmodified ``fast_shared.l5_metal.gather_qmm_l5`` and
    ``fast_shared.l5_lattice.dequantize_l5_fused_g64_np``.

    Parameters
    ----------
    w:
        2D ``(N, K)`` or 3D ``(E, N, K)`` (or arbitrary ``(..., K)``) weight tensor
        with ``K % 64 == 0`` (NumPy array or MLX array).
    h_diag:
        Optional 1D diagonal curvature ``H_ii`` of length ``K``. When ``None``, uses
        exact unweighted Euclidean ``L5-R4`` encoding.
    use_subgain:
        Mandatory promoted 6-bit per-32D relative sub-gain (default ``True``).
    use_esg:
        When ``True``, applies ``ESG_32`` (``block_dim=32``) column stratification prior
        to quantization (requires ``h_diag``). Recommended ``True`` for SwiGLU
        ``down_proj`` paired with ``apply_swiglu_esg_permutation(..., block_dim=32)``.
    damp_ratio:
        Optional ridge floor ``H_ii + damp_ratio * mean(H_ii)`` applied to ``h_diag``.
    use_gpu:
        ``None`` (auto: use Metal GPU when an ``mx.array`` is passed and Metal GPU is
        active), ``True`` (force Metal GPU), or ``False`` (force pure-NumPy CPU).
    return_mlx:
        ``None`` (match input type / GPU mode), ``True`` (return MLX array), or
        ``False`` (return NumPy array).
    """
    if use_esg and h_diag is None:
        raise ValueError("use_esg=True requires h_diag to be provided")

    w_is_mlx = _is_mlx_array(w)
    if w_is_mlx:
        mx_mod = _get_loaded_mlx_core()
        if mx_mod is not None and (w.dtype == mx_mod.bool_ or w.dtype == mx_mod.complex64):
            raise ValueError("w must be a real numeric array (bool and complex are not supported)")
        w_shape = tuple(int(d) for d in w.shape)
    else:
        w = np.asarray(w)
        if w.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"w must be a real numeric array, got dtype {w.dtype}")
        w_shape = w.shape
    if len(w_shape) < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_shape}")
    k_dim = w_shape[-1]
    if k_dim == 0 or k_dim % _L5_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be a positive multiple of {_L5_GROUP_SIZE}")

    if alpha_grid is not None:
        eff_grid = _validate_alpha_grid(alpha_grid)
    elif h_diag is not None:
        eff_grid = DEFAULT_WEIGHTED_L5_ALPHA_GRID_R4
    else:
        eff_grid = _STD_L5_ALPHA_GRID_R4

    num_groups = k_dim // _L5_GROUP_SIZE
    perm: np.ndarray | None = None
    if h_diag is None:
        om_cvp = np.ones((num_groups, 2, _L5_DIM), dtype=np.float64)
        om_ev = om_cvp
    else:
        h_valid = validate_h_diag(h_diag, k_dim, damp_ratio=damp_ratio)
        if use_esg:
            perm, _ = compute_esg_permutation(h_valid, _L5_DIM)
            h_work = h_valid[perm]
        else:
            h_work = h_valid
        om_cvp, om_ev = normalize_h_diag_blocks(
            h_work, group_size=_L5_GROUP_SIZE, vec_dim=_L5_DIM
        )

    want_gpu = (w_is_mlx and _metal_active_if_loaded()) if use_gpu is None else bool(use_gpu)
    want_mlx = (w_is_mlx or want_gpu) if return_mlx is None else bool(return_mlx)

    if want_gpu:
        import mlx.core as mx

        if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
            raise RuntimeError(
                "use_gpu=True requested for quantize_l5_r4_weighted_cvp, but Metal GPU is unavailable"
            )
        w_mx = w if isinstance(w, mx.array) else mx.array(np.ascontiguousarray(w, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        if perm is not None:
            pi_mx = mx.array(perm.astype(np.int32))
            w_mx = mx.take(w_mx, pi_mx, axis=-1)
        fused_mx = _quantize_l5_r4_weighted_gpu(
            w_mx,
            om_cvp,
            om_ev,
            symmetric=symmetric,
            alpha_grid=eff_grid,
            use_subgain=use_subgain,
        )
        if want_mlx:
            return fused_mx
        mx.eval(fused_mx)  # guard: allow-eval
        return np.ascontiguousarray(np.asarray(fused_mx), dtype=np.uint32)

    w_f64 = _to_numpy_f64(w)
    if perm is not None:
        w_f64 = np.ascontiguousarray(np.take(w_f64, perm, axis=-1))
    fused_np = _quantize_l5_r4_weighted_cpu(
        w_f64,
        om_cvp,
        om_ev,
        symmetric=symmetric,
        alpha_grid=eff_grid,
        use_subgain=use_subgain,
    )
    if want_mlx:
        import mlx.core as mx

        return mx.array(fused_np, dtype=mx.uint32)
    return fused_np


# ---------------------------------------------------------------------------
# 4b. Stacked Weighted L5-R4 / L5-R5 + w3[15] Dual-Grid Encoder (CPU + Metal)
# ---------------------------------------------------------------------------


def _prep_l5_half_weighted_warped(
    y_half: np.ndarray,
    om_c: np.ndarray,
    *,
    z_max: int,
    z_coords: np.ndarray | None,
) -> tuple[np.ndarray, ...]:
    """Exact diagonal-weighted float64 preparation for half ``h in {0, 1}``, warped or standard."""
    if z_coords is None:
        return _prep_l5_half_weighted(y_half, om_c, z_max=z_max)

    with np.errstate(over="ignore", invalid="ignore"):
        y1 = y_half - 2.0
        if z_max == 3:
            ev0, ev1 = float(z_coords[0]), float(z_coords[2])
            od0, od1 = float(z_coords[1]), float(z_coords[3])

            sq_e0_0 = (ev0 - y_half) ** 2
            sq_e0_1 = (ev1 - y_half) ** 2
            use_e0_0 = sq_e0_0 <= sq_e0_1
            ee0 = om_c * np.where(use_e0_0, sq_e0_0, sq_e0_1)
            ze0 = np.where(use_e0_0, np.int64(0), np.int64(2))

            sq_o0_0 = (od0 - y_half) ** 2
            sq_o0_1 = (od1 - y_half) ** 2
            use_o0_0 = sq_o0_0 <= sq_o0_1
            eo0 = om_c * np.where(use_o0_0, sq_o0_0, sq_o0_1)
            zo0 = np.where(use_o0_0, np.int64(1), np.int64(3))

            sq_e1_0 = (ev0 - y1) ** 2
            sq_e1_1 = (ev1 - y1) ** 2
            use_e1_0 = sq_e1_0 <= sq_e1_1
            ee1 = om_c * np.where(use_e1_0, sq_e1_0, sq_e1_1)
            ze1 = np.where(use_e1_0, np.int64(0), np.int64(2))

            sq_o1_0 = (od0 - y1) ** 2
            sq_o1_1 = (od1 - y1) ** 2
            use_o1_0 = sq_o1_0 <= sq_o1_1
            eo1 = om_c * np.where(use_o1_0, sq_o1_0, sq_o1_1)
            zo1 = np.where(use_o1_0, np.int64(1), np.int64(3))
        else:
            even_z = np.arange(0, z_max + 1, 2, dtype=np.int64)
            odd_z = np.arange(1, z_max + 1, 2, dtype=np.int64)
            ev_c = z_coords[even_z]
            od_c = z_coords[odd_z]

            sq_e0 = (ev_c[None, None, :] - y_half[:, :, None]) ** 2
            ie0 = np.argmin(sq_e0, axis=2)
            ee0 = om_c * np.take_along_axis(sq_e0, ie0[:, :, None], axis=2)[:, :, 0]
            ze0 = even_z[ie0]

            sq_o0 = (od_c[None, None, :] - y_half[:, :, None]) ** 2
            io0 = np.argmin(sq_o0, axis=2)
            eo0 = om_c * np.take_along_axis(sq_o0, io0[:, :, None], axis=2)[:, :, 0]
            zo0 = odd_z[io0]

            sq_e1 = (ev_c[None, None, :] - y1[:, :, None]) ** 2
            ie1 = np.argmin(sq_e1, axis=2)
            ee1 = om_c * np.take_along_axis(sq_e1, ie1[:, :, None], axis=2)[:, :, 0]
            ze1 = even_z[ie1]

            sq_o1 = (od_c[None, None, :] - y1[:, :, None]) ** 2
            io1 = np.argmin(sq_o1, axis=2)
            eo1 = om_c * np.take_along_axis(sq_o1, io1[:, :, None], axis=2)[:, :, 0]
            zo1 = odd_z[io1]

        use_e0 = ee0 <= eo0
        z0_i = np.where(use_e0, ze0, zo0)
        e0 = np.where(use_e0, ee0, eo0)
        d0 = np.maximum(0.0, np.where(use_e0, eo0 - ee0, ee0 - eo0))
        step0 = np.where(use_e0, zo0 - ze0, ze0 - zo0)

        use_e1 = ee1 <= eo1
        z1_i = np.where(use_e1, ze1, zo1)
        e1 = np.where(use_e1, ee1, eo1)
        d1 = np.maximum(0.0, np.where(use_e1, eo1 - ee1, ee1 - eo1))
        step1 = np.where(use_e1, zo1 - ze1, ze1 - zo1)

        base_f64 = 0.5 * np.sum(e0 + e1, axis=1)
        diff_f64 = 0.5 * (e1 - e0)
        d_lo = np.min(np.minimum(d0, d1), axis=1)
        sum_abs_diff = np.sum(np.abs(diff_f64), axis=1)

    if (
        not bool(np.all(np.isfinite(base_f64)))
        or not bool(np.all(np.isfinite(diff_f64)))
        or not bool(np.all(np.isfinite(d0)))
        or not bool(np.all(np.isfinite(d1)))
    ):
        raise ValueError("Weighted squared distance overflows float64 representation")

    p0_mask = _pack_lsb_u32(z0_i)
    p1_mask = _pack_lsb_u32(z1_i)
    dp_mask = p0_mask ^ p1_mask
    p0_par = _bitmask_parity_u32(p0_mask)
    return (
        y_half,
        om_c,
        z0_i,
        z1_i,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        diff_f64,
        d_lo,
        sum_abs_diff,
    )


def _nearest_l5_warped_weighted_cpu(
    v: np.ndarray,
    om_c: np.ndarray,
    *,
    box_bits: int,
    c_z1: float,
    c_z2: float,
    sh0: float,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted ``B2_4x2`` bounded ``L_5`` (R3, R4, or R5, standard or warped) CVP solver on CPU."""
    from .l5_lattice import _warped_z_coords_f64

    if isinstance(box_bits, (bool, np.bool_)) or not isinstance(box_bits, (int, np.integer)):
        raise ValueError(f"Expected integer box_bits in (3, 4, 5), got {box_bits!r}")
    r = int(box_bits)
    if r not in (3, 4, 5):
        raise ValueError(f"Expected box_bits in (3, 4, 5), got {box_bits!r}")
    c_z1_f = _validate_real_scalar(c_z1, "c_z1")
    c_z2_f = _validate_real_scalar(c_z2, "c_z2")

    z_max = (1 << (r - 2)) - 1  # 1 for R3, 3 for R4, 7 for R5
    with np.errstate(over="ignore"):
        z_coords = _warped_z_coords_f64(z_max, c_z1_f, c_z2_f)
        if z_coords is not None and not (
            bool(np.all(np.isfinite(z_coords))) and bool(np.all(np.isfinite(2.0 + z_coords)))
        ):
            raise ValueError("Warped z-coordinates overflow float64 representation")
    return _decode_l5_weighted_batch(
        v, om_c, z_max=z_max, z_coords=z_coords, sh0=sh0, batch_size=batch_size
    )


def _quantize_l5_stacked_cpu(
    w_f64: np.ndarray,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    box_bits: int,
    dual_grid: bool,
    symmetric: bool,
    use_subgain: bool,
    rms_alphas: tuple[float, ...],
) -> np.ndarray:
    from .l5_lattice import (
        L5_FUSED_WORDS_PER_G64,
        L5_SUBGAIN_LUT,
        L5_SUBGAIN_STEP,
        l5_dual_grid_plane_params,
        pack_l5_fused_g64,
    )

    row_prefix = w_f64.shape[:-1]
    k_dim = int(w_f64.shape[-1])
    num_groups = k_dim // _L5_GROUP_SIZE
    num_vecs = num_groups * 2
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    if n_rows == 0:
        return np.zeros((*row_prefix, num_groups * wpg), dtype=np.uint32)
    if not bool(np.all(np.isfinite(w_f64))):
        raise ValueError("w must contain only finite values (found NaN or Inf)")

    std_half_span = 0.5 * float((1 << box_bits) - 1)  # 7.5 for R4, 15.5 for R5
    if dual_grid:
        mode_specs = l5_dual_grid_plane_params(box_bits)
    else:
        std_sh0 = -std_half_span if symmetric else 0.0
        mode_specs = ((8.0, 16.0 if box_bits == 5 else 0.0, std_sh0),)

    wg = w_f64.reshape(n_rows, num_groups, 2, _L5_DIM)
    g_tot = n_rows * num_groups
    wg_flat = wg.reshape(g_tot, 2, _L5_DIM)
    om_e_bc = np.broadcast_to(om_ev[None, :, :, :], wg.shape)
    om_c_bc = np.broadcast_to(om_cvp[None, :, :, :], wg.shape)
    oe_flat = om_e_bc.reshape(g_tot, 2, _L5_DIM)
    w0, w1 = wg_flat[:, 0, :], wg_flat[:, 1, :]
    oe0, oe1 = oe_flat[:, 0, :], oe_flat[:, 1, :]
    ww_tot = np.sum(oe_flat * (wg_flat * wg_flat), axis=(1, 2))
    lut_f64 = L5_SUBGAIN_LUT.astype(np.float64)

    wv = wg_flat.reshape(g_tot * 2, _L5_DIM)
    om_ev_v = oe_flat.reshape(g_tot * 2, _L5_DIM)
    om_cv_v = om_c_bc.reshape(g_tot * 2, _L5_DIM)
    v_tot = wv.shape[0]
    om_e_sum = np.sum(om_ev_v, axis=1, keepdims=True)
    v_ss = np.sum(om_ev_v * (wv * wv), axis=1, keepdims=True)
    v_rms = np.sqrt(v_ss / np.maximum(om_e_sum, 1e-30)) + 1e-12
    wn_v = wv / v_rms

    best_tot_err = np.full((g_tot,), np.inf, dtype=np.float64)
    best_z_fin = np.zeros((g_tot, 2, _L5_DIM), dtype=np.uint8)
    best_h_fin = np.zeros((g_tot, 2), dtype=np.uint8)
    best_m_fin = np.zeros((g_tot, 2), dtype=np.uint8)
    best_a_fin = np.zeros((g_tot, 2), dtype=np.uint16)
    best_s0_fin = np.zeros((g_tot,), dtype=np.float16)
    best_q_fin = np.zeros((g_tot,), dtype=np.int8)
    best_mode_fin = np.zeros((g_tot,), dtype=np.uint8)

    s_lo = 0.0 if dual_grid else -65504.0

    for mi, (cz1_m, cz2_m, sh0_m) in enumerate(mode_specs):
        span_ratio = ((-sh0_m) / std_half_span) if dual_grid else 1.0

        best_v_err = np.full((v_tot,), np.inf, dtype=np.float64)
        best_y = np.zeros((v_tot, _L5_DIM), dtype=np.float64)
        best_z = np.zeros((v_tot, _L5_DIM), dtype=np.uint8)
        best_h = np.zeros((v_tot,), dtype=np.uint8)
        best_m = np.zeros((v_tot,), dtype=np.uint8)
        best_a = np.zeros((v_tot,), dtype=np.uint16)
        best_s_id = np.zeros((v_tot,), dtype=np.float64)

        for alpha in rms_alphas:
            scaled_v = wn_v * (float(alpha) * span_ratio)
            y_v, z_v, h_v, m_v, a_v = _nearest_l5_warped_weighted_cpu(
                scaled_v, om_cv_v, box_bits=box_bits, c_z1=cz1_m, c_z2=cz2_m, sh0=sh0_m
            )
            s_opt = np.asarray(weighted_group_scale(wv, y_v, om_ev_v, axis=1), dtype=np.float64)
            s_f16 = np.clip(s_opt, s_lo, 65504.0).astype(np.float16).astype(np.float64)
            err = np.sum(om_ev_v * ((wv - y_v * s_f16[:, None]) ** 2), axis=1)
            better = err < best_v_err
            if bool(np.any(better)):
                best_v_err = np.where(better, err, best_v_err)
                best_y[better] = y_v[better]
                best_z[better] = z_v[better]
                best_h[better] = h_v[better]
                best_m[better] = m_v[better]
                best_a[better] = a_v[better]
                best_s_id[better] = s_opt[better]

        y_pair = best_y.reshape(g_tot, 2, _L5_DIM)
        y0, y1 = y_pair[:, 0, :], y_pair[:, 1, :]
        s_pair = best_s_id.reshape(g_tot, 2)
        s0_id, s1_id = s_pair[:, 0], s_pair[:, 1]
        wy0 = np.sum(oe0 * w0 * y0, axis=1)
        wy1 = np.sum(oe1 * w1 * y1, axis=1)
        yy0 = np.sum(oe0 * y0 * y0, axis=1)
        yy1 = np.sum(oe1 * y1 * y1, axis=1)

        if use_subgain:
            both_pos = (s0_id > 1e-12) & (s1_id > 1e-12)
            log2_r = np.where(
                both_pos,
                np.log2(np.maximum(s1_id, 1e-30) / np.maximum(s0_id, 1e-30)),
                0.0,
            )
            q_c = np.clip(np.rint(log2_r / L5_SUBGAIN_STEP), -32.0, 31.0).astype(np.int32)
            q_c = np.where((s0_id <= 1e-12) & (s1_id > 1e-12), 31, q_c)
            q_c = np.where((s0_id > 1e-12) & (s1_id <= 1e-12), -32, q_c)

            mode_err = np.full((g_tot,), np.inf, dtype=np.float64)
            mode_s0 = np.zeros((g_tot,), dtype=np.float16)
            mode_q = np.zeros((g_tot,), dtype=np.int8)
            for cand_q in (
                np.clip(q_c - 2, -32, 31),
                np.clip(q_c - 1, -32, 31),
                q_c,
                np.clip(q_c + 1, -32, 31),
                np.clip(q_c + 2, -32, 31),
                np.zeros((g_tot,), dtype=np.int32),
            ):
                ratio = lut_f64[cand_q & 0x3F]
                num = wy0 + ratio * wy1
                den = yy0 + (ratio * ratio) * yy1
                s0_opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
                s0_h = np.clip(s0_opt, s_lo, 65504.0).astype(np.float16)
                if dual_grid:
                    s0_h = np.where(s0_h == np.float16(0.0), np.float16(0.0), s0_h).astype(np.float16)
                s0_f = s0_h.astype(np.float64)
                err = np.maximum(0.0, ww_tot - 2.0 * s0_f * num + (s0_f * s0_f) * den)
                better = err < mode_err
                if bool(np.any(better)):
                    mode_err = np.where(better, err, mode_err)
                    mode_s0 = np.where(better, s0_h, mode_s0)
                    mode_q = np.where(better, cand_q.astype(np.int8), mode_q)
        else:
            num = wy0 + wy1
            den = yy0 + yy1
            s0_opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
            mode_s0 = np.clip(s0_opt, s_lo, 65504.0).astype(np.float16)
            if dual_grid:
                mode_s0 = np.where(mode_s0 == np.float16(0.0), np.float16(0.0), mode_s0).astype(np.float16)
            s0_f = mode_s0.astype(np.float64)
            mode_err = np.maximum(0.0, ww_tot - 2.0 * s0_f * num + (s0_f * s0_f) * den)
            mode_q = np.zeros((g_tot,), dtype=np.int8)

        take = mode_err < best_tot_err
        if bool(np.any(take)):
            best_tot_err = np.where(take, mode_err, best_tot_err)
            best_z_fin[take] = best_z.reshape(g_tot, 2, _L5_DIM)[take]
            best_h_fin[take] = best_h.reshape(g_tot, 2)[take]
            best_m_fin[take] = best_m.reshape(g_tot, 2)[take]
            best_a_fin[take] = best_a.reshape(g_tot, 2)[take]
            best_s0_fin[take] = mode_s0[take]
            best_q_fin[take] = mode_q[take]
            best_mode_fin[take] = np.uint8(mi)

    return pack_l5_fused_g64(
        best_z_fin.reshape(*row_prefix, num_vecs, _L5_DIM),
        best_h_fin.reshape(*row_prefix, num_vecs),
        best_m_fin.reshape(*row_prefix, num_vecs),
        best_a_fin.reshape(*row_prefix, num_vecs),
        best_s0_fin.reshape(*row_prefix, num_groups),
        box_bits=box_bits,
        subgain_q=best_q_fin.reshape(*row_prefix, num_groups) if use_subgain else None,
        dual_grid=dual_grid,
        mode_bits=best_mode_fin.reshape(*row_prefix, num_groups) if dual_grid else None,
    )


def _emit_l5_weighted_warped_cvp_32d_metal_block(body_code: str, *, warped: bool) -> str:
    if not warped:
        return f"""
        uchar z0_h[2], z1_h[2];
        char s0_h[2], s1_h[2];
        float best_err = INFINITY;
        uint best_h = 0u;
        uint best_cmask = 0u;
        int best_fidx = -1;

        for (uint h = 0u; h < 2u; ++h) {{
            float y = v_my - float(h);
            float u0 = 0.25f * y;
            float u1 = u0 - 0.5f;
            float z0f = clamp(metal::rint(u0), 0.0f, z_hi);
            float z1f = clamp(metal::rint(u1), 0.0f, z_hi);
            float res0 = 4.0f * z0f - y;
            float res1 = (2.0f + 4.0f * z1f) - y;
            float e0_my = om_c_my * (res0 * res0);
            float e1_my = om_c_my * (res1 * res1);

            float c0_p = (z0f + 1.0f <= z_hi) ? (om_c_my * (16.0f + 8.0f * res0)) : INFINITY;
            float c0_m = (z0f - 1.0f >= 0.0f) ? (om_c_my * (16.0f - 8.0f * res0)) : INFINITY;
            bool u0_p = (c0_p <= c0_m);
            float d0_my = max(0.0f, u0_p ? c0_p : c0_m);

            float c1_p = (z1f + 1.0f <= z_hi) ? (om_c_my * (16.0f + 8.0f * res1)) : INFINITY;
            float c1_m = (z1f - 1.0f >= 0.0f) ? (om_c_my * (16.0f - 8.0f * res1)) : INFINITY;
            bool u1_p = (c1_p <= c1_m);
            float d1_my = max(0.0f, u1_p ? c1_p : c1_m);

            uchar z0i = uchar(int(z0f));
            uchar z1i = uchar(int(z1f));
            z0_h[h] = z0i;
            z1_h[h] = z1i;
            s0_h[h] = u0_p ? char(1) : char(-1);
            s1_h[h] = u1_p ? char(1) : char(-1);

            tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
            tg_e0[sg][lane] = e0_my;
            tg_e1[sg][lane] = e1_my;
            tg_d0[sg][lane] = d0_my;
            tg_d1[sg][lane] = d1_my;

            float base = simd_sum(0.5f * (e0_my + e1_my));
            float d_lo = simd_min(min(d0_my, d1_my));
            uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
            uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint dp_mask = p0_mask ^ p1_mask;
            uint mu = dp_mask ^ um;
            uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);
{body_code}
        }}

        float g_min_err = simd_min(best_err);
        uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
        uint win_lane = ctz(win_mask);
        uint wh = simd_shuffle(best_h, win_lane);
        uint wcm = simd_shuffle(best_cmask, win_lane);
        int wfidx = simd_shuffle(best_fidx, win_lane);

        uint wbm = wcm ^ U_MASKS[win_lane];
        uint my_b = (wbm >> lane) & 1u;
        int my_z = int(my_b ? z1_h[wh] : z0_h[wh]);
        if (int(lane) == wfidx) {{
            my_z += int(my_b ? s1_h[wh] : s0_h[wh]);
        }}
        float cur_y = float(int(wh) + 2 * int(my_b) + 4 * my_z) + m_sh0;
"""
    return f"""
        uchar z0_h[2], z1_h[2], z0_alt_h[2], z1_alt_h[2];
        float best_err = INFINITY;
        uint best_h = 0u;
        uint best_cmask = 0u;
        int best_fidx = -1;

        for (uint h = 0u; h < 2u; ++h) {{
            float y = v_my - float(h);
            float e0_ev = INFINITY, e0_od = INFINITY;
            uchar z0_ev = 0u, z0_od = 1u;
            float e1_ev = INFINITY, e1_od = INFINITY;
            uchar z1_ev = 0u, z1_od = 1u;

            for (uint z = 0u; z <= z_max_u; ++z) {{
                float vz = float(z & 1u) * 4.0f
                         + float((z >> 1u) & 1u) * m_cz1
                         + float((z >> 2u) & 1u) * m_cz2;
                float r0 = vz - y;
                float e0 = om_c_my * (r0 * r0);
                float r1 = (vz + 2.0f) - y;
                float e1 = om_c_my * (r1 * r1);
                if ((z & 1u) == 0u) {{
                    if (e0 < e0_ev) {{ e0_ev = e0; z0_ev = uchar(z); }}
                    if (e1 < e1_ev) {{ e1_ev = e1; z1_ev = uchar(z); }}
                }} else {{
                    if (e0 < e0_od) {{ e0_od = e0; z0_od = uchar(z); }}
                    if (e1 < e1_od) {{ e1_od = e1; z1_od = uchar(z); }}
                }}
            }}

            float e0_my, d0_my, e1_my, d1_my;
            uchar z0i, z1i;
            if (e0_ev <= e0_od) {{
                e0_my = e0_ev; z0i = z0_ev; d0_my = max(0.0f, e0_od - e0_ev); z0_alt_h[h] = z0_od;
            }} else {{
                e0_my = e0_od; z0i = z0_od; d0_my = max(0.0f, e0_ev - e0_od); z0_alt_h[h] = z0_ev;
            }}
            if (e1_ev <= e1_od) {{
                e1_my = e1_ev; z1i = z1_ev; d1_my = max(0.0f, e1_od - e1_ev); z1_alt_h[h] = z1_od;
            }} else {{
                e1_my = e1_od; z1i = z1_od; d1_my = max(0.0f, e1_ev - e1_od); z1_alt_h[h] = z1_ev;
            }}
            z0_h[h] = z0i;
            z1_h[h] = z1i;

            tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
            tg_e0[sg][lane] = e0_my;
            tg_e1[sg][lane] = e1_my;
            tg_d0[sg][lane] = d0_my;
            tg_d1[sg][lane] = d1_my;

            float base = simd_sum(0.5f * (e0_my + e1_my));
            float d_lo = simd_min(min(d0_my, d1_my));
            uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
            uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint dp_mask = p0_mask ^ p1_mask;
            uint mu = dp_mask ^ um;
            uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);
{body_code}
        }}

        float g_min_err = simd_min(best_err);
        uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
        uint win_lane = ctz(win_mask);
        uint wh = simd_shuffle(best_h, win_lane);
        uint wcm = simd_shuffle(best_cmask, win_lane);
        int wfidx = simd_shuffle(best_fidx, win_lane);

        uint wbm = wcm ^ U_MASKS[win_lane];
        uint my_b = (wbm >> lane) & 1u;
        uchar my_zu = my_b ? z1_h[wh] : z0_h[wh];
        if (int(lane) == wfidx) {{
            my_zu = my_b ? z1_alt_h[wh] : z0_alt_h[wh];
        }}
        int my_z = int(my_zu);
        float cur_y = m_sh0 + float(wh) + 2.0f * float(my_b)
                    + 4.0f * float(my_z & 1)
                    + m_cz1 * float((my_z >> 1) & 1)
                    + m_cz2 * float((my_z >> 2) & 1);
"""


def _get_l5_stacked_metal_kernel(
    *,
    box_bits: int,
    dual_grid: bool,
    symmetric: bool,
    use_subgain: bool,
    num_sg: int = 4,
) -> Any:
    key = (int(box_bits), bool(dual_grid), bool(symmetric), bool(use_subgain), int(num_sg))
    kern = _L5_STACKED_METAL_KERNELS.get(key)
    if kern is not None:
        return kern

    import mlx.core as mx
    from .l5_lattice import L5_FUSED_WORDS_PER_G64, l5_dual_grid_plane_params
    from .l5_metal import _ENC_B2_4X2_BODY, _build_enc_metal_header

    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    std_half_span = 0.5 * float((1 << box_bits) - 1)
    cvp_blk = _emit_l5_weighted_warped_cvp_32d_metal_block(_ENC_B2_4X2_BODY, warped=dual_grid)

    if dual_grid:
        (cz1_0, cz2_0, sh0_0), (cz1_1, cz2_1, sh0_1) = l5_dual_grid_plane_params(box_bits)
        sr0 = (-sh0_0) / std_half_span
        sr1 = (-sh0_1) / std_half_span
        n_modes = 2
    else:
        cz1_0 = 8.0
        cz2_0 = 16.0 if box_bits == 5 else 0.0
        sh0_0 = -std_half_span if symmetric else 0.0
        cz1_1, cz2_1, sh0_1 = cz1_0, cz2_0, sh0_0
        sr0, sr1 = 1.0, 1.0
        n_modes = 1

    s_lo_lit = "0.0f" if dual_grid else "-65504.0f"
    zero_clean = "s0_h = (s0_h == half(0.0h)) ? half(0.0h) : s0_h;" if dual_grid else ""

    if box_bits == 4:
        extra_planes = """
    uint z0_msb = simd_or(((z0_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z1_msb = simd_or(((z1_val & 2u) != 0u) ? (1u << lane) : 0u);
"""
        extra_writes = """
        out_fused[off + 4u] = z0_msb;
        out_fused[off + 5u] = z1_msb;
"""
    else:
        extra_planes = """
    uint z0_mid = simd_or(((z0_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z1_mid = simd_or(((z1_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z0_msb = simd_or(((z0_val & 4u) != 0u) ? (1u << lane) : 0u);
    uint z1_msb = simd_or(((z1_val & 4u) != 0u) ? (1u << lane) : 0u);
"""
        extra_writes = """
        out_fused[off + 4u] = z0_mid;
        out_fused[off + 5u] = z1_mid;
        out_fused[off + 6u] = z0_msb;
        out_fused[off + 7u] = z1_msb;
"""

    w3_s0_expr = (
        "((uint(as_type<ushort>(win_s0)) & 0x7FFFu) | ((win_mode & 1u) << 15u))"
        if dual_grid
        else "uint(as_type<ushort>(win_s0))"
    )

    if use_subgain:
        mode_gain_blk = f"""
        float mode_err = INFINITY;
        half mode_s0 = half(0.0h);
        uint mode_qu = 0u;
        if (lane == 0u) {{
            int qc_base = 0;
            if (msid[0] > 1e-12f && msid[1] > 1e-12f) {{
                float lr = metal::log2(msid[1] / msid[0]);
                qc_base = clamp(int(metal::rint(lr * 16.0f)), -32, 31);
            }} else if (msid[0] <= 1e-12f && msid[1] > 1e-12f) {{
                qc_base = 31;
            }} else if (msid[0] > 1e-12f && msid[1] <= 1e-12f) {{
                qc_base = -32;
            }}
            int cands[6] = {{
                clamp(qc_base - 2, -32, 31),
                clamp(qc_base - 1, -32, 31),
                qc_base,
                clamp(qc_base + 1, -32, 31),
                clamp(qc_base + 2, -32, 31),
                0
            }};
            for (uint ci = 0u; ci < 6u; ++ci) {{
                uint qu = uint(cands[ci] & 63);
                float r = SUBGAIN_LUT[qu];
                float num = mwy[0] + r * mwy[1];
                float den = myy[0] + (r * r) * myy[1];
                float s0_opt = (den > 1e-12f) ? (num / den) : 0.0f;
                half s0_h = half(clamp(s0_opt, {s_lo_lit}, 65504.0f));
                {zero_clean}
                float s0_f = float(s0_h);
                float err_g = max(0.0f, ww_tot - 2.0f * s0_f * num + (s0_f * s0_f) * den);
                if (err_g < mode_err) {{
                    mode_err = err_g;
                    mode_s0 = s0_h;
                    mode_qu = qu;
                }}
            }}
        }}
"""
    else:
        mode_gain_blk = f"""
        float mode_err = INFINITY;
        half mode_s0 = half(0.0h);
        uint mode_qu = 0u;
        if (lane == 0u) {{
            float num = mwy[0] + mwy[1];
            float den = myy[0] + myy[1];
            float s0_opt = (den > 1e-12f) ? (num / den) : 0.0f;
            half s0_h = half(clamp(s0_opt, {s_lo_lit}, 65504.0f));
            {zero_clean}
            float s0_f = float(s0_h);
            mode_err = max(0.0f, ww_tot - 2.0f * s0_f * num + (s0_f * s0_f) * den);
            mode_s0 = s0_h;
        }}
"""

    src = f"""
    constexpr uint NUM_SG = {num_sg}u;
    constexpr float M0_CZ1 = {cz1_0:.7f}f, M1_CZ1 = {cz1_1:.7f}f;
    constexpr float M0_CZ2 = {cz2_0:.7f}f, M1_CZ2 = {cz2_1:.7f}f;
    constexpr float M0_SH0 = {sh0_0:.7f}f, M1_SH0 = {sh0_1:.7f}f;
    constexpr float M0_SR  = {sr0:.9f}f,   M1_SR  = {sr1:.9f}f;
    (void)M0_CZ1; (void)M1_CZ1; (void)M0_CZ2; (void)M1_CZ2;
    (void)M0_SH0; (void)M1_SH0; (void)M0_SR; (void)M1_SR;

    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_groups = params[0];
    uint z_max_u = params[1];
    float z_hi = float(z_max_u);
    uint n_alphas = params[2];
    uint groups_per_row = params[3];
    (void)z_max_u; (void)z_hi;

    uint tid = thread_position_in_grid.x;
    uint g = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (g >= n_groups) return;

    float w0 = float(w_in[(size_t)g * 64u + lane]);
    float w1 = float(w_in[(size_t)g * 64u + 32u + lane]);

    uint g_col = g % groups_per_row;
    float omc0 = om_cvp[(size_t)g_col * 64u + lane];
    float omc1 = om_cvp[(size_t)g_col * 64u + 32u + lane];
    float ome0 = om_ev[(size_t)g_col * 64u + lane];
    float ome1 = om_ev[(size_t)g_col * 64u + 32u + lane];

    float ww_tot = simd_sum(ome0 * w0 * w0 + ome1 * w1 * w1);

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;

    float best_g_err = INFINITY;
    uchar win_z[2] = {{ 0u, 0u }};
    uint win_h[2] = {{ 0u, 0u }};
    uint win_m[2] = {{ 0u, 0u }};
    uint win_a[2] = {{ 0u, 0u }};
    half win_s0 = half(0.0h);
    uint win_qu = 0u;
    uint win_mode = 0u;

    for (uint mi = 0u; mi < {n_modes}u; ++mi) {{
        float m_cz1 = (mi == 0u) ? M0_CZ1 : M1_CZ1;
        float m_cz2 = (mi == 0u) ? M0_CZ2 : M1_CZ2;
        float m_sh0 = (mi == 0u) ? M0_SH0 : M1_SH0;
        float m_sr  = (mi == 0u) ? M0_SR  : M1_SR;
        (void)m_cz1; (void)m_cz2; (void)m_sr;

        uchar mz[2];
        uint mh[2], mm[2], ma[2];
        float mwy[2], myy[2], msid[2];

        for (uint vi = 0u; vi < 2u; ++vi) {{
            float wv = (vi == 0u) ? w0 : w1;
            float om_c_my = (vi == 0u) ? omc0 : omc1;
            float om_e_my = (vi == 0u) ? ome0 : ome1;
            float om_e_sum = simd_sum(om_e_my);
            float v_ss = simd_sum(om_e_my * wv * wv);
            float v_rms = metal::sqrt((om_e_sum > 1e-30f) ? (v_ss / om_e_sum) : (simd_sum(wv * wv) * (1.0f / 32.0f))) + 1e-12f;
            float wn = wv / v_rms;

            float best_v_err = INFINITY;
            uchar bz = 0u;
            uint bh = 0u, bm = 0u, bcm = 0u;
            float bwy = 0.0f, byy = 0.0f, bsid = 0.0f;

            for (uint ai = 0u; ai < n_alphas; ++ai) {{
                float alpha = alphas[ai] * m_sr;
                float v_my = wn * alpha - m_sh0;
{cvp_blk}
                float wy = simd_sum(om_e_my * wv * cur_y);
                float yy = simd_sum(om_e_my * cur_y * cur_y);
                float wy_u = simd_sum(wv * cur_y);
                float yy_u = simd_sum(cur_y * cur_y);
                float s_opt = (yy > 1e-12f) ? (wy / yy) : ((yy_u > 1e-12f) ? (wy_u / yy_u) : 0.0f);
                float s_h = float(half(clamp(s_opt, {s_lo_lit}, 65504.0f)));
                float diff_v = wv - s_h * cur_y;
                float err_v = simd_sum(om_e_my * diff_v * diff_v);
                if (err_v < best_v_err) {{
                    best_v_err = err_v;
                    bz = uchar(my_z);
                    bh = wh;
                    bm = win_lane;
                    bcm = wcm;
                    bwy = wy;
                    byy = yy;
                    bsid = s_opt;
                }}
            }}
            mz[vi] = bz;
            mh[vi] = bh;
            mm[vi] = bm;
            ma[vi] = (lane == 0u) ? c_mask_to_rm_msg(bcm) : 0u;
            mwy[vi] = bwy;
            myy[vi] = byy;
            msid[vi] = bsid;
        }}
{mode_gain_blk}
        float mode_err_all = simd_broadcast(mode_err, 0u);
        if (mode_err_all < best_g_err) {{
            best_g_err = mode_err_all;
            win_z[0] = mz[0]; win_z[1] = mz[1];
            win_h[0] = mh[0]; win_h[1] = mh[1];
            win_m[0] = mm[0]; win_m[1] = mm[1];
            win_a[0] = ma[0]; win_a[1] = ma[1];
            win_s0 = mode_s0;
            win_qu = mode_qu;
            win_mode = mi;
        }}
    }}

    uint z0_val = uint(win_z[0]);
    uint z1_val = uint(win_z[1]);
    uint z0_lsb_31 = simd_or(((z0_val & 1u) != 0u && lane < 31u) ? (1u << lane) : 0u);
    uint z1_lsb_31 = simd_or(((z1_val & 1u) != 0u && lane < 31u) ? (1u << lane) : 0u);
{extra_planes}
    if (lane == 0u) {{
        uint w0_o = z0_lsb_31 | ((win_h[0] & 1u) << 31u);
        uint w1_o = z1_lsb_31 | ((win_h[1] & 1u) << 31u);
        uint w2_o = (win_a[0] & 0xFFFFu) | ((win_a[1] & 0xFFFFu) << 16u);
        uint w3_o = {w3_s0_expr}
                  | ((win_m[0] & 31u) << 16u)
                  | ((win_m[1] & 31u) << 21u)
                  | ((win_qu & 63u) << 26u);
        size_t off = (size_t)g * {wpg}u;
        out_fused[off + 0u] = w0_o;
        out_fused[off + 1u] = w1_o;
        out_fused[off + 2u] = w2_o;
        out_fused[off + 3u] = w3_o;
{extra_writes}
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"l5_r{box_bits}_wcvp_dg{int(dual_grid)}_sym{int(symmetric)}_sub{int(use_subgain)}_sg{num_sg}",
        input_names=["w_in", "om_cvp", "om_ev", "alphas", "params"],
        output_names=["out_fused"],
        source=src,
        header=_build_enc_metal_header(),
        ensure_row_contiguous=True,
    )
    _L5_STACKED_METAL_KERNELS[key] = kern
    return kern


def _quantize_l5_stacked_gpu(
    w_mx: Any,
    om_cvp: np.ndarray,
    om_ev: np.ndarray,
    *,
    box_bits: int,
    dual_grid: bool,
    symmetric: bool,
    use_subgain: bool,
    rms_alphas: tuple[float, ...],
) -> Any:
    import mlx.core as mx
    from .l5_lattice import L5_FUSED_WORDS_PER_G64

    row_prefix = tuple(int(d) for d in w_mx.shape[:-1])
    k_dim = int(w_mx.shape[-1])
    num_groups_per_row = k_dim // _L5_GROUP_SIZE
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    if n_rows == 0:
        return mx.zeros((*row_prefix, num_groups_per_row * wpg), dtype=mx.uint32)

    total_groups = n_rows * num_groups_per_row
    z_max = (1 << (box_bits - 2)) - 1

    om_c_mx = mx.array(np.ascontiguousarray(om_cvp.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    om_e_mx = mx.array(np.ascontiguousarray(om_ev.reshape(-1), dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    alphas_mx = mx.array([float(a) for a in rms_alphas], dtype=mx.float32)  # guard: allow-fp32
    params_mx = mx.array(
        [total_groups, z_max, len(rms_alphas), num_groups_per_row], dtype=mx.uint32
    )

    w_in = w_mx
    if w_in.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        w_in = w_in.astype(mx.float32)  # guard: allow-fp32
    w_contig = mx.contiguous(w_in).reshape(total_groups, _L5_GROUP_SIZE)

    num_sg = 4
    tg = num_sg * 32
    grid_x = ((total_groups * 32 + tg - 1) // tg) * tg
    kern = _get_l5_stacked_metal_kernel(
        box_bits=box_bits,
        dual_grid=dual_grid,
        symmetric=symmetric,
        use_subgain=use_subgain,
        num_sg=num_sg,
    )
    (out_fused,) = kern(
        inputs=[w_contig, om_c_mx, om_e_mx, alphas_mx, params_mx],
        template=[("T", w_contig.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(*row_prefix, num_groups_per_row * wpg)],
        output_dtypes=[mx.uint32],
    )
    return out_fused


def quantize_l5_weighted_cvp_stacked(
    w: Any,
    h_diag: Any | None = None,
    *,
    box_bits: int = 4,
    dual_grid: bool = True,
    symmetric: bool = True,
    use_subgain: bool = True,
    gauge_mode: str = "rms",
    alpha_grid: tuple[float, ...] | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
    use_gpu: bool | None = None,
    return_mlx: bool | None = None,
) -> Any:
    """Stacked zero-FWHT diagonal-``H_ii`` weighted ``L5-R4`` / ``L5-R5`` + ``w3[15]`` dual-grid encoder.

    Promoted from Stage-0 ``fs-kg14`` strictly with weighted-RMS gauge (``gauge_mode="rms"``;
    ``L_inf`` gauge was killed in Stage-0) and ``s0 >= 0`` preserving the ``w3[15]`` dual-grid mode
    bit at zero extra wire bytes (exact ``3.000 bpw`` for ``box_bits=4``, ``4.000 bpw`` for
    ``box_bits=5``), bit-exact compatible with unmodified ``dequantize_l5_fused_g64_np``,
    ``gather_qmm_l5``, and ``qmm_l5``.
    """
    if isinstance(box_bits, (bool, np.bool_)) or not isinstance(box_bits, (int, np.integer)):
        raise ValueError(f"Expected integer box_bits in (4, 5), got {box_bits!r}")
    r = int(box_bits)
    if r not in (4, 5):
        raise ValueError(f"Expected box_bits in (4, 5), got {box_bits!r}")
    dg = bool(dual_grid)
    sym = bool(symmetric)
    if dg and not sym:
        raise ValueError("dual_grid=True requires symmetric=True")
    if gauge_mode != "rms":
        raise ValueError(
            f"Unsupported gauge_mode={gauge_mode!r}; only 'rms' is promoted (L_inf gauge was killed in Stage-0)"
        )
    if use_esg and h_diag is None:
        raise ValueError("use_esg=True requires h_diag to be provided")

    w_is_mlx = _is_mlx_array(w)
    if w_is_mlx:
        mx_mod = _get_loaded_mlx_core()
        if mx_mod is not None and (w.dtype == mx_mod.bool_ or w.dtype == mx_mod.complex64):
            raise ValueError("w must be a real numeric array (bool and complex are not supported)")
        w_shape = tuple(int(d) for d in w.shape)
    else:
        w = np.asarray(w)
        if w.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"w must be a real numeric array, got dtype {w.dtype}")
        w_shape = w.shape
    if len(w_shape) < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_shape}")
    k_dim = w_shape[-1]
    if k_dim == 0 or k_dim % _L5_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be a positive multiple of {_L5_GROUP_SIZE}")

    if alpha_grid is not None:
        eff_rms = _validate_alpha_grid(alpha_grid)
    elif h_diag is not None:
        eff_rms = DEFAULT_WEIGHTED_L5_ALPHA_GRID_R4 if r == 4 else DEFAULT_WEIGHTED_L5_ALPHA_GRID_R5
    else:
        eff_rms = _STD_L5_ALPHA_GRID_R4 if r == 4 else _STD_L5_ALPHA_GRID_R5

    num_groups = k_dim // _L5_GROUP_SIZE
    perm: np.ndarray | None = None
    if h_diag is None:
        om_cvp = np.ones((num_groups, 2, _L5_DIM), dtype=np.float64)
        om_ev = om_cvp
    else:
        h_valid = validate_h_diag(h_diag, k_dim, damp_ratio=damp_ratio)
        if use_esg:
            perm, _ = compute_esg_permutation(h_valid, _L5_DIM)
            h_work = h_valid[perm]
        else:
            h_work = h_valid
        om_cvp, om_ev = normalize_h_diag_blocks(
            h_work, group_size=_L5_GROUP_SIZE, vec_dim=_L5_DIM
        )

    want_gpu = (w_is_mlx and _metal_active_if_loaded()) if use_gpu is None else bool(use_gpu)
    want_mlx = (w_is_mlx or want_gpu) if return_mlx is None else bool(return_mlx)

    if want_gpu:
        import mlx.core as mx

        if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
            raise RuntimeError(
                "use_gpu=True requested for quantize_l5_weighted_cvp_stacked, but Metal GPU is unavailable"
            )
        w_mx = (
            w
            if isinstance(w, mx.array)
            else mx.array(np.ascontiguousarray(w, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        )
        if perm is not None:
            pi_mx = mx.array(perm.astype(np.int32))
            w_mx = mx.take(w_mx, pi_mx, axis=-1)
        fused_mx = _quantize_l5_stacked_gpu(
            w_mx,
            om_cvp,
            om_ev,
            box_bits=r,
            dual_grid=dg,
            symmetric=sym,
            use_subgain=use_subgain,
            rms_alphas=eff_rms,
        )
        if want_mlx:
            return fused_mx
        mx.eval(fused_mx)  # guard: allow-eval
        return np.ascontiguousarray(np.asarray(fused_mx), dtype=np.uint32)

    w_f64 = _to_numpy_f64(w)
    if perm is not None:
        w_f64 = np.ascontiguousarray(np.take(w_f64, perm, axis=-1))
    fused_np = _quantize_l5_stacked_cpu(
        w_f64,
        om_cvp,
        om_ev,
        box_bits=r,
        dual_grid=dg,
        symmetric=sym,
        use_subgain=use_subgain,
        rms_alphas=eff_rms,
    )
    if want_mlx:
        import mlx.core as mx

        return mx.array(fused_np, dtype=mx.uint32)
    return fused_np


__all__ = [
    "DEFAULT_H_DIAG_DAMP_RATIO",
    "DEFAULT_H_DIAG_EPS",
    "DEFAULT_WEIGHTED_E8_ALPHA_GRID_2B",
    "DEFAULT_WEIGHTED_E8_ALPHA_GRID_3B",
    "DEFAULT_WEIGHTED_L5_ALPHA_GRID_R4",
    "DEFAULT_WEIGHTED_L5_ALPHA_GRID_R5",
    "FwhtGateDecision",
    "WeightedHDiagAccumulator",
    "apply_swiglu_esg_permutation",
    "compute_esg_permutation",
    "nearest_d8_bounded_weighted",
    "nearest_d8_warped_4_weighted",
    "nearest_e8_bounded_weighted",
    "nearest_e8_warped_2b_weighted",
    "normalize_h_diag_blocks",
    "quantize_e8_2b_wc1_c_weighted",
    "quantize_e8_weighted_cvp",
    "quantize_l5_r4_weighted_cvp",
    "quantize_l5_weighted_cvp_stacked",
    "select_fwht_vs_zero_fwht",
    "validate_h_diag",
    "weighted_group_scale",
    "weighted_h_error",
]
