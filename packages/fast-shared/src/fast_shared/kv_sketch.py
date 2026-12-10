"""Unified 32-byte/key 1-bit KV sketch, `Hist11Exact` top-k, 64-pair full-RoPE, and 4D zero-copy FlashDecoding.

Production module in `fast_shared` implementing promoted Paper #3 / `fs-4ihr` kernels:
  - `fs-yuek`: Zero-copy 4D Split-K BF16 FlashDecoding for BOTH `TH` (`[B_slots, L_cap, H_kv, D]`,
    `fast-qwen4` `QSAKVCache`) and `HT` (`[B_slots, H_kv, L_cap, D]`, `fast-qwen3` / Llama) layouts,
    plus block-native `sparse_gather_sdpa_4d_th_qsa_blocks_metal` (eliminating both the `41.9 MB/tok`
    gather copy and all 7 `QSASelection.indices()` launches) and single-launch `splitk_reduce_metal`.
  - `fs-f7zm [S2]`: Causal query-weighted optimal deflation axis solver `solve_query_weighted_e0_star`
    minimizing `J(e) = (tr(Sigma_Q) - e^T Sigma_Q e)(tr(Sigma_K) - e^T Sigma_K e)` (`0` extra KV bytes).
  - `fs-ka8h` + `fs-4ihr`: `Defl240-Q4-32B` (`D=256`, `16x` K cut) + epilogue-fused GQA reduction
    with `Hist11Exact` (11-bit FP16-ordered `2048`-bin TG-SRAM histogram + `2 B/tok` `ushort4`
    compaction + 32-bin SIMD exact tie-break) and zero-cost prefill-mean GQA centering (`0.0` drift
    under rolling eviction, prefix reuse, and speculative rollback).
  - `fs-am7h`: Inline-fused `64`-pair full-RoPE `spectral_split` Metal kernel for `Llama-3.1` (`D=128`,
    `0 B/tok` trig DRAM vs `512 B/tok` unfused, `<= 1.53e-5` parity vs FP64 trig).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from typing import Any, Literal

import mlx.core as mx
import numpy as np

# ---------------------------------------------------------------------------
# 1. Exact Constants, FP8/UFP8 LUTs & RoPE Profiles
# ---------------------------------------------------------------------------

# Exact optimal 2-bit Lloyd-Max constants for D=128 KeySketchDeflated32B / RB2-112
T_LM_D128: float = 0.9815988216
A_LM_D128: float = 0.4527800347
B_LM_D128: float = 1.5104176085
LAM0_D128: float = 0.5 * (B_LM_D128 + A_LM_D128)  # 0.9815988216
LAM1_D128: float = 0.5 * (B_LM_D128 - A_LM_D128)  # 0.5288187869
LAM_RATIO_D128: float = LAM1_D128 / LAM0_D128     # 0.5387320922
MU1_D128: float = math.sqrt(2.0 / math.pi)        # 0.7978845608

MAX_EXACT_BND: int = 1024
MASK48_U64: np.uint64 = np.uint64(0x0000FFFFFFFFFFFF)


def _build_fp8_e4m3_lut() -> np.ndarray:
    """IEEE-like signed FP8 E4M3FN (bias=7, no inf, 0x7F/0xFF -> finite max 448.0)."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = 448.0
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[code] = sign * val
    return lut


def _build_ufp8_e4m4_lut() -> np.ndarray:
    """Unsigned FP8 E4M4 (bias=7) for strictly non-negative residual norms `w_j`."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        exp = (code >> 4) & 0x0F
        mant = code & 0x0F
        if exp == 0:
            val = (mant / 16.0) * (2.0 ** -6)
        else:
            val = (1.0 + mant / 16.0) * (2.0 ** (exp - 7))
        lut[code] = val
    return lut


FP8_E4M3_LUT: np.ndarray = _build_fp8_e4m3_lut()
UFP8_E4M4_LUT: np.ndarray = _build_ufp8_e4m4_lut()
_FP8_E4M3_SORT_ORDER = np.argsort(FP8_E4M3_LUT)
_FP8_E4M3_SORTED = FP8_E4M3_LUT[_FP8_E4M3_SORT_ORDER]


def encode_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Nearest-neighbor encode float array to signed FP8 E4M3FN uint8 codes."""
    xf = np.asarray(x, dtype=np.float32).ravel()
    idx = np.searchsorted(_FP8_E4M3_SORTED, xf)
    idx_hi = np.minimum(idx, 255)
    idx_lo = np.maximum(idx - 1, 0)
    pick_hi = np.abs(xf - _FP8_E4M3_SORTED[idx_hi]) < np.abs(xf - _FP8_E4M3_SORTED[idx_lo])
    best = np.where(pick_hi, idx_hi, idx_lo)
    return _FP8_E4M3_SORT_ORDER[best].astype(np.uint8).reshape(np.asarray(x).shape)


def encode_ufp8_e4m4(x: np.ndarray) -> np.ndarray:
    """Nearest-neighbor encode non-negative float array to unsigned UFP8 E4M4 uint8 codes."""
    xf = np.maximum(np.asarray(x, dtype=np.float32), 0.0).ravel()
    idx = np.searchsorted(UFP8_E4M4_LUT, xf)
    idx_hi = np.minimum(idx, 255)
    idx_lo = np.maximum(idx - 1, 0)
    pick_hi = np.abs(xf - UFP8_E4M4_LUT[idx_hi]) < np.abs(xf - UFP8_E4M4_LUT[idx_lo])
    return np.where(pick_hi, idx_hi, idx_lo).astype(np.uint8).reshape(np.asarray(x).shape)


_METAL_ADDRSPACE_HELPERS: str = """
inline const device ulong4* _as_u64x4(const device ulong* p) { return (const device ulong4*)p; }
inline const constant ulong4* _as_u64x4(const constant ulong* p) { return (const constant ulong4*)p; }
inline const device uint4* _as_u32x4(const device uint* p) { return (const device uint4*)p; }
inline const constant uint4* _as_u32x4(const constant uint* p) { return (const constant uint4*)p; }
inline const device half4* _as_f16x4(const device half* p) { return (const device half4*)p; }
inline const constant half4* _as_f16x4(const constant half* p) { return (const constant half4*)p; }
inline const device float2* _as_f32x2(const device float* p) { return (const device float2*)p; }
inline const constant float2* _as_f32x2(const constant float* p) { return (const constant float2*)p; }
inline const device float4* _as_f32x4(const device float* p) { return (const device float4*)p; }
inline const constant float4* _as_f32x4(const constant float* p) { return (const constant float4*)p; }
inline const device bfloat4* _as_bf4(const device bfloat* p) { return (const device bfloat4*)p; }
inline const constant bfloat4* _as_bf4(const constant bfloat* p) { return (const constant bfloat4*)p; }
inline const device vec<int8_t, 4>* _as_i8x4(const device int8_t* p) { return (const device vec<int8_t, 4>*)p; }
inline const constant vec<int8_t, 4>* _as_i8x4(const constant int8_t* p) { return (const constant vec<int8_t, 4>*)p; }
"""


def _reject_bool_scalar(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got bool ({value!r})")
    if isinstance(value, mx.array):
        if value.dtype == mx.bool_:
            raise TypeError(f"{name} must be an integer, got mx.bool_")
        if not mx.issubdtype(value.dtype, mx.integer):
            raise TypeError(f"{name} must be an integer, got {value.dtype}")
        if value.size != 1:
            raise ValueError(f"{name} must be a scalar integer, got shape {tuple(value.shape)}")
        mx.eval(value)  # guard: allow-eval
        return int(value.item())
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise TypeError(f"{name} must be an integer, got {type(value).__name__}")


def _validate_slot(slot: Any, batch_size: int, *, name: str = "slot") -> int:
    s = _reject_bool_scalar(slot, name=name)
    if s < 0 or s >= int(batch_size):
        raise IndexError(f"{name}={s} out of bounds for batch_size={batch_size}")
    return s


def _validate_slot_idx(
    slot_idx: Any,
    b_act: int,
    batch_size: int,
    *,
    allow_duplicates: bool,
    name: str = "slot_idx",
) -> list[int]:
    if slot_idx is None:
        if b_act > int(batch_size):
            raise IndexError(f"Default {name} range(0..{b_act - 1}) out of bounds for batch_size={batch_size}")
        return list(range(b_act))
    if isinstance(slot_idx, mx.array):
        if slot_idx.dtype == mx.bool_ or not mx.issubdtype(slot_idx.dtype, mx.integer):
            raise TypeError(f"{name} must contain integers, got {slot_idx.dtype}")
        mx.eval(slot_idx)  # guard: allow-eval
        raw_list = np.asarray(slot_idx).reshape(-1).tolist()
    elif isinstance(slot_idx, np.ndarray):
        if slot_idx.dtype == np.bool_ or not np.issubdtype(slot_idx.dtype, np.integer):
            raise TypeError(f"{name} must contain integers, got numpy dtype {slot_idx.dtype}")
        raw_list = slot_idx.reshape(-1).tolist()
    else:
        raw_list = list(slot_idx)
    if len(raw_list) != b_act:
        raise ValueError(f"{name} length {len(raw_list)} != batch size {b_act}")
    slots = [_validate_slot(item, batch_size, name=name) for item in raw_list]
    if not allow_duplicates and len(set(slots)) != len(slots):
        raise ValueError(f"{name} contains duplicate slots: {slots}")
    return slots


def _validate_k_budget(k_total: Any, n_sinks: Any, n_local: Any) -> tuple[int, int, int]:
    kt = _reject_bool_scalar(k_total, name="k_total")
    ns = _reject_bool_scalar(n_sinks, name="n_sinks")
    nl = _reject_bool_scalar(n_local, name="n_local")
    if kt <= 0:
        raise ValueError(f"k_total must be > 0, got {kt}")
    if ns < 0 or nl < 0:
        raise ValueError(f"n_sinks ({ns}) and n_local ({nl}) must be >= 0")
    if kt < ns + nl:
        raise ValueError(f"k_total ({kt}) must be >= n_sinks + n_local ({ns} + {nl} = {ns + nl})")
    return kt, ns, nl


def _validate_profile_defl240(profile: RoPEProfile) -> None:
    if int(profile.n_pairs) != 32:
        raise ValueError(
            f"Defl240 (D=256) requires a 32-pair RoPEProfile (rope_dims=64); got {profile.name} (n_pairs={profile.n_pairs})"
        )


def _validate_profile_defl128(profile: RoPEProfile) -> None:
    if int(profile.n_pairs) not in (32, 64):
        raise ValueError(
            f"Defl128 (D=128) requires a 32-pair or 64-pair RoPEProfile; got {profile.name} (n_pairs={profile.n_pairs})"
        )


def _prepare_positions_2d_u32(positions: mx.array, b_act: int, min_len: int) -> mx.array:
    if not isinstance(positions, mx.array):
        raise TypeError(f"positions must be an mx.array, got {type(positions).__name__}")
    if positions.dtype == mx.bool_ or not mx.issubdtype(positions.dtype, mx.integer):
        raise TypeError(f"positions must have integer dtype, got {positions.dtype}")
    if positions.ndim == 1:
        pos_2d = positions[None, :]
    elif positions.ndim == 2:
        pos_2d = positions
    else:
        raise ValueError(f"positions must be 1D [L] or 2D [B, L], got shape {tuple(positions.shape)}")
    if int(pos_2d.shape[0]) not in (1, b_act):
        raise ValueError(f"positions batch dim {int(pos_2d.shape[0])} must be 1 or {b_act}")
    if int(pos_2d.shape[1]) < min_len:
        raise ValueError(f"positions length {int(pos_2d.shape[1])} < required {min_len}")
    return mx.contiguous(pos_2d.astype(mx.uint32))


def _normalize_positions_batch_np(
    positions: mx.array | np.ndarray | Sequence[Any],
    b_act: int,
    t_len: int,
    *,
    name: str = "positions",
) -> np.ndarray:
    """Validate and normalize 1D `[>=T]` or 2D `[1|B_act, >=T]` integer positions into contiguous `uint32[B_act, T]`."""
    if isinstance(positions, mx.array):
        if positions.dtype == mx.bool_ or not mx.issubdtype(positions.dtype, mx.integer):
            raise TypeError(f"{name} must have integer dtype, got {positions.dtype}")
        mx.eval(positions)  # guard: allow-eval
        raw = np.asarray(positions, dtype=np.int64)
    elif isinstance(positions, np.ndarray):
        if positions.dtype == np.bool_ or not np.issubdtype(positions.dtype, np.integer):
            raise TypeError(f"{name} must have integer dtype, got numpy dtype {positions.dtype}")
        raw = positions.astype(np.int64, copy=False)
    else:
        raw_obj = np.asarray(positions, dtype=object)
        if raw_obj.ndim not in (1, 2):
            raise ValueError(f"{name} must be 1D [L] or 2D [B, L], got shape {tuple(raw_obj.shape)}")
        flat_vals = [_reject_bool_scalar(item, name=name) for item in raw_obj.reshape(-1).tolist()]
        raw = np.array(flat_vals, dtype=np.int64).reshape(raw_obj.shape)

    if raw.ndim == 1:
        if int(raw.shape[0]) < t_len:
            raise ValueError(f"{name} length {int(raw.shape[0])} < required {t_len}")
        if raw.size > 0 and int(np.min(raw)) < 0:
            raise ValueError(f"{name} must be non-negative, got min={int(np.min(raw))}")
        if raw.size > 0 and int(np.max(raw)) > 0xFFFFFFFF:
            raise ValueError(f"{name} exceeds uint32 range, got max={int(np.max(raw))}")
        sliced = raw[:t_len].astype(np.uint32, copy=False)
        return np.broadcast_to(sliced[None, :], (b_act, t_len)).copy()
    if raw.ndim == 2:
        if int(raw.shape[0]) not in (1, b_act):
            raise ValueError(f"{name} batch dim {int(raw.shape[0])} must be 1 or {b_act}")
        if int(raw.shape[1]) < t_len:
            raise ValueError(f"{name} length {int(raw.shape[1])} < required {t_len}")
        if raw.size > 0 and int(np.min(raw)) < 0:
            raise ValueError(f"{name} must be non-negative, got min={int(np.min(raw))}")
        if raw.size > 0 and int(np.max(raw)) > 0xFFFFFFFF:
            raise ValueError(f"{name} exceeds uint32 range, got max={int(np.max(raw))}")
        sliced = raw[:, :t_len].astype(np.uint32, copy=False)
        if int(sliced.shape[0]) == 1 and b_act != 1:
            return np.broadcast_to(sliced, (b_act, t_len)).copy()
        return np.ascontiguousarray(sliced, dtype=np.uint32)
    raise ValueError(f"{name} must be 1D [L] or 2D [B, L], got shape {tuple(raw.shape)}")


def _validate_batched_survivors(survivors_i32: mx.array, b_act: int, h_kv: int, h_q: int) -> None:
    if survivors_i32.ndim != 3:
        raise ValueError(f"survivors_i32 must be 3D [B_act, H_surv, K], got shape {tuple(survivors_i32.shape)}")
    if int(survivors_i32.shape[0]) != b_act:
        raise ValueError(f"survivors_i32 batch dim {int(survivors_i32.shape[0])} != q batch dim {b_act}")
    h_surv = int(survivors_i32.shape[1])
    if h_surv not in (1, h_kv, h_q):
        raise ValueError(f"survivors_i32 head dim {h_surv} must be in (1, H_kv={h_kv}, H_q={h_q})")


def _validate_int_seq_nonneg(
    values: Any,
    b_act: int,
    *,
    name: str,
    max_val: int | None = None,
) -> list[int]:
    if isinstance(values, mx.array):
        if values.dtype == mx.bool_ or not mx.issubdtype(values.dtype, mx.integer):
            raise TypeError(f"{name} must contain integers, got {values.dtype}")
        mx.eval(values)  # guard: allow-eval
        vals = [int(x) for x in np.asarray(values, dtype=np.int64).reshape(-1).tolist()]
    elif isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{name} must contain integers, got numpy dtype {values.dtype}")
        vals = [int(x) for x in values.astype(np.int64, copy=False).reshape(-1).tolist()]
    else:
        vals = [_reject_bool_scalar(v, name=name) for v in values]
    if len(vals) != b_act:
        raise ValueError(f"{name} length {len(vals)} != batch size {b_act}")
    for v in vals:
        if v < 0:
            raise ValueError(f"{name} contains negative entry {v}: {vals}")
        if max_val is not None and v > max_val:
            raise ValueError(f"{name} contains entry {v} > {max_val}: {vals}")
    return vals


@lru_cache(maxsize=1)
def metal_fp8_lut_header() -> str:
    def _fmt(name: str, arr: np.ndarray) -> str:
        lines = [f"constant half {name}[256] = {{"]
        for i in range(0, 256, 8):
            vals = ", ".join(f"half({float(arr[j]):.8e}f)" for j in range(i, i + 8))
            lines.append(f"    {vals},")
        lines.append("};")
        return "\n".join(lines)

    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + _fmt("FP8_E4M3_LUT", FP8_E4M3_LUT)
        + "\n"
        + _fmt("UFP8_E4M4_LUT", UFP8_E4M4_LUT)
        + "\n"
    )


@dataclass(frozen=True)
class RoPEProfile:
    """Immutable RoPE specification for inline-fused Metal carrier evaluation."""

    name: str
    head_dim: int
    rope_dims: int
    theta: float
    scaling_type: Literal["none", "llama31"] = "none"
    scale_factor: float = 8.0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    orig_max_pos: int = 8192

    @property
    def n_pairs(self) -> int:
        return self.rope_dims // 2

    def inv_freq_f64(self) -> np.ndarray:
        idx = np.arange(0, self.rope_dims, 2, dtype=np.float64)
        inv = 1.0 / (float(self.theta) ** (idx / float(self.rope_dims)))
        if self.scaling_type == "llama31":
            wavelen = 2.0 * math.pi / inv
            lo_wl = self.orig_max_pos / self.low_freq_factor
            hi_wl = self.orig_max_pos / self.high_freq_factor
            scaled = np.empty_like(inv)
            for i, (f, wl) in enumerate(zip(inv, wavelen)):
                if wl < hi_wl:
                    scaled[i] = f
                elif wl > lo_wl:
                    scaled[i] = f / self.scale_factor
                else:
                    smooth = (self.orig_max_pos / wl - self.low_freq_factor) / (
                        self.high_freq_factor - self.low_freq_factor
                    )
                    scaled[i] = (1.0 - smooth) * (f / self.scale_factor) + smooth * f
            return scaled
        return inv

    def default_p_split(self, pos_stride: int = 1) -> int:
        """Split index where midpoint cubic error `|15.5 * s * w_p|^4 / 24 <= 1e-6`."""
        inv = self.inv_freq_f64()
        max_dt = 15.5 * float(pos_stride)
        for p in range(self.n_pairs):
            if ((max_dt * inv[p]) ** 4) / 24.0 <= 1e-6:
                return min(p, 31)
        return min(self.n_pairs, 31)


ROPE_QWEN35_D256 = RoPEProfile(name="qwen35_d256", head_dim=256, rope_dims=64, theta=10_000_000.0)
ROPE_QWEN4_D256 = RoPEProfile(name="qwen4_d256", head_dim=256, rope_dims=64, theta=10_000_000.0)
ROPE_LLAMA31_D128 = RoPEProfile(
    name="llama31_d128",
    head_dim=128,
    rope_dims=128,
    theta=500_000.0,
    scaling_type="llama31",
)


# ---------------------------------------------------------------------------
# 2. `fs-f7zm [S2]`: Causal Query-Weighted Optimal Deflation Axis `e0*`
# ---------------------------------------------------------------------------

def solve_query_weighted_e0_star(
    q_prefill: np.ndarray,
    k_centered_prefill: np.ndarray,
    *,
    mu_hint: np.ndarray | None = None,
    n_iters: int = 40,
) -> np.ndarray:
    """Solve `e0* = argmin_{||e||=1} (tr(Sigma_Q) - e^T Sigma_Q e)(tr(Sigma_K) - e^T Sigma_K e)`.

    Inputs:
      - `q_prefill`: `[N_q, D]` causal prefill queries (all GQA query heads sharing one KV head).
      - `k_centered_prefill`: `[N_k, D]` causal prefill centered residual keys `k_res - mu`.
    Guaranteed `J(e0*) <= min(J(mu_hat), J(pc1_k), J(pc1_q))` at zero extra KV bytes or Metal ops.
    """
    q64 = np.asarray(q_prefill, dtype=np.float64)
    k64 = np.asarray(k_centered_prefill, dtype=np.float64)
    d = int(k64.shape[-1])
    q64 = q64.reshape(-1, d)
    k64 = k64.reshape(-1, d)
    if q64.shape[0] == 0 or k64.shape[0] == 0:
        e = np.zeros((d,), dtype=np.float32)
        e[0] = 1.0
        return e

    sq = (q64.T @ q64) / float(q64.shape[0])
    sk = (k64.T @ k64) / float(k64.shape[0])
    tr_q = max(float(np.trace(sq)), 1e-12)
    tr_k = max(float(np.trace(sk)), 1e-12)
    # Normalize traces to 1 for conditioning invariance
    sq_n = sq / tr_q
    sk_n = sk / tr_k

    def _obj(v: np.ndarray) -> float:
        vq = max(0.0, 1.0 - float(v @ (sq_n @ v)))
        vk = max(0.0, 1.0 - float(v @ (sk_n @ v)))
        return vq * vk

    def _top_evec(mat: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(mat)
        v = vecs[:, int(np.argmax(vals))]
        return v / max(float(np.linalg.norm(v)), 1e-12)

    candidates: list[np.ndarray] = [
        _top_evec(sq_n),
        _top_evec(sk_n),
        _top_evec(sq_n + sk_n),
    ]
    if mu_hint is not None:
        mh = np.asarray(mu_hint, dtype=np.float64).ravel()
        mn = float(np.linalg.norm(mh))
        if mn > 1e-12:
            candidates.append(mh / mn)

    best_e = candidates[0]
    best_j = _obj(best_e)
    for cand in candidates[1:]:
        jc = _obj(cand)
        if jc < best_j:
            best_j = jc
            best_e = cand

    # Multi-start fixed-point majorization-minimization on the unit sphere:
    # At current e, grad(-J(e)) = 2 * [ (1 - e^T Sk e) Sq e + (1 - e^T Sq e) Sk e ]
    # Notice the positive linear combination A(e) = wk*Sq + wq*Sk yields monotonic ascent on -J(e)!
    for init in candidates:
        e = init.copy()
        j_cur = _obj(e)
        for _ in range(n_iters):
            sq_e = sq_n @ e
            sk_e = sk_n @ e
            wq = max(1e-9, 1.0 - float(e @ sq_e))
            wk = max(1e-9, 1.0 - float(e @ sk_e))
            nxt = wk * sq_e + wq * sk_e
            nrm = float(np.linalg.norm(nxt))
            if nrm < 1e-15:
                break
            nxt /= nrm
            j_nxt = _obj(nxt)
            if j_nxt <= j_cur + 1e-15:
                if abs(j_cur - j_nxt) < 1e-12:
                    e = nxt
                    j_cur = j_nxt
                    break
                e = nxt
                j_cur = j_nxt
            else:
                break
        if j_cur < best_j:
            best_j = j_cur
            best_e = e

    # Canonical sign orientation for deterministic prefix reuse
    if mu_hint is not None and float(np.dot(best_e, np.asarray(mu_hint, dtype=np.float64).ravel())) < 0.0:
        best_e = -best_e
    return best_e.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. `fs-yuek`: Zero-Copy 4D Split-K BF16 FlashDecoding (`TH`, `HT`, & `4d_blocks`)
# ---------------------------------------------------------------------------

def zero_copy_gather_disabled() -> bool:
    """Explicit rollback kill-switch via `FAST_SILICON_DISABLE_ZERO_COPY_GATHER=1`."""
    return os.environ.get("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def can_use_sparse_gather_4d(
    q: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    survivors: mx.array,
    *,
    layout: Literal["th", "ht"],
) -> bool:
    """Strict runtime guard before dispatching 4D zero-copy sparse-gather Metal kernel."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q.dtype != mx.bfloat16 or k_4d.dtype != mx.bfloat16 or v_4d.dtype != mx.bfloat16:
        return False
    if q.ndim != 2 or k_4d.ndim != 4 or v_4d.ndim != 4 or survivors.ndim != 2:
        return False
    head_dim = int(q.shape[1])
    if head_dim not in (128, 256, 512):
        return False
    if int(k_4d.shape[3]) != head_dim or int(v_4d.shape[3]) != head_dim:
        return False
    h_kv = int(k_4d.shape[2]) if layout == "th" else int(k_4d.shape[1])
    h_q = int(q.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if int(survivors.shape[0]) not in (1, h_kv, h_q) or int(survivors.shape[1]) <= 0:
        return False
    return True


def can_use_sparse_gather_4d_quant_ht(
    q: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    survivors: mx.array,
    *,
    bits: int,
    group_size: int = 64,
) -> bool:
    """Strict runtime guard for zero-copy 4D quantized `layout='ht'` sparse-gather FlashDecoding (`fs-i7h3`)."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if bits not in (4, 8) or int(group_size) != 64:
        return False
    if q.dtype != mx.bfloat16 or q.ndim != 2 or int(q.shape[1]) != 256 or survivors.ndim != 2:
        return False
    if not (isinstance(k_q, (tuple, list)) and isinstance(v_q, (tuple, list)) and len(k_q) == 3 and len(v_q) == 3):
        return False
    kw, ks, kb = k_q
    vw, vs, vb = v_q
    if kw.ndim != 4 or vw.ndim != 4 or ks.ndim != 4 or kb.ndim != 4 or vs.ndim != 4 or vb.ndim != 4:
        return False
    pack_d = 64 if bits == 8 else 32
    if kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
        return False
    if int(kw.shape[3]) != pack_d or int(vw.shape[3]) != pack_d:
        return False
    if int(ks.shape[3]) != 4 or int(kb.shape[3]) != 4 or int(vs.shape[3]) != 4 or int(vb.shape[3]) != 4:
        return False
    h_kv = int(kw.shape[1])
    h_q = int(q.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if int(survivors.shape[0]) not in (1, h_kv, h_q) or int(survivors.shape[1]) <= 0:
        return False
    return True


def can_use_sparse_gather_4d_kvi8_th(
    q: mx.array,
    k_i8_4d: mx.array,
    k_s_3d: mx.array,
    v_i8_4d: mx.array,
    v_s_3d: mx.array,
    survivors: mx.array,
) -> bool:
    """Strict runtime guard for zero-copy 4D `fast-gemma4` symmetric `kv_i8` (`D=512`, `TH`) FlashDecoding (`fs-ivu0`)."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q.dtype != mx.bfloat16 or q.ndim != 2 or int(q.shape[1]) != 512 or survivors.ndim != 2:
        return False
    if k_i8_4d.dtype != mx.int8 or v_i8_4d.dtype != mx.int8:
        return False
    if k_i8_4d.ndim != 4 or v_i8_4d.ndim != 4 or k_s_3d.ndim != 3 or v_s_3d.ndim != 3:
        return False
    if k_i8_4d.shape != v_i8_4d.shape or k_s_3d.shape != v_s_3d.shape:
        return False
    if int(k_i8_4d.shape[3]) != 512 or k_s_3d.shape != k_i8_4d.shape[:3]:
        return False
    if k_s_3d.dtype not in (mx.float16, mx.bfloat16, mx.float32) or v_s_3d.dtype not in (
        mx.float16,
        mx.bfloat16,
        mx.float32,
    ):
        return False
    h_kv = int(k_i8_4d.shape[2])
    h_q = int(q.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if int(survivors.shape[0]) not in (1, h_kv, h_q) or int(survivors.shape[1]) <= 0:
        return False
    return True


def can_use_qsa_zero_copy_block_gather(
    q_4d_or_2d: mx.array,
    k_4d: mx.array,
    v_4d: mx.array,
    blocks: mx.array,
    *,
    ratio: int = 4,
) -> bool:
    """Strict runtime guard for direct QSA block-native 4D zero-copy FlashDecoding (`fs-yuek`)."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q_4d_or_2d.dtype != mx.bfloat16 or k_4d.dtype != mx.bfloat16 or v_4d.dtype != mx.bfloat16:
        return False
    if k_4d.ndim != 4 or v_4d.ndim != 4:
        return False
    head_dim = int(k_4d.shape[3])
    if head_dim != 256 or int(v_4d.shape[3]) != 256 or int(ratio) < 1 or int(ratio) > 16:
        return False
    h_kv = int(k_4d.shape[2])
    h_q = int(q_4d_or_2d.shape[1]) if q_4d_or_2d.ndim == 4 else int(q_4d_or_2d.shape[0])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    if blocks.size == 0:
        return False
    return True


def can_use_qsa_zero_copy_block_gather_batched(
    q_4d_or_3d: mx.array,
    k_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    v_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    blocks: mx.array,
    *,
    ratio: int = 4,
    group_size: int = 64,
) -> bool:
    """Runtime guard for batched (`B >= 1`) & quantized (`BF16`/`Q8 g64`/`Q4 g64`) 4D QSA gather (`fs-gsl7`)."""
    if zero_copy_gather_disabled():
        return False
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return False
    if q_4d_or_3d.dtype != mx.bfloat16 or int(ratio) < 1 or int(ratio) > 16:
        return False
    if q_4d_or_3d.ndim not in (3, 4) or int(q_4d_or_3d.shape[-1]) != 256:
        return False
    if blocks.size == 0:
        return False
    is_q_k = isinstance(k_bank, (tuple, list))
    is_q_v = isinstance(v_bank, (tuple, list))
    if is_q_k != is_q_v:
        return False
    if is_q_k:
        assert isinstance(k_bank, (tuple, list)) and isinstance(v_bank, (tuple, list))
        if len(k_bank) != 3 or len(v_bank) != 3 or int(group_size) != 64:
            return False
        kw, ks, kb = k_bank
        vw, vs, vb = v_bank
        if kw.ndim != 4 or vw.ndim != 4 or kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
            return False
        if int(kw.shape[3]) not in (32, 64) or kw.shape != vw.shape:
            return False
        if ks.shape != kb.shape or vs.shape != vb.shape or ks.shape != vs.shape or int(ks.shape[3]) != 4:
            return False
        if ks.dtype not in (mx.bfloat16, mx.float16) or vs.dtype not in (mx.bfloat16, mx.float16):
            return False
        h_kv = int(kw.shape[2])
    else:
        assert not isinstance(k_bank, (tuple, list)) and not isinstance(v_bank, (tuple, list))
        if k_bank.ndim != 4 or v_bank.ndim != 4:
            return False
        if k_bank.dtype != mx.bfloat16 or v_bank.dtype != mx.bfloat16:
            return False
        if int(k_bank.shape[3]) != 256 or int(v_bank.shape[3]) != 256:
            return False
        h_kv = int(k_bank.shape[2])
    h_q = int(q_4d_or_3d.shape[1])
    if h_kv <= 0 or h_q % h_kv != 0:
        return False
    return True


@lru_cache(maxsize=16)
def _build_splitk_reduce_kernel(head_dim: int, num_splits: int):
    """Single-launch Metal Split-K reduction replacing 8 MLX ops/layer (`[H_q, D]` bf16)."""
    assert head_dim in (128, 256, 512)
    elems = head_dim // 32
    source = f"""
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    const uint lane = thread_index_in_simdgroup;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint d0 = lane * ELEMS;

    const size_t base_ml = size_t(q_h) * NUM_SPLITS;
    float m_all = -1e30f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        if (l_part[base_ml + s] > 0.0f) {{
            m_all = metal::max(m_all, m_part[base_ml + s]);
        }}
    }}

    float w_s[NUM_SPLITS];
    float l_tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        float ls = l_part[base_ml + s];
        float ws = (ls > 0.0f) ? metal::exp(m_part[base_ml + s] - m_all) : 0.0f;
        w_s[s] = ws;
        l_tot += ls * ws;
    }}
    float inv_l = (l_tot > 1e-12f) ? (1.0f / l_tot) : 0.0f;

    float acc[ELEMS];
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        float ws = w_s[s];
        if (ws == 0.0f) continue;
        const size_t ob = (base_ml + s) * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            acc[i] = metal::fma(o_part[ob + i], ws, acc[i]);
        }}
    }}

    const size_t out_b = size_t(q_h) * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) {{
        out[out_b + i] = bfloat(acc[i] * inv_l);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_splitk_reduce_d{head_dim}_sp{num_splits}",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out"],
        source=source,
    )


def splitk_reduce_metal(
    o_part: mx.array, m_part: mx.array, l_part: mx.array, *, head_dim: int, num_splits: int
) -> mx.array:
    h_q = int(o_part.shape[0])
    kern = _build_splitk_reduce_kernel(head_dim, num_splits)
    (out,) = kern(
        inputs=[o_part, m_part, l_part],
        output_shapes=[(h_q, head_dim)],
        output_dtypes=[mx.bfloat16],
        grid=(32, h_q, 1),
        threadgroup=(32, 1, 1),
    )
    return out


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_kernel(
    head_dim: int,
    gqa_ratio: int,
    layout: Literal["th", "ht"],
    num_splits: int = 4,
):
    """Unified zero-copy 4D Split-K BF16 FlashDecoding Metal kernel (`TH` & `HT`, `D in {128, 256}`)."""
    assert head_dim in (128, 256)
    assert layout in ("th", "ht")
    elems = head_dim // 32
    scale = 1.0 / math.sqrt(float(head_dim))
    if layout == "th":
        addr_code = f"""
        const size_t L_CAP = size_t(K_shape[1]);
        const size_t H_KV = size_t(K_shape[2]);
        const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * {head_dim}u;
        """
        tok_addr = f"slot_base + (size_t(tok_i) * H_KV + size_t(kv_h)) * {head_dim}u + d0"
    else:
        addr_code = f"""
        const size_t H_KV = size_t(K_shape[1]);
        const size_t L_CAP = size_t(K_shape[2]);
        const size_t slot_h_base = (size_t(slot_id) * H_KV + size_t(kv_h)) * L_CAP * {head_dim}u;
        """
        tok_addr = f"slot_h_base + size_t(tok_i) * {head_dim}u + d0"

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * ELEMS;
{addr_code}

    float q_reg[ELEMS];
    const uint q_base = q_h * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[ELEMS];
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) o_reg[i] = 0.0f;

    const uint surv_base = surv_h * top_k;
    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        const size_t tok_base = {tok_addr};

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * HEAD_DIM];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) {{
        sh_o[sg * HEAD_DIM + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * HEAD_DIM + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_{layout}_d{head_dim}_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors", "cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    *,
    layout: Literal["th", "ht"] = "th",
    slot_id: int = 0,
    slot_ids: mx.array | Sequence[int] | None = None,
    num_splits: int = 4,
    scale: float | None = None,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Zero-copy 4D Split-K BF16 FlashDecoding (`[H_q, D]` or batched `[B, H_q, D]`, `D in {128, 256, 512}`)."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    if q_bf16.ndim == 3 or slot_ids is not None or k_prefix_bf16 is not None:
        q3 = q_bf16[None, ...] if q_bf16.ndim == 2 else q_bf16
        s3 = survivors_i32[None, ...] if survivors_i32.ndim == 2 else survivors_i32
        eff_slots = (
            [_reject_bool_scalar(slot_id, name="slot_id")]
            if (slot_ids is None and q_bf16.ndim == 2)
            else slot_ids
        )
        out = sparse_gather_sdpa_4d_batched_metal(
            q3,
            k_4d_bf16,
            v_4d_bf16,
            s3,
            layout=layout,
            slot_ids=eff_slots,
            num_splits=num_splits,
            scale=scale,
            k_prefix_bf16=k_prefix_bf16,
            v_prefix_bf16=v_prefix_bf16,
        )
        return out[0] if q_bf16.ndim == 2 else out
    sid = _validate_slot(slot_id, int(k_4d_bf16.shape[0]), name="slot_id")
    h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    if head_dim == 512:
        eff_scale = (1.0 / math.sqrt(512.0)) if scale is None else float(scale)
        return sparse_gather_sdpa_4d_d512_bf16_metal(
            q_bf16,
            k_4d_bf16,
            v_4d_bf16,
            survivors_i32,
            layout=layout,
            slot_id=sid,
            scale=eff_scale,
            num_splits=num_splits,
        )
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_kernel(head_dim, gqa, layout, num_splits)
    cfg = mx.array([sid], dtype=mx.uint32)
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_bf16),
            k_4d_bf16,
            v_4d_bf16,
            mx.contiguous(survivors_i32.astype(mx.int32)),
            cfg,
        ],
        output_shapes=[(h_q, num_splits, head_dim), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=head_dim, num_splits=num_splits)


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_quant_ht_kernel(
    gqa_ratio: int,
    bits: Literal[8, 4],
    num_splits: int = 4,
):
    """Zero-copy 4D Split-K quantized `layout='ht'` FlashDecoding (`[B, H_kv, L_cap, pack_d]`, `D=256, g=64`; `fs-i7h3`)."""
    assert bits in (8, 4)
    scale = 1.0 / math.sqrt(256.0)
    if bits == 8:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 64u + lane * 2u;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_k_dot = """
        const size_t w_off = w_base_h + size_t(tok_i) * 64u;
        const size_t s_off = s_base_h + size_t(tok_i) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint w0 = Kw[w_off + 0u];
        const uint w1 = Kw[w_off + 1u];
        float psum = 0.0f;
        psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[4], metal::fma(float( w1        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[5], metal::fma(float((w1 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[6], metal::fma(float((w1 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[7], metal::fma(float((w1 >> 24) & 0xFFu), ks, kb), psum);
        """
        acc_v = """
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw0 = Vw[w_off + 0u];
        const uint vw1 = Vw[w_off + 1u];
        o_reg[0] = metal::fma(o_reg[0], alpha, p * metal::fma(float( vw0        & 0xFFu), vs, vb));
        o_reg[1] = metal::fma(o_reg[1], alpha, p * metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb));
        o_reg[2] = metal::fma(o_reg[2], alpha, p * metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb));
        o_reg[3] = metal::fma(o_reg[3], alpha, p * metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb));
        o_reg[4] = metal::fma(o_reg[4], alpha, p * metal::fma(float( vw1        & 0xFFu), vs, vb));
        o_reg[5] = metal::fma(o_reg[5], alpha, p * metal::fma(float((vw1 >>  8) & 0xFFu), vs, vb));
        o_reg[6] = metal::fma(o_reg[6], alpha, p * metal::fma(float((vw1 >> 16) & 0xFFu), vs, vb));
        o_reg[7] = metal::fma(o_reg[7], alpha, p * metal::fma(float((vw1 >> 24) & 0xFFu), vs, vb));
        """
    else:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 32u + lane;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_k_dot = """
        const size_t w_off = w_base_h + size_t(tok_i) * 32u;
        const size_t s_off = s_base_h + size_t(tok_i) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint kw = Kw[w_off];
        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float kf = metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb);
            psum = metal::fma(q_reg[i], kf, psum);
        }
        """
        acc_v = """
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw = Vw[w_off];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float vf = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
            o_reg[i] = metal::fma(o_reg[i], alpha, p * vf);
        }
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 8u;
    {stride_decls}

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    const uint surv_base = surv_h * top_k;
    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        {load_k_dot}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        {acc_v}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_ht_q{bits}_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "survivors", "cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_quant_ht_metal(
    q_bf16: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    survivors_i32: mx.array,
    *,
    bits: Literal[8, 4],
    slot_id: int = 0,
    num_splits: int = 4,
) -> mx.array:
    """Zero-copy 4D Split-K quantized (`Q8`/`Q4` g64) `layout='ht'` FlashDecoding -> `[H_q, 256]` bf16 (`fs-i7h3`)."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_q[0].shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_quant_ht_kernel(gqa, bits, num_splits)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_bf16),
            k_q[0],
            k_q[1],
            k_q[2],
            v_q[0],
            v_q[1],
            v_q[2],
            mx.contiguous(survivors_i32.astype(mx.int32)),
            cfg,
        ],
        output_shapes=[(h_q, num_splits, 256), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=256, num_splits=num_splits)


@lru_cache(maxsize=16)
def _build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(
    gqa_ratio: int, ratio: int = 4, num_splits: int = 8
):
    """Direct block-native 4D zero-copy QSA FlashDecoding (`[B_slots, L_cap, H_kv, 256]`).

    Consumes `selection.blocks` `[N_b]` + `tail_cfg = [tail_start, key_len, slot_id, pad_offset]`
    directly — skipping all 7 `QSASelection.indices()` launches and eliminating the 41.9 MB/tok
    temporary gather copy in `fast-qwen4/qsa.py:_sparse`.
    """
    scale = 1.0 / math.sqrt(256.0)
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;

    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const uint n_blocks = blocks_shape[0];
    const uint t_start = uint(tail_cfg[0]);
    const uint t_end   = uint(tail_cfg[1]);
    const uint slot_id = uint(tail_cfg[2]);
    const uint pad_off = uint(tail_cfg[3]);
    const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * 256u;
    const uint d0 = lane * 8u;

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (n_blocks + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * chunk;
    const uint b_end = min(b_start + chunk, n_blocks);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint bi = b_start + sg; bi < b_end; bi += 8u) {{
        const int blk_id = blocks[bi];
        if (blk_id < 0) continue;
        const uint tok0 = pad_off + uint(blk_id) * RATIO;
        #pragma unroll
        for (uint r = 0u; r < RATIO; ++r) {{
            const size_t tok_base = slot_base + (size_t(tok0 + r) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }}
            float score = simd_sum(psum) * SCALE;

            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }}
        }}
    }}

    if (split_id == 0u && sg == 0u) {{
        for (uint tok = t_start; tok < t_end; ++tok) {{
            const size_t tok_base = slot_base + (size_t(tok) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }}
            float score = simd_sum(psum) * SCALE;

            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }}
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_th_qsa_blk_gqa{gqa_ratio}_r{ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "blocks", "tail_cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_th_qsa_blocks_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    blocks_1d_i32: mx.array,
    *,
    tail_start: int,
    key_len: int,
    ratio: int = 4,
    slot_id: int = 0,
    pad_offset: int = 0,
    num_splits: int = 8,
) -> mx.array:
    """Direct block-native 4D zero-copy FlashDecoding (`[H_q, 256]` bf16) for `fast-qwen4` QSA."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(gqa, int(ratio), int(num_splits))
    tail_cfg = mx.array(
        [int(tail_start), int(key_len), int(slot_id), int(pad_offset)], dtype=mx.uint32
    )
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(q_bf16),
            k_4d_bf16,
            v_4d_bf16,
            mx.contiguous(blocks_1d_i32.astype(mx.int32)),
            tail_cfg,
        ],
        output_shapes=[(h_q, num_splits, 256), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=256, num_splits=num_splits)


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel(
    gqa_ratio: int,
    ratio: int = 4,
    num_splits: int = 8,
    bits: Literal[16, 8, 4] = 16,
    has_bf16_window: bool = False,
):
    """Unified batched (`B_active >= 1`) 4D zero-copy QSA FlashDecoding (`BF16`, `Q8 g64`, `Q4 g64`; `fs-gsl7`, `fs-8pru`).

    Dispatches `grid.z = B_active * H_q` with per-slot `slot_ids`, `pad_offs`, `tail_starts`, and
    `key_lens`, unpacking MLX affine `Q8`/`Q4` (`group_size=64`) directly inside SIMD registers
    (8 elems/lane -> exact single `g=64` group, zero cross-group branches, zero gather copy).
    When `has_bf16_window=True` (for `bits in (4, 8)`), sink `[pad_off, pad_off + sink_lens[b])`
    and hot `[hot_starts[b], hot_ends[b])` tokens are loaded inline from rotated BF16 windows with
    SIMD-uniform branching and zero full-bank dequantization.
    """
    assert bits in (16, 8, 4)
    use_win = bool(has_bf16_window and bits in (4, 8))
    scale = 1.0 / math.sqrt(256.0)

    if bits == 16:
        in_names = ["Q", "K", "V", "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens"]
        stride_decls = """
    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV  = size_t(K_shape[2]);
    const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * 256u;
        """
        load_k_and_dot = """
            const size_t tok_base = slot_base + (size_t(tok_pos) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }
        """
        acc_v = """
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }
        """
    elif bits == 8:
        in_names = [
            "Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb",
            "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens",
        ]
        stride_decls = """
    const size_t L_CAP = size_t(Kw_shape[1]);
    const size_t H_KV  = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t w_slot_base = size_t(slot_id) * L_CAP * H_KV * 64u;
    const size_t s_slot_base = size_t(slot_id) * L_CAP * H_KV * 4u;
        """
        q_load_k = """
            const size_t t_idx = size_t(tok_pos) * H_KV + kv_h;
            w_base = w_slot_base + t_idx * 64u + lane * 2u;
            s_idx  = s_slot_base + t_idx * 4u + grp;
            const float ks = float(Ks[s_idx]);
            const float kb = float(Kb[s_idx]);
            const uint w0 = Kw[w_base + 0u];
            const uint w1 = Kw[w_base + 1u];
            psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[4], metal::fma(float( w1        & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[5], metal::fma(float((w1 >>  8) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[6], metal::fma(float((w1 >> 16) & 0xFFu), ks, kb), psum);
            psum = metal::fma(q_reg[7], metal::fma(float((w1 >> 24) & 0xFFu), ks, kb), psum);
        """
        q_acc_v = """
            const float vs = float(Vs[s_idx]);
            const float vb = float(Vb[s_idx]);
            const uint vw0 = Vw[w_base + 0u];
            const uint vw1 = Vw[w_base + 1u];
            o_reg[0] = metal::fma(o_reg[0], alpha, p * metal::fma(float( vw0        & 0xFFu), vs, vb));
            o_reg[1] = metal::fma(o_reg[1], alpha, p * metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb));
            o_reg[2] = metal::fma(o_reg[2], alpha, p * metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb));
            o_reg[3] = metal::fma(o_reg[3], alpha, p * metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb));
            o_reg[4] = metal::fma(o_reg[4], alpha, p * metal::fma(float( vw1        & 0xFFu), vs, vb));
            o_reg[5] = metal::fma(o_reg[5], alpha, p * metal::fma(float((vw1 >>  8) & 0xFFu), vs, vb));
            o_reg[6] = metal::fma(o_reg[6], alpha, p * metal::fma(float((vw1 >> 16) & 0xFFu), vs, vb));
            o_reg[7] = metal::fma(o_reg[7], alpha, p * metal::fma(float((vw1 >> 24) & 0xFFu), vs, vb));
        """
        if not use_win:
            load_k_and_dot = "float psum = 0.0f; size_t w_base = 0u; size_t s_idx = 0u;" + q_load_k
            acc_v = q_acc_v
    else:
        in_names = [
            "Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb",
            "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens",
        ]
        stride_decls = """
    const size_t L_CAP = size_t(Kw_shape[1]);
    const size_t H_KV  = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t w_slot_base = size_t(slot_id) * L_CAP * H_KV * 32u;
    const size_t s_slot_base = size_t(slot_id) * L_CAP * H_KV * 4u;
        """
        q_load_k = """
            const size_t t_idx = size_t(tok_pos) * H_KV + kv_h;
            w_idx = w_slot_base + t_idx * 32u + lane;
            s_idx = s_slot_base + t_idx * 4u + grp;
            const float ks = float(Ks[s_idx]);
            const float kb = float(Kb[s_idx]);
            const uint kw = Kw[w_idx];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                float kf = metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb);
                psum = metal::fma(q_reg[i], kf, psum);
            }
        """
        q_acc_v = """
            const float vs = float(Vs[s_idx]);
            const float vb = float(Vb[s_idx]);
            const uint vw = Vw[w_idx];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                float vf = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
                o_reg[i] = metal::fma(o_reg[i], alpha, p * vf);
            }
        """
        if not use_win:
            load_k_and_dot = "float psum = 0.0f; size_t w_idx = 0u; size_t s_idx = 0u;" + q_load_k
            acc_v = q_acc_v

    win_decls = ""
    skip_tok = ""
    if use_win:
        # Stage 1 (`has_bf16_window=True`) keeps ZERO BF16 buffer bindings or BF16 registers in the
        # 2048-token Q4 loop (zero register spill / full occupancy!). It simply skips the <=40
        # Sink+Hot positions, which Stage 2 (`_build_splitk_reduce_qsa_bf16_win_kernel`) evaluates
        # in exact BF16 and fuses inline with Split-K reduction in the same 2-launch schedule!
        in_names = in_names + ["sink_lens", "hot_starts", "hot_ends"]
        win_decls = """
    const uint sink_end_tok  = pad_off + uint(sink_lens[b_idx]);
    const uint hot_start_tok = uint(hot_starts[b_idx]);
    const uint hot_end_tok   = uint(hot_ends[b_idx]);
    const bool has_hot_rng   = (hot_end_tok > hot_start_tok);
        """
        skip_tok = "if ((tok_pos < sink_end_tok) || (has_hot_rng && (tok_pos >= hot_start_tok) && (tok_pos < hot_end_tok))) continue;"
        skip_blk = "if ((tok0 + RATIO <= sink_end_tok) || (has_hot_rng && (tok0 >= hot_start_tok) && (tok0 + RATIO <= hot_end_tok))) continue;"
        idx_decl = "size_t w_base = 0u; size_t s_idx = 0u;" if bits == 8 else "size_t w_idx = 0u; size_t s_idx = 0u;"
        load_k_and_dot = f"float psum = 0.0f; {idx_decl}\n{q_load_k}"
        acc_v = q_acc_v
    else:
        skip_blk = ""

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint b_idx = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;

    const uint slot_id = uint(slot_ids[b_idx]);
    const uint pad_off = uint(pad_offs[b_idx]);
    const uint t_start = uint(tail_starts[b_idx]);
    const uint t_end   = uint(key_lens[b_idx]);
    const uint n_blocks = uint(blocks_shape[1]);
    const size_t blk_row = size_t(b_idx) * n_blocks;
    const uint d0 = lane * 8u;
    {stride_decls}
    {win_decls}

    float q_reg[8];
    const size_t q_base = size_t(bh) * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (n_blocks + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * chunk;
    const uint b_end = min(b_start + chunk, n_blocks);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint bi = b_start + sg; bi < b_end; bi += 8u) {{
        const int blk_id = blocks[blk_row + bi];
        if (blk_id < 0) continue;
        const uint tok0 = pad_off + uint(blk_id) * RATIO;
        {skip_blk}
        #pragma unroll
        for (uint r = 0u; r < RATIO; ++r) {{
            const uint tok_pos = tok0 + r;
            {skip_tok}
            {load_k_and_dot}
            float score = simd_sum(psum) * SCALE;
            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;
            {acc_v}
        }}
    }}

    if (split_id == 0u && sg == 0u) {{
        for (uint tok_pos = t_start; tok_pos < t_end; ++tok_pos) {{
            {skip_tok}
            {load_k_and_dot}
            float score = simd_sum(psum) * SCALE;
            float m_new = metal::max(m_val, score);
            float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;
            {acc_v}
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const uint out_slot = bh * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const size_t o_base = size_t(out_slot) * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    win_tag = "_win" if use_win else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sparse_gather_4d_th_qsa_batched_b{bits}_gqa{gqa_ratio}_r{ratio}_sp{num_splits}{win_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


@lru_cache(maxsize=64)
def _build_splitk_reduce_qsa_bf16_win_kernel(
    gqa_ratio: int,
    ratio: int = 4,
    num_splits: int = 8,
    return_lse: bool = False,
):
    """Fused Stage-2 Split-K reducer + exact BF16 Sink8+Hot32 window attention (`simd_ballot`, 0 extra launches)."""
    scale = 1.0 / math.sqrt(256.0)
    out_names = ["out", "lse_out"] if return_lse else ["out"]
    lse_store = (
        """
    if (lane == 0u) {
        lse_out[bh] = (l_all > 0.0f) ? ((m_all + metal::log(l_all)) * 1.4426950408889634f) : -1e38f;
    }
        """
        if return_lse
        else ""
    )
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint bh   = threadgroup_position_in_grid.z;
    const uint H_Q  = uint(Q_shape[1]);
    const uint b_idx = bh / H_Q;
    const uint q_h   = bh % H_Q;
    const uint kv_h  = q_h / GQA;
    const uint d0    = lane * 8u;

    const uint slot_id       = uint(slot_ids[b_idx]);
    const uint pad_off       = uint(pad_offs[b_idx]);
    const uint t_start       = uint(tail_starts[b_idx]);
    const uint t_end         = uint(key_lens[b_idx]);
    const uint sink_end_tok  = pad_off + uint(sink_lens[b_idx]);
    const uint hot_start_tok = uint(hot_starts[b_idx]);
    const uint hot_end_tok   = uint(hot_ends[b_idx]);
    const bool has_hot_rng   = (hot_end_tok > hot_start_tok);

    const uint n_blocks   = uint(blocks_shape[1]);
    const size_t blk_row  = size_t(b_idx) * n_blocks;
    const size_t H_KV     = size_t(KSink_shape[2]);
    const uint N_SINKS_CAP = uint(KSink_shape[1]);
    const uint N_HOT_CAP   = uint(KHot_shape[1]);
    const uint hot_mask    = N_HOT_CAP - 1u;
    const bool hot_pow2    = (N_HOT_CAP > 0u) && ((N_HOT_CAP & hot_mask) == 0u);
    const size_t sink_slot_base = size_t(slot_id) * size_t(N_SINKS_CAP) * H_KV * 256u + size_t(kv_h) * 256u + d0;
    const size_t hot_slot_base  = size_t(slot_id) * size_t(N_HOT_CAP)   * H_KV * 256u + size_t(kv_h) * 256u + d0;

    float q_reg[8];
    const size_t q_base = size_t(bh) * 256u + d0;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    float m_win = -1e30f;
    float l_win = 0.0f;
    float o_win[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    // 4-SIMD interleaved scan via simd_ballot: consecutive hot/sink blocks spread evenly across all 4 SGs!
    for (uint base = 0u; base < n_blocks; base += 128u) {{
        const uint bi = base + lane * 4u + sg;
        const int blk_id = (bi < n_blocks) ? blocks[blk_row + bi] : -1;
        const uint tok0 = (blk_id >= 0) ? (pad_off + uint(blk_id) * RATIO) : 0u;
        const bool hit = (blk_id >= 0) && (
            (tok0 < sink_end_tok)
            || (has_hot_rng && ((tok0 + RATIO) > hot_start_tok) && (tok0 < hot_end_tok))
        );
        uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
        while (mask != 0u) {{
            const uint src_lane = metal::ctz(mask);
            mask &= (mask - 1u);
            const uint hit_tok0 = simd_broadcast(tok0, ushort(src_lane));
            for (uint r = 0u; r < RATIO; ++r) {{
                const uint tok_pos = hit_tok0 + r;
                const bool is_sink = (tok_pos < sink_end_tok);
                const bool is_hot  = (!is_sink) && has_hot_rng && (tok_pos >= hot_start_tok) && (tok_pos < hot_end_tok);
                if (!is_sink && !is_hot) continue;
                float psum = 0.0f;
                if (is_sink) {{
                    const size_t bf_base = sink_slot_base + size_t(tok_pos - pad_off) * H_KV * 256u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KSink[bf_base + i]), psum);
                    const float score = simd_sum(psum) * SCALE;
                    const float m_new = metal::max(m_win, score);
                    const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                    const float p = metal::exp(score - m_new);
                    l_win = metal::fma(l_win, alpha, p);
                    m_win = m_new;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VSink[bf_base + i]));
                }} else {{
                    const uint h_col = hot_pow2 ? (tok_pos & hot_mask) : (tok_pos % N_HOT_CAP);
                    const size_t bf_base = hot_slot_base + size_t(h_col) * H_KV * 256u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KHot[bf_base + i]), psum);
                    const float score = simd_sum(psum) * SCALE;
                    const float m_new = metal::max(m_win, score);
                    const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                    const float p = metal::exp(score - m_new);
                    l_win = metal::fma(l_win, alpha, p);
                    m_win = m_new;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VHot[bf_base + i]));
                }}
            }}
        }}
    }}

    // Handle causal tail [t_start, t_end) tokens in sg == 0
    if (sg == 0u) {{
        for (uint tok_pos = t_start; tok_pos < t_end; ++tok_pos) {{
            const bool is_sink = (tok_pos < sink_end_tok) && (tok_pos >= pad_off);
            const bool is_hot  = (!is_sink) && has_hot_rng && (tok_pos >= hot_start_tok) && (tok_pos < hot_end_tok);
            if (!is_sink && !is_hot) continue;
            float psum = 0.0f;
            if (is_sink) {{
                const size_t bf_base = sink_slot_base + size_t(tok_pos - pad_off) * H_KV * 256u;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KSink[bf_base + i]), psum);
                const float score = simd_sum(psum) * SCALE;
                const float m_new = metal::max(m_win, score);
                const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                const float p = metal::exp(score - m_new);
                l_win = metal::fma(l_win, alpha, p);
                m_win = m_new;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VSink[bf_base + i]));
            }} else {{
                const uint h_col = hot_pow2 ? (tok_pos & hot_mask) : (tok_pos % N_HOT_CAP);
                const size_t bf_base = hot_slot_base + size_t(h_col) * H_KV * 256u;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) psum = metal::fma(q_reg[i], float(KHot[bf_base + i]), psum);
                const float score = simd_sum(psum) * SCALE;
                const float m_new = metal::max(m_win, score);
                const float alpha = (l_win > 0.0f) ? metal::exp(m_win - m_new) : 0.0f;
                const float p = metal::exp(score - m_new);
                l_win = metal::fma(l_win, alpha, p);
                m_win = m_new;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) o_win[i] = metal::fma(o_win[i], alpha, p * float(VHot[bf_base + i]));
            }}
        }}
    }}

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 256];
    if (lane == 0u) {{
        sh_m[sg] = m_win;
        sh_l[sg] = l_win;
    }}
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) sh_o[sg * 256u + d0 + i] = o_win[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        const uint s_base = bh * NUM_SPLITS;
        float m_all = -1e30f;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {{
            if (sh_l[g] > 0.0f) m_all = metal::max(m_all, sh_m[g]);
        }}
        #pragma unroll
        for (uint s = 0u; s < NUM_SPLITS; ++s) {{
            if (l_part[s_base + s] > 0.0f) m_all = metal::max(m_all, m_part[s_base + s]);
        }}
        float l_all = 0.0f;
        float w_g[4];
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {{
            float wg = (sh_l[g] > 0.0f) ? metal::exp(sh_m[g] - m_all) : 0.0f;
            w_g[g] = wg;
            l_all += sh_l[g] * wg;
        }}
        float w_sp[NUM_SPLITS];
        #pragma unroll
        for (uint s = 0u; s < NUM_SPLITS; ++s) {{
            float l_s = l_part[s_base + s];
            float w_s = (l_s > 0.0f) ? metal::exp(m_part[s_base + s] - m_all) : 0.0f;
            w_sp[s] = w_s;
            l_all += l_s * w_s;
        }}
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const size_t out_base = size_t(bh) * 256u + d0;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {{
                acc = metal::fma(sh_o[g * 256u + d0 + i], w_g[g], acc);
            }}
            #pragma unroll
            for (uint s = 0u; s < NUM_SPLITS; ++s) {{
                acc = metal::fma(o_part[size_t(s_base + s) * 256u + d0 + i], w_sp[s], acc);
            }}
            out[out_base + i] = bfloat16_t(acc * inv_l);
        }}
        {lse_store}
    }}
    """
    lse_tag = "_lse" if return_lse else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_splitk_reduce_qsa_win_gqa{gqa_ratio}_r{ratio}_sp{num_splits}{lse_tag}",
        input_names=[
            "o_part", "m_part", "l_part",
            "Q", "KSink", "VSink", "KHot", "VHot",
            "blocks", "slot_ids", "pad_offs", "tail_starts", "key_lens",
            "sink_lens", "hot_starts", "hot_ends",
        ],
        output_names=out_names,
        source=source,
    )


def sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
    q_b_hq_256: mx.array,
    k_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    v_bank: mx.array | tuple[mx.array, mx.array, mx.array],
    blocks_b_nb: mx.array,
    slot_ids: mx.array,
    pad_offs: mx.array,
    tail_starts: mx.array,
    key_lens: mx.array,
    *,
    bits: Literal[16, 8, 4] | None = None,
    ratio: int = 4,
    num_splits: int = 8,
    use_quarot: bool = False,
    k_sink_bf16: mx.array | None = None,
    v_sink_bf16: mx.array | None = None,
    k_hot_bf16: mx.array | None = None,
    v_hot_bf16: mx.array | None = None,
    sink_lens: mx.array | None = None,
    hot_starts: mx.array | None = None,
    hot_ends: mx.array | None = None,
    return_lse: bool = False,
    q_already_rotated: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    """Batched (`B_active >= 1`) & quantized (`BF16`/`Q8 g64`/`Q4-QuaRot g64`) 4D zero-copy QSA gather (`fs-gsl7`, `fs-8pru`)."""
    b_act, h_q = int(q_b_hq_256.shape[0]), int(q_b_hq_256.shape[1])
    is_quant = isinstance(k_bank, (tuple, list))
    if bits is None:
        if not is_quant:
            eff_bits: Literal[16, 8, 4] = 16
        else:
            assert isinstance(k_bank, (tuple, list))
            eff_bits = 4 if int(k_bank[0].shape[3]) == 32 else 8
    else:
        eff_bits = bits

    use_win = bool(
        is_quant
        and eff_bits in (4, 8)
        and (
            (k_sink_bf16 is not None and v_sink_bf16 is not None and sink_lens is not None)
            or (k_hot_bf16 is not None and v_hot_bf16 is not None and hot_starts is not None and hot_ends is not None)
        )
    )

    if use_quarot and not q_already_rotated:
        from .kv_quant import get_hadamard_bank  # noqa: PLC0415

        q_in = get_hadamard_bank(256).transform(q_b_hq_256, inverse=False)
    else:
        q_in = q_b_hq_256
    q_c = mx.contiguous(q_in)
    h_kv = int(k_bank[0].shape[2]) if is_quant else int(k_bank.shape[2])  # type: ignore[index,union-attr]
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel(
        gqa,
        ratio=int(ratio),
        num_splits=int(num_splits),
        bits=eff_bits,
        has_bf16_window=use_win,
    )
    blks_i32 = mx.contiguous(blocks_b_nb.astype(mx.int32))
    s_u32 = slot_ids.astype(mx.uint32)
    p_u32 = pad_offs.astype(mx.uint32)
    ts_u32 = tail_starts.astype(mx.uint32)
    kl_u32 = key_lens.astype(mx.uint32)
    if eff_bits == 16:
        assert not is_quant and not isinstance(v_bank, (tuple, list))
        inputs = [q_c, k_bank, v_bank, blks_i32, s_u32, p_u32, ts_u32, kl_u32]
    else:
        assert is_quant and isinstance(k_bank, (tuple, list)) and isinstance(v_bank, (tuple, list))
        inputs = [
            q_c,
            k_bank[0], k_bank[1], k_bank[2],
            v_bank[0], v_bank[1], v_bank[2],
            blks_i32, s_u32, p_u32, ts_u32, kl_u32,
        ]
        if use_win:
            has_sk = k_sink_bf16 is not None and v_sink_bf16 is not None and int(k_sink_bf16.shape[1]) > 0
            has_ht = k_hot_bf16 is not None and v_hot_bf16 is not None and int(k_hot_bf16.shape[1]) > 0
            dummy_w = None if (has_sk and has_ht) else mx.zeros((1, 1, h_kv, 256), dtype=q_c.dtype)
            need_zero_b = not (has_sk and sink_lens is not None and has_ht and hot_starts is not None and hot_ends is not None)
            zero_b = mx.zeros((b_act,), dtype=mx.uint32) if need_zero_b else None
            ks_w = k_sink_bf16 if has_sk else dummy_w
            vs_w = v_sink_bf16 if has_sk else dummy_w
            kh_w = k_hot_bf16 if has_ht else dummy_w
            vh_w = v_hot_bf16 if has_ht else dummy_w
            sl_u32 = (
                (sink_lens if sink_lens.dtype == mx.uint32 else sink_lens.astype(mx.uint32))
                if (has_sk and sink_lens is not None)
                else zero_b
            )
            hs_u32 = (
                (hot_starts if hot_starts.dtype == mx.uint32 else hot_starts.astype(mx.uint32))
                if (has_ht and hot_starts is not None)
                else zero_b
            )
            he_u32 = (
                (hot_ends if hot_ends.dtype == mx.uint32 else hot_ends.astype(mx.uint32))
                if (has_ht and hot_ends is not None)
                else zero_b
            )
            assert ks_w is not None and vs_w is not None and kh_w is not None and vh_w is not None
            assert sl_u32 is not None and hs_u32 is not None and he_u32 is not None
            # Stage 1 ONLY takes (sl_u32, hs_u32, he_u32) to skip window tokens with zero BF16 register spill!
            inputs.extend([sl_u32, hs_u32, he_u32])
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, 256), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, bh),
        threadgroup=(32, 8, 1),
    )
    if use_win:
        red_kern = _build_splitk_reduce_qsa_bf16_win_kernel(
            gqa,
            ratio=int(ratio),
            num_splits=int(num_splits),
            return_lse=return_lse,
        )
        red_out_shapes = [(bh, 256), (bh,)] if return_lse else [(bh, 256)]
        red_out_dtypes = [mx.bfloat16, mx.float32] if return_lse else [mx.bfloat16]  # guard: allow-fp32
        red_res = red_kern(
            inputs=[
                o_part, m_part, l_part,
                q_c, ks_w, vs_w, kh_w, vh_w,
                blks_i32, s_u32, p_u32, ts_u32, kl_u32,
                sl_u32, hs_u32, he_u32,
            ],
            output_shapes=red_out_shapes,
            output_dtypes=red_out_dtypes,
            grid=(32, 4, bh),
            threadgroup=(32, 4, 1),
        )
        out = red_res[0].reshape(b_act, h_q, 256)
        if return_lse:
            lse_log2 = red_res[1].reshape(b_act, h_q, 1, 1)
            return out, lse_log2
    else:
        out = splitk_reduce_metal(o_part, m_part, l_part, head_dim=256, num_splits=num_splits).reshape(b_act, h_q, 256)
        if return_lse:
            neg_big = mx.array(-1e30, dtype=mx.float32)  # guard: allow-fp32
            m_valid = mx.where(l_part > 0.0, m_part, neg_big)
            m_all = mx.max(m_valid, axis=-1, keepdims=True)
            w = mx.where(l_part > 0.0, mx.exp(m_part - m_all), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            l_all = mx.sum(l_part * w, axis=-1, keepdims=True)
            eps_f = mx.array(1e-38, dtype=mx.float32)  # guard: allow-fp32
            lse_log2 = mx.where(
                l_all > 0.0,
                (m_all + mx.log(mx.maximum(l_all, eps_f))) * 1.4426950408889634,
                mx.array(-1e38, dtype=mx.float32),  # guard: allow-fp32
            ).reshape(b_act, h_q, 1, 1)
            return out, lse_log2
    if use_quarot and not q_already_rotated:
        from .kv_quant import get_hadamard_bank  # noqa: PLC0415

        out = get_hadamard_bank(256).transform(out, inverse=True)
    return out


# ---------------------------------------------------------------------------
# 4. Unified Inline-Fused RoPE Header Builder (`32`-pair & `64`-pair)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _metal_rope_const_header(
    profile: RoPEProfile,
    *,
    pos_stride: int = 1,
    p_split: int | None = None,
    prefill_len: int = 2048,
) -> str:
    n_pairs = profile.n_pairs
    eff_split = profile.default_p_split(pos_stride) if p_split is None else int(p_split)
    inv_f64 = profile.inv_freq_f64()
    two_pi = 2.0 * math.pi
    scale_u64 = float(1 << 64)

    w_u64 = [int(round((inv_f64[p] / two_pi) * scale_u64)) & ((1 << 64) - 1) for p in range(n_pairs)]
    w_half_u64 = [
        int(round((0.5 * inv_f64[p] / two_pi) * scale_u64)) & ((1 << 64) - 1)
        for p in range(n_pairs)
    ]

    pos_pref = np.arange(prefill_len, dtype=np.float64)
    ang_pref = pos_pref[:, None] * inv_f64[None, :]
    mc = np.cos(ang_pref).mean(axis=0).astype(np.float32)
    ms = np.sin(ang_pref).mean(axis=0).astype(np.float32)

    lines = [
        f"constant constexpr float TWO_PI_OVER_2P32 = {two_pi / float(1 << 32):.12e}f;",
        f"constant ulong ROPE_W_U64[{n_pairs}] = {{",
    ]
    for i in range(0, n_pairs, 4):
        lines.append("    " + ", ".join(f"{w_u64[j]}ULL" for j in range(i, min(i + 4, n_pairs))) + ",")
    lines.append("};")

    lines.append(f"constant ulong ROPE_W_HALF_U64[{n_pairs}] = {{")
    for i in range(0, n_pairs, 4):
        lines.append("    " + ", ".join(f"{w_half_u64[j]}ULL" for j in range(i, min(i + 4, n_pairs))) + ",")
    lines.append("};")

    lines.append(f"constant float ROPE_INV_FREQ[{n_pairs}] = {{")
    for i in range(0, n_pairs, 4):
        lines.append("    " + ", ".join(f"{float(inv_f64[j]):.10e}f" for j in range(i, min(i + 4, n_pairs))) + ",")
    lines.append("};")

    lines.append(f"constant float2 ROPE_MEAN_CS_PREF[{n_pairs}] = {{")
    for i in range(0, n_pairs, 4):
        vals = ", ".join(
            f"float2({float(mc[j]):.10e}f, {float(ms[j]):.10e}f)"
            for j in range(i, min(i + 4, n_pairs))
        )
        lines.append(f"    {vals},")
    lines.append("};")

    if eff_split > 0:
        lines.append(f"constant float2 ROPE_HI_PHASE_LUT[{eff_split * 32}] = {{")
        for p in range(eff_split):
            row = []
            for lane in range(32):
                dl = (float(lane) - 15.5) * float(pos_stride)
                a = dl * inv_f64[p]
                row.append(f"float2({math.cos(a):.10e}f, {math.sin(a):.10e}f)")
            for i in range(0, 32, 4):
                lines.append("    " + ", ".join(row[i : i + 4]) + ",")
        lines.append("};")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 5. `fs-ka8h` + `fs-4ihr`: `Defl240-Q4-32B` (`D=256`) + `Hist11Exact` Kernels
# ---------------------------------------------------------------------------

def make_householder_basis(e0: np.ndarray) -> np.ndarray:
    """Deterministic `(D-1, D)` orthonormal basis strictly orthogonal to unit vector `e0`."""
    d = int(e0.shape[0])
    e0_64 = np.asarray(e0, dtype=np.float64)
    e0_64 = e0_64 / max(float(np.linalg.norm(e0_64)), 1e-12)
    target = np.zeros(d, dtype=np.float64)
    target[0] = -1.0 if e0_64[0] >= 0.0 else 1.0
    v = e0_64 - target
    vn2 = float(np.dot(v, v))
    if vn2 < 1e-24:
        return np.eye(d, dtype=np.float64)[1:].astype(np.float32)
    h_mat = np.eye(d, dtype=np.float64) - (2.0 / vn2) * np.outer(v, v)
    return h_mat[1:].astype(np.float32)


def make_orthogonal_projection(
    h_kv: int,
    head_dim: int,
    out_bits: int,
    *,
    seed: int = 20261206,
) -> np.ndarray:
    """Deterministic per-KV-head Haar orthonormal matrix `[H_kv, out_bits, D-1]` (float32)."""
    rng = np.random.default_rng(int(seed))
    sub_d = head_dim - 1
    mats = np.empty((h_kv, out_bits, sub_d), dtype=np.float32)
    for h in range(h_kv):
        g = rng.standard_normal((sub_d, sub_d), dtype=np.float64)
        q, r = np.linalg.qr(g)
        q *= np.sign(np.diag(r))[None, :]
        mats[h] = q[:out_bits].astype(np.float32)
    return mats


def calibrate_causal_defl240(
    k_pre_prefill: np.ndarray,
    k_res_prefill: np.ndarray,
    *,
    r_base: np.ndarray,
    q_prefill: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Causal prefill-only calibration for `Defl240-Q4-32B` (`D=256`, `32 B/key`).

    If `q_prefill` (`[H_q, L_q, 256]`) is supplied, uses Corollary 1.1's query-weighted optimal
    axis `e0*`; otherwise deflates along the dominant PC1 residual cone axis when `cal_n >= 2`
    (matching `calibrate_causal_defl496`), falling back to `mu_hat = mu / ||mu||` for degenerate
    `cal_n == 1` inputs.
    """
    h_kv, _, d = k_res_prefill.shape
    assert d == 256
    c_pre = k_pre_prefill.mean(axis=1).astype(np.float32)
    mus = k_res_prefill.mean(axis=1).astype(np.float32)
    mu_norms = np.linalg.norm(mus, axis=1, keepdims=True)
    e0s = np.where(mu_norms > 1e-8, mus / np.maximum(mu_norms, 1e-8), 0.0).astype(np.float32)
    for h in range(h_kv):
        if float(mu_norms[h, 0]) <= 1e-8:
            e0s[h, 0] = 1.0

    if q_prefill is not None:
        h_q = int(q_prefill.shape[0])
        gqa = max(1, h_q // h_kv)
        for h in range(h_kv):
            xc = (k_res_prefill[h] - mus[h][None, :]).astype(np.float32)
            qh = q_prefill[h * gqa : (h + 1) * gqa].reshape(-1, d)
            e0s[h] = solve_query_weighted_e0_star(qh, xc, mu_hint=e0s[h])
    elif int(k_res_prefill.shape[1]) >= 2:
        # Since c_pre already removes the NoPE mean, mus = mean(k_res) is ~0 in NoPE dims;
        # deflate along the dominant PC1 residual cone axis (matching calibrate_causal_defl496).
        cal_n = int(k_res_prefill.shape[1])
        for h in range(h_kv):
            xc = (k_res_prefill[h] - mus[h][None, :]).astype(np.float64)
            cov = (xc.T @ xc) / float(cal_n)
            evals, vecs = np.linalg.eigh(cov)
            if float(evals[-1]) > 1e-12:
                e0 = vecs[:, -1].astype(np.float32)
                if float(np.dot(e0, e0s[h])) < 0.0:
                    e0 = -e0
                e0s[h] = e0

    r_eff = np.empty((h_kv, 240, 256), dtype=np.float32)
    s_heads = np.empty((h_kv,), dtype=np.float32)
    proj_unbias = 255.0 / 240.0
    sqrt_m = math.sqrt(240.0)
    for h in range(h_kv):
        p_orth = make_householder_basis(e0s[h])
        r_eff[h] = (r_base[h] @ p_orth).astype(np.float32)
        xc = (k_res_prefill[h] - mus[h][None, :]).astype(np.float32)
        a_abs = np.abs(xc @ e0s[h])
        y = xc @ r_eff[h].T
        y_n2 = np.sum(y * y, axis=1)
        y_l1 = np.sum(np.abs(y), axis=1)
        w_ex = np.where(y_l1 > 1e-6, proj_unbias * sqrt_m * y_n2 / np.maximum(y_l1, 1e-8), 0.0)
        peak = max(float(np.max(a_abs)), float(np.max(w_ex)), 1e-3)
        s_heads[h] = np.float32(peak / 64.0)

    return {
        "c_pre": c_pre,
        "mus": mus,
        "e0s": e0s,
        "r_eff": r_eff,
        "s_heads": s_heads,
    }


def encode_keys_defl240_32b_np(
    k_res_post: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    r_eff: np.ndarray,
    s_heads: np.ndarray,
) -> np.ndarray:
    """Pack `[H_kv, T, 256]` post-RoPE residual keys into exact `32 B/key` (`[H_kv, T, 4]` uint64)."""
    h_kv, t_len, d = k_res_post.shape
    assert d == 256
    xc = (k_res_post - mus[:, None, :]).astype(np.float32)
    a_exact = np.einsum("htd,hd->ht", xc, e0s)
    y = np.einsum("htd,hmd->htm", xc, r_eff)
    y_norm2 = np.sum(y * y, axis=-1)
    y_l1 = np.sum(np.abs(y), axis=-1)
    proj_unbias = 255.0 / 240.0
    w_exact = np.where(
        (y_norm2 > 1e-12) & (y_l1 > 1e-6),
        proj_unbias * math.sqrt(240.0) * y_norm2 / np.maximum(y_l1, 1e-8),
        0.0,
    ).astype(np.float32)

    sh = s_heads[:, None]
    bits = ((y >= 0.0) & (y_norm2[:, :, None] > 1e-12)).astype(np.uint64)

    out = np.zeros((h_kv, t_len, 4), dtype=np.uint64)
    shifts64 = np.arange(64, dtype=np.uint64)[None, None, :]
    out[:, :, 0] = np.sum(bits[:, :, 0:64] << shifts64, axis=-1, dtype=np.uint64)
    out[:, :, 1] = np.sum(bits[:, :, 64:128] << shifts64, axis=-1, dtype=np.uint64)
    out[:, :, 2] = np.sum(bits[:, :, 128:192] << shifts64, axis=-1, dtype=np.uint64)
    shifts48 = np.arange(48, dtype=np.uint64)[None, None, :]
    k3_bits = np.sum(bits[:, :, 192:240] << shifts48, axis=-1, dtype=np.uint64)

    a_u8 = encode_fp8_e4m3(a_exact / sh).astype(np.uint64)
    w_u8 = encode_ufp8_e4m4(w_exact / sh).astype(np.uint64)
    out[:, :, 3] = k3_bits | (a_u8 << np.uint64(48)) | (w_u8 << np.uint64(56))
    return out


@lru_cache(maxsize=16)
def _build_encode_keys_defl240_gpu_kernel(profile: RoPEProfile = ROPE_QWEN35_D256):
    n_pairs = profile.n_pairs
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _metal_rope_const_header(profile, pos_stride=1, p_split=0)
        + f"""
constant constexpr float PROJ_UNBIAS_SQRT240 = {(255.0 / 240.0) * math.sqrt(240.0):.10f}f;

static inline uint encode_fp8_e4m3_defl240_metal(float xf) {{
    uint neg = (xf < 0.0f) ? 0x80u : 0u;
    float ax = metal::min(metal::abs(xf), 448.0f);
    uint code = 0u;
    if (ax < 0.015625f) {{
        int q_sub = clamp(int(metal::rint(ax * 512.0f)), 0, 8);
        code = uint(q_sub);
    }} else {{
        int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
        float pow2 = metal::exp2(float(exp_u));
        int mant = int(metal::rint((ax / pow2 - 1.0f) * 8.0f));
        if (mant >= 8) {{ mant = 0; exp_u += 1; }}
        if (exp_u > 8 || (exp_u == 8 && mant >= 7)) {{ exp_u = 8; mant = 6; }}
        code = (uint(exp_u + 7) << 3) | uint(mant);
    }}
    return (code == 0u) ? 0u : (neg | code);
}}

static inline uint encode_ufp8_e4m4_defl240_metal(float xf) {{
    if (xf < 1e-6f) return 0u;
    float ax = metal::clamp(xf, 0.0f, 496.0f);
    if (ax < 0.015625f) {{
        int q_sub = clamp(int(metal::rint(ax * 1024.0f)), 0, 16);
        return uint(q_sub);
    }}
    int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
    float pow2 = metal::exp2(float(exp_u));
    int mant = int(metal::rint((ax / pow2 - 1.0f) * 16.0f));
    if (mant >= 16) {{ mant = 0; exp_u += 1; }}
    if (exp_u > 8) {{ exp_u = 8; mant = 15; }}
    return (uint(exp_u + 7) << 4) | uint(mant);
}}
"""
    )
    source = f"""
    constexpr uint N_PAIRS = {n_pairs}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = threadgroup_position_in_grid.y;
    const uint kv_h = threadgroup_position_in_grid.z;
    const uint t_len = uint(K_shape[1]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float c_rot_sh[256];
    threadgroup float kc_sh[256];
    threadgroup uint s_sh[256];
    threadgroup float sg_a[8];
    threadgroup float sg_n2[8];
    threadgroup float sg_l1[8];

    const ulong pos_u = ulong(positions[t]);
    const uint h_base = kv_h * 256u;
    if (tid < N_PAIRS) {{
        int ph_i = int((pos_u * ROPE_W_U64[tid]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        float ca = c_pre[h_base + tid];
        float cb = c_pre[h_base + tid + N_PAIRS];
        c_rot_sh[tid]           = metal::fma(ca, c_p, -cb * s_p);
        c_rot_sh[tid + N_PAIRS] = metal::fma(cb, c_p,  ca * s_p);
    }} else if (tid >= 2u * N_PAIRS) {{
        c_rot_sh[tid] = c_pre[h_base + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kc = (float(K[(size_t(kv_h) * t_len + t) * 256u + tid]) - c_rot_sh[tid]) - mus[h_base + tid];
    kc_sh[tid] = kc;
    float p_a = simd_sum(kc * e0s[h_base + tid]);
    if (lane == 0u) sg_a[sg] = p_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = 0.0f;
    if (tid < 240u) {{
        const size_t r_base = (size_t(kv_h) * 240u + tid) * 256u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 256u; j += 4u) {{
            acc = metal::fma(float(r_eff_f16[r_base + j + 0u]), kc_sh[j + 0u], acc);
            acc = metal::fma(float(r_eff_f16[r_base + j + 1u]), kc_sh[j + 1u], acc);
            acc = metal::fma(float(r_eff_f16[r_base + j + 2u]), kc_sh[j + 2u], acc);
            acc = metal::fma(float(r_eff_f16[r_base + j + 3u]), kc_sh[j + 3u], acc);
        }}
        y = acc;
    }}
    float p_n2 = simd_sum(y * y);
    float p_l1 = simd_sum(metal::abs(y));
    if (lane == 0u) {{
        sg_n2[sg] = p_n2;
        sg_l1[sg] = p_l1;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3]
                  + sg_n2[4] + sg_n2[5] + sg_n2[6] + sg_n2[7];
    float y_l1    = sg_l1[0] + sg_l1[1] + sg_l1[2] + sg_l1[3]
                  + sg_l1[4] + sg_l1[5] + sg_l1[6] + sg_l1[7];
    bool valid = (y_norm2 > 1e-12f);
    s_sh[tid] = ((tid < 240u) && valid && (y >= 0.0f)) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {{
        float a_exact = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3]
                      + sg_a[4] + sg_a[5] + sg_a[6] + sg_a[7];
        float w_ex = (valid && y_l1 > 1e-6f)
            ? (PROJ_UNBIAS_SQRT240 * y_norm2 / metal::max(y_l1, 1e-8f))
            : 0.0f;
        float sh = s_heads[kv_h];
        ulong a_u8 = ulong(encode_fp8_e4m3_defl240_metal(a_exact / sh));
        ulong w_u8 = ulong(encode_ufp8_e4m4_defl240_metal(w_ex / sh));
        uint lo = 0u;
        uint hi = 0u;
        if (tid < 3u) {{
            uint base = tid * 64u;
            for (uint i = 0u; i < 32u; ++i) {{
                lo |= (s_sh[base + i] << i);
                hi |= (s_sh[base + 32u + i] << i);
            }}
        }} else {{
            for (uint i = 0u; i < 32u; ++i) lo |= (s_sh[192u + i] << i);
            for (uint i = 0u; i < 16u; ++i) hi |= (s_sh[224u + i] << i);
            hi |= (uint(a_u8) << 16) | (uint(w_u8) << 24);
        }}
        ulong word = ulong(lo) | (ulong(hi) << 32);
        out_u64[(size_t(kv_h) * t_len + t) * 4u + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_encode_keys_defl240_{profile.name}_gpu",
        input_names=["K", "positions", "c_pre", "mus", "e0s", "s_heads", "r_eff_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


def encode_keys_defl240_32b_gpu(
    k_post_h_t_256: mx.array,
    positions_u32: mx.array,
    c_pre_f32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    *,
    profile: RoPEProfile = ROPE_QWEN35_D256,
) -> mx.array:
    """Zero-CPU-sync Metal GPU packer for `[H_kv, T, 256]` post-RoPE keys -> `[H_kv, T, 4]` uint64."""
    k_c = mx.contiguous(k_post_h_t_256)
    h_kv = int(k_c.shape[0])
    t_len = int(k_c.shape[1])
    if t_len == 0:
        return mx.zeros((h_kv, 0, 4), dtype=mx.uint64)
    pos_c = mx.contiguous(positions_u32.astype(mx.uint32))
    (out_u64,) = _build_encode_keys_defl240_gpu_kernel(profile)(
        inputs=[k_c, pos_c, c_pre_f32, mus_f32, e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(h_kv, t_len, 4)],
        output_dtypes=[mx.uint64],
        grid=(256, t_len, h_kv),
        threadgroup=(256, 1, 1),
    )
    return out_u64


@lru_cache(maxsize=16)
def _build_q_prep_defl240_shift_kernel(gqa_ratio: int, profile: RoPEProfile, prefill_len: int = 2048):
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        f"constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(240.0):.10f}f;\n"
        + _metal_rope_const_header(profile, pos_stride=1, p_split=0, prefill_len=prefill_len)
    )
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint kv_h = q_h / GQA;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[256];
    threadgroup float rq_sh[256];
    threadgroup uint kidx_sh[256];

    float qv = float(Q[q_h * 256u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_val = float(c_pre[kv_h * 256u + tid]);
    float p_mu   = simd_sum(qv * float(mus[kv_h * 256u + tid]));
    float p_e0   = simd_sum(qv * float(e0s[kv_h * 256u + tid]));
    float p_nope = simd_sum((tid >= 64u) ? (qv * c_val) : 0.0f);

    threadgroup float sg_mu[8];
    threadgroup float sg_e0[8];
    threadgroup float sg_nope[8];
    threadgroup float sh_mean_car_rot;
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
        sg_nope[sg] = p_nope;
    }}

    if (tid < 32u) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + 32u];
        float ca = c_val;
        float cb = float(c_pre[kv_h * 256u + tid + 32u]);
        float ap = metal::fma(qa, ca,  qb * cb);
        float bp = metal::fma(qb, ca, -qa * cb);
        q_ab[q_h * 64u + tid * 2u + 0u] = ap;
        q_ab[q_h * 64u + tid * 2u + 1u] = bp;
        float2 mcs = ROPE_MEAN_CS_PREF[tid];
        float mc_tot = simd_sum(metal::fma(ap, mcs.x, bp * mcs.y));
        if (tid == 0u) sh_mean_car_rot = mc_tot;
    }}

    float rq_val = 0.0f;
    if (tid < 240u) {{
        auto r_row = r_eff_f16 + (size_t(kv_h) * 240u + tid) * 256u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 256u; j += 4u) {{
            acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
            acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
            acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
            acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
        }}
        rq_val = acc;
    }}
    rq_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[8];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = 0.0f, q_nope = 0.0f, q0 = 0.0f, qmax = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {{
        q_mu   += sg_mu[s];
        q_nope += sg_nope[s];
        q0     += sg_e0[s];
        qmax    = metal::max(qmax, sg_mx[s]);
    }}
    float sh = s_heads[kv_h];
    q0 *= sh;

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_M * sh;
        if (tid < 240u) {{
            int ki = int(metal::floor((rq_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        q_meta[q_h * 4u + 0u] = q_mu + q_nope;
        q_meta[q_h * 4u + 1u] = q0;
        q_meta[q_h * 4u + 2u] = q_scale;
        q_meta[q_h * 4u + 3u] = -sh_mean_car_rot;
    }}
    if (tid < 16u) {{
        uint b = tid >> 2;
        uint w = tid & 3u;
        uint base = w * 64u;
        uint lim = (w == 3u) ? 48u : 64u;
        ulong word = 0ULL;
        for (uint i = 0; i < lim; ++i) {{
            word |= (ulong((kidx_sh[base + i] >> b) & 1u) << i);
        }}
        q_planes[q_h * 16u + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_q_prep_defl240_{profile.name}_gqa{gqa_ratio}_p{prefill_len}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16", "c_pre"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=32)
def _build_defl240_hist11_stage1_kernel(
    gqa_ratio: int,
    profile: RoPEProfile,
    variant: Literal["spectral_split", "positions"] = "spectral_split",
    pos_stride: int = 1,
):
    p_split = profile.default_p_split(pos_stride)
    header = (
        metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + _metal_rope_const_header(profile, pos_stride=pos_stride, p_split=p_split)
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint L_stride = keys_u64_shape[1];
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);
    const uint out_len = uint(slice_cfg[2]);

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * 4u];
    threadgroup atomic_uint tg_hist[2048];
    const uint q_base = kv_h * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 4u) qm_sh[tid] = q_meta[kv_h * GQA * 4u + tid];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }}
    """

    epilogue = """
    float kv_s = -INFINITY;
    if (valid) {
        const ulong k3 = k.w & MASK48;
        const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {
            const uint qb = g * 16u;
            int acc = 0;
            #pragma unroll
            for (uint b = 0; b < 4u; ++b) {
                uint bb = qb + b * 4u;
                int p = int(metal::popcount(q_sh[bb + 0u] ^ k.x))
                      + int(metal::popcount(q_sh[bb + 1u] ^ k.y))
                      + int(metal::popcount(q_sh[bb + 2u] ^ k.z))
                      + int(metal::popcount(q_sh[bb + 3u] ^ k3));
                acc += (1 << b) * (240 - 2 * p);
            }
            float s_g = car_fin[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * float(acc));
            kv_s = metal::max(kv_s, s_g);
        }
        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u;
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[size_t(kv_h) * out_len + t] = ord16;
        atomic_fetch_add_explicit(&tg_hist[uint(ord16 >> 5)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(kv_h) * 2048u);
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
    }
    """

    if variant == "spectral_split":
        if p_split > 0 and gqa_ratio % 4 == 0:
            n_v4 = gqa_ratio // 4
            sram_decl = "\n".join(
                f"    threadgroup float4 qa{v}_sh[P_SPLIT]; threadgroup float4 qb{v}_sh[P_SPLIT];"
                for v in range(n_v4)
            )
            sram_fill_lines = "\n".join(
                f"        qa{v}_sh[p] = float4(q_ab[b + {4 * v + 0}u * 64u], q_ab[b + {4 * v + 1}u * 64u], q_ab[b + {4 * v + 2}u * 64u], q_ab[b + {4 * v + 3}u * 64u]);\n"
                f"        qb{v}_sh[p] = float4(q_ab[b + {4 * v + 0}u * 64u + 1u], q_ab[b + {4 * v + 1}u * 64u + 1u], q_ab[b + {4 * v + 2}u * 64u + 1u], q_ab[b + {4 * v + 3}u * 64u + 1u]);"
                for v in range(n_v4)
            )
            sram_load = f"""    if (tid < P_SPLIT) {{
        uint p = tid;
        uint b = kv_h * GQA * 64u + p * 2u;
{sram_fill_lines}
    }}"""
            car_var = "car_arr"
            car_init = "\n".join(
                f"    float4 car{v} = float4(car_arr[{4 * v + 0}], car_arr[{4 * v + 1}], car_arr[{4 * v + 2}], car_arr[{4 * v + 3}]);"
                for v in range(n_v4)
            )
            car_fma = "\n".join(
                f"        car{v} = metal::fma(qa{v}_sh[p], c_p, metal::fma(qb{v}_sh[p], s_p, car{v}));"
                for v in range(n_v4)
            )
            car_unpack_elems = ", ".join(
                f"car{v}.{comp}" for v in range(n_v4) for comp in ("x", "y", "z", "w")
            )
            hi_loop = f"""{car_init}
    #pragma unroll
    for (uint p = 0; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
{car_fma}
    }}
    const float car_fin[GQA] = {{{car_unpack_elems}}};"""
        elif p_split > 0:
            sram_decl = "    threadgroup float2 q_ab_hi_sh[GQA * P_SPLIT];"
            sram_load = """    if (tid < P_SPLIT) {
        for (uint g = 0; g < GQA; ++g) {
            uint b = (kv_h * GQA + g) * 64u + tid * 2u;
            q_ab_hi_sh[g * P_SPLIT + tid] = float2(q_ab[b], q_ab[b + 1u]);
        }
    }"""
            car_var = "car_fin"
            hi_loop = """    #pragma unroll
    for (uint p = 0; p < P_SPLIT; ++p) {
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {
            float2 ab = q_ab_hi_sh[g * P_SPLIT + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }
    }"""
        else:
            sram_decl = ""
            sram_load = ""
            car_var = "car_fin"
            hi_loop = ""

        body = f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
{sram_decl}
{sram_load}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;
    const bool valid = (t < out_len);
    ulong4 k = ulong4(0ULL);
    if (valid) {{
        k = *_as_u64x4(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph_i = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_base_mine);
    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const bool is_lo = (lane >= P_SPLIT);
    const float w_l = is_lo ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w2_l = -0.5f * w_l * w_l;
    const float w3_l = (-1.0f / 6.0f) * w_l * w_l * w_l;

    float {car_var}[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {{
        auto q_ab_g = _as_f32x2(q_ab + size_t(kv_h * GQA + g) * 64u);
        float2 ab = is_lo ? q_ab_g[lane] : float2(0.0f);
        float t0 = is_lo ? metal::fma(ab.x, c_base_mine,  ab.y * s_base_mine) : 0.0f;
        float t1 = is_lo ? metal::fma(ab.y, c_base_mine, -ab.x * s_base_mine) : 0.0f;
        float c0 = simd_sum(t0);
        float c1 = simd_sum(w_l * t1);
        float c2 = simd_sum(w2_l * t0);
        float c3 = simd_sum(w3_l * t1);
        {car_var}[g] = qm_sh[g * 4u + 3u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }}
{hi_loop}
    {epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]
    else:
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    auto q_ab_v2 = _as_f32x2(q_ab + size_t(kv_h) * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const bool valid = (t < out_len);
    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 4u + 3u];
    if (valid) {{
        k = *_as_u64x4(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
        const ulong pos_u = ulong(positions[t]);
        for (uint p = 0; p < 32u; ++p) {{
            int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
            float c_p;
            float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
            #pragma unroll
            for (uint g = 0; g < GQA; ++g) {{
                float2 ab = q_ab_sh[g * 32u + p];
                car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
            }}
        }}
    }}
    {epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg", "positions"]

    return mx.fast.metal_kernel(
        name=f"fast_shared_defl240_{profile.name}_{variant}_gqa{gqa_ratio}_hist11_s{pos_stride}",
        input_names=in_names,
        output_names=["kv_ord16", "hist"],
        header=header,
        source=preload + body,
    )


def _choose_hist11_compact_splits(bh: int, mid_len: int, strict_cap: int, bnd_cap: int) -> int:
    """Choose bounded disjoint split count ``1 <= S <= 32`` for zero-atomic Hist11 Stage-2 compaction."""
    if bh <= 0 or mid_len <= 1024:
        return 1
    n_blk = (mid_len + 1023) // 1024
    par_splits = max(1, (32 + bh - 1) // bh)
    bytes_per_split = max(1, bh * (strict_cap * 4 + bnd_cap * 6 + 8))
    mem_splits = max(1, (4 * 1024 * 1024) // bytes_per_split)
    return max(1, min(32, n_blk, par_splits, mem_splits))


@lru_cache(maxsize=4)
def _build_hist11_compact_split_kernel():
    source = f"""
    constexpr uint MAX_BND = {MAX_EXACT_BND}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint L = kv_ord16_shape[1];
    const uint k_mid = min(uint(cfg[0]), L);
    const uint idx_offset = uint(cfg[1]);
    const uint n_sinks = uint(cfg[2]);
    const uint local_start = uint(cfg[3]);
    const uint n_local = uint(cfg[4]);
    const uint n_splits = max(1u, uint(cfg[5]));
    const uint strict_cap = max(1u, uint(cfg[6]));
    const uint bnd_cap = max(MAX_BND, uint(cfg[7]));

    const uint n_blk_total = (L + 1023u) >> 10;
    const uint blk_per_split = (n_blk_total + n_splits - 1u) / n_splits;
    const uint blk_start = tg_id * blk_per_split;
    const uint blk_end = min(n_blk_total, blk_start + blk_per_split);
    const size_t s_row = size_t(kv_h) * n_splits + tg_id;

    if (tg_id > 0u && (k_mid == 0u || blk_start >= blk_end)) {{
        if (tid == 0u) {{
            split_cnt[s_row * 2u + 0u] = 0u;
            split_cnt[s_row * 2u + 1u] = 0u;
        }}
        return;
    }}

    auto h_row = hist + size_t(kv_h) * 2048u;
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {{
        my_sum += h_row[2047u - (tid * 8u + j)];
    }}
    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    threadgroup uint sh_nbnd;
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {{
        sh_bthresh = 2048u;
        sh_nstrict = 0u;
        sh_nbnd = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {{
        if (s < sg) tg_off += sg_sums[s];
    }}
    uint run = tg_off + sg_excl;
    if (k_mid > 0u && run < k_mid && (run + my_sum) >= k_mid) {{
        for (uint j = 0u; j < 8u; ++j) {{
            uint b = 2047u - (tid * 8u + j);
            uint v = h_row[b];
            uint nxt = run + v;
            if (run < k_mid && nxt >= k_mid) {{
                sh_bthresh = b;
                sh_nstrict = run;
                sh_nbnd = v;
                break;
            }}
            run = nxt;
        }}
    }}

    threadgroup uint tg_strict_idx[1024];
    threadgroup uint tg_bnd_idx[1024];
    threadgroup ushort tg_bnd_ord[1024];
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    if (tid == 0u) {{
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_thresh = sh_bthresh;
    const uint n_strict = sh_nstrict;
    const uint n_bnd_tot = sh_nbnd;
    const uint need_bnd = (k_mid > n_strict) ? (k_mid - n_strict) : 0u;
    const bool use_exact_bnd = (need_bnd > 0u && n_bnd_tot <= MAX_BND);

    if (tg_id == 0u && tid == 0u) {{
        const size_t bm = size_t(kv_h) * 8u;
        bnd_meta[bm + 0u] = n_strict;
        bnd_meta[bm + 1u] = need_bnd;
        bnd_meta[bm + 2u] = use_exact_bnd ? n_bnd_tot : 0u;
        bnd_meta[bm + 3u] = n_sinks;
        bnd_meta[bm + 4u] = k_mid;
        bnd_meta[bm + 5u] = local_start;
        bnd_meta[bm + 6u] = n_local;
        bnd_meta[bm + 7u] = n_sinks + k_mid + n_local;
    }}

    const size_t sc_base = s_row * strict_cap;
    const size_t bc_base = s_row * bnd_cap;
    const uint bnd_lim = use_exact_bnd ? bnd_cap : min(need_bnd, bnd_cap);
    const bool fast_single_flush =
        (n_strict <= 1024u) && (use_exact_bnd ? (n_bnd_tot <= 1024u) : (need_bnd <= 1024u));
    auto ord_row = kv_ord16 + size_t(kv_h) * L;
    uint out_sc = 0u;
    uint out_bc = 0u;

    if (k_mid > 0u && blk_start < blk_end) {{
        if (fast_single_flush) {{
            for (uint blk = blk_start; blk < blk_end; ++blk) {{
                const uint t_base = (blk << 10) + tid * 4u;
                if (t_base + 4u <= L) {{
                    ushort vs[4] = {{ord_row[t_base], ord_row[t_base + 1u], ord_row[t_base + 2u], ord_row[t_base + 3u]}};
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {{
                        uint b = uint(vs[j] >> 5);
                        if (b > b_thresh) {{
                            uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                            if (s < 1024u) tg_strict_idx[s] = t_base + j + idx_offset;
                        }} else if (b == b_thresh && need_bnd > 0u) {{
                            if (use_exact_bnd || atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed) < bnd_lim) {{
                                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                                if (s < 1024u) {{
                                    tg_bnd_idx[s] = t_base + j + idx_offset;
                                    if (use_exact_bnd) tg_bnd_ord[s] = vs[j];
                                }}
                            }}
                        }}
                    }}
                }} else if (t_base < L) {{
                    for (uint j = 0u; j < 4u && (t_base + j) < L; ++j) {{
                        ushort v = ord_row[t_base + j];
                        uint b = uint(v >> 5);
                        if (b > b_thresh) {{
                            uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                            if (s < 1024u) tg_strict_idx[s] = t_base + j + idx_offset;
                        }} else if (b == b_thresh && need_bnd > 0u) {{
                            if (use_exact_bnd || atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed) < bnd_lim) {{
                                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                                if (s < 1024u) {{
                                    tg_bnd_idx[s] = t_base + j + idx_offset;
                                    if (use_exact_bnd) tg_bnd_ord[s] = v;
                                }}
                            }}
                        }}
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            out_sc = min(atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed), min(1024u, strict_cap));
            out_bc = min(atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed), min(1024u, bnd_lim));
            for (uint i = tid; i < out_sc; i += 256u) {{
                split_strict[sc_base + i] = int(tg_strict_idx[i]);
            }}
            for (uint i = tid; i < out_bc; i += 256u) {{
                split_bnd_idx[bc_base + i] = int(tg_bnd_idx[i]);
                if (use_exact_bnd) split_bnd_ord[bc_base + i] = tg_bnd_ord[i];
            }}
        }} else {{
            for (uint blk = blk_start; blk < blk_end; ++blk) {{
                if (blk > blk_start) {{
                    if (tid == 0u) {{
                        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
                        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
                const uint t_base = (blk << 10) + tid * 4u;
                if (t_base < L) {{
                    const uint lim = min(4u, L - t_base);
                    for (uint j = 0u; j < lim; ++j) {{
                        ushort v = ord_row[t_base + j];
                        uint b = uint(v >> 5);
                        if (b > b_thresh) {{
                            uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                            tg_strict_idx[s] = t_base + j + idx_offset;
                        }} else if (b == b_thresh && need_bnd > 0u && out_bc < bnd_lim) {{
                            uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                            tg_bnd_idx[s] = t_base + j + idx_offset;
                            if (use_exact_bnd) tg_bnd_ord[s] = v;
                        }}
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint n_sc = atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed);
                uint n_bc = atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed);
                uint take_sc = (out_sc < strict_cap) ? min(n_sc, strict_cap - out_sc) : 0u;
                for (uint i = tid; i < take_sc; i += 256u) {{
                    split_strict[sc_base + out_sc + i] = int(tg_strict_idx[i]);
                }}
                out_sc += take_sc;
                uint take_bc = (out_bc < bnd_lim) ? min(n_bc, bnd_lim - out_bc) : 0u;
                for (uint i = tid; i < take_bc; i += 256u) {{
                    split_bnd_idx[bc_base + out_bc + i] = int(tg_bnd_idx[i]);
                    if (use_exact_bnd) split_bnd_ord[bc_base + out_bc + i] = tg_bnd_ord[i];
                }}
                out_bc += take_bc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}

    if (tid == 0u) {{
        split_cnt[s_row * 2u + 0u] = out_sc;
        split_cnt[s_row * 2u + 1u] = out_bc;
    }}
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_compact_split",
        input_names=["kv_ord16", "hist", "cfg"],
        output_names=["split_strict", "split_bnd_idx", "split_bnd_ord", "split_cnt", "bnd_meta"],
        source=source,
    )


@lru_cache(maxsize=4)
def _build_hist11_bnd_finalize_kernel():
    source = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = thread_position_in_grid.y;

    const size_t bm_base = size_t(kv_h) * 8u;
    const uint n_strict    = bnd_meta[bm_base + 0u];
    const uint need_bnd    = bnd_meta[bm_base + 1u];
    const uint n_bnd_exact = bnd_meta[bm_base + 2u];
    const uint n_sinks     = bnd_meta[bm_base + 3u];
    const uint k_mid       = bnd_meta[bm_base + 4u];
    const uint local_start = bnd_meta[bm_base + 5u];
    const uint n_local     = bnd_meta[bm_base + 6u];
    const uint total_k     = bnd_meta[bm_base + 7u];
    const size_t surv_base = size_t(kv_h) * total_k;

    if (n_strict == 0xFFFFFFFFu) {
        const uint short_len = need_bnd;
        for (uint i = tid; i < total_k; i += 256u) {
            survivors_out[surv_base + i] = (i < short_len) ? int(i) : -1;
        }
        return;
    }

    for (uint i = tid; i < n_sinks; i += 256u) {
        survivors_out[surv_base + i] = int(i);
    }
    for (uint i = tid; i < n_local; i += 256u) {
        survivors_out[surv_base + n_sinks + k_mid + i] = int(local_start + i);
    }
    const uint filled = n_sinks + k_mid + n_local;
    for (uint i = filled + tid; i < total_k; i += 256u) {
        survivors_out[surv_base + i] = -1;
    }
    if (k_mid == 0u) return;

    const uint n_splits = uint(split_cnt_shape[1]);
    const uint strict_cap = uint(split_strict_shape[2]);
    const uint bnd_cap = uint(split_bnd_idx_shape[2]);

    threadgroup uint sh_sc_cnt[32];
    threadgroup uint sh_sc_off[32];
    threadgroup uint sh_bc_cnt[32];
    threadgroup uint sh_bc_off[32];
    threadgroup atomic_uint sub_hist[32];
    threadgroup uint sub_off[32];
    threadgroup atomic_uint sub_cur[32];

    if (tid < 32u) {
        uint sc = (tid < n_splits) ? split_cnt[(size_t(kv_h) * n_splits + tid) * 2u + 0u] : 0u;
        uint bc = (tid < n_splits) ? split_cnt[(size_t(kv_h) * n_splits + tid) * 2u + 1u] : 0u;
        sh_sc_cnt[tid] = sc;
        sh_sc_off[tid] = simd_prefix_exclusive_sum(sc);
        sh_bc_cnt[tid] = bc;
        sh_bc_off[tid] = simd_prefix_exclusive_sum(bc);
        atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_cur[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < n_splits; ++s) {
        const uint cnt = sh_sc_cnt[s];
        const uint off = sh_sc_off[s];
        if (cnt == 0u || off >= n_strict) continue;
        const uint take = min(cnt, n_strict - off);
        const size_t src_b = (size_t(kv_h) * n_splits + s) * strict_cap;
        for (uint i = tid; i < take; i += 256u) {
            survivors_out[surv_base + n_sinks + off + i] = split_strict[src_b + i];
        }
    }

    if (need_bnd == 0u) return;

    if (n_bnd_exact > 0u) {
        for (uint s = 0u; s < n_splits; ++s) {
            const uint cnt = sh_bc_cnt[s];
            if (cnt == 0u) continue;
            const size_t src_b = (size_t(kv_h) * n_splits + s) * bnd_cap;
            for (uint i = tid; i < cnt; i += 256u) {
                uint sub_desc = 31u - uint(split_bnd_ord[src_b + i] & 31u);
                atomic_fetch_add_explicit(&sub_hist[sub_desc], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            uint c = atomic_load_explicit(&sub_hist[tid], memory_order_relaxed);
            sub_off[tid] = simd_prefix_exclusive_sum(c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < n_splits; ++s) {
            const uint cnt = sh_bc_cnt[s];
            if (cnt == 0u) continue;
            const size_t src_b = (size_t(kv_h) * n_splits + s) * bnd_cap;
            for (uint i = tid; i < cnt; i += 256u) {
                uint sub_desc = 31u - uint(split_bnd_ord[src_b + i] & 31u);
                uint pos = sub_off[sub_desc] + atomic_fetch_add_explicit(&sub_cur[sub_desc], 1u, memory_order_relaxed);
                if (pos < need_bnd) {
                    survivors_out[surv_base + n_sinks + n_strict + pos] = split_bnd_idx[src_b + i];
                }
            }
        }
    } else {
        for (uint s = 0u; s < n_splits; ++s) {
            const uint cnt = sh_bc_cnt[s];
            const uint off = sh_bc_off[s];
            if (cnt == 0u || off >= need_bnd) continue;
            const uint take = min(cnt, need_bnd - off);
            const size_t src_b = (size_t(kv_h) * n_splits + s) * bnd_cap;
            for (uint i = tid; i < take; i += 256u) {
                survivors_out[surv_base + n_sinks + n_strict + off + i] = split_bnd_idx[src_b + i];
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_bnd_finalize",
        input_names=["split_strict", "split_bnd_idx", "split_bnd_ord", "split_cnt", "bnd_meta"],
        output_names=["survivors_out"],
        source=source,
    )


def hist11_exact_shortlist_defl240(
    q_2d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    c_pre_f32: mx.array,
    keys_u64: mx.array,
    *,
    seq_len: int,
    k_total: int = 512,
    n_sinks: int = 16,
    n_local: int = 128,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    positions: mx.array | None = None,
) -> mx.array:
    """End-to-end `Hist11Exact` shortlist (`[H_kv, k_total]` int32) with ZERO `mx.argpartition`."""
    _validate_profile_defl240(profile)
    eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
    seq_l = _reject_bool_scalar(seq_len, name="seq_len")
    if seq_l < 0 or seq_l > int(keys_u64.shape[1]):
        raise ValueError(f"seq_len={seq_l} out of bounds for keys_u64 capacity {int(keys_u64.shape[1])}")
    h_q = int(q_2d.shape[0])
    h_kv = int(keys_u64.shape[0])
    gqa = h_q // h_kv
    if seq_l <= eff_k:
        return mx.broadcast_to(mx.arange(seq_l, dtype=mx.int32)[None, :], (h_kv, seq_l))

    local_start = seq_l - eff_nl
    mid_len = local_start - eff_ns
    k_mid = min(eff_k - eff_ns - eff_nl, mid_len)
    total_k = eff_ns + k_mid + eff_nl

    pos_u32: mx.array | None = None
    if positions is not None:
        if not isinstance(positions, mx.array):
            raise TypeError(f"positions must be an mx.array, got {type(positions).__name__}")
        if positions.dtype == mx.bool_ or not mx.issubdtype(positions.dtype, mx.integer):
            raise TypeError(f"positions must have integer dtype, got {positions.dtype}")
        if positions.ndim != 1:
            raise ValueError(f"positions must be 1D [L], got shape {tuple(positions.shape)}")
        if int(positions.shape[0]) < mid_len:
            raise ValueError(f"positions length {int(positions.shape[0])} < mid_len {mid_len}")
        pos_u32 = mx.contiguous(positions.astype(mx.uint32))

    prep_k = _build_q_prep_defl240_shift_kernel(gqa, profile)
    q_planes, q_meta, q_ab = prep_k(  # guard: allow-fp32
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 16), (h_q, 4), (h_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )

    variant: Literal["spectral_split", "positions"] = "positions" if pos_u32 is not None else "spectral_split"
    s1_k = _build_defl240_hist11_stage1_kernel(gqa, profile, variant=variant)
    slice_cfg = mx.array([eff_ns, eff_ns, mid_len], dtype=mx.uint32)
    s1_in = [q_planes, q_meta, q_ab, keys_u64, slice_cfg]
    if pos_u32 is not None:
        s1_in.append(pos_u32)
    n_tg1 = (mid_len + 255) // 256
    kv_ord16, hist = s1_k(
        inputs=s1_in,
        output_shapes=[(h_kv, mid_len), (h_kv, 2048)],
        output_dtypes=[mx.uint16, mx.uint32],
        grid=(n_tg1 * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
        init_value=0,
    )

    s2_k = _build_hist11_compact_split_kernel()
    strict_cap = max(1, k_mid)
    bnd_cap = max(MAX_EXACT_BND, k_mid)
    n_splits = 1 if k_mid == 0 else _choose_hist11_compact_splits(h_kv, mid_len, strict_cap, bnd_cap)
    cfg2 = mx.array(
        [k_mid, eff_ns, eff_ns, local_start, eff_nl, n_splits, strict_cap, bnd_cap],
        dtype=mx.uint32,
    )
    split_strict, split_bnd_idx, split_bnd_ord, split_cnt, bnd_meta = s2_k(
        inputs=[kv_ord16, hist, cfg2],
        output_shapes=[
            (h_kv, n_splits, strict_cap),
            (h_kv, n_splits, bnd_cap),
            (h_kv, n_splits, bnd_cap),
            (h_kv, n_splits, 2),
            (h_kv, 8),
        ],
        output_dtypes=[mx.int32, mx.int32, mx.uint16, mx.uint32, mx.uint32],
        grid=(n_splits * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )

    s3_k = _build_hist11_bnd_finalize_kernel()
    surv = s3_k(
        inputs=[split_strict, split_bnd_idx, split_bnd_ord, split_cnt, bnd_meta],
        output_shapes=[(h_kv, total_k)],
        output_dtypes=[mx.int32],
        grid=(256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )[0]
    return surv


# ---------------------------------------------------------------------------
# 6. `fs-am7h`: 64-Pair Full-RoPE Inline-Fused Carrier (`Llama-3.1`, `D=128`)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _build_q_composed_defl128_llama64_prep_kernel(gqa_ratio: int):
    header = f"""
#include <metal_stdlib>
using namespace metal;
constant constexpr float LAM0 = {LAM0_D128:.10f}f;
constant constexpr float MU1  = {MU1_D128:.10f}f;
constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint kv_h = q_h / GQA;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];

    float qv = float(Q[q_h * 128u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_val = float(c_pre[kv_h * 128u + tid]);
    float p_mu = simd_sum(qv * float(mus[kv_h * 128u + tid]));
    float p_e0 = simd_sum(qv * float(e0s[kv_h * 128u + tid]));

    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
    }}

    if (tid < 64u) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + 64u];
        float ca = c_val;
        float cb = float(c_pre[kv_h * 128u + tid + 64u]);
        q_ab[q_h * 128u + tid * 2u + 0u] = metal::fma(qa, ca,  qb * cb);
        q_ab[q_h * 128u + tid * 2u + 1u] = metal::fma(qb, ca, -qa * cb);
    }}

    float rq_val = 0.0f;
    if (tid < 127u) {{
        auto r_row = r_eff_f16 + (size_t(kv_h) * 127u + tid) * 128u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 128u; j += 4u) {{
            acc = metal::fma(float(r_row[j + 0u]), q_sh[j + 0u], acc);
            acc = metal::fma(float(r_row[j + 1u]), q_sh[j + 1u], acc);
            acc = metal::fma(float(r_row[j + 2u]), q_sh[j + 2u], acc);
            acc = metal::fma(float(r_row[j + 3u]), q_sh[j + 3u], acc);
        }}
        rq_val = acc * ((tid < 112u) ? LAM0 : MU1);
    }}
    qt_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    threadgroup float sg_mx[4];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float q0   = (sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3]) * s_heads[kv_h];
    float qmax = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_127 * s_heads[kv_h];
        if (tid < 127u) {{
            int ki = int(metal::floor((qt_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        q_meta[q_h * 3u + 0u] = q_mu;
        q_meta[q_h * 3u + 1u] = q0;
        q_meta[q_h * 3u + 2u] = q_scale;
    }}
    if (tid < 4u) {{
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0; i < 64u; ++i) q_lo |= (ulong((kidx_sh[i] >> tid) & 1u) << i);
        #pragma unroll
        for (uint i = 0; i < 63u; ++i) q_hi |= (ulong((kidx_sh[64u + i] >> tid) & 1u) << i);
        q_planes[q_h * 12u + tid]      = q_lo;
        q_planes[q_h * 12u + 4u + tid] = q_hi;
        q_planes[q_h * 12u + 8u + tid] = q_hi & MASK48;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_q_comp_defl128_llama64_prep_gqa{gqa_ratio}",
        input_names=["Q", "mus", "e0s", "s_heads", "r_eff_f16", "c_pre"],
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_composed_defl128_llama64_prep_metal(
    q_2d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    c_pre_f32: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    h_q = int(q_2d.shape[0])
    h_kv = int(mus_f32.shape[0])
    gqa = h_q // h_kv
    kern = _build_q_composed_defl128_llama64_prep_kernel(gqa)
    return kern(  # guard: allow-fp32
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 12), (h_q, 3), (h_q, 128)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(128, h_q, 1),
        threadgroup=(128, 1, 1),
    )


@lru_cache(maxsize=16)
def _build_score_composed_defl128_llama64_kernel(
    gqa_ratio: int,
    variant: Literal["spectral_split", "positions"] = "spectral_split",
    profile: RoPEProfile = ROPE_LLAMA31_D128,
    pos_stride: int = 1,
):
    assert gqa_ratio % 4 == 0
    g4 = gqa_ratio // 4
    p_split = profile.default_p_split(pos_stride)
    header = (
        metal_fp8_lut_header()
        + _metal_rope_const_header(profile, pos_stride=pos_stride, p_split=p_split)
        + f"""
constant constexpr float LAM_RATIO = {LAM1_D128 / LAM0_D128:.10f}f;
constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;
"""
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = threadgroup_position_in_grid.y;
    const uint L_stride = uint(keys_u64_shape[1]);
    const uint start_idx = uint(slice_cfg[0]);
    const uint pos_offset = uint(slice_cfg[1]);
    const uint out_len = uint(slice_cfg[2]);

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 3u];
    const uint q_base = kv_h * GQA * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 3u) qm_sh[tid] = q_meta[kv_h * GQA * 3u + tid];
    """
    epilogue = """
    const ulong k3 = k.w & MASK48;
    const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
    const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) {
        const uint qb = g * 12u;
        int acc0 = 0;
        int acc1 = 0;
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            int p0 = int(metal::popcount(q_sh[qb + b] ^ k.x))
                   + int(metal::popcount(q_sh[qb + 4u + b] ^ k.y));
            int p1 = int(metal::popcount(q_sh[qb + b] ^ k.z))
                   + int(metal::popcount(q_sh[qb + 8u + b] ^ k3));
            acc0 += (1 << b) * (127 - 2 * p0);
            acc1 += (1 << b) * (112 - 2 * p1);
        }
        float ip = metal::fma(LAM_RATIO, float(acc1), float(acc0));
        scores[(size_t(kv_h * GQA + g)) * out_len + t] = car_fin[g] + metal::fma(qm_sh[g * 3u + 1u], a_j, qm_sh[g * 3u + 2u] * w * ip);
    }
    """
    if variant == "spectral_split":
        body = f"""
    constexpr uint POS_STRIDE = {pos_stride}u;
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint G4 = {g4}u;
    threadgroup float4 q_a_sh[64u * G4];
    threadgroup float4 q_b_sh[64u * G4];
    if (tid < 64u) {{
        #pragma unroll
        for (uint g4 = 0; g4 < G4; ++g4) {{
            uint base_g = kv_h * GQA + g4 * 4u;
            q_a_sh[tid * G4 + g4] = float4(
                q_ab[(base_g + 0u) * 128u + tid * 2u + 0u],
                q_ab[(base_g + 1u) * 128u + tid * 2u + 0u],
                q_ab[(base_g + 2u) * 128u + tid * 2u + 0u],
                q_ab[(base_g + 3u) * 128u + tid * 2u + 0u]
            );
            q_b_sh[tid * G4 + g4] = float4(
                q_ab[(base_g + 0u) * 128u + tid * 2u + 1u],
                q_ab[(base_g + 1u) * 128u + tid * 2u + 1u],
                q_ab[(base_g + 2u) * 128u + tid * 2u + 1u],
                q_ab[(base_g + 3u) * 128u + tid * 2u + 1u]
            );
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;
    ulong4 k = ulong4(0ULL);
    const bool valid = (t < out_len);
    if (valid) {{
        k = *_as_u64x4(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph0 = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float cm0;
    float sm0 = metal::fast::sincos(float(ph0) * TWO_PI_OVER_2P32, cm0);
    int ph1 = int((two_pos_mid * ROPE_W_HALF_U64[lane + 32u]) >> 32);
    float cm1;
    float sm1 = metal::fast::sincos(float(ph1) * TWO_PI_OVER_2P32, cm1);

    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const float dl2 = dl * dl;
    const bool is_lo0 = (lane >= P_SPLIT);
    const float w0 = is_lo0 ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w0_2 = -0.5f * w0 * w0;
    const float w1 = ROPE_INV_FREQ[lane + 32u];
    const float w1_2 = -0.5f * w1 * w1;

    float4 car4[G4];
    #pragma unroll
    for (uint g4 = 0; g4 < G4; ++g4) {{
        float4 a0 = is_lo0 ? q_a_sh[lane * G4 + g4] : float4(0.0f);
        float4 b0 = is_lo0 ? q_b_sh[lane * G4 + g4] : float4(0.0f);
        float4 e0_0 = a0 * cm0 + b0 * sm0;
        float4 e1_0 = (b0 * cm0 - a0 * sm0) * w0;

        float4 a1 = q_a_sh[(lane + 32u) * G4 + g4];
        float4 b1 = q_b_sh[(lane + 32u) * G4 + g4];
        float4 e0_1 = a1 * cm1 + b1 * sm1;
        float4 e1_1 = (b1 * cm1 - a1 * sm1) * w1;

        float4 c0_sum = simd_sum(e0_0 + e0_1);
        float4 c1_sum = simd_sum(e1_0 + e1_1);
        float4 c2_sum = simd_sum(e0_0 * w0_2 + e0_1 * w1_2);
        float4 c3_sum = simd_sum(e1_0 * (-(1.0f / 6.0f) * w0 * w0) + e1_1 * (-(1.0f / 6.0f) * w1 * w1));

        float4 mu4 = float4(
            qm_sh[(g4 * 4u + 0u) * 3u + 0u],
            qm_sh[(g4 * 4u + 1u) * 3u + 0u],
            qm_sh[(g4 * 4u + 2u) * 3u + 0u],
            qm_sh[(g4 * 4u + 3u) * 3u + 0u]
        );
        car4[g4] = mu4 + metal::fma(dl, metal::fma(dl2, c3_sum, c1_sum), metal::fma(dl2, c2_sum, c0_sum));
    }}

    for (uint p = 0; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(cm0, ushort(p));
        float sb = simd_broadcast(sm0, ushort(p));
        float2 dcs = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, dcs.x, -sb * dcs.y);
        float s_p = metal::fma(sb, dcs.x,  cb * dcs.y);
        #pragma unroll
        for (uint g4 = 0; g4 < G4; ++g4) {{
            car4[g4] = metal::fma(q_a_sh[p * G4 + g4], c_p, metal::fma(q_b_sh[p * G4 + g4], s_p, car4[g4]));
        }}
    }}

    if (!valid) return;
    float car_fin[GQA];
    #pragma unroll
    for (uint g4 = 0; g4 < G4; ++g4) {{
        car_fin[g4 * 4u + 0u] = car4[g4].x;
        car_fin[g4 * 4u + 1u] = car4[g4].y;
        car_fin[g4 * 4u + 2u] = car4[g4].z;
        car_fin[g4 * 4u + 3u] = car4[g4].w;
    }}
    {epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg"]
    else:
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 64u];
    auto q_ab_v2 = _as_f32x2(q_ab + size_t(kv_h) * GQA * 128u);
    for (uint i = tid; i < GQA * 64u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    if (t >= out_len) return;
    const ulong4 k = *_as_u64x4(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
    const ulong pos_u = ulong(positions[t]);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 3u + 0u];
    for (uint p = 0; p < 64u; ++p) {{
        int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            float2 ab = q_ab_sh[g * 64u + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }}
    }}
    {epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slice_cfg", "positions"]

    return mx.fast.metal_kernel(
        name=f"fast_shared_comp_defl128_llama64_{variant}_gqa{gqa_ratio}_s{pos_stride}",
        input_names=in_names,
        output_names=["scores"],
        header=header,
        source=preload + body,
    )


def score_composed_defl128_llama64_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int | None = None,
    pos_stride: int = 1,
    positions: mx.array | None = None,
) -> mx.array:
    """Inline-fused 64-pair full-RoPE `Llama-3.1` 1-bit KV scorer (`0 B/tok` trig DRAM)."""
    h_q = int(q_planes.shape[0])
    h_kv = int(keys_u64.shape[0])
    l_total = int(keys_u64.shape[1])
    gqa = h_q // h_kv
    eff_out = (l_total - start_idx) if out_len is None else int(out_len)
    eff_pos = start_idx if pos_offset is None else int(pos_offset)
    variant: Literal["spectral_split", "positions"] = "positions" if positions is not None else "spectral_split"
    kern = _build_score_composed_defl128_llama64_kernel(gqa, variant, ROPE_LLAMA31_D128, pos_stride)
    slice_cfg = mx.array([start_idx, eff_pos, eff_out], dtype=mx.uint32)
    inputs = [q_planes, q_meta, q_ab, keys_u64, slice_cfg]
    if positions is not None:
        inputs.append(positions.astype(mx.uint32))
    n_tg = (eff_out + 255) // 256
    return kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(h_q, eff_out)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )[0]


# ---------------------------------------------------------------------------
# 6B. `fs-qmbh`: Batched `B >= 1` 4D Sketch Kernels, Inline 32-Pair RoPE
#     Fusion, Split Shared-Prefix / Per-Slot Suffix Hist11, & Stage-2 Gather
# ---------------------------------------------------------------------------

_METAL_FP8_ENCODE_HELPERS: str = """
static inline uint encode_fp8_e4m3_metal(float xf) {
    uint neg = (xf < 0.0f) ? 0x80u : 0u;
    float ax = metal::min(metal::abs(xf), 448.0f);
    uint code = 0u;
    if (ax < 0.015625f) {
        int q_sub = clamp(int(metal::rint(ax * 512.0f)), 0, 8);
        code = uint(q_sub);
    } else {
        int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
        float pow2 = metal::exp2(float(exp_u));
        int mant = int(metal::rint((ax / pow2 - 1.0f) * 8.0f));
        if (mant >= 8) { mant = 0; exp_u += 1; }
        if (exp_u > 8 || (exp_u == 8 && mant >= 7)) { exp_u = 8; mant = 6; }
        code = (uint(exp_u + 7) << 3) | uint(mant);
    }
    return (code == 0u) ? 0u : (neg | code);
}

static inline uint encode_ufp8_e4m4_metal(float xf) {
    if (xf < 1e-6f) return 0u;
    float ax = metal::clamp(xf, 0.0f, 496.0f);
    if (ax < 0.015625f) {
        int q_sub = clamp(int(metal::rint(ax * 1024.0f)), 0, 16);
        return uint(q_sub);
    }
    int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
    float pow2 = metal::exp2(float(exp_u));
    int mant = int(metal::rint((ax / pow2 - 1.0f) * 16.0f));
    if (mant >= 16) { mant = 0; exp_u += 1; }
    if (exp_u > 8) { exp_u = 8; mant = 15; }
    return (uint(exp_u + 7) << 4) | uint(mant);
}
"""


def pad_r_base_f16(r_base_np: np.ndarray) -> mx.array:
    """Zero-pad column 0 of `[H_kv, M, D-1]` Haar matrix to `[H_kv, M, D]` FP16 for O(1) Householder fusion."""
    h_kv, m_bits, sub_d = r_base_np.shape
    padded = np.zeros((h_kv, m_bits, sub_d + 1), dtype=np.float16)
    padded[:, :, 1:] = r_base_np.astype(np.float16)
    return mx.array(padded, dtype=mx.float16)


def precompute_rope_cs_mx(
    positions: mx.array | np.ndarray | Sequence[int],
    *,
    profile: RoPEProfile = ROPE_QWEN35_D256,
) -> mx.array:
    """Compute reference `[..., 2 * n_pairs]` FP32 `[cos(pos*w), sin(pos*w)]` table on CPU in FP64."""
    pos_np = np.asarray(positions, dtype=np.float64)
    inv_f64 = profile.inv_freq_f64()
    ang = pos_np[..., None] * inv_f64
    cs = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
    return mx.array(cs, dtype=mx.float32)  # guard: allow-fp32


def calibrate_causal_defl128(
    k_pre_prefill: np.ndarray,
    k_res_prefill: np.ndarray,
    *,
    r_base: np.ndarray,
    q_prefill: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Causal prefill-only calibration for `KeySketchDeflated32B` (`D=128`, `32 B/key`)."""
    h_kv, _, d = k_res_prefill.shape
    if d != 128:
        raise ValueError(f"Expected D=128, got {d}")
    c_pre = k_pre_prefill.mean(axis=1).astype(np.float32)
    mus = k_res_prefill.mean(axis=1).astype(np.float32)
    mu_norms = np.linalg.norm(mus, axis=1, keepdims=True)
    e0s = np.where(mu_norms > 1e-8, mus / np.maximum(mu_norms, 1e-8), 0.0).astype(np.float32)
    for h in range(h_kv):
        if float(mu_norms[h, 0]) <= 1e-8:
            e0s[h, 0] = 1.0

    if q_prefill is not None:
        h_q = int(q_prefill.shape[0])
        gqa = max(1, h_q // h_kv)
        for h in range(h_kv):
            xc = (k_res_prefill[h] - mus[h][None, :]).astype(np.float32)
            qh = q_prefill[h * gqa : (h + 1) * gqa].reshape(-1, d)
            e0s[h] = solve_query_weighted_e0_star(qh, xc, mu_hint=e0s[h])
    elif int(k_res_prefill.shape[1]) >= 2:
        cal_n = int(k_res_prefill.shape[1])
        for h in range(h_kv):
            xc = (k_res_prefill[h] - mus[h][None, :]).astype(np.float64)
            cov = (xc.T @ xc) / float(cal_n)
            evals, vecs = np.linalg.eigh(cov)
            if float(evals[-1]) > 1e-12:
                e0 = vecs[:, -1].astype(np.float32)
                if float(np.dot(e0, e0s[h])) < 0.0:
                    e0 = -e0
                e0s[h] = e0

    r_eff = np.empty((h_kv, 127, 128), dtype=np.float32)
    s_heads = np.empty((h_kv,), dtype=np.float32)
    sqrt_127 = math.sqrt(127.0)
    for h in range(h_kv):
        p_orth = make_householder_basis(e0s[h])
        r_eff[h] = (r_base[h] @ p_orth).astype(np.float32)
        xc = (k_res_prefill[h] - mus[h][None, :]).astype(np.float32)
        a_abs = np.abs(xc @ e0s[h])
        y = xc @ r_eff[h].T
        y_n = np.linalg.norm(y, axis=1)
        y_u = y / np.maximum(y_n, 1e-8)[:, None]
        s0_b = y >= 0.0
        s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
        mag_b = (np.abs(y_u[:, :112]) * sqrt_127) >= T_LM_D128
        s1_b = s0_b[:, :112] ^ (~mag_b)
        s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)
        cm = np.empty_like(y)
        cm[:, :112] = (LAM0_D128 * s0[:, :112] + LAM1_D128 * s1) / sqrt_127
        cm[:, 112:] = (MU1_D128 * s0[:, 112:]) / sqrt_127
        denom = np.sum(cm * y, axis=1)
        w_ex = np.where((y_n > 1e-6) & (denom > 1e-6), (y_n * y_n) / np.maximum(denom, 1e-8), 0.0)
        peak = max(float(np.max(a_abs)), float(np.max(w_ex)), 1e-3)
        s_heads[h] = np.float32(peak / 64.0)

    return {
        "c_pre": c_pre,
        "mus": mus,
        "e0s": e0s,
        "r_eff": r_eff,
        "s_heads": s_heads,
    }


def encode_keys_defl128_32b_np(
    k_res_post: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    r_eff: np.ndarray,
    s_heads: np.ndarray,
) -> np.ndarray:
    """Pack `[H_kv, T, 128]` post-RoPE residual keys into exact `32 B/key` (`[H_kv, T, 4]` uint64)."""
    h_kv, t_len, d = k_res_post.shape
    if d != 128:
        raise ValueError(f"Expected D=128, got {d}")
    if t_len == 0:
        return np.zeros((h_kv, 0, 4), dtype=np.uint64)
    sqrt_127 = math.sqrt(127.0)
    xc = (k_res_post - mus[:, None, :]).astype(np.float32)
    a_exact = np.einsum("htd,hd->ht", xc, e0s)
    y = np.einsum("htd,hmd->htm", xc, r_eff)
    y_norm2 = np.sum(y * y, axis=-1)
    y_norm = np.sqrt(y_norm2)
    y_u = y / np.maximum(y_norm, 1e-8)[:, :, None]
    valid = y_norm > 1e-6

    s0_b = (y >= 0.0) & valid[:, :, None]
    s0 = np.where(s0_b, 1.0, -1.0).astype(np.float32)
    mag_b = (np.abs(y_u[:, :, :112]) * sqrt_127) >= T_LM_D128
    s1_b = (s0_b[:, :, :112] ^ (~mag_b)) & valid[:, :, None]
    s1 = np.where(s1_b, 1.0, -1.0).astype(np.float32)

    cm = np.empty_like(y)
    cm[:, :, :112] = (LAM0_D128 * s0[:, :, :112] + LAM1_D128 * s1) / sqrt_127
    cm[:, :, 112:] = (MU1_D128 * s0[:, :, 112:]) / sqrt_127
    denom = np.sum(cm * y, axis=-1)
    w_exact = np.where(
        valid & (denom > 1e-6),
        y_norm2 / np.maximum(denom, 1e-8),
        0.0,
    ).astype(np.float32)

    sh = s_heads[:, None]
    s0_u64 = s0_b.astype(np.uint64)
    s1_u64 = s1_b.astype(np.uint64)
    out = np.zeros((h_kv, t_len, 4), dtype=np.uint64)
    shifts64 = np.arange(64, dtype=np.uint64)[None, None, :]
    shifts63 = np.arange(63, dtype=np.uint64)[None, None, :]
    shifts48 = np.arange(48, dtype=np.uint64)[None, None, :]
    out[:, :, 0] = np.sum(s0_u64[:, :, 0:64] << shifts64, axis=-1, dtype=np.uint64)
    out[:, :, 1] = np.sum(s0_u64[:, :, 64:127] << shifts63, axis=-1, dtype=np.uint64)
    out[:, :, 2] = np.sum(s1_u64[:, :, 0:64] << shifts64, axis=-1, dtype=np.uint64)
    k3_bits = np.sum(s1_u64[:, :, 64:112] << shifts48, axis=-1, dtype=np.uint64)

    a_u8 = encode_fp8_e4m3(a_exact / sh).astype(np.uint64)
    w_u8 = encode_ufp8_e4m4(w_exact / sh).astype(np.uint64)
    out[:, :, 3] = k3_bits | (a_u8 << np.uint64(48)) | (w_u8 << np.uint64(56))
    return out


@lru_cache(maxsize=16)
def _build_encode_keys_defl240_batched_gpu_kernel(profile: RoPEProfile = ROPE_QWEN35_D256):
    """Batched 4D `[B_act, H_kv, T, 256]` Defl240-Q4-32B GPU encoder using O(1) rank-1 Householder `r_base_pad_f16`."""
    n_pairs = profile.n_pairs
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + _metal_rope_const_header(profile, pos_stride=1, p_split=0)
        + _METAL_FP8_ENCODE_HELPERS
        + f"constant constexpr float PROJ_UNBIAS_SQRT240 = {(255.0 / 240.0) * math.sqrt(240.0):.10f}f;\n"
    )
    source = f"""
    constexpr uint N_PAIRS = {n_pairs}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_KV = uint(K_shape[1]);
    const uint t_len = uint(K_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float c_rot_sh[256];
    threadgroup float kc_sh[256];
    threadgroup uint s_sh[256];
    threadgroup float sg_a[8];
    threadgroup float sg_n2[8];
    threadgroup float sg_l1[8];
    threadgroup float sh_a_exact;
    threadgroup float sh_alpha;

    const uint pos_row = (positions_shape[0] == 1u) ? 0u : bi;
    const ulong pos_u = ulong(positions[size_t(pos_row) * size_t(positions_shape[1]) + t]);
    const size_t sh_head = size_t(slot) * H_KV + kv_h;
    const size_t h_base = sh_head * 256u;
    if (tid < N_PAIRS) {{
        int ph_i = int((pos_u * ROPE_W_U64[tid]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        float ca = c_pre[h_base + tid];
        float cb = c_pre[h_base + tid + N_PAIRS];
        c_rot_sh[tid]           = metal::fma(ca, c_p, -cb * s_p);
        c_rot_sh[tid + N_PAIRS] = metal::fma(cb, c_p,  ca * s_p);
    }} else if (tid >= 2u * N_PAIRS) {{
        c_rot_sh[tid] = c_pre[h_base + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kc = (float(K[(size_t(bh) * t_len + t) * 256u + tid]) - c_rot_sh[tid]) - mus[h_base + tid];
    float e0_v = e0s[h_base + tid];
    kc_sh[tid] = kc;
    float p_a = simd_sum(kc * e0_v);
    if (lane == 0u) sg_a[sg] = p_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        float a_ex = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3]
                   + sg_a[4] + sg_a[5] + sg_a[6] + sg_a[7];
        float e0_0 = e0s[h_base];
        float t0 = (e0_0 >= 0.0f) ? -1.0f : 1.0f;
        sh_a_exact = a_ex;
        sh_alpha = (a_ex - t0 * kc_sh[0]) / (1.0f + metal::abs(e0_0));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    kc_sh[tid] = (tid == 0u) ? 0.0f : metal::fma(-sh_alpha, e0_v, kc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = 0.0f;
    if (tid < 240u) {{
        const size_t r_base = (size_t(kv_h) * 240u + tid) * 256u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 256u; j += 4u) {{
            half4 rv = *_as_f16x4(r_base_pad_f16 + r_base + j);
            acc = metal::fma(float(rv.x), kc_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), kc_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), kc_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), kc_sh[j + 3u], acc);
        }}
        y = acc;
    }}
    float p_n2 = simd_sum(y * y);
    float p_l1 = simd_sum(metal::abs(y));
    if (lane == 0u) {{
        sg_n2[sg] = p_n2;
        sg_l1[sg] = p_l1;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3]
                  + sg_n2[4] + sg_n2[5] + sg_n2[6] + sg_n2[7];
    float y_l1    = sg_l1[0] + sg_l1[1] + sg_l1[2] + sg_l1[3]
                  + sg_l1[4] + sg_l1[5] + sg_l1[6] + sg_l1[7];
    bool valid = (y_norm2 > 1e-12f);
    s_sh[tid] = ((tid < 240u) && valid && (y >= 0.0f)) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {{
        float a_exact = sh_a_exact;
        float w_ex = (valid && y_l1 > 1e-6f)
            ? (PROJ_UNBIAS_SQRT240 * y_norm2 / metal::max(y_l1, 1e-8f))
            : 0.0f;
        float sh = s_heads[sh_head];
        ulong a_u8 = ulong(encode_fp8_e4m3_metal(a_exact / sh));
        ulong w_u8 = ulong(encode_ufp8_e4m4_metal(w_ex / sh));
        uint lo = 0u;
        uint hi = 0u;
        if (tid < 3u) {{
            uint base = tid * 64u;
            for (uint i = 0u; i < 32u; ++i) {{
                lo |= (s_sh[base + i] << i);
                hi |= (s_sh[base + 32u + i] << i);
            }}
        }} else {{
            for (uint i = 0u; i < 32u; ++i) lo |= (s_sh[192u + i] << i);
            for (uint i = 0u; i < 16u; ++i) hi |= (s_sh[224u + i] << i);
            hi |= (uint(a_u8) << 16) | (uint(w_u8) << 24);
        }}
        ulong word = ulong(lo) | (ulong(hi) << 32);
        out_u64[(size_t(bh) * t_len + t) * 4u + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_encode_keys_defl240_batched_{profile.name}_gpu",
        input_names=["K", "positions", "slot_ids", "c_pre", "mus", "e0s", "s_heads", "r_base_pad_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


def encode_keys_defl240_32b_batched_gpu(
    k_post_4d: mx.array,
    positions_2d_u32: mx.array,
    slot_ids_u32: mx.array,
    c_pre_f32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    *,
    profile: RoPEProfile = ROPE_QWEN35_D256,
) -> mx.array:
    """Zero-CPU-sync batched 4D Metal GPU packer `[B_act, H_kv, T, 256]` -> `[B_act, H_kv, T, 4]` uint64."""
    _validate_profile_defl240(profile)
    k_c = mx.contiguous(k_post_4d)
    b_act, h_kv, t_len = int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2])
    if b_act == 0 or t_len == 0:
        return mx.zeros((b_act, h_kv, t_len, 4), dtype=mx.uint64)
    pos_c = _prepare_positions_2d_u32(positions_2d_u32, b_act, t_len)
    slots_c = mx.contiguous(slot_ids_u32.astype(mx.uint32))
    (out_u64,) = _build_encode_keys_defl240_batched_gpu_kernel(profile)(
        inputs=[k_c, pos_c, slots_c, c_pre_f32, mus_f32, e0s_f32, s_heads_f32, r_base_pad_f16],
        output_shapes=[(b_act, h_kv, t_len, 4)],
        output_dtypes=[mx.uint64],
        grid=(256, t_len, b_act * h_kv),
        threadgroup=(256, 1, 1),
    )
    return out_u64


@lru_cache(maxsize=16)
def _build_encode_keys_defl128_batched_gpu_kernel(profile: RoPEProfile = ROPE_LLAMA31_D128):
    """Batched 4D `[B_act, H_kv, T, 128]` `KeySketchDeflated32B` GPU encoder using O(1) Householder `r_base_pad_f16`."""
    n_pairs = profile.n_pairs
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + _metal_rope_const_header(profile, pos_stride=1, p_split=0)
        + _METAL_FP8_ENCODE_HELPERS
        + f"constant constexpr float T_LM = {T_LM_D128:.10f}f;\n"
        + f"constant constexpr float LAM0 = {LAM0_D128:.10f}f;\n"
        + f"constant constexpr float LAM1 = {LAM1_D128:.10f}f;\n"
        + f"constant constexpr float MU1  = {MU1_D128:.10f}f;\n"
        + f"constant constexpr float SQRT_127 = {math.sqrt(127.0):.10f}f;\n"
        + f"constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;\n"
    )
    source = f"""
    constexpr uint N_PAIRS = {n_pairs}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_KV = uint(K_shape[1]);
    const uint t_len = uint(K_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float c_rot_sh[128];
    threadgroup float kc_sh[128];
    threadgroup uint s0_sh[128];
    threadgroup uint s1_sh[128];
    threadgroup float sg_a[4];
    threadgroup float sg_n2[4];
    threadgroup float sg_den[4];
    threadgroup float sh_a_exact;
    threadgroup float sh_alpha;

    const uint pos_row = (positions_shape[0] == 1u) ? 0u : bi;
    const ulong pos_u = ulong(positions[size_t(pos_row) * size_t(positions_shape[1]) + t]);
    const size_t sh_head = size_t(slot) * H_KV + kv_h;
    const size_t h_base = sh_head * 128u;
    if (tid < N_PAIRS) {{
        int ph_i = int((pos_u * ROPE_W_U64[tid]) >> 32);
        float c_p;
        float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
        float ca = c_pre[h_base + tid];
        float cb = c_pre[h_base + tid + N_PAIRS];
        c_rot_sh[tid]           = metal::fma(ca, c_p, -cb * s_p);
        c_rot_sh[tid + N_PAIRS] = metal::fma(cb, c_p,  ca * s_p);
    }} else if (tid >= 2u * N_PAIRS) {{
        c_rot_sh[tid] = c_pre[h_base + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kc = (float(K[(size_t(bh) * t_len + t) * 128u + tid]) - c_rot_sh[tid]) - mus[h_base + tid];
    float e0_v = e0s[h_base + tid];
    kc_sh[tid] = kc;
    float p_a = simd_sum(kc * e0_v);
    if (lane == 0u) sg_a[sg] = p_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        float a_ex = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3];
        float e0_0 = e0s[h_base];
        float t0 = (e0_0 >= 0.0f) ? -1.0f : 1.0f;
        sh_a_exact = a_ex;
        sh_alpha = (a_ex - t0 * kc_sh[0]) / (1.0f + metal::abs(e0_0));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    kc_sh[tid] = (tid == 0u) ? 0.0f : metal::fma(-sh_alpha, e0_v, kc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = 0.0f;
    if (tid < 127u) {{
        const size_t r_base = (size_t(kv_h) * 127u + tid) * 128u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 128u; j += 4u) {{
            half4 rv = *_as_f16x4(r_base_pad_f16 + r_base + j);
            acc = metal::fma(float(rv.x), kc_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), kc_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), kc_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), kc_sh[j + 3u], acc);
        }}
        y = acc;
    }}
    float p_n2 = simd_sum(y * y);
    if (lane == 0u) sg_n2[sg] = p_n2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3];
    float y_norm = metal::sqrt(y_norm2);
    bool valid = (y_norm > 1e-6f);
    float inv_yn = valid ? (1.0f / y_norm) : 0.0f;
    bool s0_b = (tid < 127u) && valid && (y >= 0.0f);
    bool mag_b = (tid < 112u) && valid && (metal::abs(y) * inv_yn * SQRT_127 >= T_LM);
    bool s1_b = (tid < 112u) && valid && (s0_b ^ (!mag_b));

    float cm_i = 0.0f;
    if (valid && tid < 112u) {{
        cm_i = (LAM0 * (s0_b ? 1.0f : -1.0f) + LAM1 * (s1_b ? 1.0f : -1.0f)) * INV_SQRT_127;
    }} else if (valid && tid < 127u) {{
        cm_i = (MU1 * (s0_b ? 1.0f : -1.0f)) * INV_SQRT_127;
    }}
    float p_den = simd_sum(cm_i * y);
    if (lane == 0u) sg_den[sg] = p_den;
    s0_sh[tid] = s0_b ? 1u : 0u;
    s1_sh[tid] = s1_b ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {{
        float denom = sg_den[0] + sg_den[1] + sg_den[2] + sg_den[3];
        float a_exact = sh_a_exact;
        float w_ex = (valid && denom > 1e-6f) ? (y_norm2 / metal::max(denom, 1e-8f)) : 0.0f;
        float sh = s_heads[sh_head];
        ulong a_u8 = ulong(encode_fp8_e4m3_metal(a_exact / sh));
        ulong w_u8 = ulong(encode_ufp8_e4m4_metal(w_ex / sh));
        uint lo = 0u;
        uint hi = 0u;
        if (tid == 0u) {{
            for (uint i = 0u; i < 32u; ++i) {{
                lo |= (s0_sh[i] << i);
                hi |= (s0_sh[32u + i] << i);
            }}
        }} else if (tid == 1u) {{
            for (uint i = 0u; i < 32u; ++i) lo |= (s0_sh[64u + i] << i);
            for (uint i = 0u; i < 31u; ++i) hi |= (s0_sh[96u + i] << i);
        }} else if (tid == 2u) {{
            for (uint i = 0u; i < 32u; ++i) {{
                lo |= (s1_sh[i] << i);
                hi |= (s1_sh[32u + i] << i);
            }}
        }} else {{
            for (uint i = 0u; i < 32u; ++i) lo |= (s1_sh[64u + i] << i);
            for (uint i = 0u; i < 16u; ++i) hi |= (s1_sh[96u + i] << i);
            hi |= (uint(a_u8) << 16) | (uint(w_u8) << 24);
        }}
        ulong word = ulong(lo) | (ulong(hi) << 32);
        out_u64[(size_t(bh) * t_len + t) * 4u + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_encode_keys_defl128_batched_{profile.name}_gpu",
        input_names=["K", "positions", "slot_ids", "c_pre", "mus", "e0s", "s_heads", "r_base_pad_f16"],
        output_names=["out_u64"],
        header=header,
        source=source,
    )


def encode_keys_defl128_32b_batched_gpu(
    k_post_4d: mx.array,
    positions_2d_u32: mx.array,
    slot_ids_u32: mx.array,
    c_pre_f32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    *,
    profile: RoPEProfile = ROPE_LLAMA31_D128,
) -> mx.array:
    """Zero-CPU-sync batched 4D Metal GPU packer `[B_act, H_kv, T, 128]` -> `[B_act, H_kv, T, 4]` uint64."""
    _validate_profile_defl128(profile)
    k_c = mx.contiguous(k_post_4d)
    b_act, h_kv, t_len = int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2])
    if b_act == 0 or t_len == 0:
        return mx.zeros((b_act, h_kv, t_len, 4), dtype=mx.uint64)
    pos_c = _prepare_positions_2d_u32(positions_2d_u32, b_act, t_len)
    slots_c = mx.contiguous(slot_ids_u32.astype(mx.uint32))
    (out_u64,) = _build_encode_keys_defl128_batched_gpu_kernel(profile)(
        inputs=[k_c, pos_c, slots_c, c_pre_f32, mus_f32, e0s_f32, s_heads_f32, r_base_pad_f16],
        output_shapes=[(b_act, h_kv, t_len, 4)],
        output_dtypes=[mx.uint64],
        grid=(128, t_len, b_act * h_kv),
        threadgroup=(128, 1, 1),
    )
    return out_u64


@lru_cache(maxsize=32)
def _build_q_prep_defl240_batched_kernel(
    gqa_ratio: int,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    prefill_len: int = 2048,
    has_ref_mu: bool = False,
):
    """Batched `[B_act, H_q, 256]` query prep with O(1) Householder reflection and optional shared-prefix `ref_mu`."""
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + f"constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(240.0):.10f}f;\n"
        + _metal_rope_const_header(profile, pos_stride=1, p_split=0, prefill_len=prefill_len)
    )
    in_names = ["Q", "slot_ids", "mus", "e0s", "s_heads", "r_base_pad_f16", "c_pre"]
    if has_ref_mu:
        in_names.append("ref_mu")
        ref_mu_decl = """
    float p_ref = simd_sum(qv * float(ref_mu[size_t(kv_h) * 256u + tid]));
    threadgroup float sg_ref[8];
    if (lane == 0u) sg_ref[sg] = p_ref;
        """
        ref_mu_sum = """
    float q_ref = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) q_ref += sg_ref[s];
        """
        hist_shift_expr = "(q_mu + q_nope) - q_ref"
    else:
        ref_mu_decl = ""
        ref_mu_sum = ""
        hist_shift_expr = "-sh_mean_car_rot"

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint row_q = threadgroup_position_in_grid.y;
    const uint H_Q = uint(Q_shape[1]);
    const uint H_KV = H_Q / GQA;
    const uint bi = row_q / H_Q;
    const uint q_h = row_q % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot = uint(slot_ids[bi]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[256];
    threadgroup float q_refl_sh[256];
    threadgroup float rq_sh[256];
    threadgroup uint kidx_sh[256];
    threadgroup float sg_mu[8];
    threadgroup float sg_e0[8];
    threadgroup float sg_nope[8];
    threadgroup float sg_mx[8];
    threadgroup float sh_mean_car_rot;
    threadgroup float sh_alpha;

    float qv = float(Q[size_t(row_q) * 256u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t sh_head = size_t(slot) * H_KV + kv_h;
    const size_t h_base = sh_head * 256u;
    float c_val = float(c_pre[h_base + tid]);
    float e0_v = float(e0s[h_base + tid]);
    float p_mu   = simd_sum(qv * float(mus[h_base + tid]));
    float p_e0   = simd_sum(qv * e0_v);
    float p_nope = simd_sum((tid >= 64u) ? (qv * c_val) : 0.0f);
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
        sg_nope[sg] = p_nope;
    }}
{ref_mu_decl}

    if (tid < 32u) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + 32u];
        float ca = c_val;
        float cb = float(c_pre[h_base + tid + 32u]);
        float ap = metal::fma(qa, ca,  qb * cb);
        float bp = metal::fma(qb, ca, -qa * cb);
        const size_t ab_off = size_t(row_q) * 64u + tid * 2u;
        q_ab[ab_off + 0u] = ap;
        q_ab[ab_off + 1u] = bp;
        float2 mcs = ROPE_MEAN_CS_PREF[tid];
        float mc_tot = simd_sum(metal::fma(ap, mcs.x, bp * mcs.y));
        if (tid == 0u) sh_mean_car_rot = mc_tot;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        float q_e0_raw = sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3]
                       + sg_e0[4] + sg_e0[5] + sg_e0[6] + sg_e0[7];
        float e0_0 = float(e0s[h_base]);
        float t0 = (e0_0 >= 0.0f) ? -1.0f : 1.0f;
        sh_alpha = (q_e0_raw - t0 * q_sh[0]) / (1.0f + metal::abs(e0_0));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q_refl_sh[tid] = (tid == 0u) ? 0.0f : metal::fma(-sh_alpha, e0_v, qv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rq_val = 0.0f;
    if (tid < 240u) {{
        const size_t r_base = (size_t(kv_h) * 240u + tid) * 256u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 256u; j += 4u) {{
            half4 rv = *_as_f16x4(r_base_pad_f16 + r_base + j);
            acc = metal::fma(float(rv.x), q_refl_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_refl_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_refl_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_refl_sh[j + 3u], acc);
        }}
        rq_val = acc;
    }}
    rq_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu = 0.0f, q_nope = 0.0f, q0 = 0.0f, qmax = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {{
        q_mu   += sg_mu[s];
        q_nope += sg_nope[s];
        q0     += sg_e0[s];
        qmax    = metal::max(qmax, sg_mx[s]);
    }}
{ref_mu_sum}
    float sh = s_heads[sh_head];
    q0 *= sh;

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_M * sh;
        if (tid < 240u) {{
            int ki = int(metal::floor((rq_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        const size_t qm_off = size_t(row_q) * 4u;
        q_meta[qm_off + 0u] = q_mu + q_nope;
        q_meta[qm_off + 1u] = q0;
        q_meta[qm_off + 2u] = q_scale;
        q_meta[qm_off + 3u] = {hist_shift_expr};
    }}
    if (tid < 16u) {{
        uint b = tid >> 2;
        uint w = tid & 3u;
        uint base = w * 64u;
        uint lim = (w == 3u) ? 48u : 64u;
        ulong word = 0ULL;
        for (uint i = 0u; i < lim; ++i) {{
            word |= (ulong((kidx_sh[base + i] >> b) & 1u) << i);
        }}
        q_planes[size_t(row_q) * 16u + tid] = word;
    }}
    """
    ref_tag = "_refmu" if has_ref_mu else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_q_prep_defl240_batched_{profile.name}_gqa{gqa_ratio}_p{prefill_len}{ref_tag}",
        input_names=in_names,
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_prep_defl240_batched_metal(
    q_3d: mx.array,
    slot_ids_u32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    c_pre_f32: mx.array,
    *,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    prefill_len: int = 2048,
    ref_mu_f32: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Batched `[B_act, H_q, 256]` query prep -> `(q_planes [B,H_q,16], q_meta [B,H_q,4], q_ab [B,H_q,64])`."""
    _validate_profile_defl240(profile)
    q_c = mx.contiguous(q_3d)
    b_act, h_q = int(q_c.shape[0]), int(q_c.shape[1])
    if b_act == 0:
        return (
            mx.zeros((0, h_q, 16), dtype=mx.uint64),
            mx.zeros((0, h_q, 4), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0, h_q, 64), dtype=mx.float32),  # guard: allow-fp32
        )
    h_kv = int(r_base_pad_f16.shape[0])
    gqa = h_q // h_kv
    has_ref = ref_mu_f32 is not None
    kern = _build_q_prep_defl240_batched_kernel(gqa, profile, prefill_len=prefill_len, has_ref_mu=has_ref)
    inputs = [
        q_c,
        mx.contiguous(slot_ids_u32.astype(mx.uint32)),
        mus_f32,
        e0s_f32,
        s_heads_f32,
        r_base_pad_f16,
        c_pre_f32,
    ]
    if ref_mu_f32 is not None:
        inputs.append(mx.contiguous(ref_mu_f32.astype(mx.float32)))  # guard: allow-fp32
    return kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(b_act, h_q, 16), (b_act, h_q, 4), (b_act, h_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(256, b_act * h_q, 1),
        threadgroup=(256, 1, 1),
    )


@lru_cache(maxsize=32)
def _build_q_prep_defl128_batched_kernel(
    gqa_ratio: int,
    profile: RoPEProfile = ROPE_LLAMA31_D128,
    prefill_len: int = 2048,
    has_ref_mu: bool = False,
):
    """Batched `[B_act, H_q, 128]` query prep (32-pair or 64-pair RoPE) with O(1) Householder reflection."""
    n_pairs = profile.n_pairs
    rot_dims = 2 * n_pairs
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + f"constant constexpr float LAM0 = {LAM0_D128:.10f}f;\n"
        + f"constant constexpr float MU1  = {MU1_D128:.10f}f;\n"
        + f"constant constexpr float INV_SQRT_127 = {1.0 / math.sqrt(127.0):.10f}f;\n"
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + _metal_rope_const_header(profile, pos_stride=1, p_split=0, prefill_len=prefill_len)
    )
    in_names = ["Q", "slot_ids", "mus", "e0s", "s_heads", "r_base_pad_f16", "c_pre"]
    if has_ref_mu:
        in_names.append("ref_mu")
        ref_mu_decl = """
    float p_ref = simd_sum(qv * float(ref_mu[size_t(kv_h) * 128u + tid]));
    threadgroup float sg_ref[4];
    if (lane == 0u) sg_ref[sg] = p_ref;
        """
        ref_mu_sum = "float q_ref = sg_ref[0] + sg_ref[1] + sg_ref[2] + sg_ref[3];"
        hist_shift_expr = "(q_mu + q_nope) - q_ref"
    else:
        ref_mu_decl = ""
        ref_mu_sum = ""
        hist_shift_expr = "-sh_mean_car_rot"

    mc_reduce = (
        "if (lane == 0u) sg_mc[sg] = mc_tot;"
        if n_pairs == 64
        else "if (tid == 0u) { sg_mc[0] = mc_tot; sg_mc[1] = 0.0f; }"
    )

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint N_PAIRS = {n_pairs}u;
    constexpr uint ROT_DIMS = {rot_dims}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint row_q = threadgroup_position_in_grid.y;
    const uint H_Q = uint(Q_shape[1]);
    const uint H_KV = H_Q / GQA;
    const uint bi = row_q / H_Q;
    const uint q_h = row_q % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot = uint(slot_ids[bi]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[128];
    threadgroup float q_refl_sh[128];
    threadgroup float qt_sh[128];
    threadgroup uint kidx_sh[128];
    threadgroup float sg_mu[4];
    threadgroup float sg_e0[4];
    threadgroup float sg_nope[4];
    threadgroup float sg_mx[4];
    threadgroup float sg_mc[2];
    threadgroup float sh_mean_car_rot;
    threadgroup float sh_alpha;

    float qv = float(Q[size_t(row_q) * 128u + tid]);
    q_sh[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t sh_head = size_t(slot) * H_KV + kv_h;
    const size_t h_base = sh_head * 128u;
    float c_val = float(c_pre[h_base + tid]);
    float e0_v = float(e0s[h_base + tid]);
    float p_mu   = simd_sum(qv * float(mus[h_base + tid]));
    float p_e0   = simd_sum(qv * e0_v);
    float p_nope = simd_sum((tid >= ROT_DIMS) ? (qv * c_val) : 0.0f);
    if (lane == 0u) {{
        sg_mu[sg] = p_mu;
        sg_e0[sg] = p_e0;
        sg_nope[sg] = p_nope;
    }}
{ref_mu_decl}

    if (tid < N_PAIRS) {{
        float qa = q_sh[tid];
        float qb = q_sh[tid + N_PAIRS];
        float ca = c_val;
        float cb = float(c_pre[h_base + tid + N_PAIRS]);
        float ap = metal::fma(qa, ca,  qb * cb);
        float bp = metal::fma(qb, ca, -qa * cb);
        const size_t ab_off = size_t(row_q) * ROT_DIMS + tid * 2u;
        q_ab[ab_off + 0u] = ap;
        q_ab[ab_off + 1u] = bp;
        float2 mcs = ROPE_MEAN_CS_PREF[tid];
        float mc_tot = simd_sum(metal::fma(ap, mcs.x, bp * mcs.y));
        {mc_reduce}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        sh_mean_car_rot = sg_mc[0] + sg_mc[1];
        float q_e0_raw = sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3];
        float e0_0 = float(e0s[h_base]);
        float t0 = (e0_0 >= 0.0f) ? -1.0f : 1.0f;
        sh_alpha = (q_e0_raw - t0 * q_sh[0]) / (1.0f + metal::abs(e0_0));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q_refl_sh[tid] = (tid == 0u) ? 0.0f : metal::fma(-sh_alpha, e0_v, qv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rq_val = 0.0f;
    if (tid < 127u) {{
        const size_t r_base = (size_t(kv_h) * 127u + tid) * 128u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 128u; j += 4u) {{
            half4 rv = *_as_f16x4(r_base_pad_f16 + r_base + j);
            acc = metal::fma(float(rv.x), q_refl_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_refl_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_refl_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_refl_sh[j + 3u], acc);
        }}
        rq_val = acc * ((tid < 112u) ? LAM0 : MU1);
    }}
    qt_sh[tid] = rq_val;

    float mx_v = simd_max(metal::abs(rq_val));
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_mu   = sg_mu[0] + sg_mu[1] + sg_mu[2] + sg_mu[3];
    float q_nope = sg_nope[0] + sg_nope[1] + sg_nope[2] + sg_nope[3];
    float sh     = s_heads[sh_head];
    float q0     = (sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3]) * sh;
    float qmax   = metal::max(metal::max(sg_mx[0], sg_mx[1]), metal::max(sg_mx[2], sg_mx[3]));
{ref_mu_sum}

    uint k_idx = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / 15.0f;
        q_scale = delta * INV_SQRT_127 * sh;
        if (tid < 127u) {{
            int ki = int(metal::floor((qt_sh[tid] / delta + 15.0f) * 0.5f + 0.5f));
            k_idx = uint(clamp(ki, 0, 15));
        }}
    }}
    kidx_sh[tid] = k_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        const size_t qm_off = size_t(row_q) * 4u;
        q_meta[qm_off + 0u] = q_mu + q_nope;
        q_meta[qm_off + 1u] = q0;
        q_meta[qm_off + 2u] = q_scale;
        q_meta[qm_off + 3u] = {hist_shift_expr};
    }}
    if (tid < 4u) {{
        ulong q_lo = 0ULL;
        ulong q_hi = 0ULL;
        #pragma unroll
        for (uint i = 0u; i < 64u; ++i) q_lo |= (ulong((kidx_sh[i] >> tid) & 1u) << i);
        #pragma unroll
        for (uint i = 0u; i < 63u; ++i) q_hi |= (ulong((kidx_sh[64u + i] >> tid) & 1u) << i);
        const size_t qp_off = size_t(row_q) * 12u;
        q_planes[qp_off + tid]      = q_lo;
        q_planes[qp_off + 4u + tid] = q_hi;
        q_planes[qp_off + 8u + tid] = q_hi & MASK48;
    }}
    """
    ref_tag = "_refmu" if has_ref_mu else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_q_prep_defl128_batched_{profile.name}_gqa{gqa_ratio}_p{prefill_len}{ref_tag}",
        input_names=in_names,
        output_names=["q_planes", "q_meta", "q_ab"],
        header=header,
        source=source,
    )


def q_prep_defl128_batched_metal(
    q_3d: mx.array,
    slot_ids_u32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    c_pre_f32: mx.array,
    *,
    profile: RoPEProfile = ROPE_LLAMA31_D128,
    prefill_len: int = 2048,
    ref_mu_f32: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Batched `[B_act, H_q, 128]` query prep -> `(q_planes [B,H_q,12], q_meta [B,H_q,4], q_ab [B,H_q,2*n_pairs])`."""
    _validate_profile_defl128(profile)
    q_c = mx.contiguous(q_3d)
    b_act, h_q = int(q_c.shape[0]), int(q_c.shape[1])
    if b_act == 0:
        return (
            mx.zeros((0, h_q, 12), dtype=mx.uint64),
            mx.zeros((0, h_q, 4), dtype=mx.float32),  # guard: allow-fp32
            mx.zeros((0, h_q, 2 * profile.n_pairs), dtype=mx.float32),  # guard: allow-fp32
        )
    h_kv = int(r_base_pad_f16.shape[0])
    gqa = h_q // h_kv
    has_ref = ref_mu_f32 is not None
    kern = _build_q_prep_defl128_batched_kernel(gqa, profile, prefill_len=prefill_len, has_ref_mu=has_ref)
    inputs = [
        q_c,
        mx.contiguous(slot_ids_u32.astype(mx.uint32)),
        mus_f32,
        e0s_f32,
        s_heads_f32,
        r_base_pad_f16,
        c_pre_f32,
    ]
    if ref_mu_f32 is not None:
        inputs.append(mx.contiguous(ref_mu_f32.astype(mx.float32)))  # guard: allow-fp32
    return kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(b_act, h_q, 12), (b_act, h_q, 4), (b_act, h_q, 2 * profile.n_pairs)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(128, b_act * h_q, 1),
        threadgroup=(128, 1, 1),
    )


@lru_cache(maxsize=64)
def _build_score_composed_defl240_kernel(
    gqa_ratio: int,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    variant: Literal["spectral_split", "positions", "rope_cs"] = "spectral_split",
    pos_stride: int = 1,
):
    """Batched 4D Composed Carrier+Defl240 scorer (`inline 32-pair RoPE` vs `rope_cs` DRAM ref; `fs-qmbh`)."""
    p_split = profile.default_p_split(pos_stride) if variant == "spectral_split" else 0
    header = (
        metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + _metal_rope_const_header(profile, pos_stride=pos_stride, p_split=p_split)
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint H_KV = uint(keys_u64_shape[1]);
    const size_t L_CAP = size_t(keys_u64_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint start_idx = uint(start_idxs[bi]);
    const uint pos_offset = uint(pos_offsets[bi]);
    const uint max_out = uint(cfg[0]);
    const uint max_cap = (size_t(start_idx) < L_CAP) ? uint(min(L_CAP - size_t(start_idx), size_t(0xFFFFFFFFu))) : 0u;
    const uint valid_len = min(uint(valid_lens[bi]), min(max_out, max_cap));
    const uint tg_base_t = threadgroup_position_in_grid.x * 256u;
    const uint t = tg_base_t + tid;

    if (tg_base_t >= valid_len) {{
        if (t < max_out) {{
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {{
                scores[(size_t(bh) * GQA + g) * max_out + t] = -INFINITY;
            }}
        }}
        return;
    }}

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * 4u];
    const size_t q_base = size_t(bh) * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 4u) qm_sh[tid] = q_meta[size_t(bh) * GQA * 4u + tid];
    """

    epilogue = """
    if (t < eff_valid_len) {
        const ulong k3 = k.w & MASK48;
        const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            const uint qb = g * 16u;
            int acc = 0;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uint bb = qb + b * 4u;
                int p = int(metal::popcount(q_sh[bb + 0u] ^ k.x))
                      + int(metal::popcount(q_sh[bb + 1u] ^ k.y))
                      + int(metal::popcount(q_sh[bb + 2u] ^ k.z))
                      + int(metal::popcount(q_sh[bb + 3u] ^ k3));
                acc += (1 << b) * (240 - 2 * p);
            }
            scores[(size_t(bh) * GQA + g) * max_out + t] =
                car_fin[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * float(acc));
        }
    } else if (t < max_out) {
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            scores[(size_t(bh) * GQA + g) * max_out + t] = -INFINITY;
        }
    }
    """

    if variant == "spectral_split":
        if p_split > 0 and gqa_ratio % 4 == 0:
            n_v4 = gqa_ratio // 4
            sram_decl = "\n".join(
                f"    threadgroup float4 qa{v}_sh[P_SPLIT]; threadgroup float4 qb{v}_sh[P_SPLIT];"
                for v in range(n_v4)
            )
            sram_fill_lines = "\n".join(
                f"        qa{v}_sh[p] = float4(q_ab[b + {4 * v + 0}u * 64u], q_ab[b + {4 * v + 1}u * 64u], q_ab[b + {4 * v + 2}u * 64u], q_ab[b + {4 * v + 3}u * 64u]);\n"
                f"        qb{v}_sh[p] = float4(q_ab[b + {4 * v + 0}u * 64u + 1u], q_ab[b + {4 * v + 1}u * 64u + 1u], q_ab[b + {4 * v + 2}u * 64u + 1u], q_ab[b + {4 * v + 3}u * 64u + 1u]);"
                for v in range(n_v4)
            )
            sram_load = f"""    if (tid < P_SPLIT) {{
        uint p = tid;
        size_t b = size_t(bh) * GQA * 64u + p * 2u;
{sram_fill_lines}
    }}"""
            car_var = "car_arr"
            car_init = "\n".join(
                f"    float4 car{v} = float4(car_arr[{4 * v + 0}], car_arr[{4 * v + 1}], car_arr[{4 * v + 2}], car_arr[{4 * v + 3}]);"
                for v in range(n_v4)
            )
            car_fma = "\n".join(
                f"        car{v} = metal::fma(qa{v}_sh[p], c_p, metal::fma(qb{v}_sh[p], s_p, car{v}));"
                for v in range(n_v4)
            )
            car_unpack_elems = ", ".join(
                f"car{v}.{comp}" for v in range(n_v4) for comp in ("x", "y", "z", "w")
            )
            hi_loop = f"""{car_init}
    #pragma unroll
    for (uint p = 0u; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
{car_fma}
    }}
    const float car_fin[GQA] = {{{car_unpack_elems}}};"""
        elif p_split > 0:
            sram_decl = "    threadgroup float2 q_ab_hi_sh[GQA * P_SPLIT];"
            sram_load = """    if (tid < P_SPLIT) {
        for (uint g = 0u; g < GQA; ++g) {
            size_t b = (size_t(bh) * GQA + g) * 64u + tid * 2u;
            q_ab_hi_sh[g * P_SPLIT + tid] = float2(q_ab[b], q_ab[b + 1u]);
        }
    }"""
            car_var = "car_fin"
            hi_loop = """    #pragma unroll
    for (uint p = 0u; p < P_SPLIT; ++p) {
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float2 ab = q_ab_hi_sh[g * P_SPLIT + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }
    }"""
        else:
            sram_decl = ""
            sram_load = ""
            car_var = "car_fin"
            hi_loop = ""

        body = f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
{sram_decl}
{sram_load}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;
    const uint eff_valid_len = valid_len;
    const bool valid = (t < eff_valid_len);
    ulong4 k = ulong4(0ULL);
    if (valid) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph_i = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_base_mine);
    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const bool is_lo = (lane >= P_SPLIT);
    const float w_l = is_lo ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w2_l = -0.5f * w_l * w_l;
    const float w3_l = (-1.0f / 6.0f) * w_l * w_l * w_l;

    float {car_var}[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {{
        auto q_ab_g = _as_f32x2(q_ab + (size_t(bh) * GQA + g) * 64u);
        float2 ab = is_lo ? q_ab_g[lane] : float2(0.0f);
        float t0 = is_lo ? metal::fma(ab.x, c_base_mine,  ab.y * s_base_mine) : 0.0f;
        float t1 = is_lo ? metal::fma(ab.y, c_base_mine, -ab.x * s_base_mine) : 0.0f;
        float c0 = simd_sum(t0);
        float c1 = simd_sum(w_l * t1);
        float c2 = simd_sum(w2_l * t0);
        float c3 = simd_sum(w3_l * t1);
        {car_var}[g] = qm_sh[g * 4u + 0u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }}
{hi_loop}
{epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg"]
    elif variant == "positions":
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    auto q_ab_v2 = _as_f32x2(q_ab + size_t(bh) * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) car_fin[g] = qm_sh[g * 4u + 0u];
    const uint eff_valid_len = min(valid_len, uint(positions_shape[1]));
    if (t < eff_valid_len) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
        const uint pos_row = (positions_shape[0] == 1u) ? 0u : bi;
        const ulong pos_u = ulong(positions[size_t(pos_row) * size_t(positions_shape[1]) + t]);
        for (uint p = 0u; p < 32u; ++p) {{
            int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
            float c_p;
            float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {{
                float2 ab = q_ab_sh[g * 32u + p];
                car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
            }}
        }}
    }}
{epilogue}
        """
        in_names = [
            "q_planes", "q_meta", "q_ab", "keys_u64",
            "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg", "positions",
        ]
    else:
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    auto q_ab_v2 = _as_f32x2(q_ab + size_t(bh) * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) car_fin[g] = qm_sh[g * 4u + 0u];
    const uint eff_valid_len = min(valid_len, uint(rope_cs_shape[1]));
    if (t < eff_valid_len) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
        const uint rope_row = (rope_cs_shape[0] == 1u) ? 0u : bi;
        const size_t r_off = (size_t(rope_row) * size_t(rope_cs_shape[1]) + t) * 64u;
        for (uint p = 0u; p < 32u; ++p) {{
            float c_p = rope_cs[r_off + p];
            float s_p = rope_cs[r_off + 32u + p];
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {{
                float2 ab = q_ab_sh[g * 32u + p];
                car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
            }}
        }}
    }}
{epilogue}
        """
        in_names = [
            "q_planes", "q_meta", "q_ab", "keys_u64",
            "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg", "rope_cs",
        ]

    return mx.fast.metal_kernel(
        name=f"fast_shared_score_comp_defl240_{profile.name}_{variant}_gqa{gqa_ratio}_s{pos_stride}",
        input_names=in_names,
        output_names=["scores"],
        header=header,
        source=preload + body,
    )


def score_composed_defl240_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    *,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    start_idx: int = 0,
    out_len: int | None = None,
    pos_offset: int | None = None,
    pos_stride: int = 1,
    positions: mx.array | None = None,
    slot_ids: mx.array | Sequence[int] | None = None,
    valid_lens: mx.array | Sequence[int] | None = None,
    start_idxs: mx.array | Sequence[int] | None = None,
    pos_offsets: mx.array | Sequence[int] | None = None,
) -> mx.array:
    """Inline 32-pair RoPE Composed Carrier+Defl240 scorer (eliminates `B*L*64` FP32 `rope_cs` DRAM reads)."""
    _validate_profile_defl240(profile)
    squeeze_b = keys_u64.ndim == 3 and q_planes.ndim == 2
    k_4d = keys_u64[None, ...] if keys_u64.ndim == 3 else keys_u64
    qp_3d = q_planes[None, ...] if q_planes.ndim == 2 else q_planes
    qm_3d = q_meta[None, ...] if q_meta.ndim == 2 else q_meta
    qab_3d = q_ab[None, ...] if q_ab.ndim == 2 else q_ab
    b_slots, h_kv, l_cap = int(k_4d.shape[0]), int(k_4d.shape[1]), int(k_4d.shape[2])
    b_act, h_q = int(qp_3d.shape[0]), int(qp_3d.shape[1])
    gqa = h_q // h_kv
    st_scalar = _reject_bool_scalar(start_idx, name="start_idx")
    if st_scalar < 0:
        raise ValueError(f"start_idx must be >= 0, got {st_scalar}")
    eff_out = (l_cap - st_scalar) if out_len is None else _reject_bool_scalar(out_len, name="out_len")
    if eff_out < 0:
        raise ValueError(f"out_len must be >= 0, got {eff_out}")
    eff_pos = st_scalar if pos_offset is None else _reject_bool_scalar(pos_offset, name="pos_offset")
    if eff_pos < 0:
        raise ValueError(f"pos_offset must be >= 0, got {eff_pos}")
    eff_stride = _reject_bool_scalar(pos_stride, name="pos_stride")
    if eff_stride <= 0:
        raise ValueError(f"pos_stride must be > 0, got {eff_stride}")
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    st_vals = (
        [st_scalar] * b_act
        if start_idxs is None
        else _validate_int_seq_nonneg(start_idxs, b_act, name="start_idxs", max_val=l_cap)
    )
    vl_vals = (
        [eff_out] * b_act
        if valid_lens is None
        else _validate_int_seq_nonneg(valid_lens, b_act, name="valid_lens", max_val=eff_out)
    )
    for bi, (st_b, vl_b) in enumerate(zip(st_vals, vl_vals)):
        if st_b > l_cap or (vl_b > 0 and st_b + vl_b > l_cap):
            raise ValueError(
                f"Batch row {bi}: start_idx ({st_b}) + valid_len ({vl_b}) exceeds keys_u64 capacity ({l_cap})"
            )
    if eff_out == 0 or b_act == 0:
        empty = mx.zeros((b_act, h_q, eff_out), dtype=mx.float32)  # guard: allow-fp32
        return empty[0] if squeeze_b else empty

    s_u32 = mx.array(slots, dtype=mx.uint32)
    st_u32 = mx.array(st_vals, dtype=mx.uint32)
    po_u32 = (
        mx.full((b_act,), eff_pos, dtype=mx.uint32)
        if pos_offsets is None
        else mx.array(_validate_int_seq_nonneg(pos_offsets, b_act, name="pos_offsets"), dtype=mx.uint32)
    )
    vl_u32 = mx.array(vl_vals, dtype=mx.uint32)
    cfg = mx.array([eff_out], dtype=mx.uint32)
    variant: Literal["spectral_split", "positions"] = "positions" if positions is not None else "spectral_split"
    kern = _build_score_composed_defl240_kernel(gqa, profile, variant=variant, pos_stride=eff_stride)
    inputs = [
        mx.contiguous(qp_3d),
        mx.contiguous(qm_3d),
        mx.contiguous(qab_3d),
        k_4d,
        s_u32,
        st_u32,
        po_u32,
        vl_u32,
        cfg,
    ]
    if positions is not None:
        inputs.append(_prepare_positions_2d_u32(positions, b_act, eff_out))
    n_tg = (eff_out + 255) // 256
    (out,) = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(b_act, h_q, eff_out)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 256, b_act * h_kv, 1),
        threadgroup=(256, 1, 1),
    )
    return out[0] if squeeze_b else out


def score_composed_defl240_rope_cs_ref(
    q_planes: mx.array,
    q_meta: mx.array,
    q_ab: mx.array,
    keys_u64: mx.array,
    rope_cs: mx.array,
    *,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    start_idx: int = 0,
    out_len: int | None = None,
    slot_ids: mx.array | Sequence[int] | None = None,
    valid_lens: mx.array | Sequence[int] | None = None,
    start_idxs: mx.array | Sequence[int] | None = None,
) -> mx.array:
    """Reference Composed Carrier+Defl240 Metal scorer reading explicit FP32 `rope_cs` (`[L, 64]` or `[B, L, 64]`)."""
    _validate_profile_defl240(profile)
    squeeze_b = keys_u64.ndim == 3 and q_planes.ndim == 2
    k_4d = keys_u64[None, ...] if keys_u64.ndim == 3 else keys_u64
    qp_3d = q_planes[None, ...] if q_planes.ndim == 2 else q_planes
    qm_3d = q_meta[None, ...] if q_meta.ndim == 2 else q_meta
    qab_3d = q_ab[None, ...] if q_ab.ndim == 2 else q_ab
    if rope_cs.ndim == 2:
        rcs_3d = rope_cs[None, ...]
    elif rope_cs.ndim == 3:
        rcs_3d = rope_cs
    else:
        raise ValueError(f"rope_cs must be 2D [L, 64] or 3D [B, L, 64], got shape {tuple(rope_cs.shape)}")
    b_slots, h_kv, l_cap = int(k_4d.shape[0]), int(k_4d.shape[1]), int(k_4d.shape[2])
    b_act, h_q = int(qp_3d.shape[0]), int(qp_3d.shape[1])
    gqa = h_q // h_kv
    st_scalar = _reject_bool_scalar(start_idx, name="start_idx")
    if st_scalar < 0:
        raise ValueError(f"start_idx must be >= 0, got {st_scalar}")
    eff_out = int(rcs_3d.shape[1]) if out_len is None else _reject_bool_scalar(out_len, name="out_len")
    if eff_out < 0:
        raise ValueError(f"out_len must be >= 0, got {eff_out}")
    if int(rcs_3d.shape[0]) not in (1, b_act) or int(rcs_3d.shape[2]) != 64:
        raise ValueError(f"Invalid rope_cs shape {tuple(rcs_3d.shape)} for b_act={b_act}")
    if eff_out > int(rcs_3d.shape[1]):
        raise ValueError(f"out_len ({eff_out}) exceeds rope_cs length ({int(rcs_3d.shape[1])})")
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    st_vals = (
        [st_scalar] * b_act
        if start_idxs is None
        else _validate_int_seq_nonneg(start_idxs, b_act, name="start_idxs", max_val=l_cap)
    )
    vl_vals = (
        [eff_out] * b_act
        if valid_lens is None
        else _validate_int_seq_nonneg(valid_lens, b_act, name="valid_lens", max_val=eff_out)
    )
    for bi, (st_b, vl_b) in enumerate(zip(st_vals, vl_vals)):
        if st_b > l_cap or (vl_b > 0 and st_b + vl_b > l_cap):
            raise ValueError(
                f"Batch row {bi}: start_idx ({st_b}) + valid_len ({vl_b}) exceeds keys_u64 capacity ({l_cap})"
            )
    if eff_out == 0 or b_act == 0:
        empty = mx.zeros((b_act, h_q, eff_out), dtype=mx.float32)  # guard: allow-fp32
        return empty[0] if squeeze_b else empty

    s_u32 = mx.array(slots, dtype=mx.uint32)
    st_u32 = mx.array(st_vals, dtype=mx.uint32)
    po_u32 = mx.zeros((b_act,), dtype=mx.uint32)
    vl_u32 = mx.array(vl_vals, dtype=mx.uint32)
    cfg = mx.array([eff_out], dtype=mx.uint32)
    kern = _build_score_composed_defl240_kernel(gqa, profile, variant="rope_cs", pos_stride=1)
    n_tg = (eff_out + 255) // 256
    (out,) = kern(  # guard: allow-fp32
        inputs=[
            mx.contiguous(qp_3d),
            mx.contiguous(qm_3d),
            mx.contiguous(qab_3d),
            k_4d,
            s_u32,
            st_u32,
            po_u32,
            vl_u32,
            cfg,
            mx.contiguous(rcs_3d.astype(mx.float32)),  # guard: allow-fp32
        ],
        output_shapes=[(b_act, h_q, eff_out)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 256, b_act * h_kv, 1),
        threadgroup=(256, 1, 1),
    )
    return out[0] if squeeze_b else out


@lru_cache(maxsize=64)
def _build_defl240_hist11_stage1_batched_kernel(
    gqa_ratio: int,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    variant: Literal["spectral_split", "positions"] = "spectral_split",
    pos_stride: int = 1,
):
    """Batched 4D `[B_slots, H_kv, L_cap, 4]` Defl240-Q4-32B Hist11 Stage-1 kernel with per-slot ragged masks."""
    p_split = profile.default_p_split(pos_stride)
    header = (
        metal_fp8_lut_header()
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
        + _metal_rope_const_header(profile, pos_stride=pos_stride, p_split=p_split)
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint H_KV = uint(keys_u64_shape[1]);
    const size_t L_CAP = size_t(keys_u64_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint start_idx = uint(start_idxs[bi]);
    const uint pos_offset = uint(pos_offsets[bi]);
    const uint max_out = uint(cfg[0]);
    const uint max_cap = (size_t(start_idx) < L_CAP) ? uint(min(L_CAP - size_t(start_idx), size_t(0xFFFFFFFFu))) : 0u;
    const uint valid_len = min(uint(valid_lens[bi]), min(max_out, max_cap));
    const uint tg_base_t = threadgroup_position_in_grid.x * 256u;
    if (tg_base_t >= valid_len) return;

    threadgroup ulong q_sh[GQA * 16u];
    threadgroup float qm_sh[GQA * 4u];
    threadgroup atomic_uint tg_hist[2048];
    const size_t q_base = size_t(bh) * GQA * 16u;
    for (uint i = tid; i < GQA * 16u; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 4u) qm_sh[tid] = q_meta[size_t(bh) * GQA * 4u + tid];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }}
    """
    epilogue = """
    if (valid) {
        const ulong k3 = k.w & MASK48;
        const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
        float kv_s = -INFINITY;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            const uint qb = g * 16u;
            int acc = 0;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uint bb = qb + b * 4u;
                int p = int(metal::popcount(q_sh[bb + 0u] ^ k.x))
                      + int(metal::popcount(q_sh[bb + 1u] ^ k.y))
                      + int(metal::popcount(q_sh[bb + 2u] ^ k.z))
                      + int(metal::popcount(q_sh[bb + 3u] ^ k3));
                acc += (1 << b) * (240 - 2 * p);
            }
            float s_g = car_fin[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * float(acc));
            kv_s = metal::max(kv_s, s_g);
        }
        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u;
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[size_t(bh) * max_out + t] = ord16;
        atomic_fetch_add_explicit(&tg_hist[uint(ord16 >> 5)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(bh) * 2048u);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
    }
    """
    if variant == "spectral_split":
        if p_split > 0 and gqa_ratio % 4 == 0:
            n_v4 = gqa_ratio // 4
            sram_decl = "\n".join(
                f"    threadgroup float4 qa{v}_sh[P_SPLIT]; threadgroup float4 qb{v}_sh[P_SPLIT];"
                for v in range(n_v4)
            )
            sram_fill_lines = "\n".join(
                f"        qa{v}_sh[p] = float4(q_ab[b + {4 * v + 0}u * 64u], q_ab[b + {4 * v + 1}u * 64u], q_ab[b + {4 * v + 2}u * 64u], q_ab[b + {4 * v + 3}u * 64u]);\n"
                f"        qb{v}_sh[p] = float4(q_ab[b + {4 * v + 0}u * 64u + 1u], q_ab[b + {4 * v + 1}u * 64u + 1u], q_ab[b + {4 * v + 2}u * 64u + 1u], q_ab[b + {4 * v + 3}u * 64u + 1u]);"
                for v in range(n_v4)
            )
            sram_load = f"""    if (tid < P_SPLIT) {{
        uint p = tid;
        size_t b = size_t(bh) * GQA * 64u + p * 2u;
{sram_fill_lines}
    }}"""
            car_var = "car_arr"
            car_init = "\n".join(
                f"    float4 car{v} = float4(car_arr[{4 * v + 0}], car_arr[{4 * v + 1}], car_arr[{4 * v + 2}], car_arr[{4 * v + 3}]);"
                for v in range(n_v4)
            )
            car_fma = "\n".join(
                f"        car{v} = metal::fma(qa{v}_sh[p], c_p, metal::fma(qb{v}_sh[p], s_p, car{v}));"
                for v in range(n_v4)
            )
            car_unpack_elems = ", ".join(
                f"car{v}.{comp}" for v in range(n_v4) for comp in ("x", "y", "z", "w")
            )
            hi_loop = f"""{car_init}
    #pragma unroll
    for (uint p = 0u; p < P_SPLIT; ++p) {{
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
{car_fma}
    }}
    const float car_fin[GQA] = {{{car_unpack_elems}}};"""
        elif p_split > 0:
            sram_decl = "    threadgroup float2 q_ab_hi_sh[GQA * P_SPLIT];"
            sram_load = """    if (tid < P_SPLIT) {
        for (uint g = 0u; g < GQA; ++g) {
            size_t b = (size_t(bh) * GQA + g) * 64u + tid * 2u;
            q_ab_hi_sh[g * P_SPLIT + tid] = float2(q_ab[b], q_ab[b + 1u]);
        }
    }"""
            car_var = "car_fin"
            hi_loop = """    #pragma unroll
    for (uint p = 0u; p < P_SPLIT; ++p) {
        float cb = simd_broadcast(c_base_mine, ushort(p));
        float sb = simd_broadcast(s_base_mine, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float2 ab = q_ab_hi_sh[g * P_SPLIT + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }
    }"""
        else:
            sram_decl = ""
            sram_load = ""
            car_var = "car_fin"
            hi_loop = ""

        body = f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
{sram_decl}
{sram_load}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tg_base_t + tid;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;
    const uint eff_valid_len = valid_len;
    const bool valid = (t < eff_valid_len);
    ulong4 k = ulong4(0ULL);
    if (valid) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph_i = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float c_base_mine;
    float s_base_mine = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_base_mine);
    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const bool is_lo = (lane >= P_SPLIT);
    const float w_l = is_lo ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w2_l = -0.5f * w_l * w_l;
    const float w3_l = (-1.0f / 6.0f) * w_l * w_l * w_l;

    float {car_var}[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {{
        auto q_ab_g = _as_f32x2(q_ab + (size_t(bh) * GQA + g) * 64u);
        float2 ab = is_lo ? q_ab_g[lane] : float2(0.0f);
        float t0 = is_lo ? metal::fma(ab.x, c_base_mine,  ab.y * s_base_mine) : 0.0f;
        float t1 = is_lo ? metal::fma(ab.y, c_base_mine, -ab.x * s_base_mine) : 0.0f;
        float c0 = simd_sum(t0);
        float c1 = simd_sum(w_l * t1);
        float c2 = simd_sum(w2_l * t0);
        float c3 = simd_sum(w3_l * t1);
        {car_var}[g] = qm_sh[g * 4u + 3u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }}
{hi_loop}
{epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg"]
    else:
        body = f"""
    threadgroup float2 q_ab_sh[GQA * 32u];
    auto q_ab_v2 = _as_f32x2(q_ab + size_t(bh) * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tg_base_t + tid;
    const uint pos_lim = min(valid_len, uint(positions_shape[1]));
    const bool valid = (t < pos_lim);
    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) car_fin[g] = qm_sh[g * 4u + 3u];
    if (valid) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
        const uint pos_row = (positions_shape[0] == 1u) ? 0u : bi;
        const ulong pos_u = ulong(positions[size_t(pos_row) * size_t(positions_shape[1]) + t]);
        for (uint p = 0u; p < 32u; ++p) {{
            int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
            float c_p;
            float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {{
                float2 ab = q_ab_sh[g * 32u + p];
                car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
            }}
        }}
    }}
{epilogue}
        """
        in_names = [
            "q_planes", "q_meta", "q_ab", "keys_u64",
            "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg", "positions",
        ]

    return mx.fast.metal_kernel(
        name=f"fast_shared_defl240_batched_{profile.name}_{variant}_gqa{gqa_ratio}_hist11_s{pos_stride}",
        input_names=in_names,
        output_names=["kv_ord16", "hist"],
        header=header,
        source=preload + body,
    )


@lru_cache(maxsize=64)
def _build_defl128_hist11_stage1_batched_kernel(
    gqa_ratio: int,
    profile: RoPEProfile = ROPE_LLAMA31_D128,
    variant: Literal["spectral_split", "positions"] = "spectral_split",
    pos_stride: int = 1,
):
    """Batched 4D `[B_slots, H_kv, L_cap, 4]` `KeySketchDeflated32B` (`D=128`) Hist11 Stage-1 kernel."""
    n_pairs = profile.n_pairs
    rot_dims = 2 * n_pairs
    p_split = profile.default_p_split(pos_stride)
    header = (
        metal_fp8_lut_header()
        + _metal_rope_const_header(profile, pos_stride=pos_stride, p_split=p_split)
        + f"constant constexpr float LAM_RATIO = {LAM_RATIO_D128:.10f}f;\n"
        + "constant constexpr ulong MASK48 = 0x0000FFFFFFFFFFFFULL;\n"
    )
    preload = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint N_PAIRS = {n_pairs}u;
    constexpr uint ROT_DIMS = {rot_dims}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint H_KV = uint(keys_u64_shape[1]);
    const size_t L_CAP = size_t(keys_u64_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint start_idx = uint(start_idxs[bi]);
    const uint pos_offset = uint(pos_offsets[bi]);
    const uint max_out = uint(cfg[0]);
    const uint max_cap = (size_t(start_idx) < L_CAP) ? uint(min(L_CAP - size_t(start_idx), size_t(0xFFFFFFFFu))) : 0u;
    const uint valid_len = min(uint(valid_lens[bi]), min(max_out, max_cap));
    const uint tg_base_t = threadgroup_position_in_grid.x * 256u;
    if (tg_base_t >= valid_len) return;

    threadgroup ulong q_sh[GQA * 12u];
    threadgroup float qm_sh[GQA * 4u];
    threadgroup atomic_uint tg_hist[2048];
    const size_t q_base = size_t(bh) * GQA * 12u;
    for (uint i = tid; i < GQA * 12u; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 4u) qm_sh[tid] = q_meta[size_t(bh) * GQA * 4u + tid];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }}
    """
    epilogue = """
    if (valid) {
        const ulong k3 = k.w & MASK48;
        const float a_j = float(FP8_E4M3_LUT[(k.w >> 48) & 0xFFu]);
        const float w   = float(UFP8_E4M4_LUT[k.w >> 56]);
        float kv_s = -INFINITY;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            const uint qb = g * 12u;
            int acc0 = 0;
            int acc1 = 0;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                int p0 = int(metal::popcount(q_sh[qb + b] ^ k.x))
                       + int(metal::popcount(q_sh[qb + 4u + b] ^ k.y));
                int p1 = int(metal::popcount(q_sh[qb + b] ^ k.z))
                       + int(metal::popcount(q_sh[qb + 8u + b] ^ k3));
                acc0 += (1 << b) * (127 - 2 * p0);
                acc1 += (1 << b) * (112 - 2 * p1);
            }
            float ip = metal::fma(LAM_RATIO, float(acc1), float(acc0));
            float s_g = car_fin[g] + metal::fma(qm_sh[g * 4u + 1u], a_j, qm_sh[g * 4u + 2u] * w * ip);
            kv_s = metal::max(kv_s, s_g);
        }
        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u;
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[size_t(bh) * max_out + t] = ord16;
        atomic_fetch_add_explicit(&tg_hist[uint(ord16 >> 5)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(bh) * 2048u);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
    }
    """
    if variant == "spectral_split":
        hi_sram_decl = "    threadgroup float2 q_ab_hi_sh[GQA * P_SPLIT];" if p_split > 0 else ""
        hi_sram_load = (
            """    if (tid < P_SPLIT) {
        for (uint g = 0u; g < GQA; ++g) {
            size_t b = (size_t(bh) * GQA + g) * ROT_DIMS + tid * 2u;
            q_ab_hi_sh[g * P_SPLIT + tid] = float2(q_ab[b], q_ab[b + 1u]);
        }
    }"""
            if p_split > 0
            else ""
        )
        hi_loop = (
            """    #pragma unroll
    for (uint p = 0u; p < P_SPLIT; ++p) {
        float cb = simd_broadcast(cm0, ushort(p));
        float sb = simd_broadcast(sm0, ushort(p));
        float2 ph = ROPE_HI_PHASE_LUT[p * 32u + lane];
        float c_p = metal::fma(cb, ph.x, -sb * ph.y);
        float s_p = metal::fma(sb, ph.x,  cb * ph.y);
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float2 ab = q_ab_hi_sh[g * P_SPLIT + p];
            car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
        }
    }"""
            if p_split > 0
            else ""
        )
        if n_pairs == 64:
            lo_block = """
    int ph1 = int((two_pos_mid * ROPE_W_HALF_U64[lane + 32u]) >> 32);
    float cm1;
    float sm1 = metal::fast::sincos(float(ph1) * TWO_PI_OVER_2P32, cm1);
    const float w1 = ROPE_INV_FREQ[lane + 32u];
    const float w1_2 = -0.5f * w1 * w1;
    const float w1_3 = (-1.0f / 6.0f) * w1 * w1 * w1;
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        auto q_ab_g = _as_f32x2(q_ab + (size_t(bh) * GQA + g) * 128u);
        float2 ab0 = is_lo ? q_ab_g[lane] : float2(0.0f);
        float e0_0 = is_lo ? metal::fma(ab0.x, cm0,  ab0.y * sm0) : 0.0f;
        float e1_0 = is_lo ? metal::fma(ab0.y, cm0, -ab0.x * sm0) : 0.0f;
        float2 ab1 = q_ab_g[lane + 32u];
        float e0_1 = metal::fma(ab1.x, cm1,  ab1.y * sm1);
        float e1_1 = metal::fma(ab1.y, cm1, -ab1.x * sm1);
        float c0 = simd_sum(e0_0 + e0_1);
        float c1 = simd_sum(w0 * e1_0 + w1 * e1_1);
        float c2 = simd_sum(w0_2 * e0_0 + w1_2 * e0_1);
        float c3 = simd_sum(w0_3 * e1_0 + w1_3 * e1_1);
        car_fin[g] = qm_sh[g * 4u + 3u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }
            """
        else:
            lo_block = """
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        auto q_ab_g = _as_f32x2(q_ab + (size_t(bh) * GQA + g) * 64u);
        float2 ab0 = is_lo ? q_ab_g[lane] : float2(0.0f);
        float e0_0 = is_lo ? metal::fma(ab0.x, cm0,  ab0.y * sm0) : 0.0f;
        float e1_0 = is_lo ? metal::fma(ab0.y, cm0, -ab0.x * sm0) : 0.0f;
        float c0 = simd_sum(e0_0);
        float c1 = simd_sum(w0 * e1_0);
        float c2 = simd_sum(w0_2 * e0_0);
        float c3 = simd_sum(w0_3 * e1_0);
        car_fin[g] = qm_sh[g * 4u + 3u] + metal::fma(dl, metal::fma(dl, metal::fma(dl, c3, c2), c1), c0);
    }
            """
        body = f"""
    constexpr uint P_SPLIT = {p_split}u;
    constexpr uint POS_STRIDE = {pos_stride}u;
{hi_sram_decl}
{hi_sram_load}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tg_base_t + tid;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_base_t = t - lane;
    const uint eff_valid_len = valid_len;
    const bool valid = (t < eff_valid_len);
    ulong4 k = ulong4(0ULL);
    if (valid) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
    }}

    const ulong two_pos_mid = ulong(pos_offset + sg_base_t * POS_STRIDE) * 2ULL + 31ULL * ulong(POS_STRIDE);
    int ph0 = int((two_pos_mid * ROPE_W_HALF_U64[lane]) >> 32);
    float cm0;
    float sm0 = metal::fast::sincos(float(ph0) * TWO_PI_OVER_2P32, cm0);
    const float dl = (float(lane) - 15.5f) * float(POS_STRIDE);
    const bool is_lo = (lane >= P_SPLIT);
    const float w0 = is_lo ? ROPE_INV_FREQ[lane] : 0.0f;
    const float w0_2 = -0.5f * w0 * w0;
    const float w0_3 = (-1.0f / 6.0f) * w0 * w0 * w0;
{lo_block}
{hi_loop}
{epilogue}
        """
        in_names = ["q_planes", "q_meta", "q_ab", "keys_u64", "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg"]
    else:
        body = f"""
    threadgroup float2 q_ab_sh[GQA * N_PAIRS];
    auto q_ab_v2 = _as_f32x2(q_ab + size_t(bh) * GQA * ROT_DIMS);
    for (uint i = tid; i < GQA * N_PAIRS; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tg_base_t + tid;
    const uint pos_lim = min(valid_len, uint(positions_shape[1]));
    const bool valid = (t < pos_lim);
    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) car_fin[g] = qm_sh[g * 4u + 3u];
    if (valid) {{
        const size_t k_off = ((size_t(slot) * H_KV + kv_h) * L_CAP + size_t(start_idx + t)) * 4u;
        k = *_as_u64x4(keys_u64 + k_off);
        const uint pos_row = (positions_shape[0] == 1u) ? 0u : bi;
        const ulong pos_u = ulong(positions[size_t(pos_row) * size_t(positions_shape[1]) + t]);
        for (uint p = 0u; p < N_PAIRS; ++p) {{
            int ph_i = int((pos_u * ROPE_W_U64[p]) >> 32);
            float c_p;
            float s_p = metal::fast::sincos(float(ph_i) * TWO_PI_OVER_2P32, c_p);
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g) {{
                float2 ab = q_ab_sh[g * N_PAIRS + p];
                car_fin[g] = metal::fma(ab.x, c_p, metal::fma(ab.y, s_p, car_fin[g]));
            }}
        }}
    }}
{epilogue}
        """
        in_names = [
            "q_planes", "q_meta", "q_ab", "keys_u64",
            "slot_ids", "start_idxs", "pos_offsets", "valid_lens", "cfg", "positions",
        ]

    return mx.fast.metal_kernel(
        name=f"fast_shared_defl128_batched_{profile.name}_{variant}_gqa{gqa_ratio}_hist11_s{pos_stride}",
        input_names=in_names,
        output_names=["kv_ord16", "hist"],
        header=header,
        source=preload + body,
    )


@lru_cache(maxsize=16)
def _build_fp16_prefix_ord16_hist_kernel(gqa_ratio: int):
    """Fused GQA-max + FP16-ordered `ord16` + 2048-bin histogram for exact `1x` FP16/BF16 shared-prefix scores."""
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint H_KV = uint(cfg[0]);
    const uint B_ACT = uint(cfg[1]);
    const uint pre_mid = uint(cfg[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint valid_len = min(uint(pre_valid_lens[bi]), pre_mid);
    const uint tg_base_t = threadgroup_position_in_grid.x * 256u;
    if (tg_base_t >= valid_len) return;

    threadgroup atomic_uint tg_hist[2048];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tg_base_t + tid;
    if (t < valid_len) {{
        const size_t sc_base = (size_t(kv_h) * size_t(B_ACT) * GQA + size_t(bi) * GQA) * pre_mid + t;
        float kv_s = -INFINITY;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {{
            kv_s = metal::max(kv_s, float(pre_scores[sc_base + size_t(g) * pre_mid]));
        }}
        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u;
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[size_t(bh) * pre_mid + t] = ord16;
        atomic_fetch_add_explicit(&tg_hist[uint(ord16 >> 5)], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(bh) * 2048u);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_fp16_prefix_ord16_hist_gqa{gqa_ratio}",
        input_names=["pre_scores", "pre_valid_lens", "cfg"],
        output_names=["kv_ord16", "hist"],
        source=source,
    )


@lru_cache(maxsize=4)
def _build_hist11_compact_split_batched_kernel(two_zone: bool = False):
    """Batched ragged `Hist11Exact` Stage-2 compaction supporting single-zone & zero-copy two-zone prefix/suffix."""
    if two_zone:
        in_names = ["ord16_pre", "hist_pre", "ord16_suf", "hist_suf", "slot_lengths", "cfg"]
        h_kv_expr = "uint(hist_pre_shape[1])"
        hist_sum_code = """
    auto hp_row = hist_pre + size_t(bh) * 2048u;
    auto hs_row = hist_suf + size_t(bh) * 2048u;
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint b = 2047u - (tid * 8u + j);
        my_sum += hp_row[b] + hs_row[b];
    }
        """
        hist_bin_expr = "(hp_row[b] + hs_row[b])"
        ord_setup = """
    const uint pre_stride = uint(ord16_pre_shape[2]);
    const uint suf_stride = uint(ord16_suf_shape[2]);
    const uint eff_pre_mid = min(pre_mid, pre_stride);
    const uint max_ord_mid = eff_pre_mid + suf_stride;
    auto ord_pre_row = ord16_pre + size_t(bh) * pre_stride;
    auto ord_suf_row = ord16_suf + size_t(bh) * suf_stride;
        """
        ord_fetch = (
            "ushort v = (t_cur < eff_pre_mid) ? ord_pre_row[t_cur] "
            ": (((t_cur - eff_pre_mid) < suf_stride) ? ord_suf_row[t_cur - eff_pre_mid] : ushort(0u));"
        )
    else:
        in_names = ["kv_ord16", "hist", "slot_lengths", "cfg"]
        h_kv_expr = "uint(hist_shape[1])"
        hist_sum_code = """
    auto h_row = hist + size_t(bh) * 2048u;
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        my_sum += h_row[2047u - (tid * 8u + j)];
    }
        """
        hist_bin_expr = "h_row[b]"
        ord_setup = """
    const uint ord_stride = uint(kv_ord16_shape[2]);
    const uint max_ord_mid = ord_stride;
    auto ord_row = kv_ord16 + size_t(bh) * ord_stride;
        """
        ord_fetch = "ushort v = (t_cur < ord_stride) ? ord_row[t_cur] : ushort(0u);"

    source = f"""
    constexpr uint MAX_BND = {MAX_EXACT_BND}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint H_KV = {h_kv_expr};
    const uint bi = bh / H_KV;
    const uint L_b = uint(slot_lengths[bi]);
    const uint out_k = uint(cfg[0]);
    const uint n_sinks_cfg = uint(cfg[1]);
    const uint n_local_cfg = uint(cfg[2]);
    const uint pre_mid = uint(cfg[3]);
    const uint n_splits = max(1u, uint(cfg[4]));
    const uint strict_cap = max(1u, uint(cfg[5]));
    const uint bnd_cap = max(MAX_BND, uint(cfg[6]));
    const size_t s_row = size_t(bh) * n_splits + tg_id;

    if (L_b <= out_k) {{
        if (tg_id == 0u && tid == 0u) {{
            const size_t bm = size_t(bh) * 8u;
            bnd_meta[bm + 0u] = 0xFFFFFFFFu;
            bnd_meta[bm + 1u] = L_b;
            bnd_meta[bm + 2u] = 0u;
            bnd_meta[bm + 3u] = 0u;
            bnd_meta[bm + 4u] = 0u;
            bnd_meta[bm + 5u] = 0u;
            bnd_meta[bm + 6u] = 0u;
            bnd_meta[bm + 7u] = out_k;
        }}
        if (tid == 0u) {{
            split_cnt[s_row * 2u + 0u] = 0u;
            split_cnt[s_row * 2u + 1u] = 0u;
        }}
        return;
    }}

    const uint eff_sinks = min(n_sinks_cfg, min(L_b, out_k));
    const uint eff_local = min(n_local_cfg, min(L_b - eff_sinks, out_k - eff_sinks));
    const uint local_start = L_b - eff_local;
{ord_setup}
    const uint mid_len = min(local_start - eff_sinks, max_ord_mid);
    const uint k_mid = min(out_k - eff_sinks - eff_local, mid_len);

    const uint n_blk_total = (mid_len + 1023u) >> 10;
    const uint blk_per_split = (n_blk_total + n_splits - 1u) / n_splits;
    const uint blk_start = tg_id * blk_per_split;
    const uint blk_end = min(n_blk_total, blk_start + blk_per_split);

    if (tg_id > 0u && (k_mid == 0u || blk_start >= blk_end)) {{
        if (tid == 0u) {{
            split_cnt[s_row * 2u + 0u] = 0u;
            split_cnt[s_row * 2u + 1u] = 0u;
        }}
        return;
    }}
{hist_sum_code}

    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    threadgroup uint sh_nbnd;
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {{
        sh_bthresh = 2048u;
        sh_nstrict = 0u;
        sh_nbnd = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {{
        if (s < sg) tg_off += sg_sums[s];
    }}
    uint run = tg_off + sg_excl;
    if (k_mid > 0u && run < k_mid && (run + my_sum) >= k_mid) {{
        for (uint j = 0u; j < 8u; ++j) {{
            uint b = 2047u - (tid * 8u + j);
            uint v = {hist_bin_expr};
            uint nxt = run + v;
            if (run < k_mid && nxt >= k_mid) {{
                sh_bthresh = b;
                sh_nstrict = run;
                sh_nbnd = v;
                break;
            }}
            run = nxt;
        }}
    }}

    threadgroup uint tg_strict_idx[1024];
    threadgroup uint tg_bnd_idx[1024];
    threadgroup ushort tg_bnd_ord[1024];
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    if (tid == 0u) {{
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_thresh = sh_bthresh;
    const uint n_strict = sh_nstrict;
    const uint n_bnd_tot = sh_nbnd;
    const uint need_bnd = (k_mid > n_strict) ? (k_mid - n_strict) : 0u;
    const bool use_exact_bnd = (need_bnd > 0u && n_bnd_tot <= MAX_BND);

    if (tg_id == 0u && tid == 0u) {{
        const size_t bm = size_t(bh) * 8u;
        bnd_meta[bm + 0u] = n_strict;
        bnd_meta[bm + 1u] = need_bnd;
        bnd_meta[bm + 2u] = use_exact_bnd ? n_bnd_tot : 0u;
        bnd_meta[bm + 3u] = eff_sinks;
        bnd_meta[bm + 4u] = k_mid;
        bnd_meta[bm + 5u] = local_start;
        bnd_meta[bm + 6u] = eff_local;
        bnd_meta[bm + 7u] = out_k;
    }}

    const size_t sc_base = s_row * strict_cap;
    const size_t bc_base = s_row * bnd_cap;
    const uint bnd_lim = use_exact_bnd ? bnd_cap : min(need_bnd, bnd_cap);
    const bool fast_single_flush =
        (n_strict <= 1024u) && (use_exact_bnd ? (n_bnd_tot <= 1024u) : (need_bnd <= 1024u));
    uint out_sc = 0u;
    uint out_bc = 0u;

    if (k_mid > 0u && blk_start < blk_end) {{
        if (fast_single_flush) {{
            for (uint blk = blk_start; blk < blk_end; ++blk) {{
                const uint t_base = (blk << 10) + tid * 4u;
                if (t_base < mid_len) {{
                    const uint lim = min(4u, mid_len - t_base);
                    for (uint j = 0u; j < lim; ++j) {{
                        const uint t_cur = t_base + j;
                        {ord_fetch}
                        uint b = uint(v >> 5);
                        if (b > b_thresh) {{
                            uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                            if (s < 1024u) tg_strict_idx[s] = t_cur + eff_sinks;
                        }} else if (b == b_thresh && need_bnd > 0u) {{
                            if (use_exact_bnd || atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed) < bnd_lim) {{
                                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                                if (s < 1024u) {{
                                    tg_bnd_idx[s] = t_cur + eff_sinks;
                                    if (use_exact_bnd) tg_bnd_ord[s] = v;
                                }}
                            }}
                        }}
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            out_sc = min(atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed), min(1024u, strict_cap));
            out_bc = min(atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed), min(1024u, bnd_lim));
            for (uint i = tid; i < out_sc; i += 256u) {{
                split_strict[sc_base + i] = int(tg_strict_idx[i]);
            }}
            for (uint i = tid; i < out_bc; i += 256u) {{
                split_bnd_idx[bc_base + i] = int(tg_bnd_idx[i]);
                if (use_exact_bnd) split_bnd_ord[bc_base + i] = tg_bnd_ord[i];
            }}
        }} else {{
            for (uint blk = blk_start; blk < blk_end; ++blk) {{
                if (blk > blk_start) {{
                    if (tid == 0u) {{
                        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
                        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
                const uint t_base = (blk << 10) + tid * 4u;
                if (t_base < mid_len) {{
                    const uint lim = min(4u, mid_len - t_base);
                    for (uint j = 0u; j < lim; ++j) {{
                        const uint t_cur = t_base + j;
                        {ord_fetch}
                        uint b = uint(v >> 5);
                        if (b > b_thresh) {{
                            uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                            tg_strict_idx[s] = t_cur + eff_sinks;
                        }} else if (b == b_thresh && need_bnd > 0u && out_bc < bnd_lim) {{
                            uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                            tg_bnd_idx[s] = t_cur + eff_sinks;
                            if (use_exact_bnd) tg_bnd_ord[s] = v;
                        }}
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint n_sc = atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed);
                uint n_bc = atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed);
                uint take_sc = (out_sc < strict_cap) ? min(n_sc, strict_cap - out_sc) : 0u;
                for (uint i = tid; i < take_sc; i += 256u) {{
                    split_strict[sc_base + out_sc + i] = int(tg_strict_idx[i]);
                }}
                out_sc += take_sc;
                uint take_bc = (out_bc < bnd_lim) ? min(n_bc, bnd_lim - out_bc) : 0u;
                for (uint i = tid; i < take_bc; i += 256u) {{
                    split_bnd_idx[bc_base + out_bc + i] = int(tg_bnd_idx[i]);
                    if (use_exact_bnd) split_bnd_ord[bc_base + out_bc + i] = tg_bnd_ord[i];
                }}
                out_bc += take_bc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}

    if (tid == 0u) {{
        split_cnt[s_row * 2u + 0u] = out_sc;
        split_cnt[s_row * 2u + 1u] = out_bc;
    }}
    """
    tag = "twozone" if two_zone else "single"
    return mx.fast.metal_kernel(
        name=f"fast_shared_hist11_compact_split_batched_{tag}",
        input_names=in_names,
        output_names=["split_strict", "split_bnd_idx", "split_bnd_ord", "split_cnt", "bnd_meta"],
        source=source,
    )


def _run_hist11_batched_finalize(
    b_act: int,
    h_kv: int,
    out_k: int,
    max_mid_len: int,
    slot_lengths_u32: mx.array,
    *,
    n_sinks: int,
    n_local: int,
    ord16_suf: mx.array,
    hist_suf: mx.array,
    ord16_pre: mx.array | None = None,
    hist_pre: mx.array | None = None,
    pre_mid: int = 0,
) -> mx.array:
    """Execute batched Hist11 Stage-2 compact + Stage-3 boundary tie-break -> `[B_act, H_kv, out_k]` int32."""
    bh = b_act * h_kv
    two_zone = ord16_pre is not None and hist_pre is not None and pre_mid > 0
    s2_k = _build_hist11_compact_split_batched_kernel(two_zone=two_zone)
    strict_cap = max(1, out_k)
    bnd_cap = max(MAX_EXACT_BND, out_k)
    n_splits = _choose_hist11_compact_splits(bh, max_mid_len, strict_cap, bnd_cap)
    cfg2 = mx.array(
        [out_k, n_sinks, n_local, pre_mid if two_zone else 0, n_splits, strict_cap, bnd_cap],
        dtype=mx.uint32,
    )
    s2_inputs = (
        [ord16_pre, hist_pre, ord16_suf, hist_suf, slot_lengths_u32, cfg2]
        if two_zone
        else [ord16_suf, hist_suf, slot_lengths_u32, cfg2]
    )
    split_strict, split_bnd_idx, split_bnd_ord, split_cnt, bnd_meta = s2_k(
        inputs=s2_inputs,
        output_shapes=[
            (bh, n_splits, strict_cap),
            (bh, n_splits, bnd_cap),
            (bh, n_splits, bnd_cap),
            (bh, n_splits, 2),
            (bh, 8),
        ],
        output_dtypes=[mx.int32, mx.int32, mx.uint16, mx.uint32, mx.uint32],
        grid=(n_splits * 256, bh, 1),
        threadgroup=(256, 1, 1),
    )
    s3_k = _build_hist11_bnd_finalize_kernel()
    (surv_flat,) = s3_k(
        inputs=[split_strict, split_bnd_idx, split_bnd_ord, split_cnt, bnd_meta],
        output_shapes=[(bh, out_k)],
        output_dtypes=[mx.int32],
        grid=(256, bh, 1),
        threadgroup=(256, 1, 1),
    )
    return surv_flat.reshape(b_act, h_kv, out_k)


def _score_fp16_shared_prefix_hist11(
    q_3d: mx.array,
    k_prefix_centered: mx.array,
    pre_valid_lens_u32: mx.array,
    *,
    n_sinks: int,
    pre_mid: int,
) -> tuple[mx.array, mx.array]:
    """Compute exact centered FP16/BF16 shared-prefix GEMM scores -> `(ord16_pre, hist_pre)` in O(1) prefix RAM."""
    b_act, h_q, d = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    h_kv = int(k_prefix_centered.shape[0])
    gqa = h_q // h_kv
    k_mid = k_prefix_centered[:, n_sinks : n_sinks + pre_mid, :]  # [H_kv, pre_mid, D]
    q_h_bg_d = mx.transpose(q_3d.reshape(b_act, h_kv, gqa, d), (1, 0, 2, 3)).reshape(h_kv, b_act * gqa, d)
    sc_dt = k_mid.dtype if k_mid.dtype in (mx.float16, mx.bfloat16) else mx.float32  # guard: allow-fp32
    pre_scores = mx.contiguous(mx.matmul(q_h_bg_d.astype(sc_dt), mx.swapaxes(k_mid.astype(sc_dt), -1, -2)))
    cfg = mx.array([h_kv, b_act, pre_mid], dtype=mx.uint32)
    n_tg = max(1, (pre_mid + 255) // 256)
    kern = _build_fp16_prefix_ord16_hist_kernel(gqa)
    ord16_pre, hist_pre = kern(
        inputs=[pre_scores, pre_valid_lens_u32, cfg],
        output_shapes=[(b_act, h_kv, pre_mid), (b_act, h_kv, 2048)],
        output_dtypes=[mx.uint16, mx.uint32],
        grid=(n_tg * 256, b_act * h_kv, 1),
        threadgroup=(256, 1, 1),
        init_value=0,
    )
    return ord16_pre, hist_pre


def hist11_exact_shortlist_defl240_batched(
    q_3d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    c_pre_f32: mx.array,
    keys_u64_4d: mx.array,
    *,
    slot_lengths: Sequence[int] | np.ndarray,
    slot_ids: Sequence[int] | np.ndarray | None = None,
    k_total: int = 512,
    n_sinks: int = 16,
    n_local: int = 128,
    profile: RoPEProfile = ROPE_QWEN35_D256,
    positions: mx.array | None = None,
    shared_prefix_len: int = 0,
    shared_prefix_k_centered: mx.array | None = None,
    shared_prefix_mu_post: mx.array | None = None,
    shared_prefix_u64: mx.array | None = None,
    shared_prefix_cal: dict[str, Any] | None = None,
) -> mx.array:
    """Batched 4D `Hist11Exact` shortlist (`[B_act, H_kv, out_k]` int32) for `Defl240-Q4-32B` (`D=256`)."""
    _validate_profile_defl240(profile)
    eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
    b_act, h_q = int(q_3d.shape[0]), int(q_3d.shape[1])
    b_slots, h_kv, l_cap = int(keys_u64_4d.shape[0]), int(keys_u64_4d.shape[1]), int(keys_u64_4d.shape[2])
    gqa = h_q // h_kv
    l_pre = _reject_bool_scalar(shared_prefix_len, name="shared_prefix_len")
    if l_pre < 0:
        raise ValueError(f"shared_prefix_len must be >= 0, got {l_pre}")
    if shared_prefix_u64 is not None and shared_prefix_cal is None:
        raise ValueError("shared_prefix_u64 requires shared_prefix_cal to be provided")
    pre_mid = max(0, l_pre - eff_ns) if l_pre > 0 else 0
    has_pre_buf = shared_prefix_k_centered is not None or shared_prefix_u64 is not None
    if pre_mid > 0 and not has_pre_buf:
        raise ValueError(
            f"shared_prefix_len ({l_pre}) > n_sinks ({eff_ns}) requires shared_prefix_k_centered or shared_prefix_u64"
        )
    lens_list = _validate_int_seq_nonneg(slot_lengths, b_act, name="slot_lengths")
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    lens_np = np.array(lens_list, dtype=np.int32)
    max_l = int(np.max(lens_np)) if b_act > 0 else 0
    if b_act == 0 or max_l == 0:
        return mx.zeros((b_act, h_kv, 0), dtype=mx.int32)

    out_k = min(eff_k, max_l)
    if max_l <= eff_k:
        idx = mx.arange(out_k, dtype=mx.int32)[None, None, :]
        lens_mx = mx.array(lens_np, dtype=mx.int32)[:, None, None]
        return mx.broadcast_to(mx.where(idx < lens_mx, idx, mx.array(-1, dtype=mx.int32)), (b_act, h_kv, out_k))

    slots_u32 = mx.array(slots, dtype=mx.uint32)
    lens_u32 = mx.array(lens_np.astype(np.uint32), dtype=mx.uint32)

    mid_lens_np = np.where(lens_np > out_k, np.maximum(0, lens_np - eff_ns - eff_nl), 0).astype(np.uint32)
    max_mid_len = int(np.max(mid_lens_np))

    has_two_zone = pre_mid > 0
    if has_two_zone:
        pre_cap = (
            int(shared_prefix_k_centered.shape[1])
            if shared_prefix_k_centered is not None
            else int(shared_prefix_u64.shape[2])  # type: ignore[union-attr]
        )
        if l_pre > pre_cap:
            raise ValueError(f"shared_prefix_len ({l_pre}) exceeds shared prefix buffer capacity ({pre_cap})")
    ref_mu = shared_prefix_mu_post if has_two_zone else None

    if has_two_zone:
        pre_valid_np = np.minimum(mid_lens_np, np.uint32(pre_mid))
        suf_valid_np = np.where(mid_lens_np > pre_mid, mid_lens_np - np.uint32(pre_mid), np.uint32(0))
        start_suf_np = np.zeros((b_act,), dtype=np.uint32)
        pos_suf_np = np.full((b_act,), np.uint32(l_pre), dtype=np.uint32)
    else:
        suf_valid_np = mid_lens_np
        start_suf_np = np.full((b_act,), np.uint32(max(0, eff_ns - l_pre)), dtype=np.uint32)
        pos_suf_np = np.full((b_act,), np.uint32(eff_ns), dtype=np.uint32)

    for bi in range(b_act):
        sv = int(suf_valid_np[bi])
        if sv > 0 and int(start_suf_np[bi]) + sv > l_cap:
            raise ValueError(
                f"Batch row {bi}: suffix middle range [{int(start_suf_np[bi])}, {int(start_suf_np[bi]) + sv}) "
                f"exceeds keys_u64_4d capacity ({l_cap})"
            )

    if has_two_zone:
        pre_valid_u32 = mx.array(pre_valid_np, dtype=mx.uint32)
        if shared_prefix_k_centered is not None:
            ord16_pre, hist_pre = _score_fp16_shared_prefix_hist11(
                q_3d, shared_prefix_k_centered, pre_valid_u32, n_sinks=eff_ns, pre_mid=pre_mid
            )
        else:
            if shared_prefix_u64 is None or shared_prefix_cal is None:
                raise ValueError("shared_prefix_u64 and shared_prefix_cal are required for sketched shared prefix")
            zero_slots = mx.zeros((b_act,), dtype=mx.uint32)
            qp_pre, qm_pre, qab_pre = q_prep_defl240_batched_metal(
                q_3d,
                zero_slots,
                shared_prefix_cal["mus_4d"],
                shared_prefix_cal["e0s_4d"],
                shared_prefix_cal["s_heads_3d"],
                shared_prefix_cal["r_base_pad_f16"],
                shared_prefix_cal["c_pre_4d"],
                profile=profile,
                ref_mu_f32=ref_mu,
            )
            s1_pre = _build_defl240_hist11_stage1_batched_kernel(gqa, profile, variant="spectral_split")
            n_tg_pre = max(1, (pre_mid + 255) // 256)
            ord16_pre, hist_pre = s1_pre(
                inputs=[
                    qp_pre, qm_pre, qab_pre, shared_prefix_u64,
                    zero_slots,
                    mx.full((b_act,), eff_ns, dtype=mx.uint32),
                    mx.full((b_act,), eff_ns, dtype=mx.uint32),
                    pre_valid_u32,
                    mx.array([pre_mid], dtype=mx.uint32),
                ],
                output_shapes=[(b_act, h_kv, pre_mid), (b_act, h_kv, 2048)],
                output_dtypes=[mx.uint16, mx.uint32],
                grid=(n_tg_pre * 256, b_act * h_kv, 1),
                threadgroup=(256, 1, 1),
                init_value=0,
            )
    else:
        ord16_pre, hist_pre = None, None

    max_suf_len = int(np.max(suf_valid_np)) if b_act > 0 else 0
    if max_suf_len > 0:
        qp_suf, qm_suf, qab_suf = q_prep_defl240_batched_metal(
            q_3d, slots_u32, mus_f32, e0s_f32, s_heads_f32, r_base_pad_f16, c_pre_f32,
            profile=profile, ref_mu_f32=ref_mu,
        )
        variant: Literal["spectral_split", "positions"] = "positions" if positions is not None else "spectral_split"
        s1_k = _build_defl240_hist11_stage1_batched_kernel(gqa, profile, variant=variant)
        s1_in: list[mx.array] = [
            qp_suf, qm_suf, qab_suf, keys_u64_4d,
            slots_u32,
            mx.array(start_suf_np, dtype=mx.uint32),
            mx.array(pos_suf_np, dtype=mx.uint32),
            mx.array(suf_valid_np, dtype=mx.uint32),
            mx.array([max_suf_len], dtype=mx.uint32),
        ]
        if positions is not None:
            s1_in.append(_prepare_positions_2d_u32(positions, b_act, max_suf_len))
        n_tg_suf = max(1, (max_suf_len + 255) // 256)
        ord16_suf, hist_suf = s1_k(
            inputs=s1_in,
            output_shapes=[(b_act, h_kv, max_suf_len), (b_act, h_kv, 2048)],
            output_dtypes=[mx.uint16, mx.uint32],
            grid=(n_tg_suf * 256, b_act * h_kv, 1),
            threadgroup=(256, 1, 1),
            init_value=0,
        )
    else:
        ord16_suf = mx.zeros((b_act, h_kv, 1), dtype=mx.uint16)
        hist_suf = mx.zeros((b_act, h_kv, 2048), dtype=mx.uint32)

    return _run_hist11_batched_finalize(
        b_act, h_kv, out_k, max_mid_len, lens_u32,
        n_sinks=eff_ns, n_local=eff_nl,
        ord16_suf=ord16_suf, hist_suf=hist_suf,
        ord16_pre=ord16_pre, hist_pre=hist_pre,
        pre_mid=pre_mid if has_two_zone else 0,
    )


def hist11_exact_shortlist_defl128_batched(
    q_3d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    c_pre_f32: mx.array,
    keys_u64_4d: mx.array,
    *,
    slot_lengths: Sequence[int] | np.ndarray,
    slot_ids: Sequence[int] | np.ndarray | None = None,
    k_total: int = 512,
    n_sinks: int = 16,
    n_local: int = 128,
    profile: RoPEProfile = ROPE_LLAMA31_D128,
    positions: mx.array | None = None,
    shared_prefix_len: int = 0,
    shared_prefix_k_centered: mx.array | None = None,
    shared_prefix_mu_post: mx.array | None = None,
    shared_prefix_u64: mx.array | None = None,
    shared_prefix_cal: dict[str, Any] | None = None,
) -> mx.array:
    """Batched 4D `Hist11Exact` shortlist (`[B_act, H_kv, out_k]` int32) for `KeySketchDeflated32B` (`D=128`)."""
    _validate_profile_defl128(profile)
    eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
    b_act, h_q = int(q_3d.shape[0]), int(q_3d.shape[1])
    b_slots, h_kv, l_cap = int(keys_u64_4d.shape[0]), int(keys_u64_4d.shape[1]), int(keys_u64_4d.shape[2])
    gqa = h_q // h_kv
    l_pre = _reject_bool_scalar(shared_prefix_len, name="shared_prefix_len")
    if l_pre < 0:
        raise ValueError(f"shared_prefix_len must be >= 0, got {l_pre}")
    if shared_prefix_u64 is not None and shared_prefix_cal is None:
        raise ValueError("shared_prefix_u64 requires shared_prefix_cal to be provided")
    pre_mid = max(0, l_pre - eff_ns) if l_pre > 0 else 0
    has_pre_buf = shared_prefix_k_centered is not None or shared_prefix_u64 is not None
    if pre_mid > 0 and not has_pre_buf:
        raise ValueError(
            f"shared_prefix_len ({l_pre}) > n_sinks ({eff_ns}) requires shared_prefix_k_centered or shared_prefix_u64"
        )
    lens_list = _validate_int_seq_nonneg(slot_lengths, b_act, name="slot_lengths")
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    lens_np = np.array(lens_list, dtype=np.int32)
    max_l = int(np.max(lens_np)) if b_act > 0 else 0
    if b_act == 0 or max_l == 0:
        return mx.zeros((b_act, h_kv, 0), dtype=mx.int32)

    out_k = min(eff_k, max_l)
    if max_l <= eff_k:
        idx = mx.arange(out_k, dtype=mx.int32)[None, None, :]
        lens_mx = mx.array(lens_np, dtype=mx.int32)[:, None, None]
        return mx.broadcast_to(mx.where(idx < lens_mx, idx, mx.array(-1, dtype=mx.int32)), (b_act, h_kv, out_k))

    slots_u32 = mx.array(slots, dtype=mx.uint32)
    lens_u32 = mx.array(lens_np.astype(np.uint32), dtype=mx.uint32)

    mid_lens_np = np.where(lens_np > out_k, np.maximum(0, lens_np - eff_ns - eff_nl), 0).astype(np.uint32)
    max_mid_len = int(np.max(mid_lens_np))

    has_two_zone = pre_mid > 0
    if has_two_zone:
        pre_cap = (
            int(shared_prefix_k_centered.shape[1])
            if shared_prefix_k_centered is not None
            else int(shared_prefix_u64.shape[2])  # type: ignore[union-attr]
        )
        if l_pre > pre_cap:
            raise ValueError(f"shared_prefix_len ({l_pre}) exceeds shared prefix buffer capacity ({pre_cap})")
    ref_mu = shared_prefix_mu_post if has_two_zone else None

    if has_two_zone:
        pre_valid_np = np.minimum(mid_lens_np, np.uint32(pre_mid))
        suf_valid_np = np.where(mid_lens_np > pre_mid, mid_lens_np - np.uint32(pre_mid), np.uint32(0))
        start_suf_np = np.zeros((b_act,), dtype=np.uint32)
        pos_suf_np = np.full((b_act,), np.uint32(l_pre), dtype=np.uint32)
    else:
        suf_valid_np = mid_lens_np
        start_suf_np = np.full((b_act,), np.uint32(max(0, eff_ns - l_pre)), dtype=np.uint32)
        pos_suf_np = np.full((b_act,), np.uint32(eff_ns), dtype=np.uint32)

    for bi in range(b_act):
        sv = int(suf_valid_np[bi])
        if sv > 0 and int(start_suf_np[bi]) + sv > l_cap:
            raise ValueError(
                f"Batch row {bi}: suffix middle range [{int(start_suf_np[bi])}, {int(start_suf_np[bi]) + sv}) "
                f"exceeds keys_u64_4d capacity ({l_cap})"
            )

    if has_two_zone:
        pre_valid_u32 = mx.array(pre_valid_np, dtype=mx.uint32)
        if shared_prefix_k_centered is not None:
            ord16_pre, hist_pre = _score_fp16_shared_prefix_hist11(
                q_3d, shared_prefix_k_centered, pre_valid_u32, n_sinks=eff_ns, pre_mid=pre_mid
            )
        else:
            if shared_prefix_u64 is None or shared_prefix_cal is None:
                raise ValueError("shared_prefix_u64 and shared_prefix_cal are required for sketched shared prefix")
            zero_slots = mx.zeros((b_act,), dtype=mx.uint32)
            qp_pre, qm_pre, qab_pre = q_prep_defl128_batched_metal(
                q_3d,
                zero_slots,
                shared_prefix_cal["mus_4d"],
                shared_prefix_cal["e0s_4d"],
                shared_prefix_cal["s_heads_3d"],
                shared_prefix_cal["r_base_pad_f16"],
                shared_prefix_cal["c_pre_4d"],
                profile=profile,
                ref_mu_f32=ref_mu,
            )
            s1_pre = _build_defl128_hist11_stage1_batched_kernel(gqa, profile, variant="spectral_split")
            n_tg_pre = max(1, (pre_mid + 255) // 256)
            ord16_pre, hist_pre = s1_pre(
                inputs=[
                    qp_pre, qm_pre, qab_pre, shared_prefix_u64,
                    zero_slots,
                    mx.full((b_act,), eff_ns, dtype=mx.uint32),
                    mx.full((b_act,), eff_ns, dtype=mx.uint32),
                    pre_valid_u32,
                    mx.array([pre_mid], dtype=mx.uint32),
                ],
                output_shapes=[(b_act, h_kv, pre_mid), (b_act, h_kv, 2048)],
                output_dtypes=[mx.uint16, mx.uint32],
                grid=(n_tg_pre * 256, b_act * h_kv, 1),
                threadgroup=(256, 1, 1),
                init_value=0,
            )
    else:
        ord16_pre, hist_pre = None, None

    max_suf_len = int(np.max(suf_valid_np)) if b_act > 0 else 0
    if max_suf_len > 0:
        qp_suf, qm_suf, qab_suf = q_prep_defl128_batched_metal(
            q_3d, slots_u32, mus_f32, e0s_f32, s_heads_f32, r_base_pad_f16, c_pre_f32,
            profile=profile, ref_mu_f32=ref_mu,
        )
        variant: Literal["spectral_split", "positions"] = "positions" if positions is not None else "spectral_split"
        s1_k = _build_defl128_hist11_stage1_batched_kernel(gqa, profile, variant=variant)
        s1_in: list[mx.array] = [
            qp_suf, qm_suf, qab_suf, keys_u64_4d,
            slots_u32,
            mx.array(start_suf_np, dtype=mx.uint32),
            mx.array(pos_suf_np, dtype=mx.uint32),
            mx.array(suf_valid_np, dtype=mx.uint32),
            mx.array([max_suf_len], dtype=mx.uint32),
        ]
        if positions is not None:
            s1_in.append(_prepare_positions_2d_u32(positions, b_act, max_suf_len))
        n_tg_suf = max(1, (max_suf_len + 255) // 256)
        ord16_suf, hist_suf = s1_k(
            inputs=s1_in,
            output_shapes=[(b_act, h_kv, max_suf_len), (b_act, h_kv, 2048)],
            output_dtypes=[mx.uint16, mx.uint32],
            grid=(n_tg_suf * 256, b_act * h_kv, 1),
            threadgroup=(256, 1, 1),
            init_value=0,
        )
    else:
        ord16_suf = mx.zeros((b_act, h_kv, 1), dtype=mx.uint16)
        hist_suf = mx.zeros((b_act, h_kv, 2048), dtype=mx.uint32)

    return _run_hist11_batched_finalize(
        b_act, h_kv, out_k, max_mid_len, lens_u32,
        n_sinks=eff_ns, n_local=eff_nl,
        ord16_suf=ord16_suf, hist_suf=hist_suf,
        ord16_pre=ord16_pre, hist_pre=hist_pre,
        pre_mid=pre_mid if has_two_zone else 0,
    )


# ---------------------------------------------------------------------------
# 6C. Batched 4D Stage-2 Sparse Gather (`BF16`, `Q8`/`Q4-QuaRot` HT, `O(1)` Prefix)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_batched_kernel(
    head_dim: int,
    gqa_ratio: int,
    layout: Literal["th", "ht"],
    scale: float,
    num_splits: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D (`B_act >= 1`) zero-copy BF16 sparse-gather FlashDecoding (`D in {128,256,512}`, optional `1x` prefix)."""
    assert head_dim in (128, 256, 512)
    assert layout in ("th", "ht")
    elems = head_dim // 32
    n_sg = 4 if head_dim == 512 else 8
    in_names = ["Q", "K", "V", "survivors", "slot_ids"]
    if has_prefix:
        in_names.extend(["K_pre", "V_pre"])

    if layout == "th":
        addr_code = f"""
    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * {head_dim}u;
        """
        tok_addr_suf = f"slot_base + (size_t(suf_t) * H_KV + size_t(kv_h)) * {head_dim}u + d0"
        pre_addr_decl = f"const size_t L_PRE = size_t(K_pre_shape[1]);" if has_prefix else ""
        tok_addr_pre = f"(size_t(tok_u) * H_KV + size_t(kv_h)) * {head_dim}u + d0"
    else:
        addr_code = f"""
    const size_t H_KV = size_t(K_shape[1]);
    const size_t L_CAP = size_t(K_shape[2]);
    const size_t slot_h_base = (size_t(slot_id) * H_KV + size_t(kv_h)) * L_CAP * {head_dim}u;
        """
        tok_addr_suf = f"slot_h_base + size_t(suf_t) * {head_dim}u + d0"
        pre_addr_decl = (
            f"const size_t L_PRE = size_t(K_pre_shape[2]);\n"
            f"    const size_t pre_h_base = size_t(kv_h) * L_PRE * {head_dim}u + d0;"
            if has_prefix
            else ""
        )
        tok_addr_pre = f"pre_h_base + size_t(tok_u) * {head_dim}u"

    if has_prefix:
        kv_loop_body = f"""
        const uint tok_u = uint(tok_i);
        float psum = 0.0f;
        float v_tmp[ELEMS];
        if (tok_u < uint(L_PRE)) {{
            const size_t pb = {tok_addr_pre};
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                psum = metal::fma(q_reg[i], float(K_pre[pb + i]), psum);
                v_tmp[i] = float(V_pre[pb + i]);
            }}
        }} else {{
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
            const size_t tb = {tok_addr_suf};
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tb + i]), psum);
                v_tmp[i] = float(V[tb + i]);
            }}
        }}
        float score = simd_sum(psum) * SCALE;
        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * v_tmp[i]);
        }}
        """
    else:
        kv_loop_body = f"""
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        const size_t tb = {tok_addr_suf};
        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tb + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;
        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tb + i]));
        }}
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const uint d0 = lane * ELEMS;
{addr_code}
    {pre_addr_decl}

    float q_reg[ELEMS];
    const size_t q_base = size_t(bh) * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[ELEMS];
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) o_reg[i] = 0.0f;

    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;
    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{kv_loop_body}
    }}

    threadgroup float sh_m[N_SG];
    threadgroup float sh_l[N_SG];
    threadgroup float sh_o[N_SG * HEAD_DIM];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) sh_o[sg * HEAD_DIM + d0 + i] = o_reg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[N_SG];
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const size_t out_slot = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const size_t o_base = out_slot * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < N_SG; ++s) acc = metal::fma(sh_o[s * HEAD_DIM + d0 + i], w_sg[s], acc);
            o_out[o_base + i] = acc;
        }}
    }}
    """
    sc_tag = f"sc{int(round(scale * 1_000_000))}"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_bf16_{layout}_d{head_dim}_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_batched_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    *,
    layout: Literal["th", "ht"] = "ht",
    slot_ids: mx.array | Sequence[int] | None = None,
    num_splits: int = 4,
    scale: float | None = None,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Batched 4D (`B_act >= 1`) zero-copy Split-K BF16 FlashDecoding (`[B_act, H_q, D]`) with optional `1x` prefix."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    b_act, h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1]), int(q_bf16.shape[2])
    b_slots = int(k_4d_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    has_pre = k_prefix_bf16 is not None and v_prefix_bf16 is not None
    kp4: mx.array | None = None
    vp4: mx.array | None = None
    if has_pre:
        assert k_prefix_bf16 is not None and v_prefix_bf16 is not None
        kp4 = k_prefix_bf16[None, ...] if k_prefix_bf16.ndim == 3 else k_prefix_bf16
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        if tuple(kp4.shape) != tuple(vp4.shape):
            raise ValueError(f"k_prefix_bf16 shape {tuple(kp4.shape)} != v_prefix_bf16 shape {tuple(vp4.shape)}")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, head_dim), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)
    kern = _build_sparse_gather_sdpa_4d_batched_kernel(head_dim, gqa, layout, eff_scale, num_splits, has_pre)
    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [
        mx.contiguous(q_bf16),
        k_4d_bf16,
        v_4d_bf16,
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ]
    if has_pre:
        assert kp4 is not None and vp4 is not None
        inputs.extend([mx.contiguous(kp4), mx.contiguous(vp4)])
    n_sg = 4 if head_dim == 512 else 8
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, head_dim), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, bh),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=head_dim, num_splits=num_splits).reshape(
        b_act, h_q, head_dim
    )


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_quant_ht_batched_kernel(
    head_dim: int,
    gqa_ratio: int,
    bits: Literal[8, 4],
    scale: float,
    num_splits: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D (`B_act >= 1`) quantized `Q8`/`Q4-QuaRot` (`g=64`) `HT` FlashDecoding (`D in {128, 256}`)."""
    assert head_dim in (128, 256)
    assert bits in (8, 4)
    elems = head_dim // 32
    n_groups = head_dim // 64
    in_names = ["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "survivors", "slot_ids"]
    if has_prefix:
        in_names.extend(["K_pre", "V_pre"])

    if head_dim == 256 and bits == 8:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 64u + lane * 2u;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 64u;
        const size_t s_off = s_base_h + size_t(suf_t) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint w0 = Kw[w_off + 0u];
        const uint w1 = Kw[w_off + 1u];
        psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[4], metal::fma(float( w1        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[5], metal::fma(float((w1 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[6], metal::fma(float((w1 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[7], metal::fma(float((w1 >> 24) & 0xFFu), ks, kb), psum);
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw0 = Vw[w_off + 0u];
        const uint vw1 = Vw[w_off + 1u];
        v_tmp[0] = metal::fma(float( vw0        & 0xFFu), vs, vb);
        v_tmp[1] = metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb);
        v_tmp[2] = metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb);
        v_tmp[3] = metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb);
        v_tmp[4] = metal::fma(float( vw1        & 0xFFu), vs, vb);
        v_tmp[5] = metal::fma(float((vw1 >>  8) & 0xFFu), vs, vb);
        v_tmp[6] = metal::fma(float((vw1 >> 16) & 0xFFu), vs, vb);
        v_tmp[7] = metal::fma(float((vw1 >> 24) & 0xFFu), vs, vb);
        """
    elif head_dim == 256 and bits == 4:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 3;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 32u + lane;
    const size_t s_base_h = slot_h * L_CAP * 4u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 32u;
        const size_t s_off = s_base_h + size_t(suf_t) * 4u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint kw = Kw[w_off];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            psum = metal::fma(q_reg[i], metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb), psum);
        }
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw = Vw[w_off];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            v_tmp[i] = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
        }
        """
    elif head_dim == 128 and bits == 8:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 4;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 32u + lane;
    const size_t s_base_h = slot_h * L_CAP * 2u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 32u;
        const size_t s_off = s_base_h + size_t(suf_t) * 2u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint w0 = Kw[w_off];
        psum = metal::fma(q_reg[0], metal::fma(float( w0        & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[1], metal::fma(float((w0 >>  8) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[2], metal::fma(float((w0 >> 16) & 0xFFu), ks, kb), psum);
        psum = metal::fma(q_reg[3], metal::fma(float((w0 >> 24) & 0xFFu), ks, kb), psum);
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw0 = Vw[w_off];
        v_tmp[0] = metal::fma(float( vw0        & 0xFFu), vs, vb);
        v_tmp[1] = metal::fma(float((vw0 >>  8) & 0xFFu), vs, vb);
        v_tmp[2] = metal::fma(float((vw0 >> 16) & 0xFFu), vs, vb);
        v_tmp[3] = metal::fma(float((vw0 >> 24) & 0xFFu), vs, vb);
        """
    else:
        stride_decls = """
    const size_t H_KV  = size_t(Kw_shape[1]);
    const size_t L_CAP = size_t(Kw_shape[2]);
    const uint grp = lane >> 4;
    const uint nib_shift = (lane & 1u) * 16u;
    const size_t slot_h = size_t(slot_id) * H_KV + size_t(kv_h);
    const size_t w_base_h = slot_h * L_CAP * 16u + (lane >> 1);
    const size_t s_base_h = slot_h * L_CAP * 2u + grp;
        """
        load_quant_kv = """
        const size_t w_off = w_base_h + size_t(suf_t) * 16u;
        const size_t s_off = s_base_h + size_t(suf_t) * 2u;
        const float ks = float(Ks[s_off]);
        const float kb = float(Kb[s_off]);
        const uint kw = Kw[w_off] >> nib_shift;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            psum = metal::fma(q_reg[i], metal::fma(float((kw >> (i * 4u)) & 0xFu), ks, kb), psum);
        }
        const float vs = float(Vs[s_off]);
        const float vb = float(Vb[s_off]);
        const uint vw = Vw[w_off] >> nib_shift;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            v_tmp[i] = metal::fma(float((vw >> (i * 4u)) & 0xFu), vs, vb);
        }
        """

    pre_decl = (
        f"const size_t L_PRE = size_t(K_pre_shape[2]);\n"
        f"    const size_t pre_h_base = size_t(kv_h) * L_PRE * {head_dim}u + d0;"
        if has_prefix
        else ""
    )
    if has_prefix:
        load_branch = f"""
        const uint tok_u = uint(tok_i);
        float psum = 0.0f;
        float v_tmp[ELEMS];
        if (tok_u < uint(L_PRE)) {{
            const size_t pb = pre_h_base + size_t(tok_u) * HEAD_DIM;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                psum = metal::fma(q_reg[i], float(K_pre[pb + i]), psum);
                v_tmp[i] = float(V_pre[pb + i]);
            }}
        }} else {{
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
{load_quant_kv}
        }}
        """
    else:
        load_branch = f"""
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        float psum = 0.0f;
        float v_tmp[ELEMS];
{load_quant_kv}
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint HEAD_DIM = {head_dim}u;
    constexpr uint ELEMS = {elems}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const uint d0 = lane * ELEMS;
{stride_decls}
    {pre_decl}

    float q_reg[ELEMS];
    const size_t q_base = size_t(bh) * HEAD_DIM + d0;
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[ELEMS];
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) o_reg[i] = 0.0f;

    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;
    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{load_branch}
        float score = simd_sum(psum) * SCALE;
        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) o_reg[i] = metal::fma(o_reg[i], alpha, p * v_tmp[i]);
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * HEAD_DIM];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0u; i < ELEMS; ++i) sh_o[sg * HEAD_DIM + d0 + i] = o_reg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
        const size_t out_slot = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const size_t o_base = out_slot * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) acc = metal::fma(sh_o[s * HEAD_DIM + d0 + i], w_sg[s], acc);
            o_out[o_base + i] = acc;
        }}
    }}
    """
    sc_tag = f"sc{int(round(scale * 1_000_000))}"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_ht_q{bits}_d{head_dim}_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_quant_ht_batched_metal(
    q_bf16: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    survivors_i32: mx.array,
    *,
    bits: Literal[8, 4],
    slot_ids: mx.array | Sequence[int] | None = None,
    num_splits: int = 4,
    scale: float | None = None,
    use_quarot: bool = False,
    q_already_rotated: bool = False,
    return_rotated: bool = False,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
    prefix_rotated: bool = False,
) -> mx.array:
    """Batched 4D quantized (`Q8`/`Q4-QuaRot` g64) `HT` FlashDecoding (`[B_act, H_q, D]`), preserving shared-`H` invariant."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    b_act, h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1]), int(q_bf16.shape[2])
    b_slots, h_kv = int(k_q[0].shape[0]), int(k_q[0].shape[1])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    has_pre = k_prefix_bf16 is not None and v_prefix_bf16 is not None
    kp4: mx.array | None = None
    vp4: mx.array | None = None
    if has_pre:
        assert k_prefix_bf16 is not None and v_prefix_bf16 is not None
        kp4 = k_prefix_bf16[None, ...] if k_prefix_bf16.ndim == 3 else k_prefix_bf16
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        if tuple(kp4.shape) != tuple(vp4.shape):
            raise ValueError(f"k_prefix_bf16 shape {tuple(kp4.shape)} != v_prefix_bf16 shape {tuple(vp4.shape)}")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, head_dim), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)

    bank = None
    if use_quarot:
        from .kv_quant import get_hadamard_bank  # noqa: PLC0415

        bank = get_hadamard_bank(head_dim)
        q_in = q_bf16 if q_already_rotated else bank.transform(q_bf16, inverse=False)
    else:
        q_in = q_bf16

    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [
        mx.contiguous(q_in),
        k_q[0], k_q[1], k_q[2],
        v_q[0], v_q[1], v_q[2],
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ]
    if has_pre:
        assert kp4 is not None and vp4 is not None
        if use_quarot and not prefix_rotated:
            assert bank is not None
            kp4 = bank.transform(kp4, inverse=False)
            vp4 = bank.transform(vp4, inverse=False)
        inputs.extend([mx.contiguous(kp4), mx.contiguous(vp4)])

    kern = _build_sparse_gather_sdpa_4d_quant_ht_batched_kernel(
        head_dim, gqa, bits, eff_scale, num_splits, has_pre
    )
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, head_dim), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, bh),
        threadgroup=(32, 8, 1),
    )
    out = splitk_reduce_metal(o_part, m_part, l_part, head_dim=head_dim, num_splits=num_splits).reshape(
        b_act, h_q, head_dim
    )
    if use_quarot and not return_rotated:
        assert bank is not None
        out = bank.transform(out, inverse=True)
    return out


# ---------------------------------------------------------------------------
# 7. Chunk-Allocated `SketchKVCache` (Prefix Reuse, Eviction & Rollback Safe)
# ---------------------------------------------------------------------------

def _popcount_u64_np(arr_u64: np.ndarray) -> np.ndarray:
    """Vectorized bit-count over any `uint64` NumPy array using a 256-byte LUT (pure CPU fallback)."""
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    b = np.ascontiguousarray(arr_u64, dtype=np.uint64).view(np.uint8).reshape(*arr_u64.shape, 8)
    return np.sum(lut[b], axis=-1, dtype=np.int32)


def _select_topk_cpu_row(
    scores_h_mid: np.ndarray,
    *,
    seq_len: int,
    out_k: int,
    n_sinks: int,
    n_local: int,
) -> np.ndarray:
    """Pure-CPU exact `Hist11`-compatible top-K row selector (`[H_kv, out_k]` int32, `-1` ragged pad)."""
    h_kv = int(scores_h_mid.shape[0])
    out = np.full((h_kv, max(0, int(out_k))), -1, dtype=np.int32)
    if seq_len <= 0 or out_k <= 0:
        return out
    if seq_len <= out_k:
        out[:, :seq_len] = np.arange(seq_len, dtype=np.int32)[None, :]
        return out
    eff_sinks = min(max(0, int(n_sinks)), seq_len, out_k)
    eff_local = min(max(0, int(n_local)), seq_len - eff_sinks, out_k - eff_sinks)
    local_start = seq_len - eff_local
    mid_len = local_start - eff_sinks
    k_mid = min(max(0, out_k - eff_sinks - eff_local), mid_len)
    if eff_sinks > 0:
        out[:, :eff_sinks] = np.arange(eff_sinks, dtype=np.int32)[None, :]
    if k_mid > 0 and mid_len > 0:
        for h in range(h_kv):
            sc = scores_h_mid[h, :mid_len]
            if k_mid >= mid_len:
                top_idx = np.arange(mid_len, dtype=np.int32)
            else:
                part = np.argpartition(sc, mid_len - k_mid)[mid_len - k_mid :]
                top_idx = part[np.argsort(sc[part])[::-1]].astype(np.int32)
            out[h, eff_sinks : eff_sinks + k_mid] = top_idx + eff_sinks
    if eff_local > 0:
        out[:, eff_sinks + k_mid : eff_sinks + k_mid + eff_local] = (
            np.arange(local_start, seq_len, dtype=np.int32)[None, :]
        )
    return out


class SketchKVCache:
    """Chunk-allocated `O(1)` 32 B/key KV sketch mirror (`D in {128, 256}`, `batch_size >= 1`).

    Supports:
      - 100% backward-compatible `B == 1` 3D layout (`[H_kv, cap, 4]`) & zero-sync GPU decode.
      - Batched `B > 1` 4D layout (`[B, H_kv, cap, 4]`) with ragged per-slot `slot_lengths`,
        arbitrary `slot_idx`, and O(1)-in-`B` rank-1 Householder projection (`r_base_pad_f16`).
      - Split shared-prefix (`1x` FP16/BF16 or zero-copy `1x` sketch in `O(1)` RAM) vs
        independent per-slot/per-file suffix calibration (`c_pre`, `mus`, `e0s`, `s_heads`),
        eliminating FP8/UFP8 clipping on heterogeneous OOD batches with exact 0-drift prefix branching.
      - Exact `0.0` drift across `rewind_to`/`rewind_slot`, `prefix_snapshot`/`prefix_restore`,
        and non-contiguous rolling ring slots.
    """

    def __init__(
        self,
        *,
        n_kv_heads: int,
        head_dim: int = 256,
        profile: RoPEProfile | None = None,
        chunk_step: int = 2048,
        n_sinks: int = 16,
        n_local: int = 128,
        k_total: int = 512,
        cal_tokens: int | None = None,
        seed: int = 20261206,
        batch_size: int = 1,
    ) -> None:
        if head_dim not in (128, 256):
            raise NotImplementedError("SketchKVCache serves Defl240-Q4-32B (D=256) and KeySketchDeflated32B (D=128).")
        b_sz = _reject_bool_scalar(batch_size, name="batch_size")
        if b_sz < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if cal_tokens is not None and _reject_bool_scalar(cal_tokens, name="cal_tokens") < 1:
            raise ValueError("cal_tokens must be positive when set")
        eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.batch_size = b_sz
        if profile is None:
            self.profile = ROPE_QWEN35_D256 if self.head_dim == 256 else ROPE_LLAMA31_D128
        else:
            if int(profile.rope_dims) > self.head_dim:
                raise ValueError(f"RoPE profile rope_dims={profile.rope_dims} exceeds head_dim={self.head_dim}")
            self.profile = profile
        if self.head_dim == 256:
            _validate_profile_defl240(self.profile)
        else:
            _validate_profile_defl128(self.profile)
        self.chunk_step = int(chunk_step)
        self.n_sinks = eff_ns
        self.n_local = eff_nl
        self.k_total = eff_k
        self.cal_tokens: int | None = None if cal_tokens is None else int(cal_tokens)
        self.m_bits: int = 240 if self.head_dim == 256 else 127
        self.r_base_np = make_orthogonal_projection(self.n_kv_heads, self.head_dim, self.m_bits, seed=seed)
        self.r_base_pad_f16_mx = pad_r_base_f16(self.r_base_np)

        self._suffix_lengths_np = np.zeros((self.batch_size,), dtype=np.int32)
        self.slot_calibrated = np.zeros((self.batch_size,), dtype=bool)
        self.capacity: int = 0
        self._keys_u64: mx.array | None = None
        self._positions_np: np.ndarray | None = None
        self._non_contiguous_positions: bool = False
        self._slot_non_contiguous = np.zeros((self.batch_size,), dtype=bool)

        self._slot_staging_k: list[list[mx.array]] = [[] for _ in range(self.batch_size)]
        self._slot_staging_q: list[list[mx.array]] = [[] for _ in range(self.batch_size)]
        self._slot_n_staged = np.zeros((self.batch_size,), dtype=np.int32)
        # B==1 direct aliases for backward compatibility
        self._staging_k = self._slot_staging_k[0]
        self._staging_q = self._slot_staging_q[0]

        # Per-slot calibration arrays ([B, H_kv, ...] internal; B==1 public attrs preserve 2D/1D shapes)
        self._c_pre_all_np = np.zeros((self.batch_size, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self._mus_all_np = np.zeros((self.batch_size, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self._e0s_all_np = np.zeros((self.batch_size, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self._e0s_all_np[:, :, 0] = 1.0
        self._s_heads_all_np = np.ones((self.batch_size, self.n_kv_heads), dtype=np.float32)
        self._mu_post_all_np = np.zeros((self.batch_size, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self._r_eff_slot_np: list[np.ndarray | None] = [None for _ in range(self.batch_size)]

        self._c_pre_all_mx: mx.array | None = None
        self._mus_all_mx: mx.array | None = None
        self._e0s_all_mx: mx.array | None = None
        self._s_heads_all_mx: mx.array | None = None

        self.c_pre_np: np.ndarray | None = None
        self.mus_np: np.ndarray | None = None
        self.e0s_np: np.ndarray | None = None
        self.r_eff_np: np.ndarray | None = None
        self.s_heads_np: np.ndarray | None = None
        self.c_pre_mx: mx.array | None = None
        self.mus_mx: mx.array | None = None
        self.e0s_mx: mx.array | None = None
        self.s_heads_mx: mx.array | None = None
        self.r_eff_f16_mx: mx.array | None = None

        # Split shared-prefix state (O(1) RAM regardless of batch_size)
        self._shared_prefix_len: int = 0
        self._shared_prefix_k_centered: mx.array | None = None
        self._shared_prefix_mu_post_np: np.ndarray | None = None
        self._shared_prefix_mu_post_mx: mx.array | None = None
        self._shared_prefix_u64: mx.array | None = None
        self._shared_prefix_cal: dict[str, Any] | None = None

    @property
    def shared_prefix_len(self) -> int:
        return self._shared_prefix_len

    @property
    def slot_lengths(self) -> np.ndarray:
        """Per-slot total sequence length `int32[B]` (`shared_prefix_len + suffix_len[b]`)."""
        return (self._suffix_lengths_np + self._shared_prefix_len).astype(np.int32, copy=True)

    @property
    def keys_u64_4d(self) -> mx.array | None:
        if self._keys_u64 is None:
            return None
        return self._keys_u64[None, ...] if self.batch_size == 1 else self._keys_u64

    @property
    def offset(self) -> int:
        if self.batch_size == 1:
            return int(self._shared_prefix_len + int(self._suffix_lengths_np[0]))
        return int(self._shared_prefix_len + int(np.max(self._suffix_lengths_np)))

    @offset.setter
    def offset(self, value: int) -> None:
        if self.batch_size != 1:
            raise ValueError("Direct offset assignment is only valid for batch_size == 1; use rewind_slot().")
        self._suffix_lengths_np[0] = max(0, int(value) - self._shared_prefix_len)

    @property
    def calibrated(self) -> bool:
        if self.batch_size == 1:
            return bool(self.slot_calibrated[0])
        active = self._suffix_lengths_np > 0
        if np.any(active):
            return bool(np.all(self.slot_calibrated[active]))
        return bool(np.any(self.slot_calibrated)) or self._shared_prefix_len > 0

    @calibrated.setter
    def calibrated(self, value: bool) -> None:
        if self.batch_size == 1:
            self.slot_calibrated[0] = bool(value)
        else:
            self.slot_calibrated[:] = bool(value)

    @property
    def _n_staged(self) -> int:
        return int(self._slot_n_staged[0])

    @_n_staged.setter
    def _n_staged(self, value: int) -> None:
        self._slot_n_staged[0] = int(value)

    def _sync_cal_mx(self) -> None:
        self._c_pre_all_mx = mx.array(self._c_pre_all_np, dtype=mx.float32)  # guard: allow-fp32
        self._mus_all_mx = mx.array(self._mus_all_np, dtype=mx.float32)  # guard: allow-fp32
        self._e0s_all_mx = mx.array(self._e0s_all_np, dtype=mx.float32)  # guard: allow-fp32
        self._s_heads_all_mx = mx.array(self._s_heads_all_np, dtype=mx.float32)  # guard: allow-fp32
        if self.batch_size == 1:
            self.c_pre_np = self._c_pre_all_np[0]
            self.mus_np = self._mus_all_np[0]
            self.e0s_np = self._e0s_all_np[0]
            self.s_heads_np = self._s_heads_all_np[0]
            self.r_eff_np = self._r_eff_slot_np[0]
            self.c_pre_mx = self._c_pre_all_mx[0]
            self.mus_mx = self._mus_all_mx[0]
            self.e0s_mx = self._e0s_all_mx[0]
            self.s_heads_mx = self._s_heads_all_mx[0]
            if self.r_eff_np is not None:
                self.r_eff_f16_mx = mx.array(self.r_eff_np, dtype=mx.float16)
        else:
            self.c_pre_np = self._c_pre_all_np
            self.mus_np = self._mus_all_np
            self.e0s_np = self._e0s_all_np
            self.s_heads_np = self._s_heads_all_np
            self.c_pre_mx = self._c_pre_all_mx
            self.mus_mx = self._mus_all_mx
            self.e0s_mx = self._e0s_all_mx
            self.s_heads_mx = self._s_heads_all_mx

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self._keys_u64 is not None:
            return
        new_cap = max(self.chunk_step, ((needed + self.chunk_step - 1) // self.chunk_step) * self.chunk_step)
        if self.batch_size == 1:
            new_buf = mx.zeros((self.n_kv_heads, new_cap, 4), dtype=mx.uint64)
            new_pos = np.zeros((new_cap,), dtype=np.uint32)
            if self._keys_u64 is not None:
                cur = min(int(self._suffix_lengths_np[0]), int(self._keys_u64.shape[1]))
                if cur > 0:
                    new_buf[:, :cur, :] = self._keys_u64[:, :cur, :]
                    assert self._positions_np is not None
                    new_pos[:cur] = self._positions_np[:cur]
        else:
            new_buf = mx.zeros((self.batch_size, self.n_kv_heads, new_cap, 4), dtype=mx.uint64)
            new_pos = np.zeros((self.batch_size, new_cap), dtype=np.uint32)
            if self._keys_u64 is not None:
                cur_max = min(int(np.max(self._suffix_lengths_np)), int(self._keys_u64.shape[2]))
                if cur_max > 0:
                    new_buf[:, :, :cur_max, :] = self._keys_u64[:, :, :cur_max, :]
                    assert self._positions_np is not None
                    new_pos[:, :cur_max] = self._positions_np[:, :cur_max]
        self._keys_u64 = new_buf
        self._positions_np = new_pos
        self.capacity = new_cap

    def _apply_rope_np(self, vec_h_d: np.ndarray, pos: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(vec_h_d[:, None, :], (self.n_kv_heads, len(pos), self.head_dim)).copy()
        inv = self.profile.inv_freq_f64()
        ang = pos.astype(np.float64)[:, None] * inv[None, :]
        c = np.cos(ang).astype(np.float32)[None, :, :]
        s = np.sin(ang).astype(np.float32)[None, :, :]
        half = self.profile.n_pairs
        x0 = vec_h_d[:, None, :half]
        x1 = vec_h_d[:, None, half : 2 * half]
        out[:, :, :half] = x0 * c - x1 * s
        out[:, :, half : 2 * half] = x1 * c + x0 * s
        return out

    def _inverse_rope_np(self, k_post_h_t_d: np.ndarray, pos: np.ndarray) -> np.ndarray:
        out = k_post_h_t_d.astype(np.float32, copy=True)
        inv = self.profile.inv_freq_f64()
        ang = pos.astype(np.float64)[:, None] * inv[None, :]
        c = np.cos(ang).astype(np.float32)[None, :, :]
        s = np.sin(ang).astype(np.float32)[None, :, :]
        half = self.profile.n_pairs
        y0 = k_post_h_t_d[:, :, :half].astype(np.float32)
        y1 = k_post_h_t_d[:, :, half : 2 * half].astype(np.float32)
        out[:, :, :half] = y0 * c + y1 * s
        out[:, :, half : 2 * half] = y1 * c - y0 * s
        return out

    def _calibrate_slot_np(
        self,
        slot: int,
        k_post_np: np.ndarray,
        *,
        k_pre_np: np.ndarray | None = None,
        q_prefill_np: np.ndarray | None = None,
        pos_start: int = 0,
    ) -> None:
        cal_cap = 2048 if self.cal_tokens is None else self.cal_tokens
        cal_n = min(int(k_post_np.shape[1]), cal_cap)
        k_sub = k_post_np[:, :cal_n, :].astype(np.float32, copy=False)
        q_sub = (
            q_prefill_np[:, : min(int(q_prefill_np.shape[1]), cal_cap), :].astype(np.float32, copy=False)
            if (q_prefill_np is not None and int(q_prefill_np.shape[1]) > 0)
            else None
        )
        pos = np.arange(pos_start, pos_start + cal_n, dtype=np.uint32)
        k_pre_eff = (
            self._inverse_rope_np(k_sub, pos)
            if k_pre_np is None
            else k_pre_np[:, :cal_n, :].astype(np.float32, copy=False)
        )
        c_pre = k_pre_eff.mean(axis=1).astype(np.float32)
        k_res = k_sub - self._apply_rope_np(c_pre, pos)
        cal = (
            calibrate_causal_defl240(k_pre_eff, k_res, r_base=self.r_base_np, q_prefill=q_sub)
            if self.head_dim == 256
            else calibrate_causal_defl128(k_pre_eff, k_res, r_base=self.r_base_np, q_prefill=q_sub)
        )
        self._c_pre_all_np[slot] = cal["c_pre"]
        self._mus_all_np[slot] = cal["mus"]
        self._e0s_all_np[slot] = cal["e0s"]
        self._s_heads_all_np[slot] = cal["s_heads"]
        self._mu_post_all_np[slot] = k_sub.mean(axis=1).astype(np.float32)
        self._r_eff_slot_np[slot] = cal["r_eff"] if self.batch_size == 1 else None
        self.slot_calibrated[slot] = True
        self._sync_cal_mx()

    def attach_shared_prefix(
        self,
        prefix: mx.array | np.ndarray | SketchKVCache,
        *,
        q_prefix: mx.array | np.ndarray | None = None,
        store_fp16_keys: bool = True,
    ) -> None:
        """Attach a `1x` (`O(1)` RAM) shared prefix while keeping suffix calibration independent per slot."""
        if np.any(self._suffix_lengths_np > 0) or np.any(self._slot_n_staged > 0):
            raise ValueError("attach_shared_prefix requires empty per-slot suffixes.")
        if isinstance(prefix, SketchKVCache):
            if prefix.batch_size != 1:
                raise ValueError(f"Shared prefix SketchKVCache must have batch_size == 1, got {prefix.batch_size}")
            if prefix.head_dim != self.head_dim or prefix.n_kv_heads != self.n_kv_heads:
                raise ValueError("Shared prefix head_dim / n_kv_heads mismatch.")
            if prefix.profile != self.profile:
                raise ValueError("Shared prefix RoPEProfile mismatch.")
            if bool(prefix._slot_non_contiguous[0]):
                raise ValueError("Cannot attach a shared prefix SketchKVCache with non-contiguous positions.")
            if prefix._shared_prefix_len > 0 and (
                int(prefix._suffix_lengths_np[0]) > 0 or int(prefix._slot_n_staged[0]) > 0
            ):
                raise ValueError(
                    "Cannot attach a SketchKVCache that has both a shared prefix and a non-empty suffix."
                )
            if not prefix.calibrated and prefix._n_staged > 0:
                prefix._flush_staging_slot_mx(0)
            l_pre = prefix.offset
            if l_pre <= 0:
                self.detach_shared_prefix()
                return
            if int(prefix._suffix_lengths_np[0]) == 0 and prefix._shared_prefix_len > 0:
                if prefix._shared_prefix_k_centered is not None:
                    new_k_cent: mx.array | None = prefix._shared_prefix_k_centered
                    new_u64: mx.array | None = None
                    new_mu_np = (
                        prefix._shared_prefix_mu_post_np.copy()
                        if prefix._shared_prefix_mu_post_np is not None
                        else None
                    )
                    new_mu_mx = prefix._shared_prefix_mu_post_mx
                    new_cal: dict[str, Any] | None = None
                elif prefix._shared_prefix_u64 is not None and prefix._shared_prefix_cal is not None:
                    new_k_cent = None
                    new_u64 = prefix._shared_prefix_u64
                    new_mu_np = (
                        prefix._shared_prefix_mu_post_np.copy()
                        if prefix._shared_prefix_mu_post_np is not None
                        else None
                    )
                    new_mu_mx = prefix._shared_prefix_mu_post_mx
                    new_cal = {
                        k: (v.copy() if isinstance(v, np.ndarray) else v)
                        for k, v in prefix._shared_prefix_cal.items()
                    }
                else:
                    raise ValueError("Shared prefix SketchKVCache has shared_prefix_len > 0 without backing keys.")
            else:
                if (
                    prefix._keys_u64 is None
                    or prefix._c_pre_all_mx is None
                    or prefix._mus_all_mx is None
                    or prefix._e0s_all_mx is None
                    or prefix._s_heads_all_mx is None
                ):
                    raise ValueError("Shared prefix SketchKVCache is not calibrated or missing encoded key buffers.")
                new_k_cent = None
                new_u64 = prefix._keys_u64[None, ...]
                new_mu_np = prefix._mu_post_all_np[0].copy()
                new_mu_mx = mx.array(new_mu_np, dtype=mx.float32)  # guard: allow-fp32
                new_cal = {
                    "c_pre_4d": prefix._c_pre_all_mx,
                    "mus_4d": prefix._mus_all_mx,
                    "e0s_4d": prefix._e0s_all_mx,
                    "s_heads_3d": prefix._s_heads_all_mx,
                    "r_base_pad_f16": prefix.r_base_pad_f16_mx,
                    "r_base_np": prefix.r_base_np.copy(),
                    "c_pre_np": prefix._c_pre_all_np[0].copy(),
                    "mus_np": prefix._mus_all_np[0].copy(),
                    "e0s_np": prefix._e0s_all_np[0].copy(),
                    "s_heads_np": prefix._s_heads_all_np[0].copy(),
                    "r_eff_np": prefix._r_eff_slot_np[0].copy() if prefix._r_eff_slot_np[0] is not None else None,
                }
            self._shared_prefix_len = l_pre
            self._shared_prefix_k_centered = new_k_cent
            self._shared_prefix_u64 = new_u64
            self._shared_prefix_mu_post_np = new_mu_np
            self._shared_prefix_mu_post_mx = new_mu_mx
            self._shared_prefix_cal = new_cal
            return

        k_mx = prefix if isinstance(prefix, mx.array) else mx.array(prefix)
        if k_mx.ndim == 4:
            if int(k_mx.shape[0]) != 1:
                raise ValueError(f"Shared prefix tensor must have batch size 1, got {k_mx.shape[0]}")
            k_3d = k_mx[0]
        elif k_mx.ndim == 3:
            k_3d = k_mx
        else:
            raise ValueError(f"Expected 3D [H_kv, L_pre, D] or 4D [1, H_kv, L_pre, D] prefix keys, got {k_mx.shape}")
        if int(k_3d.shape[0]) != self.n_kv_heads or int(k_3d.shape[2]) != self.head_dim:
            raise ValueError(
                f"Expected prefix shape ({self.n_kv_heads}, L_pre, {self.head_dim}), got {tuple(k_3d.shape)}"
            )
        l_pre = int(k_3d.shape[1])
        if l_pre <= 0:
            self.detach_shared_prefix()
            return
        if store_fp16_keys:
            mu_post_mx = mx.mean(k_3d.astype(mx.float32), axis=1)  # guard: allow-fp32
            mx.eval(mu_post_mx)  # guard: allow-eval (one-time shared prefix mean)
            mu_post_np = np.asarray(mu_post_mx, dtype=np.float32)
            pre_dt = k_3d.dtype if k_3d.dtype in (mx.float16, mx.bfloat16) else mx.float16
            k_cent = mx.contiguous((k_3d.astype(mx.float32) - mu_post_mx[:, None, :]).astype(pre_dt))  # guard: allow-fp32
            mx.eval(k_cent)  # guard: allow-eval (release caller prefix tensor graph immediately)
            self._shared_prefix_len = l_pre
            self._shared_prefix_mu_post_np = mu_post_np
            self._shared_prefix_mu_post_mx = mu_post_mx
            self._shared_prefix_k_centered = k_cent
            self._shared_prefix_u64 = None
            self._shared_prefix_cal = None
        else:
            pre_cache = SketchKVCache(
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                profile=self.profile,
                chunk_step=max(256, l_pre),
                n_sinks=self.n_sinks,
                n_local=self.n_local,
                k_total=self.k_total,
                cal_tokens=self.cal_tokens,
                batch_size=1,
            )
            pre_cache.r_base_np = self.r_base_np
            pre_cache.r_base_pad_f16_mx = self.r_base_pad_f16_mx
            q_mx = (
                (q_prefix if isinstance(q_prefix, mx.array) else mx.array(q_prefix))
                if q_prefix is not None
                else None
            )
            if q_mx is not None and q_mx.ndim == 4:
                q_mx = q_mx[0]
            pre_cache.append_prefill_mx(k_3d, q_prefill_mx=q_mx)
            if pre_cache._keys_u64 is not None:
                mx.eval(pre_cache._keys_u64)  # guard: allow-eval (release prefix BF16 graph immediately)
            self.attach_shared_prefix(pre_cache)

    def detach_shared_prefix(self, *, reset_slots: bool = False) -> None:
        if not reset_slots and (np.any(self._suffix_lengths_np > 0) or np.any(self._slot_n_staged > 0)):
            raise ValueError(
                "detach_shared_prefix requires empty per-slot suffixes (or pass reset_slots=True)."
            )
        if reset_slots:
            for s in range(self.batch_size):
                self.reset_slot(s)
        self._shared_prefix_len = 0
        self._shared_prefix_k_centered = None
        self._shared_prefix_mu_post_np = None
        self._shared_prefix_mu_post_mx = None
        self._shared_prefix_u64 = None
        self._shared_prefix_cal = None

    def shared_prefix_nbytes(self) -> int:
        if self._shared_prefix_len <= 0:
            return 0
        if self._shared_prefix_k_centered is not None:
            return int(self._shared_prefix_k_centered.nbytes)
        if self._shared_prefix_u64 is not None:
            return int(self.n_kv_heads * self._shared_prefix_len * 32)
        return 0

    def _encode_slot_np(self, slot: int, k_post_np: np.ndarray, pos: np.ndarray) -> np.ndarray:
        k_res = k_post_np.astype(np.float32) - self._apply_rope_np(self._c_pre_all_np[slot], pos)
        r_eff = self._r_eff_slot_np[slot]
        if r_eff is None:
            r_eff = np.empty((self.n_kv_heads, self.m_bits, self.head_dim), dtype=np.float32)
            for h in range(self.n_kv_heads):
                r_eff[h] = (self.r_base_np[h] @ make_householder_basis(self._e0s_all_np[slot, h])).astype(np.float32)
            if self.batch_size == 1:
                self._r_eff_slot_np[slot] = r_eff
        if self.head_dim == 256:
            return encode_keys_defl240_32b_np(
                k_res, self._mus_all_np[slot], self._e0s_all_np[slot], r_eff, self._s_heads_all_np[slot]
            )
        return encode_keys_defl128_32b_np(
            k_res, self._mus_all_np[slot], self._e0s_all_np[slot], r_eff, self._s_heads_all_np[slot]
        )

    def append_prefill(
        self,
        k_pre_np: np.ndarray | None,
        k_post_np: np.ndarray,
        *,
        q_prefill_np: np.ndarray | None = None,
        slot: int = 0,
    ) -> None:
        """Calibrate causally from prefill `[H_kv, T, D]` and encode all prefill keys."""
        s = _validate_slot(slot, self.batch_size)
        t_len = int(k_post_np.shape[1])
        if t_len == 0:
            return
        if not self.slot_calibrated[s]:
            if int(self._slot_n_staged[s]) > 0:
                if k_pre_np is not None:
                    raise ValueError(
                        f"Cannot call append_prefill with k_pre_np on slot {s} that already has staged post-RoPE keys."
                    )
                st_k = self._slot_staging_k[s]
                st_q = self._slot_staging_q[s]
                all_k_list = [np.asarray(k.astype(mx.float32), dtype=np.float32) for k in st_k]  # guard: allow-fp32
                all_k_list.append(np.asarray(k_post_np, dtype=np.float32))
                all_k_np = np.concatenate(all_k_list, axis=1)
                all_q_np: np.ndarray | None = None
                if st_q or q_prefill_np is not None:
                    q_parts = [np.asarray(q.astype(mx.float32), dtype=np.float32) for q in st_q]  # guard: allow-fp32
                    if q_prefill_np is not None and int(q_prefill_np.shape[1]) > 0:
                        q_parts.append(np.asarray(q_prefill_np, dtype=np.float32))
                    if q_parts:
                        all_q_np = np.concatenate(q_parts, axis=1)
                self._calibrate_slot_np(
                    s, all_k_np, k_pre_np=None, q_prefill_np=all_q_np, pos_start=self._shared_prefix_len
                )
                st_k.clear()
                st_q.clear()
                self._slot_n_staged[s] = 0
                self._suffix_lengths_np[s] = 0
                pos_all = np.arange(
                    self._shared_prefix_len, self._shared_prefix_len + int(all_k_np.shape[1]), dtype=np.uint32
                )
                self.append_decode(all_k_np, positions=pos_all, slot=s)
                return
            global_start = self._shared_prefix_len + int(self._suffix_lengths_np[s])
            self._calibrate_slot_np(
                s, k_post_np, k_pre_np=k_pre_np, q_prefill_np=q_prefill_np, pos_start=global_start
            )
        global_start = self._shared_prefix_len + int(self._suffix_lengths_np[s])
        pos = np.arange(global_start, global_start + t_len, dtype=np.uint32)
        self.append_decode(k_post_np, positions=pos, slot=s)

    def append_decode(
        self,
        k_post_np: np.ndarray,
        *,
        positions: np.ndarray | None = None,
        slot: int = 0,
    ) -> None:
        s = _validate_slot(slot, self.batch_size)
        if not self.slot_calibrated[s]:
            raise RuntimeError("SketchKVCache must be calibrated via append_prefill before append_decode.")
        t_len = int(k_post_np.shape[1])
        if t_len == 0:
            return
        suf_off = int(self._suffix_lengths_np[s])
        global_start = self._shared_prefix_len + suf_off
        pos = (
            np.arange(global_start, global_start + t_len, dtype=np.uint32)
            if positions is None
            else _normalize_positions_batch_np(positions, 1, t_len, name="positions")[0]
        )
        self._ensure_capacity(suf_off + t_len)
        assert self._keys_u64 is not None and self._positions_np is not None
        packed = self._encode_slot_np(s, k_post_np, pos)
        if self.batch_size == 1:
            self._keys_u64[:, suf_off : suf_off + t_len, :] = mx.array(packed, dtype=mx.uint64)
            self._positions_np[suf_off : suf_off + t_len] = pos
        else:
            self._keys_u64[s, :, suf_off : suf_off + t_len, :] = mx.array(packed, dtype=mx.uint64)
            self._positions_np[s, suf_off : suf_off + t_len] = pos
        if positions is not None and not np.array_equal(
            pos, np.arange(global_start, global_start + t_len, dtype=np.uint32)
        ):
            self._slot_non_contiguous[s] = True
            if s == 0:
                self._non_contiguous_positions = True
        self._suffix_lengths_np[s] = suf_off + t_len

    def append_decode_mx(
        self,
        k_post_mx: mx.array,
        *,
        positions: np.ndarray | None = None,
        slot: int = 0,
    ) -> None:
        """Encode and append `[H_kv, T, D]` post-RoPE keys on Metal GPU with zero CPU sync."""
        s = _validate_slot(slot, self.batch_size)
        if not self.slot_calibrated[s]:
            raise RuntimeError("SketchKVCache must be calibrated via append_prefill before append_decode_mx.")
        t_len = int(k_post_mx.shape[1])
        if t_len == 0:
            return
        if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
            self.append_decode(np.asarray(k_post_mx.astype(mx.float32)), positions=positions, slot=s)  # guard: allow-fp32
            return
        assert (
            self._c_pre_all_mx is not None
            and self._mus_all_mx is not None
            and self._e0s_all_mx is not None
            and self._s_heads_all_mx is not None
        )
        suf_off = int(self._suffix_lengths_np[s])
        global_start = self._shared_prefix_len + suf_off
        pos = (
            np.arange(global_start, global_start + t_len, dtype=np.uint32)
            if positions is None
            else _normalize_positions_batch_np(positions, 1, t_len, name="positions")[0]
        )
        self._ensure_capacity(suf_off + t_len)
        assert self._keys_u64 is not None and self._positions_np is not None
        pos_mx = (
            mx.arange(global_start, global_start + t_len, dtype=mx.uint32)[None, :]
            if positions is None
            else mx.array(pos, dtype=mx.uint32)[None, :]
        )
        slot_mx = mx.array([s], dtype=mx.uint32)
        enc_fn = encode_keys_defl240_32b_batched_gpu if self.head_dim == 256 else encode_keys_defl128_32b_batched_gpu
        packed = enc_fn(
            k_post_mx[None, ...],
            pos_mx,
            slot_mx,
            self._c_pre_all_mx,
            self._mus_all_mx,
            self._e0s_all_mx,
            self._s_heads_all_mx,
            self.r_base_pad_f16_mx,
            profile=self.profile,
        )[0]
        if self.batch_size == 1:
            self._keys_u64[:, suf_off : suf_off + t_len, :] = packed
            self._positions_np[suf_off : suf_off + t_len] = pos
        else:
            self._keys_u64[s, :, suf_off : suf_off + t_len, :] = packed
            self._positions_np[s, suf_off : suf_off + t_len] = pos
        if positions is not None and not np.array_equal(
            pos, np.arange(global_start, global_start + t_len, dtype=np.uint32)
        ):
            self._slot_non_contiguous[s] = True
            if s == 0:
                self._non_contiguous_positions = True
        self._suffix_lengths_np[s] = suf_off + t_len

    def _calibrate_from_mx(
        self,
        k_cal_mx: mx.array,
        *,
        q_cal_mx: mx.array | None = None,
        pos_start: int = 0,
        slot: int = 0,
    ) -> None:
        cal_cap = 2048 if self.cal_tokens is None else self.cal_tokens
        cal_n = min(int(k_cal_mx.shape[1]), cal_cap)
        k_sub_mx = k_cal_mx[:, :cal_n, :].astype(mx.float32)  # guard: allow-fp32
        mx.eval(k_sub_mx)  # guard: allow-eval (one-time causal prefill calibration)
        k_np = np.asarray(k_sub_mx, dtype=np.float32)
        q_np: np.ndarray | None = None
        if q_cal_mx is not None and int(q_cal_mx.shape[1]) > 0:
            q_sub_mx = q_cal_mx[:, : min(int(q_cal_mx.shape[1]), cal_cap), :].astype(mx.float32)  # guard: allow-fp32
            mx.eval(q_sub_mx)  # guard: allow-eval (one-time causal query calibration)
            q_np = np.asarray(q_sub_mx, dtype=np.float32)
        self._calibrate_slot_np(int(slot), k_np, q_prefill_np=q_np, pos_start=pos_start)

    def _flush_staging_slot_mx(self, slot: int) -> None:
        s = int(slot)
        if self.slot_calibrated[s] or int(self._slot_n_staged[s]) == 0:
            return
        st_k = self._slot_staging_k[s]
        st_q = self._slot_staging_q[s]
        all_k = st_k[0] if len(st_k) == 1 else mx.concatenate(st_k, axis=1)
        all_q = (st_q[0] if len(st_q) == 1 else mx.concatenate(st_q, axis=1)) if st_q else None
        self._calibrate_from_mx(all_k, q_cal_mx=all_q, pos_start=self._shared_prefix_len, slot=s)
        st_k.clear()
        st_q.clear()
        self._slot_n_staged[s] = 0
        self._suffix_lengths_np[s] = 0
        self.append_decode_mx(all_k, slot=s)
        if self._keys_u64 is not None:
            mx.eval(self._keys_u64)  # guard: allow-eval (release prefill BF16 staging graph immediately)

    def _flush_staging_mx(self) -> None:
        self._flush_staging_slot_mx(0)

    def append_slot_mx(
        self,
        slot: int,
        k_post_3d: mx.array,
        *,
        q_prefill_3d: mx.array | None = None,
        positions: np.ndarray | None = None,
    ) -> None:
        """Append `[H_kv, T, D]` post-RoPE keys to physical slot `slot` with deferred per-slot calibration."""
        s = _validate_slot(slot, self.batch_size)
        t_len = int(k_post_3d.shape[1])
        if t_len == 0:
            return
        if self.slot_calibrated[s]:
            self.append_decode_mx(k_post_3d, positions=positions, slot=s)
            return
        if positions is not None:
            raise ValueError(
                "Custom positions cannot be supplied to append_slot_mx before the slot is calibrated."
            )
        if self.cal_tokens is None:
            global_start = self._shared_prefix_len + int(self._suffix_lengths_np[s])
            self._calibrate_from_mx(k_post_3d, q_cal_mx=q_prefill_3d, pos_start=global_start, slot=s)
            self.append_decode_mx(k_post_3d, positions=positions, slot=s)
            return
        self._slot_staging_k[s].append(k_post_3d)
        if q_prefill_3d is not None and int(q_prefill_3d.shape[1]) > 0:
            self._slot_staging_q[s].append(q_prefill_3d)
        self._slot_n_staged[s] += t_len
        self._suffix_lengths_np[s] += t_len
        if int(self._slot_n_staged[s]) >= self.cal_tokens:
            self._flush_staging_slot_mx(s)

    def append_batch_mx(
        self,
        k_post_4d: mx.array,
        *,
        slot_idx: mx.array | Sequence[int] | np.ndarray | None = None,
        valid_lens: Sequence[int] | np.ndarray | None = None,
        q_prefill_4d: mx.array | None = None,
        positions: mx.array | np.ndarray | None = None,
    ) -> None:
        """Append batched `[B_act, H_kv, T, D]` post-RoPE keys across active `slot_idx` (zero-sync when calibrated)."""
        b_act, h_kv, t_len, d = map(int, k_post_4d.shape)
        if h_kv != self.n_kv_heads or d != self.head_dim:
            raise ValueError(f"Expected (*, {self.n_kv_heads}, T, {self.head_dim}), got {tuple(k_post_4d.shape)}")
        slots = _validate_slot_idx(slot_idx, b_act, self.batch_size, allow_duplicates=False, name="slot_idx")
        v_lens = (
            [t_len] * b_act
            if valid_lens is None
            else _validate_int_seq_nonneg(valid_lens, b_act, name="valid_lens", max_val=t_len)
        )
        pos_2d_in: np.ndarray | None = None
        if positions is not None:
            pos_2d_in = _normalize_positions_batch_np(positions, b_act, t_len, name="positions")
        if b_act == 0 or t_len == 0:
            return
        if pos_2d_in is not None:
            for bi, s in enumerate(slots):
                if v_lens[bi] > 0 and not self.slot_calibrated[s]:
                    raise ValueError(
                        f"Custom positions cannot be supplied to append_batch_mx while slot {s} is uncalibrated."
                    )
        all_cal = all(bool(self.slot_calibrated[s]) for bi, s in enumerate(slots) if v_lens[bi] > 0)
        is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu

        if all_cal and is_gpu and all(v == t_len for v in v_lens):
            assert (
                self._c_pre_all_mx is not None
                and self._mus_all_mx is not None
                and self._e0s_all_mx is not None
                and self._s_heads_all_mx is not None
            )
            cur_offs = [int(self._suffix_lengths_np[s]) for s in slots]
            max_needed = max(off + t_len for off in cur_offs)
            self._ensure_capacity(max_needed)
            assert self._keys_u64 is not None and self._positions_np is not None

            if pos_2d_in is None:
                pos_2d_np = np.stack(
                    [
                        np.arange(
                            self._shared_prefix_len + off,
                            self._shared_prefix_len + off + t_len,
                            dtype=np.uint32,
                        )
                        for off in cur_offs
                    ],
                    axis=0,
                )
                pos_mx = mx.array(pos_2d_np, dtype=mx.uint32)
            else:
                pos_2d_np = pos_2d_in
                pos_mx = mx.array(pos_2d_np, dtype=mx.uint32)

            slots_u32 = mx.array(slots, dtype=mx.uint32)
            enc_fn = encode_keys_defl240_32b_batched_gpu if self.head_dim == 256 else encode_keys_defl128_32b_batched_gpu
            packed = enc_fn(
                k_post_4d,
                pos_mx,
                slots_u32,
                self._c_pre_all_mx,
                self._mus_all_mx,
                self._e0s_all_mx,
                self._s_heads_all_mx,
                self.r_base_pad_f16_mx,
                profile=self.profile,
            )
            if self.batch_size == 1:
                off0 = cur_offs[0]
                self._keys_u64[:, off0 : off0 + t_len, :] = packed[0]
                self._positions_np[off0 : off0 + t_len] = pos_2d_np[0]
            elif len(set(cur_offs)) == 1:
                off0 = cur_offs[0]
                if slots == list(range(self.batch_size)):
                    self._keys_u64[:, :, off0 : off0 + t_len, :] = packed
                else:
                    # MLX GPU scatter does not support uint64; zero-copy view as uint32 [B, H_kv, cap, 8].
                    orig_u64 = self._keys_u64
                    keys_u32 = orig_u64.view(mx.uint32)
                    self._keys_u64 = None
                    try:
                        keys_u32[mx.array(slots, dtype=mx.int32), :, off0 : off0 + t_len, :] = packed.view(mx.uint32)
                        self._keys_u64 = keys_u32.view(mx.uint64)
                    except Exception:
                        self._keys_u64 = orig_u64
                        raise
                for bi, s in enumerate(slots):
                    self._positions_np[s, off0 : off0 + t_len] = pos_2d_np[bi]
            elif t_len == 1:
                s_i32 = mx.array(slots, dtype=mx.int32)[:, None]
                h_i32 = mx.arange(self.n_kv_heads, dtype=mx.int32)[None, :]
                t_i32 = mx.array(cur_offs, dtype=mx.int32)[:, None]
                orig_u64 = self._keys_u64
                keys_u32 = orig_u64.view(mx.uint32)
                self._keys_u64 = None
                try:
                    keys_u32[s_i32, h_i32, t_i32, :] = packed.view(mx.uint32)[:, :, 0, :]
                    self._keys_u64 = keys_u32.view(mx.uint64)
                except Exception:
                    self._keys_u64 = orig_u64
                    raise
                for bi, s in enumerate(slots):
                    self._positions_np[s, cur_offs[bi]] = pos_2d_np[bi, 0]
            else:
                for bi, s in enumerate(slots):
                    off_s = cur_offs[bi]
                    self._keys_u64[s, :, off_s : off_s + t_len, :] = packed[bi]
                    self._positions_np[s, off_s : off_s + t_len] = pos_2d_np[bi]

            for bi, s in enumerate(slots):
                off_s = cur_offs[bi]
                g_start = self._shared_prefix_len + off_s
                if positions is not None and not np.array_equal(
                    pos_2d_np[bi], np.arange(g_start, g_start + t_len, dtype=np.uint32)
                ):
                    self._slot_non_contiguous[s] = True
                    if s == 0:
                        self._non_contiguous_positions = True
                self._suffix_lengths_np[s] = off_s + t_len
            return

        # Fallback: calibrate uncalibrated slots independently or handle ragged valid_lens / CPU
        for bi, s in enumerate(slots):
            vl = v_lens[bi]
            if vl <= 0:
                continue
            k_bi = k_post_4d[bi, :, :vl, :]
            q_bi = q_prefill_4d[bi, :, :vl, :] if q_prefill_4d is not None else None
            pos_bi = pos_2d_in[bi, :vl] if pos_2d_in is not None else None
            self.append_slot_mx(s, k_bi, q_prefill_3d=q_bi, positions=pos_bi)

    def append_mx(
        self,
        k_post_mx: mx.array,
        *,
        q_prefill_mx: mx.array | None = None,
        slot_idx: mx.array | Sequence[int] | np.ndarray | None = None,
        valid_lens: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Deferred causal-window (`cal_tokens`) calibration + zero-CPU-sync GPU encode (3D `B=1` or 4D `B>=1`)."""
        if k_post_mx.ndim == 4:
            self.append_batch_mx(k_post_mx, slot_idx=slot_idx, valid_lens=valid_lens, q_prefill_4d=q_prefill_mx)
            return
        self.append_slot_mx(0, k_post_mx, q_prefill_3d=q_prefill_mx)

    def append_prefill_mx(
        self,
        k_post_mx: mx.array,
        *,
        q_prefill_mx: mx.array | None = None,
        slot: int = 0,
    ) -> None:
        """Calibrate once on first prefill chunk (capped at causal `[:2048]`, optional `q_prefill` for `e0*`), then GPU-encode."""
        if k_post_mx.ndim == 4:
            self.append_batch_mx(k_post_mx, q_prefill_4d=q_prefill_mx)
            return
        s = _validate_slot(slot, self.batch_size)
        t_len = int(k_post_mx.shape[1])
        if t_len == 0:
            return
        if not self.slot_calibrated[s]:
            if int(self._slot_n_staged[s]) > 0:
                st_k = self._slot_staging_k[s]
                st_q = self._slot_staging_q[s]
                all_k = mx.concatenate([*st_k, k_post_mx], axis=1)
                if st_q and q_prefill_mx is not None and int(q_prefill_mx.shape[1]) > 0:
                    all_q: mx.array | None = mx.concatenate([*st_q, q_prefill_mx], axis=1)
                elif st_q:
                    all_q = st_q[0] if len(st_q) == 1 else mx.concatenate(st_q, axis=1)
                else:
                    all_q = q_prefill_mx
                self._calibrate_from_mx(all_k, q_cal_mx=all_q, pos_start=self._shared_prefix_len, slot=s)
                st_k.clear()
                st_q.clear()
                self._slot_n_staged[s] = 0
                self._suffix_lengths_np[s] = 0
                self.append_decode_mx(all_k, slot=s)
                if self._keys_u64 is not None:
                    mx.eval(self._keys_u64)  # guard: allow-eval (release prefill BF16 staging graph immediately)
                return
            global_start = self._shared_prefix_len + int(self._suffix_lengths_np[s])
            self._calibrate_from_mx(k_post_mx, q_cal_mx=q_prefill_mx, pos_start=global_start, slot=s)
        self.append_decode_mx(k_post_mx, slot=s)

    def reset_slot(self, slot: int) -> None:
        """Clear a physical slot's suffix & calibration for fresh document reuse (preserving shared prefix & `r_base`)."""
        s = _validate_slot(slot, self.batch_size)
        self._suffix_lengths_np[s] = 0
        self.slot_calibrated[s] = False
        self._slot_non_contiguous[s] = False
        if s == 0:
            self._non_contiguous_positions = False
        self._slot_staging_k[s].clear()
        self._slot_staging_q[s].clear()
        self._slot_n_staged[s] = 0
        self._r_eff_slot_np[s] = None

    def rewind_slot(self, slot: int, new_offset: int) -> None:
        """Rewind physical slot `slot` to global `new_offset` (`>= shared_prefix_len`, `<= slot_lengths[slot]`)."""
        s = _validate_slot(slot, self.batch_size)
        cur_tot = self._shared_prefix_len + int(self._suffix_lengths_np[s])
        target_tot = _reject_bool_scalar(new_offset, name="new_offset")
        if target_tot < self._shared_prefix_len or target_tot > cur_tot:
            raise ValueError(
                f"Invalid rewind_slot({s}, {target_tot}) for range [{self._shared_prefix_len}, {cur_tot}]"
            )
        target_suf = target_tot - self._shared_prefix_len
        if not self.slot_calibrated[s]:
            st_k = self._slot_staging_k[s]
            st_q = self._slot_staging_q[s]
            if target_suf == 0:
                st_k.clear()
                st_q.clear()
            elif target_suf < int(self._slot_n_staged[s]):
                all_k = st_k[0] if len(st_k) == 1 else mx.concatenate(st_k, axis=1)
                st_k[:] = [all_k[:, :target_suf, :]]
                if st_q:
                    all_q = st_q[0] if len(st_q) == 1 else mx.concatenate(st_q, axis=1)
                    if int(all_q.shape[1]) > target_suf:
                        st_q[:] = [all_q[:, :target_suf, :]]
            self._slot_n_staged[s] = target_suf
        self._suffix_lengths_np[s] = target_suf

    def rewind_to(self, new_offset: int, *, slot: int = 0) -> None:
        self.rewind_slot(slot, new_offset)

    def prefix_snapshot(self, *, slot: int = 0) -> dict[str, Any]:
        s = _validate_slot(slot, self.batch_size)
        if not self.slot_calibrated[s] and int(self._slot_n_staged[s]) > 0:
            self._flush_staging_slot_mx(s)
        suf_off = int(self._suffix_lengths_np[s])
        if self._keys_u64 is None or self._positions_np is None or suf_off == 0:
            return {
                "offset": 0,
                "keys_u64": np.zeros((self.n_kv_heads, 0, 4), dtype=np.uint64),
                "positions": np.zeros((0,), dtype=np.uint32),
                "non_contiguous": False,
                "c_pre": None,
                "mus": None,
                "e0s": None,
                "r_eff": None,
                "s_heads": None,
                "mu_post": None,
            }
        keys_slice = self._keys_u64[:, :suf_off, :] if self.batch_size == 1 else self._keys_u64[s, :, :suf_off, :]
        pos_slice = self._positions_np[:suf_off] if self.batch_size == 1 else self._positions_np[s, :suf_off]
        mx.eval(keys_slice)  # guard: allow-eval (prefix snapshot copy)
        r_eff = self._r_eff_slot_np[s]
        if r_eff is None and self.slot_calibrated[s]:
            r_eff = np.empty((self.n_kv_heads, self.m_bits, self.head_dim), dtype=np.float32)
            for h in range(self.n_kv_heads):
                r_eff[h] = (self.r_base_np[h] @ make_householder_basis(self._e0s_all_np[s, h])).astype(np.float32)
        return {
            "offset": suf_off,
            "keys_u64": np.array(keys_slice, copy=True),
            "positions": pos_slice.copy(),
            "non_contiguous": bool(self._slot_non_contiguous[s]),
            "c_pre": self._c_pre_all_np[s].copy() if self.slot_calibrated[s] else None,
            "mus": self._mus_all_np[s].copy() if self.slot_calibrated[s] else None,
            "e0s": self._e0s_all_np[s].copy() if self.slot_calibrated[s] else None,
            "r_eff": r_eff.copy() if r_eff is not None else None,
            "s_heads": self._s_heads_all_np[s].copy() if self.slot_calibrated[s] else None,
            "mu_post": self._mu_post_all_np[s].copy() if self.slot_calibrated[s] else None,
        }

    def prefix_restore(self, snap: dict[str, Any], *, slot: int = 0) -> None:
        s = _validate_slot(slot, self.batch_size)
        off = _reject_bool_scalar(snap["offset"], name="offset")
        if off < 0:
            raise ValueError(f"Snapshot offset must be >= 0, got {off}")
        self._slot_staging_k[s].clear()
        self._slot_staging_q[s].clear()
        self._slot_n_staged[s] = 0
        if snap.get("c_pre") is None:
            if off > 0:
                raise ValueError("Cannot restore non-empty snapshot without calibration stats (c_pre is None).")
            self.reset_slot(s)
            return
        self._ensure_capacity(off)
        assert self._keys_u64 is not None and self._positions_np is not None
        if off > 0:
            if self.batch_size == 1:
                self._keys_u64[:, :off, :] = mx.array(snap["keys_u64"], dtype=mx.uint64)
                self._positions_np[:off] = snap["positions"]
            else:
                self._keys_u64[s, :, :off, :] = mx.array(snap["keys_u64"], dtype=mx.uint64)
                self._positions_np[s, :off] = snap["positions"]
        self._suffix_lengths_np[s] = off
        self._slot_non_contiguous[s] = bool(snap["non_contiguous"])
        if s == 0:
            self._non_contiguous_positions = bool(snap["non_contiguous"])
        self._c_pre_all_np[s] = snap["c_pre"].copy()
        self._mus_all_np[s] = snap["mus"].copy()
        self._e0s_all_np[s] = snap["e0s"].copy()
        self._s_heads_all_np[s] = snap["s_heads"].copy()
        self._r_eff_slot_np[s] = (
            snap["r_eff"].copy() if (self.batch_size == 1 and snap.get("r_eff") is not None) else None
        )
        if snap.get("mu_post") is not None:
            self._mu_post_all_np[s] = snap["mu_post"].copy()
        else:
            pos_ref = snap["positions"] if len(snap["positions"]) > 0 else np.arange(max(1, off), dtype=np.uint32)
            self._mu_post_all_np[s] = (
                self._apply_rope_np(self._c_pre_all_np[s], pos_ref).mean(axis=1) + self._mus_all_np[s]
            ).astype(np.float32)
        self.slot_calibrated[s] = True
        self._sync_cal_mx()

    def _score_sketch_u64_cpu_slot(
        self,
        q_hq_d: np.ndarray,
        u64_h_t_4: np.ndarray,
        pos_1d: np.ndarray,
        c_pre: np.ndarray,
        mus: np.ndarray,
        e0s: np.ndarray,
        r_eff: np.ndarray,
        s_heads: np.ndarray,
        *,
        ref_mu: np.ndarray | None,
    ) -> np.ndarray:
        """Pure-CPU scoring of packed `[H_kv, T_mid, 4]` uint64 sketch -> `[H_kv, T_mid]` GQA-max scores."""
        h_q, d = q_hq_d.shape
        h_kv, t_mid, _ = u64_h_t_4.shape
        gqa = h_q // h_kv
        if t_mid == 0:
            return np.zeros((h_kv, 0), dtype=np.float32)
        n_pairs = self.profile.n_pairs
        inv_f64 = self.profile.inv_freq_f64()
        ang = pos_1d.astype(np.float64)[:, None] * inv_f64[None, :]
        cos_t = np.cos(ang).astype(np.float32)  # [T, n_pairs]
        sin_t = np.sin(ang).astype(np.float32)  # [T, n_pairs]

        # Precompute prefill mean cos/sin for single-zone GQA centering
        if ref_mu is None:
            pref_ang = np.arange(2048, dtype=np.float64)[:, None] * inv_f64[None, :]
            mc_pref = np.cos(pref_ang).mean(axis=0).astype(np.float32)
            ms_pref = np.sin(pref_ang).mean(axis=0).astype(np.float32)

        out = np.full((h_kv, t_mid), -np.inf, dtype=np.float32)
        for h in range(h_kv):
            k0 = u64_h_t_4[h, :, 0]
            k1 = u64_h_t_4[h, :, 1]
            k2 = u64_h_t_4[h, :, 2]
            k3 = u64_h_t_4[h, :, 3] & MASK48_U64
            a_j = FP8_E4M3_LUT[((u64_h_t_4[h, :, 3] >> np.uint64(48)) & np.uint64(0xFF)).astype(np.int32)]
            w_j = UFP8_E4M4_LUT[(u64_h_t_4[h, :, 3] >> np.uint64(56)).astype(np.int32)]
            sh = float(s_heads[h])

            for g in range(gqa):
                qv = q_hq_d[h * gqa + g].astype(np.float32)
                qa, qb = qv[:n_pairs], qv[n_pairs : 2 * n_pairs]
                ca, cb = c_pre[h, :n_pairs], c_pre[h, n_pairs : 2 * n_pairs]
                ap = qa * ca + qb * cb
                bp = qb * ca - qa * cb
                car = cos_t @ ap + sin_t @ bp
                q_mu = float(np.dot(qv, mus[h]))
                q_nope = float(np.dot(qv[2 * n_pairs :], c_pre[h, 2 * n_pairs :])) if 2 * n_pairs < d else 0.0
                if ref_mu is None:
                    shift = -float(np.dot(ap, mc_pref) + np.dot(bp, ms_pref))
                else:
                    shift = (q_mu + q_nope) - float(np.dot(qv, ref_mu[h]))
                q0 = float(np.dot(qv, e0s[h])) * sh
                rq = r_eff[h] @ qv
                if self.head_dim == 128:
                    rq = rq.copy()
                    rq[:112] *= LAM0_D128
                    rq[112:] *= MU1_D128
                qmax = float(np.max(np.abs(rq)))
                if qmax >= 1e-8:
                    delta = qmax / 15.0
                    q_scale = delta * (1.0 / math.sqrt(float(self.m_bits))) * sh
                    kidx = np.clip(np.floor((rq / delta + 15.0) * 0.5 + 0.5).astype(np.int32), 0, 15)
                else:
                    q_scale = 0.0
                    kidx = np.zeros((self.m_bits,), dtype=np.int32)

                if self.head_dim == 256:
                    acc = np.zeros((t_mid,), dtype=np.int32)
                    for b in range(4):
                        bit_b = ((kidx >> b) & 1).astype(np.uint64)
                        q0w = np.uint64(int(np.sum(bit_b[0:64] << np.arange(64, dtype=np.uint64))))
                        q1w = np.uint64(int(np.sum(bit_b[64:128] << np.arange(64, dtype=np.uint64))))
                        q2w = np.uint64(int(np.sum(bit_b[128:192] << np.arange(64, dtype=np.uint64))))
                        q3w = np.uint64(int(np.sum(bit_b[192:240] << np.arange(48, dtype=np.uint64))))
                        p = (
                            _popcount_u64_np(k0 ^ q0w)
                            + _popcount_u64_np(k1 ^ q1w)
                            + _popcount_u64_np(k2 ^ q2w)
                            + _popcount_u64_np(k3 ^ q3w)
                        )
                        acc += (1 << b) * (240 - 2 * p)
                    s_g = (shift + car) + q0 * a_j + q_scale * w_j * acc.astype(np.float32)
                else:
                    acc0 = np.zeros((t_mid,), dtype=np.int32)
                    acc1 = np.zeros((t_mid,), dtype=np.int32)
                    for b in range(4):
                        bit_b = ((kidx >> b) & 1).astype(np.uint64)
                        q_lo = np.uint64(int(np.sum(bit_b[0:64] << np.arange(64, dtype=np.uint64))))
                        q_hi = np.uint64(int(np.sum(bit_b[64:127] << np.arange(63, dtype=np.uint64))))
                        q_hi48 = q_hi & MASK48_U64
                        p0 = _popcount_u64_np(k0 ^ q_lo) + _popcount_u64_np(k1 ^ q_hi)
                        p1 = _popcount_u64_np(k2 ^ q_lo) + _popcount_u64_np(k3 ^ q_hi48)
                        acc0 += (1 << b) * (127 - 2 * p0)
                        acc1 += (1 << b) * (112 - 2 * p1)
                    ip = acc0.astype(np.float32) + LAM_RATIO_D128 * acc1.astype(np.float32)
                    s_g = (shift + car) + q0 * a_j + q_scale * w_j * ip
                out[h] = np.maximum(out[h], s_g)
        return out

    def _shortlist_cpu_batched(
        self,
        q_3d: mx.array,
        slots: list[int],
        lens_np: np.ndarray,
        out_k: int,
    ) -> mx.array:
        mx.eval(q_3d)  # guard: allow-eval (CPU fallback path)
        q_np = np.asarray(q_3d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        b_act, h_q, _ = q_np.shape
        gqa = h_q // self.n_kv_heads
        l_pre = self._shared_prefix_len
        pre_mid = max(0, l_pre - self.n_sinks) if l_pre > 0 else 0
        has_two_zone = pre_mid > 0 and (
            self._shared_prefix_k_centered is not None or self._shared_prefix_u64 is not None
        )
        k_pre_c_np = None
        if has_two_zone and self._shared_prefix_k_centered is not None:
            mx.eval(self._shared_prefix_k_centered)  # guard: allow-eval (CPU fallback path)
            k_pre_c_np = np.asarray(self._shared_prefix_k_centered.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        pre_u64_np = None
        if has_two_zone and self._shared_prefix_u64 is not None:
            mx.eval(self._shared_prefix_u64)  # guard: allow-eval (CPU fallback path)
            pre_u64_np = np.asarray(self._shared_prefix_u64[0], dtype=np.uint64)

        k_all_np = None
        if self._keys_u64 is not None:
            mx.eval(self._keys_u64)  # guard: allow-eval (CPU fallback path)
            k_all_np = np.asarray(self._keys_u64, dtype=np.uint64)

        surv = np.full((b_act, self.n_kv_heads, out_k), -1, dtype=np.int32)
        for bi, s in enumerate(slots):
            lb = int(lens_np[bi])
            if lb <= out_k:
                surv[bi] = _select_topk_cpu_row(
                    np.zeros((self.n_kv_heads, 0), dtype=np.float32),
                    seq_len=lb,
                    out_k=out_k,
                    n_sinks=self.n_sinks,
                    n_local=self.n_local,
                )
                continue
            mid_len = lb - self.n_sinks - self.n_local
            scores_mid = np.full((self.n_kv_heads, mid_len), -np.inf, dtype=np.float32)
            ref_mu = self._shared_prefix_mu_post_np if has_two_zone else None

            if has_two_zone:
                pm = min(pre_mid, mid_len)
                if k_pre_c_np is not None:
                    for h in range(self.n_kv_heads):
                        qh = q_np[bi, h * gqa : (h + 1) * gqa]
                        kh = k_pre_c_np[h, self.n_sinks : self.n_sinks + pm]
                        scores_mid[h, :pm] = np.max(qh @ kh.T, axis=0)
                else:
                    if pre_u64_np is None or self._shared_prefix_cal is None:
                        raise ValueError("Shared prefix sketched buffers/calibration are missing.")
                    r_eff_pre = self._shared_prefix_cal.get("r_eff_np")
                    if r_eff_pre is None:
                        r_base_pre = self._shared_prefix_cal.get("r_base_np")
                        if r_base_pre is None:
                            r_base_pre = np.asarray(
                                self._shared_prefix_cal["r_base_pad_f16"].astype(mx.float32)  # guard: allow-fp32
                            )[:, :, 1:]
                        r_eff_pre = np.stack(
                            [
                                (r_base_pre[h] @ make_householder_basis(self._shared_prefix_cal["e0s_np"][h])).astype(np.float32)
                                for h in range(self.n_kv_heads)
                            ],
                            axis=0,
                        )
                    scores_mid[:, :pm] = self._score_sketch_u64_cpu_slot(
                        q_np[bi],
                        pre_u64_np[:, self.n_sinks : self.n_sinks + pm, :],
                        np.arange(self.n_sinks, self.n_sinks + pm, dtype=np.uint32),
                        self._shared_prefix_cal["c_pre_np"],
                        self._shared_prefix_cal["mus_np"],
                        self._shared_prefix_cal["e0s_np"],
                        r_eff_pre,
                        self._shared_prefix_cal["s_heads_np"],
                        ref_mu=ref_mu,
                    )
                suf_m = max(0, mid_len - pre_mid)
                suf_start = 0
                suf_dst = pre_mid
                suf_pos_base = l_pre
            else:
                suf_m = mid_len
                suf_start = max(0, self.n_sinks - l_pre)
                suf_dst = 0
                suf_pos_base = self.n_sinks

            if suf_m > 0:
                assert k_all_np is not None
                u_slot = k_all_np[:, suf_start : suf_start + suf_m, :] if self.batch_size == 1 else k_all_np[s, :, suf_start : suf_start + suf_m, :]
                if self._slot_non_contiguous[s] and self._positions_np is not None:
                    p_slot = (
                        self._positions_np[suf_start : suf_start + suf_m]
                        if self.batch_size == 1
                        else self._positions_np[s, suf_start : suf_start + suf_m]
                    )
                else:
                    p_slot = np.arange(suf_pos_base, suf_pos_base + suf_m, dtype=np.uint32)
                r_eff_s = self._r_eff_slot_np[s]
                if r_eff_s is None:
                    r_eff_s = np.stack(
                        [
                            (self.r_base_np[h] @ make_householder_basis(self._e0s_all_np[s, h])).astype(np.float32)
                            for h in range(self.n_kv_heads)
                        ],
                        axis=0,
                    )
                scores_mid[:, suf_dst : suf_dst + suf_m] = self._score_sketch_u64_cpu_slot(
                    q_np[bi],
                    u_slot,
                    p_slot,
                    self._c_pre_all_np[s],
                    self._mus_all_np[s],
                    self._e0s_all_np[s],
                    r_eff_s,
                    self._s_heads_all_np[s],
                    ref_mu=ref_mu,
                )
            surv[bi] = _select_topk_cpu_row(
                scores_mid, seq_len=lb, out_k=out_k, n_sinks=self.n_sinks, n_local=self.n_local
            )
        return mx.array(surv, dtype=mx.int32)

    def shortlist(
        self,
        q: mx.array,
        *,
        k_total: int | None = None,
        slot_idx: mx.array | Sequence[int] | np.ndarray | None = None,
        slot_lengths: mx.array | Sequence[int] | np.ndarray | None = None,
    ) -> mx.array:
        """Select top-K KV indices (`[H_kv, out_k]` for 2D `q`, or `[B_act, H_kv, out_k]` for 3D `q`, `-1` padded)."""
        eff_k = self.k_total if k_total is None else _reject_bool_scalar(k_total, name="k_total")
        if eff_k <= 0 or eff_k < self.n_sinks + self.n_local:
            raise ValueError(
                f"k_total ({eff_k}) must be > 0 and >= n_sinks + n_local ({self.n_sinks} + {self.n_local})"
            )
        # Zero-overhead B==1 single-zone D=256 fast path (before any list/numpy/slice allocations)
        if (
            self.batch_size == 1
            and self._shared_prefix_len == 0
            and slot_idx is None
            and slot_lengths is None
            and (q.ndim == 2 or int(q.shape[0]) == 1)
            and self.head_dim == 256
            and self.slot_calibrated[0]
            and mx.metal.is_available()
            and mx.default_device().type == mx.DeviceType.gpu
        ):
            seq_l0 = int(self._suffix_lengths_np[0])
            if (
                seq_l0 > eff_k
                and self._keys_u64 is not None
                and self.mus_mx is not None
                and self.e0s_mx is not None
                and self.s_heads_mx is not None
                and self.r_eff_f16_mx is not None
                and self.c_pre_mx is not None
            ):
                q_2d = q if q.ndim == 2 else q[0]
                pos_1d = None
                if self._slot_non_contiguous[0] and self._positions_np is not None:
                    mid_end = max(self.n_sinks, seq_l0 - self.n_local)
                    pos_1d = mx.array(self._positions_np[self.n_sinks : mid_end], dtype=mx.uint32)
                res_2d = hist11_exact_shortlist_defl240(
                    q_2d,
                    self.mus_mx,
                    self.e0s_mx,
                    self.s_heads_mx,
                    self.r_eff_f16_mx,
                    self.c_pre_mx,
                    self._keys_u64,
                    seq_len=seq_l0,
                    k_total=eff_k,
                    n_sinks=self.n_sinks,
                    n_local=self.n_local,
                    profile=self.profile,
                    positions=pos_1d,
                )
                return res_2d if q.ndim == 2 else res_2d[None, ...]

        squeeze_b = q.ndim == 2
        q_3d = q[None, ...] if squeeze_b else q
        b_act = int(q_3d.shape[0])
        slots = _validate_slot_idx(slot_idx, b_act, self.batch_size, allow_duplicates=True, name="slot_idx")

        if slot_lengths is None:
            lens_list = [self._shared_prefix_len + int(self._suffix_lengths_np[s]) for s in slots]
        else:
            lens_list = _validate_int_seq_nonneg(slot_lengths, b_act, name="slot_lengths")
            for bi, (s, lb) in enumerate(zip(slots, lens_list)):
                max_slot_l = self._shared_prefix_len + int(self._suffix_lengths_np[s])
                if lb > max_slot_l:
                    raise ValueError(
                        f"slot_lengths[{bi}]={lb} exceeds slot {s} populated length ({max_slot_l})"
                    )
        lens_np = np.array(lens_list, dtype=np.int32)

        max_l = int(np.max(lens_np)) if b_act > 0 else 0
        if b_act == 0 or max_l == 0:
            empty = mx.zeros((b_act, self.n_kv_heads, 0), dtype=mx.int32)
            return empty[0] if squeeze_b else empty
        out_k = min(eff_k, max_l)

        # Flush staging only when suffix tokens actually enter the middle Stage-1 scored region
        for bi, s in enumerate(slots):
            if (
                int(lens_np[bi]) > out_k
                and (int(lens_np[bi]) - self.n_local) > self._shared_prefix_len
                and not self.slot_calibrated[s]
                and int(self._slot_n_staged[s]) > 0
            ):
                self._flush_staging_slot_mx(s)

        if max_l <= eff_k:
            idx = mx.arange(out_k, dtype=mx.int32)[None, None, :]
            lens_mx = mx.array(lens_np, dtype=mx.int32)[:, None, None]
            res = mx.broadcast_to(
                mx.where(idx < lens_mx, idx, mx.array(-1, dtype=mx.int32)), (b_act, self.n_kv_heads, out_k)
            )
            return res[0] if squeeze_b else res

        if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
            res = self._shortlist_cpu_batched(q_3d, slots, lens_np, out_k)
            return res[0] if squeeze_b else res

        # Zero-overhead B==1 single-zone D=256 fast path (preserves exact pre-batched dispatch & r_eff parity)
        if (
            self.batch_size == 1
            and self._shared_prefix_len == 0
            and self.head_dim == 256
            and b_act == 1
            and slots[0] == 0
            and self._keys_u64 is not None
            and self.mus_mx is not None
            and self.e0s_mx is not None
            and self.s_heads_mx is not None
            and self.r_eff_f16_mx is not None
            and self.c_pre_mx is not None
        ):
            seq_l0 = int(lens_np[0])
            pos_1d = None
            if self._slot_non_contiguous[0] and self._positions_np is not None:
                mid_end = max(self.n_sinks, seq_l0 - self.n_local)
                pos_1d = mx.array(self._positions_np[self.n_sinks : mid_end], dtype=mx.uint32)
            res_2d = hist11_exact_shortlist_defl240(
                q_3d[0],
                self.mus_mx,
                self.e0s_mx,
                self.s_heads_mx,
                self.r_eff_f16_mx,
                self.c_pre_mx,
                self._keys_u64,
                seq_len=seq_l0,
                k_total=eff_k,
                n_sinks=self.n_sinks,
                n_local=self.n_local,
                profile=self.profile,
                positions=pos_1d,
            )
            return res_2d if squeeze_b else res_2d[None, ...]

        keys_4d = self.keys_u64_4d
        if keys_4d is None:
            keys_4d = mx.zeros(
                (self.batch_size, self.n_kv_heads, max(1, max_l - self._shared_prefix_len), 4), dtype=mx.uint64
            )
        if self._c_pre_all_mx is None:
            self._sync_cal_mx()
        assert (
            self._c_pre_all_mx is not None
            and self._mus_all_mx is not None
            and self._e0s_all_mx is not None
            and self._s_heads_all_mx is not None
        )

        # Build ragged non-contiguous positions matrix if any active long slot uses non-contiguous positions
        pos_arg = None
        any_nc = any(bool(self._slot_non_contiguous[s]) and int(lens_np[bi]) > out_k for bi, s in enumerate(slots))
        if any_nc and self._positions_np is not None:
            l_pre = self._shared_prefix_len
            pre_mid = max(0, l_pre - self.n_sinks) if l_pre > 0 else 0
            has_tz = pre_mid > 0 and (
                self._shared_prefix_k_centered is not None or self._shared_prefix_u64 is not None
            )
            suf_valid = [
                max(0, (int(lens_np[bi]) - self.n_sinks - self.n_local) - (pre_mid if has_tz else 0))
                if int(lens_np[bi]) > out_k
                else 0
                for bi in range(b_act)
            ]
            max_suf = max(suf_valid)
            if max_suf > 0:
                pos_mat = np.zeros((b_act, max_suf), dtype=np.uint32)
                suf_start = 0 if has_tz else max(0, self.n_sinks - l_pre)
                for bi, s in enumerate(slots):
                    sv = suf_valid[bi]
                    if sv > 0:
                        row = self._positions_np if self.batch_size == 1 else self._positions_np[s]
                        pos_mat[bi, :sv] = row[suf_start : suf_start + sv]
                pos_arg = mx.array(pos_mat, dtype=mx.uint32)

        fn = hist11_exact_shortlist_defl240_batched if self.head_dim == 256 else hist11_exact_shortlist_defl128_batched
        res = fn(
            q_3d,
            self._mus_all_mx,
            self._e0s_all_mx,
            self._s_heads_all_mx,
            self.r_base_pad_f16_mx,
            self._c_pre_all_mx,
            keys_4d,
            slot_lengths=lens_np,
            slot_ids=slots,
            k_total=eff_k,
            n_sinks=self.n_sinks,
            n_local=self.n_local,
            profile=self.profile,
            positions=pos_arg,
            shared_prefix_len=self._shared_prefix_len,
            shared_prefix_k_centered=self._shared_prefix_k_centered,
            shared_prefix_mu_post=self._shared_prefix_mu_post_mx,
            shared_prefix_u64=self._shared_prefix_u64,
            shared_prefix_cal=self._shared_prefix_cal,
        )
        return res[0] if squeeze_b else res

    def active_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        total = self.shared_prefix_nbytes() if include_shared_prefix else 0
        for s in range(self.batch_size):
            if self.slot_calibrated[s]:
                total += int(self.n_kv_heads * int(self._suffix_lengths_np[s]) * 32)
            else:
                total += sum(int(k.nbytes) for k in self._slot_staging_k[s])
        return total


# ===========================================================================
# D=512 Zero-Trig Causal-PC1 Cone-Deflated `Defl496-Q4-64B` & Gather (`fs-ivu0`)
# ===========================================================================

HEAD_DIM_512 = 512
N_BITS_496 = 496


def make_orthogonal_projection_d512(
    h_kv: int,
    out_bits: int = N_BITS_496,
    *,
    seed: int = 20261207,
) -> np.ndarray:
    """Deterministic per-KV-head Haar orthonormal matrix `[H_kv, out_bits, 511]` (`float32`)."""
    rng = np.random.default_rng(int(seed))
    sub_d = HEAD_DIM_512 - 1
    mats = np.empty((h_kv, out_bits, sub_d), dtype=np.float32)
    for h in range(h_kv):
        g = rng.standard_normal((sub_d, sub_d), dtype=np.float64)
        q, r = np.linalg.qr(g)
        q *= np.sign(np.diag(r))[None, :]
        mats[h] = q[:out_bits].astype(np.float32)
    return mats


def calibrate_causal_defl496(
    k_post_prefill: np.ndarray,
    *,
    r_base: np.ndarray,
    axis_mode: Literal["pc1", "mean", "e0star"] = "pc1",
    q_prefill: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Causal prefill-only calibration for zero-trig `Defl496-Q4-64B` (`D=512`, `64 B/key`; `fs-ivu0`)."""
    h_kv, cal_n, d = k_post_prefill.shape
    if d != HEAD_DIM_512:
        raise ValueError(f"Expected D=512, got {d}")
    mus = k_post_prefill.mean(axis=1).astype(np.float32)
    e0s = np.empty((h_kv, d), dtype=np.float32)
    r_eff = np.empty((h_kv, N_BITS_496, d), dtype=np.float32)
    s_heads = np.empty((h_kv,), dtype=np.float32)
    proj_unbias = float(d - 1) / float(N_BITS_496)
    sqrt_m = math.sqrt(float(N_BITS_496))

    for h in range(h_kv):
        xc = (k_post_prefill[h] - mus[h][None, :]).astype(np.float32)
        mn = float(np.linalg.norm(mus[h]))
        mu_hat = (mus[h] / mn).astype(np.float32) if mn > 1e-8 else np.eye(d, dtype=np.float32)[0]
        if axis_mode == "mean":
            e0 = mu_hat
        elif axis_mode == "pc1":
            cov = (xc.astype(np.float64).T @ xc.astype(np.float64)) / float(max(cal_n, 1))
            _, vecs = np.linalg.eigh(cov)
            e0 = vecs[:, -1].astype(np.float32)
            if float(np.dot(e0, mu_hat)) < 0.0:
                e0 = -e0
        elif axis_mode == "e0star":
            if q_prefill is None:
                raise ValueError("q_prefill is required when axis_mode='e0star'")
            h_q = int(q_prefill.shape[0])
            gqa = max(1, h_q // h_kv)
            qh = q_prefill[h * gqa : (h + 1) * gqa].reshape(-1, d)
            e0 = solve_query_weighted_e0_star(qh, xc, mu_hint=mu_hat)
        else:
            raise ValueError(f"Unsupported axis_mode={axis_mode!r}")

        e0s[h] = e0
        p_orth = make_householder_basis(e0)
        r_eff[h] = (r_base[h] @ p_orth).astype(np.float32)
        a_abs = np.abs(xc @ e0)
        y = xc @ r_eff[h].T
        y_n2 = np.sum(y * y, axis=1)
        y_l1 = np.sum(np.abs(y), axis=1)
        w_ex = np.where(
            (y_n2 > 1e-12) & (y_l1 > 1e-6),
            proj_unbias * sqrt_m * y_n2 / np.maximum(y_l1, 1e-8),
            0.0,
        )
        peak = max(float(np.max(a_abs)), float(np.max(w_ex)), 1e-3)
        s_heads[h] = np.float32(peak / 64.0)

    return {"mus": mus, "e0s": e0s, "r_eff": r_eff, "s_heads": s_heads}


def encode_keys_defl496_64b_np(
    k_post: np.ndarray,
    mus: np.ndarray,
    e0s: np.ndarray,
    r_eff: np.ndarray,
    s_heads: np.ndarray,
) -> np.ndarray:
    """Reference CPU packer `[H_kv, T, 512]` -> `[H_kv, T, 16]` `uint32` (`64 B/key`)."""
    h_kv, t_len, d = k_post.shape
    if d != HEAD_DIM_512:
        raise ValueError(f"Expected D=512, got {d}")
    if t_len == 0:
        return np.zeros((h_kv, 0, 16), dtype=np.uint32)
    xc = (k_post - mus[:, None, :]).astype(np.float32)
    a_exact = np.einsum("htd,hd->ht", xc, e0s)
    y = np.einsum("htd,hmd->htm", xc, r_eff)
    y_norm2 = np.sum(y * y, axis=-1)
    y_l1 = np.sum(np.abs(y), axis=-1)
    proj_unbias = float(d - 1) / float(N_BITS_496)
    w_exact = np.where(
        (y_norm2 > 1e-12) & (y_l1 > 1e-6),
        proj_unbias * math.sqrt(float(N_BITS_496)) * y_norm2 / np.maximum(y_l1, 1e-8),
        0.0,
    ).astype(np.float32)

    sh = s_heads[:, None]
    bits = ((y >= 0.0) & (y_norm2[:, :, None] > 1e-12)).astype(np.uint32)
    out = np.zeros((h_kv, t_len, 16), dtype=np.uint32)
    shifts32 = np.arange(32, dtype=np.uint32)[None, None, :]
    for w in range(15):
        out[:, :, w] = np.sum(bits[:, :, w * 32 : (w + 1) * 32] << shifts32, axis=-1, dtype=np.uint32)
    shifts16 = np.arange(16, dtype=np.uint32)[None, None, :]
    k15_bits = np.sum(bits[:, :, 480:496] << shifts16, axis=-1, dtype=np.uint32)
    a_u8 = encode_fp8_e4m3(a_exact / sh).astype(np.uint32)
    w_u8 = encode_ufp8_e4m4(w_exact / sh).astype(np.uint32)
    out[:, :, 15] = k15_bits | (a_u8 << np.uint32(16)) | (w_u8 << np.uint32(24))
    return out


@lru_cache(maxsize=4)
def _build_encode_keys_defl496_notrig_gpu_kernel():
    proj_const = (511.0 / 496.0) * math.sqrt(496.0)
    header = f"""
#include <metal_stdlib>
using namespace metal;
{_METAL_ADDRSPACE_HELPERS}
constant constexpr float PROJ_UNBIAS_SQRT496 = {proj_const:.10f}f;

static inline uint encode_fp8_e4m3_d512(float xf) {{
    uint neg = (xf < 0.0f) ? 0x80u : 0u;
    float ax = metal::min(metal::abs(xf), 448.0f);
    uint code = 0u;
    if (ax < 0.015625f) {{
        int q_sub = clamp(int(metal::rint(ax * 512.0f)), 0, 8);
        code = uint(q_sub);
    }} else {{
        int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
        float pow2 = metal::exp2(float(exp_u));
        int mant = int(metal::rint((ax / pow2 - 1.0f) * 8.0f));
        if (mant >= 8) {{ mant = 0; exp_u += 1; }}
        if (exp_u > 8 || (exp_u == 8 && mant >= 7)) {{ exp_u = 8; mant = 6; }}
        code = (uint(exp_u + 7) << 3) | uint(mant);
    }}
    return (code == 0u) ? 0u : (neg | code);
}}

static inline uint encode_ufp8_e4m4_d512(float xf) {{
    if (xf < 1e-6f) return 0u;
    float ax = metal::clamp(xf, 0.0f, 496.0f);
    if (ax < 0.015625f) {{
        int q_sub = clamp(int(metal::rint(ax * 1024.0f)), 0, 16);
        return uint(q_sub);
    }}
    int exp_u = clamp(int(metal::floor(metal::log2(ax))), -6, 8);
    float pow2 = metal::exp2(float(exp_u));
    int mant = int(metal::rint((ax / pow2 - 1.0f) * 16.0f));
    if (mant >= 16) {{ mant = 0; exp_u += 1; }}
    if (exp_u > 8) {{ exp_u = 8; mant = 15; }}
    return (uint(exp_u + 7) << 4) | uint(mant);
}}
"""
    source = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = threadgroup_position_in_grid.y;
    const uint kv_h = threadgroup_position_in_grid.z;
    const uint t_len = uint(K_shape[1]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float kc_sh[512];
    threadgroup uint s_sh[512];
    threadgroup float sg_a[8];
    threadgroup float sg_n2[8];
    threadgroup float sg_l1[8];

    const uint h_base = kv_h * 512u;
    const size_t k_base = (size_t(kv_h) * t_len + t) * 512u;
    float kc0 = float(K[k_base + tid]) - mus[h_base + tid];
    float kc1 = float(K[k_base + tid + 256u]) - mus[h_base + tid + 256u];
    kc_sh[tid] = kc0;
    kc_sh[tid + 256u] = kc1;

    float p_a = simd_sum(kc0 * e0s[h_base + tid] + kc1 * e0s[h_base + tid + 256u]);
    if (lane == 0u) sg_a[sg] = p_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y0 = 0.0f;
    {
        const size_t r_base = (size_t(kv_h) * 496u + tid) * 512u;
        float acc = 0.0f;
        for (uint j = 0; j < 512u; j += 4u) {
            half4 rv = *_as_f16x4(r_eff_f16 + r_base + j);
            acc = metal::fma(float(rv.x), kc_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), kc_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), kc_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), kc_sh[j + 3u], acc);
        }
        y0 = acc;
    }
    float y1 = 0.0f;
    if (tid + 256u < 496u) {
        const size_t r_base = (size_t(kv_h) * 496u + (tid + 256u)) * 512u;
        float acc = 0.0f;
        for (uint j = 0; j < 512u; j += 4u) {
            half4 rv = *_as_f16x4(r_eff_f16 + r_base + j);
            acc = metal::fma(float(rv.x), kc_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), kc_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), kc_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), kc_sh[j + 3u], acc);
        }
        y1 = acc;
    }

    float p_n2 = simd_sum(y0 * y0 + y1 * y1);
    float p_l1 = simd_sum(metal::abs(y0) + metal::abs(y1));
    if (lane == 0u) {
        sg_n2[sg] = p_n2;
        sg_l1[sg] = p_l1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3]
                  + sg_n2[4] + sg_n2[5] + sg_n2[6] + sg_n2[7];
    float y_l1    = sg_l1[0] + sg_l1[1] + sg_l1[2] + sg_l1[3]
                  + sg_l1[4] + sg_l1[5] + sg_l1[6] + sg_l1[7];
    bool valid = (y_norm2 > 1e-12f);
    s_sh[tid] = (valid && (y0 >= 0.0f)) ? 1u : 0u;
    s_sh[tid + 256u] = ((tid + 256u < 496u) && valid && (y1 >= 0.0f)) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        uint word = 0u;
        if (tid < 15u) {
            uint base = tid * 32u;
            for (uint i = 0; i < 32u; ++i) word |= (s_sh[base + i] << i);
        } else {
            for (uint i = 0; i < 16u; ++i) word |= (s_sh[480u + i] << i);
            float a_exact = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3]
                          + sg_a[4] + sg_a[5] + sg_a[6] + sg_a[7];
            float w_ex = (valid && y_l1 > 1e-6f)
                ? (PROJ_UNBIAS_SQRT496 * y_norm2 / metal::max(y_l1, 1e-8f))
                : 0.0f;
            float sh = s_heads[kv_h];
            uint a_u8 = encode_fp8_e4m3_d512(a_exact / sh);
            uint w_u8 = encode_ufp8_e4m4_d512(w_ex / sh);
            word |= (a_u8 << 16) | (w_u8 << 24);
        }
        out_u32[(size_t(kv_h) * t_len + t) * 16u + tid] = word;
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_encode_keys_defl496_notrig_gpu",
        input_names=["K", "mus", "e0s", "s_heads", "r_eff_f16"],
        output_names=["out_u32"],
        header=header,
        source=source,
    )


def encode_keys_defl496_64b_gpu(
    k_post_h_t_512: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
) -> mx.array:
    """Zero-sync Metal GPU packer `[H_kv, T, 512]` -> `[H_kv, T, 16]` `uint32` (`64 B/key`; `fs-ivu0`)."""
    k_c = mx.contiguous(k_post_h_t_512)
    h_kv, t_len = int(k_c.shape[0]), int(k_c.shape[1])
    if t_len == 0:
        return mx.zeros((h_kv, 0, 16), dtype=mx.uint32)
    (out_u32,) = _build_encode_keys_defl496_notrig_gpu_kernel()(
        inputs=[k_c, mus_f32, e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(h_kv, t_len, 16)],
        output_dtypes=[mx.uint32],
        grid=(256, t_len, h_kv),
        threadgroup=(256, 1, 1),
    )
    return out_u32


@lru_cache(maxsize=16)
def _build_q_prep_defl496_notrig_kernel(gqa_ratio: int, q_bits: int = 4):
    assert q_bits in (2, 3, 4)
    max_level = float((1 << q_bits) - 1)
    max_kidx = (1 << q_bits) - 1
    n_words_q = q_bits * 16
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + f"constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(496.0):.10f}f;\n"
        + f"constant constexpr float MAX_LVL = {max_level:.1f}f;\n"
        + f"constant constexpr int MAX_KIDX = {max_kidx};\n"
    )
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint Q_BITS = {q_bits}u;
    constexpr uint N_WORDS_Q = {n_words_q}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint q_h = threadgroup_position_in_grid.y;
    const uint kv_h = q_h / GQA;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[512];
    threadgroup float rq_sh[512];
    threadgroup uint kidx_sh[512];

    float q0_v = float(Q[q_h * 512u + tid]);
    float q1_v = float(Q[q_h * 512u + tid + 256u]);
    q_sh[tid] = q0_v;
    q_sh[tid + 256u] = q1_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_e0 = simd_sum(q0_v * float(e0s[kv_h * 512u + tid]) + q1_v * float(e0s[kv_h * 512u + tid + 256u]));
    threadgroup float sg_e0[8];
    if (lane == 0u) sg_e0[sg] = p_e0;

    float rq0 = 0.0f;
    {{
        auto r_row = r_eff_f16 + (size_t(kv_h) * 496u + tid) * 512u;
        float acc = 0.0f;
        for (uint j = 0; j < 512u; j += 4u) {{
            half4 rv = *_as_f16x4(r_row + j);
            acc = metal::fma(float(rv.x), q_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_sh[j + 3u], acc);
        }}
        rq0 = acc;
    }}
    float rq1 = 0.0f;
    if (tid + 256u < 496u) {{
        auto r_row = r_eff_f16 + (size_t(kv_h) * 496u + (tid + 256u)) * 512u;
        float acc = 0.0f;
        for (uint j = 0; j < 512u; j += 4u) {{
            half4 rv = *_as_f16x4(r_row + j);
            acc = metal::fma(float(rv.x), q_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_sh[j + 3u], acc);
        }}
        rq1 = acc;
    }}
    rq_sh[tid] = rq0;
    rq_sh[tid + 256u] = rq1;

    float mx_v = simd_max(metal::max(metal::abs(rq0), metal::abs(rq1)));
    threadgroup float sg_mx[8];
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_e0 = 0.0f, qmax = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {{
        q_e0 += sg_e0[s];
        qmax  = metal::max(qmax, sg_mx[s]);
    }}
    float sh = s_heads[kv_h];
    q_e0 *= sh;

    uint ki0 = 0u, ki1 = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / MAX_LVL;
        q_scale = delta * INV_SQRT_M * sh;
        ki0 = uint(clamp(int(metal::floor((rq0 / delta + MAX_LVL) * 0.5f + 0.5f)), 0, MAX_KIDX));
        if (tid + 256u < 496u) {{
            ki1 = uint(clamp(int(metal::floor((rq1 / delta + MAX_LVL) * 0.5f + 0.5f)), 0, MAX_KIDX));
        }}
    }}
    kidx_sh[tid] = ki0;
    kidx_sh[tid + 256u] = ki1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        q_meta[q_h * 2u + 0u] = q_e0;
        q_meta[q_h * 2u + 1u] = q_scale;
    }}
    if (tid < N_WORDS_Q) {{
        uint b = tid >> 4;
        uint w = tid & 15u;
        uint base = w * 32u;
        uint lim = (w == 15u) ? 16u : 32u;
        uint word = 0u;
        for (uint i = 0; i < lim; ++i) {{
            word |= (((kidx_sh[base + i] >> b) & 1u) << i);
        }}
        q_planes[q_h * N_WORDS_Q + tid] = word;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_q_prep_defl496_notrig_gqa{gqa_ratio}_qb{q_bits}",
        input_names=["Q", "e0s", "s_heads", "r_eff_f16"],
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=16)
def _build_defl496_notrig_hist11_stage1_kernel(gqa_ratio: int, q_bits: int = 4, keys_per_thread: int = 2):
    assert q_bits in (2, 3, 4)
    assert keys_per_thread in (1, 2, 4)
    n_words_q = q_bits * 16
    header = metal_fp8_lut_header()
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint Q_BITS = {q_bits}u;
    constexpr uint N_WORDS_Q = {n_words_q}u;
    constexpr uint KPT = {keys_per_thread}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = threadgroup_position_in_grid.y;
    const uint L_stride = keys_u32_shape[1];
    const uint start_idx = uint(slice_cfg[0]);
    const uint out_len = uint(slice_cfg[1]);

    threadgroup uint q_sh[GQA * N_WORDS_Q];
    threadgroup float qm_sh[GQA * 2u];
    threadgroup atomic_uint tg_hist[2048];

    const uint q_base = kv_h * GQA * N_WORDS_Q;
    for (uint i = tid; i < GQA * N_WORDS_Q; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 2u) qm_sh[tid] = q_meta[kv_h * GQA * 2u + tid];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tg_t0 = threadgroup_position_in_grid.x * (256u * KPT);
    const size_t kv_row_base = size_t(kv_h) * L_stride;
    const size_t ord_row_base = size_t(kv_h) * out_len;

    for (uint rep = 0; rep < KPT; ++rep) {{
        const uint t = tg_t0 + rep * 256u + tid;
        if (t >= out_len) break;
        auto kp = _as_u32x4(keys_u32 + (kv_row_base + (start_idx + t)) * 16u);
        const uint4 k0 = kp[0];
        const uint4 k1 = kp[1];
        const uint4 k2 = kp[2];
        const uint4 k3 = kp[3];
        const uint k15 = k3.w & 0xFFFFu;
        const float a_j = float(FP8_E4M3_LUT[(k3.w >> 16) & 0xFFu]);
        const float w_j = float(UFP8_E4M4_LUT[k3.w >> 24]);

        float kv_s = -INFINITY;
        #pragma unroll
        for (uint g = 0; g < GQA; ++g) {{
            const uint qb = g * N_WORDS_Q;
            int acc = 0;
            #pragma unroll
            for (uint b = 0; b < Q_BITS; ++b) {{
                const uint bb = qb + b * 16u;
                int p = int(metal::popcount(q_sh[bb +  0u] ^ k0.x))
                      + int(metal::popcount(q_sh[bb +  1u] ^ k0.y))
                      + int(metal::popcount(q_sh[bb +  2u] ^ k0.z))
                      + int(metal::popcount(q_sh[bb +  3u] ^ k0.w))
                      + int(metal::popcount(q_sh[bb +  4u] ^ k1.x))
                      + int(metal::popcount(q_sh[bb +  5u] ^ k1.y))
                      + int(metal::popcount(q_sh[bb +  6u] ^ k1.z))
                      + int(metal::popcount(q_sh[bb +  7u] ^ k1.w))
                      + int(metal::popcount(q_sh[bb +  8u] ^ k2.x))
                      + int(metal::popcount(q_sh[bb +  9u] ^ k2.y))
                      + int(metal::popcount(q_sh[bb + 10u] ^ k2.z))
                      + int(metal::popcount(q_sh[bb + 11u] ^ k2.w))
                      + int(metal::popcount(q_sh[bb + 12u] ^ k3.x))
                      + int(metal::popcount(q_sh[bb + 13u] ^ k3.y))
                      + int(metal::popcount(q_sh[bb + 14u] ^ k3.z))
                      + int(metal::popcount(q_sh[bb + 15u] ^ k15));
                acc += (1 << b) * (496 - 2 * p);
            }}
            float s_g = metal::fma(qm_sh[g * 2u + 0u], a_j, qm_sh[g * 2u + 1u] * w_j * float(acc));
            kv_s = metal::max(kv_s, s_g);
        }}

        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u;
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[ord_row_base + t] = ord16;
        atomic_fetch_add_explicit(&tg_hist[uint(ord16 >> 5)], 1u, memory_order_relaxed);
    }}

    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(kv_h) * 2048u);
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_defl496_notrig_hist11_gqa{gqa_ratio}_qb{q_bits}_kpt{keys_per_thread}",
        input_names=["q_planes", "q_meta", "keys_u32", "slice_cfg"],
        output_names=["kv_ord16", "hist"],
        header=header,
        source=source,
    )


def hist11_exact_shortlist_defl496_notrig(
    q_2d: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_eff_f16: mx.array,
    keys_u32: mx.array,
    *,
    seq_len: int,
    k_total: int = 512,
    n_sinks: int = 16,
    n_local: int = 128,
    q_bits: int = 4,
    keys_per_thread: int = 2,
) -> mx.array:
    """Zero-trig `D=512` `Defl496-Q4-64B` `Hist11Exact` shortlist (`[H_kv, k_total]` `int32`; `fs-ivu0`)."""
    eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
    seq_l = _reject_bool_scalar(seq_len, name="seq_len")
    if seq_l < 0 or seq_l > int(keys_u32.shape[1]):
        raise ValueError(f"seq_len={seq_l} out of bounds for keys_u32 capacity {int(keys_u32.shape[1])}")
    h_q = int(q_2d.shape[0])
    h_kv = int(keys_u32.shape[0])
    gqa = h_q // h_kv
    if seq_l <= eff_k:
        return mx.broadcast_to(mx.arange(seq_l, dtype=mx.int32)[None, :], (h_kv, seq_l))

    local_start = seq_l - eff_nl
    mid_len = local_start - eff_ns
    k_mid = min(eff_k - eff_ns - eff_nl, mid_len)
    total_k = eff_ns + k_mid + eff_nl

    prep_k = _build_q_prep_defl496_notrig_kernel(gqa, q_bits)
    q_planes, q_meta = prep_k(  # guard: allow-fp32
        inputs=[mx.contiguous(q_2d), e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(h_q, q_bits * 16), (h_q, 2)],
        output_dtypes=[mx.uint32, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )

    s1_k = _build_defl496_notrig_hist11_stage1_kernel(gqa, q_bits, keys_per_thread)
    slice_cfg = mx.array([eff_ns, mid_len], dtype=mx.uint32)
    stride_tg = 256 * keys_per_thread
    n_tg1 = (mid_len + stride_tg - 1) // stride_tg
    kv_ord16, hist = s1_k(
        inputs=[q_planes, q_meta, keys_u32, slice_cfg],
        output_shapes=[(h_kv, mid_len), (h_kv, 2048)],
        output_dtypes=[mx.uint16, mx.uint32],
        grid=(n_tg1 * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
        init_value=0,
    )

    s2_k = _build_hist11_compact_split_kernel()
    strict_cap = max(1, k_mid)
    bnd_cap = max(MAX_EXACT_BND, k_mid)
    n_splits = 1 if k_mid == 0 else _choose_hist11_compact_splits(h_kv, mid_len, strict_cap, bnd_cap)
    cfg2 = mx.array(
        [k_mid, eff_ns, eff_ns, local_start, eff_nl, n_splits, strict_cap, bnd_cap],
        dtype=mx.uint32,
    )
    split_strict, split_bnd_idx, split_bnd_ord, split_cnt, bnd_meta = s2_k(
        inputs=[kv_ord16, hist, cfg2],
        output_shapes=[
            (h_kv, n_splits, strict_cap),
            (h_kv, n_splits, bnd_cap),
            (h_kv, n_splits, bnd_cap),
            (h_kv, n_splits, 2),
            (h_kv, 8),
        ],
        output_dtypes=[mx.int32, mx.int32, mx.uint16, mx.uint32, mx.uint32],
        grid=(n_splits * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )

    s3_k = _build_hist11_bnd_finalize_kernel()
    (surv,) = s3_k(
        inputs=[split_strict, split_bnd_idx, split_bnd_ord, split_cnt, bnd_meta],
        output_shapes=[(h_kv, total_k)],
        output_dtypes=[mx.int32],
        grid=(256, h_kv, 1),
        threadgroup=(256, 1, 1),
    )
    return surv


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_d512_bf16_kernel(
    gqa_ratio: int,
    layout: Literal["th", "ht"],
    scale: float,
    num_splits: int = 4,
    n_sg: int = 4,
):
    """Zero-copy 4D Split-K BF16 FlashDecoding for `D=512` (`elems=16` via `4 x bfloat4`; `fs-ivu0`)."""
    assert layout in ("th", "ht")
    assert n_sg in (4, 8)
    single_pass = num_splits == 1
    if layout == "th":
        addr_code = """
        const size_t L_CAP = size_t(K_shape[1]);
        const size_t H_KV = size_t(K_shape[2]);
        const size_t slot_base = size_t(slot_id) * L_CAP * H_KV * 512u;
        """
        tok_addr = "slot_base + (size_t(tok_i) * H_KV + size_t(kv_h)) * 512u + d0"
    else:
        addr_code = """
        const size_t H_KV = size_t(K_shape[1]);
        const size_t L_CAP = size_t(K_shape[2]);
        const size_t slot_h_base = (size_t(slot_id) * H_KV + size_t(kv_h)) * L_CAP * 512u;
        """
        tok_addr = "slot_h_base + size_t(tok_i) * 512u + d0"

    if single_pass:
        out_names = ["out"]
        epilogue_store = """
        float inv_l = (l_all > 1e-12f) ? (1.0f / l_all) : 0.0f;
        const size_t o_base = size_t(q_h) * 512u + d0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < N_SG; ++s) {
                acc = metal::fma(sh_o[s * 512u + d0 + i], w_sg[s], acc);
            }
            out[o_base + i] = bfloat(acc * inv_l);
        }
        """
    else:
        out_names = ["o_out", "m_out", "l_out"]
        epilogue_store = """
        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }
        const size_t o_base = size_t(out_slot) * 512u + d0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < N_SG; ++s) {
                acc = metal::fma(sh_o[s * 512u + d0 + i], w_sg[s], acc);
            }
            o_out[o_base + i] = acc;
        }
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 16u;
{addr_code}

    float4 q_reg[4];
    auto qp = _as_bf4(Q + size_t(q_h) * 512u + d0);
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {{
        bfloat4 qv = qp[r];
        q_reg[r] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
    }}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float4 o_reg[4] = {{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)}};

    const uint surv_base = surv_h * top_k;
    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        const size_t tok_base = {tok_addr};
        auto kp = _as_bf4(K + tok_base);
        auto vp = _as_bf4(V + tok_base);

        float4 p4 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {{
            bfloat4 kv = kp[r];
            bfloat4 vraw = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            vv[r] = float4(float(vraw[0]), float(vraw[1]), float(vraw[2]), float(vraw[3]));
            p4 = metal::fma(q_reg[r], kf, p4);
        }}
        float score = simd_sum(p4.x + p4.y + p4.z + p4.w) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = (l_val > 0.0f) ? metal::exp(m_val - m_new) : 0.0f;
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {{
            o_reg[r] = metal::fma(o_reg[r], alpha, p * vv[r]);
        }}
    }}

    threadgroup float sh_m[N_SG];
    threadgroup float sh_l[N_SG];
    threadgroup float sh_o[N_SG * 512u];
    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {{
        sh_o[sg * 512u + d0 + r * 4u + 0u] = o_reg[r].x;
        sh_o[sg * 512u + d0 + r * 4u + 1u] = o_reg[r].y;
        sh_o[sg * 512u + d0 + r * 4u + 2u] = o_reg[r].z;
        sh_o[sg * 512u + d0 + r * 4u + 3u] = o_reg[r].w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {{
            if (sh_l[s] > 0.0f) m_all = metal::max(m_all, sh_m[s]);
        }}
        float l_all = 0.0f;
        float w_sg[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}
{epilogue_store}
    }}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_bf16_{layout}_d512_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}",
        input_names=["Q", "K", "V", "survivors", "cfg"],
        output_names=out_names,
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_bf16_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    *,
    layout: Literal["th", "ht"] = "th",
    slot_id: int = 0,
    scale: float = 1.0,
    num_splits: int = 4,
    n_sg: int = 4,
) -> mx.array:
    """Zero-copy 4D Split-K BF16 FlashDecoding for `D=512` (`[H_q, 512]` bf16; `fs-ivu0`)."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_d512_bf16_kernel(gqa, layout, float(scale), num_splits, n_sg)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
    inputs = [mx.contiguous(q_bf16), k_4d_bf16, v_4d_bf16, mx.contiguous(survivors_i32.astype(mx.int32)), cfg]
    if num_splits == 1:
        (out,) = kern(
            inputs=inputs,
            output_shapes=[(h_q, HEAD_DIM_512)],
            output_dtypes=[mx.bfloat16],
            grid=(32, n_sg, h_q),
            threadgroup=(32, n_sg, 1),
        )
        return out
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(h_q, num_splits, HEAD_DIM_512), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, h_q),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits)


@lru_cache(maxsize=32)
def _build_sparse_gather_sdpa_4d_d512_kvi8_th_kernel(
    gqa_ratio: int,
    scale: float,
    num_splits: int = 4,
    n_sg: int = 4,
    qh_per_tg: int = 2,
):
    """Zero-copy 4D Split-K `fast-gemma4` symmetric `kv_i8` (`int8` + `fp16` per-token-head scale, `TH`, `D=512`; `fs-ivu0`)."""
    assert n_sg in (4, 8)
    assert qh_per_tg in (1, 2)
    assert gqa_ratio % qh_per_tg == 0
    single_pass = num_splits == 1

    if qh_per_tg == 1:
        q_load = """
    float4 q0[4];
    auto qp0 = _as_bf4(Q + size_t(q_h0) * 512u + d0);
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        bfloat4 qv = qp0[r];
        q0[r] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
    }
    float m0 = -1e30f, l0 = 0.0f;
    float4 o0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        """
        loop_body = """
        float4 p0 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            vec<int8_t, 4> kv = kp[r];
            vec<int8_t, 4> vr = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            p0 = metal::fma(q0[r], kf, p0);
        }
        float sc0 = simd_sum(p0.x + p0.y + p0.z + p0.w) * ksc * SCALE;
        float mn0 = metal::max(m0, sc0);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float e0 = metal::exp(sc0 - mn0);
        l0 = metal::fma(l0, a0, e0);
        m0 = mn0;
        float pv0 = e0 * vsc;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) o0[r] = metal::fma(o0[r], a0, pv0 * vv[r]);
        """
        sh_decl = """
    threadgroup float sh_m0[N_SG], sh_l0[N_SG];
    threadgroup float sh_o0[N_SG * 512u];
    if (lane == 0u) { sh_m0[sg] = m0; sh_l0[sg] = l0; }
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        sh_o0[sg * 512u + d0 + r * 4u + 0u] = o0[r].x;
        sh_o0[sg * 512u + d0 + r * 4u + 1u] = o0[r].y;
        sh_o0[sg * 512u + d0 + r * 4u + 2u] = o0[r].z;
        sh_o0[sg * 512u + d0 + r * 4u + 3u] = o0[r].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        if single_pass:
            out_names = ["out"]
            reduce_code = """
    if (sg == 0u) {
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l0[s] > 0.0f) ma = metal::max(ma, sh_m0[s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {
            float ws = (sh_l0[s] > 0.0f) ? metal::exp(sh_m0[s] - ma) : 0.0f;
            w[s] = ws; la += sh_l0[s] * ws;
        }
        float il = (la > 1e-12f) ? (1.0f / la) : 0.0f;
        const size_t ob = size_t(q_h0) * 512u + d0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < N_SG; ++s) acc = metal::fma(sh_o0[s * 512u + d0 + i], w[s], acc);
            out[ob + i] = bfloat(acc * il);
        }
    }
            """
        else:
            out_names = ["o_out", "m_out", "l_out"]
            reduce_code = """
    if (sg == 0u) {
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l0[s] > 0.0f) ma = metal::max(ma, sh_m0[s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {
            float ws = (sh_l0[s] > 0.0f) ? metal::exp(sh_m0[s] - ma) : 0.0f;
            w[s] = ws; la += sh_l0[s] * ws;
        }
        const uint os = q_h0 * NUM_SPLITS + split_id;
        if (lane == 0u) { m_out[os] = ma; l_out[os] = la; }
        const size_t ob = size_t(os) * 512u + d0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < N_SG; ++s) acc = metal::fma(sh_o0[s * 512u + d0 + i], w[s], acc);
            o_out[ob + i] = acc;
        }
    }
            """
    else:
        assert n_sg == 4, "qh_per_tg=2 requires n_sg=4 to fit 16 KB TG SRAM"
        q_load = """
    float4 q0[4], q1[4];
    auto qp0 = _as_bf4(Q + size_t(q_h0) * 512u + d0);
    auto qp1 = _as_bf4(Q + size_t(q_h0 + 1u) * 512u + d0);
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        bfloat4 v0 = qp0[r], v1 = qp1[r];
        q0[r] = float4(float(v0[0]), float(v0[1]), float(v0[2]), float(v0[3]));
        q1[r] = float4(float(v1[0]), float(v1[1]), float(v1[2]), float(v1[3]));
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float4 o0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 o1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        """
        loop_body = """
        float4 p0 = float4(0.0f), p1 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            vec<int8_t, 4> kv = kp[r];
            vec<int8_t, 4> vr = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            p0 = metal::fma(q0[r], kf, p0);
            p1 = metal::fma(q1[r], kf, p1);
        }
        float sc0 = simd_sum(p0.x + p0.y + p0.z + p0.w) * ksc * SCALE;
        float sc1 = simd_sum(p1.x + p1.y + p1.z + p1.w) * ksc * SCALE;
        float mn0 = metal::max(m0, sc0), mn1 = metal::max(m1, sc1);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float a1 = (l1 > 0.0f) ? metal::exp(m1 - mn1) : 0.0f;
        float e0 = metal::exp(sc0 - mn0), e1 = metal::exp(sc1 - mn1);
        l0 = metal::fma(l0, a0, e0); m0 = mn0;
        l1 = metal::fma(l1, a1, e1); m1 = mn1;
        float pv0 = e0 * vsc, pv1 = e1 * vsc;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            o0[r] = metal::fma(o0[r], a0, pv0 * vv[r]);
            o1[r] = metal::fma(o1[r], a1, pv1 * vv[r]);
        }
        """
        sh_decl = """
    threadgroup float sh_m[2][N_SG], sh_l[2][N_SG];
    threadgroup float sh_o[2][N_SG * 512u];
    if (lane == 0u) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
    }
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        sh_o[0][sg * 512u + d0 + r * 4u + 0u] = o0[r].x;
        sh_o[0][sg * 512u + d0 + r * 4u + 1u] = o0[r].y;
        sh_o[0][sg * 512u + d0 + r * 4u + 2u] = o0[r].z;
        sh_o[0][sg * 512u + d0 + r * 4u + 3u] = o0[r].w;
        sh_o[1][sg * 512u + d0 + r * 4u + 0u] = o1[r].x;
        sh_o[1][sg * 512u + d0 + r * 4u + 1u] = o1[r].y;
        sh_o[1][sg * 512u + d0 + r * 4u + 2u] = o1[r].z;
        sh_o[1][sg * 512u + d0 + r * 4u + 3u] = o1[r].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        if single_pass:
            out_names = ["out"]
            reduce_code = """
    if (sg < 2u) {
        uint hh = sg;
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l[hh][s] > 0.0f) ma = metal::max(ma, sh_m[hh][s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {
            float ws = (sh_l[hh][s] > 0.0f) ? metal::exp(sh_m[hh][s] - ma) : 0.0f;
            w[s] = ws; la += sh_l[hh][s] * ws;
        }
        float il = (la > 1e-12f) ? (1.0f / la) : 0.0f;
        const size_t ob = size_t(q_h0 + hh) * 512u + d0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < N_SG; ++s) acc = metal::fma(sh_o[hh][s * 512u + d0 + i], w[s], acc);
            out[ob + i] = bfloat(acc * il);
        }
    }
            """
        else:
            out_names = ["o_out", "m_out", "l_out"]
            reduce_code = """
    if (sg < 2u) {
        uint hh = sg;
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) if (sh_l[hh][s] > 0.0f) ma = metal::max(ma, sh_m[hh][s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0; s < N_SG; ++s) {
            float ws = (sh_l[hh][s] > 0.0f) ? metal::exp(sh_m[hh][s] - ma) : 0.0f;
            w[s] = ws; la += sh_l[hh][s] * ws;
        }
        const uint os = (q_h0 + hh) * NUM_SPLITS + split_id;
        if (lane == 0u) { m_out[os] = ma; l_out[os] = la; }
        const size_t ob = size_t(os) * 512u + d0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0; s < N_SG; ++s) acc = metal::fma(sh_o[hh][s * 512u + d0 + i], w[s], acc);
            o_out[ob + i] = acc;
        }
    }
            """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr uint QH_PER_TG = {qh_per_tg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h0 = threadgroup_position_in_grid.z * QH_PER_TG;
    const uint kv_h = q_h0 / GQA;
    const uint surv_rows = survivors_shape[0];
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == Q_shape[0]) ? q_h0 : kv_h);
    const uint slot_id = uint(cfg[0]);
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 16u;

    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const size_t slot_tok_base = size_t(slot_id) * L_CAP * H_KV;
{q_load}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);
    const uint surv_base = surv_h * top_k;

    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
        const size_t th_idx = slot_tok_base + size_t(tok_i) * H_KV + size_t(kv_h);
        const float ksc = float(K_s[th_idx]);
        const float vsc = float(V_s[th_idx]);
        const size_t vec_off = th_idx * 512u + d0;
        auto kp = _as_i8x4(K + vec_off);
        auto vp = _as_i8x4(V + vec_off);
{loop_body}
    }}
{sh_decl}
{reduce_code}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_kvi8_th_d512_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}_qh{qh_per_tg}",
        input_names=["Q", "K", "K_s", "V", "V_s", "survivors", "cfg"],
        output_names=out_names,
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_kvi8_th_metal(
    q_bf16: mx.array,
    k_i8_4d: mx.array,
    k_s_3d: mx.array,
    v_i8_4d: mx.array,
    v_s_3d: mx.array,
    survivors_i32: mx.array,
    *,
    slot_id: int = 0,
    scale: float = 1.0,
    num_splits: int = 4,
    n_sg: int = 4,
    qh_per_tg: int = 2,
) -> mx.array:
    """Zero-copy 4D Split-K `fast-gemma4` symmetric `kv_i8` FlashDecoding (`[H_q, 512]` bf16; `fs-ivu0`)."""
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_i8_4d.shape[2])
    gqa = h_q // h_kv
    eff_qh = qh_per_tg if (gqa % qh_per_tg == 0 and int(survivors_i32.shape[0]) != h_q) else 1
    eff_sg = 4 if eff_qh == 2 else n_sg
    kern = _build_sparse_gather_sdpa_4d_d512_kvi8_th_kernel(gqa, float(scale), num_splits, eff_sg, eff_qh)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
    inputs = [
        mx.contiguous(q_bf16),
        k_i8_4d,
        k_s_3d,
        v_i8_4d,
        v_s_3d,
        mx.contiguous(survivors_i32.astype(mx.int32)),
        cfg,
    ]
    n_z = h_q // eff_qh
    if num_splits == 1:
        (out,) = kern(
            inputs=inputs,
            output_shapes=[(h_q, HEAD_DIM_512)],
            output_dtypes=[mx.bfloat16],
            grid=(32, eff_sg, n_z),
            threadgroup=(32, eff_sg, 1),
        )
        return out
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(h_q, num_splits, HEAD_DIM_512), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, eff_sg * num_splits, n_z),
        threadgroup=(32, eff_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits)


# ---------------------------------------------------------------------------
# 8B. `fs-qmbh`: Batched `B >= 1` 4D `D=512` `Defl496-Q4-64B`, `kv_i8`, & `v_only`
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _build_encode_keys_defl496_batched_gpu_kernel():
    """Batched 4D `[B_act, H_kv, T, 512]` zero-trig `Defl496-Q4-64B` GPU encoder using O(1) Householder `r_base_pad_f16`."""
    proj_const = (511.0 / 496.0) * math.sqrt(496.0)
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + _METAL_FP8_ENCODE_HELPERS
        + f"constant constexpr float PROJ_UNBIAS_SQRT496 = {proj_const:.10f}f;\n"
    )
    source = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint t = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_KV = uint(K_shape[1]);
    const uint t_len = uint(K_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float kc_sh[512];
    threadgroup uint s_sh[512];
    threadgroup float sg_a[8];
    threadgroup float sg_n2[8];
    threadgroup float sg_l1[8];
    threadgroup float sh_a_exact;
    threadgroup float sh_alpha;

    const size_t sh_head = size_t(slot) * H_KV + kv_h;
    const size_t h_base = sh_head * 512u;
    const size_t k_base = (size_t(bh) * t_len + t) * 512u;
    float kc0 = float(K[k_base + tid]) - mus[h_base + tid];
    float kc1 = float(K[k_base + tid + 256u]) - mus[h_base + tid + 256u];
    float e0_0_v = e0s[h_base + tid];
    float e0_1_v = e0s[h_base + tid + 256u];
    kc_sh[tid] = kc0;
    kc_sh[tid + 256u] = kc1;

    float p_a = simd_sum(kc0 * e0_0_v + kc1 * e0_1_v);
    if (lane == 0u) sg_a[sg] = p_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float a_ex = sg_a[0] + sg_a[1] + sg_a[2] + sg_a[3]
                   + sg_a[4] + sg_a[5] + sg_a[6] + sg_a[7];
        float e0_first = e0s[h_base];
        float t0 = (e0_first >= 0.0f) ? -1.0f : 1.0f;
        sh_a_exact = a_ex;
        sh_alpha = (a_ex - t0 * kc_sh[0]) / (1.0f + metal::abs(e0_first));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    kc_sh[tid] = (tid == 0u) ? 0.0f : metal::fma(-sh_alpha, e0_0_v, kc0);
    kc_sh[tid + 256u] = metal::fma(-sh_alpha, e0_1_v, kc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y0 = 0.0f;
    {
        const size_t r_base = (size_t(kv_h) * 496u + tid) * 512u;
        float acc = 0.0f;
        for (uint j = 0u; j < 512u; j += 4u) {
            half4 rv = *_as_f16x4(r_base_pad_f16 + r_base + j);
            acc = metal::fma(float(rv.x), kc_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), kc_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), kc_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), kc_sh[j + 3u], acc);
        }
        y0 = acc;
    }
    float y1 = 0.0f;
    if (tid + 256u < 496u) {
        const size_t r_base = (size_t(kv_h) * 496u + (tid + 256u)) * 512u;
        float acc = 0.0f;
        for (uint j = 0u; j < 512u; j += 4u) {
            half4 rv = *_as_f16x4(r_base_pad_f16 + r_base + j);
            acc = metal::fma(float(rv.x), kc_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), kc_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), kc_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), kc_sh[j + 3u], acc);
        }
        y1 = acc;
    }

    float p_n2 = simd_sum(y0 * y0 + y1 * y1);
    float p_l1 = simd_sum(metal::abs(y0) + metal::abs(y1));
    if (lane == 0u) {
        sg_n2[sg] = p_n2;
        sg_l1[sg] = p_l1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm2 = sg_n2[0] + sg_n2[1] + sg_n2[2] + sg_n2[3]
                  + sg_n2[4] + sg_n2[5] + sg_n2[6] + sg_n2[7];
    float y_l1    = sg_l1[0] + sg_l1[1] + sg_l1[2] + sg_l1[3]
                  + sg_l1[4] + sg_l1[5] + sg_l1[6] + sg_l1[7];
    bool valid = (y_norm2 > 1e-12f);
    s_sh[tid] = (valid && (y0 >= 0.0f)) ? 1u : 0u;
    s_sh[tid + 256u] = ((tid + 256u < 496u) && valid && (y1 >= 0.0f)) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        uint word = 0u;
        if (tid < 15u) {
            uint base = tid * 32u;
            for (uint i = 0u; i < 32u; ++i) word |= (s_sh[base + i] << i);
        } else {
            for (uint i = 0u; i < 16u; ++i) word |= (s_sh[480u + i] << i);
            float a_exact = sh_a_exact;
            float w_ex = (valid && y_l1 > 1e-6f)
                ? (PROJ_UNBIAS_SQRT496 * y_norm2 / metal::max(y_l1, 1e-8f))
                : 0.0f;
            float sh = s_heads[sh_head];
            uint a_u8 = encode_fp8_e4m3_metal(a_exact / sh);
            uint w_u8 = encode_ufp8_e4m4_metal(w_ex / sh);
            word |= (a_u8 << 16) | (w_u8 << 24);
        }
        out_u32[(size_t(bh) * t_len + t) * 16u + tid] = word;
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_encode_keys_defl496_batched_notrig_gpu",
        input_names=["K", "slot_ids", "mus", "e0s", "s_heads", "r_base_pad_f16"],
        output_names=["out_u32"],
        header=header,
        source=source,
    )


def encode_keys_defl496_64b_batched_gpu(
    k_post_4d: mx.array,
    slot_ids_u32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
) -> mx.array:
    """Zero-sync batched 4D Metal GPU packer `[B_act, H_kv, T, 512]` -> `[B_act, H_kv, T, 16]` uint32."""
    k_c = mx.contiguous(k_post_4d)
    b_act, h_kv, t_len = int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2])
    if b_act == 0 or t_len == 0:
        return mx.zeros((b_act, h_kv, t_len, 16), dtype=mx.uint32)
    slots_c = mx.contiguous(slot_ids_u32.astype(mx.uint32))
    (out_u32,) = _build_encode_keys_defl496_batched_gpu_kernel()(
        inputs=[k_c, slots_c, mus_f32, e0s_f32, s_heads_f32, r_base_pad_f16],
        output_shapes=[(b_act, h_kv, t_len, 16)],
        output_dtypes=[mx.uint32],
        grid=(256, t_len, b_act * h_kv),
        threadgroup=(256, 1, 1),
    )
    return out_u32


@lru_cache(maxsize=32)
def _build_q_prep_defl496_batched_kernel(gqa_ratio: int, q_bits: int = 4, has_ref_mu: bool = False):
    """Batched `[B_act, H_q, 512]` zero-trig Defl496 query prep with O(1) Householder & optional `ref_mu`."""
    assert q_bits in (2, 3, 4)
    max_level = float((1 << q_bits) - 1)
    max_kidx = (1 << q_bits) - 1
    n_words_q = q_bits * 16
    header = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _METAL_ADDRSPACE_HELPERS
        + f"constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(496.0):.10f}f;\n"
        + f"constant constexpr float MAX_LVL = {max_level:.1f}f;\n"
        + f"constant constexpr int MAX_KIDX = {max_kidx};\n"
    )
    in_names = ["Q", "slot_ids", "mus", "e0s", "s_heads", "r_base_pad_f16"]
    if has_ref_mu:
        in_names.append("ref_mu")
        bias_decl = """
    float p_bias = simd_sum(
        q0_v * (float(mus[h_base + tid]) - float(ref_mu[size_t(kv_h) * 512u + tid]))
      + q1_v * (float(mus[h_base + tid + 256u]) - float(ref_mu[size_t(kv_h) * 512u + tid + 256u]))
    );
    threadgroup float sg_bias[8];
    if (lane == 0u) sg_bias[sg] = p_bias;
        """
        bias_sum = """
    float q_bias = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) q_bias += sg_bias[s];
        """
    else:
        bias_decl = ""
        bias_sum = "float q_bias = 0.0f;"

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint Q_BITS = {q_bits}u;
    constexpr uint N_WORDS_Q = {n_words_q}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint row_q = threadgroup_position_in_grid.y;
    const uint H_Q = uint(Q_shape[1]);
    const uint H_KV = H_Q / GQA;
    const uint bi = row_q / H_Q;
    const uint q_h = row_q % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot = uint(slot_ids[bi]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float q_sh[512];
    threadgroup float rq_sh[512];
    threadgroup uint kidx_sh[512];
    threadgroup float sg_e0[8];
    threadgroup float sg_mx[8];
    threadgroup float sh_alpha;

    const size_t q_base = size_t(row_q) * 512u;
    const size_t sh_head = size_t(slot) * H_KV + kv_h;
    const size_t h_base = sh_head * 512u;
    float q0_v = float(Q[q_base + tid]);
    float q1_v = float(Q[q_base + tid + 256u]);
    float e0_0_v = float(e0s[h_base + tid]);
    float e0_1_v = float(e0s[h_base + tid + 256u]);
    q_sh[tid] = q0_v;
    q_sh[tid + 256u] = q1_v;

    float p_e0 = simd_sum(q0_v * e0_0_v + q1_v * e0_1_v);
    if (lane == 0u) sg_e0[sg] = p_e0;
{bias_decl}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        float q_e0_raw = sg_e0[0] + sg_e0[1] + sg_e0[2] + sg_e0[3]
                       + sg_e0[4] + sg_e0[5] + sg_e0[6] + sg_e0[7];
        float e0_first = float(e0s[h_base]);
        float t0 = (e0_first >= 0.0f) ? -1.0f : 1.0f;
        sh_alpha = (q_e0_raw - t0 * q_sh[0]) / (1.0f + metal::abs(e0_first));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q_sh[tid] = (tid == 0u) ? 0.0f : metal::fma(-sh_alpha, e0_0_v, q0_v);
    q_sh[tid + 256u] = metal::fma(-sh_alpha, e0_1_v, q1_v);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rq0 = 0.0f;
    {{
        auto r_row = r_base_pad_f16 + (size_t(kv_h) * 496u + tid) * 512u;
        float acc = 0.0f;
        for (uint j = 0u; j < 512u; j += 4u) {{
            half4 rv = *_as_f16x4(r_row + j);
            acc = metal::fma(float(rv.x), q_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_sh[j + 3u], acc);
        }}
        rq0 = acc;
    }}
    float rq1 = 0.0f;
    if (tid + 256u < 496u) {{
        auto r_row = r_base_pad_f16 + (size_t(kv_h) * 496u + (tid + 256u)) * 512u;
        float acc = 0.0f;
        for (uint j = 0u; j < 512u; j += 4u) {{
            half4 rv = *_as_f16x4(r_row + j);
            acc = metal::fma(float(rv.x), q_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_sh[j + 3u], acc);
        }}
        rq1 = acc;
    }}
    rq_sh[tid] = rq0;
    rq_sh[tid + 256u] = rq1;

    float mx_v = simd_max(metal::max(metal::abs(rq0), metal::abs(rq1)));
    if (lane == 0u) sg_mx[sg] = mx_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_e0 = 0.0f, qmax = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {{
        q_e0 += sg_e0[s];
        qmax  = metal::max(qmax, sg_mx[s]);
    }}
{bias_sum}
    float sh = s_heads[sh_head];
    q_e0 *= sh;

    uint ki0 = 0u, ki1 = 0u;
    float q_scale = 0.0f;
    if (qmax >= 1e-8f) {{
        float delta = qmax / MAX_LVL;
        q_scale = delta * INV_SQRT_M * sh;
        ki0 = uint(clamp(int(metal::floor((rq0 / delta + MAX_LVL) * 0.5f + 0.5f)), 0, MAX_KIDX));
        if (tid + 256u < 496u) {{
            ki1 = uint(clamp(int(metal::floor((rq1 / delta + MAX_LVL) * 0.5f + 0.5f)), 0, MAX_KIDX));
        }}
    }}
    kidx_sh[tid] = ki0;
    kidx_sh[tid + 256u] = ki1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        const size_t qm_off = size_t(row_q) * 3u;
        q_meta[qm_off + 0u] = q_e0;
        q_meta[qm_off + 1u] = q_scale;
        q_meta[qm_off + 2u] = q_bias;
    }}
    if (tid < N_WORDS_Q) {{
        uint b = tid >> 4;
        uint w = tid & 15u;
        uint base = w * 32u;
        uint lim = (w == 15u) ? 16u : 32u;
        uint word = 0u;
        for (uint i = 0u; i < lim; ++i) {{
            word |= (((kidx_sh[base + i] >> b) & 1u) << i);
        }}
        q_planes[size_t(row_q) * N_WORDS_Q + tid] = word;
    }}
    """
    ref_tag = "_refmu" if has_ref_mu else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_q_prep_defl496_batched_gqa{gqa_ratio}_qb{q_bits}{ref_tag}",
        input_names=in_names,
        output_names=["q_planes", "q_meta"],
        header=header,
        source=source,
    )


def q_prep_defl496_batched_metal(
    q_3d: mx.array,
    slot_ids_u32: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    *,
    q_bits: int = 4,
    ref_mu_f32: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Batched `[B_act, H_q, 512]` zero-trig Defl496 query prep -> `(q_planes [B,H_q,16*q_bits], q_meta [B,H_q,3])`."""
    q_c = mx.contiguous(q_3d)
    b_act, h_q = int(q_c.shape[0]), int(q_c.shape[1])
    if b_act == 0:
        return (
            mx.zeros((0, h_q, q_bits * 16), dtype=mx.uint32),
            mx.zeros((0, h_q, 3), dtype=mx.float32),  # guard: allow-fp32
        )
    h_kv = int(r_base_pad_f16.shape[0])
    gqa = h_q // h_kv
    has_ref = ref_mu_f32 is not None
    kern = _build_q_prep_defl496_batched_kernel(gqa, q_bits=q_bits, has_ref_mu=has_ref)
    inputs = [
        q_c,
        mx.contiguous(slot_ids_u32.astype(mx.uint32)),
        mus_f32,
        e0s_f32,
        s_heads_f32,
        r_base_pad_f16,
    ]
    if ref_mu_f32 is not None:
        inputs.append(mx.contiguous(ref_mu_f32.astype(mx.float32)))  # guard: allow-fp32
    return kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(b_act, h_q, q_bits * 16), (b_act, h_q, 3)],
        output_dtypes=[mx.uint32, mx.float32],
        grid=(256, b_act * h_q, 1),
        threadgroup=(256, 1, 1),
    )


@lru_cache(maxsize=32)
def _build_defl496_notrig_hist11_stage1_batched_kernel(
    gqa_ratio: int, q_bits: int = 4, keys_per_thread: int = 2
):
    """Batched 4D `[B_slots, H_kv, L_cap, 16]` zero-trig Defl496 Hist11 Stage-1 kernel with per-slot ragged masks."""
    assert q_bits in (2, 3, 4)
    assert keys_per_thread in (1, 2, 4)
    n_words_q = q_bits * 16
    header = metal_fp8_lut_header()
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint Q_BITS = {q_bits}u;
    constexpr uint N_WORDS_Q = {n_words_q}u;
    constexpr uint KPT = {keys_per_thread}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint H_KV = uint(keys_u32_shape[1]);
    const size_t L_CAP = size_t(keys_u32_shape[2]);
    const uint bi = bh / H_KV;
    const uint kv_h = bh % H_KV;
    const uint slot = uint(slot_ids[bi]);
    const uint start_idx = uint(start_idxs[bi]);
    const uint max_out = uint(cfg[0]);
    const uint max_cap = (size_t(start_idx) < L_CAP) ? uint(min(L_CAP - size_t(start_idx), size_t(0xFFFFFFFFu))) : 0u;
    const uint valid_len = min(uint(valid_lens[bi]), min(max_out, max_cap));
    const uint tg_t0 = threadgroup_position_in_grid.x * (256u * KPT);
    if (tg_t0 >= valid_len) return;

    threadgroup uint q_sh[GQA * N_WORDS_Q];
    threadgroup float qm_sh[GQA * 3u];
    threadgroup atomic_uint tg_hist[2048];

    const size_t q_base = size_t(bh) * GQA * N_WORDS_Q;
    for (uint i = tid; i < GQA * N_WORDS_Q; i += 256u) q_sh[i] = q_planes[q_base + i];
    if (tid < GQA * 3u) qm_sh[tid] = q_meta[size_t(bh) * GQA * 3u + tid];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t kv_row_base = (size_t(slot) * H_KV + kv_h) * L_CAP;
    const size_t ord_row_base = size_t(bh) * max_out;

    for (uint rep = 0u; rep < KPT; ++rep) {{
        const uint t = tg_t0 + rep * 256u + tid;
        if (t >= valid_len) break;
        auto kp = _as_u32x4(keys_u32 + (kv_row_base + size_t(start_idx + t)) * 16u);
        const uint4 k0 = kp[0];
        const uint4 k1 = kp[1];
        const uint4 k2 = kp[2];
        const uint4 k3 = kp[3];
        const uint k15 = k3.w & 0xFFFFu;
        const float a_j = float(FP8_E4M3_LUT[(k3.w >> 16) & 0xFFu]);
        const float w_j = float(UFP8_E4M4_LUT[k3.w >> 24]);

        float kv_s = -INFINITY;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {{
            const uint qb = g * N_WORDS_Q;
            int acc = 0;
            #pragma unroll
            for (uint b = 0u; b < Q_BITS; ++b) {{
                const uint bb = qb + b * 16u;
                int p = int(metal::popcount(q_sh[bb +  0u] ^ k0.x))
                      + int(metal::popcount(q_sh[bb +  1u] ^ k0.y))
                      + int(metal::popcount(q_sh[bb +  2u] ^ k0.z))
                      + int(metal::popcount(q_sh[bb +  3u] ^ k0.w))
                      + int(metal::popcount(q_sh[bb +  4u] ^ k1.x))
                      + int(metal::popcount(q_sh[bb +  5u] ^ k1.y))
                      + int(metal::popcount(q_sh[bb +  6u] ^ k1.z))
                      + int(metal::popcount(q_sh[bb +  7u] ^ k1.w))
                      + int(metal::popcount(q_sh[bb +  8u] ^ k2.x))
                      + int(metal::popcount(q_sh[bb +  9u] ^ k2.y))
                      + int(metal::popcount(q_sh[bb + 10u] ^ k2.z))
                      + int(metal::popcount(q_sh[bb + 11u] ^ k2.w))
                      + int(metal::popcount(q_sh[bb + 12u] ^ k3.x))
                      + int(metal::popcount(q_sh[bb + 13u] ^ k3.y))
                      + int(metal::popcount(q_sh[bb + 14u] ^ k3.z))
                      + int(metal::popcount(q_sh[bb + 15u] ^ k15));
                acc += (1 << b) * (496 - 2 * p);
            }}
            float s_g = qm_sh[g * 3u + 2u] + metal::fma(qm_sh[g * 3u + 0u], a_j, qm_sh[g * 3u + 1u] * w_j * float(acc));
            kv_s = metal::max(kv_s, s_g);
        }}

        half hv = half(clamp(kv_s, -65504.0f, 65504.0f));
        ushort hb = as_type<ushort>(hv);
        if (hb == 0x8000u) hb = 0x0000u;
        ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
        kv_ord16[ord_row_base + t] = ord16;
        atomic_fetch_add_explicit(&tg_hist[uint(ord16 >> 5)], 1u, memory_order_relaxed);
    }}

    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* g_hist = (device atomic_uint*)(hist + size_t(bh) * 2048u);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        uint b = i * 256u + tid;
        uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&g_hist[b], c, memory_order_relaxed);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_defl496_notrig_batched_hist11_gqa{gqa_ratio}_qb{q_bits}_kpt{keys_per_thread}",
        input_names=["q_planes", "q_meta", "keys_u32", "slot_ids", "start_idxs", "valid_lens", "cfg"],
        output_names=["kv_ord16", "hist"],
        header=header,
        source=source,
    )


def hist11_exact_shortlist_defl496_notrig_batched(
    q_3d: mx.array,
    mus_f32: mx.array,
    e0s_f32: mx.array,
    s_heads_f32: mx.array,
    r_base_pad_f16: mx.array,
    keys_u32_4d: mx.array,
    *,
    slot_lengths: Sequence[int] | np.ndarray,
    slot_ids: Sequence[int] | np.ndarray | None = None,
    k_total: int = 512,
    n_sinks: int = 16,
    n_local: int = 128,
    q_bits: int = 4,
    keys_per_thread: int = 2,
    shared_prefix_len: int = 0,
    shared_prefix_k_centered: mx.array | None = None,
    shared_prefix_mu_post: mx.array | None = None,
    shared_prefix_u32: mx.array | None = None,
    shared_prefix_cal: dict[str, Any] | None = None,
) -> mx.array:
    """Batched 4D zero-trig `D=512` `Defl496-Q4-64B` `Hist11Exact` shortlist (`[B_act, H_kv, out_k]` int32)."""
    eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
    b_act, h_q = int(q_3d.shape[0]), int(q_3d.shape[1])
    b_slots, h_kv, l_cap = int(keys_u32_4d.shape[0]), int(keys_u32_4d.shape[1]), int(keys_u32_4d.shape[2])
    gqa = h_q // h_kv
    l_pre = _reject_bool_scalar(shared_prefix_len, name="shared_prefix_len")
    if l_pre < 0:
        raise ValueError(f"shared_prefix_len must be >= 0, got {l_pre}")
    if shared_prefix_u32 is not None and shared_prefix_cal is None:
        raise ValueError("shared_prefix_u32 requires shared_prefix_cal to be provided")
    pre_mid = max(0, l_pre - eff_ns) if l_pre > 0 else 0
    has_pre_buf = shared_prefix_k_centered is not None or shared_prefix_u32 is not None
    if pre_mid > 0 and not has_pre_buf:
        raise ValueError(
            f"shared_prefix_len ({l_pre}) > n_sinks ({eff_ns}) requires shared_prefix_k_centered or shared_prefix_u32"
        )
    lens_list = _validate_int_seq_nonneg(slot_lengths, b_act, name="slot_lengths")
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    lens_np = np.array(lens_list, dtype=np.int32)
    max_l = int(np.max(lens_np)) if b_act > 0 else 0
    if b_act == 0 or max_l == 0:
        return mx.zeros((b_act, h_kv, 0), dtype=mx.int32)

    out_k = min(eff_k, max_l)
    if max_l <= eff_k:
        idx = mx.arange(out_k, dtype=mx.int32)[None, None, :]
        lens_mx = mx.array(lens_np, dtype=mx.int32)[:, None, None]
        return mx.broadcast_to(mx.where(idx < lens_mx, idx, mx.array(-1, dtype=mx.int32)), (b_act, h_kv, out_k))

    slots_u32 = mx.array(slots, dtype=mx.uint32)
    lens_u32 = mx.array(lens_np.astype(np.uint32), dtype=mx.uint32)

    mid_lens_np = np.where(lens_np > out_k, np.maximum(0, lens_np - eff_ns - eff_nl), 0).astype(np.uint32)
    max_mid_len = int(np.max(mid_lens_np))

    has_two_zone = pre_mid > 0
    if has_two_zone:
        pre_cap = (
            int(shared_prefix_k_centered.shape[1])
            if shared_prefix_k_centered is not None
            else int(shared_prefix_u32.shape[2])  # type: ignore[union-attr]
        )
        if l_pre > pre_cap:
            raise ValueError(f"shared_prefix_len ({l_pre}) exceeds shared prefix buffer capacity ({pre_cap})")
    ref_mu = shared_prefix_mu_post if has_two_zone else None

    if has_two_zone:
        pre_valid_np = np.minimum(mid_lens_np, np.uint32(pre_mid))
        suf_valid_np = np.where(mid_lens_np > pre_mid, mid_lens_np - np.uint32(pre_mid), np.uint32(0))
        start_suf_np = np.zeros((b_act,), dtype=np.uint32)
    else:
        suf_valid_np = mid_lens_np
        start_suf_np = np.full((b_act,), np.uint32(max(0, eff_ns - l_pre)), dtype=np.uint32)

    for bi in range(b_act):
        sv = int(suf_valid_np[bi])
        if sv > 0 and int(start_suf_np[bi]) + sv > l_cap:
            raise ValueError(
                f"Batch row {bi}: suffix middle range [{int(start_suf_np[bi])}, {int(start_suf_np[bi]) + sv}) "
                f"exceeds keys_u32_4d capacity ({l_cap})"
            )

    if has_two_zone:
        pre_valid_u32 = mx.array(pre_valid_np, dtype=mx.uint32)
        if shared_prefix_k_centered is not None:
            ord16_pre, hist_pre = _score_fp16_shared_prefix_hist11(
                q_3d, shared_prefix_k_centered, pre_valid_u32, n_sinks=eff_ns, pre_mid=pre_mid
            )
        else:
            if shared_prefix_u32 is None or shared_prefix_cal is None:
                raise ValueError("shared_prefix_u32 and shared_prefix_cal are required for sketched shared prefix")
            zero_slots = mx.zeros((b_act,), dtype=mx.uint32)
            qp_pre, qm_pre = q_prep_defl496_batched_metal(
                q_3d,
                zero_slots,
                shared_prefix_cal["mus_4d"],
                shared_prefix_cal["e0s_4d"],
                shared_prefix_cal["s_heads_3d"],
                shared_prefix_cal["r_base_pad_f16"],
                q_bits=q_bits,
                ref_mu_f32=ref_mu,
            )
            s1_pre = _build_defl496_notrig_hist11_stage1_batched_kernel(gqa, q_bits, keys_per_thread)
            stride_tg = 256 * keys_per_thread
            n_tg_pre = max(1, (pre_mid + stride_tg - 1) // stride_tg)
            ord16_pre, hist_pre = s1_pre(
                inputs=[
                    qp_pre, qm_pre, shared_prefix_u32,
                    zero_slots,
                    mx.full((b_act,), eff_ns, dtype=mx.uint32),
                    pre_valid_u32,
                    mx.array([pre_mid], dtype=mx.uint32),
                ],
                output_shapes=[(b_act, h_kv, pre_mid), (b_act, h_kv, 2048)],
                output_dtypes=[mx.uint16, mx.uint32],
                grid=(n_tg_pre * 256, b_act * h_kv, 1),
                threadgroup=(256, 1, 1),
                init_value=0,
            )
    else:
        ord16_pre, hist_pre = None, None

    max_suf_len = int(np.max(suf_valid_np)) if b_act > 0 else 0
    if max_suf_len > 0:
        qp_suf, qm_suf = q_prep_defl496_batched_metal(
            q_3d, slots_u32, mus_f32, e0s_f32, s_heads_f32, r_base_pad_f16,
            q_bits=q_bits, ref_mu_f32=ref_mu,
        )
        s1_k = _build_defl496_notrig_hist11_stage1_batched_kernel(gqa, q_bits, keys_per_thread)
        stride_tg = 256 * keys_per_thread
        n_tg_suf = max(1, (max_suf_len + stride_tg - 1) // stride_tg)
        ord16_suf, hist_suf = s1_k(
            inputs=[
                qp_suf, qm_suf, keys_u32_4d,
                slots_u32,
                mx.array(start_suf_np, dtype=mx.uint32),
                mx.array(suf_valid_np, dtype=mx.uint32),
                mx.array([max_suf_len], dtype=mx.uint32),
            ],
            output_shapes=[(b_act, h_kv, max_suf_len), (b_act, h_kv, 2048)],
            output_dtypes=[mx.uint16, mx.uint32],
            grid=(n_tg_suf * 256, b_act * h_kv, 1),
            threadgroup=(256, 1, 1),
            init_value=0,
        )
    else:
        ord16_suf = mx.zeros((b_act, h_kv, 1), dtype=mx.uint16)
        hist_suf = mx.zeros((b_act, h_kv, 2048), dtype=mx.uint32)

    return _run_hist11_batched_finalize(
        b_act, h_kv, out_k, max_mid_len, lens_u32,
        n_sinks=eff_ns, n_local=eff_nl,
        ord16_suf=ord16_suf, hist_suf=hist_suf,
        ord16_pre=ord16_pre, hist_pre=hist_pre,
        pre_mid=pre_mid if has_two_zone else 0,
    )


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(
    gqa_ratio: int,
    scale: float,
    num_splits: int = 4,
    n_sg: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D (`B_act >= 1`) symmetric `kv_i8` `TH` `D=512` FlashDecoding with optional `1x` BF16 shared prefix."""
    assert n_sg in (4, 8)
    in_names = ["Q", "K", "K_s", "V", "V_s", "survivors", "slot_ids"]
    if has_prefix:
        in_names.extend(["K_pre", "V_pre"])
        pre_decl = "const size_t L_PRE = size_t(K_pre_shape[1]);"
        loop_load = """
        const uint tok_u = uint(tok_i);
        float4 p0 = float4(0.0f);
        float4 vv[4];
        float ksc = 1.0f;
        float vsc = 1.0f;
        if (tok_u < uint(L_PRE)) {
            const size_t p_off = (size_t(tok_u) * H_KV + size_t(kv_h)) * 512u + d0;
            auto kp = _as_bf4(K_pre + p_off);
            auto vp = _as_bf4(V_pre + p_off);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                bfloat4 kv = kp[r];
                bfloat4 vr = vp[r];
                float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
                p0 = metal::fma(q0[r], kf, p0);
            }
        } else {
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
            const size_t th_idx = slot_tok_base + size_t(suf_t) * H_KV + size_t(kv_h);
            ksc = float(K_s[th_idx]);
            vsc = float(V_s[th_idx]);
            const size_t vec_off = th_idx * 512u + d0;
            auto kp = _as_i8x4(K + vec_off);
            auto vp = _as_i8x4(V + vec_off);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                vec<int8_t, 4> kv = kp[r];
                vec<int8_t, 4> vr = vp[r];
                float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
                p0 = metal::fma(q0[r], kf, p0);
            }
        }
        """
    else:
        pre_decl = ""
        loop_load = """
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        const size_t th_idx = slot_tok_base + size_t(suf_t) * H_KV + size_t(kv_h);
        const float ksc = float(K_s[th_idx]);
        const float vsc = float(V_s[th_idx]);
        const size_t vec_off = th_idx * 512u + d0;
        auto kp = _as_i8x4(K + vec_off);
        auto vp = _as_i8x4(V + vec_off);
        float4 p0 = float4(0.0f);
        float4 vv[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            vec<int8_t, 4> kv = kp[r];
            vec<int8_t, 4> vr = vp[r];
            float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
            vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            p0 = metal::fma(q0[r], kf, p0);
        }
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const uint d0 = lane * 16u;

    const size_t L_CAP = size_t(K_shape[1]);
    const size_t H_KV = size_t(K_shape[2]);
    const size_t slot_tok_base = size_t(slot_id) * L_CAP * H_KV;
    {pre_decl}

    float4 q0[4];
    auto qp0 = _as_bf4(Q + size_t(bh) * 512u + d0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {{
        bfloat4 qv = qp0[r];
        q0[r] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]));
    }}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);
    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;

    float m0 = -1e30f, l0 = 0.0f;
    float4 o0[4] = {{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)}};

    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{loop_load}
        float sc0 = simd_sum(p0.x + p0.y + p0.z + p0.w) * ksc * SCALE;
        float mn0 = metal::max(m0, sc0);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float e0 = metal::exp(sc0 - mn0);
        l0 = metal::fma(l0, a0, e0);
        m0 = mn0;
        float pv0 = e0 * vsc;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) o0[r] = metal::fma(o0[r], a0, pv0 * vv[r]);
    }}

    threadgroup float sh_m[N_SG], sh_l[N_SG];
    threadgroup float sh_o[N_SG * 512u];
    if (lane == 0u) {{ sh_m[sg] = m0; sh_l[sg] = l0; }}
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {{
        sh_o[sg * 512u + d0 + r * 4u + 0u] = o0[r].x;
        sh_o[sg * 512u + d0 + r * 4u + 1u] = o0[r].y;
        sh_o[sg * 512u + d0 + r * 4u + 2u] = o0[r].z;
        sh_o[sg * 512u + d0 + r * 4u + 3u] = o0[r].w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) if (sh_l[s] > 0.0f) ma = metal::max(ma, sh_m[s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            float ws = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - ma) : 0.0f;
            w[s] = ws; la += sh_l[s] * ws;
        }}
        const size_t os = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{ m_out[os] = ma; l_out[os] = la; }}
        const size_t ob = os * 512u + d0;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < N_SG; ++s) acc = metal::fma(sh_o[s * 512u + d0 + i], w[s], acc);
            o_out[ob + i] = acc;
        }}
    }}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_kvi8_th_d512_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
    q_bf16: mx.array,
    k_i8_4d: mx.array,
    k_s_3d: mx.array,
    v_i8_4d: mx.array,
    v_s_3d: mx.array,
    survivors_i32: mx.array,
    *,
    slot_ids: mx.array | Sequence[int] | None = None,
    scale: float = 1.0,
    num_splits: int = 4,
    n_sg: int = 4,
    k_prefix_bf16: mx.array | None = None,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Batched 4D (`B_act >= 1`) symmetric `kv_i8` `TH` `D=512` FlashDecoding (`[B_act, H_q, 512]` bf16)."""
    if (k_prefix_bf16 is None) != (v_prefix_bf16 is None):
        raise ValueError("k_prefix_bf16 and v_prefix_bf16 must either both be provided or both be None.")
    b_act, h_q = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    b_slots, h_kv = int(k_i8_4d.shape[0]), int(k_i8_4d.shape[2])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    has_pre = k_prefix_bf16 is not None and v_prefix_bf16 is not None
    kp4: mx.array | None = None
    vp4: mx.array | None = None
    if has_pre:
        assert k_prefix_bf16 is not None and v_prefix_bf16 is not None
        kp4 = k_prefix_bf16[None, ...] if k_prefix_bf16.ndim == 3 else k_prefix_bf16
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        if tuple(kp4.shape) != tuple(vp4.shape):
            raise ValueError(f"k_prefix_bf16 shape {tuple(kp4.shape)} != v_prefix_bf16 shape {tuple(vp4.shape)}")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, HEAD_DIM_512), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(gqa, float(scale), num_splits, n_sg, has_pre)
    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [
        mx.contiguous(q_bf16),
        k_i8_4d, k_s_3d, v_i8_4d, v_s_3d,
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ]
    if has_pre:
        assert kp4 is not None and vp4 is not None
        inputs.extend([mx.contiguous(kp4), mx.contiguous(vp4)])
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, HEAD_DIM_512), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, bh),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits).reshape(
        b_act, h_q, HEAD_DIM_512
    )


@lru_cache(maxsize=64)
def _build_sparse_gather_sdpa_4d_d512_v_only_batched_kernel(
    gqa_ratio: int,
    scale: float,
    rotary_dims: int = 128,
    kv_i8: bool = False,
    num_splits: int = 4,
    n_sg: int = 4,
    has_prefix: bool = False,
):
    """Batched 4D `D=512` single-buffer `k_eq_v` V-only sparse-gather FlashDecoding (`BF16`/`kv_i8` + online 25% RoPE)."""
    assert n_sg in (4, 8)
    assert rotary_dims % 8 == 0 and rotary_dims <= 256
    rot_lanes = rotary_dims // 8
    in_names = ["Q", "V"] + (["V_s"] if kv_i8 else []) + ["w_kn", "inv_freq", "survivors", "slot_ids"]
    if has_prefix:
        in_names.append("V_pre")
        pre_decl = "const size_t L_PRE = size_t(V_pre_shape[1]);"
    else:
        pre_decl = ""

    if kv_i8:
        load_suf = """
            const size_t th_idx = slot_tok_base + size_t(suf_t) * H_KV + size_t(kv_h);
            vsc = float(V_s[th_idx]);
            const size_t vec_off = th_idx * 512u + lane * 4u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                vec<int8_t, 4> vr = *_as_i8x4(V + vec_off + r * 128u);
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            }
        """
    else:
        load_suf = """
            const size_t vec_off = (slot_tok_base + size_t(suf_t) * H_KV + size_t(kv_h)) * 512u + lane * 4u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                bfloat4 vr = *_as_bf4(V + vec_off + r * 128u);
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            }
        """

    if has_prefix:
        load_v_code = f"""
        const uint tok_u = uint(tok_i);
        float4 vv[4];
        float vsc = 1.0f;
        if (tok_u < uint(L_PRE)) {{
            const size_t p_off = (size_t(tok_u) * H_KV + size_t(kv_h)) * 512u + lane * 4u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {{
                bfloat4 vr = *_as_bf4(V_pre + p_off + r * 128u);
                vv[r] = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
            }}
        }} else {{
            const uint suf_t = tok_u - uint(L_PRE);
            if (suf_t >= uint(L_CAP)) continue;
{load_suf}
        }}
        """
    else:
        load_v_code = f"""
        const uint suf_t = uint(tok_i);
        if (suf_t >= uint(L_CAP)) continue;
        float4 vv[4];
        float vsc = 1.0f;
{load_suf}
        """

    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr uint N_SG = {n_sg}u;
    constexpr uint ROT_LANES = {rot_lanes}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint bh = threadgroup_position_in_grid.z;
    const uint H_Q = uint(Q_shape[1]);
    const uint bi = bh / H_Q;
    const uint q_h = bh % H_Q;
    const uint kv_h = q_h / GQA;
    const uint slot_id = uint(slot_ids[bi]);
    const uint surv_rows = uint(survivors_shape[1]);
    const uint top_k = uint(survivors_shape[2]);
    const uint surv_h = (surv_rows == 1u) ? 0u : ((surv_rows == H_Q) ? q_h : kv_h);
    const bool is_rot_lane = (lane < ROT_LANES);

    const size_t L_CAP = size_t(V_shape[1]);
    const size_t H_KV = size_t(V_shape[2]);
    const size_t slot_tok_base = size_t(slot_id) * L_CAP * H_KV;
    {pre_decl}

    float4 freq4 = float4(0.0f);
    float4 w0_rot = float4(1.0f);
    float4 w2_rot = float4(1.0f);
    if (is_rot_lane) {{
        const uint lo = lane * 4u;
        freq4 = float4(float(inv_freq[lo]), float(inv_freq[lo + 1u]), float(inv_freq[lo + 2u]), float(inv_freq[lo + 3u]));
        w0_rot = float4(float(w_kn[lo]), float(w_kn[lo + 1u]), float(w_kn[lo + 2u]), float(w_kn[lo + 3u]));
        w2_rot = float4(float(w_kn[256u + lo]), float(w_kn[256u + lo + 1u]), float(w_kn[256u + lo + 2u]), float(w_kn[256u + lo + 3u]));
    }}

    float4 q_reg[4];
    const size_t q_base = size_t(bh) * 512u + lane * 4u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {{
        const uint wo = r * 128u + lane * 4u;
        float4 wr = float4(float(w_kn[wo]), float(w_kn[wo + 1u]), float(w_kn[wo + 2u]), float(w_kn[wo + 3u]));
        float4 wf = (is_rot_lane && (r == 0u || r == 2u)) ? float4(1.0f) : wr;
        bfloat4 qv = *_as_bf4(Q + q_base + r * 128u);
        q_reg[r] = float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3])) * wf;
    }}

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);
    const size_t surv_base = (size_t(bi) * surv_rows + surv_h) * top_k;

    float m0 = -1e30f, l0 = 0.0f;
    float4 o0[4] = {{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)}};

    for (uint j = j_start + sg; j < j_end; j += N_SG) {{
        const int tok_i = int(survivors[surv_base + j]);
        if (tok_i < 0) continue;
{load_v_code}
        float4 k0 = vv[0];
        float4 k2 = vv[2];
        if (is_rot_lane) {{
            float4 ang = float(tok_i) * freq4;
            float4 c = metal::cos(ang);
            float4 s = metal::sin(ang);
            float4 a0 = vv[0] * w0_rot;
            float4 a2 = vv[2] * w2_rot;
            k0 = a0 * c - a2 * s;
            k2 = a2 * c + a0 * s;
        }}
        float4 p4 = metal::fma(q_reg[0], k0,
                    metal::fma(q_reg[1], vv[1],
                    metal::fma(q_reg[2], k2, q_reg[3] * vv[3])));
        float sc0 = simd_sum(p4.x + p4.y + p4.z + p4.w) * vsc * SCALE;
        float mn0 = metal::max(m0, sc0);
        float a0 = (l0 > 0.0f) ? metal::exp(m0 - mn0) : 0.0f;
        float e0 = metal::exp(sc0 - mn0);
        l0 = metal::fma(l0, a0, e0);
        m0 = mn0;
        float pv0 = e0 * vsc;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) o0[r] = metal::fma(o0[r], a0, pv0 * vv[r]);
    }}

    threadgroup float sh_m[N_SG], sh_l[N_SG];
    threadgroup float sh_o[N_SG * 512u];
    if (lane == 0u) {{ sh_m[sg] = m0; sh_l[sg] = l0; }}
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {{
        const uint dst = sg * 512u + r * 128u + lane * 4u;
        sh_o[dst + 0u] = o0[r].x;
        sh_o[dst + 1u] = o0[r].y;
        sh_o[dst + 2u] = o0[r].z;
        sh_o[dst + 3u] = o0[r].w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float ma = -1e30f;
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) if (sh_l[s] > 0.0f) ma = metal::max(ma, sh_m[s]);
        float la = 0.0f, w[N_SG];
        #pragma unroll
        for (uint s = 0u; s < N_SG; ++s) {{
            float ws = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - ma) : 0.0f;
            w[s] = ws; la += sh_l[s] * ws;
        }}
        const size_t os = size_t(bh) * NUM_SPLITS + split_id;
        if (lane == 0u) {{ m_out[os] = ma; l_out[os] = la; }}
        const size_t ob = os * 512u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {{
            const uint base_d = r * 128u + lane * 4u;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {{
                float acc = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < N_SG; ++s) acc = metal::fma(sh_o[s * 512u + base_d + c], w[s], acc);
                o_out[ob + base_d + c] = acc;
            }}
        }}
    }}
    """
    sc_tag = "sc1" if abs(scale - 1.0) < 1e-6 else f"sc{int(round(scale * 1_000_000))}"
    dt_tag = "i8" if kv_i8 else "bf16"
    pre_tag = "_pre" if has_prefix else ""
    return mx.fast.metal_kernel(
        name=f"fast_shared_sg4d_batched_vonly_{dt_tag}_d512_r{rotary_dims}_gqa{gqa_ratio}_{sc_tag}_sp{num_splits}_sg{n_sg}{pre_tag}",
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        header=_METAL_ADDRSPACE_HELPERS,
        source=source,
    )


def sparse_gather_sdpa_4d_d512_v_only_batched_metal(
    q_bf16: mx.array,
    v_4d: mx.array,
    w_kn: mx.array,
    inv_freq: mx.array,
    survivors_i32: mx.array,
    *,
    v_s_3d: mx.array | None = None,
    slot_ids: mx.array | Sequence[int] | None = None,
    scale: float = 1.0,
    rotary_dims: int = 128,
    num_splits: int = 4,
    n_sg: int = 4,
    v_prefix_bf16: mx.array | None = None,
) -> mx.array:
    """Batched 4D `D=512` single-buffer `k_eq_v` V-only sparse-gather FlashDecoding (`[B_act, H_q, 512]` bf16)."""
    b_act, h_q = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    b_slots, h_kv = int(v_4d.shape[0]), int(v_4d.shape[2])
    _validate_batched_survivors(survivors_i32, b_act, h_kv, h_q)
    slots = _validate_slot_idx(slot_ids, b_act, b_slots, allow_duplicates=True, name="slot_ids")
    if b_act == 0 or int(survivors_i32.shape[-1]) == 0:
        return mx.zeros((b_act, h_q, HEAD_DIM_512), dtype=q_bf16.dtype)
    gqa = h_q // h_kv
    kv_i8 = v_s_3d is not None
    has_pre = v_prefix_bf16 is not None
    kern = _build_sparse_gather_sdpa_4d_d512_v_only_batched_kernel(
        gqa, float(scale), int(rotary_dims), kv_i8, num_splits, n_sg, has_pre
    )
    s_u32 = mx.array(slots, dtype=mx.uint32)
    inputs: list[mx.array] = [mx.contiguous(q_bf16), v_4d]
    if kv_i8:
        assert v_s_3d is not None
        inputs.append(v_s_3d)
    inputs.extend([
        mx.contiguous(w_kn),
        mx.contiguous(inv_freq.astype(mx.float32)),  # guard: allow-fp32
        mx.contiguous(survivors_i32.astype(mx.int32)),
        s_u32,
    ])
    if has_pre:
        assert v_prefix_bf16 is not None
        vp4 = v_prefix_bf16[None, ...] if v_prefix_bf16.ndim == 3 else v_prefix_bf16
        inputs.append(mx.contiguous(vp4))
    bh = b_act * h_q
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(bh, num_splits, HEAD_DIM_512), (bh, num_splits), (bh, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, n_sg * num_splits, bh),
        threadgroup=(32, n_sg, 1),
    )
    return splitk_reduce_metal(o_part, m_part, l_part, head_dim=HEAD_DIM_512, num_splits=num_splits).reshape(
        b_act, h_q, HEAD_DIM_512
    )


class SketchKVCacheD512:
    """Chunk-allocated zero-trig `64 B/key` (`Defl496-Q4-64B`) KV sketch mirror for `D=512` (`batch_size >= 1`).

    Pairs with lossless `fast-gemma4` `kv_i8`, `BF16`, or `v_only` KV banks without blind post-RoPE rotation.
    Supports `B > 1` 4D layouts (`[B, H_kv, cap, 16]`), ragged `slot_lengths` / `slot_idx`, O(1)-in-`B`
    Householder `r_base_pad_f16`, and split shared-prefix (`1x` FP16/BF16 or sketch) vs per-file suffix calibration.
    Requires `k_total >= 512` for Gemma-4 `D=512` `GQA=8` (`k=256` dropped MQAR retention to 87.5%).
    """

    def __init__(
        self,
        *,
        n_kv_heads: int,
        chunk_step: int = 2048,
        n_sinks: int = 16,
        n_local: int = 128,
        k_total: int = 512,
        axis_mode: Literal["pc1", "mean", "e0star"] = "pc1",
        q_bits: int = 4,
        cal_tokens: int | None = None,
        seed: int = 20261207,
        batch_size: int = 1,
    ) -> None:
        eff_k, eff_ns, eff_nl = _validate_k_budget(k_total, n_sinks, n_local)
        if eff_k < 512:
            raise ValueError(f"SketchKVCacheD512 requires k_total >= 512 for D=512 recall; got {k_total}")
        b_sz = _reject_bool_scalar(batch_size, name="batch_size")
        if b_sz < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if cal_tokens is not None and _reject_bool_scalar(cal_tokens, name="cal_tokens") < 1:
            raise ValueError("cal_tokens must be positive when set")
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = HEAD_DIM_512
        self.batch_size = b_sz
        self.chunk_step = int(chunk_step)
        self.n_sinks = eff_ns
        self.n_local = eff_nl
        self.k_total = eff_k
        self.axis_mode = axis_mode
        self.q_bits = int(q_bits)
        self.cal_tokens: int | None = None if cal_tokens is None else int(cal_tokens)
        self.r_base_np = make_orthogonal_projection_d512(self.n_kv_heads, N_BITS_496, seed=seed)
        self.r_base_pad_f16_mx = pad_r_base_f16(self.r_base_np)

        self._suffix_lengths_np = np.zeros((self.batch_size,), dtype=np.int32)
        self.slot_calibrated = np.zeros((self.batch_size,), dtype=bool)
        self.capacity: int = 0
        self._keys_u32: mx.array | None = None
        self._slot_staging_k: list[list[mx.array]] = [[] for _ in range(self.batch_size)]
        self._slot_n_staged = np.zeros((self.batch_size,), dtype=np.int32)
        self._staging_k = self._slot_staging_k[0]

        self._mus_all_np = np.zeros((self.batch_size, self.n_kv_heads, HEAD_DIM_512), dtype=np.float32)
        self._e0s_all_np = np.zeros((self.batch_size, self.n_kv_heads, HEAD_DIM_512), dtype=np.float32)
        self._e0s_all_np[:, :, 0] = 1.0
        self._s_heads_all_np = np.ones((self.batch_size, self.n_kv_heads), dtype=np.float32)
        self._r_eff_slot_np: list[np.ndarray | None] = [None for _ in range(self.batch_size)]
        self._mus_all_mx: mx.array | None = None
        self._e0s_all_mx: mx.array | None = None
        self._s_heads_all_mx: mx.array | None = None

        self.mus_np: np.ndarray | None = None
        self.e0s_np: np.ndarray | None = None
        self.r_eff_np: np.ndarray | None = None
        self.s_heads_np: np.ndarray | None = None
        self.mus_mx: mx.array | None = None
        self.e0s_mx: mx.array | None = None
        self.s_heads_mx: mx.array | None = None
        self.r_eff_f16_mx: mx.array | None = None

        self._shared_prefix_len: int = 0
        self._shared_prefix_k_centered: mx.array | None = None
        self._shared_prefix_mu_post_np: np.ndarray | None = None
        self._shared_prefix_mu_post_mx: mx.array | None = None
        self._shared_prefix_u32: mx.array | None = None
        self._shared_prefix_cal: dict[str, Any] | None = None

    @property
    def shared_prefix_len(self) -> int:
        return self._shared_prefix_len

    @property
    def slot_lengths(self) -> np.ndarray:
        return (self._suffix_lengths_np + self._shared_prefix_len).astype(np.int32, copy=True)

    @property
    def keys_u32_4d(self) -> mx.array | None:
        if self._keys_u32 is None:
            return None
        return self._keys_u32[None, ...] if self.batch_size == 1 else self._keys_u32

    @property
    def offset(self) -> int:
        if self.batch_size == 1:
            return int(self._shared_prefix_len + int(self._suffix_lengths_np[0]))
        return int(self._shared_prefix_len + int(np.max(self._suffix_lengths_np)))

    @offset.setter
    def offset(self, value: int) -> None:
        if self.batch_size != 1:
            raise ValueError("Direct offset assignment is only valid for batch_size == 1; use rewind_slot().")
        self._suffix_lengths_np[0] = max(0, int(value) - self._shared_prefix_len)

    @property
    def calibrated(self) -> bool:
        if self.batch_size == 1:
            return bool(self.slot_calibrated[0])
        active = self._suffix_lengths_np > 0
        if np.any(active):
            return bool(np.all(self.slot_calibrated[active]))
        return bool(np.any(self.slot_calibrated)) or self._shared_prefix_len > 0

    @calibrated.setter
    def calibrated(self, value: bool) -> None:
        if self.batch_size == 1:
            self.slot_calibrated[0] = bool(value)
        else:
            self.slot_calibrated[:] = bool(value)

    @property
    def _n_staged(self) -> int:
        return int(self._slot_n_staged[0])

    @_n_staged.setter
    def _n_staged(self, value: int) -> None:
        self._slot_n_staged[0] = int(value)

    def _sync_cal_mx(self) -> None:
        self._mus_all_mx = mx.array(self._mus_all_np, dtype=mx.float32)  # guard: allow-fp32
        self._e0s_all_mx = mx.array(self._e0s_all_np, dtype=mx.float32)  # guard: allow-fp32
        self._s_heads_all_mx = mx.array(self._s_heads_all_np, dtype=mx.float32)  # guard: allow-fp32
        if self.batch_size == 1:
            self.mus_np = self._mus_all_np[0]
            self.e0s_np = self._e0s_all_np[0]
            self.s_heads_np = self._s_heads_all_np[0]
            self.r_eff_np = self._r_eff_slot_np[0]
            self.mus_mx = self._mus_all_mx[0]
            self.e0s_mx = self._e0s_all_mx[0]
            self.s_heads_mx = self._s_heads_all_mx[0]
            if self.r_eff_np is not None:
                self.r_eff_f16_mx = mx.array(self.r_eff_np, dtype=mx.float16)
        else:
            self.mus_np = self._mus_all_np
            self.e0s_np = self._e0s_all_np
            self.s_heads_np = self._s_heads_all_np
            self.mus_mx = self._mus_all_mx
            self.e0s_mx = self._e0s_all_mx
            self.s_heads_mx = self._s_heads_all_mx

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self._keys_u32 is not None:
            return
        new_cap = max(self.chunk_step, ((needed + self.chunk_step - 1) // self.chunk_step) * self.chunk_step)
        if self.batch_size == 1:
            new_buf = mx.zeros((self.n_kv_heads, new_cap, 16), dtype=mx.uint32)
            if self._keys_u32 is not None:
                cur = min(int(self._suffix_lengths_np[0]), int(self._keys_u32.shape[1]))
                if cur > 0:
                    new_buf[:, :cur, :] = self._keys_u32[:, :cur, :]
        else:
            new_buf = mx.zeros((self.batch_size, self.n_kv_heads, new_cap, 16), dtype=mx.uint32)
            if self._keys_u32 is not None:
                cur_max = min(int(np.max(self._suffix_lengths_np)), int(self._keys_u32.shape[2]))
                if cur_max > 0:
                    new_buf[:, :, :cur_max, :] = self._keys_u32[:, :, :cur_max, :]
        self._keys_u32 = new_buf
        self.capacity = new_cap

    def _set_calibration(self, cal: dict[str, np.ndarray], *, slot: int = 0) -> None:
        s = _validate_slot(slot, self.batch_size)
        self._mus_all_np[s] = cal["mus"].astype(np.float32, copy=True)
        self._e0s_all_np[s] = cal["e0s"].astype(np.float32, copy=True)
        self._s_heads_all_np[s] = cal["s_heads"].astype(np.float32, copy=True)
        self._r_eff_slot_np[s] = (
            cal["r_eff"].astype(np.float32, copy=True)
            if (self.batch_size == 1 and cal.get("r_eff") is not None)
            else None
        )
        self.slot_calibrated[s] = True
        self._sync_cal_mx()

    def attach_shared_prefix(
        self,
        prefix: mx.array | np.ndarray | SketchKVCacheD512,
        *,
        store_fp16_keys: bool = True,
    ) -> None:
        """Attach a `1x` (`O(1)` RAM) shared prefix while keeping D=512 suffix calibration independent per slot."""
        if np.any(self._suffix_lengths_np > 0) or np.any(self._slot_n_staged > 0):
            raise ValueError("attach_shared_prefix requires empty per-slot suffixes.")
        if isinstance(prefix, SketchKVCacheD512):
            if prefix.batch_size != 1:
                raise ValueError(f"Shared prefix SketchKVCacheD512 must have batch_size == 1, got {prefix.batch_size}")
            if prefix.n_kv_heads != self.n_kv_heads:
                raise ValueError("Shared prefix n_kv_heads mismatch.")
            if prefix._shared_prefix_len > 0 and (
                int(prefix._suffix_lengths_np[0]) > 0 or int(prefix._slot_n_staged[0]) > 0
            ):
                raise ValueError(
                    "Cannot attach a SketchKVCacheD512 that has both a shared prefix and a non-empty suffix."
                )
            if not prefix.calibrated and prefix._n_staged > 0:
                prefix._flush_staging_slot(0)
            l_pre = prefix.offset
            if l_pre <= 0:
                self.detach_shared_prefix()
                return
            if int(prefix._suffix_lengths_np[0]) == 0 and prefix._shared_prefix_len > 0:
                if prefix._shared_prefix_k_centered is not None:
                    new_k_cent: mx.array | None = prefix._shared_prefix_k_centered
                    new_u32: mx.array | None = None
                    new_mu_np = (
                        prefix._shared_prefix_mu_post_np.copy()
                        if prefix._shared_prefix_mu_post_np is not None
                        else None
                    )
                    new_mu_mx = prefix._shared_prefix_mu_post_mx
                    new_cal: dict[str, Any] | None = None
                elif prefix._shared_prefix_u32 is not None and prefix._shared_prefix_cal is not None:
                    new_k_cent = None
                    new_u32 = prefix._shared_prefix_u32
                    new_mu_np = (
                        prefix._shared_prefix_mu_post_np.copy()
                        if prefix._shared_prefix_mu_post_np is not None
                        else None
                    )
                    new_mu_mx = prefix._shared_prefix_mu_post_mx
                    new_cal = {
                        k: (v.copy() if isinstance(v, np.ndarray) else v)
                        for k, v in prefix._shared_prefix_cal.items()
                    }
                else:
                    raise ValueError("Shared prefix SketchKVCacheD512 has shared_prefix_len > 0 without backing keys.")
            else:
                if (
                    prefix._keys_u32 is None
                    or prefix._mus_all_mx is None
                    or prefix._e0s_all_mx is None
                    or prefix._s_heads_all_mx is None
                ):
                    raise ValueError("Shared prefix SketchKVCacheD512 is not calibrated or missing encoded key buffers.")
                new_k_cent = None
                new_u32 = prefix._keys_u32[None, ...]
                new_mu_np = prefix._mus_all_np[0].copy()
                new_mu_mx = mx.array(new_mu_np, dtype=mx.float32)  # guard: allow-fp32
                new_cal = {
                    "mus_4d": prefix._mus_all_mx,
                    "e0s_4d": prefix._e0s_all_mx,
                    "s_heads_3d": prefix._s_heads_all_mx,
                    "r_base_pad_f16": prefix.r_base_pad_f16_mx,
                    "r_base_np": prefix.r_base_np.copy(),
                    "mus_np": prefix._mus_all_np[0].copy(),
                    "e0s_np": prefix._e0s_all_np[0].copy(),
                    "s_heads_np": prefix._s_heads_all_np[0].copy(),
                    "r_eff_np": prefix._r_eff_slot_np[0].copy() if prefix._r_eff_slot_np[0] is not None else None,
                }
            self._shared_prefix_len = l_pre
            self._shared_prefix_k_centered = new_k_cent
            self._shared_prefix_u32 = new_u32
            self._shared_prefix_mu_post_np = new_mu_np
            self._shared_prefix_mu_post_mx = new_mu_mx
            self._shared_prefix_cal = new_cal
            return

        k_mx = prefix if isinstance(prefix, mx.array) else mx.array(prefix)
        if k_mx.ndim == 4:
            if int(k_mx.shape[0]) != 1:
                raise ValueError(f"Shared prefix tensor must have batch size 1, got {k_mx.shape[0]}")
            k_3d = k_mx[0]
        elif k_mx.ndim == 3:
            k_3d = k_mx
        else:
            raise ValueError(f"Expected 3D [H_kv, L_pre, 512] or 4D [1, H_kv, L_pre, 512], got {k_mx.shape}")
        if int(k_3d.shape[0]) != self.n_kv_heads or int(k_3d.shape[2]) != HEAD_DIM_512:
            raise ValueError(
                f"Expected prefix shape ({self.n_kv_heads}, L_pre, {HEAD_DIM_512}), got {tuple(k_3d.shape)}"
            )
        l_pre = int(k_3d.shape[1])
        if l_pre <= 0:
            self.detach_shared_prefix()
            return
        if store_fp16_keys:
            mu_post_mx = mx.mean(k_3d.astype(mx.float32), axis=1)  # guard: allow-fp32
            mx.eval(mu_post_mx)  # guard: allow-eval (one-time shared prefix mean)
            mu_post_np = np.asarray(mu_post_mx, dtype=np.float32)
            pre_dt = k_3d.dtype if k_3d.dtype in (mx.float16, mx.bfloat16) else mx.float16
            k_cent = mx.contiguous(
                (k_3d.astype(mx.float32) - mu_post_mx[:, None, :]).astype(pre_dt)  # guard: allow-fp32
            )
            mx.eval(k_cent)  # guard: allow-eval (release caller prefix tensor graph immediately)
            self._shared_prefix_len = l_pre
            self._shared_prefix_mu_post_np = mu_post_np
            self._shared_prefix_mu_post_mx = mu_post_mx
            self._shared_prefix_k_centered = k_cent
            self._shared_prefix_u32 = None
            self._shared_prefix_cal = None
        else:
            pre_cache = SketchKVCacheD512(
                n_kv_heads=self.n_kv_heads,
                chunk_step=max(512, l_pre),
                n_sinks=self.n_sinks,
                n_local=self.n_local,
                k_total=self.k_total,
                axis_mode=self.axis_mode,
                q_bits=self.q_bits,
                batch_size=1,
            )
            pre_cache.r_base_np = self.r_base_np
            pre_cache.r_base_pad_f16_mx = self.r_base_pad_f16_mx
            pre_cache.append_mx(k_3d)
            pre_cache._flush_staging_slot(0)
            if pre_cache._keys_u32 is not None:
                mx.eval(pre_cache._keys_u32)  # guard: allow-eval (release prefix BF16 graph immediately)
            self.attach_shared_prefix(pre_cache)

    def detach_shared_prefix(self, *, reset_slots: bool = False) -> None:
        if not reset_slots and (np.any(self._suffix_lengths_np > 0) or np.any(self._slot_n_staged > 0)):
            raise ValueError(
                "detach_shared_prefix requires empty per-slot suffixes (or pass reset_slots=True)."
            )
        if reset_slots:
            for s in range(self.batch_size):
                self.reset_slot(s)
        self._shared_prefix_len = 0
        self._shared_prefix_k_centered = None
        self._shared_prefix_mu_post_np = None
        self._shared_prefix_mu_post_mx = None
        self._shared_prefix_u32 = None
        self._shared_prefix_cal = None

    def shared_prefix_nbytes(self) -> int:
        if self._shared_prefix_len <= 0:
            return 0
        if self._shared_prefix_k_centered is not None:
            return int(self._shared_prefix_k_centered.nbytes)
        if self._shared_prefix_u32 is not None:
            return int(self.n_kv_heads * self._shared_prefix_len * 64)
        return 0

    def _encode_slot_mx(self, slot: int, k_3d: mx.array) -> mx.array:
        s = int(slot)
        if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
            assert self._mus_all_mx is not None and self._e0s_all_mx is not None and self._s_heads_all_mx is not None
            return encode_keys_defl496_64b_batched_gpu(
                k_3d[None, ...],
                mx.array([s], dtype=mx.uint32),
                self._mus_all_mx,
                self._e0s_all_mx,
                self._s_heads_all_mx,
                self.r_base_pad_f16_mx,
            )[0]
        mx.eval(k_3d)  # guard: allow-eval (CPU fallback path)
        k_np = np.asarray(k_3d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        r_eff = self._r_eff_slot_np[s]
        if r_eff is None:
            r_eff = np.stack(
                [
                    (self.r_base_np[h] @ make_householder_basis(self._e0s_all_np[s, h])).astype(np.float32)
                    for h in range(self.n_kv_heads)
                ],
                axis=0,
            )
            if self.batch_size == 1:
                self._r_eff_slot_np[s] = r_eff
        return mx.array(
            encode_keys_defl496_64b_np(k_np, self._mus_all_np[s], self._e0s_all_np[s], r_eff, self._s_heads_all_np[s]),
            dtype=mx.uint32,
        )

    def _flush_staging_slot(self, slot: int) -> None:
        s = int(slot)
        st_k = self._slot_staging_k[s]
        if not st_k:
            return
        k_all = st_k[0] if len(st_k) == 1 else mx.concatenate(st_k, axis=1)
        t_len = int(k_all.shape[1])
        cal_n = t_len if self.cal_tokens is None else min(t_len, self.cal_tokens)
        k_cal = k_all[:, :cal_n, :].astype(mx.float32)  # guard: allow-fp32
        mx.eval(k_cal)  # guard: allow-eval (one-time causal prefill calibration)
        k_np = np.asarray(k_cal, dtype=np.float32)
        cal = calibrate_causal_defl496(k_np, r_base=self.r_base_np, axis_mode=self.axis_mode)
        self._set_calibration(cal, slot=s)
        self._ensure_capacity(t_len)
        assert self._keys_u32 is not None
        packed = self._encode_slot_mx(s, k_all)
        if self.batch_size == 1:
            self._keys_u32[:, :t_len, :] = packed
        else:
            self._keys_u32[s, :, :t_len, :] = packed
        st_k.clear()
        self._slot_n_staged[s] = 0
        self._suffix_lengths_np[s] = t_len
        if self._keys_u32 is not None:
            mx.eval(self._keys_u32)  # guard: allow-eval (release prefill BF16 staging graph immediately)

    def _flush_staging(self) -> None:
        self._flush_staging_slot(0)

    def append_slot_mx(self, slot: int, k_post_h_t_512: mx.array) -> None:
        """Append post-RoPE keys `[H_kv, T, 512]` to physical slot `slot`."""
        s = _validate_slot(slot, self.batch_size)
        t_len = int(k_post_h_t_512.shape[1])
        if t_len == 0:
            return
        if not self.slot_calibrated[s]:
            self._slot_staging_k[s].append(k_post_h_t_512)
            self._slot_n_staged[s] += t_len
            self._suffix_lengths_np[s] += t_len
            if self.cal_tokens is not None and int(self._slot_n_staged[s]) >= self.cal_tokens:
                self._flush_staging_slot(s)
            return
        start = int(self._suffix_lengths_np[s])
        end = start + t_len
        self._ensure_capacity(end)
        assert self._keys_u32 is not None
        packed = self._encode_slot_mx(s, k_post_h_t_512)
        if self.batch_size == 1:
            self._keys_u32[:, start:end, :] = packed
        else:
            self._keys_u32[s, :, start:end, :] = packed
        self._suffix_lengths_np[s] = end

    def append_batch_mx(
        self,
        k_post_4d: mx.array,
        *,
        slot_idx: mx.array | Sequence[int] | np.ndarray | None = None,
        valid_lens: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Append batched `[B_act, H_kv, T, 512]` post-RoPE keys across active `slot_idx` (zero-sync when calibrated)."""
        b_act, h_kv, t_len, d = map(int, k_post_4d.shape)
        if h_kv != self.n_kv_heads or d != HEAD_DIM_512:
            raise ValueError(f"Expected (*, {self.n_kv_heads}, T, {HEAD_DIM_512}), got {tuple(k_post_4d.shape)}")
        slots = _validate_slot_idx(slot_idx, b_act, self.batch_size, allow_duplicates=False, name="slot_idx")
        v_lens = (
            [t_len] * b_act
            if valid_lens is None
            else _validate_int_seq_nonneg(valid_lens, b_act, name="valid_lens", max_val=t_len)
        )
        if b_act == 0 or t_len == 0:
            return
        all_cal = all(bool(self.slot_calibrated[s]) for bi, s in enumerate(slots) if v_lens[bi] > 0)
        is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu

        if all_cal and is_gpu and all(v == t_len for v in v_lens):
            assert self._mus_all_mx is not None and self._e0s_all_mx is not None and self._s_heads_all_mx is not None
            cur_offs = [int(self._suffix_lengths_np[s]) for s in slots]
            max_needed = max(off + t_len for off in cur_offs)
            self._ensure_capacity(max_needed)
            assert self._keys_u32 is not None
            packed = encode_keys_defl496_64b_batched_gpu(
                k_post_4d,
                mx.array(slots, dtype=mx.uint32),
                self._mus_all_mx,
                self._e0s_all_mx,
                self._s_heads_all_mx,
                self.r_base_pad_f16_mx,
            )
            if self.batch_size == 1:
                off0 = cur_offs[0]
                self._keys_u32[:, off0 : off0 + t_len, :] = packed[0]
            elif len(set(cur_offs)) == 1:
                off0 = cur_offs[0]
                if slots == list(range(self.batch_size)):
                    self._keys_u32[:, :, off0 : off0 + t_len, :] = packed
                else:
                    self._keys_u32[mx.array(slots, dtype=mx.int32), :, off0 : off0 + t_len, :] = packed
            elif t_len == 1:
                s_i32 = mx.array(slots, dtype=mx.int32)[:, None]
                h_i32 = mx.arange(self.n_kv_heads, dtype=mx.int32)[None, :]
                t_i32 = mx.array(cur_offs, dtype=mx.int32)[:, None]
                self._keys_u32[s_i32, h_i32, t_i32, :] = packed[:, :, 0, :]
            else:
                for bi, s in enumerate(slots):
                    off_s = cur_offs[bi]
                    self._keys_u32[s, :, off_s : off_s + t_len, :] = packed[bi]
            for bi, s in enumerate(slots):
                self._suffix_lengths_np[s] = cur_offs[bi] + t_len
            return

        for bi, s in enumerate(slots):
            vl = v_lens[bi]
            if vl > 0:
                self.append_slot_mx(s, k_post_4d[bi, :, :vl, :])

    def append_mx(
        self,
        k_post_h_t_512: mx.array,
        *,
        slot_idx: mx.array | Sequence[int] | np.ndarray | None = None,
        valid_lens: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Append `[H_kv, T, 512]` (3D `B=1`) or `[B_act, H_kv, T, 512]` (4D `B>=1`) post-RoPE keys."""
        if k_post_h_t_512.ndim == 4:
            self.append_batch_mx(k_post_h_t_512, slot_idx=slot_idx, valid_lens=valid_lens)
            return
        self.append_slot_mx(0, k_post_h_t_512)

    def reset_slot(self, slot: int) -> None:
        s = _validate_slot(slot, self.batch_size)
        self._suffix_lengths_np[s] = 0
        self.slot_calibrated[s] = False
        self._slot_staging_k[s].clear()
        self._slot_n_staged[s] = 0
        self._r_eff_slot_np[s] = None

    def rewind_slot(self, slot: int, new_offset: int) -> None:
        s = _validate_slot(slot, self.batch_size)
        cur_tot = self._shared_prefix_len + int(self._suffix_lengths_np[s])
        target_tot = _reject_bool_scalar(new_offset, name="new_offset")
        if target_tot < self._shared_prefix_len or target_tot > cur_tot:
            raise ValueError(
                f"Invalid rewind_slot({s}, {target_tot}) for range [{self._shared_prefix_len}, {cur_tot}]"
            )
        target_suf = target_tot - self._shared_prefix_len
        if not self.slot_calibrated[s]:
            st_k = self._slot_staging_k[s]
            if target_suf == 0:
                st_k.clear()
            elif target_suf < int(self._slot_n_staged[s]):
                all_k = st_k[0] if len(st_k) == 1 else mx.concatenate(st_k, axis=1)
                st_k[:] = [all_k[:, :target_suf, :]]
            self._slot_n_staged[s] = target_suf
        self._suffix_lengths_np[s] = target_suf

    def rewind_to(self, new_offset: int, *, slot: int = 0) -> None:
        self.rewind_slot(slot, new_offset)

    def prefix_snapshot(self, *, slot: int = 0) -> dict[str, Any]:
        s = _validate_slot(slot, self.batch_size)
        if not self.slot_calibrated[s] and int(self._slot_n_staged[s]) > 0:
            self._flush_staging_slot(s)
        suf_off = int(self._suffix_lengths_np[s])
        if self._keys_u32 is None or suf_off == 0:
            return {
                "offset": 0,
                "keys_u32": np.zeros((self.n_kv_heads, 0, 16), dtype=np.uint32),
                "mus": None,
                "e0s": None,
                "r_eff": None,
                "s_heads": None,
            }
        keys_slice = self._keys_u32[:, :suf_off, :] if self.batch_size == 1 else self._keys_u32[s, :, :suf_off, :]
        mx.eval(keys_slice)  # guard: allow-eval (prefix snapshot copy)
        r_eff = self._r_eff_slot_np[s]
        if r_eff is None and self.slot_calibrated[s]:
            r_eff = np.stack(
                [
                    (self.r_base_np[h] @ make_householder_basis(self._e0s_all_np[s, h])).astype(np.float32)
                    for h in range(self.n_kv_heads)
                ],
                axis=0,
            )
        return {
            "offset": suf_off,
            "keys_u32": np.array(keys_slice, copy=True),
            "mus": self._mus_all_np[s].copy() if self.slot_calibrated[s] else None,
            "e0s": self._e0s_all_np[s].copy() if self.slot_calibrated[s] else None,
            "r_eff": r_eff.copy() if r_eff is not None else None,
            "s_heads": self._s_heads_all_np[s].copy() if self.slot_calibrated[s] else None,
        }

    def prefix_restore(self, snap: dict[str, Any], *, slot: int = 0) -> None:
        s = _validate_slot(slot, self.batch_size)
        off = _reject_bool_scalar(snap["offset"], name="offset")
        if off < 0:
            raise ValueError(f"Snapshot offset must be >= 0, got {off}")
        self._slot_staging_k[s].clear()
        self._slot_n_staged[s] = 0
        if snap.get("mus") is None:
            if off > 0:
                raise ValueError("Cannot restore non-empty D=512 snapshot without calibration stats (mus is None).")
            self.reset_slot(s)
            return
        self._ensure_capacity(off)
        assert self._keys_u32 is not None
        if off > 0:
            if self.batch_size == 1:
                self._keys_u32[:, :off, :] = mx.array(snap["keys_u32"], dtype=mx.uint32)
            else:
                self._keys_u32[s, :, :off, :] = mx.array(snap["keys_u32"], dtype=mx.uint32)
        self._suffix_lengths_np[s] = off
        self._set_calibration(
            {
                "mus": snap["mus"],
                "e0s": snap["e0s"],
                "r_eff": snap.get("r_eff"),
                "s_heads": snap["s_heads"],
            },
            slot=s,
        )

    def _score_sketch_u32_cpu_slot(
        self,
        q_hq_512: np.ndarray,
        u32_h_t_16: np.ndarray,
        mus: np.ndarray,
        e0s: np.ndarray,
        r_eff: np.ndarray,
        s_heads: np.ndarray,
        *,
        ref_mu: np.ndarray | None,
    ) -> np.ndarray:
        h_q = int(q_hq_512.shape[0])
        h_kv, t_mid, _ = u32_h_t_16.shape
        gqa = h_q // h_kv
        if t_mid == 0:
            return np.zeros((h_kv, 0), dtype=np.float32)
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        max_lvl = float((1 << self.q_bits) - 1)
        max_kidx = (1 << self.q_bits) - 1
        inv_sqrt_m = 1.0 / math.sqrt(float(N_BITS_496))
        out = np.full((h_kv, t_mid), -np.inf, dtype=np.float32)
        for h in range(h_kv):
            k_words = u32_h_t_16[h].copy()
            k15_raw = k_words[:, 15].copy()
            k_words[:, 15] &= np.uint32(0xFFFF)
            a_j = FP8_E4M3_LUT[((k15_raw >> np.uint32(16)) & np.uint32(0xFF)).astype(np.int32)]
            w_j = UFP8_E4M4_LUT[(k15_raw >> np.uint32(24)).astype(np.int32)]
            sh = float(s_heads[h])
            for g in range(gqa):
                qv = q_hq_512[h * gqa + g].astype(np.float32)
                q_bias = float(np.dot(qv, mus[h] - ref_mu[h])) if ref_mu is not None else 0.0
                q_e0 = float(np.dot(qv, e0s[h])) * sh
                rq = r_eff[h] @ qv
                qmax = float(np.max(np.abs(rq)))
                if qmax >= 1e-8:
                    delta = qmax / max_lvl
                    q_scale = delta * inv_sqrt_m * sh
                    kidx = np.clip(np.floor((rq / delta + max_lvl) * 0.5 + 0.5).astype(np.int32), 0, max_kidx)
                else:
                    q_scale = 0.0
                    kidx = np.zeros((N_BITS_496,), dtype=np.int32)
                acc = np.zeros((t_mid,), dtype=np.int32)
                for b in range(self.q_bits):
                    bit_b = ((kidx >> b) & 1).astype(np.uint32)
                    q_w = np.zeros((16,), dtype=np.uint32)
                    for w_i in range(15):
                        q_w[w_i] = np.uint32(int(np.sum(bit_b[w_i * 32 : (w_i + 1) * 32] << np.arange(32, dtype=np.uint32))))
                    q_w[15] = np.uint32(int(np.sum(bit_b[480:496] << np.arange(16, dtype=np.uint32))))
                    xor_w = np.ascontiguousarray(k_words ^ q_w[None, :], dtype=np.uint32)
                    p = np.sum(lut[xor_w.view(np.uint8).reshape(t_mid, 64)], axis=-1, dtype=np.int32)
                    acc += (1 << b) * (N_BITS_496 - 2 * p)
                s_g = q_bias + q_e0 * a_j + q_scale * w_j * acc.astype(np.float32)
                out[h] = np.maximum(out[h], s_g)
        return out

    def _shortlist_cpu_batched(
        self,
        q_3d: mx.array,
        slots: list[int],
        lens_np: np.ndarray,
        out_k: int,
    ) -> mx.array:
        mx.eval(q_3d)  # guard: allow-eval (CPU fallback path)
        q_np = np.asarray(q_3d.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        b_act, h_q, _ = q_np.shape
        gqa = h_q // self.n_kv_heads
        l_pre = self._shared_prefix_len
        pre_mid = max(0, l_pre - self.n_sinks) if l_pre > 0 else 0
        has_two_zone = pre_mid > 0 and (
            self._shared_prefix_k_centered is not None or self._shared_prefix_u32 is not None
        )
        k_pre_c_np = None
        if has_two_zone and self._shared_prefix_k_centered is not None:
            mx.eval(self._shared_prefix_k_centered)  # guard: allow-eval (CPU fallback path)
            k_pre_c_np = np.asarray(self._shared_prefix_k_centered.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        pre_u32_np = None
        if has_two_zone and self._shared_prefix_u32 is not None:
            mx.eval(self._shared_prefix_u32)  # guard: allow-eval (CPU fallback path)
            pre_u32_np = np.asarray(self._shared_prefix_u32[0], dtype=np.uint32)
        k_all_np = None
        if self._keys_u32 is not None:
            mx.eval(self._keys_u32)  # guard: allow-eval (CPU fallback path)
            k_all_np = np.asarray(self._keys_u32, dtype=np.uint32)

        surv = np.full((b_act, self.n_kv_heads, out_k), -1, dtype=np.int32)
        for bi, s in enumerate(slots):
            lb = int(lens_np[bi])
            if lb <= out_k:
                surv[bi] = _select_topk_cpu_row(
                    np.zeros((self.n_kv_heads, 0), dtype=np.float32),
                    seq_len=lb,
                    out_k=out_k,
                    n_sinks=self.n_sinks,
                    n_local=self.n_local,
                )
                continue
            mid_len = lb - self.n_sinks - self.n_local
            scores_mid = np.full((self.n_kv_heads, mid_len), -np.inf, dtype=np.float32)
            ref_mu = self._shared_prefix_mu_post_np if has_two_zone else None
            if has_two_zone:
                pm = min(pre_mid, mid_len)
                if k_pre_c_np is not None:
                    for h in range(self.n_kv_heads):
                        qh = q_np[bi, h * gqa : (h + 1) * gqa]
                        kh = k_pre_c_np[h, self.n_sinks : self.n_sinks + pm]
                        scores_mid[h, :pm] = np.max(qh @ kh.T, axis=0)
                else:
                    if pre_u32_np is None or self._shared_prefix_cal is None:
                        raise ValueError("Shared prefix sketched buffers/calibration are missing.")
                    r_eff_pre = self._shared_prefix_cal.get("r_eff_np")
                    if r_eff_pre is None:
                        r_base_pre = self._shared_prefix_cal.get("r_base_np")
                        if r_base_pre is None:
                            r_base_pre = np.asarray(
                                self._shared_prefix_cal["r_base_pad_f16"].astype(mx.float32)  # guard: allow-fp32
                            )[:, :, 1:]
                        r_eff_pre = np.stack(
                            [
                                (r_base_pre[h] @ make_householder_basis(self._shared_prefix_cal["e0s_np"][h])).astype(np.float32)
                                for h in range(self.n_kv_heads)
                            ],
                            axis=0,
                        )
                    scores_mid[:, :pm] = self._score_sketch_u32_cpu_slot(
                        q_np[bi],
                        pre_u32_np[:, self.n_sinks : self.n_sinks + pm, :],
                        self._shared_prefix_cal["mus_np"],
                        self._shared_prefix_cal["e0s_np"],
                        r_eff_pre,
                        self._shared_prefix_cal["s_heads_np"],
                        ref_mu=ref_mu,
                    )
                suf_m = max(0, mid_len - pre_mid)
                suf_start = 0
                suf_dst = pre_mid
            else:
                suf_m = mid_len
                suf_start = max(0, self.n_sinks - l_pre)
                suf_dst = 0
            if suf_m > 0:
                assert k_all_np is not None
                u_slot = k_all_np[:, suf_start : suf_start + suf_m, :] if self.batch_size == 1 else k_all_np[s, :, suf_start : suf_start + suf_m, :]
                r_eff_s = self._r_eff_slot_np[s]
                if r_eff_s is None:
                    r_eff_s = np.stack(
                        [
                            (self.r_base_np[h] @ make_householder_basis(self._e0s_all_np[s, h])).astype(np.float32)
                            for h in range(self.n_kv_heads)
                        ],
                        axis=0,
                    )
                scores_mid[:, suf_dst : suf_dst + suf_m] = self._score_sketch_u32_cpu_slot(
                    q_np[bi],
                    u_slot,
                    self._mus_all_np[s],
                    self._e0s_all_np[s],
                    r_eff_s,
                    self._s_heads_all_np[s],
                    ref_mu=ref_mu,
                )
            surv[bi] = _select_topk_cpu_row(
                scores_mid, seq_len=lb, out_k=out_k, n_sinks=self.n_sinks, n_local=self.n_local
            )
        return mx.array(surv, dtype=mx.int32)

    def shortlist(
        self,
        q: mx.array,
        *,
        k_total: int | None = None,
        slot_idx: mx.array | Sequence[int] | np.ndarray | None = None,
        slot_lengths: mx.array | Sequence[int] | np.ndarray | None = None,
    ) -> mx.array:
        """Select top-K D=512 KV indices (`[H_kv, out_k]` for 2D `q`, or `[B_act, H_kv, out_k]` for 3D `q`)."""
        eff_k = self.k_total if k_total is None else _reject_bool_scalar(k_total, name="k_total")
        if eff_k <= 0 or eff_k < self.n_sinks + self.n_local:
            raise ValueError(
                f"k_total ({eff_k}) must be > 0 and >= n_sinks + n_local ({self.n_sinks} + {self.n_local})"
            )
        # Zero-overhead B==1 single-zone D=512 fast path (before any list/numpy/slice allocations)
        if (
            self.batch_size == 1
            and self._shared_prefix_len == 0
            and slot_idx is None
            and slot_lengths is None
            and (q.ndim == 2 or int(q.shape[0]) == 1)
            and self.slot_calibrated[0]
            and mx.metal.is_available()
            and mx.default_device().type == mx.DeviceType.gpu
        ):
            seq_l0 = int(self._suffix_lengths_np[0])
            if (
                seq_l0 > eff_k
                and self._keys_u32 is not None
                and self.e0s_mx is not None
                and self.s_heads_mx is not None
                and self.r_eff_f16_mx is not None
            ):
                q_2d = q if q.ndim == 2 else q[0]
                res_2d = hist11_exact_shortlist_defl496_notrig(
                    q_2d,
                    self.e0s_mx,
                    self.s_heads_mx,
                    self.r_eff_f16_mx,
                    self._keys_u32,
                    seq_len=seq_l0,
                    k_total=eff_k,
                    n_sinks=self.n_sinks,
                    n_local=self.n_local,
                    q_bits=self.q_bits,
                )
                return res_2d if q.ndim == 2 else res_2d[None, ...]

        squeeze_b = q.ndim == 2
        q_3d = q[None, ...] if squeeze_b else q
        b_act = int(q_3d.shape[0])
        slots = _validate_slot_idx(slot_idx, b_act, self.batch_size, allow_duplicates=True, name="slot_idx")

        if slot_lengths is None:
            lens_list = [self._shared_prefix_len + int(self._suffix_lengths_np[s]) for s in slots]
        else:
            lens_list = _validate_int_seq_nonneg(slot_lengths, b_act, name="slot_lengths")
            for bi, (s, lb) in enumerate(zip(slots, lens_list)):
                max_slot_l = self._shared_prefix_len + int(self._suffix_lengths_np[s])
                if lb > max_slot_l:
                    raise ValueError(
                        f"slot_lengths[{bi}]={lb} exceeds slot {s} populated length ({max_slot_l})"
                    )
        lens_np = np.array(lens_list, dtype=np.int32)

        max_l = int(np.max(lens_np)) if b_act > 0 else 0
        if b_act == 0 or max_l == 0:
            empty = mx.zeros((b_act, self.n_kv_heads, 0), dtype=mx.int32)
            return empty[0] if squeeze_b else empty
        out_k = min(eff_k, max_l)

        # Flush staging only when suffix tokens actually enter the middle Stage-1 scored region
        for bi, s in enumerate(slots):
            if (
                int(lens_np[bi]) > out_k
                and (int(lens_np[bi]) - self.n_local) > self._shared_prefix_len
                and not self.slot_calibrated[s]
                and int(self._slot_n_staged[s]) > 0
            ):
                self._flush_staging_slot(s)

        if max_l <= eff_k:
            idx = mx.arange(out_k, dtype=mx.int32)[None, None, :]
            lens_mx = mx.array(lens_np, dtype=mx.int32)[:, None, None]
            res = mx.broadcast_to(
                mx.where(idx < lens_mx, idx, mx.array(-1, dtype=mx.int32)), (b_act, self.n_kv_heads, out_k)
            )
            return res[0] if squeeze_b else res

        if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
            res = self._shortlist_cpu_batched(q_3d, slots, lens_np, out_k)
            return res[0] if squeeze_b else res

        # Zero-overhead B==1 single-zone D=512 fast path (preserves exact pre-batched dispatch & r_eff parity)
        if (
            self.batch_size == 1
            and self._shared_prefix_len == 0
            and b_act == 1
            and slots[0] == 0
            and self._keys_u32 is not None
            and self.e0s_mx is not None
            and self.s_heads_mx is not None
            and self.r_eff_f16_mx is not None
        ):
            res_2d = hist11_exact_shortlist_defl496_notrig(
                q_3d[0],
                self.e0s_mx,
                self.s_heads_mx,
                self.r_eff_f16_mx,
                self._keys_u32,
                seq_len=int(lens_np[0]),
                k_total=eff_k,
                n_sinks=self.n_sinks,
                n_local=self.n_local,
                q_bits=self.q_bits,
            )
            return res_2d if squeeze_b else res_2d[None, ...]

        keys_4d = self.keys_u32_4d
        if keys_4d is None:
            keys_4d = mx.zeros(
                (self.batch_size, self.n_kv_heads, max(1, max_l - self._shared_prefix_len), 16), dtype=mx.uint32
            )
        if self._mus_all_mx is None:
            self._sync_cal_mx()
        assert self._mus_all_mx is not None and self._e0s_all_mx is not None and self._s_heads_all_mx is not None

        res = hist11_exact_shortlist_defl496_notrig_batched(
            q_3d,
            self._mus_all_mx,
            self._e0s_all_mx,
            self._s_heads_all_mx,
            self.r_base_pad_f16_mx,
            keys_4d,
            slot_lengths=lens_np,
            slot_ids=slots,
            k_total=eff_k,
            n_sinks=self.n_sinks,
            n_local=self.n_local,
            q_bits=self.q_bits,
            shared_prefix_len=self._shared_prefix_len,
            shared_prefix_k_centered=self._shared_prefix_k_centered,
            shared_prefix_mu_post=self._shared_prefix_mu_post_mx,
            shared_prefix_u32=self._shared_prefix_u32,
            shared_prefix_cal=self._shared_prefix_cal,
        )
        return res[0] if squeeze_b else res

    def active_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        total = self.shared_prefix_nbytes() if include_shared_prefix else 0
        for s in range(self.batch_size):
            if self.slot_calibrated[s]:
                total += int(self.n_kv_heads * int(self._suffix_lengths_np[s]) * 64)
            else:
                total += sum(int(k.nbytes) for k in self._slot_staging_k[s])
        return total
