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

    const uint base_ml = q_h * NUM_SPLITS;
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
        const size_t ob = size_t(base_ml + s) * HEAD_DIM + d0;
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            acc[i] = metal::fma(o_part[ob + i], ws, acc[i]);
        }}
    }}

    const uint out_b = q_h * HEAD_DIM + d0;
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
    num_splits: int = 4,
    scale: float | None = None,
) -> mx.array:
    """Zero-copy 4D Split-K BF16 FlashDecoding (`[H_q, D]` bf16, `D in {128, 256, 512}`) with `-1` masked-index support."""
    h_q, head_dim = int(q_bf16.shape[0]), int(q_bf16.shape[1])
    if head_dim == 512:
        eff_scale = (1.0 / math.sqrt(512.0)) if scale is None else float(scale)
        return sparse_gather_sdpa_4d_d512_bf16_metal(
            q_bf16,
            k_4d_bf16,
            v_4d_bf16,
            survivors_i32,
            layout=layout,
            slot_id=slot_id,
            scale=eff_scale,
            num_splits=num_splits,
        )
    h_kv = int(k_4d_bf16.shape[2]) if layout == "th" else int(k_4d_bf16.shape[1])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_kernel(head_dim, gqa, layout, num_splits)
    cfg = mx.array([int(slot_id)], dtype=mx.uint32)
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
    axis `e0*`; otherwise defaults to `mu_hat = mu / ||mu||`.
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
        ulong word = 0ULL;
        if (tid < 3u) {{
            uint base = tid * 64u;
            for (uint i = 0; i < 64u; ++i) word |= (ulong(s_sh[base + i]) << i);
        }} else {{
            for (uint i = 0; i < 48u; ++i) word |= (ulong(s_sh[192u + i]) << i);
            word |= (a_u8 << 48) | (w_u8 << 56);
        }}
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
        const device half* r_row = r_eff_f16 + (size_t(kv_h) * 240u + tid) * 256u;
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
        k = *(const device ulong4*)(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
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
        float2 ab = is_lo ? ((const device float2*)(q_ab + (kv_h * GQA + g) * 64u))[lane] : float2(0.0f);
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
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 64u);
    for (uint i = tid; i < GQA * 32u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    const bool valid = (t < out_len);
    ulong4 k = ulong4(0ULL);
    float car_fin[GQA];
    #pragma unroll
    for (uint g = 0; g < GQA; ++g) car_fin[g] = qm_sh[g * 4u + 3u];
    if (valid) {{
        k = *(const device ulong4*)(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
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
    const uint total_k = n_sinks + k_mid + n_local;

    const device uint* h_row = hist + size_t(kv_h) * 2048u;
    uint c_loc[8];
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {{
        uint b = 2047u - (tid * 8u + j);
        uint v = h_row[b];
        c_loc[j] = v;
        my_sum += v;
    }}
    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    threadgroup uint sh_nbnd;
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {{
        sh_bthresh = 0u;
        sh_nstrict = 0u;
        sh_nbnd = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {{
        if (s < sg) tg_off += sg_sums[s];
    }}
    uint run = tg_off + sg_excl;
    if (k_mid > 0u) {{
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {{
            uint nxt = run + c_loc[j];
            if (run < k_mid && nxt >= k_mid) {{
                sh_bthresh = 2047u - (tid * 8u + j);
                sh_nstrict = run;
                sh_nbnd = c_loc[j];
            }}
            run = nxt;
        }}
    }}

    threadgroup uint tg_strict_idx[1024];
    threadgroup uint tg_bnd_idx[1024];
    threadgroup ushort tg_bnd_ord[1024];
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    threadgroup uint g_strict_base;
    threadgroup uint g_bnd_base;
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

    const size_t surv_base = size_t(kv_h) * total_k;
    if (tg_id == 0u) {{
        if (tid == 0u) {{
            bnd_meta[kv_h * 4u + 0u] = n_strict;
            bnd_meta[kv_h * 4u + 1u] = need_bnd;
            bnd_meta[kv_h * 4u + 2u] = use_exact_bnd ? n_bnd_tot : 0u;
            bnd_meta[kv_h * 4u + 3u] = n_sinks;
        }}
        for (uint i = tid; i < n_sinks; i += 256u) survivors[surv_base + i] = int(i);
        for (uint i = tid; i < n_local; i += 256u) survivors[surv_base + n_sinks + k_mid + i] = int(local_start + i);
    }}

    const uint t_base = tg_id * 1024u + tid * 4u;
    const device ushort* ord_row = kv_ord16 + size_t(kv_h) * L;
    if (t_base + 4u <= L) {{
        ushort4 v4 = *(const device ushort4*)(ord_row + t_base);
        ushort vs[4] = {{v4.x, v4.y, v4.z, v4.w}};
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {{
            uint b = uint(vs[j] >> 5);
            if (b > b_thresh) {{
                uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                tg_strict_idx[s] = t_base + j + idx_offset;
            }} else if (b == b_thresh && need_bnd > 0u) {{
                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                tg_bnd_idx[s] = t_base + j + idx_offset;
                tg_bnd_ord[s] = vs[j];
            }}
        }}
    }} else if (t_base < L) {{
        for (uint j = 0; j < 4u && (t_base + j) < L; ++j) {{
            ushort v = ord_row[t_base + j];
            uint b = uint(v >> 5);
            if (b > b_thresh) {{
                uint s = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                tg_strict_idx[s] = t_base + j + idx_offset;
            }} else if (b == b_thresh && need_bnd > 0u) {{
                uint s = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                tg_bnd_idx[s] = t_base + j + idx_offset;
                tg_bnd_ord[s] = v;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sc = atomic_load_explicit(&tg_strict_cnt, memory_order_relaxed);
    uint n_bc = atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed);
    if (tid == 0u) {{
        device atomic_uint* cnt_a = (device atomic_uint*)(counters + kv_h * 2u);
        g_strict_base = (n_sc > 0u) ? atomic_fetch_add_explicit(&cnt_a[0], n_sc, memory_order_relaxed) : 0u;
        g_bnd_base    = (n_bc > 0u) ? atomic_fetch_add_explicit(&cnt_a[1], n_bc, memory_order_relaxed) : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_sc; i += 256u) {{
        uint dst = g_strict_base + i;
        if (dst < n_strict) survivors[surv_base + n_sinks + dst] = int(tg_strict_idx[i]);
    }}
    if (use_exact_bnd) {{
        const size_t b_base = size_t(kv_h) * MAX_BND;
        for (uint i = tid; i < n_bc; i += 256u) {{
            uint dst = g_bnd_base + i;
            if (dst < MAX_BND) {{
                bnd_idx[b_base + dst] = int(tg_bnd_idx[i]);
                bnd_ord[b_base + dst] = tg_bnd_ord[i];
            }}
        }}
    }} else if (g_bnd_base < need_bnd) {{
        uint take_b = min(n_bc, need_bnd - g_bnd_base);
        for (uint i = tid; i < take_b; i += 256u) {{
            survivors[surv_base + n_sinks + n_strict + g_bnd_base + i] = int(tg_bnd_idx[i]);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_compact_split",
        input_names=["kv_ord16", "hist", "cfg"],
        output_names=["survivors", "counters", "bnd_idx", "bnd_ord", "bnd_meta"],
        source=source,
    )


@lru_cache(maxsize=4)
def _build_hist11_bnd_finalize_kernel():
    source = f"""
    constexpr uint MAX_BND = {MAX_EXACT_BND}u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint kv_h = thread_position_in_grid.y;
    const uint total_k = survivors_in_shape[1];
    const size_t surv_base = size_t(kv_h) * total_k;

    const uint n_strict = bnd_meta[kv_h * 4u + 0u];
    const uint need_bnd = bnd_meta[kv_h * 4u + 1u];
    const uint n_bnd    = bnd_meta[kv_h * 4u + 2u];
    const uint n_sinks  = bnd_meta[kv_h * 4u + 3u];

    for (uint i = tid; i < total_k; i += 256u) {{
        survivors_out[surv_base + i] = survivors_in[surv_base + i];
    }}
    if (n_bnd == 0u || need_bnd == 0u) return;

    threadgroup atomic_uint sub_hist[32];
    threadgroup uint sub_off[32];
    threadgroup atomic_uint sub_cur[32];
    if (tid < 32u) {{
        atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_cur[tid], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t b_base = size_t(kv_h) * MAX_BND;
    for (uint i = tid; i < n_bnd; i += 256u) {{
        uint sub_desc = 31u - uint(bnd_ord[b_base + i] & 31u);
        atomic_fetch_add_explicit(&sub_hist[sub_desc], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {{
        uint c = atomic_load_explicit(&sub_hist[tid], memory_order_relaxed);
        sub_off[tid] = simd_prefix_exclusive_sum(c);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_bnd; i += 256u) {{
        uint sub_desc = 31u - uint(bnd_ord[b_base + i] & 31u);
        uint pos = sub_off[sub_desc] + atomic_fetch_add_explicit(&sub_cur[sub_desc], 1u, memory_order_relaxed);
        if (pos < need_bnd) {{
            survivors_out[surv_base + n_sinks + n_strict + pos] = bnd_idx[b_base + i];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_bnd_finalize",
        input_names=["survivors_in", "bnd_idx", "bnd_ord", "bnd_meta"],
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
    h_q = int(q_2d.shape[0])
    h_kv = int(keys_u64.shape[0])
    gqa = h_q // h_kv
    if seq_len <= k_total:
        return mx.broadcast_to(mx.arange(seq_len, dtype=mx.int32)[None, :], (h_kv, seq_len))

    local_start = seq_len - n_local
    mid_len = local_start - n_sinks
    k_mid = min(k_total - n_sinks - n_local, mid_len)
    total_k = n_sinks + k_mid + n_local

    prep_k = _build_q_prep_defl240_shift_kernel(gqa, profile)
    q_planes, q_meta, q_ab = prep_k(  # guard: allow-fp32
        inputs=[q_2d, mus_f32, e0s_f32, s_heads_f32, r_eff_f16, c_pre_f32],
        output_shapes=[(h_q, 16), (h_q, 4), (h_q, 64)],
        output_dtypes=[mx.uint64, mx.float32, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )

    variant: Literal["spectral_split", "positions"] = "positions" if positions is not None else "spectral_split"
    s1_k = _build_defl240_hist11_stage1_kernel(gqa, profile, variant=variant)
    slice_cfg = mx.array([n_sinks, n_sinks, mid_len], dtype=mx.uint32)
    s1_in = [q_planes, q_meta, q_ab, keys_u64, slice_cfg]
    if positions is not None:
        s1_in.append(positions.astype(mx.uint32))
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
    cfg2 = mx.array([k_mid, n_sinks, n_sinks, local_start, n_local], dtype=mx.uint32)
    n_tg2 = (mid_len + 1023) // 1024
    surv_raw, _cnt, bnd_idx, bnd_ord, bnd_meta = s2_k(
        inputs=[kv_ord16, hist, cfg2],
        output_shapes=[(h_kv, total_k), (h_kv, 2), (h_kv, MAX_EXACT_BND), (h_kv, MAX_EXACT_BND), (h_kv, 4)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32, mx.uint16, mx.uint32],
        grid=(n_tg2 * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
        init_value=0,
    )

    s3_k = _build_hist11_bnd_finalize_kernel()
    surv = s3_k(
        inputs=[surv_raw, bnd_idx, bnd_ord, bnd_meta],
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
        const device half* r_row = r_eff_f16 + (size_t(kv_h) * 127u + tid) * 128u;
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
        k = *(const device ulong4*)(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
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
    const device float2* q_ab_v2 = (const device float2*)(q_ab + kv_h * GQA * 128u);
    for (uint i = tid; i < GQA * 64u; i += 256u) q_ab_sh[i] = q_ab_v2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = thread_position_in_grid.x;
    if (t >= out_len) return;
    const ulong4 k = *(const device ulong4*)(keys_u64 + (size_t(kv_h) * L_stride + (start_idx + t)) * 4u);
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
# 7. Chunk-Allocated `SketchKVCache` (Prefix Reuse, Eviction & Rollback Safe)
# ---------------------------------------------------------------------------

class SketchKVCache:
    """Chunk-allocated `O(1)` 32 B/key KV sketch mirror pairing with a BF16 value/key bank.

    Guarantees exact `0.0` drift across `rewind_to` (speculative rollback),
    `prefix_snapshot`/`prefix_restore`, and non-contiguous rolling ring slots.
    """

    def __init__(
        self,
        *,
        n_kv_heads: int,
        head_dim: int = 256,
        profile: RoPEProfile = ROPE_QWEN35_D256,
        chunk_step: int = 2048,
        n_sinks: int = 16,
        n_local: int = 128,
        k_total: int = 512,
        cal_tokens: int | None = None,
        seed: int = 20261206,
    ) -> None:
        if head_dim != 256:
            raise NotImplementedError("SketchKVCache currently serves Defl240-Q4-32B (D=256).")
        if cal_tokens is not None and int(cal_tokens) < 1:
            raise ValueError("cal_tokens must be positive when set")
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.profile = profile
        self.chunk_step = int(chunk_step)
        self.n_sinks = int(n_sinks)
        self.n_local = int(n_local)
        self.k_total = int(k_total)
        self.cal_tokens: int | None = None if cal_tokens is None else int(cal_tokens)
        self.r_base_np = make_orthogonal_projection(self.n_kv_heads, self.head_dim, 240, seed=seed)

        self.offset: int = 0
        self.capacity: int = 0
        self._keys_u64: mx.array | None = None
        self._positions_np: np.ndarray | None = None
        self._non_contiguous_positions: bool = False
        self._staging_k: list[mx.array] = []
        self._staging_q: list[mx.array] = []
        self._n_staged: int = 0

        self.calibrated: bool = False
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

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self._keys_u64 is not None:
            return
        new_cap = ((needed + self.chunk_step - 1) // self.chunk_step) * self.chunk_step
        new_buf = mx.zeros((self.n_kv_heads, new_cap, 4), dtype=mx.uint64)
        new_pos = np.zeros((new_cap,), dtype=np.uint32)
        if self._keys_u64 is not None and self.offset > 0:
            new_buf[:, : self.offset, :] = self._keys_u64[:, : self.offset, :]
            assert self._positions_np is not None
            new_pos[: self.offset] = self._positions_np[: self.offset]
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

    def append_prefill(
        self,
        k_pre_np: np.ndarray | None,
        k_post_np: np.ndarray,
        *,
        q_prefill_np: np.ndarray | None = None,
    ) -> None:
        """Calibrate causally from prefill `[H_kv, T, D]` and encode all prefill keys.

        If `k_pre_np` is `None`, recovers pre-RoPE keys via exact inverse RoPE on `k_post_np`.
        """
        t_len = int(k_post_np.shape[1])
        pos = np.arange(self.offset, self.offset + t_len, dtype=np.uint32)
        if not self.calibrated:
            k_pre_eff = (
                self._inverse_rope_np(k_post_np, pos)
                if k_pre_np is None
                else k_pre_np.astype(np.float32)
            )
            c_pre = k_pre_eff.mean(axis=1).astype(np.float32)
            k_res = k_post_np.astype(np.float32) - self._apply_rope_np(c_pre, pos)
            cal = calibrate_causal_defl240(
                k_pre_eff, k_res, r_base=self.r_base_np, q_prefill=q_prefill_np
            )
            self.c_pre_np = cal["c_pre"]
            self.mus_np = cal["mus"]
            self.e0s_np = cal["e0s"]
            self.r_eff_np = cal["r_eff"]
            self.s_heads_np = cal["s_heads"]
            self.c_pre_mx = mx.array(self.c_pre_np, dtype=mx.float32)
            self.mus_mx = mx.array(self.mus_np, dtype=mx.float32)
            self.e0s_mx = mx.array(self.e0s_np, dtype=mx.float32)
            self.s_heads_mx = mx.array(self.s_heads_np, dtype=mx.float32)
            self.r_eff_f16_mx = mx.array(self.r_eff_np, dtype=mx.float16)
            self.calibrated = True
        self.append_decode(k_post_np, positions=pos)

    def append_decode(self, k_post_np: np.ndarray, *, positions: np.ndarray | None = None) -> None:
        if not self.calibrated:
            raise RuntimeError("SketchKVCache must be calibrated via append_prefill before append_decode.")
        assert (
            self.c_pre_np is not None
            and self.mus_np is not None
            and self.e0s_np is not None
            and self.r_eff_np is not None
            and self.s_heads_np is not None
        )
        t_len = int(k_post_np.shape[1])
        pos = (
            np.arange(self.offset, self.offset + t_len, dtype=np.uint32)
            if positions is None
            else np.asarray(positions, dtype=np.uint32)
        )
        self._ensure_capacity(self.offset + t_len)
        assert self._keys_u64 is not None and self._positions_np is not None
        k_res = k_post_np.astype(np.float32) - self._apply_rope_np(self.c_pre_np, pos)
        packed = encode_keys_defl240_32b_np(k_res, self.mus_np, self.e0s_np, self.r_eff_np, self.s_heads_np)
        self._keys_u64[:, self.offset : self.offset + t_len, :] = mx.array(packed, dtype=mx.uint64)
        self._positions_np[self.offset : self.offset + t_len] = pos
        if positions is not None and not np.array_equal(
            pos, np.arange(self.offset, self.offset + t_len, dtype=np.uint32)
        ):
            self._non_contiguous_positions = True
        self.offset += t_len

    def append_decode_mx(
        self,
        k_post_mx: mx.array,
        *,
        positions: np.ndarray | None = None,
    ) -> None:
        """Encode and append `[H_kv, T, 256]` post-RoPE keys on Metal GPU with zero CPU sync."""
        if not self.calibrated:
            raise RuntimeError("SketchKVCache must be calibrated via append_prefill before append_decode_mx.")
        t_len = int(k_post_mx.shape[1])
        if t_len == 0:
            return
        if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
            self.append_decode(np.array(k_post_mx.astype(mx.float32)), positions=positions)
            return
        assert (
            self.c_pre_mx is not None
            and self.mus_mx is not None
            and self.e0s_mx is not None
            and self.s_heads_mx is not None
            and self.r_eff_f16_mx is not None
        )
        pos = (
            np.arange(self.offset, self.offset + t_len, dtype=np.uint32)
            if positions is None
            else np.asarray(positions, dtype=np.uint32)
        )
        self._ensure_capacity(self.offset + t_len)
        assert self._keys_u64 is not None and self._positions_np is not None
        pos_mx = (
            mx.arange(self.offset, self.offset + t_len, dtype=mx.uint32)
            if positions is None
            else mx.array(pos, dtype=mx.uint32)
        )
        packed = encode_keys_defl240_32b_gpu(
            k_post_mx,
            pos_mx,
            self.c_pre_mx,
            self.mus_mx,
            self.e0s_mx,
            self.s_heads_mx,
            self.r_eff_f16_mx,
            profile=self.profile,
        )
        self._keys_u64[:, self.offset : self.offset + t_len, :] = packed
        self._positions_np[self.offset : self.offset + t_len] = pos
        if positions is not None and not np.array_equal(
            pos, np.arange(self.offset, self.offset + t_len, dtype=np.uint32)
        ):
            self._non_contiguous_positions = True
        self.offset += t_len

    def _calibrate_from_mx(
        self,
        k_cal_mx: mx.array,
        *,
        q_cal_mx: mx.array | None = None,
        pos_start: int = 0,
    ) -> None:
        cal_cap = 2048 if self.cal_tokens is None else self.cal_tokens
        cal_n = min(int(k_cal_mx.shape[1]), cal_cap)
        k_np = np.array(k_cal_mx[:, :cal_n, :].astype(mx.float32))
        q_np: np.ndarray | None = None
        if q_cal_mx is not None and int(q_cal_mx.shape[1]) > 0:
            q_sub = q_cal_mx[:, : min(int(q_cal_mx.shape[1]), cal_cap), :]
            q_np = np.array(q_sub.astype(mx.float32))
        pos = np.arange(pos_start, pos_start + cal_n, dtype=np.uint32)
        k_pre_eff = self._inverse_rope_np(k_np, pos)
        c_pre = k_pre_eff.mean(axis=1).astype(np.float32)
        k_res = k_np - self._apply_rope_np(c_pre, pos)
        cal = calibrate_causal_defl240(
            k_pre_eff, k_res, r_base=self.r_base_np, q_prefill=q_np
        )
        self.c_pre_np = cal["c_pre"]
        self.mus_np = cal["mus"]
        self.e0s_np = cal["e0s"]
        self.r_eff_np = cal["r_eff"]
        self.s_heads_np = cal["s_heads"]
        self.c_pre_mx = mx.array(self.c_pre_np, dtype=mx.float32)
        self.mus_mx = mx.array(self.mus_np, dtype=mx.float32)
        self.e0s_mx = mx.array(self.e0s_np, dtype=mx.float32)
        self.s_heads_mx = mx.array(self.s_heads_np, dtype=mx.float32)
        self.r_eff_f16_mx = mx.array(self.r_eff_np, dtype=mx.float16)
        self.calibrated = True

    def _flush_staging_mx(self) -> None:
        if self.calibrated or self._n_staged == 0:
            return
        all_k = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=1)
        all_q = (
            (self._staging_q[0] if len(self._staging_q) == 1 else mx.concatenate(self._staging_q, axis=1))
            if self._staging_q
            else None
        )
        self._calibrate_from_mx(all_k, q_cal_mx=all_q, pos_start=0)
        self._staging_k.clear()
        self._staging_q.clear()
        self._n_staged = 0
        self.offset = 0
        self.append_decode_mx(all_k)

    def append_mx(
        self,
        k_post_mx: mx.array,
        *,
        q_prefill_mx: mx.array | None = None,
    ) -> None:
        """Deferred causal-window (`cal_tokens`) calibration + zero-CPU-sync GPU encode."""
        t_len = int(k_post_mx.shape[1])
        if t_len == 0:
            return
        if self.calibrated:
            self.append_decode_mx(k_post_mx)
            return
        if self.cal_tokens is None:
            self.append_prefill_mx(k_post_mx, q_prefill_mx=q_prefill_mx)
            return
        self._staging_k.append(k_post_mx)
        if q_prefill_mx is not None and int(q_prefill_mx.shape[1]) > 0:
            self._staging_q.append(q_prefill_mx)
        self._n_staged += t_len
        self.offset += t_len
        if self._n_staged >= self.cal_tokens:
            self._flush_staging_mx()

    def append_prefill_mx(
        self,
        k_post_mx: mx.array,
        *,
        q_prefill_mx: mx.array | None = None,
    ) -> None:
        """Calibrate once on first prefill chunk (capped at causal `[:2048]`, with optional `q_prefill` for `e0*`), then GPU-encode."""
        t_len = int(k_post_mx.shape[1])
        if t_len == 0:
            return
        if not self.calibrated:
            self._calibrate_from_mx(k_post_mx, q_cal_mx=q_prefill_mx, pos_start=self.offset)
        self.append_decode_mx(k_post_mx)

    def rewind_to(self, new_offset: int) -> None:
        if new_offset < 0 or new_offset > self.offset:
            raise ValueError(f"Invalid rewind_to({new_offset}) for offset={self.offset}")
        target = int(new_offset)
        if not self.calibrated:
            if target == 0:
                self._staging_k.clear()
                self._staging_q.clear()
            elif target < self._n_staged:
                all_k = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=1)
                self._staging_k = [all_k[:, :target, :]]
                if self._staging_q:
                    all_q = self._staging_q[0] if len(self._staging_q) == 1 else mx.concatenate(self._staging_q, axis=1)
                    if int(all_q.shape[1]) > target:
                        self._staging_q = [all_q[:, :target, :]]
            self._n_staged = target
        self.offset = target

    def prefix_snapshot(self) -> dict[str, Any]:
        if not self.calibrated and self._n_staged > 0:
            self._flush_staging_mx()
        assert self._keys_u64 is not None and self._positions_np is not None
        return {
            "offset": self.offset,
            "keys_u64": np.array(self._keys_u64[:, : self.offset, :], copy=True),
            "positions": self._positions_np[: self.offset].copy(),
            "non_contiguous": self._non_contiguous_positions,
            "c_pre": self.c_pre_np.copy() if self.c_pre_np is not None else None,
            "mus": self.mus_np.copy() if self.mus_np is not None else None,
            "e0s": self.e0s_np.copy() if self.e0s_np is not None else None,
            "r_eff": self.r_eff_np.copy() if self.r_eff_np is not None else None,
            "s_heads": self.s_heads_np.copy() if self.s_heads_np is not None else None,
        }

    def prefix_restore(self, snap: dict[str, Any]) -> None:
        off = int(snap["offset"])
        self._staging_k.clear()
        self._staging_q.clear()
        self._n_staged = 0
        self._ensure_capacity(off)
        assert self._keys_u64 is not None and self._positions_np is not None
        self._keys_u64[:, :off, :] = mx.array(snap["keys_u64"], dtype=mx.uint64)
        self._positions_np[:off] = snap["positions"]
        self.offset = off
        self._non_contiguous_positions = bool(snap["non_contiguous"])
        self.c_pre_np = snap["c_pre"].copy()
        self.mus_np = snap["mus"].copy()
        self.e0s_np = snap["e0s"].copy()
        self.r_eff_np = snap["r_eff"].copy()
        self.s_heads_np = snap["s_heads"].copy()
        self.c_pre_mx = mx.array(self.c_pre_np, dtype=mx.float32)
        self.mus_mx = mx.array(self.mus_np, dtype=mx.float32)
        self.e0s_mx = mx.array(self.e0s_np, dtype=mx.float32)
        self.s_heads_mx = mx.array(self.s_heads_np, dtype=mx.float32)
        self.r_eff_f16_mx = mx.array(self.r_eff_np, dtype=mx.float16)
        self.calibrated = True

    def shortlist(self, q_2d: mx.array, *, k_total: int | None = None) -> mx.array:
        if not self.calibrated and self._n_staged > 0:
            self._flush_staging_mx()
        assert self._keys_u64 is not None and self.mus_mx is not None and self.e0s_mx is not None
        assert self.s_heads_mx is not None and self.r_eff_f16_mx is not None and self.c_pre_mx is not None
        eff_k = self.k_total if k_total is None else int(k_total)
        pos_arg = None
        if self._non_contiguous_positions and self.offset > eff_k:
            assert self._positions_np is not None
            mid_pos = self._positions_np[self.n_sinks : self.offset - self.n_local]
            pos_arg = mx.array(mid_pos, dtype=mx.uint32)
        return hist11_exact_shortlist_defl240(
            q_2d,
            self.mus_mx,
            self.e0s_mx,
            self.s_heads_mx,
            self.r_eff_f16_mx,
            self.c_pre_mx,
            self._keys_u64,
            seq_len=self.offset,
            k_total=eff_k,
            n_sinks=self.n_sinks,
            n_local=self.n_local,
            profile=self.profile,
            positions=pos_arg,
        )

    def active_nbytes(self) -> int:
        if self.calibrated:
            return int(self.n_kv_heads * self.offset * 32)
        return sum(int(k.nbytes) for k in self._staging_k)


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
            half4 rv = *(const device half4*)(r_eff_f16 + r_base + j);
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
            half4 rv = *(const device half4*)(r_eff_f16 + r_base + j);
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
        f"constant constexpr float INV_SQRT_M = {1.0 / math.sqrt(496.0):.10f}f;\n"
        f"constant constexpr float MAX_LVL = {max_level:.1f}f;\n"
        f"constant constexpr int MAX_KIDX = {max_kidx};\n"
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
        const device half* r_row = r_eff_f16 + (size_t(kv_h) * 496u + tid) * 512u;
        float acc = 0.0f;
        for (uint j = 0; j < 512u; j += 4u) {{
            half4 rv = *(const device half4*)(r_row + j);
            acc = metal::fma(float(rv.x), q_sh[j + 0u], acc);
            acc = metal::fma(float(rv.y), q_sh[j + 1u], acc);
            acc = metal::fma(float(rv.z), q_sh[j + 2u], acc);
            acc = metal::fma(float(rv.w), q_sh[j + 3u], acc);
        }}
        rq0 = acc;
    }}
    float rq1 = 0.0f;
    if (tid + 256u < 496u) {{
        const device half* r_row = r_eff_f16 + (size_t(kv_h) * 496u + (tid + 256u)) * 512u;
        float acc = 0.0f;
        for (uint j = 0; j < 512u; j += 4u) {{
            half4 rv = *(const device half4*)(r_row + j);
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
        const device uint4* kp = (const device uint4*)(keys_u32 + (kv_row_base + (start_idx + t)) * 16u);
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
    h_q = int(q_2d.shape[0])
    h_kv = int(keys_u32.shape[0])
    gqa = h_q // h_kv
    if seq_len <= k_total:
        return mx.broadcast_to(mx.arange(seq_len, dtype=mx.int32)[None, :], (h_kv, seq_len))

    local_start = seq_len - n_local
    mid_len = local_start - n_sinks
    k_mid = min(k_total - n_sinks - n_local, mid_len)
    total_k = n_sinks + k_mid + n_local

    prep_k = _build_q_prep_defl496_notrig_kernel(gqa, q_bits)
    q_planes, q_meta = prep_k(  # guard: allow-fp32
        inputs=[mx.contiguous(q_2d), e0s_f32, s_heads_f32, r_eff_f16],
        output_shapes=[(h_q, q_bits * 16), (h_q, 2)],
        output_dtypes=[mx.uint32, mx.float32],
        grid=(256, h_q, 1),
        threadgroup=(256, 1, 1),
    )

    s1_k = _build_defl496_notrig_hist11_stage1_kernel(gqa, q_bits, keys_per_thread)
    slice_cfg = mx.array([n_sinks, mid_len], dtype=mx.uint32)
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
    cfg2 = mx.array([k_mid, n_sinks, n_sinks, local_start, n_local], dtype=mx.uint32)
    n_tg2 = (mid_len + 1023) // 1024
    surv_raw, _cnt, bnd_idx, bnd_ord, bnd_meta = s2_k(
        inputs=[kv_ord16, hist, cfg2],
        output_shapes=[(h_kv, total_k), (h_kv, 2), (h_kv, MAX_EXACT_BND), (h_kv, MAX_EXACT_BND), (h_kv, 4)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32, mx.uint16, mx.uint32],
        grid=(n_tg2 * 256, h_kv, 1),
        threadgroup=(256, 1, 1),
        init_value=0,
    )

    s3_k = _build_hist11_bnd_finalize_kernel()
    (surv,) = s3_k(
        inputs=[surv_raw, bnd_idx, bnd_ord, bnd_meta],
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
    const device bfloat4* qp = (const device bfloat4*)(Q + size_t(q_h) * 512u + d0);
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
        const device bfloat4* kp = (const device bfloat4*)(K + tok_base);
        const device bfloat4* vp = (const device bfloat4*)(V + tok_base);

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
    const device bfloat4* qp0 = (const device bfloat4*)(Q + size_t(q_h0) * 512u + d0);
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
    const device bfloat4* qp0 = (const device bfloat4*)(Q + size_t(q_h0) * 512u + d0);
    const device bfloat4* qp1 = (const device bfloat4*)(Q + size_t(q_h0 + 1u) * 512u + d0);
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
        const device vec<int8_t, 4>* kp = (const device vec<int8_t, 4>*)(K + vec_off);
        const device vec<int8_t, 4>* vp = (const device vec<int8_t, 4>*)(V + vec_off);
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


class SketchKVCacheD512:
    """Chunk-allocated zero-trig `64 B/key` (`Defl496-Q4-64B`) KV sketch mirror for `D=512` global layers (`fs-ivu0`).

    Pairs with lossless `fast-gemma4` `kv_i8` or `BF16` KV banks without blind post-RoPE rotation.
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
        seed: int = 20261207,
    ) -> None:
        if int(k_total) < 512:
            raise ValueError(f"SketchKVCacheD512 requires k_total >= 512 for D=512 recall; got {k_total}")
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = HEAD_DIM_512
        self.chunk_step = int(chunk_step)
        self.n_sinks = int(n_sinks)
        self.n_local = int(n_local)
        self.k_total = int(k_total)
        self.axis_mode = axis_mode
        self.q_bits = int(q_bits)
        self.r_base_np = make_orthogonal_projection_d512(self.n_kv_heads, N_BITS_496, seed=seed)

        self.offset: int = 0
        self.capacity: int = 0
        self._keys_u32: mx.array | None = None
        self._staging_k: list[mx.array] = []
        self._n_staged: int = 0

        self.calibrated: bool = False
        self.mus_np: np.ndarray | None = None
        self.e0s_np: np.ndarray | None = None
        self.r_eff_np: np.ndarray | None = None
        self.s_heads_np: np.ndarray | None = None
        self.mus_mx: mx.array | None = None
        self.e0s_mx: mx.array | None = None
        self.s_heads_mx: mx.array | None = None
        self.r_eff_f16_mx: mx.array | None = None

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self._keys_u32 is not None:
            return
        new_cap = ((needed + self.chunk_step - 1) // self.chunk_step) * self.chunk_step
        new_buf = mx.zeros((self.n_kv_heads, new_cap, 16), dtype=mx.uint32)
        if self._keys_u32 is not None and self.offset > 0:
            new_buf[:, : self.offset, :] = self._keys_u32[:, : self.offset, :]
        self._keys_u32 = new_buf
        self.capacity = new_cap

    def _set_calibration(self, cal: dict[str, np.ndarray]) -> None:
        self.mus_np = cal["mus"].astype(np.float32, copy=True)
        self.e0s_np = cal["e0s"].astype(np.float32, copy=True)
        self.r_eff_np = cal["r_eff"].astype(np.float32, copy=True)
        self.s_heads_np = cal["s_heads"].astype(np.float32, copy=True)
        self.mus_mx = mx.array(self.mus_np, dtype=mx.float32)
        self.e0s_mx = mx.array(self.e0s_np, dtype=mx.float32)
        self.s_heads_mx = mx.array(self.s_heads_np, dtype=mx.float32)
        self.r_eff_f16_mx = mx.array(self.r_eff_np, dtype=mx.float16)
        self.calibrated = True

    def _flush_staging(self) -> None:
        if not self._staging_k:
            return
        k_all = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=1)
        mx.eval(k_all)  # guard: allow-eval (one-time causal prefill calibration)
        k_np = np.asarray(k_all.astype(mx.float32))
        cal = calibrate_causal_defl496(k_np, r_base=self.r_base_np, axis_mode=self.axis_mode)
        self._set_calibration(cal)
        t_len = int(k_all.shape[1])
        self._ensure_capacity(t_len)
        assert self._keys_u32 is not None and self.mus_mx is not None and self.e0s_mx is not None
        assert self.s_heads_mx is not None and self.r_eff_f16_mx is not None
        if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
            packed = encode_keys_defl496_64b_gpu(
                k_all, self.mus_mx, self.e0s_mx, self.s_heads_mx, self.r_eff_f16_mx
            )
        else:
            packed = mx.array(
                encode_keys_defl496_64b_np(k_np, self.mus_np, self.e0s_np, self.r_eff_np, self.s_heads_np),
                dtype=mx.uint32,
            )
        self._keys_u32[:, :t_len, :] = packed
        self._staging_k.clear()
        self._n_staged = 0

    def append_mx(self, k_post_h_t_512: mx.array) -> None:
        """Append post-RoPE keys `[H_kv, T, 512]` (deferring causal calibration until first shortlist or prefill flush)."""
        t_len = int(k_post_h_t_512.shape[1])
        if t_len == 0:
            return
        if not self.calibrated:
            self._staging_k.append(k_post_h_t_512)
            self._n_staged += t_len
            self.offset += t_len
            return
        start = self.offset
        end = start + t_len
        self._ensure_capacity(end)
        assert self._keys_u32 is not None and self.mus_mx is not None and self.e0s_mx is not None
        assert self.s_heads_mx is not None and self.r_eff_f16_mx is not None
        if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
            packed = encode_keys_defl496_64b_gpu(
                k_post_h_t_512, self.mus_mx, self.e0s_mx, self.s_heads_mx, self.r_eff_f16_mx
            )
        else:
            mx.eval(k_post_h_t_512)  # guard: allow-eval (CPU fallback path)
            k_np = np.asarray(k_post_h_t_512.astype(mx.float32))
            packed = mx.array(
                encode_keys_defl496_64b_np(k_np, self.mus_np, self.e0s_np, self.r_eff_np, self.s_heads_np),
                dtype=mx.uint32,
            )
        self._keys_u32[:, start:end, :] = packed
        self.offset = end

    def rewind_to(self, new_offset: int) -> None:
        if new_offset < 0 or new_offset > self.offset:
            raise ValueError(f"Invalid rewind_to({new_offset}) for offset={self.offset}")
        target = int(new_offset)
        if not self.calibrated:
            if target == 0:
                self._staging_k.clear()
            elif target < self._n_staged:
                all_k = self._staging_k[0] if len(self._staging_k) == 1 else mx.concatenate(self._staging_k, axis=1)
                self._staging_k = [all_k[:, :target, :]]
            self._n_staged = target
        self.offset = target

    def prefix_snapshot(self) -> dict[str, Any]:
        if not self.calibrated and self._n_staged > 0:
            self._flush_staging()
        assert self._keys_u32 is not None
        mx.eval(self._keys_u32[:, : self.offset, :])  # guard: allow-eval (prefix snapshot copy)
        return {
            "offset": self.offset,
            "keys_u32": np.array(self._keys_u32[:, : self.offset, :], copy=True),
            "mus": self.mus_np.copy() if self.mus_np is not None else None,
            "e0s": self.e0s_np.copy() if self.e0s_np is not None else None,
            "r_eff": self.r_eff_np.copy() if self.r_eff_np is not None else None,
            "s_heads": self.s_heads_np.copy() if self.s_heads_np is not None else None,
        }

    def prefix_restore(self, snap: dict[str, Any]) -> None:
        off = int(snap["offset"])
        self._staging_k.clear()
        self._n_staged = 0
        self._ensure_capacity(off)
        assert self._keys_u32 is not None
        self._keys_u32[:, :off, :] = mx.array(snap["keys_u32"], dtype=mx.uint32)
        self.offset = off
        self._set_calibration(
            {
                "mus": snap["mus"],
                "e0s": snap["e0s"],
                "r_eff": snap["r_eff"],
                "s_heads": snap["s_heads"],
            }
        )

    def shortlist(self, q_2d: mx.array, *, k_total: int | None = None) -> mx.array:
        if not self.calibrated and self._n_staged > 0:
            self._flush_staging()
        eff_k = self.k_total if k_total is None else int(k_total)
        if self.offset <= eff_k:
            return mx.broadcast_to(mx.arange(self.offset, dtype=mx.int32)[None, :], (self.n_kv_heads, self.offset))
        assert self._keys_u32 is not None and self.e0s_mx is not None
        assert self.s_heads_mx is not None and self.r_eff_f16_mx is not None
        return hist11_exact_shortlist_defl496_notrig(
            q_2d,
            self.e0s_mx,
            self.s_heads_mx,
            self.r_eff_f16_mx,
            self._keys_u32,
            seq_len=self.offset,
            k_total=eff_k,
            n_sinks=self.n_sinks,
            n_local=self.n_local,
            q_bits=self.q_bits,
        )

    def active_nbytes(self) -> int:
        if self.calibrated:
            return int(self.n_kv_heads * self.offset * 64)
        return sum(int(k.nbytes) for k in self._staging_k)
