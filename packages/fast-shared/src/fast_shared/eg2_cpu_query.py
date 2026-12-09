"""Self-contained multi-ISA C++17 JIT Q8_0 tiled CPU query encoder for EmbeddingGemma-2.

Zero MLX dependency at import or runtime (requires only ``numpy`` and a C++17 compiler).
Supports BOTH exact 24-layer ``EmbeddingGemma-2`` (136.3M active linear weights, ~153 MB Q8_0)
AND arbitrary truncated/asymmetric ``L``-layer students (``L in {2, 4, 6, 24}`` or any ``L >= 1``).

Backends (selectable via ``backend=...`` or ``FAST_SILICON_EG2_CPU_BACKEND``):
  - ``auto``: hardware-verified best SIMD tiled backend (``avx512_vnni`` > ``avx2`` > ``portable_cpp``
    on x86_64; ``neon`` > ``portable_cpp`` on ARM64).
  - ``avx512_vnni``: 512-bit ``_mm512_dpbusd_epi32`` (``vpdpbusd``) register-blocked ``4x32`` tiled
    Q8_0 x 15-bit dual-limb INT8 GEMM (zero overflow, single weight stream, lossless parity).
  - ``avx2``: non-VNNI Haswell/Zen3 register-blocked ``6x16`` tiled Q8_0 -> FP32 FMA GEMM
    (15/16 YMM regs, zero spills in the 32-step K inner loop, single weight stream).
  - ``neon``: ARMv8.2+ DotProd ``vdotq_laneq_s32`` (SDOT) register-blocked ``4x8`` tiled
    Q8_0 x 15-bit dual-limb INT8 GEMM (single weight stream, lossless parity); on macOS
    Apple Silicon, automatically promotes eligible packed batches (``M >= 256``,
    ``max_sl >= 64``, or ``B < eff_threads && M >= 128``, controllable via
    ``FAST_EMBED_EG2_AMX=auto|on|off``) to lossless Apple Accelerate AMX ``cblas_sgemm``
    with in-place on-the-fly tile dequant (``<= 8 MiB`` reusable scratch, zero weight
    duplication), blocked AMX GQA-2 / SWA-masked SDPA (for ``S > 32``, keeping ``S <= 32``
    on NEON ``sdpa_head``), and GCD ``dispatch_apply_f``.
  - ``portable_cpp``: architecture-independent multi-core C++17 register-blocked tiled Q8_0 GEMM.
  - ``unblocked_q8``: baseline control — un-tiled ``M=1`` per-token row-major Q8_0 ``vec_dot``
    streaming weights per token with the same persistent worker pool and SIMD ``vec_dot``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from fast_shared.cpu_kernels import (
    _compiler_fingerprint,
    _default_cache_dir,
    _find_cxx_compiler,
    detect_cpu_isa,
)

EG2_NUM_LAYERS: int = 24
EG2_HIDDEN_SIZE: int = 512
EG2_INTERMEDIATE_SIZE: int = 2048
EG2_NUM_Q_HEADS: int = 4
EG2_EMBED_DIM: int = 768
EG2_SLIDING_WINDOW: int = 512
EG2_RMS_NORM_EPS: float = 1e-6
EG2_FULL_LAYERS_24: frozenset[int] = frozenset({5, 11, 17, 23})

EG2_BACKEND_ENV: str = "FAST_SILICON_EG2_CPU_BACKEND"
EG2_AMX_ENV: str = "FAST_EMBED_EG2_AMX"
Eg2BackendMode = Literal[
    "auto",
    "unblocked_q8",
    "portable_cpp",
    "avx2",
    "avx512_vnni",
    "neon",
]
EG2_VALID_BACKENDS: frozenset[str] = frozenset(
    {
        "auto",
        "unblocked_q8",
        "portable_cpp",
        "avx2",
        "avx512_vnni",
        "neon",
    }
)
EG2_X86_TIERS: tuple[str, ...] = ("portable_cpp", "avx2", "avx512_vnni")

_LIB_CACHE: dict[tuple[str, str, str], ctypes.CDLL] = {}
_LIB_LOCK = threading.Lock()


@dataclass(frozen=True)
class Eg2LayerConfig:
    """Per-layer attention and RoPE geometry for EmbeddingGemma-2 or asymmetric students."""

    is_swa: bool
    head_dim: int
    n_kv_heads: int
    rope_theta: float
    sliding_window: int


@dataclass(frozen=True)
class Eg2ModelConfig:
    """Full model architecture metadata (exact 24-layer EG2 or arbitrary L-layer student)."""

    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    embed_dim: int
    rms_norm_eps: float
    layers: tuple[Eg2LayerConfig, ...]


def make_eg2_config(
    num_layers: int = EG2_NUM_LAYERS,
    *,
    hidden_size: int = EG2_HIDDEN_SIZE,
    intermediate_size: int = EG2_INTERMEDIATE_SIZE,
    num_q_heads: int = EG2_NUM_Q_HEADS,
    embed_dim: int = EG2_EMBED_DIM,
    rms_norm_eps: float = EG2_RMS_NORM_EPS,
    full_layers: Sequence[int] | frozenset[int] | set[int] | None = None,
    swa_head_dim: int = 256,
    full_head_dim: int = 512,
    swa_kv_heads: int = 2,
    full_kv_heads: int = 1,
    sliding_window: int = EG2_SLIDING_WINDOW,
    swa_rope_theta: float = 10000.0,
    full_rope_theta: float = 1000000.0,
) -> Eg2ModelConfig:
    """Construct an ``Eg2ModelConfig`` for exact 24-layer EG2 or an ``L``-layer student."""
    L = int(num_layers)
    if L <= 0:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if hidden_size <= 0 or (hidden_size % 32) != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 32, got {hidden_size}")
    if intermediate_size <= 0 or (intermediate_size % 32) != 0:
        raise ValueError(f"intermediate_size must be a positive multiple of 32, got {intermediate_size}")
    if num_q_heads <= 0:
        raise ValueError(f"num_q_heads must be >= 1, got {num_q_heads}")
    if full_layers is None:
        eff_full = EG2_FULL_LAYERS_24 if L == EG2_NUM_LAYERS else frozenset({L - 1})
    else:
        eff_full = frozenset(int(i) for i in full_layers)
    layer_cfgs: list[Eg2LayerConfig] = []
    for li in range(L):
        is_swa = li not in eff_full
        hd = int(swa_head_dim if is_swa else full_head_dim)
        n_kv = int(swa_kv_heads if is_swa else full_kv_heads)
        if hd <= 0 or (hd % 32) != 0:
            raise ValueError(f"head_dim must be a positive multiple of 32, got {hd}")
        if n_kv <= 0 or (num_q_heads % n_kv) != 0:
            raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by n_kv_heads ({n_kv})")
        layer_cfgs.append(
            Eg2LayerConfig(
                is_swa=is_swa,
                head_dim=hd,
                n_kv_heads=n_kv,
                rope_theta=float(swa_rope_theta if is_swa else full_rope_theta),
                sliding_window=int(sliding_window if is_swa else 0),
            )
        )
    return Eg2ModelConfig(
        num_layers=L,
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_q_heads=int(num_q_heads),
        embed_dim=int(embed_dim),
        rms_norm_eps=float(rms_norm_eps),
        layers=tuple(layer_cfgs),
    )


def resolve_eg2_backend(
    backend: Eg2BackendMode = "auto",
    *,
    isa_info: Mapping[str, Any] | None = None,
) -> str:
    """Resolve effective EmbeddingGemma-2 CPU backend with hardware XCR0/CPUID safety guards."""
    req = str(backend).strip().lower()
    if req not in EG2_VALID_BACKENDS:
        raise ValueError(f"backend must be one of {sorted(EG2_VALID_BACKENDS)}, got {backend!r}")

    if req == "auto":
        env_req = os.environ.get(EG2_BACKEND_ENV, "").strip().lower()
        if env_req:
            if env_req not in EG2_VALID_BACKENDS:
                raise ValueError(
                    f"{EG2_BACKEND_ENV} must be one of {sorted(EG2_VALID_BACKENDS)}, got {env_req!r}"
                )
            req = env_req

    if req in ("unblocked_q8", "portable_cpp"):
        return req

    isa = dict(isa_info) if isa_info is not None else detect_cpu_isa()
    mach = str(isa.get("machine") or platform.machine()).lower()
    is_arm64 = mach in ("arm64", "aarch64")
    is_x86_64 = mach in ("x86_64", "amd64")

    if is_arm64:
        has_dot = bool(isa.get("arm_dotprod", False))
        if req in ("auto", "neon"):
            return "neon" if has_dot else "portable_cpp"
        return "neon" if has_dot else "portable_cpp"

    if is_x86_64:
        xcr0_avx = bool(isa.get("x86_xcr0_avx", False))
        xcr0_avx512 = bool(isa.get("x86_xcr0_avx512", False))
        has_fma = bool(isa.get("x86_fma", False)) and xcr0_avx
        has_avx2 = bool(isa.get("x86_avx2", False)) and xcr0_avx and has_fma
        has_avx512_vnni = bool(isa.get("x86_avx512_vnni", False)) and xcr0_avx512 and has_fma
        best = "avx512_vnni" if has_avx512_vnni else ("avx2" if has_avx2 else "portable_cpp")
        if req == "auto":
            return best
        if req == "avx512_vnni":
            return "avx512_vnni" if has_avx512_vnni else best
        if req == "avx2":
            return "avx2" if has_avx2 else best
        return best

    return "portable_cpp"


def eg2_compile_flags(
    tier: str,
    *,
    system: str | None = None,
    arch: str | None = None,
    shared: bool = True,
) -> list[str]:
    """Return deterministic C++17 compiler flags for an EG2 CPU kernel tier."""
    eff_sys = system or platform.system()
    eff_arch = (arch or platform.machine()).lower()
    flags: list[str] = ["-O3", "-std=c++17", "-Wall", "-Wextra"]
    if shared:
        if eff_sys == "Darwin":
            flags.append("-dynamiclib")
        else:
            flags.extend(["-shared", "-fPIC"])
        if eff_sys == "Linux":
            flags.append("-pthread")
    if eff_sys == "Darwin":
        darwin_arch = (
            "arm64"
            if eff_arch in ("arm64", "aarch64")
            else ("x86_64" if eff_arch in ("x86_64", "amd64") else eff_arch)
        )
        flags.extend(["-arch", darwin_arch])

    if eff_arch in ("arm64", "aarch64"):
        if tier == "neon":
            if eff_sys == "Darwin":
                flags.extend(["-march=armv8.4-a+dotprod+fp16", "-DEG2_ENABLE_NEON=1"])
            else:
                flags.extend(["-march=armv8.2-a+dotprod", "-DEG2_ENABLE_NEON=1"])
        else:
            flags.append("-DEG2_ENABLE_NEON=0")
    elif eff_arch in ("x86_64", "amd64"):
        if tier == "avx512_vnni":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mavx512vnni",
                    "-mfma",
                    "-DEG2_ENABLE_AVX512_VNNI=1",
                    "-DEG2_ENABLE_AVX2=0",
                ]
            )
        elif tier == "avx2":
            flags.extend(
                [
                    "-mavx2",
                    "-mfma",
                    "-DEG2_ENABLE_AVX512_VNNI=0",
                    "-DEG2_ENABLE_AVX2=1",
                ]
            )
        else:
            flags.extend(
                [
                    "-mno-avx",
                    "-DEG2_ENABLE_AVX512_VNNI=0",
                    "-DEG2_ENABLE_AVX2=0",
                ]
            )
    else:
        flags.extend(["-DEG2_ENABLE_AVX512_VNNI=0", "-DEG2_ENABLE_AVX2=0", "-DEG2_ENABLE_NEON=0"])
    return flags


# ---------------------------------------------------------------------------
# Pure POD C++17 per-tier SIMD kernel source (ZERO STL -> ZERO weak COMDAT)
# ---------------------------------------------------------------------------

_EG2_TIER_CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define EG2_ARCH_ARM64 1
#else
#define EG2_ARCH_ARM64 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define EG2_ARCH_X86_64 1
#else
#define EG2_ARCH_X86_64 0
#endif

#ifndef EG2_ENABLE_NEON
#define EG2_ENABLE_NEON 0
#endif
#ifndef EG2_ENABLE_AVX2
#define EG2_ENABLE_AVX2 0
#endif
#ifndef EG2_ENABLE_AVX512_VNNI
#define EG2_ENABLE_AVX512_VNNI 0
#endif

#ifndef EG2_TIER_PREFIX
#define EG2_TIER_PREFIX eg2_tier_
#endif

#define EG2_CAT2(a, b) a##b
#define EG2_CAT(a, b) EG2_CAT2(a, b)
#define EG2_TSYM(name) EG2_CAT(EG2_TIER_PREFIX, name)

extern "C" {
void eg2_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx);
}

namespace {

static inline int clamp_i32(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float fast_expf_tier(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.4286067653301870e-6f;
    const float kf = std::floor(x * inv_ln2 + 0.5f);
    const int k = static_cast<int>(kf);
    const float r = (x - kf * ln2_hi) - kf * ln2_lo;
    const float r2 = r * r;
    const float p = 1.0f + r + r2 * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f)));
    const uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float sc = 0.0f;
    std::memcpy(&sc, &bits, sizeof(sc));
    return p * sc;
}

static inline float gelu_tanh_scalar(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    if (inner >= 9.0f) return x;
    if (inner <= -9.0f) return 0.0f;
    return x / (1.0f + fast_expf_tier(-2.0f * inner));
}

#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
static inline float32x4_t neon_fast_expf(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.0f);
    const float32x4_t hi = vdupq_n_f32(88.0f);
    const uint32x4_t underflow = vcltq_f32(x, lo);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo  = vdupq_n_f32(1.4286067653301870e-6f);
    const float32x4_t kf = vrndmq_f32(vaddq_f32(vmulq_f32(x, inv_ln2), vdupq_n_f32(0.5f)));
    const int32x4_t k = vcvtq_s32_f32(kf);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), r, vdupq_n_f32(0.008333334f));
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), r2, p);
    const int32x4_t bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(bits));
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), res);
}

static inline float32x4_t neon_gelu_tanh(float32x4_t x) {
    const float32x4_t x2 = vmulq_f32(x, x);
    const float32x4_t inner = vmulq_f32(
        vdupq_n_f32(0.7978845608028654f),
        vfmaq_f32(x, vmulq_f32(x2, x), vdupq_n_f32(0.044715f))
    );
    const float32x4_t c9 = vdupq_n_f32(9.0f);
    const float32x4_t cn9 = vdupq_n_f32(-9.0f);
    const float32x4_t clamped = vminq_f32(vmaxq_f32(inner, cn9), c9);
    const float32x4_t e = neon_fast_expf(vmulq_f32(vdupq_n_f32(-2.0f), clamped));
    float32x4_t res = vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
    res = vbslq_f32(vcgeq_f32(inner, c9), x, res);
    res = vbslq_f32(vcleq_f32(inner, cn9), vdupq_n_f32(0.0f), res);
    return res;
}
#endif

// Quantize a single 32-element weight block to Q8_0 (int8 [-127, 127] + float scale + int16 sum).
static inline void quantize_block_q8(const float* src, int8_t* dst_q, float* out_scale, int16_t* out_sum) {
    float max_abs = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(src[j]);
        if (a > max_abs) max_abs = a;
    }
    const float sc = max_abs * (1.0f / 127.0f);
    const float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
    int sum_q = 0;
    for (int j = 0; j < 32; ++j) {
        const int qi = clamp_i32(static_cast<int>(std::lrintf(src[j] * inv)), -127, 127);
        dst_q[j] = static_cast<int8_t>(qi);
        sum_q += qi;
    }
    *out_scale = sc;
    if (out_sum) *out_sum = static_cast<int16_t>(sum_q);
}

static inline void pack_rowmajor_q8_impl(
    const float* w_f32, int N, int K, int8_t* qs, float* scales
) {
    const int KB = K >> 5;
    for (int n = 0; n < N; ++n) {
        const float* wr = w_f32 + static_cast<size_t>(n) * K;
        int8_t* qr = qs + static_cast<size_t>(n) * K;
        float* sr = scales + static_cast<size_t>(n) * KB;
        for (int kb = 0; kb < KB; ++kb) {
            quantize_block_q8(wr + (kb << 5), qr + (kb << 5), sr + kb, nullptr);
        }
    }
}

#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
// Dual-limb lossless 15-bit activation quantization (x ~ ((q_hi << 8) + q_lo) * (s_hi / 256)).
static inline void quantize_x_a15_signed_rows(
    const float* X, int m0, int m1, int K, int8_t* q_hi, int8_t* q_lo, float* x_scales
) {
    const int KB = K >> 5;
    const int32x4_t vlo = vdupq_n_s32(-32639);
    const int32x4_t vhi = vdupq_n_s32(32639);
    const int32x4_t voff = vdupq_n_s32(32896);
    const int32x4_t v128 = vdupq_n_s32(128);
    const int32x4_t vff = vdupq_n_s32(255);
    for (int m = m0; m < m1; ++m) {
        const float* xr = X + static_cast<size_t>(m) * K;
        int8_t* hr = q_hi + static_cast<size_t>(m) * K;
        int8_t* lr = q_lo + static_cast<size_t>(m) * K;
        float* sr = x_scales + static_cast<size_t>(m) * KB;
        for (int kb = 0; kb < KB; ++kb) {
            const float* xb = xr + (kb << 5);
            float32x4_t vmax0 = vdupq_n_f32(0.0f);
            float32x4_t vmax1 = vdupq_n_f32(0.0f);
            for (int j = 0; j < 32; j += 8) {
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + j)));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + j + 4)));
            }
            const float max_abs = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            const float s_hi = max_abs * (1.0f / 127.0f);
            sr[kb] = s_hi * (1.0f / 256.0f);
            const float inv = (max_abs > 0.0f) ? (32512.0f / max_abs) : 0.0f;
            const float32x4_t vinv = vdupq_n_f32(inv);
            int8_t* hb = hr + (kb << 5);
            int8_t* lb = lr + (kb << 5);
            for (int half = 0; half < 2; ++half) {
                const float* xh_p = xb + (half << 4);
                int32x4_t qf0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh_p + 0), vinv)), vlo), vhi);
                int32x4_t qf1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh_p + 4), vinv)), vlo), vhi);
                int32x4_t qf2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh_p + 8), vinv)), vlo), vhi);
                int32x4_t qf3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xh_p + 12), vinv)), vlo), vhi);
                int32x4_t u0 = vaddq_s32(qf0, voff);
                int32x4_t u1 = vaddq_s32(qf1, voff);
                int32x4_t u2 = vaddq_s32(qf2, voff);
                int32x4_t u3 = vaddq_s32(qf3, voff);
                int16x8_t h01 = vcombine_s16(
                    vqmovn_s32(vsubq_s32(vshrq_n_s32(u0, 8), v128)),
                    vqmovn_s32(vsubq_s32(vshrq_n_s32(u1, 8), v128))
                );
                int16x8_t h23 = vcombine_s16(
                    vqmovn_s32(vsubq_s32(vshrq_n_s32(u2, 8), v128)),
                    vqmovn_s32(vsubq_s32(vshrq_n_s32(u3, 8), v128))
                );
                vst1q_s8(hb + (half << 4), vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23)));
                int16x8_t l01 = vcombine_s16(
                    vqmovn_s32(vsubq_s32(vandq_s32(u0, vff), v128)),
                    vqmovn_s32(vsubq_s32(vandq_s32(u1, vff), v128))
                );
                int16x8_t l23 = vcombine_s16(
                    vqmovn_s32(vsubq_s32(vandq_s32(u2, vff), v128)),
                    vqmovn_s32(vsubq_s32(vandq_s32(u3, vff), v128))
                );
                vst1q_s8(lb + (half << 4), vcombine_s8(vqmovn_s16(l01), vqmovn_s16(l23)));
            }
        }
    }
}

struct QuantNeonCtx {
    const float* X;
    int8_t* q_hi;
    int8_t* q_lo;
    float* x_scales;
    int M;
    int K;
    int n_tasks;
};

static void quant_neon_worker(void* raw, int tid) {
    const auto* c = static_cast<const QuantNeonCtx*>(raw);
    const int chunk = (c->M + c->n_tasks - 1) / c->n_tasks;
    const int m0 = tid * chunk;
    int m1 = m0 + chunk;
    if (m1 > c->M) m1 = c->M;
    if (m0 < m1) quantize_x_a15_signed_rows(c->X, m0, m1, c->K, c->q_hi, c->q_lo, c->x_scales);
}

static inline void quantize_x_a15_signed(
    const float* X, int M, int K, int8_t* q_hi, int8_t* q_lo, float* x_scales, int n_threads
) {
    if (n_threads > 1 && M >= 8) {
        const int nt = (n_threads < M) ? n_threads : M;
        QuantNeonCtx qctx{X, q_hi, q_lo, x_scales, M, K, nt};
        eg2_dispatch_parallel_for(nt, quant_neon_worker, &qctx);
    } else {
        quantize_x_a15_signed_rows(X, 0, M, K, q_hi, q_lo, x_scales);
    }
}
#endif

#if EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
static inline void quantize_x_a15_u8_rows(
    const float* X, int m0, int m1, int K, uint8_t* u_hi, uint8_t* u_lo, float* x_scales
) {
    const int KB = K >> 5;
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i vlo = _mm512_set1_epi32(-32639);
    const __m512i vhi = _mm512_set1_epi32(32639);
    const __m512i voff = _mm512_set1_epi32(32896);
    for (int m = m0; m < m1; ++m) {
        const float* xr = X + static_cast<size_t>(m) * K;
        uint8_t* hr = u_hi + static_cast<size_t>(m) * K;
        uint8_t* lr = u_lo + static_cast<size_t>(m) * K;
        float* sr = x_scales + static_cast<size_t>(m) * KB;
        for (int kb = 0; kb < KB; ++kb) {
            const float* xb = xr + (kb << 5);
            __m512 x0 = _mm512_loadu_ps(xb);
            __m512 x1 = _mm512_loadu_ps(xb + 16);
            __m512 am = _mm512_max_ps(_mm512_and_ps(x0, vabs_mask), _mm512_and_ps(x1, vabs_mask));
            const float max_abs = _mm512_reduce_max_ps(am);
            const float s_hi = max_abs * (1.0f / 127.0f);
            sr[kb] = s_hi * (1.0f / 256.0f);
            const float inv = (max_abs > 0.0f) ? (32512.0f / max_abs) : 0.0f;
            const __m512 vinv = _mm512_set1_ps(inv);

            __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, vinv));
            q0 = _mm512_min_epi32(_mm512_max_epi32(q0, vlo), vhi);
            __m512i u0 = _mm512_add_epi32(q0, voff);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(hr + (kb << 5)), _mm512_cvtepi32_epi8(_mm512_srli_epi32(u0, 8)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(lr + (kb << 5)), _mm512_cvtepi32_epi8(u0));

            __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, vinv));
            q1 = _mm512_min_epi32(_mm512_max_epi32(q1, vlo), vhi);
            __m512i u1 = _mm512_add_epi32(q1, voff);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(hr + (kb << 5) + 16), _mm512_cvtepi32_epi8(_mm512_srli_epi32(u1, 8)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(lr + (kb << 5) + 16), _mm512_cvtepi32_epi8(u1));
        }
    }
}

struct QuantAvx512Ctx {
    const float* X;
    uint8_t* u_hi;
    uint8_t* u_lo;
    float* x_scales;
    int M;
    int K;
    int n_tasks;
};

static void quant_avx512_worker(void* raw, int tid) {
    const auto* c = static_cast<const QuantAvx512Ctx*>(raw);
    const int chunk = (c->M + c->n_tasks - 1) / c->n_tasks;
    const int m0 = tid * chunk;
    int m1 = m0 + chunk;
    if (m1 > c->M) m1 = c->M;
    if (m0 < m1) quantize_x_a15_u8_rows(c->X, m0, m1, c->K, c->u_hi, c->u_lo, c->x_scales);
}

static inline void quantize_x_a15_u8(
    const float* X, int M, int K, uint8_t* u_hi, uint8_t* u_lo, float* x_scales, int n_threads
) {
    if (n_threads > 1 && M >= 8) {
        const int nt = (n_threads < M) ? n_threads : M;
        QuantAvx512Ctx qctx{X, u_hi, u_lo, x_scales, M, K, nt};
        eg2_dispatch_parallel_for(nt, quant_avx512_worker, &qctx);
    } else {
        quantize_x_a15_u8_rows(X, 0, M, K, u_hi, u_lo, x_scales);
    }
}
#endif

// ---------------------------------------------------------------------------
// 1. Unblocked M=1 row-major Q8_0 vec_dot GEMM (baseline control for this ISA)
// ---------------------------------------------------------------------------
struct UnblockedCtx {
    const float* X;
    const int8_t* xh;
    const int8_t* xl;
    const float* xsc;
    const int8_t* qs;
    const float* scales;
    float* Y;
    int M;
    int N;
    int K;
    int n_threads;
};

static inline float unblocked_vec_dot_f32_q8(
    const float* x_row,
    const int8_t* xh_row,
    const int8_t* xl_row,
    const float* xsc_row,
    const int8_t* w_row,
    const float* s_row,
    int KB
) {
#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
    (void)x_row;
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (int kb = 0; kb < KB; ++kb) {
        const int8_t* wp = w_row + (kb << 5);
        const int8_t* hp = xh_row + (kb << 5);
        const int8_t* lp = xl_row + (kb << 5);
        int32x4_t ah = vdupq_n_s32(0);
        int32x4_t al = vdupq_n_s32(0);
        int8x16_t w0 = vld1q_s8(wp);
        int8x16_t w1 = vld1q_s8(wp + 16);
        ah = vdotq_s32(ah, w0, vld1q_s8(hp));
        ah = vdotq_s32(ah, w1, vld1q_s8(hp + 16));
        al = vdotq_s32(al, w0, vld1q_s8(lp));
        al = vdotq_s32(al, w1, vld1q_s8(lp + 16));
        int32x4_t comb = vaddq_s32(vshlq_n_s32(ah, 8), al);
        vacc = vfmaq_f32(vacc, vcvtq_f32_s32(comb), vdupq_n_f32(s_row[kb] * xsc_row[kb]));
    }
    return vaddvq_f32(vacc);
#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
    (void)xh_row; (void)xl_row; (void)xsc_row;
    __m512 vacc = _mm512_setzero_ps();
    for (int kb = 0; kb < KB; ++kb) {
        const int8_t* wp = w_row + (kb << 5);
        const float* xp = x_row + (kb << 5);
        __m512 wf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp))));
        __m512 wf1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16))));
        __m512 prod = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(xp), _mm512_mul_ps(wf1, _mm512_loadu_ps(xp + 16)));
        vacc = _mm512_fmadd_ps(prod, _mm512_set1_ps(s_row[kb]), vacc);
    }
    return _mm512_reduce_add_ps(vacc);
#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX2
    (void)xh_row; (void)xl_row; (void)xsc_row;
    __m256 vacc = _mm256_setzero_ps();
    for (int kb = 0; kb < KB; ++kb) {
        const int8_t* wp = w_row + (kb << 5);
        const float* xp = x_row + (kb << 5);
        __m256 b = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp)))),
            _mm256_loadu_ps(xp)
        );
        b = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + 8)))),
            _mm256_loadu_ps(xp + 8),
            b
        );
        b = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + 16)))),
            _mm256_loadu_ps(xp + 16),
            b
        );
        b = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + 24)))),
            _mm256_loadu_ps(xp + 24),
            b
        );
        vacc = _mm256_fmadd_ps(b, _mm256_set1_ps(s_row[kb]), vacc);
    }
    __m128 lo = _mm256_castps256_ps128(vacc);
    __m128 hi = _mm256_extractf128_ps(vacc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(s4, s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
#else
    (void)xh_row; (void)xl_row; (void)xsc_row;
    float acc = 0.0f;
    for (int kb = 0; kb < KB; ++kb) {
        const int8_t* wp = w_row + (kb << 5);
        const float* xp = x_row + (kb << 5);
        float blk = 0.0f;
        for (int j = 0; j < 32; ++j) blk += static_cast<float>(wp[j]) * xp[j];
        acc += blk * s_row[kb];
    }
    return acc;
#endif
}

static void unblocked_worker(void* raw, int tid) {
    const auto* c = static_cast<const UnblockedCtx*>(raw);
    const int n_threads = c->n_threads;
    const int N = c->N;
    const int K = c->K;
    const int KB = K >> 5;
    const int chunk = (N + n_threads - 1) / n_threads;
    const int n0 = tid * chunk;
    int n1 = n0 + chunk;
    if (n1 > N) n1 = N;
    if (n0 >= n1) return;
    // Outer loop over M=1 tokens: streams all assigned weight rows per token (non-repacked llama.cpp model).
    for (int m = 0; m < c->M; ++m) {
        const float* xr = c->X + static_cast<size_t>(m) * K;
        const int8_t* xh = c->xh ? (c->xh + static_cast<size_t>(m) * K) : nullptr;
        const int8_t* xl = c->xl ? (c->xl + static_cast<size_t>(m) * K) : nullptr;
        const float* xsc = c->xsc ? (c->xsc + static_cast<size_t>(m) * KB) : nullptr;
        float* yr = c->Y + static_cast<size_t>(m) * N;
        for (int n = n0; n < n1; ++n) {
            yr[n] = unblocked_vec_dot_f32_q8(
                xr, xh, xl, xsc,
                c->qs + static_cast<size_t>(n) * K,
                c->scales + static_cast<size_t>(n) * KB,
                KB
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Tiled Q8_0 GEMM microkernels (specialized cleanly per compile tier!)
// ---------------------------------------------------------------------------

#if EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
// Layout 2 (NR=32): qs[nt, kb, q8, sub2, 64], scales[nt, kb, 32], wsums[nt, kb, 32]
static void pack_tiled_q8_impl(
    const float* w_f32, int N, int K, int8_t* qs, float* scales, int16_t* wsums
) {
    const int KB = K >> 5;
    const int n_tiles = (N + 31) >> 5;
    std::memset(qs, 0, static_cast<size_t>(n_tiles) * KB * 1024);
    std::memset(scales, 0, static_cast<size_t>(n_tiles) * KB * 32 * sizeof(float));
    std::memset(wsums, 0, static_cast<size_t>(n_tiles) * KB * 32 * sizeof(int16_t));
    int8_t tmp_q[32];
    for (int n = 0; n < N; ++n) {
        const int nt = n >> 5;
        const int nr = n & 31;
        const int sub = nr >> 4;
        const int lane = nr & 15;
        const float* wr = w_f32 + static_cast<size_t>(n) * K;
        for (int kb = 0; kb < KB; ++kb) {
            float sc = 0.0f;
            int16_t wsum = 0;
            quantize_block_q8(wr + (kb << 5), tmp_q, &sc, &wsum);
            const size_t blk_idx = static_cast<size_t>(nt) * KB + kb;
            scales[blk_idx * 32 + nr] = sc;
            wsums[blk_idx * 32 + nr] = wsum;
            int8_t* dst = qs + blk_idx * 1024;
            for (int q = 0; q < 8; ++q) {
                int8_t* qdst = dst + (q * 2 + sub) * 64 + lane * 4;
                qdst[0] = tmp_q[q * 4 + 0];
                qdst[1] = tmp_q[q * 4 + 1];
                qdst[2] = tmp_q[q * 4 + 2];
                qdst[3] = tmp_q[q * 4 + 3];
            }
        }
    }
}

template <int MR>
static inline void avx512_vnni_gemm_tile(
    const uint8_t* u_hi,
    const uint8_t* u_lo,
    const float* x_scales,
    const int8_t* w_nt,
    const float* s_nt,
    const int16_t* sum_nt,
    float* Y,
    int N,
    int K,
    int m0,
    int n0
) {
    const int KB = K >> 5;
    const uint32_t* xh_ptrs[MR];
    const uint32_t* xl_ptrs[MR];
    const float* xsc_ptrs[MR];
    for (int m = 0; m < MR; ++m) {
        const size_t row_off = static_cast<size_t>(m0 + m) * K;
        xh_ptrs[m] = reinterpret_cast<const uint32_t*>(u_hi + row_off);
        xl_ptrs[m] = reinterpret_cast<const uint32_t*>(u_lo + row_off);
        xsc_ptrs[m] = x_scales + static_cast<size_t>(m0 + m) * KB;
    }

    __m512 tot0[MR], tot1[MR];
    for (int m = 0; m < MR; ++m) {
        tot0[m] = _mm512_setzero_ps();
        tot1[m] = _mm512_setzero_ps();
    }
    const __m512i v_bias_mul = _mm512_set1_epi32(32896); // 128 * 257

    for (int kb = 0; kb < KB; ++kb) {
        __m512i ah0[MR], ah1[MR], al0[MR], al1[MR];
        for (int m = 0; m < MR; ++m) {
            ah0[m] = _mm512_setzero_si512();
            ah1[m] = _mm512_setzero_si512();
            al0[m] = _mm512_setzero_si512();
            al1[m] = _mm512_setzero_si512();
        }
        const int8_t* wp = w_nt + static_cast<size_t>(kb) * 1024;
        const int qbase = kb << 3;
        for (int q = 0; q < 8; ++q) {
            const __m512i w0 = _mm512_loadu_si512(wp + q * 128);
            const __m512i w1 = _mm512_loadu_si512(wp + q * 128 + 64);
            for (int m = 0; m < MR; ++m) {
                const __m512i xh = _mm512_set1_epi32(static_cast<int>(xh_ptrs[m][qbase + q]));
                const __m512i xl = _mm512_set1_epi32(static_cast<int>(xl_ptrs[m][qbase + q]));
                ah0[m] = _mm512_dpbusd_epi32(ah0[m], xh, w0);
                ah1[m] = _mm512_dpbusd_epi32(ah1[m], xh, w1);
                al0[m] = _mm512_dpbusd_epi32(al0[m], xl, w0);
                al1[m] = _mm512_dpbusd_epi32(al1[m], xl, w1);
            }
        }
        const int16_t* sump = sum_nt + static_cast<size_t>(kb) * 32;
        const __m512i b0 = _mm512_mullo_epi32(
            _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sump))),
            v_bias_mul
        );
        const __m512i b1 = _mm512_mullo_epi32(
            _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sump + 16))),
            v_bias_mul
        );
        const float* sp = s_nt + static_cast<size_t>(kb) * 32;
        const __m512 ws0 = _mm512_loadu_ps(sp);
        const __m512 ws1 = _mm512_loadu_ps(sp + 16);
        for (int m = 0; m < MR; ++m) {
            const __m512i c0 = _mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(ah0[m], 8), al0[m]), b0);
            const __m512i c1 = _mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(ah1[m], 8), al1[m]), b1);
            const __m512 xs = _mm512_set1_ps(xsc_ptrs[m][kb]);
            tot0[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), _mm512_mul_ps(ws0, xs), tot0[m]);
            tot1[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), _mm512_mul_ps(ws1, xs), tot1[m]);
        }
    }

    if (n0 + 32 <= N) {
        for (int m = 0; m < MR; ++m) {
            float* yp = Y + static_cast<size_t>(m0 + m) * N + n0;
            _mm512_storeu_ps(yp, tot0[m]);
            _mm512_storeu_ps(yp + 16, tot1[m]);
        }
    } else {
        const int rem = N - n0;
        alignas(64) float tmp[32];
        for (int m = 0; m < MR; ++m) {
            _mm512_store_ps(tmp, tot0[m]);
            _mm512_store_ps(tmp + 16, tot1[m]);
            float* yp = Y + static_cast<size_t>(m0 + m) * N + n0;
            for (int r = 0; r < rem; ++r) yp[r] = tmp[r];
        }
    }
}

struct Avx512GemmCtx {
    const uint8_t* u_hi;
    const uint8_t* u_lo;
    const float* x_scales;
    const int8_t* qs;
    const float* scales;
    const int16_t* wsums;
    float* Y;
    int M;
    int N;
    int K;
    int n_tiles;
    int n_threads;
};

static void avx512_gemm_worker(void* raw, int tid) {
    const auto* c = static_cast<const Avx512GemmCtx*>(raw);
    const int KB = c->K >> 5;
    const int chunk = (c->n_tiles + c->n_threads - 1) / c->n_threads;
    const int nt0 = tid * chunk;
    int nt1 = nt0 + chunk;
    if (nt1 > c->n_tiles) nt1 = c->n_tiles;
    for (int nt = nt0; nt < nt1; ++nt) {
        const int n0 = nt << 5;
        const size_t blk_base = static_cast<size_t>(nt) * KB;
        const int8_t* w_nt = c->qs + blk_base * 1024;
        const float* s_nt = c->scales + blk_base * 32;
        const int16_t* sum_nt = c->wsums + blk_base * 32;
        int m0 = 0;
        for (; m0 + 4 <= c->M; m0 += 4) {
            avx512_vnni_gemm_tile<4>(c->u_hi, c->u_lo, c->x_scales, w_nt, s_nt, sum_nt, c->Y, c->N, c->K, m0, n0);
        }
        const int rem = c->M - m0;
        if (rem == 3) avx512_vnni_gemm_tile<3>(c->u_hi, c->u_lo, c->x_scales, w_nt, s_nt, sum_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 2) avx512_vnni_gemm_tile<2>(c->u_hi, c->u_lo, c->x_scales, w_nt, s_nt, sum_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 1) avx512_vnni_gemm_tile<1>(c->u_hi, c->u_lo, c->x_scales, w_nt, s_nt, sum_nt, c->Y, c->N, c->K, m0, n0);
    }
}

#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX2
// Layout 1 (NR=16): qs[nt, kb, k32, 16], scales[nt, kb, 16]
static void pack_tiled_q8_impl(
    const float* w_f32, int N, int K, int8_t* qs, float* scales, int16_t* wsums
) {
    (void)wsums;
    const int KB = K >> 5;
    const int n_tiles = (N + 15) >> 4;
    std::memset(qs, 0, static_cast<size_t>(n_tiles) * KB * 512);
    std::memset(scales, 0, static_cast<size_t>(n_tiles) * KB * 16 * sizeof(float));
    int8_t tmp_q[32];
    for (int n = 0; n < N; ++n) {
        const int nt = n >> 4;
        const int nr = n & 15;
        const float* wr = w_f32 + static_cast<size_t>(n) * K;
        for (int kb = 0; kb < KB; ++kb) {
            float sc = 0.0f;
            quantize_block_q8(wr + (kb << 5), tmp_q, &sc, nullptr);
            const size_t blk_idx = static_cast<size_t>(nt) * KB + kb;
            scales[blk_idx * 16 + nr] = sc;
            int8_t* dst = qs + blk_idx * 512;
            for (int j = 0; j < 32; ++j) {
                dst[j * 16 + nr] = tmp_q[j];
            }
        }
    }
}

template <int MR>
static inline void avx2_gemm_tile(
    const float* X,
    const int8_t* w_nt,
    const float* s_nt,
    float* Y,
    int N,
    int K,
    int m0,
    int n0
) {
    const int KB = K >> 5;
    const float* x_ptrs[MR];
    for (int m = 0; m < MR; ++m) x_ptrs[m] = X + static_cast<size_t>(m0 + m) * K;

    alignas(32) float tot_buf[MR][16];
    for (int kb = 0; kb < KB; ++kb) {
        __m256 b0[MR], b1[MR];
        for (int m = 0; m < MR; ++m) {
            b0[m] = _mm256_setzero_ps();
            b1[m] = _mm256_setzero_ps();
        }
        const int8_t* wp = w_nt + static_cast<size_t>(kb) * 512;
        const int k_base = kb << 5;
        for (int j = 0; j < 32; ++j) {
            const __m128i w8_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + j * 16));
            const __m128i w8_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp + j * 16 + 8));
            const __m256 wf_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_lo));
            const __m256 wf_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_hi));
            const int kk = k_base + j;
            for (int m = 0; m < MR; ++m) {
                const __m256 xv = _mm256_broadcast_ss(x_ptrs[m] + kk);
                b0[m] = _mm256_fmadd_ps(xv, wf_lo, b0[m]);
                b1[m] = _mm256_fmadd_ps(xv, wf_hi, b1[m]);
            }
        }
        const float* sp = s_nt + static_cast<size_t>(kb) * 16;
        const __m256 sc0 = _mm256_loadu_ps(sp);
        const __m256 sc1 = _mm256_loadu_ps(sp + 8);
        if (kb == 0) {
            for (int m = 0; m < MR; ++m) {
                _mm256_store_ps(tot_buf[m], _mm256_mul_ps(b0[m], sc0));
                _mm256_store_ps(tot_buf[m] + 8, _mm256_mul_ps(b1[m], sc1));
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                __m256 t0 = _mm256_load_ps(tot_buf[m]);
                __m256 t1 = _mm256_load_ps(tot_buf[m] + 8);
                t0 = _mm256_fmadd_ps(b0[m], sc0, t0);
                t1 = _mm256_fmadd_ps(b1[m], sc1, t1);
                _mm256_store_ps(tot_buf[m], t0);
                _mm256_store_ps(tot_buf[m] + 8, t1);
            }
        }
    }
    if (n0 + 16 <= N) {
        for (int m = 0; m < MR; ++m) {
            float* yp = Y + static_cast<size_t>(m0 + m) * N + n0;
            _mm256_storeu_ps(yp, _mm256_load_ps(tot_buf[m]));
            _mm256_storeu_ps(yp + 8, _mm256_load_ps(tot_buf[m] + 8));
        }
    } else {
        const int rem = N - n0;
        for (int m = 0; m < MR; ++m) {
            float* yp = Y + static_cast<size_t>(m0 + m) * N + n0;
            for (int r = 0; r < rem; ++r) yp[r] = tot_buf[m][r];
        }
    }
}

struct Avx2GemmCtx {
    const float* X;
    const int8_t* qs;
    const float* scales;
    float* Y;
    int M;
    int N;
    int K;
    int n_tiles;
    int n_threads;
};

static void avx2_gemm_worker(void* raw, int tid) {
    const auto* c = static_cast<const Avx2GemmCtx*>(raw);
    const int KB = c->K >> 5;
    const int chunk = (c->n_tiles + c->n_threads - 1) / c->n_threads;
    const int nt0 = tid * chunk;
    int nt1 = nt0 + chunk;
    if (nt1 > c->n_tiles) nt1 = c->n_tiles;
    for (int nt = nt0; nt < nt1; ++nt) {
        const int n0 = nt << 4;
        const size_t blk_base = static_cast<size_t>(nt) * KB;
        const int8_t* w_nt = c->qs + blk_base * 512;
        const float* s_nt = c->scales + blk_base * 16;
        int m0 = 0;
        for (; m0 + 6 <= c->M; m0 += 6) {
            avx2_gemm_tile<6>(c->X, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        }
        const int rem = c->M - m0;
        if (rem == 5) avx2_gemm_tile<5>(c->X, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 4) avx2_gemm_tile<4>(c->X, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 3) avx2_gemm_tile<3>(c->X, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 2) avx2_gemm_tile<2>(c->X, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 1) avx2_gemm_tile<1>(c->X, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
    }
}

#elif EG2_ARCH_ARM64 && EG2_ENABLE_NEON
// Layout 3 (NR=8): qs[nt, kb, q8, sub2, lane4, p4], scales[nt, kb, 8]
static void pack_tiled_q8_impl(
    const float* w_f32, int N, int K, int8_t* qs, float* scales, int16_t* wsums
) {
    (void)wsums;
    const int KB = K >> 5;
    const int n_tiles = (N + 7) >> 3;
    std::memset(qs, 0, static_cast<size_t>(n_tiles) * KB * 256);
    std::memset(scales, 0, static_cast<size_t>(n_tiles) * KB * 8 * sizeof(float));
    int8_t tmp_q[32];
    for (int n = 0; n < N; ++n) {
        const int nt = n >> 3;
        const int nr = n & 7;
        const int sub = nr >> 2;
        const int lane = nr & 3;
        const float* wr = w_f32 + static_cast<size_t>(n) * K;
        for (int kb = 0; kb < KB; ++kb) {
            float sc = 0.0f;
            quantize_block_q8(wr + (kb << 5), tmp_q, &sc, nullptr);
            const size_t blk_idx = static_cast<size_t>(nt) * KB + kb;
            scales[blk_idx * 8 + nr] = sc;
            int8_t* dst = qs + blk_idx * 256;
            for (int q = 0; q < 8; ++q) {
                int8_t* qdst = dst + (q * 2 + sub) * 16 + lane * 4;
                qdst[0] = tmp_q[q * 4 + 0];
                qdst[1] = tmp_q[q * 4 + 1];
                qdst[2] = tmp_q[q * 4 + 2];
                qdst[3] = tmp_q[q * 4 + 3];
            }
        }
    }
}

template <int MR>
static inline void neon_sdot_gemm_tile(
    const int8_t* q_hi,
    const int8_t* q_lo,
    const float* x_scales,
    const int8_t* w_nt,
    const float* s_nt,
    float* Y,
    int N,
    int K,
    int m0,
    int n0
) {
    const int KB = K >> 5;
    const int8_t* xh_ptrs[MR];
    const int8_t* xl_ptrs[MR];
    const float* xsc_ptrs[MR];
    for (int m = 0; m < MR; ++m) {
        const size_t row_off = static_cast<size_t>(m0 + m) * K;
        xh_ptrs[m] = q_hi + row_off;
        xl_ptrs[m] = q_lo + row_off;
        xsc_ptrs[m] = x_scales + static_cast<size_t>(m0 + m) * KB;
    }

    alignas(64) float tot_buf[MR][8];
    for (int kb = 0; kb < KB; ++kb) {
        int32x4_t ah0[MR], ah1[MR], al0[MR], al1[MR];
        for (int m = 0; m < MR; ++m) {
            ah0[m] = vdupq_n_s32(0);
            ah1[m] = vdupq_n_s32(0);
            al0[m] = vdupq_n_s32(0);
            al1[m] = vdupq_n_s32(0);
        }
        const int8_t* wp = w_nt + static_cast<size_t>(kb) * 256;
        for (int half = 0; half < 2; ++half) {
            int8x16_t xh[MR], xl[MR];
            const size_t x_off = static_cast<size_t>(kb) * 32 + static_cast<size_t>(half) * 16;
            for (int m = 0; m < MR; ++m) {
                xh[m] = vld1q_s8(xh_ptrs[m] + x_off);
                xl[m] = vld1q_s8(xl_ptrs[m] + x_off);
            }
            const int8_t* wph = wp + static_cast<size_t>(half) * 128;
            #define EG2_NEON_QSTEP(QL) do { \
                const int8x16_t w0 = vld1q_s8(wph + (QL) * 32); \
                const int8x16_t w1 = vld1q_s8(wph + (QL) * 32 + 16); \
                for (int m = 0; m < MR; ++m) { \
                    ah0[m] = vdotq_laneq_s32(ah0[m], w0, xh[m], (QL)); \
                    ah1[m] = vdotq_laneq_s32(ah1[m], w1, xh[m], (QL)); \
                    al0[m] = vdotq_laneq_s32(al0[m], w0, xl[m], (QL)); \
                    al1[m] = vdotq_laneq_s32(al1[m], w1, xl[m], (QL)); \
                } \
            } while (0)
            EG2_NEON_QSTEP(0);
            EG2_NEON_QSTEP(1);
            EG2_NEON_QSTEP(2);
            EG2_NEON_QSTEP(3);
            #undef EG2_NEON_QSTEP
        }
        const float* sp = s_nt + static_cast<size_t>(kb) * 8;
        const float32x4_t ws0 = vld1q_f32(sp);
        const float32x4_t ws1 = vld1q_f32(sp + 4);
        if (kb == 0) {
            for (int m = 0; m < MR; ++m) {
                const int32x4_t c0 = vaddq_s32(vshlq_n_s32(ah0[m], 8), al0[m]);
                const int32x4_t c1 = vaddq_s32(vshlq_n_s32(ah1[m], 8), al1[m]);
                const float32x4_t xs = vdupq_n_f32(xsc_ptrs[m][kb]);
                vst1q_f32(tot_buf[m], vmulq_f32(vcvtq_f32_s32(c0), vmulq_f32(ws0, xs)));
                vst1q_f32(tot_buf[m] + 4, vmulq_f32(vcvtq_f32_s32(c1), vmulq_f32(ws1, xs)));
            }
        } else {
            for (int m = 0; m < MR; ++m) {
                const int32x4_t c0 = vaddq_s32(vshlq_n_s32(ah0[m], 8), al0[m]);
                const int32x4_t c1 = vaddq_s32(vshlq_n_s32(ah1[m], 8), al1[m]);
                const float32x4_t xs = vdupq_n_f32(xsc_ptrs[m][kb]);
                float32x4_t t0 = vld1q_f32(tot_buf[m]);
                float32x4_t t1 = vld1q_f32(tot_buf[m] + 4);
                t0 = vfmaq_f32(t0, vcvtq_f32_s32(c0), vmulq_f32(ws0, xs));
                t1 = vfmaq_f32(t1, vcvtq_f32_s32(c1), vmulq_f32(ws1, xs));
                vst1q_f32(tot_buf[m], t0);
                vst1q_f32(tot_buf[m] + 4, t1);
            }
        }
    }
    if (n0 + 8 <= N) {
        for (int m = 0; m < MR; ++m) {
            float* yp = Y + static_cast<size_t>(m0 + m) * N + n0;
            vst1q_f32(yp, vld1q_f32(tot_buf[m]));
            vst1q_f32(yp + 4, vld1q_f32(tot_buf[m] + 4));
        }
    } else {
        const int rem = N - n0;
        for (int m = 0; m < MR; ++m) {
            float* yp = Y + static_cast<size_t>(m0 + m) * N + n0;
            for (int r = 0; r < rem; ++r) yp[r] = tot_buf[m][r];
        }
    }
}

struct NeonGemmCtx {
    const int8_t* q_hi;
    const int8_t* q_lo;
    const float* x_scales;
    const int8_t* qs;
    const float* scales;
    float* Y;
    int M;
    int N;
    int K;
    int n_tiles;
    int n_threads;
};

static void neon_gemm_worker(void* raw, int tid) {
    const auto* c = static_cast<const NeonGemmCtx*>(raw);
    const int KB = c->K >> 5;
    // Align chunk boundaries to pairs of 8-col tiles (16 floats = 64B cache line) to prevent false sharing.
    const int tile_pairs = (c->n_tiles + 1) >> 1;
    const int pchunk = (tile_pairs + c->n_threads - 1) / c->n_threads;
    const int nt0 = (tid * pchunk) << 1;
    int nt1 = ((tid + 1) * pchunk) << 1;
    if (nt1 > c->n_tiles) nt1 = c->n_tiles;
    for (int nt = nt0; nt < nt1; ++nt) {
        const int n0 = nt << 3;
        const size_t blk_base = static_cast<size_t>(nt) * KB;
        const int8_t* w_nt = c->qs + blk_base * 256;
        const float* s_nt = c->scales + blk_base * 8;
        int m0 = 0;
        for (; m0 + 4 <= c->M; m0 += 4) {
            neon_sdot_gemm_tile<4>(c->q_hi, c->q_lo, c->x_scales, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        }
        const int rem = c->M - m0;
        if (rem == 3) neon_sdot_gemm_tile<3>(c->q_hi, c->q_lo, c->x_scales, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 2) neon_sdot_gemm_tile<2>(c->q_hi, c->q_lo, c->x_scales, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
        else if (rem == 1) neon_sdot_gemm_tile<1>(c->q_hi, c->q_lo, c->x_scales, w_nt, s_nt, c->Y, c->N, c->K, m0, n0);
    }
}

#else
// Layout 0 (portable_cpp): row-major Q8_0 with MR=4 register-blocked scalar tiled GEMM
static void pack_tiled_q8_impl(
    const float* w_f32, int N, int K, int8_t* qs, float* scales, int16_t* wsums
) {
    (void)wsums;
    pack_rowmajor_q8_impl(w_f32, N, K, qs, scales);
}

struct PortableGemmCtx {
    const float* X;
    const int8_t* qs;
    const float* scales;
    float* Y;
    int M;
    int N;
    int K;
    int n_threads;
};

static void portable_gemm_worker(void* raw, int tid) {
    const auto* c = static_cast<const PortableGemmCtx*>(raw);
    const int KB = c->K >> 5;
    const int chunk = (c->N + c->n_threads - 1) / c->n_threads;
    const int n0 = tid * chunk;
    int n1 = n0 + chunk;
    if (n1 > c->N) n1 = c->N;
    for (int n = n0; n < n1; ++n) {
        const int8_t* w_row = c->qs + static_cast<size_t>(n) * c->K;
        const float* s_row = c->scales + static_cast<size_t>(n) * KB;
        int m0 = 0;
        for (; m0 + 4 <= c->M; m0 += 4) {
            const float* x0 = c->X + static_cast<size_t>(m0 + 0) * c->K;
            const float* x1 = c->X + static_cast<size_t>(m0 + 1) * c->K;
            const float* x2 = c->X + static_cast<size_t>(m0 + 2) * c->K;
            const float* x3 = c->X + static_cast<size_t>(m0 + 3) * c->K;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int kb = 0; kb < KB; ++kb) {
                const int8_t* wp = w_row + (kb << 5);
                const int off = kb << 5;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float wv = static_cast<float>(wp[j]);
                    b0 += wv * x0[off + j];
                    b1 += wv * x1[off + j];
                    b2 += wv * x2[off + j];
                    b3 += wv * x3[off + j];
                }
                const float sc = s_row[kb];
                a0 += b0 * sc;
                a1 += b1 * sc;
                a2 += b2 * sc;
                a3 += b3 * sc;
            }
            c->Y[static_cast<size_t>(m0 + 0) * c->N + n] = a0;
            c->Y[static_cast<size_t>(m0 + 1) * c->N + n] = a1;
            c->Y[static_cast<size_t>(m0 + 2) * c->N + n] = a2;
            c->Y[static_cast<size_t>(m0 + 3) * c->N + n] = a3;
        }
        for (; m0 < c->M; ++m0) {
            const float* xm = c->X + static_cast<size_t>(m0) * c->K;
            float am = 0.0f;
            for (int kb = 0; kb < KB; ++kb) {
                const int8_t* wp = w_row + (kb << 5);
                const float* xp = xm + (kb << 5);
                float bm = 0.0f;
                for (int j = 0; j < 32; ++j) bm += static_cast<float>(wp[j]) * xp[j];
                am += bm * s_row[kb];
            }
            c->Y[static_cast<size_t>(m0) * c->N + n] = am;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// 3. Tier-vectorized SDPA head & GeGLU helpers (pure POD, zero STL)
// ---------------------------------------------------------------------------
static inline float tier_dot_f32(const float* a, const float* b, int D) {
#if EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    float out = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < D; ++i) out += a[i] * b[i];
    return out;
#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX2
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    __m256 sum = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    float out = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    for (; i < D; ++i) out += a[i] * b[i];
    return out;
#elif EG2_ARCH_ARM64 && EG2_ENABLE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float out = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < D; ++i) out += a[i] * b[i];
    return out;
#else
    float out = 0.0f;
    for (int i = 0; i < D; ++i) out += a[i] * b[i];
    return out;
#endif
}

static inline void tier_axpy_f32(float* dst, const float* src, float w, int D) {
#if EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
    const __m512 vw = _mm512_set1_ps(w);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_loadu_ps(src + i), vw, _mm512_loadu_ps(dst + i)));
    }
    for (; i < D; ++i) dst[i] += src[i] * w;
#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX2
    const __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vw, _mm256_loadu_ps(dst + i)));
    }
    for (; i < D; ++i) dst[i] += src[i] * w;
#elif EG2_ARCH_ARM64 && EG2_ENABLE_NEON
    const float32x4_t vw = vdupq_n_f32(w);
    int i = 0;
    for (; i + 4 <= D; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vw));
    }
    for (; i < D; ++i) dst[i] += src[i] * w;
#else
    for (int i = 0; i < D; ++i) dst[i] += src[i] * w;
#endif
}

} // namespace

extern "C" {

void EG2_TSYM(packed_sizes)(int N, int K, uint64_t* out_qs_bytes, uint64_t* out_sc_count, uint64_t* out_wsum_count) {
    const uint64_t KB = static_cast<uint64_t>(K >> 5);
#if EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
    const uint64_t nt = static_cast<uint64_t>((N + 31) >> 5);
    *out_qs_bytes = nt * KB * 1024ULL;
    *out_sc_count = nt * KB * 32ULL;
    *out_wsum_count = nt * KB * 32ULL;
#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX2
    const uint64_t nt = static_cast<uint64_t>((N + 15) >> 4);
    *out_qs_bytes = nt * KB * 512ULL;
    *out_sc_count = nt * KB * 16ULL;
    *out_wsum_count = 0ULL;
#elif EG2_ARCH_ARM64 && EG2_ENABLE_NEON
    const uint64_t nt = static_cast<uint64_t>((N + 7) >> 3);
    *out_qs_bytes = nt * KB * 256ULL;
    *out_sc_count = nt * KB * 8ULL;
    *out_wsum_count = 0ULL;
#else
    *out_qs_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    *out_sc_count = static_cast<uint64_t>(N) * KB;
    *out_wsum_count = 0ULL;
#endif
}

void EG2_TSYM(pack_q8)(
    const float* w_f32, int N, int K, int8_t* qs, float* scales, int16_t* wsums
) {
    pack_tiled_q8_impl(w_f32, N, K, qs, scales, wsums);
}

void EG2_TSYM(pack_q8_rowmajor)(
    const float* w_f32, int N, int K, int8_t* qs, float* scales
) {
    pack_rowmajor_q8_impl(w_f32, N, K, qs, scales);
}

void EG2_TSYM(q8_gemm)(
    const float* X,
    const int8_t* qs,
    const float* scales,
    const int16_t* wsums,
    float* Y,
    int M,
    int N,
    int K,
    int n_threads,
    int8_t* x_q_hi,
    int8_t* x_q_lo,
    float* x_q_scales
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (n_threads < 1) n_threads = 1;
#if EG2_ARCH_X86_64 && EG2_ENABLE_AVX512_VNNI
    auto* u_hi = reinterpret_cast<uint8_t*>(x_q_hi);
    auto* u_lo = reinterpret_cast<uint8_t*>(x_q_lo);
    quantize_x_a15_u8(X, M, K, u_hi, u_lo, x_q_scales, n_threads);
    const int n_tiles = (N + 31) >> 5;
    const int nt_eff = (n_threads < n_tiles) ? n_threads : n_tiles;
    Avx512GemmCtx ctx{u_hi, u_lo, x_q_scales, qs, scales, wsums, Y, M, N, K, n_tiles, nt_eff};
    eg2_dispatch_parallel_for(nt_eff, avx512_gemm_worker, &ctx);
#elif EG2_ARCH_X86_64 && EG2_ENABLE_AVX2
    (void)wsums; (void)x_q_hi; (void)x_q_lo; (void)x_q_scales;
    const int n_tiles = (N + 15) >> 4;
    const int nt_eff = (n_threads < n_tiles) ? n_threads : n_tiles;
    Avx2GemmCtx ctx{X, qs, scales, Y, M, N, K, n_tiles, nt_eff};
    eg2_dispatch_parallel_for(nt_eff, avx2_gemm_worker, &ctx);
#elif EG2_ARCH_ARM64 && EG2_ENABLE_NEON
    (void)wsums;
    quantize_x_a15_signed(X, M, K, x_q_hi, x_q_lo, x_q_scales, n_threads);
    const int n_tiles = (N + 7) >> 3;
    const int tile_pairs = (n_tiles + 1) >> 1;
    const int nt_eff = (n_threads < tile_pairs) ? n_threads : tile_pairs;
    NeonGemmCtx ctx{x_q_hi, x_q_lo, x_q_scales, qs, scales, Y, M, N, K, n_tiles, nt_eff};
    eg2_dispatch_parallel_for(nt_eff, neon_gemm_worker, &ctx);
#else
    (void)wsums; (void)x_q_hi; (void)x_q_lo; (void)x_q_scales;
    const int nt_eff = (n_threads < N) ? n_threads : N;
    PortableGemmCtx ctx{X, qs, scales, Y, M, N, K, nt_eff};
    eg2_dispatch_parallel_for(nt_eff, portable_gemm_worker, &ctx);
#endif
}

void EG2_TSYM(q8_gemm_unblocked)(
    const float* X,
    const int8_t* qs_rowmajor,
    const float* scales_rowmajor,
    float* Y,
    int M,
    int N,
    int K,
    int n_threads,
    int8_t* x_q_hi,
    int8_t* x_q_lo,
    float* x_q_scales
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (n_threads < 1) n_threads = 1;
    const int nt_eff = (n_threads < N) ? n_threads : N;
#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
    quantize_x_a15_signed(X, M, K, x_q_hi, x_q_lo, x_q_scales, n_threads);
    UnblockedCtx ctx{X, x_q_hi, x_q_lo, x_q_scales, qs_rowmajor, scales_rowmajor, Y, M, N, K, nt_eff};
#else
    (void)x_q_hi; (void)x_q_lo; (void)x_q_scales;
    UnblockedCtx ctx{X, nullptr, nullptr, nullptr, qs_rowmajor, scales_rowmajor, Y, M, N, K, nt_eff};
#endif
    eg2_dispatch_parallel_for(nt_eff, unblocked_worker, &ctx);
}

void EG2_TSYM(sdpa_head)(
    const float* Q_head,
    const float* K_head,
    const float* V_head,
    float* att_out_base,
    int S,
    int hd,
    int out_stride,
    int col_offset,
    int is_swa,
    int sliding_window,
    float* scores_buf
) {
    for (int i = 0; i < S; ++i) {
        int j_lo = 0;
        int j_hi = S;
        if (is_swa && sliding_window > 0) {
            if (i - sliding_window > j_lo) j_lo = i - sliding_window;
            if (i + sliding_window + 1 < j_hi) j_hi = i + sliding_window + 1;
        }
        const float* qi = Q_head + static_cast<size_t>(i) * hd;
        float max_s = -1e30f;
        for (int j = j_lo; j < j_hi; ++j) {
            const float sc = tier_dot_f32(qi, K_head + static_cast<size_t>(j) * hd, hd);
            scores_buf[j] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_p = 0.0f;
#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
        {
            const float32x4_t vmax = vdupq_n_f32(max_s);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            int j = j_lo;
            for (; j + 4 <= j_hi; j += 4) {
                const float32x4_t e = neon_fast_expf(vsubq_f32(vld1q_f32(scores_buf + j), vmax));
                vst1q_f32(scores_buf + j, e);
                vsum = vaddq_f32(vsum, e);
            }
            sum_p = vaddvq_f32(vsum);
            for (; j < j_hi; ++j) {
                const float e = fast_expf_tier(scores_buf[j] - max_s);
                scores_buf[j] = e;
                sum_p += e;
            }
        }
#else
        for (int j = j_lo; j < j_hi; ++j) {
            const float e = fast_expf_tier(scores_buf[j] - max_s);
            scores_buf[j] = e;
            sum_p += e;
        }
#endif
        const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
        float* dst = att_out_base + static_cast<size_t>(i) * out_stride + col_offset;
        std::memset(dst, 0, static_cast<size_t>(hd) * sizeof(float));
        for (int j = j_lo; j < j_hi; ++j) {
            const float w = scores_buf[j] * inv_sum;
            tier_axpy_f32(dst, V_head + static_cast<size_t>(j) * hd, w, hd);
        }
    }
}

void EG2_TSYM(geglu_rows)(
    const float* gu, float* act, int s0, int s1, int inter_size
) {
    const int two_i = inter_size * 2;
    for (int s = s0; s < s1; ++s) {
        const float* g_row = gu + static_cast<size_t>(s) * two_i;
        const float* u_row = g_row + inter_size;
        float* a_row = act + static_cast<size_t>(s) * inter_size;
#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
        int j = 0;
        for (; j + 8 <= inter_size; j += 8) {
            const float32x4_t g0 = neon_gelu_tanh(vld1q_f32(g_row + j));
            const float32x4_t g1 = neon_gelu_tanh(vld1q_f32(g_row + j + 4));
            vst1q_f32(a_row + j, vmulq_f32(g0, vld1q_f32(u_row + j)));
            vst1q_f32(a_row + j + 4, vmulq_f32(g1, vld1q_f32(u_row + j + 4)));
        }
        for (; j + 4 <= inter_size; j += 4) {
            vst1q_f32(a_row + j, vmulq_f32(neon_gelu_tanh(vld1q_f32(g_row + j)), vld1q_f32(u_row + j)));
        }
        for (; j < inter_size; ++j) {
            a_row[j] = gelu_tanh_scalar(g_row[j]) * u_row[j];
        }
#else
        for (int j = 0; j < inter_size; ++j) {
            a_row[j] = gelu_tanh_scalar(g_row[j]) * u_row[j];
        }
#endif
    }
}

void EG2_TSYM(ple_gate_rows)(
    const float* pg, const float* pl, float* pm, int s0, int s1, int hidden_size
) {
    for (int s = s0; s < s1; ++s) {
        const size_t off = static_cast<size_t>(s) * hidden_size;
        const float* g_row = pg + off;
        const float* p_row = pl + off;
        float* o_row = pm + off;
#if EG2_ARCH_ARM64 && EG2_ENABLE_NEON
        int j = 0;
        for (; j + 8 <= hidden_size; j += 8) {
            const float32x4_t g0 = neon_gelu_tanh(vld1q_f32(g_row + j));
            const float32x4_t g1 = neon_gelu_tanh(vld1q_f32(g_row + j + 4));
            vst1q_f32(o_row + j, vmulq_f32(g0, vld1q_f32(p_row + j)));
            vst1q_f32(o_row + j + 4, vmulq_f32(g1, vld1q_f32(p_row + j + 4)));
        }
        for (; j + 4 <= hidden_size; j += 4) {
            vst1q_f32(o_row + j, vmulq_f32(neon_gelu_tanh(vld1q_f32(g_row + j)), vld1q_f32(p_row + j)));
        }
        for (; j < hidden_size; ++j) {
            o_row[j] = gelu_tanh_scalar(g_row[j]) * p_row[j];
        }
#else
        for (int j = 0; j < hidden_size; ++j) {
            o_row[j] = gelu_tanh_scalar(g_row[j]) * p_row[j];
        }
#endif
    }
}

} // extern "C"
"""


# ---------------------------------------------------------------------------
# Baseline engine + CPUID/xgetbv dispatcher + persistent spin-then-park pool
# ---------------------------------------------------------------------------

_EG2_ENGINE_CPP_SOURCE = r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(EG2_HAS_NEON_TIER) && EG2_HAS_NEON_TIER
#include <arm_neon.h>
#define EG2_ENGINE_NEON 1
#else
#define EG2_ENGINE_NEON 0
#endif

#if defined(__APPLE__) && EG2_ENGINE_NEON && (!defined(EG2_DISABLE_ACCELERATE) || !EG2_DISABLE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#define EG2_USE_ACCELERATE_AMX 1
#else
#define EG2_USE_ACCELERATE_AMX 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define EG2_PUBLIC __attribute__((visibility("default")))
#else
#define EG2_PUBLIC
#endif

// Tier function pointer table
using Eg2PackedSizesFn = void (*)(int, int, uint64_t*, uint64_t*, uint64_t*);
using Eg2PackQ8Fn = void (*)(const float*, int, int, int8_t*, float*, int16_t*);
using Eg2PackQ8RowMajorFn = void (*)(const float*, int, int, int8_t*, float*);
using Eg2Q8GemmFn = void (*)(const float*, const int8_t*, const float*, const int16_t*, float*, int, int, int, int, int8_t*, int8_t*, float*);
using Eg2Q8GemmUnblockedFn = void (*)(const float*, const int8_t*, const float*, float*, int, int, int, int, int8_t*, int8_t*, float*);
using Eg2SdpaHeadFn = void (*)(const float*, const float*, const float*, float*, int, int, int, int, int, int, float*);
using Eg2GegluRowsFn = void (*)(const float*, float*, int, int, int);
using Eg2PleGateRowsFn = void (*)(const float*, const float*, float*, int, int, int);

struct Eg2TierVTable {
    const char* name;
    Eg2PackedSizesFn packed_sizes;
    Eg2PackQ8Fn pack_q8;
    Eg2PackQ8RowMajorFn pack_q8_rowmajor;
    Eg2Q8GemmFn q8_gemm;
    Eg2Q8GemmUnblockedFn q8_gemm_unblocked;
    Eg2SdpaHeadFn sdpa_head;
    Eg2GegluRowsFn geglu_rows;
    Eg2PleGateRowsFn ple_gate_rows;
};

#define EG2_DECLARE_TIER(P) \
extern "C" { \
void eg2_tier_##P##_packed_sizes(int, int, uint64_t*, uint64_t*, uint64_t*); \
void eg2_tier_##P##_pack_q8(const float*, int, int, int8_t*, float*, int16_t*); \
void eg2_tier_##P##_pack_q8_rowmajor(const float*, int, int, int8_t*, float*); \
void eg2_tier_##P##_q8_gemm(const float*, const int8_t*, const float*, const int16_t*, float*, int, int, int, int, int8_t*, int8_t*, float*); \
void eg2_tier_##P##_q8_gemm_unblocked(const float*, const int8_t*, const float*, float*, int, int, int, int, int8_t*, int8_t*, float*); \
void eg2_tier_##P##_sdpa_head(const float*, const float*, const float*, float*, int, int, int, int, int, int, float*); \
void eg2_tier_##P##_geglu_rows(const float*, float*, int, int, int); \
void eg2_tier_##P##_ple_gate_rows(const float*, const float*, float*, int, int, int); \
}

#define EG2_MAKE_VTABLE(NAME, P) \
    Eg2TierVTable{ \
        NAME, \
        eg2_tier_##P##_packed_sizes, \
        eg2_tier_##P##_pack_q8, \
        eg2_tier_##P##_pack_q8_rowmajor, \
        eg2_tier_##P##_q8_gemm, \
        eg2_tier_##P##_q8_gemm_unblocked, \
        eg2_tier_##P##_sdpa_head, \
        eg2_tier_##P##_geglu_rows, \
        eg2_tier_##P##_ple_gate_rows \
    }

EG2_DECLARE_TIER(portable_cpp)
#if defined(EG2_MULTI_ISA_X86) && EG2_MULTI_ISA_X86
EG2_DECLARE_TIER(avx2)
EG2_DECLARE_TIER(avx512_vnni)
#endif
#if defined(EG2_HAS_NEON_TIER) && EG2_HAS_NEON_TIER
EG2_DECLARE_TIER(neon)
#endif

namespace {

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ volatile("yield" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Cgroup CPU quota & worker thread count detection
// ---------------------------------------------------------------------------
#if defined(__linux__)
static int eg2_parse_cgroup_v2_file(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char buf[128];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    if (n == 0 || std::strncmp(buf, "max", 3) == 0) return 0;
    long long quota = 0, period = 0;
    if (std::sscanf(buf, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0) {
        long long lim = (quota + period - 1) / period;
        if (lim < 1) lim = 1;
        if (lim > 64) lim = 64;
        return static_cast<int>(lim);
    }
    return 0;
}

static int eg2_parse_cgroup_v1_files(const char* q_path, const char* p_path) {
    std::FILE* fq = std::fopen(q_path, "r");
    if (!fq) return 0;
    long long quota = -1;
    const int rq = std::fscanf(fq, "%lld", &quota);
    std::fclose(fq);
    if (rq != 1 || quota <= 0) return 0;
    std::FILE* fp = std::fopen(p_path, "r");
    if (!fp) return 0;
    long long period = 0;
    const int rp = std::fscanf(fp, "%lld", &period);
    std::fclose(fp);
    if (rp != 1 || period <= 0) return 0;
    long long lim = (quota + period - 1) / period;
    if (lim < 1) lim = 1;
    if (lim > 64) lim = 64;
    return static_cast<int>(lim);
}

static int eg2_detect_cgroup_limit() {
    int best = 0;
    auto consider = [&](int lim) {
        if (lim > 0 && (best == 0 || lim < best)) best = lim;
    };
    consider(eg2_parse_cgroup_v2_file("/sys/fs/cgroup/cpu.max"));
    std::FILE* fself = std::fopen("/proc/self/cgroup", "r");
    if (fself) {
        char line[512];
        while (std::fgets(line, sizeof(line), fself)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                char* rel = line + 3;
                while (*rel == '/') ++rel;
                size_t len = std::strlen(rel);
                while (len > 0 && (rel[len - 1] == '\n' || rel[len - 1] == '\r')) rel[--len] = '\0';
                if (len > 0 && len < 400) {
                    char path[512];
                    std::snprintf(path, sizeof(path), "/sys/fs/cgroup/%s/cpu.max", rel);
                    consider(eg2_parse_cgroup_v2_file(path));
                }
                break;
            }
        }
        std::fclose(fself);
    }
    consider(eg2_parse_cgroup_v1_files(
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    ));
    return best;
}
#else
static int eg2_detect_cgroup_limit() { return 0; }
#endif

static int eg2_detect_threads() {
    int threads = 0;
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        threads = pcores;
    }
#endif
    if (threads <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        threads = hw > 0u ? static_cast<int>(hw) : 4;
    }
    const int cg = eg2_detect_cgroup_limit();
    if (cg > 0 && cg < threads) threads = cg;
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    return threads;
}

// ---------------------------------------------------------------------------
// Hybrid spin-then-park per-worker persistent pool (race-free, sub-us barrier, 0% idle CPU)
// ---------------------------------------------------------------------------
static thread_local bool g_eg2_in_parallel = false;

struct alignas(64) Eg2WorkerSlot {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<uint64_t> done_gen{0};
    std::atomic<bool> worker_parked{false};
    std::atomic<bool> main_waiting{false};
    std::atomic<bool> stop{false};
    uint64_t host_gen = 0;
    std::thread th;
};

struct Eg2PersistentPool {
    std::mutex dispatch_mu;
    std::vector<Eg2WorkerSlot*> slots;
    void (*cur_fn)(void*, int) = nullptr;
    void* cur_ctx = nullptr;
    pid_t owner_pid = 0;

    static constexpr int kWorkerSpinIters = 12000;
    static constexpr int kMainSpinIters = 20000;

    explicit Eg2PersistentPool(int init_workers) : owner_pid(getpid()) {
        const int target = init_workers < 0 ? 0 : (init_workers > 63 ? 63 : init_workers);
        slots.reserve(static_cast<size_t>(target));
        for (int w = 0; w < target; ++w) {
            spawn_one(w);
        }
    }

    void spawn_one(int worker_id) {
        auto* sl = new Eg2WorkerSlot();
        slots.push_back(sl);
        sl->th = std::thread([this, sl, worker_id]() { worker_loop(sl, worker_id); });
    }

    void ensure_workers(int needed) {
        if (needed <= static_cast<int>(slots.size())) return;
        const int target = needed > 63 ? 63 : needed;
        while (static_cast<int>(slots.size()) < target) {
            spawn_one(static_cast<int>(slots.size()));
        }
    }

    void worker_loop(Eg2WorkerSlot* sl, int worker_id) {
        uint64_t seen_gen = 0;
        while (true) {
            uint64_t g = sl->job_gen.load(std::memory_order_acquire);
            if (g == seen_gen && !sl->stop.load(std::memory_order_acquire)) {
                for (int s = 0; s < kWorkerSpinIters; ++s) {
                    cpu_relax();
                    g = sl->job_gen.load(std::memory_order_acquire);
                    if (g != seen_gen || sl->stop.load(std::memory_order_acquire)) break;
                }
            }
            if (g == seen_gen && !sl->stop.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(sl->mu);
                sl->worker_parked.store(true, std::memory_order_seq_cst);
                sl->cv_work.wait(lk, [&]() {
                    return sl->stop.load(std::memory_order_seq_cst) ||
                           sl->job_gen.load(std::memory_order_seq_cst) != seen_gen;
                });
                sl->worker_parked.store(false, std::memory_order_release);
                g = sl->job_gen.load(std::memory_order_acquire);
            }
            if (sl->stop.load(std::memory_order_acquire)) return;
            seen_gen = g;
            void (*fn)(void*, int) = cur_fn;
            void* ctx = cur_ctx;
            g_eg2_in_parallel = true;
            fn(ctx, worker_id + 1);
            g_eg2_in_parallel = false;
            sl->done_gen.store(seen_gen, std::memory_order_seq_cst);
            if (sl->main_waiting.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(sl->mu);
                sl->cv_done.notify_one();
            }
        }
    }

    void run(int n_tasks, void (*fn)(void*, int), void* ctx) {
        std::lock_guard<std::mutex> call_lk(dispatch_mu);
        const int want_workers = (n_tasks - 1 > 63) ? 63 : (n_tasks - 1);
        ensure_workers(want_workers);
        const int n_active = (want_workers < static_cast<int>(slots.size()))
                                 ? want_workers
                                 : static_cast<int>(slots.size());
        if (n_active <= 0) {
            g_eg2_in_parallel = true;
            for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
            g_eg2_in_parallel = false;
            return;
        }
        cur_fn = fn;
        cur_ctx = ctx;
        for (int w = 0; w < n_active; ++w) {
            Eg2WorkerSlot* sl = slots[static_cast<size_t>(w)];
            const uint64_t next_g = ++sl->host_gen;
            sl->job_gen.store(next_g, std::memory_order_seq_cst);
            if (sl->worker_parked.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(sl->mu);
                sl->cv_work.notify_one();
            }
        }

        g_eg2_in_parallel = true;
        fn(ctx, 0);
        for (int t = n_active + 1; t < n_tasks; ++t) {
            fn(ctx, t);
        }
        g_eg2_in_parallel = false;

        for (int w = 0; w < n_active; ++w) {
            Eg2WorkerSlot* sl = slots[static_cast<size_t>(w)];
            const uint64_t want_g = sl->host_gen;
            if (sl->done_gen.load(std::memory_order_acquire) == want_g) continue;
            bool done = false;
            for (int s = 0; s < kMainSpinIters; ++s) {
                if (sl->done_gen.load(std::memory_order_acquire) == want_g) {
                    done = true;
                    break;
                }
                cpu_relax();
            }
            if (!done) {
                std::unique_lock<std::mutex> lk(sl->mu);
                sl->main_waiting.store(true, std::memory_order_seq_cst);
                sl->cv_done.wait(lk, [&]() { return sl->done_gen.load(std::memory_order_seq_cst) == want_g; });
                sl->main_waiting.store(false, std::memory_order_release);
            }
        }
    }
};

static pthread_mutex_t g_eg2_pool_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_eg2_atfork_once = PTHREAD_ONCE_INIT;
static std::atomic<Eg2PersistentPool*> g_eg2_pool{nullptr};

static void eg2_atfork_prepare() {
    pthread_mutex_lock(&g_eg2_pool_init_mu);
    Eg2PersistentPool* pool = g_eg2_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        pool->dispatch_mu.lock();
        for (Eg2WorkerSlot* sl : pool->slots) sl->mu.lock();
    }
}

static void eg2_atfork_parent() {
    Eg2PersistentPool* pool = g_eg2_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        for (size_t i = pool->slots.size(); i > 0; --i) pool->slots[i - 1]->mu.unlock();
        pool->dispatch_mu.unlock();
    }
    pthread_mutex_unlock(&g_eg2_pool_init_mu);
}

static void eg2_atfork_child() {
    g_eg2_pool.store(nullptr, std::memory_order_release);
    g_eg2_in_parallel = false;
    pthread_mutex_unlock(&g_eg2_pool_init_mu);
}

static void eg2_register_atfork() {
    pthread_atfork(eg2_atfork_prepare, eg2_atfork_parent, eg2_atfork_child);
}

static Eg2PersistentPool* eg2_get_pool(int min_workers) {
    pthread_once(&g_eg2_atfork_once, eg2_register_atfork);
    const pid_t self_pid = getpid();
    Eg2PersistentPool* pool = g_eg2_pool.load(std::memory_order_acquire);
    if (pool != nullptr && pool->owner_pid == self_pid) return pool;
    pthread_mutex_lock(&g_eg2_pool_init_mu);
    pool = g_eg2_pool.load(std::memory_order_relaxed);
    if (pool == nullptr || pool->owner_pid != self_pid) {
        const int def_w = eg2_detect_threads() - 1;
        const int init_w = (min_workers > def_w) ? min_workers : def_w;
        pool = new Eg2PersistentPool(init_w > 0 ? init_w : 1);
        g_eg2_pool.store(pool, std::memory_order_release);
    }
    pthread_mutex_unlock(&g_eg2_pool_init_mu);
    return pool;
}

// ---------------------------------------------------------------------------
// Hardware x86_64 CPUID + xgetbv(0) probe & tier resolution
// ---------------------------------------------------------------------------
// mask bits: bit 0 = portable_cpp, bit 1 = avx2 (with fma + XCR0), bit 2 = avx512_vnni (with fma + XCR0)
static uint32_t g_hw_mask = 0;
static uint32_t g_hw_xcr0 = 0;
static std::once_flag g_hw_once;

static void init_hw_isa() {
    uint32_t mask = 1u; // portable_cpp always available
    uint32_t xcr0 = 0u;
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(0, 0, a, b, c, d);
    const unsigned int max_leaf = a;
    bool osxsave = false, avx_hw = false, fma_hw = false;
    bool xcr0_avx = false, xcr0_avx512 = false;
    if (max_leaf >= 1u) {
        __cpuid_count(1, 0, a, b, c, d);
        fma_hw = (((c >> 12) & 1u) != 0u);
        osxsave = (((c >> 27) & 1u) != 0u);
        avx_hw = (((c >> 28) & 1u) != 0u);
        if (osxsave) {
            uint32_t xlo = 0, xhi = 0;
            __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
            xcr0 = xlo;
            xcr0_avx = ((xlo & 0x6u) == 0x6u);
            xcr0_avx512 = ((xlo & 0xE6u) == 0xE6u);
        }
    }
    if (max_leaf >= 7u) {
        unsigned int a7 = 0, b7 = 0, c7 = 0, d7 = 0;
        __cpuid_count(7, 0, a7, b7, c7, d7);
        const bool avx2_ok = (((b7 >> 5) & 1u) != 0u) && avx_hw && fma_hw && xcr0_avx;
        if (avx2_ok) mask |= (1u << 1);
        const bool avx512_ok =
            xcr0_avx512 && fma_hw &&
            (((b7 >> 16) & 1u) != 0u) && // avx512f
            (((b7 >> 30) & 1u) != 0u) && // avx512bw
            (((b7 >> 17) & 1u) != 0u) && // avx512dq
            (((b7 >> 31) & 1u) != 0u) && // avx512vl
            (((c7 >> 11) & 1u) != 0u);   // avx512_vnni
        if (avx512_ok) mask |= (1u << 2);
    }
#elif defined(EG2_HAS_NEON_TIER) && EG2_HAS_NEON_TIER
    mask |= (1u << 3); // neon
#endif
    g_hw_mask = mask;
    g_hw_xcr0 = xcr0;
}

static Eg2TierVTable get_vtable_portable() { return EG2_MAKE_VTABLE("portable_cpp", portable_cpp); }
#if defined(EG2_MULTI_ISA_X86) && EG2_MULTI_ISA_X86
static Eg2TierVTable get_vtable_avx2() { return EG2_MAKE_VTABLE("avx2", avx2); }
static Eg2TierVTable get_vtable_avx512_vnni() { return EG2_MAKE_VTABLE("avx512_vnni", avx512_vnni); }
#endif
#if defined(EG2_HAS_NEON_TIER) && EG2_HAS_NEON_TIER
static Eg2TierVTable get_vtable_neon() { return EG2_MAKE_VTABLE("neon", neon); }
#endif

static Eg2TierVTable best_hw_vtable() {
    std::call_once(g_hw_once, init_hw_isa);
#if defined(EG2_MULTI_ISA_X86) && EG2_MULTI_ISA_X86
    if (g_hw_mask & (1u << 2)) return get_vtable_avx512_vnni();
    if (g_hw_mask & (1u << 1)) return get_vtable_avx2();
    return get_vtable_portable();
#elif defined(EG2_HAS_NEON_TIER) && EG2_HAS_NEON_TIER
    if (g_hw_mask & (1u << 3)) return get_vtable_neon();
    return get_vtable_portable();
#else
    return get_vtable_portable();
#endif
}

static bool resolve_backend_vtable(const char* req, Eg2TierVTable* out_vt, bool* out_unblocked, const char** out_name) {
    std::call_once(g_hw_once, init_hw_isa);
    const char* eff = req;
    if (!eff || eff[0] == '\0' || std::strcmp(eff, "auto") == 0) {
        const char* env_b = std::getenv("FAST_SILICON_EG2_CPU_BACKEND");
        if (env_b && env_b[0] != '\0') eff = env_b;
    }
    *out_unblocked = false;
    if (!eff || eff[0] == '\0' || std::strcmp(eff, "auto") == 0) {
        *out_vt = best_hw_vtable();
        *out_name = out_vt->name;
        return true;
    }
    if (std::strcmp(eff, "unblocked_q8") == 0) {
        *out_vt = best_hw_vtable();
        *out_unblocked = true;
        *out_name = "unblocked_q8";
        return true;
    }
    if (std::strcmp(eff, "portable_cpp") == 0) {
        *out_vt = get_vtable_portable();
        *out_name = "portable_cpp";
        return true;
    }
#if defined(EG2_MULTI_ISA_X86) && EG2_MULTI_ISA_X86
    if (std::strcmp(eff, "avx512_vnni") == 0) {
        if ((g_hw_mask & (1u << 2)) == 0u) return false;
        *out_vt = get_vtable_avx512_vnni();
        *out_name = "avx512_vnni";
        return true;
    }
    if (std::strcmp(eff, "avx2") == 0) {
        if ((g_hw_mask & (1u << 1)) == 0u) return false;
        *out_vt = get_vtable_avx2();
        *out_name = "avx2";
        return true;
    }
#endif
#if defined(EG2_HAS_NEON_TIER) && EG2_HAS_NEON_TIER
    if (std::strcmp(eff, "neon") == 0) {
        if ((g_hw_mask & (1u << 3)) == 0u) return false;
        *out_vt = get_vtable_neon();
        *out_name = "neon";
        return true;
    }
#endif
    return false;
}

// ---------------------------------------------------------------------------
// 64-byte aligned buffer helper
// ---------------------------------------------------------------------------
template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { clear(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { clear(); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
        return *this;
    }

    void clear() {
        if (ptr) { std::free(ptr); ptr = nullptr; }
        count = 0;
    }

    void resize(size_t n) {
        if (n <= count && ptr != nullptr) return;
        clear();
        if (n == 0) return;
        size_t bytes = n * sizeof(T);
        if (bytes < 128) bytes = 128;
        void* p = nullptr;
        if (posix_memalign(&p, 128, bytes) != 0 || !p) {
            std::abort();
        }
        ptr = static_cast<T*>(p);
        count = n;
    }

    uint64_t bytes() const { return static_cast<uint64_t>(count) * sizeof(T); }
};

struct Q8Linear {
    int N = 0;
    int K = 0;
    AlignedBuf<int8_t> qs;
    AlignedBuf<float> scales;
    AlignedBuf<int16_t> wsums;

    void pack(const float* w_f32, int n, int k, const Eg2TierVTable& vt, bool unblocked) {
        N = n;
        K = k;
        if (unblocked) {
            const uint64_t KB = static_cast<uint64_t>(k >> 5);
            qs.resize(static_cast<size_t>(n) * k);
            scales.resize(static_cast<size_t>(n) * KB);
            wsums.clear();
            vt.pack_q8_rowmajor(w_f32, n, k, qs.ptr, scales.ptr);
        } else {
            uint64_t qs_b = 0, sc_c = 0, ws_c = 0;
            vt.packed_sizes(n, k, &qs_b, &sc_c, &ws_c);
            qs.resize(static_cast<size_t>(qs_b));
            scales.resize(static_cast<size_t>(sc_c));
            if (ws_c > 0) wsums.resize(static_cast<size_t>(ws_c));
            else wsums.clear();
            vt.pack_q8(w_f32, n, k, qs.ptr, scales.ptr, wsums.ptr);
        }
    }

    uint64_t weight_bytes() const {
        return qs.bytes() + scales.bytes() + wsums.bytes();
    }
};

struct RopeBuf {
    int max_len = 0;
    std::vector<float> cos_tab;
    std::vector<float> sin_tab;
};

struct RopeTable {
    int head_dim = 0;
    float theta = 0.0f;
    std::shared_ptr<const RopeBuf> buf;

    std::shared_ptr<const RopeBuf> get_for_len(int need_len) {
        if (buf && need_len <= buf->max_len) return buf;
        const int cur_len = buf ? buf->max_len : 0;
        const int new_len = std::max(need_len, std::max(256, cur_len * 2));
        auto nb = std::make_shared<RopeBuf>();
        nb->max_len = new_len;
        const int half = head_dim >> 1;
        nb->cos_tab.resize(static_cast<size_t>(new_len) * half);
        nb->sin_tab.resize(static_cast<size_t>(new_len) * half);
        std::vector<double> inv_freq(half);
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / static_cast<double>(head_dim));
        }
        for (int p = 0; p < new_len; ++p) {
            const double pd = static_cast<double>(p);
            float* cp = nb->cos_tab.data() + static_cast<size_t>(p) * half;
            float* sp = nb->sin_tab.data() + static_cast<size_t>(p) * half;
            for (int i = 0; i < half; ++i) {
                const double ang = pd * inv_freq[i];
                cp[i] = static_cast<float>(std::cos(ang));
                sp[i] = static_cast<float>(std::sin(ang));
            }
        }
        buf = nb;
        return nb;
    }
};

struct Eg2LayerWeights {
    int is_swa = 1;
    int head_dim = 256;
    int n_kv_heads = 2;
    int sliding_window = 512;
    float rope_theta = 10000.0f;
    float scalar = 1.0f;
    int rope_idx = 0;
    std::vector<float> in_ln, qn, kn, pa_ln, pff_ln, poff_ln, pple_ln;
    Q8Linear qkv, o, gu, dn, pg, pp;
    bool loaded = false;
};

struct Eg2Workspace {
    int cap_s = 0;
    AlignedBuf<float> h, xn, pl_raw, pl_layers;
    AlignedBuf<float> qkv, q_bhld, k_bhld, v_bhld, att_out, ao, h1, m_in, gu, act, dn, h2, pg, pm, pp;
    AlignedBuf<float> sdpa_scores; // [max(num_q_heads, sdpa_tasks), padded_S]
    AlignedBuf<int8_t> x_q_hi, x_q_lo;
    AlignedBuf<float> x_q_scales;
#if EG2_USE_ACCELERATE_AMX
    AlignedBuf<float> acc_dequant_f32;
#endif
    AlignedBuf<float> pooled, proj;

    void ensure(int S, int L, int H, int I, int n_q, int max_qkv, int max_hd, int max_kv, int max_k, int E) {
        if (S <= cap_s) return;
        const size_t sH = static_cast<size_t>(S) * H;
        h.resize(sH);
        xn.resize(sH);
        pl_raw.resize(static_cast<size_t>(S) * L * H);
        pl_layers.resize(static_cast<size_t>(L) * S * H);
        qkv.resize(static_cast<size_t>(S) * max_qkv);
        q_bhld.resize(static_cast<size_t>(n_q) * S * max_hd);
        k_bhld.resize(static_cast<size_t>(max_kv) * S * max_hd);
        v_bhld.resize(static_cast<size_t>(max_kv) * S * max_hd);
        att_out.resize(static_cast<size_t>(S) * n_q * max_hd);
        ao.resize(sH);
        h1.resize(sH);
        m_in.resize(sH);
        gu.resize(static_cast<size_t>(S) * 2 * I);
        act.resize(static_cast<size_t>(S) * I);
        dn.resize(sH);
        h2.resize(sH);
        pg.resize(sH);
        pm.resize(sH);
        pp.resize(sH);
        sdpa_scores.resize(static_cast<size_t>(n_q) * S);
        x_q_hi.resize(static_cast<size_t>(S) * max_k);
        x_q_lo.resize(static_cast<size_t>(S) * max_k);
        x_q_scales.resize(static_cast<size_t>(S) * (max_k >> 5));
        pooled.resize(static_cast<size_t>(H));
        proj.resize(static_cast<size_t>(E));
        cap_s = S;
    }

    uint64_t bytes() const {
        return h.bytes() + xn.bytes() + pl_raw.bytes() + pl_layers.bytes()
             + qkv.bytes() + q_bhld.bytes() + k_bhld.bytes() + v_bhld.bytes()
             + att_out.bytes() + ao.bytes() + h1.bytes() + m_in.bytes()
             + gu.bytes() + act.bytes() + dn.bytes() + h2.bytes()
             + pg.bytes() + pm.bytes() + pp.bytes() + sdpa_scores.bytes()
             + x_q_hi.bytes() + x_q_lo.bytes() + x_q_scales.bytes()
#if EG2_USE_ACCELERATE_AMX
             + acc_dequant_f32.bytes()
#endif
             + pooled.bytes() + proj.bytes();
    }
};

struct Eg2Model;

struct WsLease {
    Eg2Model* model = nullptr;
    Eg2Workspace* ws = nullptr;
    uint64_t reserved_bytes = 0;
    bool allow_retain = true;

    WsLease() = default;
    WsLease(Eg2Model* m, Eg2Workspace* w, uint64_t res, bool retain)
        : model(m), ws(w), reserved_bytes(res), allow_retain(retain) {}
    WsLease(WsLease&& o) noexcept
        : model(o.model), ws(o.ws), reserved_bytes(o.reserved_bytes), allow_retain(o.allow_retain) {
        o.model = nullptr;
        o.ws = nullptr;
        o.reserved_bytes = 0;
    }
    WsLease& operator=(WsLease&& o) noexcept {
        if (this != &o) {
            release();
            model = o.model;
            ws = o.ws;
            reserved_bytes = o.reserved_bytes;
            allow_retain = o.allow_retain;
            o.model = nullptr;
            o.ws = nullptr;
            o.reserved_bytes = 0;
        }
        return *this;
    }
    ~WsLease() { release(); }
    void release();
    WsLease(const WsLease&) = delete;
    WsLease& operator=(const WsLease&) = delete;
};

struct Eg2Model {
    static constexpr uint64_t kMaxRetainedWsBytes = 256ULL * 1024ULL * 1024ULL;
#if EG2_USE_ACCELERATE_AMX
    static constexpr size_t kAccMaxBufFloats = 2ULL * 1024ULL * 1024ULL; // 8.00 MiB (8.39 MB <= 12 MB)
    static constexpr uint64_t kAccTargetSingleWsBytes = 200ULL * 1024ULL * 1024ULL;
    static constexpr int kAmxSdpaMinS = 33;          // Keep S <= 32 on NEON sdpa_head
    static constexpr int kAmxSdpaBc = 128;           // Optimal KV tile width (M4 Pro Step 1 probe)
    static constexpr int kAmxSdpaPartABr = 64;       // Part A single-head Q tile height
    static constexpr size_t kAmxSdpaMaxSFloats = 2ULL * 64ULL * 128ULL; // 16384 floats (64 KiB)
    static constexpr size_t kAmxSdpaMaxMlFloats = 4ULL * 64ULL;         // 256 floats (1 KiB)

    static inline int amx_sdpa_gqa2_br(int hd) {
        if (hd <= 256) return 64;
        if (hd <= 512) return 32;
        return 16;
    }

    static inline size_t amx_sdpa_worker_floats(int max_hd) {
        // Per-worker tile scratch inside ws->sdpa_scores (128B cache-line padded):
        //   S_tile: [0 .. kAmxSdpaMaxSFloats)
        //   m_row:  [kAmxSdpaMaxSFloats .. kAmxSdpaMaxSFloats + 128)
        //   l_row:  [kAmxSdpaMaxSFloats + 128 .. kAmxSdpaMaxSFloats + 256)
        //   O_pair: [kAmxSdpaMaxSFloats + 256 .. total) (Part B GQA-2; <= 128 KiB for hd <= 512)
        const size_t hd_u = static_cast<size_t>(max_hd > 32 ? max_hd : 32);
        const size_t o_small = 2ULL * 64ULL * (hd_u < 256ULL ? hd_u : 256ULL);
        const size_t o_cur = 2ULL * static_cast<size_t>(amx_sdpa_gqa2_br(max_hd)) * hd_u;
        const size_t o_max = (o_small > o_cur) ? o_small : o_cur;
        const size_t total = kAmxSdpaMaxSFloats + kAmxSdpaMaxMlFloats + o_max;
        return (total + 31ULL) & ~31ULL;
    }
#endif

    int L = 0;
    int H = 0;
    int I = 0;
    int num_q_heads = 0;
    int E = 0;
    float eps = 1e-6f;
    Eg2TierVTable vt{};
    bool unblocked = false;
    bool is_neon_packed = false;
    const char* backend_name = "portable_cpp";

    Q8Linear ple_proj;
    std::vector<float> ple_norm, final_norm, emb_proj;
    bool global_loaded = false;

    std::vector<Eg2LayerWeights> layers;
    std::vector<RopeTable> rope_tables;
    std::mutex rope_mu;

    int max_qkv = 0;
    int max_hd = 0;
    int max_kv = 0;
    int max_k = 0;
    size_t acc_dequant_floats = 0;
    uint64_t ws_bytes_per_tok = 0;
    int max_retained_ws_s = 256;
    int max_cached_ws = 16;

    mutable std::mutex ws_mu;
    std::condition_variable ws_cv;
    std::vector<Eg2Workspace*> free_ws;
    uint64_t active_ws_bytes = 0;
    uint64_t cached_ws_bytes_sum = 0;
    uint64_t peak_ws_bytes = 0;

    ~Eg2Model() {
        for (Eg2Workspace* ws : free_ws) delete ws;
        free_ws.clear();
        cached_ws_bytes_sum = 0;
    }

    bool layers_loaded() const {
        for (const auto& ld : layers) {
            if (!ld.loaded) return false;
        }
        return true;
    }

    void snapshot_ropes(int need_len, std::vector<std::shared_ptr<const RopeBuf>>& out) {
        std::lock_guard<std::mutex> lk(rope_mu);
        out.resize(rope_tables.size());
        for (size_t ri = 0; ri < rope_tables.size(); ++ri) {
            out[ri] = rope_tables[ri].get_for_len(need_len);
        }
    }

    struct WsGroupBytes {
        uint64_t tok = 0;
        uint64_t acc = 0;
        uint64_t sdpa = 0;
        uint64_t pooled = 0;
        uint64_t proj = 0;

        uint64_t total() const { return tok + acc + sdpa + pooled + proj; }
    };

    WsGroupBytes want_ws_groups(int cap_s, bool for_acc, int eff_threads) const {
        const uint64_t s = static_cast<uint64_t>(cap_s > 0 ? cap_s : 1);
        const int nt = (eff_threads > 0) ? eff_threads : 1;
        const uint64_t sdpa_base_per_s = static_cast<uint64_t>(num_q_heads) * sizeof(float);
        const uint64_t tok_per_s = (ws_bytes_per_tok > sdpa_base_per_s)
            ? (ws_bytes_per_tok - sdpa_base_per_s)
            : 0ULL;
        const uint64_t sdpa_rows = for_acc
            ? static_cast<uint64_t>((nt > num_q_heads) ? nt : num_q_heads)
            : static_cast<uint64_t>(num_q_heads);
        // Pad per-thread SDPA scratch stride to 32 floats (128B Apple Silicon cache line).
        uint64_t sdpa_stride = for_acc ? ((s + 31ULL) & ~31ULL) : s;
#if EG2_USE_ACCELERATE_AMX
        if (for_acc && cap_s >= kAmxSdpaMinS) {
            const uint64_t amx_stride = static_cast<uint64_t>(amx_sdpa_worker_floats(max_hd));
            if (amx_stride > sdpa_stride) sdpa_stride = amx_stride;
        }
#endif
        const uint64_t pool_rows = for_acc ? static_cast<uint64_t>(nt) : 1ULL;
        WsGroupBytes g;
        g.tok = tok_per_s * s;
        g.acc = for_acc ? (static_cast<uint64_t>(acc_dequant_floats) * sizeof(float)) : 0ULL;
        g.sdpa = sdpa_rows * sdpa_stride * sizeof(float);
        g.pooled = pool_rows * static_cast<uint64_t>(H) * sizeof(float);
        g.proj = pool_rows * static_cast<uint64_t>(E) * sizeof(float);
        return g;
    }

    static uint64_t post_resize_ws_bytes(const Eg2Workspace* cur, const WsGroupBytes& want) {
#if EG2_USE_ACCELERATE_AMX
        const uint64_t cur_acc = cur->acc_dequant_f32.bytes();
#else
        const uint64_t cur_acc = 0ULL;
#endif
        const uint64_t cur_sdpa = cur->sdpa_scores.bytes();
        const uint64_t cur_pooled = cur->pooled.bytes();
        const uint64_t cur_proj = cur->proj.bytes();
        const uint64_t cur_total = cur->bytes();
        const uint64_t cur_non_tok = cur_acc + cur_sdpa + cur_pooled + cur_proj;
        const uint64_t cur_tok = (cur_total > cur_non_tok) ? (cur_total - cur_non_tok) : 0ULL;
        return std::max(cur_tok, want.tok)
             + std::max(cur_acc, want.acc)
             + std::max(cur_sdpa, want.sdpa)
             + std::max(cur_pooled, want.pooled)
             + std::max(cur_proj, want.proj);
    }

    uint64_t est_ws_bytes(int cap_s, bool for_acc, int eff_threads) const {
        return want_ws_groups(cap_s, for_acc, eff_threads).total();
    }

    // Caller must hold ws_mu; evicted workspaces are pushed to to_delete and freed outside the lock.
    void evict_idle_locked(std::vector<Eg2Workspace*>& to_delete) {
        while (!free_ws.empty() && active_ws_bytes + cached_ws_bytes_sum > kMaxRetainedWsBytes) {
            size_t victim = 0;
            uint64_t v_bytes = free_ws[0]->bytes();
            for (size_t i = 1; i < free_ws.size(); ++i) {
                const uint64_t b = free_ws[i]->bytes();
                if (b > v_bytes) {
                    v_bytes = b;
                    victim = i;
                }
            }
            Eg2Workspace* d = free_ws[victim];
            free_ws[victim] = free_ws.back();
            free_ws.pop_back();
            cached_ws_bytes_sum = (cached_ws_bytes_sum > v_bytes) ? (cached_ws_bytes_sum - v_bytes) : 0ULL;
            to_delete.push_back(d);
        }
    }

    // Caller must hold ws_mu. Pops the best reusable workspace from free_ws whose exact post-resize
    // footprint (accounting for monotonic AlignedBuf retention across SeqPar <-> AccFull) fits budget.
    Eg2Workspace* pop_free_ws_locked(
        int want_s,
        bool for_acc,
        const WsGroupBytes& want,
        uint64_t* out_post_bytes,
        uint64_t* out_picked_bytes = nullptr
    ) {
        *out_post_bytes = 0ULL;
        if (out_picked_bytes) *out_picked_bytes = 0ULL;
        if (free_ws.empty()) return nullptr;
        const uint64_t want_total = want.total();
        size_t best_fit = free_ws.size();
        size_t largest = free_ws.size();
        uint64_t best_fit_post = 0ULL;
        uint64_t largest_post = 0ULL;
        for (size_t i = 0; i < free_ws.size(); ++i) {
            const Eg2Workspace* cur = free_ws[i];
            const uint64_t post_b = post_resize_ws_bytes(cur, want);
            if (post_b > kMaxRetainedWsBytes && want_total <= kMaxRetainedWsBytes) {
                continue;
            }
            if (active_ws_bytes > 0ULL && active_ws_bytes + post_b > kMaxRetainedWsBytes) {
                continue;
            }
            const int cs = cur->cap_s;
#if EG2_USE_ACCELERATE_AMX
            const bool cur_has_acc = (cur->acc_dequant_f32.count > 0);
#else
            const bool cur_has_acc = false;
#endif
            const bool cur_pref = (for_acc ? cur_has_acc : !cur_has_acc);
            if (cs >= want_s) {
                if (best_fit == free_ws.size()) {
                    best_fit = i;
                    best_fit_post = post_b;
                } else {
                    const Eg2Workspace* bf = free_ws[best_fit];
#if EG2_USE_ACCELERATE_AMX
                    const bool bf_has_acc = (bf->acc_dequant_f32.count > 0);
#else
                    const bool bf_has_acc = false;
#endif
                    const bool bf_pref = (for_acc ? bf_has_acc : !bf_has_acc);
                    if ((cur_pref && !bf_pref) || (cur_pref == bf_pref && cs < bf->cap_s)) {
                        best_fit = i;
                        best_fit_post = post_b;
                    }
                }
            }
            if (largest == free_ws.size()) {
                largest = i;
                largest_post = post_b;
            } else {
                const Eg2Workspace* lg = free_ws[largest];
#if EG2_USE_ACCELERATE_AMX
                const bool lg_has_acc = (lg->acc_dequant_f32.count > 0);
#else
                const bool lg_has_acc = false;
#endif
                const bool lg_pref = (for_acc ? lg_has_acc : !lg_has_acc);
                if ((cur_pref && !lg_pref) || (cur_pref == lg_pref && cs > lg->cap_s)) {
                    largest = i;
                    largest_post = post_b;
                }
            }
        }
        const bool use_bf = (best_fit < free_ws.size());
        const size_t pick = use_bf ? best_fit : largest;
        if (pick >= free_ws.size()) return nullptr;
        Eg2Workspace* ws = free_ws[pick];
        const uint64_t b = ws->bytes();
        free_ws[pick] = free_ws.back();
        free_ws.pop_back();
        cached_ws_bytes_sum = (cached_ws_bytes_sum > b) ? (cached_ws_bytes_sum - b) : 0ULL;
        *out_post_bytes = use_bf ? best_fit_post : largest_post;
        if (out_picked_bytes) *out_picked_bytes = b;
        return ws;
    }

    WsLease acquire_ws_lease(int want_s, bool for_acc, bool allow_retain, int eff_threads) {
        const WsGroupBytes want = want_ws_groups(want_s, for_acc, eff_threads);
        const uint64_t need_bytes = want.total();
        std::vector<Eg2Workspace*> to_delete;
        Eg2Workspace* ws = nullptr;
        uint64_t reserved = need_bytes;
        {
            std::unique_lock<std::mutex> lk(ws_mu);
            if (!g_eg2_in_parallel) {
                ws_cv.wait(lk, [&]() {
                    return active_ws_bytes == 0ULL || active_ws_bytes + need_bytes <= kMaxRetainedWsBytes;
                });
            }
            to_delete.reserve(free_ws.size());
            if (allow_retain) {
                uint64_t post_bytes = 0ULL;
                ws = pop_free_ws_locked(want_s, for_acc, want, &post_bytes);
                if (ws) reserved = post_bytes;
            }
            if (!ws) ws = new Eg2Workspace();
            active_ws_bytes += reserved;
            evict_idle_locked(to_delete);
            const uint64_t tot = active_ws_bytes + cached_ws_bytes_sum;
            if (tot > peak_ws_bytes) peak_ws_bytes = tot;
        }
        for (Eg2Workspace* d : to_delete) delete d;
        return WsLease(this, ws, reserved, allow_retain);
    }

    // Pre-acquire up to want_nt workspaces for SeqPar Phase 2 under the strict <= 256 MiB cap.
    void acquire_seqpar_leases(int want_nt, int s_head, std::vector<WsLease>& out_leases) {
        out_leases.clear();
        const WsGroupBytes want = want_ws_groups(s_head, /*for_acc=*/false, 1);
        const uint64_t ws_one = want.total();
        const bool allow_retain = (s_head <= 512);
        std::vector<Eg2Workspace*> to_delete;
        {
            std::unique_lock<std::mutex> lk(ws_mu);
            if (!g_eg2_in_parallel) {
                ws_cv.wait(lk, [&]() {
                    return active_ws_bytes == 0ULL || active_ws_bytes + ws_one <= kMaxRetainedWsBytes;
                });
            }
            const uint64_t avail = (kMaxRetainedWsBytes > active_ws_bytes)
                ? (kMaxRetainedWsBytes - active_ws_bytes)
                : 0ULL;
            int max_nt = (ws_one > 0ULL) ? static_cast<int>(avail / ws_one) : want_nt;
            if (max_nt < 1) max_nt = 1;
            const int eff_nt = (want_nt < max_nt) ? want_nt : max_nt;
            out_leases.reserve(static_cast<size_t>(eff_nt));
            to_delete.reserve(free_ws.size());
            for (int t = 0; t < eff_nt; ++t) {
                uint64_t post_bytes = 0ULL;
                uint64_t picked_bytes = 0ULL;
                Eg2Workspace* ws = allow_retain
                    ? pop_free_ws_locked(s_head, /*for_acc=*/false, want, &post_bytes, &picked_bytes)
                    : nullptr;
                const uint64_t res = ws ? post_bytes : ws_one;
                if (t > 0 && active_ws_bytes + res > kMaxRetainedWsBytes) {
                    if (ws) {
                        free_ws.push_back(ws);
                        cached_ws_bytes_sum += picked_bytes;
                    }
                    break;
                }
                if (!ws) ws = new Eg2Workspace();
                active_ws_bytes += res;
                out_leases.emplace_back(this, ws, res, allow_retain);
            }
            evict_idle_locked(to_delete);
            const uint64_t tot = active_ws_bytes + cached_ws_bytes_sum;
            if (tot > peak_ws_bytes) peak_ws_bytes = tot;
        }
        for (Eg2Workspace* d : to_delete) delete d;
    }

    void update_ws_actual(const Eg2Workspace* ws, uint64_t* reserved_bytes, bool allow_shrink = false) {
        if (!ws || !reserved_bytes) return;
        const uint64_t actual = ws->bytes();
        if (actual == *reserved_bytes) return;
        if (actual < *reserved_bytes && !allow_shrink) return;
        std::vector<Eg2Workspace*> to_delete;
        bool reduced = false;
        {
            std::lock_guard<std::mutex> lk(ws_mu);
            if (actual > *reserved_bytes) {
                to_delete.reserve(free_ws.size());
                active_ws_bytes += (actual - *reserved_bytes);
                evict_idle_locked(to_delete);
            } else {
                const uint64_t diff = *reserved_bytes - actual;
                active_ws_bytes = (active_ws_bytes > diff) ? (active_ws_bytes - diff) : 0ULL;
                reduced = true;
            }
            *reserved_bytes = actual;
            const uint64_t tot = active_ws_bytes + cached_ws_bytes_sum;
            if (tot > peak_ws_bytes) peak_ws_bytes = tot;
        }
        if (reduced) ws_cv.notify_all();
        for (Eg2Workspace* d : to_delete) delete d;
    }

    void release_ws_lease(Eg2Workspace* ws, uint64_t reserved_bytes, bool allow_retain) {
        if (!ws) return;
        const uint64_t actual_bytes = ws->bytes();
        bool should_delete = (!allow_retain || ws->cap_s <= 0 || ws->cap_s > 1024 || actual_bytes > kMaxRetainedWsBytes);
        {
            std::lock_guard<std::mutex> lk(ws_mu);
            active_ws_bytes = (active_ws_bytes > reserved_bytes) ? (active_ws_bytes - reserved_bytes) : 0ULL;
            if (!should_delete) {
                if (static_cast<int>(free_ws.size()) >= max_cached_ws) {
                    should_delete = true;
                } else {
                    bool has_med_large = false;
                    for (const Eg2Workspace* cur : free_ws) {
                        if (cur->cap_s > max_retained_ws_s) has_med_large = true;
                    }
                    if (ws->cap_s > max_retained_ws_s && has_med_large) {
                        should_delete = true;
                    } else if (active_ws_bytes + cached_ws_bytes_sum + actual_bytes > kMaxRetainedWsBytes) {
                        should_delete = true;
                    } else {
                        free_ws.push_back(ws);
                        cached_ws_bytes_sum += actual_bytes;
                    }
                }
            }
        }
        ws_cv.notify_all();
        if (should_delete) delete ws;
    }

    uint64_t cached_ws_bytes() const {
        std::lock_guard<std::mutex> lk(ws_mu);
        return cached_ws_bytes_sum;
    }

    uint64_t peak_ws_bytes_val() const {
        std::lock_guard<std::mutex> lk(ws_mu);
        return peak_ws_bytes;
    }

    void run_linear(const float* X, const Q8Linear& lin, float* Y, int M, int n_threads, Eg2Workspace* ws) const {
        if (unblocked) {
            vt.q8_gemm_unblocked(
                X, lin.qs.ptr, lin.scales.ptr, Y, M, lin.N, lin.K, n_threads,
                ws->x_q_hi.ptr, ws->x_q_lo.ptr, ws->x_q_scales.ptr
            );
        } else {
            vt.q8_gemm(
                X, lin.qs.ptr, lin.scales.ptr, lin.wsums.ptr, Y, M, lin.N, lin.K, n_threads,
                ws->x_q_hi.ptr, ws->x_q_lo.ptr, ws->x_q_scales.ptr
            );
        }
    }
};

void WsLease::release() {
    if (ws && model) {
        model->release_ws_lease(ws, reserved_bytes, allow_retain);
        ws = nullptr;
        reserved_bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// SIMD-accelerated / portable transformer ops
// ---------------------------------------------------------------------------
static inline float sum_sq_f32(const float* src, int D) {
#if EG2_ENGINE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const float32x4_t v0 = vld1q_f32(src + i);
        const float32x4_t v1 = vld1q_f32(src + i + 4);
        const float32x4_t v2 = vld1q_f32(src + i + 8);
        const float32x4_t v3 = vld1q_f32(src + i + 12);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
        s2 = vfmaq_f32(s2, v2, v2);
        s3 = vfmaq_f32(s3, v3, v3);
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= D; i += 4) {
        const float32x4_t v = vld1q_f32(src + i);
        sum = vfmaq_f32(sum, v, v);
    }
    float ss = vaddvq_f32(sum);
    for (; i < D; ++i) ss += src[i] * src[i];
    return ss;
#else
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += src[i] * src[i];
    return ss;
#endif
}

static inline float dot_f32_engine(const float* a, const float* b, int D) {
#if EG2_ENGINE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < D; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (int i = 0; i < D; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

static inline void rms_norm_row(const float* src, const float* w, float* dst, int D, float eps) {
    const float ss = sum_sq_f32(src, D);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
#if EG2_ENGINE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv);
    int i = 0;
    if (w) {
        for (; i + 8 <= D; i += 8) {
            vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vld1q_f32(src + i), vinv), vld1q_f32(w + i)));
            vst1q_f32(dst + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv), vld1q_f32(w + i + 4)));
        }
        for (; i + 4 <= D; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vld1q_f32(src + i), vinv), vld1q_f32(w + i)));
        }
        for (; i < D; ++i) dst[i] = src[i] * inv * w[i];
    } else {
        for (; i + 8 <= D; i += 8) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vinv));
            vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(src + i + 4), vinv));
        }
        for (; i + 4 <= D; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vinv));
        }
        for (; i < D; ++i) dst[i] = src[i] * inv;
    }
#else
    if (w) {
        for (int i = 0; i < D; ++i) dst[i] = src[i] * inv * w[i];
    } else {
        for (int i = 0; i < D; ++i) dst[i] = src[i] * inv;
    }
#endif
}

static inline void rms_norm_rows(const float* src, const float* w, float* dst, int S, int D, float eps) {
    for (int s = 0; s < S; ++s) {
        rms_norm_row(src + static_cast<size_t>(s) * D, w, dst + static_cast<size_t>(s) * D, D, eps);
    }
}

static inline void fused_res_rms(
    const float* h, const float* sub, const float* w_post, const float* w_next,
    float* y_res, float* y_norm, int S, int D, float eps, float scalar
) {
    const bool do_next = (y_norm != nullptr && w_next != nullptr);
    for (int s = 0; s < S; ++s) {
        const size_t off = static_cast<size_t>(s) * D;
        const float* hp = h + off;
        const float* sp = sub + off;
        float* rp = y_res + off;
        const float ss1 = sum_sq_f32(sp, D);
        const float inv1 = 1.0f / std::sqrt(ss1 / static_cast<float>(D) + eps);
#if EG2_ENGINE_NEON
        const float32x4_t vinv1 = vdupq_n_f32(inv1);
        float32x4_t ss2_0 = vdupq_n_f32(0.0f);
        float32x4_t ss2_1 = vdupq_n_f32(0.0f);
        int i = 0;
        if (scalar == 1.0f) {
            for (; i + 8 <= D; i += 8) {
                const float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(sp + i), vinv1), vld1q_f32(w_post + i));
                const float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(sp + i + 4), vinv1), vld1q_f32(w_post + i + 4));
                const float32x4_t r0 = vaddq_f32(vld1q_f32(hp + i), n0);
                const float32x4_t r1 = vaddq_f32(vld1q_f32(hp + i + 4), n1);
                vst1q_f32(rp + i, r0);
                vst1q_f32(rp + i + 4, r1);
                if (do_next) {
                    ss2_0 = vfmaq_f32(ss2_0, r0, r0);
                    ss2_1 = vfmaq_f32(ss2_1, r1, r1);
                }
            }
            for (; i + 4 <= D; i += 4) {
                const float32x4_t r0 = vaddq_f32(
                    vld1q_f32(hp + i),
                    vmulq_f32(vmulq_f32(vld1q_f32(sp + i), vinv1), vld1q_f32(w_post + i))
                );
                vst1q_f32(rp + i, r0);
                if (do_next) ss2_0 = vfmaq_f32(ss2_0, r0, r0);
            }
        } else {
            const float32x4_t vsc = vdupq_n_f32(scalar);
            for (; i + 8 <= D; i += 8) {
                const float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(sp + i), vinv1), vld1q_f32(w_post + i));
                const float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(sp + i + 4), vinv1), vld1q_f32(w_post + i + 4));
                const float32x4_t r0 = vmulq_f32(vaddq_f32(vld1q_f32(hp + i), n0), vsc);
                const float32x4_t r1 = vmulq_f32(vaddq_f32(vld1q_f32(hp + i + 4), n1), vsc);
                vst1q_f32(rp + i, r0);
                vst1q_f32(rp + i + 4, r1);
                if (do_next) {
                    ss2_0 = vfmaq_f32(ss2_0, r0, r0);
                    ss2_1 = vfmaq_f32(ss2_1, r1, r1);
                }
            }
            for (; i + 4 <= D; i += 4) {
                const float32x4_t r0 = vmulq_f32(
                    vaddq_f32(vld1q_f32(hp + i), vmulq_f32(vmulq_f32(vld1q_f32(sp + i), vinv1), vld1q_f32(w_post + i))),
                    vsc
                );
                vst1q_f32(rp + i, r0);
                if (do_next) ss2_0 = vfmaq_f32(ss2_0, r0, r0);
            }
        }
        float ss2 = do_next ? vaddvq_f32(vaddq_f32(ss2_0, ss2_1)) : 0.0f;
        for (; i < D; ++i) {
            const float rv = (scalar == 1.0f)
                ? (hp[i] + sp[i] * inv1 * w_post[i])
                : ((hp[i] + sp[i] * inv1 * w_post[i]) * scalar);
            rp[i] = rv;
            if (do_next) ss2 += rv * rv;
        }
        if (do_next) {
            const float inv2 = 1.0f / std::sqrt(ss2 / static_cast<float>(D) + eps);
            const float32x4_t vinv2 = vdupq_n_f32(inv2);
            float* np = y_norm + off;
            int j = 0;
            for (; j + 8 <= D; j += 8) {
                vst1q_f32(np + j, vmulq_f32(vmulq_f32(vld1q_f32(rp + j), vinv2), vld1q_f32(w_next + j)));
                vst1q_f32(np + j + 4, vmulq_f32(vmulq_f32(vld1q_f32(rp + j + 4), vinv2), vld1q_f32(w_next + j + 4)));
            }
            for (; j + 4 <= D; j += 4) {
                vst1q_f32(np + j, vmulq_f32(vmulq_f32(vld1q_f32(rp + j), vinv2), vld1q_f32(w_next + j)));
            }
            for (; j < D; ++j) np[j] = rp[j] * inv2 * w_next[j];
        }
#else
        if (scalar == 1.0f) {
            for (int i = 0; i < D; ++i) rp[i] = hp[i] + sp[i] * inv1 * w_post[i];
        } else {
            for (int i = 0; i < D; ++i) rp[i] = (hp[i] + sp[i] * inv1 * w_post[i]) * scalar;
        }
        if (do_next) {
            rms_norm_row(rp, w_next, y_norm + off, D, eps);
        }
#endif
    }
}

static inline void rmsnorm_rope_head(
    const float* src, const float* w, const float* cs, const float* sn, float* dst, int hd, float eps
) {
    const int half = hd >> 1;
    const float ss = sum_sq_f32(src, hd);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hd) + eps);
#if EG2_ENGINE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv);
    int d = 0;
    for (; d + 4 <= half; d += 4) {
        const float32x4_t lo = vmulq_f32(vmulq_f32(vld1q_f32(src + d), vinv), vld1q_f32(w + d));
        const float32x4_t hi = vmulq_f32(vmulq_f32(vld1q_f32(src + d + half), vinv), vld1q_f32(w + d + half));
        const float32x4_t c = vld1q_f32(cs + d);
        const float32x4_t s = vld1q_f32(sn + d);
        vst1q_f32(dst + d, vfmsq_f32(vmulq_f32(lo, c), hi, s));
        vst1q_f32(dst + d + half, vfmaq_f32(vmulq_f32(hi, c), lo, s));
    }
    for (; d < half; ++d) {
        const float lo = src[d] * inv * w[d];
        const float hi = src[d + half] * inv * w[d + half];
        dst[d] = lo * cs[d] - hi * sn[d];
        dst[d + half] = hi * cs[d] + lo * sn[d];
    }
#else
    for (int d = 0; d < half; ++d) {
        const float lo = src[d] * inv * w[d];
        const float hi = src[d + half] * inv * w[d + half];
        dst[d] = lo * cs[d] - hi * sn[d];
        dst[d + half] = hi * cs[d] + lo * sn[d];
    }
#endif
}

struct PleNormCtx {
    const float* pl_raw;
    const float* ple_norm;
    float* pl_layers;
    int S;
    int L;
    int H;
    float scale_ple;
    float eps;
    int n_threads;
};

static void ple_norm_worker(void* raw, int tid) {
    const auto* c = static_cast<const PleNormCtx*>(raw);
    const int chunk = (c->L + c->n_threads - 1) / c->n_threads;
    const int l0 = tid * chunk;
    int l1 = l0 + chunk;
    if (l1 > c->L) l1 = c->L;
    const float sc2 = c->scale_ple * c->scale_ple;
    for (int li = l0; li < l1; ++li) {
        float* l_dst = c->pl_layers + static_cast<size_t>(li) * c->S * c->H;
        for (int s = 0; s < c->S; ++s) {
            const float* src = c->pl_raw + (static_cast<size_t>(s) * c->L + li) * c->H;
            float* dst = l_dst + static_cast<size_t>(s) * c->H;
            const float ss = sum_sq_f32(src, c->H) * sc2;
            const float inv = (1.0f / std::sqrt(ss / static_cast<float>(c->H) + c->eps)) * c->scale_ple;
#if EG2_ENGINE_NEON
            const float32x4_t vinv = vdupq_n_f32(inv);
            int d = 0;
            for (; d + 8 <= c->H; d += 8) {
                vst1q_f32(dst + d, vmulq_f32(vmulq_f32(vld1q_f32(src + d), vinv), vld1q_f32(c->ple_norm + d)));
                vst1q_f32(dst + d + 4, vmulq_f32(vmulq_f32(vld1q_f32(src + d + 4), vinv), vld1q_f32(c->ple_norm + d + 4)));
            }
            for (; d + 4 <= c->H; d += 4) {
                vst1q_f32(dst + d, vmulq_f32(vmulq_f32(vld1q_f32(src + d), vinv), vld1q_f32(c->ple_norm + d)));
            }
            for (; d < c->H; ++d) dst[d] = src[d] * inv * c->ple_norm[d];
#else
            for (int d = 0; d < c->H; ++d) dst[d] = src[d] * inv * c->ple_norm[d];
#endif
        }
    }
}

struct SdpaHeadsCtx {
    const Eg2TierVTable* vt;
    const float* Q;
    const float* K;
    const float* V;
    float* att_out;
    float* scores_all;
    int S;
    int hd;
    int n_q;
    int n_kv;
    int is_swa;
    int sliding_window;
    int n_tasks;
};

static void sdpa_heads_worker(void* raw, int tid) {
    const auto* c = static_cast<const SdpaHeadsCtx*>(raw);
    const int grp = c->n_q / c->n_kv;
    const int out_stride = c->n_q * c->hd;
    for (int qh = tid; qh < c->n_q; qh += c->n_tasks) {
        const int kh = qh / grp;
        c->vt->sdpa_head(
            c->Q + static_cast<size_t>(qh) * c->S * c->hd,
            c->K + static_cast<size_t>(kh) * c->S * c->hd,
            c->V + static_cast<size_t>(kh) * c->S * c->hd,
            c->att_out,
            c->S,
            c->hd,
            out_stride,
            qh * c->hd,
            c->is_swa,
            c->sliding_window,
            c->scores_all + static_cast<size_t>(qh) * c->S
        );
    }
}

struct QkRopeCtx {
    const float* qkv;
    const float* cos_t;
    const float* sin_t;
    const float* w_qn;
    const float* w_kn;
    float* q_bhld;
    float* k_bhld;
    float* v_bhld;
    int S;
    int hd;
    int n_q;
    int n_kv;
    float eps;
    int n_tasks;
};

static void qk_rope_worker(void* raw, int tid) {
    const auto* c = static_cast<const QkRopeCtx*>(raw);
    const int chunk = (c->S + c->n_tasks - 1) / c->n_tasks;
    const int s0 = tid * chunk;
    int s1 = s0 + chunk;
    if (s1 > c->S) s1 = c->S;
    const int hd = c->hd;
    const int half = hd >> 1;
    const int n_q = c->n_q;
    const int n_kv = c->n_kv;
    const int qkv_stride = (n_q + 2 * n_kv) * hd;
    for (int s = s0; s < s1; ++s) {
        const float* row = c->qkv + static_cast<size_t>(s) * qkv_stride;
        const float* cs = c->cos_t + static_cast<size_t>(s) * half;
        const float* sn = c->sin_t + static_cast<size_t>(s) * half;
        for (int qh = 0; qh < n_q; ++qh) {
            const float* src = row + static_cast<size_t>(qh) * hd;
            float* dst = c->q_bhld + (static_cast<size_t>(qh) * c->S + s) * hd;
            rmsnorm_rope_head(src, c->w_qn, cs, sn, dst, hd, c->eps);
        }
        for (int kh = 0; kh < n_kv; ++kh) {
            const float* src = row + static_cast<size_t>(n_q + kh) * hd;
            float* dst = c->k_bhld + (static_cast<size_t>(kh) * c->S + s) * hd;
            rmsnorm_rope_head(src, c->w_kn, cs, sn, dst, hd, c->eps);
        }
        for (int kh = 0; kh < n_kv; ++kh) {
            const float* src = row + static_cast<size_t>(n_q + n_kv + kh) * hd;
            float* dst = c->v_bhld + (static_cast<size_t>(kh) * c->S + s) * hd;
            rms_norm_row(src, nullptr, dst, hd, c->eps);
        }
    }
}

struct PleGateCtx {
    const Eg2TierVTable* vt;
    const float* pg;
    const float* pl;
    float* pm;
    int S;
    int H;
    int n_tasks;
};

static void ple_gate_worker(void* raw, int tid) {
    const auto* c = static_cast<const PleGateCtx*>(raw);
    const int chunk = (c->S + c->n_tasks - 1) / c->n_tasks;
    const int s0 = tid * chunk;
    int s1 = s0 + chunk;
    if (s1 > c->S) s1 = c->S;
    if (s0 < s1) c->vt->ple_gate_rows(c->pg, c->pl, c->pm, s0, s1, c->H);
}

struct GegluCtx {
    const Eg2TierVTable* vt;
    const float* gu;
    float* act;
    int S;
    int I;
    int n_tasks;
};

static void geglu_worker(void* raw, int tid) {
    const auto* c = static_cast<const GegluCtx*>(raw);
    const int chunk = (c->S + c->n_tasks - 1) / c->n_tasks;
    const int s0 = tid * chunk;
    int s1 = s0 + chunk;
    if (s1 > c->S) s1 = c->S;
    if (s0 < s1) c->vt->geglu_rows(c->gu, c->act, s0, s1, c->I);
}

static inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static bool read_f16_vec(std::FILE* fp, size_t n, std::vector<float>& dst) {
    std::vector<uint16_t> tmp(n);
    if (std::fread(tmp.data(), sizeof(uint16_t), n, fp) != n) return false;
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(tmp[i]);
    return true;
}

} // namespace

extern "C" void eg2_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx);

namespace {

static int eg2_forward_hidden_with_ws(
    const Eg2Model* m,
    Eg2Workspace* ws,
    const std::shared_ptr<const RopeBuf>* ropes,
    const float* h_in,
    int S,
    int eff_dim,
    int eff_threads,
    float* out_vec
) {
    const int H = m->H;
    const int I = m->I;
    const int L = m->L;
    const int n_q = m->num_q_heads;

    ws->ensure(S, L, H, I, n_q, m->max_qkv, m->max_hd, m->max_kv, m->max_k, m->E);

    // 1. Copy h_in and compute PLE projections for all L layers
    std::memcpy(ws->h.ptr, h_in, static_cast<size_t>(S) * H * sizeof(float));
    m->run_linear(ws->h.ptr, m->ple_proj, ws->pl_raw.ptr, S, eff_threads, ws);
    {
        const int nt_ple = (eff_threads < L) ? eff_threads : L;
        PleNormCtx pctx{
            ws->pl_raw.ptr, m->ple_norm.data(), ws->pl_layers.ptr,
            S, L, H, 1.0f / std::sqrt(static_cast<float>(H)), m->eps, nt_ple
        };
        if (nt_ple > 1 && S * L >= 16) {
            eg2_dispatch_parallel_for(nt_ple, ple_norm_worker, &pctx);
        } else {
            pctx.n_threads = 1;
            ple_norm_worker(&pctx, 0);
        }
    }

    // 2. Initial RMSNorm into layer 0
    rms_norm_rows(ws->h.ptr, m->layers[0].in_ln.data(), ws->xn.ptr, S, H, m->eps);

    // 3. L transformer layers
    for (int li = 0; li < L; ++li) {
        const Eg2LayerWeights& ld = m->layers[static_cast<size_t>(li)];
        const int hd = ld.head_dim;
        const int n_kv = ld.n_kv_heads;

        // 3a. QKV linear
        m->run_linear(ws->xn.ptr, ld.qkv, ws->qkv.ptr, S, eff_threads, ws);

        // 3b. QK-Norm + V-Norm + half-split RoPE -> [H, S, hd]
        const RopeBuf& rt = *ropes[static_cast<size_t>(ld.rope_idx)];
        {
            const int nt_qk = (eff_threads < S) ? eff_threads : S;
            QkRopeCtx qkctx{
                ws->qkv.ptr, rt.cos_tab.data(), rt.sin_tab.data(),
                ld.qn.data(), ld.kn.data(),
                ws->q_bhld.ptr, ws->k_bhld.ptr, ws->v_bhld.ptr,
                S, hd, n_q, n_kv, m->eps, nt_qk
            };
            if (nt_qk > 1 && S >= 16) {
                eg2_dispatch_parallel_for(nt_qk, qk_rope_worker, &qkctx);
            } else {
                qkctx.n_tasks = 1;
                qk_rope_worker(&qkctx, 0);
            }
        }

        // 3c. Bidirectional GQA SDPA (scale = 1.0, optional SWA window)
        {
            const int nt_sdpa = (eff_threads < n_q) ? eff_threads : n_q;
            SdpaHeadsCtx sctx{
                &m->vt, ws->q_bhld.ptr, ws->k_bhld.ptr, ws->v_bhld.ptr,
                ws->att_out.ptr, ws->sdpa_scores.ptr,
                S, hd, n_q, n_kv, ld.is_swa, ld.sliding_window, nt_sdpa
            };
            if (nt_sdpa > 1 && S >= 8) {
                eg2_dispatch_parallel_for(nt_sdpa, sdpa_heads_worker, &sctx);
            } else {
                sctx.n_tasks = 1;
                sdpa_heads_worker(&sctx, 0);
            }
        }

        // 3d. Output projection + post-attn residual + pre-FFN norm
        m->run_linear(ws->att_out.ptr, ld.o, ws->ao.ptr, S, eff_threads, ws);
        fused_res_rms(ws->h.ptr, ws->ao.ptr, ld.pa_ln.data(), ld.pff_ln.data(), ws->h1.ptr, ws->m_in.ptr, S, H, m->eps, 1.0f);

        // 3e. GeGLU FFN
        m->run_linear(ws->m_in.ptr, ld.gu, ws->gu.ptr, S, eff_threads, ws);
        {
            const int nt_g = (eff_threads < S) ? eff_threads : S;
            if (nt_g > 1 && S >= 8) {
                GegluCtx gctx{&m->vt, ws->gu.ptr, ws->act.ptr, S, I, nt_g};
                eg2_dispatch_parallel_for(nt_g, geglu_worker, &gctx);
            } else {
                m->vt.geglu_rows(ws->gu.ptr, ws->act.ptr, 0, S, I);
            }
        }
        m->run_linear(ws->act.ptr, ld.dn, ws->dn.ptr, S, eff_threads, ws);
        fused_res_rms(ws->h1.ptr, ws->dn.ptr, ld.poff_ln.data(), nullptr, ws->h2.ptr, nullptr, S, H, m->eps, 1.0f);

        // 3f. PLE gate + projection + layer residual scalar + next RMSNorm
        m->run_linear(ws->h2.ptr, ld.pg, ws->pg.ptr, S, eff_threads, ws);
        const float* pl_li = ws->pl_layers.ptr + static_cast<size_t>(li) * S * H;
        {
            const int nt_pg = (eff_threads < S) ? eff_threads : S;
            if (nt_pg > 1 && S >= 16) {
                PleGateCtx pgctx{&m->vt, ws->pg.ptr, pl_li, ws->pm.ptr, S, H, nt_pg};
                eg2_dispatch_parallel_for(nt_pg, ple_gate_worker, &pgctx);
            } else {
                m->vt.ple_gate_rows(ws->pg.ptr, pl_li, ws->pm.ptr, 0, S, H);
            }
        }
        m->run_linear(ws->pm.ptr, ld.pp, ws->pp.ptr, S, eff_threads, ws);
        const float* next_ln = (li + 1 < L) ? m->layers[static_cast<size_t>(li + 1)].in_ln.data() : m->final_norm.data();
        fused_res_rms(ws->h2.ptr, ws->pp.ptr, ld.pple_ln.data(), next_ln, ws->h.ptr, ws->xn.ptr, S, H, m->eps, ld.scalar);
    }

    // 4. Mean pool over S tokens -> exact FP32 emb_proj -> L2 normalize
    std::memset(ws->pooled.ptr, 0, static_cast<size_t>(H) * sizeof(float));
    for (int s = 0; s < S; ++s) {
        const float* xr = ws->xn.ptr + static_cast<size_t>(s) * H;
#if EG2_ENGINE_NEON
        int d = 0;
        for (; d + 8 <= H; d += 8) {
            vst1q_f32(ws->pooled.ptr + d, vaddq_f32(vld1q_f32(ws->pooled.ptr + d), vld1q_f32(xr + d)));
            vst1q_f32(ws->pooled.ptr + d + 4, vaddq_f32(vld1q_f32(ws->pooled.ptr + d + 4), vld1q_f32(xr + d + 4)));
        }
        for (; d + 4 <= H; d += 4) {
            vst1q_f32(ws->pooled.ptr + d, vaddq_f32(vld1q_f32(ws->pooled.ptr + d), vld1q_f32(xr + d)));
        }
        for (; d < H; ++d) ws->pooled.ptr[d] += xr[d];
#else
        for (int d = 0; d < H; ++d) ws->pooled.ptr[d] += xr[d];
#endif
    }
    const float inv_s = 1.0f / static_cast<float>(S);
    for (int d = 0; d < H; ++d) ws->pooled.ptr[d] *= inv_s;

    double norm_sq = 0.0;
    for (int d = 0; d < eff_dim; ++d) {
        const float* ew = m->emb_proj.data() + static_cast<size_t>(d) * H;
        const float acc = dot_f32_engine(ws->pooled.ptr, ew, H);
        ws->proj.ptr[d] = acc;
        norm_sq += static_cast<double>(acc) * static_cast<double>(acc);
    }
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq > 1e-12 ? norm_sq : 1e-12));
    for (int d = 0; d < eff_dim; ++d) out_vec[d] = ws->proj.ptr[d] * inv_norm;
    return 0;
}

struct SeqParBatchCtx {
    Eg2Model* m;
    const std::shared_ptr<const RopeBuf>* ropes;
    const float* h_concat;
    const size_t* tok_offs;
    const int32_t* seq_lens;
    const int* order;
    WsLease* leases;
    int n_sp;
    int eff_dim;
    float* out_vecs;
    std::atomic<int> next_k;
    std::atomic<int> err;

    SeqParBatchCtx(
        Eg2Model* m_,
        const std::shared_ptr<const RopeBuf>* ropes_,
        const float* h_concat_,
        const size_t* tok_offs_,
        const int32_t* seq_lens_,
        const int* order_,
        WsLease* leases_,
        int n_sp_,
        int eff_dim_,
        float* out_vecs_
    )
        : m(m_),
          ropes(ropes_),
          h_concat(h_concat_),
          tok_offs(tok_offs_),
          seq_lens(seq_lens_),
          order(order_),
          leases(leases_),
          n_sp(n_sp_),
          eff_dim(eff_dim_),
          out_vecs(out_vecs_),
          next_k(0),
          err(0) {}
};

static void seq_par_batch_worker(void* raw, int tid) {
    auto* c = static_cast<SeqParBatchCtx*>(raw);
    Eg2Model* m = c->m;
    const size_t H = static_cast<size_t>(m->H);
    const size_t E_eff = static_cast<size_t>(c->eff_dim);
    WsLease& my_lease = c->leases[tid];

    while (true) {
        const int k = c->next_k.fetch_add(1, std::memory_order_relaxed);
        if (k >= c->n_sp) break;
        const int idx = c->order[k];
        const int sl = c->seq_lens[idx];
        const int rc = eg2_forward_hidden_with_ws(
            m,
            my_lease.ws,
            c->ropes,
            c->h_concat + c->tok_offs[idx] * H,
            sl,
            c->eff_dim,
            1, // single-threaded per sequence -> ZERO nested pool barriers!
            c->out_vecs + static_cast<size_t>(idx) * E_eff
        );
        if (rc != 0) c->err.store(rc, std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// Lossless macOS Apple Accelerate AMX (AccFull) + GCD dispatch_apply_f
// ---------------------------------------------------------------------------
#if EG2_USE_ACCELERATE_AMX

enum class Eg2AmxMode : int {
    Auto = 0,
    On = 1,
    Off = 2,
};

static inline bool eg2_str_eq_ci(const char* a, const char* b) {
    while (*a && *b) {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
        const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static Eg2AmxMode eg2_read_amx_mode_env() {
    const char* v = std::getenv("FAST_EMBED_EG2_AMX");
    if (!v || v[0] == '\0') return Eg2AmxMode::Auto;
    if (eg2_str_eq_ci(v, "off") || eg2_str_eq_ci(v, "0") || eg2_str_eq_ci(v, "false") || eg2_str_eq_ci(v, "no")) {
        return Eg2AmxMode::Off;
    }
    if (eg2_str_eq_ci(v, "on") || eg2_str_eq_ci(v, "1") || eg2_str_eq_ci(v, "true") || eg2_str_eq_ci(v, "yes")) {
        return Eg2AmxMode::On;
    }
    return Eg2AmxMode::Auto;
}

static inline bool eg2_should_use_accfull(
    const Eg2Model* m, int B, size_t M, int max_sl, int eff_threads
) {
    if (!m->is_neon_packed || B <= 0 || M == 0) return false;
    const Eg2AmxMode mode = eg2_read_amx_mode_env();
    if (mode == Eg2AmxMode::Off) return false;
    if (mode == Eg2AmxMode::On) return true;
    // Default auto-routing:
    //   - M >= 256: amortizes on-the-fly tile dequant over >= 256 tokens (incl. B=8 S=32)
    //   - max_sl >= 64: enters AccFull to activate blocked AMX GQA-2/SWA SDPA (incl. B=1 S>=64)
    //   - B < eff_threads && M >= 128: accelerates under-subscribed SeqPar (e.g. B=4 S=32)
    //   - Keeps barrier-free SeqPar for short queries (B=1 S<=32) and small batches (B=8 S<=16, B=4 S<=16).
    return (M >= 256ULL) || (max_sl >= 64) || (B < eff_threads && M >= 128ULL);
}

static inline void acc_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    struct GcdWrap {
        void (*fn)(void*, int);
        void* ctx;
    } w{fn, ctx};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        &w,
        [](void* raw, size_t idx) noexcept {
            const auto* wp = static_cast<const GcdWrap*>(raw);
            wp->fn(wp->ctx, static_cast<int>(idx));
        }
    );
}

static inline void dequant_neon8_tiles_to_f32(
    const int8_t* qs,
    const float* scales,
    float* dst_f32,
    int nt0,
    int nt1,
    int N,
    int K,
    int base_n0
) {
    const int KB = K >> 5;
    for (int nt = nt0; nt < nt1; ++nt) {
        const int n_tile_base = nt << 3;
        const int rem_n = N - n_tile_base;
        const size_t blk_base = static_cast<size_t>(nt) * KB;
        if (rem_n >= 8) {
            float* r0 = dst_f32 + static_cast<size_t>(n_tile_base - base_n0) * K;
            float* r1 = r0 + K;
            float* r2 = r1 + K;
            float* r3 = r2 + K;
            float* r4 = r3 + K;
            float* r5 = r4 + K;
            float* r6 = r5 + K;
            float* r7 = r6 + K;
            for (int kb = 0; kb < KB; ++kb) {
                const size_t blk = blk_base + kb;
                const float* sp = scales + blk * 8;
                const float32x4_t sc0 = vdupq_n_f32(sp[0]);
                const float32x4_t sc1 = vdupq_n_f32(sp[1]);
                const float32x4_t sc2 = vdupq_n_f32(sp[2]);
                const float32x4_t sc3 = vdupq_n_f32(sp[3]);
                const float32x4_t sc4 = vdupq_n_f32(sp[4]);
                const float32x4_t sc5 = vdupq_n_f32(sp[5]);
                const float32x4_t sc6 = vdupq_n_f32(sp[6]);
                const float32x4_t sc7 = vdupq_n_f32(sp[7]);
                const int8_t* qp = qs + blk * 256;
                const int k_base = kb << 5;
                for (int q = 0; q < 8; ++q) {
                    const int kk = k_base + (q << 2);
                    {
                        const int8x16_t v8 = vld1q_s8(qp + (q * 2) * 16);
                        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
                        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
                        vst1q_f32(r0 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), sc0));
                        vst1q_f32(r1 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), sc1));
                        vst1q_f32(r2 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), sc2));
                        vst1q_f32(r3 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), sc3));
                    }
                    {
                        const int8x16_t v8 = vld1q_s8(qp + (q * 2 + 1) * 16);
                        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
                        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
                        vst1q_f32(r4 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), sc4));
                        vst1q_f32(r5 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), sc5));
                        vst1q_f32(r6 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), sc6));
                        vst1q_f32(r7 + kk, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), sc7));
                    }
                }
            }
        } else {
            for (int nr = 0; nr < rem_n; ++nr) {
                const int sub = nr >> 2;
                const int lane = nr & 3;
                float* rr = dst_f32 + static_cast<size_t>(n_tile_base - base_n0 + nr) * K;
                for (int kb = 0; kb < KB; ++kb) {
                    const size_t blk = blk_base + kb;
                    const float sc = scales[blk * 8 + nr];
                    const int8_t* qp = qs + blk * 256;
                    const int k_base = kb << 5;
                    for (int q = 0; q < 8; ++q) {
                        const int8_t* qsrc = qp + (q * 2 + sub) * 16 + lane * 4;
                        rr[k_base + q * 4 + 0] = static_cast<float>(qsrc[0]) * sc;
                        rr[k_base + q * 4 + 1] = static_cast<float>(qsrc[1]) * sc;
                        rr[k_base + q * 4 + 2] = static_cast<float>(qsrc[2]) * sc;
                        rr[k_base + q * 4 + 3] = static_cast<float>(qsrc[3]) * sc;
                    }
                }
            }
        }
    }
}

struct DequantNeonCtx {
    const int8_t* qs;
    const float* scales;
    float* dst;
    int nt_start;
    int nt_count;
    int N;
    int K;
    int base_n0;
    int n_tasks;
};

static void dequant_neon_worker(void* raw, int tid) {
    const auto* c = static_cast<const DequantNeonCtx*>(raw);
    const int chunk = (c->nt_count + c->n_tasks - 1) / c->n_tasks;
    const int a = c->nt_start + tid * chunk;
    int b = a + chunk;
    if (b > c->nt_start + c->nt_count) b = c->nt_start + c->nt_count;
    if (a < b) {
        dequant_neon8_tiles_to_f32(c->qs, c->scales, c->dst, a, b, c->N, c->K, c->base_n0);
    }
}

static void run_linear_accfull(
    const float* X,
    const Q8Linear& lin,
    float* Y,
    int M,
    int n_threads,
    float* w_buf,
    size_t w_buf_floats
) {
    const int N = lin.N;
    const int K = lin.K;
    int max_rows = static_cast<int>(w_buf_floats / static_cast<size_t>(K));
    max_rows = (max_rows >> 3) << 3; // align to 8-row NEON tiles
    if (max_rows < 8) max_rows = 8;

    for (int n0 = 0; n0 < N; n0 += max_rows) {
        const int cur_n = (n0 + max_rows <= N) ? max_rows : (N - n0);
        const int nt_start = n0 >> 3;
        const int nt_count = (cur_n + 7) >> 3;
        const int nt_deq = (n_threads < nt_count) ? n_threads : nt_count;

        DequantNeonCtx dctx{lin.qs.ptr, lin.scales.ptr, w_buf, nt_start, nt_count, N, K, n0, nt_deq};
        acc_parallel_for(nt_deq, dequant_neon_worker, &dctx);

        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            M, cur_n, K,
            1.0f,
            X, K,
            w_buf, K,
            0.0f,
            Y + n0, N
        );
    }
}

struct RmsNormRowsAccCtx {
    const float* src;
    const float* w;
    float* dst;
    int S;
    int D;
    float eps;
    int n_tasks;
};

static void rms_norm_rows_acc_worker(void* raw, int tid) {
    const auto* c = static_cast<const RmsNormRowsAccCtx*>(raw);
    const int chunk = (c->S + c->n_tasks - 1) / c->n_tasks;
    const int s0 = tid * chunk;
    int s1 = s0 + chunk;
    if (s1 > c->S) s1 = c->S;
    for (int s = s0; s < s1; ++s) {
        rms_norm_row(c->src + static_cast<size_t>(s) * c->D, c->w, c->dst + static_cast<size_t>(s) * c->D, c->D, c->eps);
    }
}

static inline void rms_norm_rows_acc(
    const float* src, const float* w, float* dst, int S, int D, float eps, int n_threads
) {
    if (n_threads > 1 && S >= 32) {
        const int nt = (n_threads < S) ? n_threads : S;
        RmsNormRowsAccCtx ctx{src, w, dst, S, D, eps, nt};
        acc_parallel_for(nt, rms_norm_rows_acc_worker, &ctx);
    } else {
        rms_norm_rows(src, w, dst, S, D, eps);
    }
}

struct FusedResRmsAccCtx {
    const float* h;
    const float* sub;
    const float* w_post;
    const float* w_next;
    float* y_res;
    float* y_norm;
    int S;
    int D;
    float eps;
    float scalar;
    int n_tasks;
};

static void fused_res_rms_acc_worker(void* raw, int tid) {
    const auto* c = static_cast<const FusedResRmsAccCtx*>(raw);
    const int chunk = (c->S + c->n_tasks - 1) / c->n_tasks;
    const int s0 = tid * chunk;
    int s1 = s0 + chunk;
    if (s1 > c->S) s1 = c->S;
    if (s0 < s1) {
        const size_t off = static_cast<size_t>(s0) * c->D;
        fused_res_rms(
            c->h + off, c->sub + off, c->w_post, c->w_next,
            c->y_res + off, c->y_norm ? (c->y_norm + off) : nullptr,
            s1 - s0, c->D, c->eps, c->scalar
        );
    }
}

static inline void fused_res_rms_acc(
    const float* h, const float* sub, const float* w_post, const float* w_next,
    float* y_res, float* y_norm, int S, int D, float eps, float scalar, int n_threads
) {
    if (n_threads > 1 && S >= 32) {
        const int nt = (n_threads < S) ? n_threads : S;
        FusedResRmsAccCtx ctx{h, sub, w_post, w_next, y_res, y_norm, S, D, eps, scalar, nt};
        acc_parallel_for(nt, fused_res_rms_acc_worker, &ctx);
    } else {
        fused_res_rms(h, sub, w_post, w_next, y_res, y_norm, S, D, eps, scalar);
    }
}

struct QkRopePackedAccCtx {
    const float* qkv;
    const float* cos_t;
    const float* sin_t;
    const float* w_qn;
    const float* w_kn;
    float* q_bhld;
    float* k_bhld;
    float* v_bhld;
    const int32_t* tok_seq;
    const int32_t* tok_pos;
    const int32_t* seq_offs;
    const int32_t* seq_lens;
    int M;
    int hd;
    int n_q;
    int n_kv;
    float eps;
    int n_tasks;
};

static void qk_rope_packed_acc_worker(void* raw, int tid) {
    const auto* c = static_cast<const QkRopePackedAccCtx*>(raw);
    const int chunk = (c->M + c->n_tasks - 1) / c->n_tasks;
    const int t0 = tid * chunk;
    int t1 = t0 + chunk;
    if (t1 > c->M) t1 = c->M;
    const int hd = c->hd;
    const int half = hd >> 1;
    const int n_q = c->n_q;
    const int n_kv = c->n_kv;
    const int grp = n_q / n_kv;
    const bool use_gqa2_layer = ((grp & 1) == 0);
    const int gqa2_br = use_gqa2_layer ? Eg2Model::amx_sdpa_gqa2_br(hd) : 0;
    const int qkv_stride = (n_q + 2 * n_kv) * hd;
    for (int t = t0; t < t1; ++t) {
        const int b = c->tok_seq[t];
        const int pos = c->tok_pos[t];
        const int sl = c->seq_lens[b];
        const int off = c->seq_offs[b];
        const float* row = c->qkv + static_cast<size_t>(t) * qkv_stride;
        const float* cs = c->cos_t + static_cast<size_t>(pos) * half;
        const float* sn = c->sin_t + static_cast<size_t>(pos) * half;
        const size_t q_seq_base = static_cast<size_t>(off) * n_q;
        const size_t kv_seq_base = static_cast<size_t>(off) * n_kv;
        if (use_gqa2_layer && sl >= Eg2Model::kAmxSdpaMinS) {
            const int qb = pos / gqa2_br;
            const int q0 = qb * gqa2_br;
            const int rem = sl - q0;
            const int br = (rem < gqa2_br) ? rem : gqa2_br;
            const int r = pos - q0;
            for (int qh = 0; qh < n_q; ++qh) {
                const int pair = qh >> 1;
                const int sub = qh & 1;
                const size_t q_row = static_cast<size_t>(pair) * (2ULL * static_cast<size_t>(sl))
                                   + 2ULL * static_cast<size_t>(q0)
                                   + static_cast<size_t>(sub) * br
                                   + static_cast<size_t>(r);
                const float* src = row + static_cast<size_t>(qh) * hd;
                float* dst = c->q_bhld + (q_seq_base + q_row) * hd;
                rmsnorm_rope_head(src, c->w_qn, cs, sn, dst, hd, c->eps);
            }
        } else {
            for (int qh = 0; qh < n_q; ++qh) {
                const float* src = row + static_cast<size_t>(qh) * hd;
                float* dst = c->q_bhld + (q_seq_base + static_cast<size_t>(qh) * sl + pos) * hd;
                rmsnorm_rope_head(src, c->w_qn, cs, sn, dst, hd, c->eps);
            }
        }
        for (int kh = 0; kh < n_kv; ++kh) {
            const float* src = row + static_cast<size_t>(n_q + kh) * hd;
            float* dst = c->k_bhld + (kv_seq_base + static_cast<size_t>(kh) * sl + pos) * hd;
            rmsnorm_rope_head(src, c->w_kn, cs, sn, dst, hd, c->eps);
        }
        for (int kh = 0; kh < n_kv; ++kh) {
            const float* src = row + static_cast<size_t>(n_q + n_kv + kh) * hd;
            float* dst = c->v_bhld + (kv_seq_base + static_cast<size_t>(kh) * sl + pos) * hd;
            rms_norm_row(src, nullptr, dst, hd, c->eps);
        }
    }
}

static inline float acc_fast_expf_scalar(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.4286067653301870e-6f;
    const float kf = std::floor(x * inv_ln2 + 0.5f);
    const int k = static_cast<int>(kf);
    const float r = (x - kf * ln2_hi) - kf * ln2_lo;
    const float r2 = r * r;
    const float p = 1.0f + r + r2 * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f)));
    const uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float sc = 0.0f;
    std::memcpy(&sc, &bits, sizeof(sc));
    return p * sc;
}

static inline float32x4_t acc_neon_fast_expf(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.0f);
    const float32x4_t hi = vdupq_n_f32(88.0f);
    const uint32x4_t underflow = vcltq_f32(x, lo);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo  = vdupq_n_f32(1.4286067653301870e-6f);
    const float32x4_t kf = vrndmq_f32(vaddq_f32(vmulq_f32(x, inv_ln2), vdupq_n_f32(0.5f)));
    const int32x4_t k = vcvtq_s32_f32(kf);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), r, vdupq_n_f32(0.008333334f));
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), r2, p);
    const int32x4_t bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(bits));
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), res);
}

static inline void acc_neon_scale_row(float* dst, float s, int D) {
    const float32x4_t vs = vdupq_n_f32(s);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
        vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), vs));
        vst1q_f32(dst + i + 8, vmulq_f32(vld1q_f32(dst + i + 8), vs));
        vst1q_f32(dst + i + 12, vmulq_f32(vld1q_f32(dst + i + 12), vs));
    }
    for (; i + 4 <= D; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    }
    for (; i < D; ++i) dst[i] *= s;
}

static inline void acc_sdpa_online_softmax_rows(
    float* S_tile,
    float* m_row,
    float* l_row,
    float* O_ptr,
    int n_rows,
    int bc,
    int hd,
    int ldo,
    bool first_blk
) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < n_rows; ++r) {
        float* srow = S_tile + static_cast<size_t>(r) * bc;
        float32x4_t vmx = vdupq_n_f32(neg_inf);
        int c = 0;
        for (; c + 4 <= bc; c += 4) {
            vmx = vmaxq_f32(vmx, vld1q_f32(srow + c));
        }
        float mx = vmaxvq_f32(vmx);
        for (; c < bc; ++c) {
            if (srow[c] > mx) mx = srow[c];
        }
        if (mx == neg_inf) {
            // Entire KV block is masked out for this query row (narrow SWA window).
            std::memset(srow, 0, static_cast<size_t>(bc) * sizeof(float));
            continue;
        }
        const float m_old = m_row[r];
        const bool had_prior = (!first_blk && l_row[r] > 0.0f);
        const float m_new = had_prior ? ((mx > m_old) ? mx : m_old) : mx;
        const float alpha = (had_prior && m_new > m_old) ? acc_fast_expf_scalar(m_old - m_new) : 1.0f;
        m_row[r] = m_new;

        const float32x4_t vm = vdupq_n_f32(m_new);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 4 <= bc; j += 4) {
            const float32x4_t e = acc_neon_fast_expf(vsubq_f32(vld1q_f32(srow + j), vm));
            vst1q_f32(srow + j, e);
            vsum = vaddq_f32(vsum, e);
        }
        float sp = vaddvq_f32(vsum);
        for (; j < bc; ++j) {
            const float e = acc_fast_expf_scalar(srow[j] - m_new);
            srow[j] = e;
            sp += e;
        }
        if (had_prior) {
            if (alpha != 1.0f) {
                acc_neon_scale_row(O_ptr + static_cast<size_t>(r) * ldo, alpha, hd);
            }
            l_row[r] = l_row[r] * alpha + sp;
        } else {
            l_row[r] = sp;
        }
    }
}

// Part A: Blocked AMX cblas_sgemm SDPA for a single head Q-block (direct att_out accumulation).
static void sdpa_qblock_amx_part_a(
    const float* Q_head,
    const float* K_head,
    const float* V_head,
    float* att_out_base,
    int S,
    int hd,
    int out_stride,
    int col_offset,
    int is_swa,
    int W,
    int q0,
    int br,
    float* worker_buf
) {
    float* S_tile = worker_buf;
    float* m_row = S_tile + Eg2Model::kAmxSdpaMaxSFloats;
    float* l_row = m_row + 128;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < br; ++r) {
        m_row[r] = neg_inf;
        l_row[r] = 0.0f;
    }

    int k_lo = 0;
    int k_hi = S;
    if (is_swa && W > 0) {
        if (q0 - W > k_lo) k_lo = q0 - W;
        if (q0 + br - 1 + W + 1 < k_hi) k_hi = q0 + br - 1 + W + 1;
    }

    float* O_ptr = att_out_base + static_cast<size_t>(q0) * out_stride + col_offset;
    const float* Q_blk = Q_head + static_cast<size_t>(q0) * hd;
    bool first_blk = true;

    for (int k0 = k_lo; k0 < k_hi; k0 += Eg2Model::kAmxSdpaBc) {
        const int bc = (k_hi - k0 < Eg2Model::kAmxSdpaBc) ? (k_hi - k0) : Eg2Model::kAmxSdpaBc;
        const int k1 = k0 + bc;
        if (is_swa && W > 0 && (k1 <= q0 - W || k0 > q0 + br - 1 + W)) continue;

        const float* K_blk = K_head + static_cast<size_t>(k0) * hd;
        const float* V_blk = V_head + static_cast<size_t>(k0) * hd;

        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            br, bc, hd,
            1.0f, Q_blk, hd, K_blk, hd,
            0.0f, S_tile, bc
        );

        const bool need_mask = (is_swa && W > 0) &&
            ((k0 < q0 + br - 1 - W) || (k1 - 1 > q0 + W));
        if (need_mask) {
            for (int r = 0; r < br; ++r) {
                const int qi = q0 + r;
                const int j_lo = qi - W;
                const int j_hi = qi + W + 1;
                float* srow = S_tile + static_cast<size_t>(r) * bc;
                if (k0 < j_lo) {
                    const int me = (j_lo - k0 < bc) ? (j_lo - k0) : bc;
                    for (int c = 0; c < me; ++c) srow[c] = neg_inf;
                }
                if (k1 > j_hi) {
                    const int mb = (j_hi - k0 > 0) ? (j_hi - k0) : 0;
                    for (int c = mb; c < bc; ++c) srow[c] = neg_inf;
                }
            }
        }

        acc_sdpa_online_softmax_rows(S_tile, m_row, l_row, O_ptr, br, bc, hd, out_stride, first_blk);

        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            br, hd, bc,
            1.0f, S_tile, bc, V_blk, hd,
            first_blk ? 0.0f : 1.0f, O_ptr, out_stride
        );
        first_blk = false;
    }

    if (first_blk) {
        for (int r = 0; r < br; ++r) {
            std::memset(O_ptr + static_cast<size_t>(r) * out_stride, 0, static_cast<size_t>(hd) * sizeof(float));
        }
        return;
    }
    for (int r = 0; r < br; ++r) {
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        acc_neon_scale_row(O_ptr + static_cast<size_t>(r) * out_stride, inv_l, hd);
    }
}

// Part B: Blocked AMX cblas_sgemm SDPA for GQA-2 head pairs ([2*br, hd] zero-copy Q_pair_blk).
static void sdpa_qblock_amx_gqa2(
    const float* Q_pair_blk,
    const float* K_head,
    const float* V_head,
    float* att_out_base,
    int S,
    int hd,
    int out_stride,
    int col_off0,
    int col_off1,
    int is_swa,
    int W,
    int q0,
    int br,
    float* worker_buf
) {
    const int br2 = 2 * br;
    float* S_tile = worker_buf;
    float* m_row = S_tile + Eg2Model::kAmxSdpaMaxSFloats;
    float* l_row = m_row + 128;
    float* O_pair = l_row + 128;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < br2; ++r) {
        m_row[r] = neg_inf;
        l_row[r] = 0.0f;
    }

    int k_lo = 0;
    int k_hi = S;
    if (is_swa && W > 0) {
        if (q0 - W > k_lo) k_lo = q0 - W;
        if (q0 + br - 1 + W + 1 < k_hi) k_hi = q0 + br - 1 + W + 1;
    }

    bool first_blk = true;
    for (int k0 = k_lo; k0 < k_hi; k0 += Eg2Model::kAmxSdpaBc) {
        const int bc = (k_hi - k0 < Eg2Model::kAmxSdpaBc) ? (k_hi - k0) : Eg2Model::kAmxSdpaBc;
        const int k1 = k0 + bc;
        if (is_swa && W > 0 && (k1 <= q0 - W || k0 > q0 + br - 1 + W)) continue;

        const float* K_blk = K_head + static_cast<size_t>(k0) * hd;
        const float* V_blk = V_head + static_cast<size_t>(k0) * hd;

        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            br2, bc, hd,
            1.0f, Q_pair_blk, hd, K_blk, hd,
            0.0f, S_tile, bc
        );

        const bool need_mask = (is_swa && W > 0) &&
            ((k0 < q0 + br - 1 - W) || (k1 - 1 > q0 + W));
        if (need_mask) {
            for (int r = 0; r < br; ++r) {
                const int qi = q0 + r;
                const int j_lo = qi - W;
                const int j_hi = qi + W + 1;
                float* srow0 = S_tile + static_cast<size_t>(r) * bc;
                float* srow1 = S_tile + static_cast<size_t>(br + r) * bc;
                if (k0 < j_lo) {
                    const int me = (j_lo - k0 < bc) ? (j_lo - k0) : bc;
                    for (int c = 0; c < me; ++c) {
                        srow0[c] = neg_inf;
                        srow1[c] = neg_inf;
                    }
                }
                if (k1 > j_hi) {
                    const int mb = (j_hi - k0 > 0) ? (j_hi - k0) : 0;
                    for (int c = mb; c < bc; ++c) {
                        srow0[c] = neg_inf;
                        srow1[c] = neg_inf;
                    }
                }
            }
        }

        acc_sdpa_online_softmax_rows(S_tile, m_row, l_row, O_pair, br2, bc, hd, hd, first_blk);

        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            br2, hd, bc,
            1.0f, S_tile, bc, V_blk, hd,
            first_blk ? 0.0f : 1.0f, O_pair, hd
        );
        first_blk = false;
    }

    float* O0 = att_out_base + static_cast<size_t>(q0) * out_stride + col_off0;
    float* O1 = att_out_base + static_cast<size_t>(q0) * out_stride + col_off1;
    if (first_blk) {
        for (int r = 0; r < br; ++r) {
            std::memset(O0 + static_cast<size_t>(r) * out_stride, 0, static_cast<size_t>(hd) * sizeof(float));
            std::memset(O1 + static_cast<size_t>(r) * out_stride, 0, static_cast<size_t>(hd) * sizeof(float));
        }
        return;
    }
    for (int r = 0; r < br; ++r) {
        const float inv0 = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        const float inv1 = (l_row[br + r] > 0.0f) ? (1.0f / l_row[br + r]) : 0.0f;
        const float* s0 = O_pair + static_cast<size_t>(r) * hd;
        const float* s1 = O_pair + static_cast<size_t>(br + r) * hd;
        float* d0 = O0 + static_cast<size_t>(r) * out_stride;
        float* d1 = O1 + static_cast<size_t>(r) * out_stride;
        const float32x4_t v0 = vdupq_n_f32(inv0);
        const float32x4_t v1 = vdupq_n_f32(inv1);
        int d = 0;
        for (; d + 8 <= hd; d += 8) {
            vst1q_f32(d0 + d, vmulq_f32(vld1q_f32(s0 + d), v0));
            vst1q_f32(d0 + d + 4, vmulq_f32(vld1q_f32(s0 + d + 4), v0));
            vst1q_f32(d1 + d, vmulq_f32(vld1q_f32(s1 + d), v1));
            vst1q_f32(d1 + d + 4, vmulq_f32(vld1q_f32(s1 + d + 4), v1));
        }
        for (; d + 4 <= hd; d += 4) {
            vst1q_f32(d0 + d, vmulq_f32(vld1q_f32(s0 + d), v0));
            vst1q_f32(d1 + d, vmulq_f32(vld1q_f32(s1 + d), v1));
        }
        for (; d < hd; ++d) {
            d0[d] = s0[d] * inv0;
            d1[d] = s1[d] * inv1;
        }
    }
}

struct SdpaAccTask {
    int32_t b;
    int32_t qh;
    int32_t q0;
    int32_t br;
    uint8_t mode; // 0 = NEON sdpa_head (sl <= 32), 1 = AMX Part A, 2 = AMX Part B (GQA-2)
};

struct SdpaPackedAccCtx {
    const Eg2TierVTable* vt;
    const float* Q;
    const float* K;
    const float* V;
    float* att_out;
    float* scores_all;
    const int32_t* seq_offs;
    const int32_t* seq_lens;
    const SdpaAccTask* tasks;
    size_t scores_stride;
    int hd;
    int n_q;
    int n_kv;
    int is_swa;
    int sliding_window;
    int total_tasks;
    std::atomic<int> next_task;

    SdpaPackedAccCtx(
        const Eg2TierVTable* vt_, const float* Q_, const float* K_, const float* V_,
        float* att_out_, float* scores_all_, const int32_t* seq_offs_, const int32_t* seq_lens_,
        const SdpaAccTask* tasks_, size_t scores_stride_,
        int hd_, int n_q_, int n_kv_, int is_swa_, int sliding_window_, int total_tasks_
    ) : vt(vt_), Q(Q_), K(K_), V(V_), att_out(att_out_), scores_all(scores_all_),
        seq_offs(seq_offs_), seq_lens(seq_lens_), tasks(tasks_), scores_stride(scores_stride_),
        hd(hd_), n_q(n_q_), n_kv(n_kv_), is_swa(is_swa_), sliding_window(sliding_window_),
        total_tasks(total_tasks_), next_task(0) {}
};

static void sdpa_packed_acc_worker(void* raw, int tid) {
    auto* c = static_cast<SdpaPackedAccCtx*>(raw);
    const int grp = c->n_q / c->n_kv;
    const int out_stride = c->n_q * c->hd;
    float* worker_buf = c->scores_all + static_cast<size_t>(tid) * c->scores_stride;
    while (true) {
        const int task_id = c->next_task.fetch_add(1, std::memory_order_relaxed);
        if (task_id >= c->total_tasks) break;
        const SdpaAccTask& tk = c->tasks[task_id];
        const int b = tk.b;
        const int sl = c->seq_lens[b];
        const int off = c->seq_offs[b];
        const int kh = tk.qh / grp;
        const float* K_h = c->K + (static_cast<size_t>(off) * c->n_kv + static_cast<size_t>(kh) * sl) * c->hd;
        const float* V_h = c->V + (static_cast<size_t>(off) * c->n_kv + static_cast<size_t>(kh) * sl) * c->hd;
        float* out_seq = c->att_out + static_cast<size_t>(off) * out_stride;

        if (tk.mode == 0u) {
            c->vt->sdpa_head(
                c->Q + (static_cast<size_t>(off) * c->n_q + static_cast<size_t>(tk.qh) * sl) * c->hd,
                K_h, V_h, out_seq,
                sl, c->hd, out_stride, tk.qh * c->hd, c->is_swa, c->sliding_window, worker_buf
            );
        } else if (tk.mode == 2u) {
            const int pair = tk.qh >> 1;
            const float* Q_pair_blk = c->Q + (
                static_cast<size_t>(off) * c->n_q
                + static_cast<size_t>(pair) * (2ULL * static_cast<size_t>(sl))
                + 2ULL * static_cast<size_t>(tk.q0)
            ) * c->hd;
            sdpa_qblock_amx_gqa2(
                Q_pair_blk, K_h, V_h, out_seq,
                sl, c->hd, out_stride, tk.qh * c->hd, (tk.qh + 1) * c->hd,
                c->is_swa, c->sliding_window, tk.q0, tk.br, worker_buf
            );
        } else {
            const float* Q_h = c->Q + (static_cast<size_t>(off) * c->n_q + static_cast<size_t>(tk.qh) * sl) * c->hd;
            sdpa_qblock_amx_part_a(
                Q_h, K_h, V_h, out_seq,
                sl, c->hd, out_stride, tk.qh * c->hd,
                c->is_swa, c->sliding_window, tk.q0, tk.br, worker_buf
            );
        }
    }
}

struct PoolProjAccCtx {
    const float* xn;
    const float* emb_proj;
    const int32_t* seq_offs;
    const int32_t* seq_lens;
    const int32_t* seq_orig;
    float* out_vecs;
    float* pooled_all;
    float* proj_all;
    int C;
    int H;
    int eff_dim;
    int n_tasks;
};

static void pool_proj_acc_worker(void* raw, int tid) {
    const auto* c = static_cast<const PoolProjAccCtx*>(raw);
    float* pooled = c->pooled_all + static_cast<size_t>(tid) * c->H;
    float* proj = c->proj_all + static_cast<size_t>(tid) * c->eff_dim;
    for (int b = tid; b < c->C; b += c->n_tasks) {
        const int off = c->seq_offs[b];
        const int sl = c->seq_lens[b];
        std::memset(pooled, 0, static_cast<size_t>(c->H) * sizeof(float));
        for (int s = 0; s < sl; ++s) {
            const float* xr = c->xn + static_cast<size_t>(off + s) * c->H;
#if EG2_ENGINE_NEON
            int d = 0;
            for (; d + 8 <= c->H; d += 8) {
                vst1q_f32(pooled + d, vaddq_f32(vld1q_f32(pooled + d), vld1q_f32(xr + d)));
                vst1q_f32(pooled + d + 4, vaddq_f32(vld1q_f32(pooled + d + 4), vld1q_f32(xr + d + 4)));
            }
            for (; d + 4 <= c->H; d += 4) {
                vst1q_f32(pooled + d, vaddq_f32(vld1q_f32(pooled + d), vld1q_f32(xr + d)));
            }
            for (; d < c->H; ++d) pooled[d] += xr[d];
#else
            for (int d = 0; d < c->H; ++d) pooled[d] += xr[d];
#endif
        }
        const float inv_s = 1.0f / static_cast<float>(sl);
        for (int d = 0; d < c->H; ++d) pooled[d] *= inv_s;

        double norm_sq = 0.0;
        for (int d = 0; d < c->eff_dim; ++d) {
            const float* ew = c->emb_proj + static_cast<size_t>(d) * c->H;
            const float acc = dot_f32_engine(pooled, ew, c->H);
            proj[d] = acc;
            norm_sq += static_cast<double>(acc) * static_cast<double>(acc);
        }
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq > 1e-12 ? norm_sq : 1e-12));
        float* dst = c->out_vecs + static_cast<size_t>(c->seq_orig[b]) * c->eff_dim;
        for (int d = 0; d < c->eff_dim; ++d) dst[d] = proj[d] * inv_norm;
    }
}

static int eg2_forward_packed_accfull_chunk(
    Eg2Model* m,
    WsLease& lease,
    const std::shared_ptr<const RopeBuf>* ropes,
    const float* h_concat,
    const size_t* orig_tok_offs,
    const int32_t* chunk_orig_idx,
    const int32_t* chunk_seq_lens,
    int C,
    int M,
    int max_sl,
    int eff_dim,
    int eff_threads,
    bool allow_shrink,
    float* out_vecs
) {
    Eg2Workspace* ws = lease.ws;
    const int H = m->H;
    const int I = m->I;
    const int L = m->L;
    const int n_q = m->num_q_heads;

    ws->ensure(M, L, H, I, n_q, m->max_qkv, m->max_hd, m->max_kv, m->max_k, m->E);
    const size_t w_buf_floats = m->acc_dequant_floats;
    if (ws->acc_dequant_f32.count < w_buf_floats) {
        ws->acc_dequant_f32.resize(w_buf_floats);
    }
    const bool any_amx_sdpa = (max_sl >= Eg2Model::kAmxSdpaMinS);
    int max_layer_sdpa_tasks = C * n_q;
    if (any_amx_sdpa) {
        for (int li = 0; li < L; ++li) {
            const Eg2LayerWeights& ld = m->layers[static_cast<size_t>(li)];
            const int grp = n_q / ld.n_kv_heads;
            const bool gqa2 = ((grp & 1) == 0);
            const int br_step = gqa2 ? Eg2Model::amx_sdpa_gqa2_br(ld.head_dim) : Eg2Model::kAmxSdpaPartABr;
            const int h_groups = gqa2 ? (n_q >> 1) : n_q;
            int layer_tasks = 0;
            for (int b = 0; b < C; ++b) {
                const int sl = chunk_seq_lens[b];
                if (sl < Eg2Model::kAmxSdpaMinS) {
                    layer_tasks += n_q;
                } else {
                    const int n_qb = (sl + br_step - 1) / br_step;
                    layer_tasks += h_groups * n_qb;
                }
            }
            if (layer_tasks > max_layer_sdpa_tasks) max_layer_sdpa_tasks = layer_tasks;
        }
    }
    const int sdpa_tasks = (eff_threads < max_layer_sdpa_tasks) ? eff_threads : max_layer_sdpa_tasks;
    // Pad per-thread SDPA scratch stride to 32 floats (128B Apple Silicon cache line).
    size_t scores_stride = (static_cast<size_t>(max_sl) + 31ULL) & ~31ULL;
    if (any_amx_sdpa) {
        const size_t amx_stride = Eg2Model::amx_sdpa_worker_floats(m->max_hd);
        if (amx_stride > scores_stride) scores_stride = amx_stride;
    }
    ws->sdpa_scores.resize(static_cast<size_t>(std::max(n_q, sdpa_tasks)) * scores_stride);
    const int nt_pool = (eff_threads < C) ? eff_threads : C;
    ws->pooled.resize(static_cast<size_t>(std::max(1, nt_pool)) * H);
    ws->proj.resize(static_cast<size_t>(std::max(1, nt_pool)) * eff_dim);
    m->update_ws_actual(ws, &lease.reserved_bytes, allow_shrink);

    float* w_buf = ws->acc_dequant_f32.ptr;

    std::vector<int32_t> chunk_offs(static_cast<size_t>(C));
    std::vector<int32_t> tok_seq(static_cast<size_t>(M));
    std::vector<int32_t> tok_pos(static_cast<size_t>(M));
    std::vector<SdpaAccTask> sdpa_task_list;
    sdpa_task_list.reserve(static_cast<size_t>(max_layer_sdpa_tasks));

    int cur = 0;
    bool contiguous = true;
    for (int b = 0; b < C; ++b) {
        chunk_offs[static_cast<size_t>(b)] = cur;
        const int sl = chunk_seq_lens[b];
        if (b > 0 && orig_tok_offs[chunk_orig_idx[b]] !=
                orig_tok_offs[chunk_orig_idx[b - 1]] + static_cast<size_t>(chunk_seq_lens[b - 1])) {
            contiguous = false;
        }
        for (int p = 0; p < sl; ++p) {
            tok_seq[static_cast<size_t>(cur + p)] = b;
            tok_pos[static_cast<size_t>(cur + p)] = p;
        }
        cur += sl;
    }

    if (contiguous && C > 0) {
        std::memcpy(
            ws->h.ptr,
            h_concat + orig_tok_offs[chunk_orig_idx[0]] * static_cast<size_t>(H),
            static_cast<size_t>(M) * H * sizeof(float)
        );
    } else {
        for (int b = 0; b < C; ++b) {
            std::memcpy(
                ws->h.ptr + static_cast<size_t>(chunk_offs[static_cast<size_t>(b)]) * H,
                h_concat + orig_tok_offs[chunk_orig_idx[b]] * static_cast<size_t>(H),
                static_cast<size_t>(chunk_seq_lens[b]) * H * sizeof(float)
            );
        }
    }

    run_linear_accfull(ws->h.ptr, m->ple_proj, ws->pl_raw.ptr, M, eff_threads, w_buf, w_buf_floats);
    {
        const int nt_ple = (eff_threads < L) ? eff_threads : L;
        PleNormCtx pctx{
            ws->pl_raw.ptr, m->ple_norm.data(), ws->pl_layers.ptr,
            M, L, H, 1.0f / std::sqrt(static_cast<float>(H)), m->eps, nt_ple
        };
        if (nt_ple > 1 && M * L >= 16) {
            acc_parallel_for(nt_ple, ple_norm_worker, &pctx);
        } else {
            pctx.n_threads = 1;
            ple_norm_worker(&pctx, 0);
        }
    }
    rms_norm_rows_acc(ws->h.ptr, m->layers[0].in_ln.data(), ws->xn.ptr, M, H, m->eps, eff_threads);

    for (int li = 0; li < L; ++li) {
        const Eg2LayerWeights& ld = m->layers[static_cast<size_t>(li)];
        const int hd = ld.head_dim;
        const int n_kv = ld.n_kv_heads;

        run_linear_accfull(ws->xn.ptr, ld.qkv, ws->qkv.ptr, M, eff_threads, w_buf, w_buf_floats);

        const RopeBuf& rt = *ropes[static_cast<size_t>(ld.rope_idx)];
        {
            const int nt_qk = (eff_threads < M) ? eff_threads : M;
            QkRopePackedAccCtx qkctx{
                ws->qkv.ptr, rt.cos_tab.data(), rt.sin_tab.data(),
                ld.qn.data(), ld.kn.data(),
                ws->q_bhld.ptr, ws->k_bhld.ptr, ws->v_bhld.ptr,
                tok_seq.data(), tok_pos.data(),
                chunk_offs.data(), chunk_seq_lens,
                M, hd, n_q, n_kv, m->eps, nt_qk
            };
            if (nt_qk > 1 && M >= 16) {
                acc_parallel_for(nt_qk, qk_rope_packed_acc_worker, &qkctx);
            } else {
                qkctx.n_tasks = 1;
                qk_rope_packed_acc_worker(&qkctx, 0);
            }
        }

        {
            sdpa_task_list.clear();
            const int grp = n_q / n_kv;
            const bool gqa2 = ((grp & 1) == 0);
            const int br_step = gqa2 ? Eg2Model::amx_sdpa_gqa2_br(hd) : Eg2Model::kAmxSdpaPartABr;
            for (int b = 0; b < C; ++b) {
                const int sl = chunk_seq_lens[b];
                if (sl < Eg2Model::kAmxSdpaMinS) {
                    for (int qh = 0; qh < n_q; ++qh) {
                        sdpa_task_list.push_back(SdpaAccTask{b, qh, 0, 0, 0u});
                    }
                } else if (gqa2) {
                    for (int qh = 0; qh < n_q; qh += 2) {
                        for (int q0 = 0; q0 < sl; q0 += br_step) {
                            const int rem = sl - q0;
                            const int br = (rem < br_step) ? rem : br_step;
                            sdpa_task_list.push_back(SdpaAccTask{b, qh, q0, br, 2u});
                        }
                    }
                } else {
                    for (int qh = 0; qh < n_q; ++qh) {
                        for (int q0 = 0; q0 < sl; q0 += br_step) {
                            const int rem = sl - q0;
                            const int br = (rem < br_step) ? rem : br_step;
                            sdpa_task_list.push_back(SdpaAccTask{b, qh, q0, br, 1u});
                        }
                    }
                }
            }
            const int total_sdpa = static_cast<int>(sdpa_task_list.size());
            const int nt_sdpa = (eff_threads < total_sdpa) ? eff_threads : total_sdpa;
            SdpaPackedAccCtx sctx(
                &m->vt, ws->q_bhld.ptr, ws->k_bhld.ptr, ws->v_bhld.ptr,
                ws->att_out.ptr, ws->sdpa_scores.ptr,
                chunk_offs.data(), chunk_seq_lens,
                sdpa_task_list.data(), scores_stride,
                hd, n_q, n_kv, ld.is_swa, ld.sliding_window, total_sdpa
            );
            if (nt_sdpa > 1 && M >= 8) {
                acc_parallel_for(nt_sdpa, sdpa_packed_acc_worker, &sctx);
            } else {
                sdpa_packed_acc_worker(&sctx, 0);
            }
        }

        run_linear_accfull(ws->att_out.ptr, ld.o, ws->ao.ptr, M, eff_threads, w_buf, w_buf_floats);
        fused_res_rms_acc(ws->h.ptr, ws->ao.ptr, ld.pa_ln.data(), ld.pff_ln.data(), ws->h1.ptr, ws->m_in.ptr, M, H, m->eps, 1.0f, eff_threads);

        run_linear_accfull(ws->m_in.ptr, ld.gu, ws->gu.ptr, M, eff_threads, w_buf, w_buf_floats);
        {
            const int nt_g = (eff_threads < M) ? eff_threads : M;
            if (nt_g > 1 && M >= 8) {
                GegluCtx gctx{&m->vt, ws->gu.ptr, ws->act.ptr, M, I, nt_g};
                acc_parallel_for(nt_g, geglu_worker, &gctx);
            } else {
                m->vt.geglu_rows(ws->gu.ptr, ws->act.ptr, 0, M, I);
            }
        }

        run_linear_accfull(ws->act.ptr, ld.dn, ws->dn.ptr, M, eff_threads, w_buf, w_buf_floats);
        fused_res_rms_acc(ws->h1.ptr, ws->dn.ptr, ld.poff_ln.data(), nullptr, ws->h2.ptr, nullptr, M, H, m->eps, 1.0f, eff_threads);

        run_linear_accfull(ws->h2.ptr, ld.pg, ws->pg.ptr, M, eff_threads, w_buf, w_buf_floats);
        const float* pl_li = ws->pl_layers.ptr + static_cast<size_t>(li) * M * H;
        {
            const int nt_pg = (eff_threads < M) ? eff_threads : M;
            if (nt_pg > 1 && M >= 16) {
                PleGateCtx pgctx{&m->vt, ws->pg.ptr, pl_li, ws->pm.ptr, M, H, nt_pg};
                acc_parallel_for(nt_pg, ple_gate_worker, &pgctx);
            } else {
                m->vt.ple_gate_rows(ws->pg.ptr, pl_li, ws->pm.ptr, 0, M, H);
            }
        }

        run_linear_accfull(ws->pm.ptr, ld.pp, ws->pp.ptr, M, eff_threads, w_buf, w_buf_floats);
        const float* next_ln = (li + 1 < L) ? m->layers[static_cast<size_t>(li + 1)].in_ln.data() : m->final_norm.data();
        fused_res_rms_acc(ws->h2.ptr, ws->pp.ptr, ld.pple_ln.data(), next_ln, ws->h.ptr, ws->xn.ptr, M, H, m->eps, ld.scalar, eff_threads);
    }

    {
        PoolProjAccCtx ppctx{
            ws->xn.ptr, m->emb_proj.data(),
            chunk_offs.data(), chunk_seq_lens, chunk_orig_idx,
            out_vecs, ws->pooled.ptr, ws->proj.ptr,
            C, H, eff_dim, nt_pool
        };
        if (nt_pool > 1 && C >= 2) {
            acc_parallel_for(nt_pool, pool_proj_acc_worker, &ppctx);
        } else {
            ppctx.n_tasks = 1;
            pool_proj_acc_worker(&ppctx, 0);
        }
    }
    return 0;
}

static int eg2_choose_acc_mcap_locked(const Eg2Model* m, uint64_t avail, int eff_threads) {
    const uint64_t target = (avail < Eg2Model::kAccTargetSingleWsBytes)
        ? avail
        : Eg2Model::kAccTargetSingleWsBytes;
    static constexpr int kCaps[] = {1024, 512, 256, 128, 64, 32};
    for (int cand : kCaps) {
        if (m->est_ws_bytes(cand, /*for_acc=*/true, eff_threads) <= target) {
            return cand;
        }
    }
    const uint64_t fixed = m->est_ws_bytes(1, /*for_acc=*/true, eff_threads);
    if (fixed >= target || m->ws_bytes_per_tok == 0ULL) return 1;
    const uint64_t extra = (target - fixed) / m->ws_bytes_per_tok;
    int cap = static_cast<int>(1ULL + extra);
    if (cap > 1024) cap = 1024;
    if (cap < 1) cap = 1;
    while (cap > 1 && m->est_ws_bytes(cap, /*for_acc=*/true, eff_threads) > target) {
        --cap;
    }
    return cap;
}

static int eg2_forward_accfull_batch(
    Eg2Model* m,
    const std::shared_ptr<const RopeBuf>* ropes,
    const float* h_concat,
    const size_t* orig_tok_offs,
    const int32_t* seq_lens,
    int n_seqs,
    size_t /*total_toks*/,
    int /*max_sl*/,
    int eff_dim,
    int eff_threads,
    float* out_vecs
) {
    struct Bin {
        std::vector<int32_t> orig_idx;
        std::vector<int32_t> lens;
        int total = 0;
        int max_l = 0;
    };

    std::vector<int32_t> pending(static_cast<size_t>(n_seqs));
    for (int i = 0; i < n_seqs; ++i) pending[static_cast<size_t>(i)] = i;

    while (!pending.empty()) {
        size_t pend_toks = 0;
        int pend_max_sl = 0;
        for (int32_t idx : pending) {
            const int sl = seq_lens[idx];
            pend_toks += static_cast<size_t>(sl);
            if (sl > pend_max_sl) pend_max_sl = sl;
        }

        // Wait for minimum budget, pick dynamic M_cap, and atomically reserve workspace if all fit <= M_cap.
        const int min_wait_s = (pend_toks < 64ULL) ? static_cast<int>(pend_toks) : 64;
        const uint64_t min_need = m->est_ws_bytes(min_wait_s, /*for_acc=*/true, eff_threads);

        int m_cap = 1024;
        std::vector<int32_t> oversized;
        std::vector<int32_t> packable;
        std::vector<Bin> bins;
        WsLease pack_lease;
        std::vector<Eg2Workspace*> to_delete;

        {
            std::unique_lock<std::mutex> lk(m->ws_mu);
            m->ws_cv.wait(lk, [&]() {
                return m->active_ws_bytes == 0ULL ||
                       m->active_ws_bytes + min_need <= Eg2Model::kMaxRetainedWsBytes;
            });
            const uint64_t avail = (Eg2Model::kMaxRetainedWsBytes > m->active_ws_bytes)
                ? (Eg2Model::kMaxRetainedWsBytes - m->active_ws_bytes)
                : 0ULL;
            m_cap = eg2_choose_acc_mcap_locked(m, avail, eff_threads);

            oversized.reserve(pending.size());
            packable.reserve(pending.size());
            for (int32_t idx : pending) {
                if (seq_lens[idx] > m_cap) oversized.push_back(idx);
                else packable.push_back(idx);
            }

            if (oversized.empty()) {
                int ws_req = 0;
                if (pend_toks <= static_cast<size_t>(m_cap)) {
                    Bin b;
                    b.orig_idx = packable;
                    b.lens.reserve(packable.size());
                    for (int32_t idx : packable) b.lens.push_back(seq_lens[idx]);
                    b.total = static_cast<int>(pend_toks);
                    b.max_l = pend_max_sl;
                    ws_req = b.total;
                    bins.push_back(std::move(b));
                } else {
                    std::stable_sort(packable.begin(), packable.end(), [&](int32_t a, int32_t b) {
                        return seq_lens[a] > seq_lens[b];
                    });
                    for (int32_t idx : packable) {
                        const int sl = seq_lens[idx];
                        bool placed = false;
                        for (auto& bin : bins) {
                            if (bin.total + sl <= m_cap) {
                                bin.orig_idx.push_back(idx);
                                bin.lens.push_back(sl);
                                bin.total += sl;
                                if (sl > bin.max_l) bin.max_l = sl;
                                placed = true;
                                break;
                            }
                        }
                        if (!placed) {
                            Bin nb;
                            nb.orig_idx.push_back(idx);
                            nb.lens.push_back(sl);
                            nb.total = sl;
                            nb.max_l = sl;
                            bins.push_back(std::move(nb));
                        }
                    }
                    // Sort bins descending by total tokens so the largest chunk runs first
                    // (eliminating mid-batch workspace growth and reallocation thrash).
                    std::stable_sort(bins.begin(), bins.end(), [](const Bin& a, const Bin& b) {
                        return a.total > b.total;
                    });
                    ws_req = bins.empty() ? 0 : bins[0].total;
                }

                // Only retain warm workspaces for normal-length sequences (max_sl <= 512, ws_req <= 1024).
                // One-off giant sequences (S > 512) never pollute or cannibalize the warm cache.
                const bool allow_retain = (pend_max_sl <= 512 && ws_req <= 1024);
                const Eg2Model::WsGroupBytes want_g = m->want_ws_groups(ws_req, /*for_acc=*/true, eff_threads);
                const uint64_t need_bytes = want_g.total();
                Eg2Workspace* ws = nullptr;
                uint64_t reserved = need_bytes;
                to_delete.reserve(m->free_ws.size());
                if (allow_retain) {
                    uint64_t post_bytes = 0ULL;
                    ws = m->pop_free_ws_locked(ws_req, /*for_acc=*/true, want_g, &post_bytes);
                    if (ws) reserved = post_bytes;
                }
                if (!ws) ws = new Eg2Workspace();
                m->active_ws_bytes += reserved;
                m->evict_idle_locked(to_delete);
                const uint64_t tot = m->active_ws_bytes + m->cached_ws_bytes_sum;
                if (tot > m->peak_ws_bytes) m->peak_ws_bytes = tot;
                pack_lease = WsLease(m, ws, reserved, allow_retain);
            }
        }
        for (Eg2Workspace* d : to_delete) delete d;

        if (!oversized.empty()) {
            // Never split a single sequence across an attention boundary. Sort descending so the
            // largest oversized sequence runs first, using a dedicated budget-checked lease.
            std::stable_sort(oversized.begin(), oversized.end(), [&](int32_t a, int32_t b) {
                return seq_lens[a] > seq_lens[b];
            });
            const int max_over_sl = seq_lens[oversized[0]];
            {
                const bool over_retain = (max_over_sl <= 512);
                WsLease over_lease = m->acquire_ws_lease(max_over_sl, /*for_acc=*/true, over_retain, eff_threads);
                for (size_t oi = 0; oi < oversized.size(); ++oi) {
                    int32_t one_idx = oversized[oi];
                    int32_t one_len = seq_lens[one_idx];
                    const bool is_last = (oi + 1 == oversized.size());
                    const int rc = eg2_forward_packed_accfull_chunk(
                        m, over_lease, ropes, h_concat, orig_tok_offs,
                        &one_idx, &one_len, 1, one_len, one_len,
                        eff_dim, eff_threads, is_last, out_vecs
                    );
                    if (rc != 0) return rc;
                }
            }
            pending = std::move(packable);
            continue;
        }

        for (size_t bi = 0; bi < bins.size(); ++bi) {
            const auto& bin = bins[bi];
            const bool is_last = (bi + 1 == bins.size());
            const int rc = eg2_forward_packed_accfull_chunk(
                m, pack_lease, ropes, h_concat, orig_tok_offs,
                bin.orig_idx.data(), bin.lens.data(),
                static_cast<int>(bin.orig_idx.size()), bin.total, bin.max_l,
                eff_dim, eff_threads, is_last, out_vecs
            );
            if (rc != 0) return rc;
        }
        pending.clear();
    }
    return 0;
}

#endif // EG2_USE_ACCELERATE_AMX

} // namespace

extern "C" {

void eg2_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    if (g_eg2_in_parallel) {
        for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
        return;
    }
    Eg2PersistentPool* pool = eg2_get_pool(n_tasks - 1);
    pool->run(n_tasks, fn, ctx);
}

EG2_PUBLIC const char* eg2_cpu_active_isa_name(void) {
    return best_hw_vtable().name;
}

EG2_PUBLIC int eg2_cpu_probe_x86_isa(uint32_t* out_mask, uint32_t* out_xcr0) {
    std::call_once(g_hw_once, init_hw_isa);
    if (out_mask) *out_mask = g_hw_mask;
    if (out_xcr0) *out_xcr0 = g_hw_xcr0;
    return 0;
}

EG2_PUBLIC int eg2_cpu_default_threads(void) {
    return eg2_detect_threads();
}

EG2_PUBLIC void* eg2_cpu_model_create(
    int num_layers,
    int hidden_size,
    int intermediate_size,
    int num_q_heads,
    int embed_dim,
    float rms_norm_eps,
    const char* backend_name,
    const int32_t* layer_is_swa,
    const int32_t* layer_head_dim,
    const int32_t* layer_n_kv_heads,
    const int32_t* layer_sliding_window,
    const float* layer_rope_theta,
    const float* layer_scalars
) {
    if (num_layers <= 0 || hidden_size <= 0 || (hidden_size % 32) != 0 ||
        intermediate_size <= 0 || (intermediate_size % 32) != 0 ||
        num_q_heads <= 0 || embed_dim <= 0) {
        return nullptr;
    }
    Eg2TierVTable vt{};
    bool unblocked = false;
    const char* resolved_name = nullptr;
    if (!resolve_backend_vtable(backend_name, &vt, &unblocked, &resolved_name)) {
        return nullptr;
    }
    auto* m = new Eg2Model();
    m->L = num_layers;
    m->H = hidden_size;
    m->I = intermediate_size;
    m->num_q_heads = num_q_heads;
    m->E = embed_dim;
    m->eps = rms_norm_eps;
    m->vt = vt;
    m->unblocked = unblocked;
    m->is_neon_packed = (!unblocked && std::strcmp(resolved_name, "neon") == 0);
    m->backend_name = resolved_name;
    m->layers.resize(static_cast<size_t>(num_layers));
    m->max_k = std::max(hidden_size, intermediate_size);
    for (int li = 0; li < num_layers; ++li) {
        Eg2LayerWeights& ld = m->layers[static_cast<size_t>(li)];
        ld.is_swa = layer_is_swa[li] ? 1 : 0;
        ld.head_dim = layer_head_dim[li];
        ld.n_kv_heads = layer_n_kv_heads[li];
        ld.sliding_window = layer_sliding_window[li];
        ld.rope_theta = layer_rope_theta[li];
        ld.scalar = layer_scalars[li];
        if (ld.head_dim <= 0 || (ld.head_dim % 32) != 0 || ld.n_kv_heads <= 0 || (num_q_heads % ld.n_kv_heads) != 0) {
            delete m;
            return nullptr;
        }
        const int qkv_d = (num_q_heads + 2 * ld.n_kv_heads) * ld.head_dim;
        if (qkv_d > m->max_qkv) m->max_qkv = qkv_d;
        if (ld.head_dim > m->max_hd) m->max_hd = ld.head_dim;
        if (ld.n_kv_heads > m->max_kv) m->max_kv = ld.n_kv_heads;
        if (num_q_heads * ld.head_dim > m->max_k) m->max_k = num_q_heads * ld.head_dim;

        // Deduplicate RoPE table by (head_dim, rope_theta)
        int ridx = -1;
        for (size_t ri = 0; ri < m->rope_tables.size(); ++ri) {
            if (m->rope_tables[ri].head_dim == ld.head_dim && m->rope_tables[ri].theta == ld.rope_theta) {
                ridx = static_cast<int>(ri);
                break;
            }
        }
        if (ridx < 0) {
            RopeTable rt;
            rt.head_dim = ld.head_dim;
            rt.theta = ld.rope_theta;
            rt.get_for_len(512);
            ridx = static_cast<int>(m->rope_tables.size());
            m->rope_tables.push_back(std::move(rt));
        }
        ld.rope_idx = ridx;
    }
    const uint64_t f_per_tok =
        10ULL * static_cast<uint64_t>(m->H) +
        2ULL * static_cast<uint64_t>(m->L) * static_cast<uint64_t>(m->H) +
        static_cast<uint64_t>(m->max_qkv) +
        static_cast<uint64_t>(m->num_q_heads + 2 * m->max_kv) * static_cast<uint64_t>(m->max_hd) +
        static_cast<uint64_t>(m->num_q_heads) * static_cast<uint64_t>(m->max_hd) +
        3ULL * static_cast<uint64_t>(m->I) +
        static_cast<uint64_t>(m->num_q_heads);
    const uint64_t q_per_tok =
        2ULL * static_cast<uint64_t>(m->max_k) +
        static_cast<uint64_t>(m->max_k >> 5) * sizeof(float);
    m->ws_bytes_per_tok = f_per_tok * sizeof(float) + q_per_tok;
#if EG2_USE_ACCELERATE_AMX
    size_t max_lin = static_cast<size_t>((num_layers * hidden_size + 7) & ~7) * static_cast<size_t>(hidden_size);
    auto consider_lin = [&](int n, int k) {
        const size_t n_aligned = static_cast<size_t>((n + 7) & ~7);
        const size_t elems = n_aligned * static_cast<size_t>(k);
        if (elems > max_lin) max_lin = elems;
    };
    for (int li = 0; li < num_layers; ++li) {
        const Eg2LayerWeights& ld = m->layers[static_cast<size_t>(li)];
        const int qkv_n = (num_q_heads + 2 * ld.n_kv_heads) * ld.head_dim;
        const int o_k = num_q_heads * ld.head_dim;
        consider_lin(qkv_n, hidden_size);
        consider_lin(hidden_size, o_k);
        consider_lin(2 * intermediate_size, hidden_size);
        consider_lin(hidden_size, intermediate_size);
        consider_lin(hidden_size, hidden_size);
    }
    const size_t min_tile_elems = 8ULL * static_cast<size_t>(m->max_k);
    size_t want_acc = (max_lin < Eg2Model::kAccMaxBufFloats) ? max_lin : Eg2Model::kAccMaxBufFloats;
    if (want_acc < min_tile_elems) want_acc = min_tile_elems;
    m->acc_dequant_floats = want_acc;
#else
    m->acc_dequant_floats = 0;
#endif
    const int det_t = eg2_detect_threads();
    m->max_cached_ws = (det_t > 16) ? det_t : 16;
    return m;
}

EG2_PUBLIC void eg2_cpu_model_destroy(void* handle) {
    delete static_cast<Eg2Model*>(handle);
}

EG2_PUBLIC const char* eg2_cpu_model_backend_name(const void* handle) {
    const auto* m = static_cast<const Eg2Model*>(handle);
    return m ? m->backend_name : "";
}

EG2_PUBLIC uint64_t eg2_cpu_model_weight_bytes(const void* handle) {
    const auto* m = static_cast<const Eg2Model*>(handle);
    if (!m) return 0ULL;
    uint64_t total = m->ple_proj.weight_bytes();
    for (const auto& ld : m->layers) {
        total += ld.qkv.weight_bytes() + ld.o.weight_bytes() + ld.gu.weight_bytes()
               + ld.dn.weight_bytes() + ld.pg.weight_bytes() + ld.pp.weight_bytes();
    }
    return total;
}

EG2_PUBLIC uint64_t eg2_cpu_model_workspace_bytes(const void* handle) {
    const auto* m = static_cast<const Eg2Model*>(handle);
    return m ? m->cached_ws_bytes() : 0ULL;
}

EG2_PUBLIC uint64_t eg2_cpu_model_peak_workspace_bytes(const void* handle) {
    const auto* m = static_cast<const Eg2Model*>(handle);
    return m ? m->peak_ws_bytes_val() : 0ULL;
}

EG2_PUBLIC int eg2_cpu_amx_compiled(void) {
    return EG2_USE_ACCELERATE_AMX;
}

EG2_PUBLIC uint64_t eg2_cpu_acc_dequant_buf_bytes(void) {
#if EG2_USE_ACCELERATE_AMX
    return static_cast<uint64_t>(Eg2Model::kAccMaxBufFloats) * sizeof(float);
#else
    return 0ULL;
#endif
}

EG2_PUBLIC int eg2_cpu_model_set_global(
    void* handle,
    const float* ple_proj_f32,
    const float* ple_norm_f32,
    const float* final_norm_f32,
    const float* emb_proj_f32
) {
    auto* m = static_cast<Eg2Model*>(handle);
    if (!m || !ple_proj_f32 || !ple_norm_f32 || !final_norm_f32 || !emb_proj_f32) return -1;
    m->ple_proj.pack(ple_proj_f32, m->L * m->H, m->H, m->vt, m->unblocked);
    m->ple_norm.assign(ple_norm_f32, ple_norm_f32 + m->H);
    m->final_norm.assign(final_norm_f32, final_norm_f32 + m->H);
    m->emb_proj.assign(emb_proj_f32, emb_proj_f32 + static_cast<size_t>(m->E) * m->H);
    m->global_loaded = true;
    return 0;
}

EG2_PUBLIC int eg2_cpu_model_set_layer(
    void* handle,
    int li,
    const float* in_ln,
    const float* qkv_w,
    const float* qn,
    const float* kn,
    const float* o_w,
    const float* pa_ln,
    const float* pff_ln,
    const float* gu_w,
    const float* dn_w,
    const float* poff_ln,
    const float* pg_w,
    const float* pp_w,
    const float* pple_ln
) {
    auto* m = static_cast<Eg2Model*>(handle);
    if (!m || li < 0 || li >= m->L) return -1;
    Eg2LayerWeights& ld = m->layers[static_cast<size_t>(li)];
    const int qkv_n = (m->num_q_heads + 2 * ld.n_kv_heads) * ld.head_dim;
    const int o_k = m->num_q_heads * ld.head_dim;
    ld.in_ln.assign(in_ln, in_ln + m->H);
    ld.qn.assign(qn, qn + ld.head_dim);
    ld.kn.assign(kn, kn + ld.head_dim);
    ld.pa_ln.assign(pa_ln, pa_ln + m->H);
    ld.pff_ln.assign(pff_ln, pff_ln + m->H);
    ld.poff_ln.assign(poff_ln, poff_ln + m->H);
    ld.pple_ln.assign(pple_ln, pple_ln + m->H);
    ld.qkv.pack(qkv_w, qkv_n, m->H, m->vt, m->unblocked);
    ld.o.pack(o_w, m->H, o_k, m->vt, m->unblocked);
    ld.gu.pack(gu_w, 2 * m->I, m->H, m->vt, m->unblocked);
    ld.dn.pack(dn_w, m->H, m->I, m->vt, m->unblocked);
    ld.pg.pack(pg_w, m->H, m->H, m->vt, m->unblocked);
    ld.pp.pack(pp_w, m->H, m->H, m->vt, m->unblocked);
    ld.loaded = true;
    return 0;
}

// Flat FP16 binary bundle loader for cross-architecture / Rosetta 2 standalone C++ verification.
// Header: magic[8]="EG2F16v1", int32 L,H,I,n_q,E, float eps,
//   per-layer meta (L * (int32 is_swa, hd, n_kv, sw, float theta, scalar)),
//   then raw uint16 FP16 tensors: ple_proj, ple_norm, final_norm, emb_proj,
//   then per-layer: in_ln, qkv, qn, kn, o, pa_ln, pff_ln, gu, dn, poff_ln, pg, pp, pple_ln.
EG2_PUBLIC void* eg2_cpu_model_load_f16_bundle(const char* path, const char* backend_name) {
    if (!path) return nullptr;
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) return nullptr;
    char magic[8];
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "EG2F16v1", 8) != 0) {
        std::fclose(fp);
        return nullptr;
    }
    int32_t hdr[5];
    float eps = 1e-6f;
    if (std::fread(hdr, sizeof(int32_t), 5, fp) != 5 || std::fread(&eps, sizeof(float), 1, fp) != 1) {
        std::fclose(fp);
        return nullptr;
    }
    const int L = hdr[0], H = hdr[1], I = hdr[2], n_q = hdr[3], E = hdr[4];
    std::vector<int32_t> is_swa(L), hd(L), n_kv(L), sw(L);
    std::vector<float> theta(L), scalars(L);
    for (int li = 0; li < L; ++li) {
        int32_t lm[4];
        float lf[2];
        if (std::fread(lm, sizeof(int32_t), 4, fp) != 4 || std::fread(lf, sizeof(float), 2, fp) != 2) {
            std::fclose(fp);
            return nullptr;
        }
        is_swa[li] = lm[0]; hd[li] = lm[1]; n_kv[li] = lm[2]; sw[li] = lm[3];
        theta[li] = lf[0]; scalars[li] = lf[1];
    }
    void* handle = eg2_cpu_model_create(
        L, H, I, n_q, E, eps, backend_name,
        is_swa.data(), hd.data(), n_kv.data(), sw.data(), theta.data(), scalars.data()
    );
    if (!handle) {
        std::fclose(fp);
        return nullptr;
    }
    std::vector<float> ple_proj, ple_norm, final_norm, emb_proj;
    if (!read_f16_vec(fp, static_cast<size_t>(L) * H * H, ple_proj) ||
        !read_f16_vec(fp, static_cast<size_t>(H), ple_norm) ||
        !read_f16_vec(fp, static_cast<size_t>(H), final_norm) ||
        !read_f16_vec(fp, static_cast<size_t>(E) * H, emb_proj)) {
        eg2_cpu_model_destroy(handle);
        std::fclose(fp);
        return nullptr;
    }
    eg2_cpu_model_set_global(handle, ple_proj.data(), ple_norm.data(), final_norm.data(), emb_proj.data());
    ple_proj.clear(); ple_proj.shrink_to_fit();

    std::vector<float> in_ln, qkv, qn, kn, o, pa_ln, pff_ln, gu, dn, poff_ln, pg, pp, pple_ln;
    for (int li = 0; li < L; ++li) {
        const size_t qkv_n = static_cast<size_t>(n_q + 2 * n_kv[li]) * hd[li];
        const size_t o_k = static_cast<size_t>(n_q) * hd[li];
        if (!read_f16_vec(fp, static_cast<size_t>(H), in_ln) ||
            !read_f16_vec(fp, qkv_n * H, qkv) ||
            !read_f16_vec(fp, static_cast<size_t>(hd[li]), qn) ||
            !read_f16_vec(fp, static_cast<size_t>(hd[li]), kn) ||
            !read_f16_vec(fp, static_cast<size_t>(H) * o_k, o) ||
            !read_f16_vec(fp, static_cast<size_t>(H), pa_ln) ||
            !read_f16_vec(fp, static_cast<size_t>(H), pff_ln) ||
            !read_f16_vec(fp, static_cast<size_t>(2 * I) * H, gu) ||
            !read_f16_vec(fp, static_cast<size_t>(H) * I, dn) ||
            !read_f16_vec(fp, static_cast<size_t>(H), poff_ln) ||
            !read_f16_vec(fp, static_cast<size_t>(H) * H, pg) ||
            !read_f16_vec(fp, static_cast<size_t>(H) * H, pp) ||
            !read_f16_vec(fp, static_cast<size_t>(H), pple_ln)) {
            eg2_cpu_model_destroy(handle);
            std::fclose(fp);
            return nullptr;
        }
        eg2_cpu_model_set_layer(
            handle, li, in_ln.data(), qkv.data(), qn.data(), kn.data(), o.data(),
            pa_ln.data(), pff_ln.data(), gu.data(), dn.data(), poff_ln.data(),
            pg.data(), pp.data(), pple_ln.data()
        );
    }
    std::fclose(fp);
    return handle;
}

EG2_PUBLIC int eg2_cpu_model_forward_hidden(
    void* handle,
    const float* h_in,
    int seq_len,
    int out_dim,
    int n_threads,
    float* out_vec
) {
    auto* m = static_cast<Eg2Model*>(handle);
    if (!m || !h_in || !out_vec || seq_len <= 0 || !m->global_loaded || !m->layers_loaded()) return -1;
    const int eff_dim = (out_dim <= 0 || out_dim > m->E) ? m->E : out_dim;
    int eff_threads = (n_threads > 0) ? n_threads : eg2_detect_threads();
    if (eff_threads > 64) eff_threads = 64;
    std::vector<std::shared_ptr<const RopeBuf>> ropes;
    m->snapshot_ropes(seq_len, ropes);
#if EG2_USE_ACCELERATE_AMX
    if (!g_eg2_in_parallel && eg2_should_use_accfull(m, 1, static_cast<size_t>(seq_len), seq_len, eff_threads)) {
        const int32_t one_len = seq_len;
        const size_t one_off = 0;
        return eg2_forward_accfull_batch(
            m, ropes.data(), h_in, &one_off, &one_len, 1,
            static_cast<size_t>(seq_len), seq_len, eff_dim, eff_threads, out_vec
        );
    }
#endif
    WsLease lease = m->acquire_ws_lease(seq_len, /*for_acc=*/false, /*allow_retain=*/(seq_len <= 512), 1);
    const int rc = eg2_forward_hidden_with_ws(m, lease.ws, ropes.data(), h_in, seq_len, eff_dim, eff_threads, out_vec);
    m->update_ws_actual(lease.ws, &lease.reserved_bytes);
    return rc;
}

EG2_PUBLIC int eg2_cpu_model_forward_hidden_batch(
    void* handle,
    const float* h_concat,
    const int32_t* seq_lens,
    int n_seqs,
    int out_dim,
    int n_threads,
    float* out_vecs
) {
    auto* m = static_cast<Eg2Model*>(handle);
    if (!m || n_seqs < 0 || !m->global_loaded || !m->layers_loaded()) return -1;
    if (n_seqs == 0) return 0;
    if (!h_concat || !seq_lens || !out_vecs) return -1;
    const int eff_dim = (out_dim <= 0 || out_dim > m->E) ? m->E : out_dim;

    // Zero-overhead B=1 fast path: identical to single-sequence forward_hidden.
    if (n_seqs == 1) {
        return eg2_cpu_model_forward_hidden(handle, h_concat, seq_lens[0], eff_dim, n_threads, out_vecs);
    }

    std::vector<size_t> tok_offs(static_cast<size_t>(n_seqs));
    size_t tot_toks = 0;
    int max_s = 0;
    for (int i = 0; i < n_seqs; ++i) {
        const int sl = seq_lens[i];
        if (sl <= 0) return -1;
        tok_offs[static_cast<size_t>(i)] = tot_toks;
        tot_toks += static_cast<size_t>(sl);
        if (sl > max_s) max_s = sl;
    }

    int eff_threads = (n_threads > 0) ? n_threads : eg2_detect_threads();
    if (eff_threads > 64) eff_threads = 64;
    std::vector<std::shared_ptr<const RopeBuf>> ropes;
    m->snapshot_ropes(max_s, ropes);

#if EG2_USE_ACCELERATE_AMX
    if (!g_eg2_in_parallel && eg2_should_use_accfull(m, n_seqs, tot_toks, max_s, eff_threads)) {
        return eg2_forward_accfull_batch(
            m, ropes.data(), h_concat, tok_offs.data(), seq_lens, n_seqs,
            tot_toks, max_s, eff_dim, eff_threads, out_vecs
        );
    }
#endif

    const size_t H = static_cast<size_t>(m->H);
    const size_t E_eff = static_cast<size_t>(eff_dim);

    if (eff_threads <= 1 || g_eg2_in_parallel) {
        WsLease lease = m->acquire_ws_lease(max_s, /*for_acc=*/false, /*allow_retain=*/(max_s <= 512), 1);
        for (int i = 0; i < n_seqs; ++i) {
            const int rc = eg2_forward_hidden_with_ws(
                m,
                lease.ws,
                ropes.data(),
                h_concat + tok_offs[static_cast<size_t>(i)] * H,
                seq_lens[i],
                eff_dim,
                1,
                out_vecs + static_cast<size_t>(i) * E_eff
            );
            if (rc != 0) return rc;
        }
        m->update_ws_actual(lease.ws, &lease.reserved_bytes);
        return 0;
    }

    // Sort sequence indices descending by length (LPT order) for optimal SeqPar load balancing
    // and prefix/suffix straggler separation.
    std::vector<int> order(static_cast<size_t>(n_seqs));
    for (int i = 0; i < n_seqs; ++i) order[static_cast<size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (seq_lens[a] != seq_lens[b]) return seq_lens[a] > seq_lens[b];
        return a < b;
    });

    // Hard concurrent scratch budget for SeqPar (strictly <= 256 MiB across active workers).
    // Cap candidate Phase-2 worker count per s_head so 64-core hosts never exceed the budget
    // and short suffixes are not over-constrained when rem < eff_threads.
    constexpr uint64_t kSeqParScratchBudgetBytes = Eg2Model::kMaxRetainedWsBytes;
    const uint64_t per_tok = (m->ws_bytes_per_tok > 0ULL) ? m->ws_bytes_per_tok : 1ULL;
    const uint64_t ws_fixed = static_cast<uint64_t>(m->H + m->E) * sizeof(float);

    // Exact O(n_seqs) prefix (intra-seq MT) + suffix (inter-seq SeqPar) split optimizer:
    //   - Peels long stragglers and small-B/large-S batches onto all eff_threads (zero regression).
    //   - Dispatches balanced/short/medium suffixes via 1-barrier SeqPar (0 inner barriers).
    auto est_t1 = [](int s) -> double {
        const double sd = static_cast<double>(s);
        return 1.0 + sd + (sd * sd) * (1.0 / 512.0);
    };
    const int eff_p = (eff_threads < 8) ? eff_threads : 8;
    const double mt_scale = 0.12 + 0.88 / static_cast<double>(eff_p);
    const double barrier_tax = 0.45 * static_cast<double>(eff_threads - 1);
    auto est_tmt = [&](int s) -> double {
        return barrier_tax + est_t1(s) * mt_scale;
    };

    std::vector<double> suffix_t1(static_cast<size_t>(n_seqs) + 1, 0.0);
    for (int k = n_seqs - 1; k >= 0; --k) {
        suffix_t1[static_cast<size_t>(k)] =
            suffix_t1[static_cast<size_t>(k + 1)] + est_t1(seq_lens[order[static_cast<size_t>(k)]]);
    }

    int best_split = n_seqs; // default: all sequences run intra-sequence MT
    int best_nt_sp = 0;
    double best_cost = 0.0;
    for (int k = 0; k < n_seqs; ++k) {
        best_cost += est_tmt(seq_lens[order[static_cast<size_t>(k)]]);
    }

    double prefix_mt = 0.0;
    for (int split = 0; split <= n_seqs - 2; ++split) {
        const int s_head = seq_lens[order[static_cast<size_t>(split)]];
        if (s_head <= 256) {
            const uint64_t ws_one = per_tok * static_cast<uint64_t>(s_head) + ws_fixed;
            const uint64_t nt_mem = (ws_one > 0ULL) ? (kSeqParScratchBudgetBytes / ws_one) : 64ULL;
            if (nt_mem >= 2ULL) {
                const int rem = n_seqs - split;
                int nt_sp = (eff_threads < rem) ? eff_threads : rem;
                if (static_cast<uint64_t>(nt_sp) > nt_mem) {
                    nt_sp = static_cast<int>(nt_mem);
                }
                const double max_item = est_t1(s_head);
                const double avg_load = suffix_t1[static_cast<size_t>(split)] / static_cast<double>(nt_sp);
                const double seqpar_makespan = (max_item > avg_load ? max_item : avg_load) * 1.08;
                const double total_cost = prefix_mt + seqpar_makespan;
                if (total_cost < best_cost) {
                    best_cost = total_cost;
                    best_split = split;
                    best_nt_sp = nt_sp;
                }
            }
        }
        prefix_mt += est_tmt(s_head);
    }

    // Phase 1: Stragglers / long sequences / small-B fallback -> full intra-sequence MT
    if (best_split > 0) {
        const int max_p1_s = seq_lens[order[0]];
        WsLease mt_lease = m->acquire_ws_lease(max_p1_s, /*for_acc=*/false, /*allow_retain=*/(max_p1_s <= 512), 1);
        for (int k = 0; k < best_split; ++k) {
            const int idx = order[static_cast<size_t>(k)];
            const int rc = eg2_forward_hidden_with_ws(
                m,
                mt_lease.ws,
                ropes.data(),
                h_concat + tok_offs[static_cast<size_t>(idx)] * H,
                seq_lens[idx],
                eff_dim,
                eff_threads,
                out_vecs + static_cast<size_t>(idx) * E_eff
            );
            if (rc != 0) return rc;
        }
        m->update_ws_actual(mt_lease.ws, &mt_lease.reserved_bytes);
    }

    // Phase 2: Balanced/short/medium suffix -> 1-barrier dynamic LPT sequence-parallel dispatch
    const int n_sp = n_seqs - best_split;
    if (n_sp > 0) {
        const int want_nt = (best_nt_sp >= 2) ? best_nt_sp : ((eff_threads < n_sp) ? eff_threads : n_sp);
        const int s_head = seq_lens[order[static_cast<size_t>(best_split)]];
        std::vector<WsLease> sp_leases;
        m->acquire_seqpar_leases(want_nt, s_head, sp_leases);
        const int nt_sp = static_cast<int>(sp_leases.size());
        SeqParBatchCtx ctx(
            m,
            ropes.data(),
            h_concat,
            tok_offs.data(),
            seq_lens,
            order.data() + best_split,
            sp_leases.data(),
            n_sp,
            eff_dim,
            out_vecs
        );
        eg2_dispatch_parallel_for(nt_sp, seq_par_batch_worker, &ctx);
        for (WsLease& ls : sp_leases) {
            m->update_ws_actual(ls.ws, &ls.reserved_bytes);
        }
        const int err = ctx.err.load(std::memory_order_relaxed);
        if (err != 0) return err;
    }
    return 0;
}

} // extern "C"
"""


# ---------------------------------------------------------------------------
# Multi-ISA x86_64 & ARM64 shared library builders (NFS-safe atomic caching)
# ---------------------------------------------------------------------------

def _bind_eg2_lib_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.eg2_cpu_active_isa_name.argtypes = []
    lib.eg2_cpu_active_isa_name.restype = ctypes.c_char_p

    lib.eg2_cpu_probe_x86_isa.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
    lib.eg2_cpu_probe_x86_isa.restype = ctypes.c_int

    lib.eg2_cpu_default_threads.argtypes = []
    lib.eg2_cpu_default_threads.restype = ctypes.c_int

    lib.eg2_cpu_model_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.eg2_cpu_model_create.restype = ctypes.c_void_p

    lib.eg2_cpu_model_destroy.argtypes = [ctypes.c_void_p]
    lib.eg2_cpu_model_destroy.restype = None

    lib.eg2_cpu_model_backend_name.argtypes = [ctypes.c_void_p]
    lib.eg2_cpu_model_backend_name.restype = ctypes.c_char_p

    lib.eg2_cpu_model_weight_bytes.argtypes = [ctypes.c_void_p]
    lib.eg2_cpu_model_weight_bytes.restype = ctypes.c_uint64

    lib.eg2_cpu_model_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.eg2_cpu_model_workspace_bytes.restype = ctypes.c_uint64

    lib.eg2_cpu_model_peak_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.eg2_cpu_model_peak_workspace_bytes.restype = ctypes.c_uint64

    lib.eg2_cpu_amx_compiled.argtypes = []
    lib.eg2_cpu_amx_compiled.restype = ctypes.c_int

    lib.eg2_cpu_acc_dequant_buf_bytes.argtypes = []
    lib.eg2_cpu_acc_dequant_buf_bytes.restype = ctypes.c_uint64

    lib.eg2_cpu_model_set_global.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.eg2_cpu_model_set_global.restype = ctypes.c_int

    lib.eg2_cpu_model_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.eg2_cpu_model_set_layer.restype = ctypes.c_int

    lib.eg2_cpu_model_load_f16_bundle.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.eg2_cpu_model_load_f16_bundle.restype = ctypes.c_void_p

    lib.eg2_cpu_model_forward_hidden.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.eg2_cpu_model_forward_hidden.restype = ctypes.c_int

    lib.eg2_cpu_model_forward_hidden_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.eg2_cpu_model_forward_hidden_batch.restype = ctypes.c_int
    return lib


def build_multi_isa_x86_eg2_shared_lib(
    *,
    cache_dir: Path | str | None = None,
    cxx: str | None = None,
    system: str | None = None,
    arch: str = "x86_64",
    extra_flags: Sequence[str] | None = None,
    load: bool = True,
) -> tuple[Path, ctypes.CDLL | None]:
    """Build (cached) a single runtime-dispatched multi-ISA x86_64 EG2 shared library.

    Compiles baseline ``-mno-avx`` engine+dispatcher (``eg2_engine.o``) plus isolated,
    hidden-visibility, zero-COMDAT tier objects (``portable_cpp``, ``avx2``, ``avx512_vnni``).
    """
    cxx_path = cxx or _find_cxx_compiler()
    if not cxx_path:
        raise RuntimeError("No C++17 compiler found (checked FAST_SILICON_CXX, clang++, g++, c++)")
    sys_name = system or platform.system()
    arch_name = str(arch).lower()
    if arch_name not in ("x86_64", "amd64"):
        raise ValueError(f"build_multi_isa_x86_eg2_shared_lib requires x86_64/amd64, got {arch!r}")

    extra_list = list(extra_flags) if extra_flags else []
    compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)

    eng_flags = [
        *eg2_compile_flags("portable_cpp", shared=False, system=sys_name, arch=arch_name),
        "-c",
        "-fPIC",
        "-fvisibility=hidden",
        "-DEG2_MULTI_ISA_X86=1",
        *extra_list,
    ]
    tier_flags: dict[str, list[str]] = {}
    for tier in EG2_X86_TIERS:
        tier_flags[tier] = [
            *eg2_compile_flags(tier, shared=False, system=sys_name, arch=arch_name),
            "-c",
            "-fPIC",
            "-fvisibility=hidden",
            f"-DEG2_TIER_PREFIX=eg2_tier_{tier}_",
            *extra_list,
        ]
    link_flags: list[str] = ["-shared"] if sys_name != "Darwin" else ["-dynamiclib", "-arch", "x86_64"]
    if sys_name == "Linux":
        link_flags.append("-pthread")

    hasher = hashlib.sha256()
    hasher.update(
        f"eg2_multi_x86_v4|{sys_name}|{arch_name}|{compiler_abi}|{' '.join(eng_flags)}|{' '.join(link_flags)}".encode()
    )
    for tier in EG2_X86_TIERS:
        hasher.update(f"|{tier}:{' '.join(tier_flags[tier])}".encode())
    hasher.update(_EG2_ENGINE_CPP_SOURCE.encode("utf-8"))
    hasher.update(_EG2_TIER_CPP_SOURCE.encode("utf-8"))
    digest = hasher.hexdigest()[:12]

    resolved_cache = _default_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    lib_path = resolved_cache / f"libfast_eg2_query_multi_x86_{sys_name.lower()}_{arch_name}_{compiler_tag}_{digest}{ext}"

    if not lib_path.is_file():
        with tempfile.TemporaryDirectory(prefix=f".tmp_eg2_x86_{os.getpid()}_", dir=str(resolved_cache)) as td:
            tmp_dir = Path(td)
            eng_src = tmp_dir / "eg2_engine.cpp"
            tier_src = tmp_dir / "eg2_tier.cpp"
            eng_src.write_text(_EG2_ENGINE_CPP_SOURCE, encoding="utf-8")
            tier_src.write_text(_EG2_TIER_CPP_SOURCE, encoding="utf-8")

            jobs: list[tuple[list[str], Path, Path]] = [
                (eng_flags, eng_src, tmp_dir / "eg2_engine.o"),
                *[(tier_flags[t], tier_src, tmp_dir / f"eg2_tier_{t}.o") for t in EG2_X86_TIERS],
            ]

            def _compile_one(job: tuple[list[str], Path, Path]) -> Path:
                cflags, src_p, obj_p = job
                proc = subprocess.run(
                    [cxx_path, *cflags, str(src_p), "-o", str(obj_p)],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Failed to compile {obj_p.name}:\n{proc.stderr}")
                return obj_p

            with ThreadPoolExecutor(max_workers=min(len(jobs), max(1, int(os.cpu_count() or 2)))) as ex:
                obj_paths = list(ex.map(_compile_one, jobs))

            tmp_lib = resolved_cache / f".tmp_eg2_x86_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
            link_id = (
                [f"-Wl,-install_name,{lib_path}"]
                if sys_name == "Darwin"
                else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
            )
            try:
                proc = subprocess.run(
                    [cxx_path, *link_flags, *link_id, *[str(p) for p in obj_paths], "-o", str(tmp_lib)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Failed to link {lib_path.name}:\n{proc.stderr}")
                os.replace(tmp_lib, lib_path)
            finally:
                tmp_lib.unlink(missing_ok=True)

    if not load:
        return lib_path, None
    return lib_path, _bind_eg2_lib_argtypes(ctypes.CDLL(str(lib_path)))


def build_arm64_eg2_shared_lib(
    *,
    cache_dir: Path | str | None = None,
    cxx: str | None = None,
    system: str | None = None,
    arch: str = "arm64",
    enable_neon: bool = True,
    extra_flags: Sequence[str] | None = None,
    load: bool = True,
) -> tuple[Path, ctypes.CDLL | None]:
    """Build (cached) an ARM64 (or portable) EG2 shared library with ``neon`` + ``portable_cpp`` + ``unblocked_q8``."""
    cxx_path = cxx or _find_cxx_compiler()
    if not cxx_path:
        raise RuntimeError("No C++17 compiler found (checked FAST_SILICON_CXX, clang++, g++, c++)")
    sys_name = system or platform.system()
    arch_name = str(arch).lower()
    extra_list = list(extra_flags) if extra_flags else []
    compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)

    has_neon = bool(enable_neon) and arch_name in ("arm64", "aarch64")
    disable_acc = any(
        f == "-DEG2_DISABLE_ACCELERATE"
        or (f.startswith("-DEG2_DISABLE_ACCELERATE=") and f != "-DEG2_DISABLE_ACCELERATE=0")
        for f in extra_list
    )
    use_accelerate = (sys.platform == "darwin") and (sys_name == "Darwin") and has_neon and (not disable_acc)
    eng_tier = "neon" if has_neon else "portable_cpp"
    eng_flags = [
        *eg2_compile_flags(eng_tier, shared=False, system=sys_name, arch=arch_name),
        "-c",
        "-fPIC",
        "-fvisibility=hidden",
        f"-DEG2_HAS_NEON_TIER={1 if has_neon else 0}",
        *(["-DACCELERATE_NEW_LAPACK"] if use_accelerate else []),
        *extra_list,
    ]
    port_flags = [
        *eg2_compile_flags("portable_cpp", shared=False, system=sys_name, arch=arch_name),
        "-c",
        "-fPIC",
        "-fvisibility=hidden",
        "-DEG2_TIER_PREFIX=eg2_tier_portable_cpp_",
        *extra_list,
    ]
    neon_flags = [
        *eg2_compile_flags("neon", shared=False, system=sys_name, arch=arch_name),
        "-c",
        "-fPIC",
        "-fvisibility=hidden",
        "-DEG2_TIER_PREFIX=eg2_tier_neon_",
        *extra_list,
    ]

    link_flags: list[str] = ["-shared"] if sys_name != "Darwin" else ["-dynamiclib", "-arch", "arm64"]
    if use_accelerate:
        link_flags.extend(["-framework", "Accelerate"])
    if sys_name == "Linux":
        link_flags.append("-pthread")

    hasher = hashlib.sha256()
    hasher.update(
        f"eg2_arm64_v4|{sys_name}|{arch_name}|{has_neon}|{use_accelerate}|{compiler_abi}|{' '.join(eng_flags)}|{' '.join(port_flags)}|{' '.join(neon_flags)}|{' '.join(link_flags)}".encode()
    )
    hasher.update(_EG2_ENGINE_CPP_SOURCE.encode("utf-8"))
    hasher.update(_EG2_TIER_CPP_SOURCE.encode("utf-8"))
    digest = hasher.hexdigest()[:12]

    resolved_cache = _default_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    lib_path = resolved_cache / f"libfast_eg2_query_{sys_name.lower()}_{arch_name}_{compiler_tag}_{digest}{ext}"

    if not lib_path.is_file():
        with tempfile.TemporaryDirectory(prefix=f".tmp_eg2_arm_{os.getpid()}_", dir=str(resolved_cache)) as td:
            tmp_dir = Path(td)
            eng_src = tmp_dir / "eg2_engine.cpp"
            tier_src = tmp_dir / "eg2_tier.cpp"
            eng_src.write_text(_EG2_ENGINE_CPP_SOURCE, encoding="utf-8")
            tier_src.write_text(_EG2_TIER_CPP_SOURCE, encoding="utf-8")

            jobs: list[tuple[list[str], Path, Path]] = [
                (eng_flags, eng_src, tmp_dir / "eg2_engine.o"),
                (port_flags, tier_src, tmp_dir / "eg2_tier_portable_cpp.o"),
            ]
            if has_neon:
                jobs.append((neon_flags, tier_src, tmp_dir / "eg2_tier_neon.o"))

            def _compile_one(job: tuple[list[str], Path, Path]) -> Path:
                cflags, src_p, obj_p = job
                proc = subprocess.run(
                    [cxx_path, *cflags, str(src_p), "-o", str(obj_p)],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Failed to compile {obj_p.name}:\n{proc.stderr}")
                return obj_p

            with ThreadPoolExecutor(max_workers=min(len(jobs), max(1, int(os.cpu_count() or 2)))) as ex:
                obj_paths = list(ex.map(_compile_one, jobs))

            tmp_lib = resolved_cache / f".tmp_eg2_arm_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
            link_id = (
                [f"-Wl,-install_name,{lib_path}"]
                if sys_name == "Darwin"
                else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
            )
            try:
                proc = subprocess.run(
                    [cxx_path, *link_flags, *link_id, *[str(p) for p in obj_paths], "-o", str(tmp_lib)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Failed to link {lib_path.name}:\n{proc.stderr}")
                os.replace(tmp_lib, lib_path)
            finally:
                tmp_lib.unlink(missing_ok=True)

    if not load:
        return lib_path, None
    return lib_path, _bind_eg2_lib_argtypes(ctypes.CDLL(str(lib_path)))


def get_eg2_native_lib(*, cache_dir: Path | str | None = None) -> ctypes.CDLL:
    """Return the cached host native C++17 EG2 shared library."""
    sys_name = platform.system()
    arch_name = platform.machine().lower()
    cache_key = (sys_name, arch_name, str(cache_dir or ""))
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if arch_name in ("x86_64", "amd64"):
            _, lib = build_multi_isa_x86_eg2_shared_lib(cache_dir=cache_dir, load=True)
        else:
            isa = detect_cpu_isa()
            _, lib = build_arm64_eg2_shared_lib(
                cache_dir=cache_dir,
                arch=arch_name,
                enable_neon=bool(isa.get("arm_dotprod", False)),
                load=True,
            )
        assert lib is not None
        _LIB_CACHE[cache_key] = lib
        return lib


# ---------------------------------------------------------------------------
# Weight extraction helpers + FP16 binary bundle export (for Rosetta / C++)
# ---------------------------------------------------------------------------

def _squeeze_2d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 4 and a.shape[2] == 1 and a.shape[3] == 1:
        a = a[:, :, 0, 0]
    if a.ndim != 2:
        raise ValueError(f"Expected 2D (or 4D 1x1 conv) weight, got shape {arr.shape}")
    return np.ascontiguousarray(a, dtype=np.float32)


def _squeeze_1d(arr: np.ndarray, expected_len: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    if a.size != expected_len:
        raise ValueError(f"Expected 1D tensor of length {expected_len}, got shape {arr.shape}")
    return np.ascontiguousarray(a, dtype=np.float32)


def _infer_config_from_npz(z: Any, *, num_layers: int | None = None, full_layers: Sequence[int] | None = None) -> Eg2ModelConfig:
    ple_shape = z["ple_proj"].shape
    H = int(ple_shape[1])
    total_layers = int(ple_shape[0]) // H
    L = total_layers if num_layers is None else int(num_layers)
    if L <= 0 or L > total_layers:
        raise ValueError(f"Requested num_layers={L} outside [1, {total_layers}]")
    E = int(z["emb_proj"].shape[0])
    I = int(z["l0_dn"].shape[1])
    eff_full = set(full_layers) if full_layers is not None else None
    layer_cfgs: list[Eg2LayerConfig] = []
    for li in range(L):
        qn_len = int(np.asarray(z[f"l{li}_qn"]).size)
        qkv_n = int(z[f"l{li}_qkv"].shape[0])
        o_k = int(z[f"l{li}_o"].shape[1])
        n_q = o_k // qn_len
        n_kv = (qkv_n // qn_len - n_q) // 2
        if eff_full is not None:
            is_swa = li not in eff_full
        else:
            is_swa = (n_kv > 1) and (not (L == EG2_NUM_LAYERS and li in EG2_FULL_LAYERS_24))
        layer_cfgs.append(
            Eg2LayerConfig(
                is_swa=is_swa,
                head_dim=qn_len,
                n_kv_heads=n_kv,
                rope_theta=10000.0 if is_swa else 1000000.0,
                sliding_window=EG2_SLIDING_WINDOW if is_swa else 0,
            )
        )
    return Eg2ModelConfig(
        num_layers=L,
        hidden_size=H,
        intermediate_size=I,
        num_q_heads=int(z["l0_o"].shape[1]) // int(np.asarray(z["l0_qn"]).size),
        embed_dim=E,
        rms_norm_eps=EG2_RMS_NORM_EPS,
        layers=tuple(layer_cfgs),
    )


def export_npz_to_f16_bundle(
    weights_npz: str | Path,
    out_path: str | Path,
    *,
    num_layers: int | None = None,
) -> Eg2ModelConfig:
    """Export an ``embeddinggemma_2_f16.npz`` archive into a flat FP16 binary bundle readable by C++."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with np.load(weights_npz) as z:
        cfg = _infer_config_from_npz(z, num_layers=num_layers)
        L, H, I, n_q, E = cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.embed_dim
        with out_p.open("wb") as fp:
            fp.write(b"EG2F16v1")
            fp.write(struct.pack("<5if", L, H, I, n_q, E, cfg.rms_norm_eps))
            for li, lcfg in enumerate(cfg.layers):
                sc = float(np.asarray(z[f"l{li}_scalar"], dtype=np.float32).reshape(-1)[0])
                fp.write(
                    struct.pack(
                        "<4iff",
                        1 if lcfg.is_swa else 0,
                        lcfg.head_dim,
                        lcfg.n_kv_heads,
                        lcfg.sliding_window,
                        lcfg.rope_theta,
                        sc,
                    )
                )

            def _write_f16(arr: np.ndarray) -> None:
                a = np.ascontiguousarray(arr, dtype=np.dtype("<f2"))
                fp.write(a.tobytes())

            ple_proj = z["ple_proj"]
            if ple_proj.ndim == 4:
                ple_proj = ple_proj[:, :, 0, 0]
            _write_f16(ple_proj[: L * H, :H])
            _write_f16(np.asarray(z["ple_norm"]).reshape(H))
            _write_f16(np.asarray(z["final_norm"]).reshape(H))
            emb_proj = z["emb_proj"]
            if emb_proj.ndim == 4:
                emb_proj = emb_proj[:, :, 0, 0]
            _write_f16(emb_proj[:E, :H])

            for li, lcfg in enumerate(cfg.layers):
                q = f"l{li}_"
                _write_f16(np.asarray(z[q + "in_ln"]).reshape(H))
                _write_f16(_squeeze_2d(z[q + "qkv"]))
                _write_f16(np.asarray(z[q + "qn"]).reshape(lcfg.head_dim))
                _write_f16(np.asarray(z[q + "kn"]).reshape(lcfg.head_dim))
                _write_f16(_squeeze_2d(z[q + "o"]))
                _write_f16(np.asarray(z[q + "pa_ln"]).reshape(H))
                _write_f16(np.asarray(z[q + "pff_ln"]).reshape(H))
                _write_f16(_squeeze_2d(z[q + "gu"]))
                _write_f16(_squeeze_2d(z[q + "dn"]))
                _write_f16(np.asarray(z[q + "poff_ln"]).reshape(H))
                _write_f16(_squeeze_2d(z[q + "pg"]))
                _write_f16(_squeeze_2d(z[q + "pp"]))
                _write_f16(np.asarray(z[q + "pple_ln"]).reshape(H))
    return cfg


# ---------------------------------------------------------------------------
# Python C++17 Q8_0 Query Encoder
# ---------------------------------------------------------------------------

class Eg2CpuQueryEncoder:
    """Multi-ISA C++17 Q8_0 tiled query encoder for EmbeddingGemma-2 & L-layer students."""

    def __init__(
        self,
        config: Eg2ModelConfig,
        *,
        backend: Eg2BackendMode = "auto",
        n_threads: int = 0,
        embed_tokens_f16: np.ndarray | None = None,
        embed_i8_mmap: tuple[np.ndarray, np.ndarray, float] | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.config = config
        self._lib = get_eg2_native_lib(cache_dir=cache_dir)
        self._n_threads = int(n_threads)
        self._embed_f16 = embed_tokens_f16
        self._embed_i8_mmap = embed_i8_mmap
        self._handle: int = 0

        resolved = resolve_eg2_backend(backend)
        L = config.num_layers
        is_swa = np.asarray([1 if lc.is_swa else 0 for lc in config.layers], dtype=np.int32)
        hds = np.asarray([lc.head_dim for lc in config.layers], dtype=np.int32)
        nkvs = np.asarray([lc.n_kv_heads for lc in config.layers], dtype=np.int32)
        sws = np.asarray([lc.sliding_window for lc in config.layers], dtype=np.int32)
        thetas = np.asarray([lc.rope_theta for lc in config.layers], dtype=np.float32)
        scalars = np.ones((L,), dtype=np.float32)

        self._init_args = (is_swa, hds, nkvs, sws, thetas, scalars)
        self._requested_backend = resolved

    def _create_native_handle(self, scalars: np.ndarray) -> None:
        is_swa, hds, nkvs, sws, thetas, _ = self._init_args
        sc_arr = np.ascontiguousarray(scalars, dtype=np.float32)
        h = self._lib.eg2_cpu_model_create(
            self.config.num_layers,
            self.config.hidden_size,
            self.config.intermediate_size,
            self.config.num_q_heads,
            self.config.embed_dim,
            float(self.config.rms_norm_eps),
            self._requested_backend.encode("ascii"),
            is_swa.ctypes.data,
            hds.ctypes.data,
            nkvs.ctypes.data,
            sws.ctypes.data,
            thetas.ctypes.data,
            sc_arr.ctypes.data,
        )
        if not h:
            raise RuntimeError(
                f"Failed to initialize Eg2CpuQueryEncoder with backend={self._requested_backend!r}"
            )
        self._handle = int(h)

    @property
    def backend(self) -> str:
        if not self._handle:
            return self._requested_backend
        return self._lib.eg2_cpu_model_backend_name(self._handle).decode("ascii")

    @property
    def weight_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.eg2_cpu_model_weight_bytes(self._handle))

    @property
    def workspace_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.eg2_cpu_model_workspace_bytes(self._handle))

    @property
    def peak_workspace_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.eg2_cpu_model_peak_workspace_bytes(self._handle))

    @property
    def amx_compiled(self) -> bool:
        return bool(self._lib.eg2_cpu_amx_compiled()) and (self.backend == "neon")

    @property
    def n_threads(self) -> int:
        return self._n_threads if self._n_threads > 0 else int(self._lib.eg2_cpu_default_threads())

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            self._lib.eg2_cpu_model_destroy(h)

    def __enter__(self) -> "Eg2CpuQueryEncoder":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def from_state_dict(
        cls,
        weights: Mapping[str, np.ndarray],
        config: Eg2ModelConfig,
        *,
        backend: Eg2BackendMode = "auto",
        n_threads: int = 0,
        cache_dir: Path | str | None = None,
    ) -> "Eg2CpuQueryEncoder":
        emb_f16 = weights.get("embed_tokens")
        if emb_f16 is not None:
            emb_f16 = np.ascontiguousarray(emb_f16, dtype=np.float16)
        enc = cls(config, backend=backend, n_threads=n_threads, embed_tokens_f16=emb_f16, cache_dir=cache_dir)
        L, H, E = config.num_layers, config.hidden_size, config.embed_dim
        scalars = np.asarray(
            [float(np.asarray(weights[f"l{li}_scalar"], dtype=np.float32).reshape(-1)[0]) for li in range(L)],
            dtype=np.float32,
        )
        enc._create_native_handle(scalars)
        ple_proj = _squeeze_2d(weights["ple_proj"])[: L * H, :H]
        ple_proj = np.ascontiguousarray(ple_proj, dtype=np.float32)
        ple_norm = _squeeze_1d(weights["ple_norm"], H)
        final_norm = _squeeze_1d(weights["final_norm"], H)
        emb_proj = np.ascontiguousarray(_squeeze_2d(weights["emb_proj"])[:E, :H], dtype=np.float32)
        rc = enc._lib.eg2_cpu_model_set_global(
            enc._handle,
            ple_proj.ctypes.data,
            ple_norm.ctypes.data,
            final_norm.ctypes.data,
            emb_proj.ctypes.data,
        )
        if rc != 0:
            enc.close()
            raise RuntimeError(f"eg2_cpu_model_set_global failed with rc={rc}")
        for li, lcfg in enumerate(config.layers):
            q = f"l{li}_"
            in_ln = _squeeze_1d(weights[q + "in_ln"], H)
            qkv = _squeeze_2d(weights[q + "qkv"])
            qn = _squeeze_1d(weights[q + "qn"], lcfg.head_dim)
            kn = _squeeze_1d(weights[q + "kn"], lcfg.head_dim)
            o_w = _squeeze_2d(weights[q + "o"])
            pa_ln = _squeeze_1d(weights[q + "pa_ln"], H)
            pff_ln = _squeeze_1d(weights[q + "pff_ln"], H)
            gu = _squeeze_2d(weights[q + "gu"])
            dn = _squeeze_2d(weights[q + "dn"])
            poff_ln = _squeeze_1d(weights[q + "poff_ln"], H)
            pg = _squeeze_2d(weights[q + "pg"])
            pp = _squeeze_2d(weights[q + "pp"])
            pple_ln = _squeeze_1d(weights[q + "pple_ln"], H)
            rc = enc._lib.eg2_cpu_model_set_layer(
                enc._handle, li,
                in_ln.ctypes.data, qkv.ctypes.data, qn.ctypes.data, kn.ctypes.data, o_w.ctypes.data,
                pa_ln.ctypes.data, pff_ln.ctypes.data, gu.ctypes.data, dn.ctypes.data, poff_ln.ctypes.data,
                pg.ctypes.data, pp.ctypes.data, pple_ln.ctypes.data,
            )
            if rc != 0:
                enc.close()
                raise RuntimeError(f"eg2_cpu_model_set_layer({li}) failed with rc={rc}")
        return enc

    @classmethod
    def from_npz(
        cls,
        weights_npz: str | Path,
        *,
        backend: Eg2BackendMode = "auto",
        num_layers: int | None = None,
        n_threads: int = 0,
        load_embed_tokens: bool = True,
        use_mmap_int8_embed: bool = False,
        cache_dir: Path | str | None = None,
    ) -> "Eg2CpuQueryEncoder":
        """Stream-load ``embeddinggemma_2_f16.npz`` layer-by-layer into packed Q8_0 (peak RAM < 450 MB)."""
        npz_path = Path(weights_npz).expanduser()
        embed_f16: np.ndarray | None = None
        embed_i8_mmap: tuple[np.ndarray, np.ndarray, float] | None = None

        if load_embed_tokens and use_mmap_int8_embed:
            i8_p = npz_path.parent / "embeddings.int8"
            sc_p = npz_path.parent / "embeddings.int8.scale.f16"
            if i8_p.is_file() and sc_p.is_file():
                v_sz = int(i8_p.stat().st_size // EG2_HIDDEN_SIZE)
                mm_i8 = np.memmap(i8_p, dtype=np.int8, mode="r", shape=(v_sz, EG2_HIDDEN_SIZE))
                mm_sc = np.memmap(sc_p, dtype=np.float16, mode="r", shape=(v_sz,))
                embed_i8_mmap = (mm_i8, mm_sc, 1.0)

        with np.load(npz_path) as z:
            cfg = _infer_config_from_npz(z, num_layers=num_layers)
            if load_embed_tokens and embed_i8_mmap is None and "embed_tokens" in z.files:
                embed_f16 = np.ascontiguousarray(z["embed_tokens"], dtype=np.float16)

            enc = cls(
                cfg,
                backend=backend,
                n_threads=n_threads,
                embed_tokens_f16=embed_f16,
                embed_i8_mmap=embed_i8_mmap,
                cache_dir=cache_dir,
            )
            L, H, E = cfg.num_layers, cfg.hidden_size, cfg.embed_dim
            scalars = np.asarray(
                [float(np.asarray(z[f"l{li}_scalar"], dtype=np.float32).reshape(-1)[0]) for li in range(L)],
                dtype=np.float32,
            )
            enc._create_native_handle(scalars)

            ple_proj = np.ascontiguousarray(_squeeze_2d(z["ple_proj"])[: L * H, :H], dtype=np.float32)
            ple_norm = _squeeze_1d(z["ple_norm"], H)
            final_norm = _squeeze_1d(z["final_norm"], H)
            emb_proj = np.ascontiguousarray(_squeeze_2d(z["emb_proj"])[:E, :H], dtype=np.float32)
            rc = enc._lib.eg2_cpu_model_set_global(
                enc._handle,
                ple_proj.ctypes.data,
                ple_norm.ctypes.data,
                final_norm.ctypes.data,
                emb_proj.ctypes.data,
            )
            del ple_proj, ple_norm, final_norm, emb_proj
            if rc != 0:
                enc.close()
                raise RuntimeError(f"eg2_cpu_model_set_global failed with rc={rc}")

            for li, lcfg in enumerate(cfg.layers):
                q = f"l{li}_"
                in_ln = _squeeze_1d(z[q + "in_ln"], H)
                qkv = _squeeze_2d(z[q + "qkv"])
                qn = _squeeze_1d(z[q + "qn"], lcfg.head_dim)
                kn = _squeeze_1d(z[q + "kn"], lcfg.head_dim)
                o_w = _squeeze_2d(z[q + "o"])
                pa_ln = _squeeze_1d(z[q + "pa_ln"], H)
                pff_ln = _squeeze_1d(z[q + "pff_ln"], H)
                gu = _squeeze_2d(z[q + "gu"])
                dn = _squeeze_2d(z[q + "dn"])
                poff_ln = _squeeze_1d(z[q + "poff_ln"], H)
                pg = _squeeze_2d(z[q + "pg"])
                pp = _squeeze_2d(z[q + "pp"])
                pple_ln = _squeeze_1d(z[q + "pple_ln"], H)
                rc = enc._lib.eg2_cpu_model_set_layer(
                    enc._handle, li,
                    in_ln.ctypes.data, qkv.ctypes.data, qn.ctypes.data, kn.ctypes.data, o_w.ctypes.data,
                    pa_ln.ctypes.data, pff_ln.ctypes.data, gu.ctypes.data, dn.ctypes.data, poff_ln.ctypes.data,
                    pg.ctypes.data, pp.ctypes.data, pple_ln.ctypes.data,
                )
                if rc != 0:
                    enc.close()
                    raise RuntimeError(f"eg2_cpu_model_set_layer({li}) failed with rc={rc}")
        return enc

    @classmethod
    def from_synthetic(
        cls,
        num_layers: int = EG2_NUM_LAYERS,
        *,
        backend: Eg2BackendMode = "auto",
        n_threads: int = 0,
        hidden_size: int = EG2_HIDDEN_SIZE,
        intermediate_size: int = EG2_INTERMEDIATE_SIZE,
        num_q_heads: int = EG2_NUM_Q_HEADS,
        embed_dim: int = EG2_EMBED_DIM,
        full_layers: Sequence[int] | None = None,
        swa_head_dim: int = 256,
        full_head_dim: int = 512,
        swa_kv_heads: int = 2,
        full_kv_heads: int = 1,
        seed: int = 2026,
        cache_dir: Path | str | None = None,
    ) -> "Eg2CpuQueryEncoder":
        """Create a deterministic synthetic EG2/student encoder streaming layer-by-layer (low RAM)."""
        cfg = make_eg2_config(
            num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_q_heads=num_q_heads,
            embed_dim=embed_dim,
            full_layers=full_layers,
            swa_head_dim=swa_head_dim,
            full_head_dim=full_head_dim,
            swa_kv_heads=swa_kv_heads,
            full_kv_heads=full_kv_heads,
        )
        rng = np.random.default_rng(seed)
        enc = cls(cfg, backend=backend, n_threads=n_threads, cache_dir=cache_dir)
        L, H, I, n_q, E = cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.embed_dim
        scalars = rng.uniform(0.3, 0.9, size=(L,)).astype(np.float32)
        enc._create_native_handle(scalars)

        s_h = np.float32(1.0 / math.sqrt(H))
        s_i = np.float32(1.0 / math.sqrt(I))
        ple_proj = (rng.standard_normal((L * H, H), dtype=np.float32) * s_h)
        ple_norm = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        final_norm = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        emb_proj = (rng.standard_normal((E, H), dtype=np.float32) * s_h)
        rc = enc._lib.eg2_cpu_model_set_global(
            enc._handle, ple_proj.ctypes.data, ple_norm.ctypes.data, final_norm.ctypes.data, emb_proj.ctypes.data
        )
        del ple_proj, ple_norm, final_norm, emb_proj
        if rc != 0:
            enc.close()
            raise RuntimeError(f"eg2_cpu_model_set_global failed with rc={rc}")

        for li, lcfg in enumerate(cfg.layers):
            hd, n_kv = lcfg.head_dim, lcfg.n_kv_heads
            qkv_n = (n_q + 2 * n_kv) * hd
            o_k = n_q * hd
            in_ln = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            qkv = rng.standard_normal((qkv_n, H), dtype=np.float32) * s_h
            qn = rng.uniform(0.8, 1.2, size=(hd,)).astype(np.float32)
            kn = rng.uniform(0.8, 1.2, size=(hd,)).astype(np.float32)
            o_w = rng.standard_normal((H, o_k), dtype=np.float32) * np.float32(1.0 / math.sqrt(o_k))
            pa_ln = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            pff_ln = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            gu = rng.standard_normal((2 * I, H), dtype=np.float32) * s_h
            dn = rng.standard_normal((H, I), dtype=np.float32) * s_i
            poff_ln = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            pg = rng.standard_normal((H, H), dtype=np.float32) * s_h
            pp = rng.standard_normal((H, H), dtype=np.float32) * s_h
            pple_ln = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            rc = enc._lib.eg2_cpu_model_set_layer(
                enc._handle, li,
                in_ln.ctypes.data, qkv.ctypes.data, qn.ctypes.data, kn.ctypes.data, o_w.ctypes.data,
                pa_ln.ctypes.data, pff_ln.ctypes.data, gu.ctypes.data, dn.ctypes.data, poff_ln.ctypes.data,
                pg.ctypes.data, pp.ctypes.data, pple_ln.ctypes.data,
            )
            if rc != 0:
                enc.close()
                raise RuntimeError(f"eg2_cpu_model_set_layer({li}) failed with rc={rc}")
        return enc

    def gather_scaled_hidden(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Gather scaled ``(S, H)`` float32 token embeddings (``embed_tokens[ids] * sqrt(H)``)."""
        ids = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        if self._embed_i8_mmap is not None:
            mm_i8, mm_sc, mult = self._embed_i8_mmap
            q = np.asarray(mm_i8[ids], dtype=np.float32)
            sc = np.asarray(mm_sc[ids], dtype=np.float32) * np.float32(mult)
            return np.ascontiguousarray(q * sc[:, None], dtype=np.float32)
        if self._embed_f16 is not None:
            scale = np.float32(math.sqrt(self.config.hidden_size))
            return np.ascontiguousarray(self._embed_f16[ids].astype(np.float32) * scale, dtype=np.float32)
        raise RuntimeError("No embed_tokens table loaded; pass hidden states to encode_hidden() or load with embed_tokens.")

    def encode_hidden(
        self,
        h: np.ndarray,
        *,
        dimensions: int | None = None,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Encode ``(S, H)`` -> ``(D,)`` or ``(B, S, H)`` -> ``(B, D)`` L2-normalized FP32 embeddings."""
        if not self._handle:
            raise RuntimeError("Eg2CpuQueryEncoder is closed")
        arr = np.ascontiguousarray(h, dtype=np.float32)
        eff_dim = self.config.embed_dim if dimensions is None else min(int(dimensions), self.config.embed_dim)
        eff_t = self._n_threads if n_threads is None else int(n_threads)
        if arr.ndim == 2:
            if int(arr.shape[1]) != self.config.hidden_size:
                raise ValueError(f"Expected hidden dim {self.config.hidden_size}, got {arr.shape}")
            out = np.empty((eff_dim,), dtype=np.float32)
            rc = self._lib.eg2_cpu_model_forward_hidden(
                self._handle, arr.ctypes.data, int(arr.shape[0]), eff_dim, eff_t, out.ctypes.data
            )
            if rc != 0:
                raise RuntimeError(f"eg2_cpu_model_forward_hidden failed with rc={rc}")
            return out
        if arr.ndim == 3:
            if int(arr.shape[2]) != self.config.hidden_size:
                raise ValueError(f"Expected hidden dim {self.config.hidden_size}, got {arr.shape}")
            b_sz, seq_l = int(arr.shape[0]), int(arr.shape[1])
            lens = np.full((b_sz,), seq_l, dtype=np.int32)
            out = np.empty((b_sz, eff_dim), dtype=np.float32)
            rc = self._lib.eg2_cpu_model_forward_hidden_batch(
                self._handle, arr.ctypes.data, lens.ctypes.data, b_sz, eff_dim, eff_t, out.ctypes.data
            )
            if rc != 0:
                raise RuntimeError(f"eg2_cpu_model_forward_hidden_batch failed with rc={rc}")
            return out
        raise ValueError(f"Expected 2D (S, H) or 3D (B, S, H) hidden input, got shape {arr.shape}")

    def encode_token_ids(
        self,
        token_ids: Sequence[int] | np.ndarray | Sequence[Sequence[int]],
        *,
        dimensions: int | None = None,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Encode 1D token IDs ``(S,)`` -> ``(D,)`` or list of variable-length sequences -> ``(N, D)``."""
        if isinstance(token_ids, np.ndarray) and token_ids.ndim == 1:
            return self.encode_hidden(self.gather_scaled_hidden(token_ids), dimensions=dimensions, n_threads=n_threads)
        if len(token_ids) > 0 and isinstance(token_ids[0], (int, np.integer)):
            return self.encode_hidden(self.gather_scaled_hidden(token_ids), dimensions=dimensions, n_threads=n_threads)  # type: ignore[arg-type]
        seqs = [self.gather_scaled_hidden(s) for s in token_ids]  # type: ignore[arg-type]
        if not seqs:
            eff_dim = self.config.embed_dim if dimensions is None else min(int(dimensions), self.config.embed_dim)
            return np.empty((0, eff_dim), dtype=np.float32)
        h_cat = np.ascontiguousarray(np.concatenate(seqs, axis=0), dtype=np.float32)
        lens = np.asarray([int(s.shape[0]) for s in seqs], dtype=np.int32)
        eff_dim = self.config.embed_dim if dimensions is None else min(int(dimensions), self.config.embed_dim)
        eff_t = self._n_threads if n_threads is None else int(n_threads)
        out = np.empty((len(seqs), eff_dim), dtype=np.float32)
        rc = self._lib.eg2_cpu_model_forward_hidden_batch(
            self._handle, h_cat.ctypes.data, lens.ctypes.data, len(seqs), eff_dim, eff_t, out.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"eg2_cpu_model_forward_hidden_batch failed with rc={rc}")
        return out


# ---------------------------------------------------------------------------
# Pure-NumPy Exact FP32 Reference & BLAS FP32 Baseline
# ---------------------------------------------------------------------------

def _np_rms_norm(x: np.ndarray, w: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    y = x * inv
    return y if w is None else y * w


def _np_gelu_tanh(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (
        np.float32(1.0) + np.tanh(np.float32(0.7978845608028654) * (x + np.float32(0.044715) * x * x * x))
    )


def _np_rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    freq = 1.0 / (float(theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    ang = pos * freq
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def make_synthetic_state_dict(
    config: Eg2ModelConfig,
    *,
    seed: int = 2026,
    vocab_size: int = 0,
) -> dict[str, np.ndarray]:
    """Generate a deterministic FP32 state_dict matching ``Eg2ModelConfig`` (for small/medium parity tests)."""
    rng = np.random.default_rng(seed)
    L, H, I, n_q, E = config.num_layers, config.hidden_size, config.intermediate_size, config.num_q_heads, config.embed_dim
    s_h = np.float32(1.0 / math.sqrt(H))
    s_i = np.float32(1.0 / math.sqrt(I))
    out: dict[str, np.ndarray] = {
        "ple_proj": rng.standard_normal((L * H, H), dtype=np.float32) * s_h,
        "ple_norm": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
        "final_norm": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
        "emb_proj": rng.standard_normal((E, H), dtype=np.float32) * s_h,
    }
    if vocab_size > 0:
        out["embed_tokens"] = (rng.standard_normal((vocab_size, H), dtype=np.float32) * np.float32(0.04)).astype(np.float16)
    for li, lcfg in enumerate(config.layers):
        q = f"l{li}_"
        hd, n_kv = lcfg.head_dim, lcfg.n_kv_heads
        qkv_n = (n_q + 2 * n_kv) * hd
        o_k = n_q * hd
        out[q + "in_ln"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        out[q + "qkv"] = rng.standard_normal((qkv_n, H), dtype=np.float32) * s_h
        out[q + "qn"] = rng.uniform(0.3, 0.55, size=(hd,)).astype(np.float32)
        out[q + "kn"] = rng.uniform(0.3, 0.55, size=(hd,)).astype(np.float32)
        out[q + "o"] = rng.standard_normal((H, o_k), dtype=np.float32) * np.float32(1.0 / math.sqrt(o_k))
        out[q + "pa_ln"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        out[q + "pff_ln"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        out[q + "gu"] = rng.standard_normal((2 * I, H), dtype=np.float32) * s_h
        out[q + "dn"] = rng.standard_normal((H, I), dtype=np.float32) * s_i
        out[q + "poff_ln"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        out[q + "pg"] = rng.standard_normal((H, H), dtype=np.float32) * s_h
        out[q + "pp"] = rng.standard_normal((H, H), dtype=np.float32) * s_h
        out[q + "pple_ln"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        out[q + "scalar"] = rng.uniform(0.3, 0.9, size=(1,)).astype(np.float32)
    return out


def reference_forward_hidden_fp32(
    h_in: np.ndarray,
    weights: Mapping[str, np.ndarray],
    config: Eg2ModelConfig,
    *,
    dimensions: int | None = None,
) -> np.ndarray:
    """Exact pure-NumPy FP32 EmbeddingGemma-2 forward pass matching ``gpu.py`` lines 857-959."""
    h = np.ascontiguousarray(h_in, dtype=np.float32)
    if h.ndim != 2 or int(h.shape[1]) != config.hidden_size:
        raise ValueError(f"Expected (S, {config.hidden_size}), got {h.shape}")
    S = int(h.shape[0])
    L, H, I, n_q = config.num_layers, config.hidden_size, config.intermediate_size, config.num_q_heads
    eff_dim = config.embed_dim if dimensions is None else min(int(dimensions), config.embed_dim)
    eps = config.rms_norm_eps

    ple_proj = _squeeze_2d(weights["ple_proj"])[: L * H, :H]
    ple_norm = _squeeze_1d(weights["ple_norm"], H)
    final_norm = _squeeze_1d(weights["final_norm"], H)
    emb_proj = _squeeze_2d(weights["emb_proj"])[:eff_dim, :H]

    pl_raw = (h @ ple_proj.T) * np.float32(H ** -0.5)
    pl_layers = _np_rms_norm(pl_raw.reshape(S, L, H), ple_norm, eps).transpose(1, 0, 2)

    rope_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}
    for li, lcfg in enumerate(config.layers):
        q = f"l{li}_"
        hd, n_kv = lcfg.head_dim, lcfg.n_kv_heads
        half = hd // 2
        xn = _np_rms_norm(h, _squeeze_1d(weights[q + "in_ln"], H), eps)
        qkv = xn @ _squeeze_2d(weights[q + "qkv"]).T
        qv = _np_rms_norm(qkv[:, : n_q * hd].reshape(S, n_q, hd), _squeeze_1d(weights[q + "qn"], hd), eps)
        kv = _np_rms_norm(
            qkv[:, n_q * hd : (n_q + n_kv) * hd].reshape(S, n_kv, hd),
            _squeeze_1d(weights[q + "kn"], hd),
            eps,
        )
        vv = _np_rms_norm(qkv[:, (n_q + n_kv) * hd :].reshape(S, n_kv, hd), None, eps)

        rkey = (hd, lcfg.rope_theta)
        if rkey not in rope_cache:
            rope_cache[rkey] = _np_rope_cos_sin(S, hd, lcfg.rope_theta)
        cc, ss = rope_cache[rkey]
        cc3, ss3 = cc[:, None, :], ss[:, None, :]
        qv = np.concatenate([qv[..., :half] * cc3 - qv[..., half:] * ss3, qv[..., half:] * cc3 + qv[..., :half] * ss3], axis=-1)
        kv = np.concatenate([kv[..., :half] * cc3 - kv[..., half:] * ss3, kv[..., half:] * cc3 + kv[..., :half] * ss3], axis=-1)

        att = np.empty((S, n_q, hd), dtype=np.float32)
        grp = n_q // n_kv
        pos = np.arange(S)
        swa_invalid = (np.abs(pos[:, None] - pos[None, :]) > lcfg.sliding_window) if (lcfg.is_swa and lcfg.sliding_window > 0) else None
        for qh in range(n_q):
            kh = qh // grp
            scores = qv[:, qh, :] @ kv[:, kh, :].T
            if swa_invalid is not None:
                scores = np.where(swa_invalid, np.float32(-1e30), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            att[:, qh, :] = probs @ vv[:, kh, :]

        ao = att.reshape(S, n_q * hd) @ _squeeze_2d(weights[q + "o"]).T
        h1 = h + _np_rms_norm(ao, _squeeze_1d(weights[q + "pa_ln"], H), eps)
        m_in = _np_rms_norm(h1, _squeeze_1d(weights[q + "pff_ln"], H), eps)
        gu = m_in @ _squeeze_2d(weights[q + "gu"]).T
        act = _np_gelu_tanh(gu[:, :I]) * gu[:, I:]
        dn = act @ _squeeze_2d(weights[q + "dn"]).T
        h2 = h1 + _np_rms_norm(dn, _squeeze_1d(weights[q + "poff_ln"], H), eps)
        pg = h2 @ _squeeze_2d(weights[q + "pg"]).T
        pm = _np_gelu_tanh(pg) * pl_layers[li]
        pp = pm @ _squeeze_2d(weights[q + "pp"]).T
        sc = np.float32(np.asarray(weights[q + "scalar"], dtype=np.float32).reshape(-1)[0])
        h = (h2 + _np_rms_norm(pp, _squeeze_1d(weights[q + "pple_ln"], H), eps)) * sc

    ho = _np_rms_norm(h, final_norm, eps)
    pooled = np.mean(ho, axis=0, dtype=np.float32)
    proj = pooled @ emb_proj.T
    norm = float(np.sqrt(max(float(np.dot(proj.astype(np.float64), proj.astype(np.float64))), 1e-12)))
    return (proj / np.float32(norm)).astype(np.float32)


def reference_forward_npz_fp32(
    weights_npz: str | Path,
    token_id_seqs: Sequence[Sequence[int]],
    *,
    num_layers: int | None = None,
    dimensions: int | None = None,
) -> np.ndarray:
    """Streaming exact FP32 reference over real ``embeddinggemma_2_f16.npz`` (peak RAM < 80 MB)."""
    with np.load(weights_npz) as z:
        cfg = _infer_config_from_npz(z, num_layers=num_layers)
        L, H, I, n_q = cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads
        eff_dim = cfg.embed_dim if dimensions is None else min(int(dimensions), cfg.embed_dim)
        eps = config_eps = cfg.rms_norm_eps

        emb_tbl = z["embed_tokens"]
        scale_h = np.float32(math.sqrt(H))
        hs = [
            np.ascontiguousarray(emb_tbl[np.asarray(seq, dtype=np.int32)].astype(np.float32) * scale_h)
            for seq in token_id_seqs
        ]
        del emb_tbl

        ple_proj = np.ascontiguousarray(_squeeze_2d(z["ple_proj"])[: L * H, :H])
        ple_norm = _squeeze_1d(z["ple_norm"], H)
        pls = []
        for h in hs:
            S = h.shape[0]
            pl = (h @ ple_proj.T) * np.float32(H ** -0.5)
            pls.append(_np_rms_norm(pl.reshape(S, L, H), ple_norm, config_eps).transpose(1, 0, 2))
        del ple_proj

        max_s = max((h.shape[0] for h in hs), default=1)
        rope_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}
        for lcfg in cfg.layers:
            rkey = (lcfg.head_dim, lcfg.rope_theta)
            if rkey not in rope_cache:
                rope_cache[rkey] = _np_rope_cos_sin(max_s, lcfg.head_dim, lcfg.rope_theta)

        for li, lcfg in enumerate(cfg.layers):
            q = f"l{li}_"
            hd, n_kv = lcfg.head_dim, lcfg.n_kv_heads
            half = hd // 2
            in_ln = _squeeze_1d(z[q + "in_ln"], H)
            qkv_w = _squeeze_2d(z[q + "qkv"])
            qn = _squeeze_1d(z[q + "qn"], hd)
            kn = _squeeze_1d(z[q + "kn"], hd)
            o_w = _squeeze_2d(z[q + "o"])
            pa_ln = _squeeze_1d(z[q + "pa_ln"], H)
            pff_ln = _squeeze_1d(z[q + "pff_ln"], H)
            gu_w = _squeeze_2d(z[q + "gu"])
            dn_w = _squeeze_2d(z[q + "dn"])
            poff_ln = _squeeze_1d(z[q + "poff_ln"], H)
            pg_w = _squeeze_2d(z[q + "pg"])
            pp_w = _squeeze_2d(z[q + "pp"])
            pple_ln = _squeeze_1d(z[q + "pple_ln"], H)
            sc = np.float32(np.asarray(z[q + "scalar"], dtype=np.float32).reshape(-1)[0])
            cc_all, ss_all = rope_cache[(hd, lcfg.rope_theta)]

            for si in range(len(hs)):
                h = hs[si]
                S = h.shape[0]
                xn = _np_rms_norm(h, in_ln, eps)
                qkv = xn @ qkv_w.T
                qv = _np_rms_norm(qkv[:, : n_q * hd].reshape(S, n_q, hd), qn, eps)
                kv = _np_rms_norm(qkv[:, n_q * hd : (n_q + n_kv) * hd].reshape(S, n_kv, hd), kn, eps)
                vv = _np_rms_norm(qkv[:, (n_q + n_kv) * hd :].reshape(S, n_kv, hd), None, eps)
                cc3, ss3 = cc_all[:S, None, :], ss_all[:S, None, :]
                qv = np.concatenate([qv[..., :half] * cc3 - qv[..., half:] * ss3, qv[..., half:] * cc3 + qv[..., :half] * ss3], axis=-1)
                kv = np.concatenate([kv[..., :half] * cc3 - kv[..., half:] * ss3, kv[..., half:] * cc3 + kv[..., :half] * ss3], axis=-1)
                att = np.empty((S, n_q, hd), dtype=np.float32)
                grp = n_q // n_kv
                pos = np.arange(S)
                swa_invalid = (np.abs(pos[:, None] - pos[None, :]) > lcfg.sliding_window) if (lcfg.is_swa and lcfg.sliding_window > 0) else None
                for qh in range(n_q):
                    kh = qh // grp
                    scores = qv[:, qh, :] @ kv[:, kh, :].T
                    if swa_invalid is not None:
                        scores = np.where(swa_invalid, np.float32(-1e30), scores)
                    scores = scores - np.max(scores, axis=-1, keepdims=True)
                    probs = np.exp(scores)
                    probs = probs / np.sum(probs, axis=-1, keepdims=True)
                    att[:, qh, :] = probs @ vv[:, kh, :]
                ao = att.reshape(S, n_q * hd) @ o_w.T
                h1 = h + _np_rms_norm(ao, pa_ln, eps)
                m_in = _np_rms_norm(h1, pff_ln, eps)
                gu = m_in @ gu_w.T
                act = _np_gelu_tanh(gu[:, :I]) * gu[:, I:]
                dn = act @ dn_w.T
                h2 = h1 + _np_rms_norm(dn, poff_ln, eps)
                pg = h2 @ pg_w.T
                pm = _np_gelu_tanh(pg) * pls[si][li]
                pp = pm @ pp_w.T
                hs[si] = (h2 + _np_rms_norm(pp, pple_ln, eps)) * sc

        final_norm = _squeeze_1d(z["final_norm"], H)
        emb_proj = np.ascontiguousarray(_squeeze_2d(z["emb_proj"])[:eff_dim, :H])
        out = np.empty((len(hs), eff_dim), dtype=np.float32)
        for si, h in enumerate(hs):
            ho = _np_rms_norm(h, final_norm, eps)
            pooled = np.mean(ho, axis=0, dtype=np.float32)
            proj = pooled @ emb_proj.T
            norm = float(np.sqrt(max(float(np.dot(proj.astype(np.float64), proj.astype(np.float64))), 1e-12)))
            out[si] = (proj / np.float32(norm)).astype(np.float32)
        return out


class Eg2NumpyFP32Encoder:
    """In-memory NumPy BLAS (OpenBLAS / Accelerate) FP32 baseline for benchmark comparisons."""

    def __init__(self, weights: Mapping[str, np.ndarray], config: Eg2ModelConfig) -> None:
        self.config = config
        L, H, E = config.num_layers, config.hidden_size, config.embed_dim
        self.ple_proj_t = np.ascontiguousarray(_squeeze_2d(weights["ple_proj"])[: L * H, :H].T)
        self.ple_norm = _squeeze_1d(weights["ple_norm"], H)
        self.final_norm = _squeeze_1d(weights["final_norm"], H)
        self.emb_proj_t = np.ascontiguousarray(_squeeze_2d(weights["emb_proj"])[:E, :H].T)
        self.layers: list[dict[str, Any]] = []
        self._rope_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}
        for li, lcfg in enumerate(config.layers):
            q = f"l{li}_"
            hd = lcfg.head_dim
            self.layers.append(
                {
                    "cfg": lcfg,
                    "in_ln": _squeeze_1d(weights[q + "in_ln"], H),
                    "qkv_t": np.ascontiguousarray(_squeeze_2d(weights[q + "qkv"]).T),
                    "qn": _squeeze_1d(weights[q + "qn"], hd),
                    "kn": _squeeze_1d(weights[q + "kn"], hd),
                    "o_t": np.ascontiguousarray(_squeeze_2d(weights[q + "o"]).T),
                    "pa_ln": _squeeze_1d(weights[q + "pa_ln"], H),
                    "pff_ln": _squeeze_1d(weights[q + "pff_ln"], H),
                    "gu_t": np.ascontiguousarray(_squeeze_2d(weights[q + "gu"]).T),
                    "dn_t": np.ascontiguousarray(_squeeze_2d(weights[q + "dn"]).T),
                    "poff_ln": _squeeze_1d(weights[q + "poff_ln"], H),
                    "pg_t": np.ascontiguousarray(_squeeze_2d(weights[q + "pg"]).T),
                    "pp_t": np.ascontiguousarray(_squeeze_2d(weights[q + "pp"]).T),
                    "pple_ln": _squeeze_1d(weights[q + "pple_ln"], H),
                    "sc": np.float32(np.asarray(weights[q + "scalar"], dtype=np.float32).reshape(-1)[0]),
                }
            )
            rkey = (hd, lcfg.rope_theta)
            if rkey not in self._rope_cache:
                self._rope_cache[rkey] = _np_rope_cos_sin(512, hd, lcfg.rope_theta)

    @classmethod
    def from_synthetic(cls, num_layers: int = EG2_NUM_LAYERS, *, seed: int = 2026, **kwargs: Any) -> "Eg2NumpyFP32Encoder":
        cfg = make_eg2_config(num_layers, **kwargs)
        obj = cls.__new__(cls)
        obj.config = cfg
        rng = np.random.default_rng(seed)
        L, H, I, n_q, E = cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.embed_dim
        s_h = np.float32(1.0 / math.sqrt(H))
        s_i = np.float32(1.0 / math.sqrt(I))
        obj.ple_proj_t = rng.standard_normal((H, L * H), dtype=np.float32) * s_h
        obj.ple_norm = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        obj.final_norm = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        obj.emb_proj_t = rng.standard_normal((H, E), dtype=np.float32) * s_h
        obj.layers = []
        obj._rope_cache = {}
        for lcfg in cfg.layers:
            hd, n_kv = lcfg.head_dim, lcfg.n_kv_heads
            qkv_n = (n_q + 2 * n_kv) * hd
            o_k = n_q * hd
            obj.layers.append(
                {
                    "cfg": lcfg,
                    "in_ln": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
                    "qkv_t": rng.standard_normal((H, qkv_n), dtype=np.float32) * s_h,
                    "qn": rng.uniform(0.3, 0.55, size=(hd,)).astype(np.float32),
                    "kn": rng.uniform(0.3, 0.55, size=(hd,)).astype(np.float32),
                    "o_t": rng.standard_normal((o_k, H), dtype=np.float32) * np.float32(1.0 / math.sqrt(o_k)),
                    "pa_ln": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
                    "pff_ln": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
                    "gu_t": rng.standard_normal((H, 2 * I), dtype=np.float32) * s_h,
                    "dn_t": rng.standard_normal((I, H), dtype=np.float32) * s_i,
                    "poff_ln": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
                    "pg_t": rng.standard_normal((H, H), dtype=np.float32) * s_h,
                    "pp_t": rng.standard_normal((H, H), dtype=np.float32) * s_h,
                    "pple_ln": rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32),
                    "sc": np.float32(rng.uniform(0.3, 0.9)),
                }
            )
            rkey = (hd, lcfg.rope_theta)
            if rkey not in obj._rope_cache:
                obj._rope_cache[rkey] = _np_rope_cos_sin(512, hd, lcfg.rope_theta)
        return obj

    def encode_hidden(self, h_in: np.ndarray, *, dimensions: int | None = None) -> np.ndarray:
        h = np.ascontiguousarray(h_in, dtype=np.float32)
        S = int(h.shape[0])
        cfg = self.config
        L, H, I, n_q, eps = cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_q_heads, cfg.rms_norm_eps
        eff_dim = cfg.embed_dim if dimensions is None else min(int(dimensions), cfg.embed_dim)
        pl_raw = (h @ self.ple_proj_t) * np.float32(H ** -0.5)
        pl_layers = _np_rms_norm(pl_raw.reshape(S, L, H), self.ple_norm, eps).transpose(1, 0, 2)
        for li, ld in enumerate(self.layers):
            lcfg: Eg2LayerConfig = ld["cfg"]
            hd, n_kv = lcfg.head_dim, lcfg.n_kv_heads
            half = hd // 2
            xn = _np_rms_norm(h, ld["in_ln"], eps)
            qkv = xn @ ld["qkv_t"]
            qv = _np_rms_norm(qkv[:, : n_q * hd].reshape(S, n_q, hd), ld["qn"], eps)
            kv = _np_rms_norm(qkv[:, n_q * hd : (n_q + n_kv) * hd].reshape(S, n_kv, hd), ld["kn"], eps)
            vv = _np_rms_norm(qkv[:, (n_q + n_kv) * hd :].reshape(S, n_kv, hd), None, eps)
            rkey = (hd, lcfg.rope_theta)
            cc_all, ss_all = self._rope_cache[rkey]
            if cc_all.shape[0] < S:
                cc_all, ss_all = _np_rope_cos_sin(max(S, cc_all.shape[0] * 2), hd, lcfg.rope_theta)
                self._rope_cache[rkey] = (cc_all, ss_all)
            cc3, ss3 = cc_all[:S, None, :], ss_all[:S, None, :]
            qv = np.concatenate([qv[..., :half] * cc3 - qv[..., half:] * ss3, qv[..., half:] * cc3 + qv[..., :half] * ss3], axis=-1)
            kv = np.concatenate([kv[..., :half] * cc3 - kv[..., half:] * ss3, kv[..., half:] * cc3 + kv[..., :half] * ss3], axis=-1)
            att = np.empty((S, n_q, hd), dtype=np.float32)
            grp = n_q // n_kv
            for qh in range(n_q):
                kh = qh // grp
                scores = qv[:, qh, :] @ kv[:, kh, :].T
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                att[:, qh, :] = probs @ vv[:, kh, :]
            ao = att.reshape(S, n_q * hd) @ ld["o_t"]
            h1 = h + _np_rms_norm(ao, ld["pa_ln"], eps)
            m_in = _np_rms_norm(h1, ld["pff_ln"], eps)
            gu = m_in @ ld["gu_t"]
            act = _np_gelu_tanh(gu[:, :I]) * gu[:, I:]
            dn = act @ ld["dn_t"]
            h2 = h1 + _np_rms_norm(dn, ld["poff_ln"], eps)
            pg = h2 @ ld["pg_t"]
            pm = _np_gelu_tanh(pg) * pl_layers[li]
            pp = pm @ ld["pp_t"]
            h = (h2 + _np_rms_norm(pp, ld["pple_ln"], eps)) * ld["sc"]
        ho = _np_rms_norm(h, self.final_norm, eps)
        pooled = np.mean(ho, axis=0, dtype=np.float32)
        proj = pooled @ self.emb_proj_t[:, :eff_dim]
        norm = float(np.sqrt(max(float(np.dot(proj.astype(np.float64), proj.astype(np.float64))), 1e-12)))
        return (proj / np.float32(norm)).astype(np.float32)


__all__ = [
    "EG2_AMX_ENV",
    "EG2_BACKEND_ENV",
    "EG2_EMBED_DIM",
    "EG2_FULL_LAYERS_24",
    "EG2_HIDDEN_SIZE",
    "EG2_INTERMEDIATE_SIZE",
    "EG2_NUM_LAYERS",
    "EG2_NUM_Q_HEADS",
    "EG2_RMS_NORM_EPS",
    "EG2_SLIDING_WINDOW",
    "EG2_VALID_BACKENDS",
    "EG2_X86_TIERS",
    "Eg2BackendMode",
    "Eg2CpuQueryEncoder",
    "Eg2LayerConfig",
    "Eg2ModelConfig",
    "Eg2NumpyFP32Encoder",
    "build_arm64_eg2_shared_lib",
    "build_multi_isa_x86_eg2_shared_lib",
    "eg2_compile_flags",
    "export_npz_to_f16_bundle",
    "get_eg2_native_lib",
    "make_eg2_config",
    "make_synthetic_state_dict",
    "reference_forward_hidden_fp32",
    "reference_forward_npz_fp32",
    "resolve_eg2_backend",
]
