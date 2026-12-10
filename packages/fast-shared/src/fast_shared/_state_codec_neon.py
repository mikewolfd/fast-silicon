"""Standalone C++17 ARM64 NEON + portable C++17 + NumPy RHT-128 StateTier codec (`fs-u342`).

Implements zero-calibration, calibration-free resting GDN recurrent state compression:
  - Per-head/per-layer deterministic SplitMix64 ``+/-1`` Rademacher sign flip (0 storage bytes),
    eliminating deterministic FWHT-128 DC-coherent spikes (Dead-Ends Row #26).
  - Orthonormal 7-stage butterfly FWHT-128 (scaled by ``1 / sqrt(128)``) along ``Dk=128``
    inside each value row, preserving StateTier (arXiv:2612.07603) value-axis contraction by
    Parseval's identity while flattening heavy-tailed key channels.
  - Symmetric ``int8`` ``[-127, +127]`` quantization in four contiguous ``g=32`` blocks with
    IEEE-754 ``float16`` scales (``1.0625 B/elem`` = ``3.765x`` compression vs FP32).
  - In-register Parseval SNR & non-finite detection during the single encode pass:
      * Layer 0 defaults to FP16 passthrough (arXiv:2611.38968 sensitivity guard; ``2.0x`` shrink,
        ``~74 dB`` SNR), automatically dropping to lossless raw FP32 if non-finite or out of FP16 range.
      * Any layer with measured encode SNR ``< 45.0 dB`` falls back to FP16 passthrough (or raw FP32
        if FP16 overflows/underflows or SNR ``< 45.0 dB``).
      * Any tensor containing ``NaN``/``Inf`` (or FWHT overflow) falls back bit-exact to raw FP32.

Zero MLX or third-party top-level imports (``numpy`` is imported lazily on use) so this module
works identically on Apple Silicon macOS and Linux x86_64/ARM64 CI.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import threading
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

RHT128_CODEC_NAME: str = "rht128_vint8_g32_fp16"
RHT128_BLOCK_SIZE: int = 128
RHT128_GROUP_SIZE: int = 32
RHT128_GROUPS_PER_BLOCK: int = RHT128_BLOCK_SIZE // RHT128_GROUP_SIZE  # 4
RHT128_DEFAULT_SEED: int = 0x57A7E128
RHT128_DEFAULT_MIN_SNR_DB: float = 45.0
RHT128_INV_SQRT128: float = 0.08838834764831845  # Exact nearest float32 to 1/sqrt(128) (0x3DB504F3)

RHT128_WIRE_MAGIC: bytes = b"RHT1"
RHT128_WIRE_VERSION: int = 1
RHT128_FLAG_FP16_PASSTHROUGH: int = 1 << 0
RHT128_FLAG_FP32_PASSTHROUGH: int = 1 << 1
_WIRE_HDR_FMT: str = "<4sBBHQQQ"  # magic(4), ver(1), flags(1), ndim(2), seed(8), rph(8), payload_len(8) = 32 B
_WIRE_HDR_SIZE: int = struct.calcsize(_WIRE_HDR_FMT)
assert _WIRE_HDR_SIZE == 32

_MASK64: int = 0xFFFFFFFFFFFFFFFF
_GOLDEN_GAMMA: int = 0x9E3779B97F4A7C15

CodecBackend = Literal["auto", "neon", "portable_cpp", "numpy"]
Layer0PassthroughMode = Literal["fp16", "fp32", "none"]
PacketMode = Literal["rht128_vint8_g32_fp16", "fp16", "fp32"]

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[tuple[str, bool], ctypes.CDLL | None] = {}
_CXX_FINGERPRINT_CACHE: dict[str, str] = {}

_STATE_CODEC_CPP_SOURCE: str = r"""// Standalone RHT-128 + StateTier Resting GDN State Codec (ARM64 NEON + Portable C++17).
//
// Compiles cleanly with `clang++ -O3 -std=c++17 -Wall -Wextra -Wpedantic` (0 warnings)
// in both native ARM64 NEON and `-DSTATE_CODEC_FORCE_PORTABLE=1` scalar modes.
// Guarantees 0.0 ULP bit-exact parity across NEON, portable C++17, and NumPy reference.

#if !defined(STATE_CODEC_FORCE_PORTABLE) && (defined(__aarch64__) || defined(_M_ARM64))
#define STATE_CODEC_USE_ARM64_NEON 1
#include <arm_neon.h>
#else
#define STATE_CODEC_USE_ARM64_NEON 0
#endif

#if defined(__APPLE__) && !defined(STATE_CODEC_FORCE_PORTABLE)
#define STATE_CODEC_USE_APPLE_GCD 1
#include <dispatch/dispatch.h>
#else
#define STATE_CODEC_USE_APPLE_GCD 0
#include <system_error>
#include <thread>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr uint64_t kGoldenGamma = 0x9E3779B97F4A7C15ULL;

static inline uint64_t splitmix64_next(uint64_t& state) {
    state += kGoldenGamma;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void fill_rademacher_signs_128(
    uint64_t seed,
    uint64_t head_idx,
    float out_signs[128]
) {
    uint64_t st = seed ^ (head_idx * kGoldenGamma);
    uint64_t w0 = splitmix64_next(st);
    uint64_t w1 = splitmix64_next(st);
    for (int i = 0; i < 64; ++i) {
        out_signs[i] = ((w0 >> static_cast<unsigned>(i)) & 1ULL) ? 1.0f : -1.0f;
    }
    for (int i = 0; i < 64; ++i) {
        out_signs[64 + i] = ((w1 >> static_cast<unsigned>(i)) & 1ULL) ? 1.0f : -1.0f;
    }
}

// Exact IEEE-754 binary16 -> binary32 bit conversion (matches ARM64 FCVTL & NumPy float16).
static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp -= 1u;
            }
            mant &= 0x03FFu;
            uint32_t f_exp = (exp + (127u - 15u)) << 23;
            bits = sign | f_exp | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        uint32_t f_exp = (exp + (127u - 15u)) << 23;
        bits = sign | f_exp | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches ARM64 FCVTN & NumPy float16).
static inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x7F800000u) {
        if (abs_x > 0x7F800000u) {
            uint32_t nan_payload = (abs_x >> 13) & 0x03FFu;
            if (nan_payload == 0u) {
                nan_payload = 1u;
            }
            return static_cast<uint16_t>(sign | 0x7C00u | 0x0200u | nan_payload);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x > 0x477FEFFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        uint32_t exp32 = abs_x >> 23;
        if (exp32 < 102u) {
            return static_cast<uint16_t>(sign);
        }
        uint32_t sig = (abs_x & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 126u - exp32;
        uint32_t mant = sig >> shift;
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = sig & rem_mask;
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u) != 0u)) {
            mant += 1u;
        }
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = ((abs_x >> 23) - 112u) << 10;
    uint32_t mant_bits = abs_x & 0x007FFFFFu;
    uint32_t mant = mant_bits >> 13;
    uint32_t rem = mant_bits & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        mant += 1u;
        if (mant == 0x0400u) {
            mant = 0u;
            h_exp += 0x0400u;
        }
    }
    return static_cast<uint16_t>(sign | h_exp | mant);
}

#if !STATE_CODEC_USE_ARM64_NEON
static inline bool f32_is_nonfinite_bits(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    return (bits & 0x7F800000u) == 0x7F800000u;
}
#endif

template <typename Fn>
static inline void run_parallel(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        fn(0);
        return;
    }
#if STATE_CODEC_USE_APPLE_GCD
    using FnObj = typename std::remove_reference<Fn>::type;
    struct Ctx {
        FnObj* f;
    };
    Ctx ctx{&fn};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        [](void* p, size_t idx) { (*static_cast<Ctx*>(p)->f)(static_cast<int>(idx)); }
    );
#else
    struct ThreadJoinGuard {
        std::vector<std::thread> workers;
        ~ThreadJoinGuard() {
            for (auto& t : workers) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
    };
    ThreadJoinGuard guard;
    guard.workers.reserve(static_cast<size_t>(n_tasks - 1));
    int spawned_up_to = 1;
    for (int tid = 1; tid < n_tasks; ++tid) {
        try {
            guard.workers.emplace_back([&fn, tid]() { fn(tid); });
            spawned_up_to = tid + 1;
        } catch (const std::system_error&) {
            break;
        }
    }
    fn(0);
    for (int tid = spawned_up_to; tid < n_tasks; ++tid) {
        fn(tid);
    }
#endif
}

static inline void compute_chunk_bounds(
    int64_t total,
    int tid,
    int n_tasks,
    int64_t& r0,
    int64_t& r1
) {
    int64_t q = total / static_cast<int64_t>(n_tasks);
    int64_t rem = total % static_cast<int64_t>(n_tasks);
    int64_t t64 = static_cast<int64_t>(tid);
    r0 = t64 * q + (t64 < rem ? t64 : rem);
    r1 = r0 + q + (t64 < rem ? 1 : 0);
}

static inline int choose_task_count(int64_t n_items, int n_threads, int64_t min_items_per_task) {
    if (n_items <= 0 || n_threads <= 1 || min_items_per_task <= 0) {
        return 1;
    }
    int64_t max_tasks = (n_items - 1) / min_items_per_task + 1;
    if (max_tasks > 64) {
        max_tasks = 64;
    }
    int cap = static_cast<int>(max_tasks);
    return std::max(1, std::min(n_threads, cap));
}

#if STATE_CODEC_USE_ARM64_NEON

static inline void fwht16_regs_neon(
    float32x4_t& r0,
    float32x4_t& r1,
    float32x4_t& r2,
    float32x4_t& r3
) {
    // Stages 0 (h=1) & 1 (h=2) on (r0, r1) in registers with exact FP32 butterfly order.
    {
        float32x4_t ev = vuzp1q_f32(r0, r1);
        float32x4_t od = vuzp2q_f32(r0, r1);
        float32x4_t s = vaddq_f32(ev, od);
        float32x4_t d = vsubq_f32(ev, od);
        float32x4_t p0 = vuzp1q_f32(s, d);
        float32x4_t p1 = vuzp2q_f32(s, d);
        float32x4_t ya = vaddq_f32(p0, p1);
        float32x4_t ys = vsubq_f32(p0, p1);
        r0 = vuzp1q_f32(ya, ys);
        r1 = vuzp2q_f32(ya, ys);
    }
    // Stages 0 (h=1) & 1 (h=2) on (r2, r3) in registers.
    {
        float32x4_t ev = vuzp1q_f32(r2, r3);
        float32x4_t od = vuzp2q_f32(r2, r3);
        float32x4_t s = vaddq_f32(ev, od);
        float32x4_t d = vsubq_f32(ev, od);
        float32x4_t p0 = vuzp1q_f32(s, d);
        float32x4_t p1 = vuzp2q_f32(s, d);
        float32x4_t ya = vaddq_f32(p0, p1);
        float32x4_t ys = vsubq_f32(p0, p1);
        r2 = vuzp1q_f32(ya, ys);
        r3 = vuzp2q_f32(ya, ys);
    }
    // Stage 2 (h=4) & Stage 3 (h=8) fused in registers.
    float32x4_t a = vaddq_f32(r0, r1);
    float32x4_t b = vsubq_f32(r0, r1);
    float32x4_t c = vaddq_f32(r2, r3);
    float32x4_t d = vsubq_f32(r2, r3);
    r0 = vaddq_f32(a, c);
    r1 = vaddq_f32(b, d);
    r2 = vsubq_f32(a, c);
    r3 = vsubq_f32(b, d);
}

static inline void accum_f64_sq_x4(float32x4_t v, float64x2_t& acc0, float64x2_t& acc1) {
    float64x2_t lo = vcvt_f64_f32(vget_low_f32(v));
    float64x2_t hi = vcvt_f64_f32(vget_high_f32(v));
    acc0 = vfmaq_f64(acc0, lo, lo);
    acc1 = vfmaq_f64(acc1, hi, hi);
}

#else

static inline void fwht128_inplace(float* x) {
    for (int i = 0; i < 128; i += 4) {
        float a0 = x[i + 0];
        float a1 = x[i + 1];
        float a2 = x[i + 2];
        float a3 = x[i + 3];
        float b0 = a0 + a1;
        float b1 = a0 - a1;
        float b2 = a2 + a3;
        float b3 = a2 - a3;
        x[i + 0] = b0 + b2;
        x[i + 1] = b1 + b3;
        x[i + 2] = b0 - b2;
        x[i + 3] = b1 - b3;
    }
    for (int h = 4; h < 128; h <<= 1) {
        int step = h << 1;
        for (int base = 0; base < 128; base += step) {
            for (int j = 0; j < h; ++j) {
                float u = x[base + j];
                float v = x[base + h + j];
                x[base + j] = u + v;
                x[base + h + j] = u - v;
            }
        }
    }
}

#endif

}  // namespace

extern "C" {

const char* state_codec_kernel_isa() {
#if STATE_CODEC_USE_ARM64_NEON
    return "neon";
#else
    return "portable_cpp";
#endif
}

void state_codec_fill_signs_128(
    uint64_t seed,
    uint64_t head_idx,
    float* out_signs
) {
    if (out_signs == nullptr) {
        return;
    }
    fill_rademacher_signs_128(seed, head_idx, out_signs);
}

int state_codec_rht128_encode(
    const float* __restrict__ src,
    int8_t* __restrict__ dst_q,
    uint16_t* __restrict__ dst_sc_f16,
    int64_t n_rows,
    int64_t rows_per_head,
    uint64_t seed,
    int n_threads,
    double* out_sig_energy,
    double* out_err_energy,
    int* out_has_nonfinite
) {
    if (n_rows < 0 || rows_per_head < 0) {
        return -1;
    }
    if (n_rows == 0) {
        if (out_sig_energy != nullptr) *out_sig_energy = 0.0;
        if (out_err_energy != nullptr) *out_err_energy = 0.0;
        if (out_has_nonfinite != nullptr) *out_has_nonfinite = 0;
        return 0;
    }
    if (src == nullptr || dst_q == nullptr || dst_sc_f16 == nullptr) {
        return -1;
    }

    const bool want_snr = (out_sig_energy != nullptr || out_err_energy != nullptr);
    const int n_tasks = choose_task_count(n_rows, n_threads, 32);
    std::vector<double> sig_acc(static_cast<size_t>(n_tasks), 0.0);
    std::vector<double> err_acc(static_cast<size_t>(n_tasks), 0.0);
    std::vector<int> nonfin_acc(static_cast<size_t>(n_tasks), 0);

    auto worker = [&](int tid) {
        int64_t r0 = 0;
        int64_t r1 = 0;
        compute_chunk_bounds(n_rows, tid, n_tasks, r0, r1);
        if (r0 >= r1) {
            return;
        }
        alignas(64) float buf[128];
        alignas(64) float signs[128];
        uint64_t cur_head = UINT64_MAX;
        int local_nonfin = 0;
#if STATE_CODEC_USE_ARM64_NEON
        const float32x4_t v_inv_sqrt128 = vdupq_n_f32(kInvSqrt128);
        const uint32x4_t v_exp_mask = vdupq_n_u32(0x7F800000u);
        const uint32x4_t v_abs_mask = vdupq_n_u32(0x7FFFFFFFu);
        const int8x16_t v_min_q8 = vdupq_n_s8(-127);
        double local_sig = 0.0;
        double local_err = 0.0;
#else
        double local_sig = 0.0;
        double local_err = 0.0;
#endif

        for (int64_t r = r0; r < r1; ++r) {
            uint64_t head_id = (rows_per_head > 0)
                ? static_cast<uint64_t>(r / rows_per_head)
                : 0ULL;
            if (head_id != cur_head) {
                fill_rademacher_signs_128(seed, head_id, signs);
                cur_head = head_id;
            }

            const float* in_r = src + r * 128;
            int8_t* q_out = dst_q + r * 128;
            uint16_t* s_out = dst_sc_f16 + r * 4;

#if STATE_CODEC_USE_ARM64_NEON
            // Pass 1: Fused load + non-finite & nonzero check + sign flip + FWHT stages h=1,2,4,8,16 in registers.
            uint32x4_t row_nf = vdupq_n_u32(0u);
            uint32x4_t row_nz = vdupq_n_u32(0u);
            for (int base = 0; base < 128; base += 32) {
                float32x4_t r0v = vld1q_f32(in_r + base + 0);
                float32x4_t r1v = vld1q_f32(in_r + base + 4);
                float32x4_t r2v = vld1q_f32(in_r + base + 8);
                float32x4_t r3v = vld1q_f32(in_r + base + 12);
                float32x4_t r4v = vld1q_f32(in_r + base + 16);
                float32x4_t r5v = vld1q_f32(in_r + base + 20);
                float32x4_t r6v = vld1q_f32(in_r + base + 24);
                float32x4_t r7v = vld1q_f32(in_r + base + 28);

                uint32x4_t b0u = vreinterpretq_u32_f32(r0v);
                uint32x4_t b1u = vreinterpretq_u32_f32(r1v);
                uint32x4_t b2u = vreinterpretq_u32_f32(r2v);
                uint32x4_t b3u = vreinterpretq_u32_f32(r3v);
                uint32x4_t b4u = vreinterpretq_u32_f32(r4v);
                uint32x4_t b5u = vreinterpretq_u32_f32(r5v);
                uint32x4_t b6u = vreinterpretq_u32_f32(r6v);
                uint32x4_t b7u = vreinterpretq_u32_f32(r7v);

                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b0u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b1u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b2u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b3u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b4u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b5u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b6u, v_exp_mask), v_exp_mask));
                row_nf = vorrq_u32(row_nf, vceqq_u32(vandq_u32(b7u, v_exp_mask), v_exp_mask));

                row_nz = vorrq_u32(row_nz, vandq_u32(b0u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b1u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b2u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b3u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b4u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b5u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b6u, v_abs_mask));
                row_nz = vorrq_u32(row_nz, vandq_u32(b7u, v_abs_mask));

                float32x4_t a0 = vmulq_f32(r0v, vld1q_f32(signs + base + 0));
                float32x4_t a1 = vmulq_f32(r1v, vld1q_f32(signs + base + 4));
                float32x4_t a2 = vmulq_f32(r2v, vld1q_f32(signs + base + 8));
                float32x4_t a3 = vmulq_f32(r3v, vld1q_f32(signs + base + 12));
                fwht16_regs_neon(a0, a1, a2, a3);

                float32x4_t b0 = vmulq_f32(r4v, vld1q_f32(signs + base + 16));
                float32x4_t b1 = vmulq_f32(r5v, vld1q_f32(signs + base + 20));
                float32x4_t b2 = vmulq_f32(r6v, vld1q_f32(signs + base + 24));
                float32x4_t b3 = vmulq_f32(r7v, vld1q_f32(signs + base + 28));
                fwht16_regs_neon(b0, b1, b2, b3);

                vst1q_f32(buf + base + 0, vaddq_f32(a0, b0));
                vst1q_f32(buf + base + 4, vaddq_f32(a1, b1));
                vst1q_f32(buf + base + 8, vaddq_f32(a2, b2));
                vst1q_f32(buf + base + 12, vaddq_f32(a3, b3));
                vst1q_f32(buf + base + 16, vsubq_f32(a0, b0));
                vst1q_f32(buf + base + 20, vsubq_f32(a1, b1));
                vst1q_f32(buf + base + 24, vsubq_f32(a2, b2));
                vst1q_f32(buf + base + 28, vsubq_f32(a3, b3));
            }
            if (vmaxvq_u32(row_nf) != 0u) {
                local_nonfin = 1;
                std::memset(q_out, 0, 128);
                std::memset(s_out, 0, 4 * sizeof(uint16_t));
                continue;
            }
            // Pass 2: Fused FWHT stages h=32,64 + inv_sqrt128 scaling + per-group absmax & overflow check.
            float32x4_t vmax0 = vdupq_n_f32(0.0f);
            float32x4_t vmax1 = vdupq_n_f32(0.0f);
            float32x4_t vmax2 = vdupq_n_f32(0.0f);
            float32x4_t vmax3 = vdupq_n_f32(0.0f);
            uint32x4_t nf0 = vdupq_n_u32(0u);
            uint32x4_t nf1 = vdupq_n_u32(0u);
            uint32x4_t nf2 = vdupq_n_u32(0u);
            uint32x4_t nf3 = vdupq_n_u32(0u);
            for (int j = 0; j < 32; j += 4) {
                float32x4_t v0 = vld1q_f32(buf + j);
                float32x4_t v1 = vld1q_f32(buf + 32 + j);
                float32x4_t v2 = vld1q_f32(buf + 64 + j);
                float32x4_t v3 = vld1q_f32(buf + 96 + j);
                float32x4_t s0 = vaddq_f32(v0, v1);
                float32x4_t d0 = vsubq_f32(v0, v1);
                float32x4_t s1 = vaddq_f32(v2, v3);
                float32x4_t d1 = vsubq_f32(v2, v3);
                float32x4_t y0 = vmulq_f32(vaddq_f32(s0, s1), v_inv_sqrt128);
                float32x4_t y1 = vmulq_f32(vaddq_f32(d0, d1), v_inv_sqrt128);
                float32x4_t y2 = vmulq_f32(vsubq_f32(s0, s1), v_inv_sqrt128);
                float32x4_t y3 = vmulq_f32(vsubq_f32(d0, d1), v_inv_sqrt128);
                vst1q_f32(buf + j, y0);
                vst1q_f32(buf + 32 + j, y1);
                vst1q_f32(buf + 64 + j, y2);
                vst1q_f32(buf + 96 + j, y3);
                nf0 = vorrq_u32(nf0, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y0), v_exp_mask), v_exp_mask));
                nf1 = vorrq_u32(nf1, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y1), v_exp_mask), v_exp_mask));
                nf2 = vorrq_u32(nf2, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y2), v_exp_mask), v_exp_mask));
                nf3 = vorrq_u32(nf3, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y3), v_exp_mask), v_exp_mask));
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(y0));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(y1));
                vmax2 = vmaxq_f32(vmax2, vabsq_f32(y2));
                vmax3 = vmaxq_f32(vmax3, vabsq_f32(y3));
            }
            const int grp_nf_arr[4] = {
                vmaxvq_u32(nf0) != 0u ? 1 : 0,
                vmaxvq_u32(nf1) != 0u ? 1 : 0,
                vmaxvq_u32(nf2) != 0u ? 1 : 0,
                vmaxvq_u32(nf3) != 0u ? 1 : 0,
            };
            alignas(16) float amax_arr[4] = {
                vmaxvq_f32(vmax0),
                vmaxvq_f32(vmax1),
                vmaxvq_f32(vmax2),
                vmaxvq_f32(vmax3),
            };
            if (vmaxvq_u32(row_nz) != 0u
                && amax_arr[0] == 0.0f && amax_arr[1] == 0.0f
                && amax_arr[2] == 0.0f && amax_arr[3] == 0.0f) {
                local_nonfin = 1;
            }
            // Vectorized hardware FP32 -> FP16 -> FP32 scale rounding for all 4 groups in 2 instructions.
            alignas(16) float sc_f_arr[4];
            for (int g = 0; g < 4; ++g) {
                float sf = (grp_nf_arr[g] == 0 && amax_arr[g] > 0.0f) ? (amax_arr[g] / 127.0f) : 0.0f;
                if (sf > 65504.0f) {
                    sf = 65504.0f;
                }
                sc_f_arr[g] = sf;
            }
            uint16x4_t sc_u16_v = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(sc_f_arr)));
            alignas(8) uint16_t sc_u16_arr[4];
            vst1_u16(sc_u16_arr, sc_u16_v);
            for (int g = 0; g < 4; ++g) {
                if (grp_nf_arr[g] == 0 && amax_arr[g] > 0.0f && sc_u16_arr[g] == 0u) {
                    sc_u16_arr[g] = 0x0001u;
                }
            }
            float32x4_t sc_q_v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc_u16_arr)));
            alignas(16) float sc_q_arr[4];
            vst1q_f32(sc_q_arr, sc_q_v);

            for (int g = 0; g < 4; ++g) {
                if (grp_nf_arr[g] != 0) {
                    local_nonfin = 1;
                    s_out[g] = 0u;
                    std::memset(q_out + g * 32, 0, 32);
                    continue;
                }
                if (amax_arr[g] == 0.0f) {
                    s_out[g] = 0u;
                    std::memset(q_out + g * 32, 0, 32);
                    continue;
                }
                s_out[g] = sc_u16_arr[g];
                float sc_q = sc_q_arr[g];
                float inv_sc = 1.0f / sc_q;
                float32x4_t vinv = vdupq_n_f32(inv_sc);
                float32x4_t vsc = vdupq_n_f32(sc_q);
                const float* gp = buf + g * 32;

                if (!want_snr) {
                    for (int i = 0; i < 32; i += 16) {
                        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gp + i + 0), vinv));
                        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gp + i + 4), vinv));
                        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gp + i + 8), vinv));
                        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gp + i + 12), vinv));
                        int16x8_t h01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                        int16x8_t h23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                        int8x16_t b = vmaxq_s8(vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23)), v_min_q8);
                        vst1q_s8(q_out + g * 32 + i, b);
                    }
                } else if (amax_arr[g] >= 1e-12f && amax_arr[g] < 1e15f) {
                    float32x4_t g_sig = vdupq_n_f32(0.0f);
                    float32x4_t g_err = vdupq_n_f32(0.0f);
                    for (int i = 0; i < 32; i += 16) {
                        float32x4_t f0 = vld1q_f32(gp + i + 0);
                        float32x4_t f1 = vld1q_f32(gp + i + 4);
                        float32x4_t f2 = vld1q_f32(gp + i + 8);
                        float32x4_t f3 = vld1q_f32(gp + i + 12);
                        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(f0, vinv));
                        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(f1, vinv));
                        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(f2, vinv));
                        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(f3, vinv));
                        int16x8_t h01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                        int16x8_t h23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                        int8x16_t b = vmaxq_s8(vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23)), v_min_q8);
                        vst1q_s8(q_out + g * 32 + i, b);
                        int16x8_t bh0 = vmovl_s8(vget_low_s8(b));
                        int16x8_t bh1 = vmovl_s8(vget_high_s8(b));
                        float32x4_t d0 = vsubq_f32(f0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(bh0))), vsc));
                        float32x4_t d1 = vsubq_f32(f1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(bh0))), vsc));
                        float32x4_t d2 = vsubq_f32(f2, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(bh1))), vsc));
                        float32x4_t d3 = vsubq_f32(f3, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(bh1))), vsc));
                        g_sig = vfmaq_f32(g_sig, f0, f0);
                        g_sig = vfmaq_f32(g_sig, f1, f1);
                        g_sig = vfmaq_f32(g_sig, f2, f2);
                        g_sig = vfmaq_f32(g_sig, f3, f3);
                        g_err = vfmaq_f32(g_err, d0, d0);
                        g_err = vfmaq_f32(g_err, d1, d1);
                        g_err = vfmaq_f32(g_err, d2, d2);
                        g_err = vfmaq_f32(g_err, d3, d3);
                    }
                    local_sig += static_cast<double>(vaddvq_f32(g_sig));
                    local_err += static_cast<double>(vaddvq_f32(g_err));
                } else {
                    float64x2_t sv0 = vdupq_n_f64(0.0);
                    float64x2_t sv1 = vdupq_n_f64(0.0);
                    float64x2_t ev0 = vdupq_n_f64(0.0);
                    float64x2_t ev1 = vdupq_n_f64(0.0);
                    for (int i = 0; i < 32; i += 16) {
                        float32x4_t f0 = vld1q_f32(gp + i + 0);
                        float32x4_t f1 = vld1q_f32(gp + i + 4);
                        float32x4_t f2 = vld1q_f32(gp + i + 8);
                        float32x4_t f3 = vld1q_f32(gp + i + 12);
                        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(f0, vinv));
                        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(f1, vinv));
                        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(f2, vinv));
                        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(f3, vinv));
                        int16x8_t h01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                        int16x8_t h23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                        int8x16_t b = vmaxq_s8(vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23)), v_min_q8);
                        vst1q_s8(q_out + g * 32 + i, b);
                        int16x8_t bh0 = vmovl_s8(vget_low_s8(b));
                        int16x8_t bh1 = vmovl_s8(vget_high_s8(b));
                        float32x4_t d0 = vsubq_f32(f0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(bh0))), vsc));
                        float32x4_t d1 = vsubq_f32(f1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(bh0))), vsc));
                        float32x4_t d2 = vsubq_f32(f2, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(bh1))), vsc));
                        float32x4_t d3 = vsubq_f32(f3, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(bh1))), vsc));
                        accum_f64_sq_x4(f0, sv0, sv1);
                        accum_f64_sq_x4(f1, sv0, sv1);
                        accum_f64_sq_x4(f2, sv0, sv1);
                        accum_f64_sq_x4(f3, sv0, sv1);
                        accum_f64_sq_x4(d0, ev0, ev1);
                        accum_f64_sq_x4(d1, ev0, ev1);
                        accum_f64_sq_x4(d2, ev0, ev1);
                        accum_f64_sq_x4(d3, ev0, ev1);
                    }
                    float64x2_t ss = vaddq_f64(sv0, sv1);
                    float64x2_t es = vaddq_f64(ev0, ev1);
                    local_sig += vgetq_lane_f64(ss, 0) + vgetq_lane_f64(ss, 1);
                    local_err += vgetq_lane_f64(es, 0) + vgetq_lane_f64(es, 1);
                }
            }
#else
            bool row_nf = false;
            bool row_nz = false;
            for (int i = 0; i < 128; ++i) {
                float raw = in_r[i];
                uint32_t bits = 0u;
                std::memcpy(&bits, &raw, sizeof(uint32_t));
                if ((bits & 0x7F800000u) == 0x7F800000u) {
                    row_nf = true;
                }
                if ((bits & 0x7FFFFFFFu) != 0u) {
                    row_nz = true;
                }
                buf[i] = raw * signs[i];
            }
            if (row_nf) {
                local_nonfin = 1;
                std::memset(q_out, 0, 128);
                std::memset(s_out, 0, 4 * sizeof(uint16_t));
                continue;
            }
            fwht128_inplace(buf);
            bool any_group_nz = false;
            for (int g = 0; g < 4; ++g) {
                float* gp = buf + g * 32;
                float amax = 0.0f;
                bool grp_nf = false;
                for (int i = 0; i < 32; ++i) {
                    float v = gp[i] * kInvSqrt128;
                    gp[i] = v;
                    if (f32_is_nonfinite_bits(v)) {
                        grp_nf = true;
                    } else {
                        float av = std::fabs(v);
                        if (av > amax) {
                            amax = av;
                        }
                    }
                }
                if (grp_nf) {
                    local_nonfin = 1;
                    s_out[g] = 0u;
                    std::memset(q_out + g * 32, 0, 32);
                    continue;
                }
                if (amax == 0.0f) {
                    s_out[g] = 0u;
                    std::memset(q_out + g * 32, 0, 32);
                    continue;
                }
                any_group_nz = true;
                float sc_f = amax / 127.0f;
                if (sc_f > 65504.0f) {
                    sc_f = 65504.0f;
                }
                uint16_t sc_u16 = f32_to_fp16_bits(sc_f);
                if (sc_u16 == 0u) {
                    sc_u16 = 0x0001u;
                }
                s_out[g] = sc_u16;
                float sc_q = fp16_bits_to_f32(sc_u16);
                float inv_sc = 1.0f / sc_q;
                for (int i = 0; i < 32; ++i) {
                    float scaled = gp[i] * inv_sc;
                    if (scaled < -127.0f) {
                        scaled = -127.0f;
                    } else if (scaled > 127.0f) {
                        scaled = 127.0f;
                    }
                    int8_t qi = static_cast<int8_t>(std::nearbyintf(scaled));
                    q_out[g * 32 + i] = qi;
                    if (want_snr) {
                        double fv = static_cast<double>(gp[i]);
                        double dv = static_cast<double>(gp[i] - static_cast<float>(qi) * sc_q);
                        local_sig += fv * fv;
                        local_err += dv * dv;
                    }
                }
            }
            if (row_nz && !any_group_nz) {
                local_nonfin = 1;
            }
#endif
        }

        nonfin_acc[static_cast<size_t>(tid)] = local_nonfin;
        if (want_snr) {
            sig_acc[static_cast<size_t>(tid)] = local_sig;
            err_acc[static_cast<size_t>(tid)] = local_err;
        }
    };

    run_parallel(n_tasks, worker);

    double total_sig = 0.0;
    double total_err = 0.0;
    int any_nonfin = 0;
    for (int t = 0; t < n_tasks; ++t) {
        size_t idx = static_cast<size_t>(t);
        any_nonfin |= nonfin_acc[idx];
        if (want_snr) {
            total_sig += sig_acc[idx];
            total_err += err_acc[idx];
        }
    }
    if (out_sig_energy != nullptr) *out_sig_energy = total_sig;
    if (out_err_energy != nullptr) *out_err_energy = total_err;
    if (out_has_nonfinite != nullptr) *out_has_nonfinite = any_nonfin;
    return 0;
}

int state_codec_rht128_decode(
    const int8_t* __restrict__ src_q,
    const uint16_t* __restrict__ src_sc_f16,
    float* __restrict__ dst,
    int64_t n_rows,
    int64_t rows_per_head,
    uint64_t seed,
    int n_threads
) {
    if (n_rows < 0 || rows_per_head < 0) {
        return -1;
    }
    if (n_rows == 0) {
        return 0;
    }
    if (src_q == nullptr || src_sc_f16 == nullptr || dst == nullptr) {
        return -1;
    }

    const int n_tasks = choose_task_count(n_rows, n_threads, 32);
    auto worker = [&](int tid) {
        int64_t r0 = 0;
        int64_t r1 = 0;
        compute_chunk_bounds(n_rows, tid, n_tasks, r0, r1);
        if (r0 >= r1) {
            return;
        }
        alignas(64) float buf[128];
        alignas(64) float signs[128];
        uint64_t cur_head = UINT64_MAX;
#if STATE_CODEC_USE_ARM64_NEON
        const float32x4_t v_inv_sqrt128 = vdupq_n_f32(kInvSqrt128);
#endif
        for (int64_t r = r0; r < r1; ++r) {
            uint64_t head_id = (rows_per_head > 0)
                ? static_cast<uint64_t>(r / rows_per_head)
                : 0ULL;
            if (head_id != cur_head) {
                fill_rademacher_signs_128(seed, head_id, signs);
                cur_head = head_id;
            }
            const int8_t* q_in = src_q + r * 128;
            const uint16_t* s_in = src_sc_f16 + r * 4;
            float* out_r = dst + r * 128;

#if STATE_CODEC_USE_ARM64_NEON
            // Pass 1: Fused dequantize (g=0..3) + FWHT stages h=1,2,4,8,16 directly in registers -> 1 write to buf.
            float32x4_t vsc4 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s_in)));
            alignas(16) float sc_arr[4];
            vst1q_f32(sc_arr, vsc4);
            for (int g = 0; g < 4; ++g) {
                float32x4_t vsc = vdupq_n_f32(sc_arr[g]);
                const int8_t* qp = q_in + g * 32;
                int8x16_t b_lo = vld1q_s8(qp + 0);
                int16x8_t h0 = vmovl_s8(vget_low_s8(b_lo));
                int16x8_t h1 = vmovl_s8(vget_high_s8(b_lo));
                float32x4_t a0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vsc);
                float32x4_t a1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vsc);
                float32x4_t a2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vsc);
                float32x4_t a3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vsc);
                fwht16_regs_neon(a0, a1, a2, a3);

                int8x16_t b_hi = vld1q_s8(qp + 16);
                int16x8_t h2 = vmovl_s8(vget_low_s8(b_hi));
                int16x8_t h3 = vmovl_s8(vget_high_s8(b_hi));
                float32x4_t b0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h2))), vsc);
                float32x4_t b1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h2))), vsc);
                float32x4_t b2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h3))), vsc);
                float32x4_t b3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h3))), vsc);
                fwht16_regs_neon(b0, b1, b2, b3);

                float* bp = buf + g * 32;
                vst1q_f32(bp + 0, vaddq_f32(a0, b0));
                vst1q_f32(bp + 4, vaddq_f32(a1, b1));
                vst1q_f32(bp + 8, vaddq_f32(a2, b2));
                vst1q_f32(bp + 12, vaddq_f32(a3, b3));
                vst1q_f32(bp + 16, vsubq_f32(a0, b0));
                vst1q_f32(bp + 20, vsubq_f32(a1, b1));
                vst1q_f32(bp + 24, vsubq_f32(a2, b2));
                vst1q_f32(bp + 28, vsubq_f32(a3, b3));
            }
            // Pass 2: Fused FWHT stages h=32,64 + inv_sqrt128 + Rademacher sign flip -> direct store to out_r.
            for (int j = 0; j < 32; j += 4) {
                float32x4_t v0 = vld1q_f32(buf + j);
                float32x4_t v1 = vld1q_f32(buf + 32 + j);
                float32x4_t v2 = vld1q_f32(buf + 64 + j);
                float32x4_t v3 = vld1q_f32(buf + 96 + j);
                float32x4_t s0 = vaddq_f32(v0, v1);
                float32x4_t d0 = vsubq_f32(v0, v1);
                float32x4_t s1 = vaddq_f32(v2, v3);
                float32x4_t d1 = vsubq_f32(v2, v3);
                vst1q_f32(out_r + j, vmulq_f32(vmulq_f32(vaddq_f32(s0, s1), v_inv_sqrt128), vld1q_f32(signs + j)));
                vst1q_f32(out_r + 32 + j, vmulq_f32(vmulq_f32(vaddq_f32(d0, d1), v_inv_sqrt128), vld1q_f32(signs + 32 + j)));
                vst1q_f32(out_r + 64 + j, vmulq_f32(vmulq_f32(vsubq_f32(s0, s1), v_inv_sqrt128), vld1q_f32(signs + 64 + j)));
                vst1q_f32(out_r + 96 + j, vmulq_f32(vmulq_f32(vsubq_f32(d0, d1), v_inv_sqrt128), vld1q_f32(signs + 96 + j)));
            }
#else
            for (int g = 0; g < 4; ++g) {
                float sc = fp16_bits_to_f32(s_in[g]);
                for (int i = 0; i < 32; ++i) {
                    buf[g * 32 + i] = static_cast<float>(q_in[g * 32 + i]) * sc;
                }
            }
            fwht128_inplace(buf);
            for (int i = 0; i < 128; ++i) {
                out_r[i] = (buf[i] * kInvSqrt128) * signs[i];
            }
#endif
        }
    };

    run_parallel(n_tasks, worker);
    return 0;
}

int state_codec_fp16_encode(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst_f16,
    int64_t n_elems,
    int n_threads,
    double* out_sig_energy,
    double* out_err_energy,
    int* out_has_nonfinite
) {
    if (n_elems < 0) {
        return -1;
    }
    if (n_elems == 0) {
        if (out_sig_energy != nullptr) *out_sig_energy = 0.0;
        if (out_err_energy != nullptr) *out_err_energy = 0.0;
        if (out_has_nonfinite != nullptr) *out_has_nonfinite = 0;
        return 0;
    }
    if (src == nullptr || dst_f16 == nullptr) {
        return -1;
    }

    const bool want_snr = (out_sig_energy != nullptr || out_err_energy != nullptr);
    const int n_tasks = choose_task_count(n_elems, n_threads, 4096);
    std::vector<double> sig_acc(static_cast<size_t>(n_tasks), 0.0);
    std::vector<double> err_acc(static_cast<size_t>(n_tasks), 0.0);
    std::vector<int> nonfin_acc(static_cast<size_t>(n_tasks), 0);

    auto worker = [&](int tid) {
        int64_t i0 = 0;
        int64_t i1 = 0;
        compute_chunk_bounds(n_elems, tid, n_tasks, i0, i1);
        int local_nonfin = 0;
        double local_sig = 0.0;
        double local_err = 0.0;
#if STATE_CODEC_USE_ARM64_NEON
        const uint16x4_t v_h_exp = vdup_n_u16(0x7C00u);
        float64x2_t sig_v0 = vdupq_n_f64(0.0);
        float64x2_t sig_v1 = vdupq_n_f64(0.0);
        float64x2_t err_v0 = vdupq_n_f64(0.0);
        float64x2_t err_v1 = vdupq_n_f64(0.0);
        uint16x4_t nf_v = vdup_n_u16(0u);
        int64_t i = i0;
        for (; i + 4 <= i1; i += 4) {
            float32x4_t f = vld1q_f32(src + i);
            float16x4_t h = vcvt_f16_f32(f);
            uint16x4_t u = vreinterpret_u16_f16(h);
            vst1_u16(dst_f16 + i, u);
            // Catches both input NaN/Inf AND FP16 overflow (>= 65520 -> Inf) in 1 mask!
            uint16x4_t lane_nf = vceq_u16(vand_u16(u, v_h_exp), v_h_exp);
            nf_v = vorr_u16(nf_v, lane_nf);
            if (want_snr) {
                if (vmaxv_u16(lane_nf) == 0u) {
                    float32x4_t back = vcvt_f32_f16(h);
                    float32x4_t diff = vsubq_f32(f, back);
                    accum_f64_sq_x4(f, sig_v0, sig_v1);
                    accum_f64_sq_x4(diff, err_v0, err_v1);
                } else {
                    for (int k = 0; k < 4; ++k) {
                        uint16_t uk = dst_f16[i + k];
                        if ((uk & 0x7C00u) != 0x7C00u) {
                            float vk = src[i + k];
                            double fv = static_cast<double>(vk);
                            double dv = static_cast<double>(vk - fp16_bits_to_f32(uk));
                            local_sig += fv * fv;
                            local_err += dv * dv;
                        }
                    }
                }
            }
        }
        if (vmaxv_u16(nf_v) != 0u) {
            local_nonfin = 1;
        }
        if (want_snr) {
            float64x2_t ssum = vaddq_f64(sig_v0, sig_v1);
            float64x2_t esum = vaddq_f64(err_v0, err_v1);
            local_sig += vgetq_lane_f64(ssum, 0) + vgetq_lane_f64(ssum, 1);
            local_err += vgetq_lane_f64(esum, 0) + vgetq_lane_f64(esum, 1);
        }
        for (; i < i1; ++i) {
            float v = src[i];
            uint16_t u = f32_to_fp16_bits(v);
            dst_f16[i] = u;
            if ((u & 0x7C00u) == 0x7C00u) {
                local_nonfin = 1;
            } else if (want_snr) {
                double fv = static_cast<double>(v);
                double dv = static_cast<double>(v - fp16_bits_to_f32(u));
                local_sig += fv * fv;
                local_err += dv * dv;
            }
        }
#else
        for (int64_t i = i0; i < i1; ++i) {
            float v = src[i];
            uint16_t u = f32_to_fp16_bits(v);
            dst_f16[i] = u;
            if ((u & 0x7C00u) == 0x7C00u) {
                local_nonfin = 1;
            } else if (want_snr) {
                double fv = static_cast<double>(v);
                double dv = static_cast<double>(v - fp16_bits_to_f32(u));
                local_sig += fv * fv;
                local_err += dv * dv;
            }
        }
#endif
        nonfin_acc[static_cast<size_t>(tid)] = local_nonfin;
        sig_acc[static_cast<size_t>(tid)] = local_sig;
        err_acc[static_cast<size_t>(tid)] = local_err;
    };

    run_parallel(n_tasks, worker);

    double total_sig = 0.0;
    double total_err = 0.0;
    int any_nonfin = 0;
    for (int t = 0; t < n_tasks; ++t) {
        size_t idx = static_cast<size_t>(t);
        any_nonfin |= nonfin_acc[idx];
        total_sig += sig_acc[idx];
        total_err += err_acc[idx];
    }
    if (out_sig_energy != nullptr) *out_sig_energy = total_sig;
    if (out_err_energy != nullptr) *out_err_energy = total_err;
    if (out_has_nonfinite != nullptr) *out_has_nonfinite = any_nonfin;
    return 0;
}

int state_codec_fp16_decode(
    const uint16_t* __restrict__ src_f16,
    float* __restrict__ dst,
    int64_t n_elems,
    int n_threads
) {
    if (n_elems < 0) {
        return -1;
    }
    if (n_elems == 0) {
        return 0;
    }
    if (src_f16 == nullptr || dst == nullptr) {
        return -1;
    }

    const int n_tasks = choose_task_count(n_elems, n_threads, 4096);
    auto worker = [&](int tid) {
        int64_t i0 = 0;
        int64_t i1 = 0;
        compute_chunk_bounds(n_elems, tid, n_tasks, i0, i1);
#if STATE_CODEC_USE_ARM64_NEON
        int64_t i = i0;
        for (; i + 4 <= i1; i += 4) {
            vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src_f16 + i))));
        }
        for (; i < i1; ++i) {
            dst[i] = fp16_bits_to_f32(src_f16[i]);
        }
#else
        for (int64_t i = i0; i < i1; ++i) {
            dst[i] = fp16_bits_to_f32(src_f16[i]);
        }
#endif
    };

    run_parallel(n_tasks, worker);
    return 0;
}

}  // extern "C"
"""


def get_state_codec_cpp_source() -> str:
    """Return the embedded standalone C++17 ARM64 NEON + portable source string."""
    return _STATE_CODEC_CPP_SOURCE


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("FAST_SHARED_STATE_CODEC_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "fast-shared" / "state_codec_neon").resolve()


def _detect_cxx_compiler() -> str | None:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found
    for candidate in ("clang++", "g++", "c++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _compiler_fingerprint(cxx: str) -> str:
    cached = _CXX_FINGERPRINT_CACHE.get(cxx)
    if cached is not None:
        return cached
    try:
        out = subprocess.check_output(
            [cxx, "--version"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=3.0,
        )
        first = out.splitlines()[0].strip() if out else ""
    except Exception:
        first = ""
    fp = f"{cxx}|{first}"
    _CXX_FINGERPRINT_CACHE[cxx] = fp
    return fp


def _bind_state_codec_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    p = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cu64 = ctypes.c_uint64

    lib.state_codec_kernel_isa.argtypes = []
    lib.state_codec_kernel_isa.restype = ctypes.c_char_p

    lib.state_codec_fill_signs_128.argtypes = [cu64, cu64, p]
    lib.state_codec_fill_signs_128.restype = None

    lib.state_codec_rht128_encode.argtypes = [p, p, p, ci64, ci64, cu64, ci, p, p, p]
    lib.state_codec_rht128_encode.restype = ci

    lib.state_codec_rht128_decode.argtypes = [p, p, p, ci64, ci64, cu64, ci]
    lib.state_codec_rht128_decode.restype = ci

    lib.state_codec_fp16_encode.argtypes = [p, p, ci64, ci, p, p, p]
    lib.state_codec_fp16_encode.restype = ci

    lib.state_codec_fp16_decode.argtypes = [p, p, ci64, ci]
    lib.state_codec_fp16_decode.restype = ci
    return lib


def get_state_codec_lib(
    *,
    force_portable: bool = False,
    force_rebuild: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[str, ctypes.CDLL | None]:
    """Compile (if needed) and load the standalone C++17 RHT-128 StateTier codec shared library.

    Returns ``(isa_name, cdll)`` where ``isa_name`` is ``"neon"``, ``"portable_cpp"``, or ``"numpy"``.
    Uses atomic temp-file compilation + ``os.replace`` so concurrent processes never observe partial binaries.
    """
    try:
        resolved_cache = (
            Path(cache_dir).expanduser().resolve() if cache_dir is not None else _default_cache_dir()
        )
    except (OSError, RuntimeError):
        return "numpy", None
    cache_key = (str(resolved_cache), bool(force_portable))

    with _LIB_LOCK:
        if not force_rebuild and cache_key in _LIB_CACHE:
            cached = _LIB_CACHE[cache_key]
            if cached is None:
                return "numpy", None
            return cached.state_codec_kernel_isa().decode("ascii"), cached

        cxx = _detect_cxx_compiler()
        if cxx is None:
            _LIB_CACHE[cache_key] = None
            return "numpy", None

        sys_name = platform.system().lower()
        machine = platform.machine().lower()
        mode_tag = "portable" if force_portable else "native"
        src_bytes = _STATE_CODEC_CPP_SOURCE.encode("utf-8")
        cxx_fp = _compiler_fingerprint(cxx)
        digest = hashlib.sha256(
            src_bytes + f"|{cxx_fp}|{sys_name}|{machine}|{mode_tag}".encode("utf-8")
        ).hexdigest()[:16]
        ext = ".dylib" if sys_name == "darwin" else ".so"
        try:
            resolved_cache.mkdir(parents=True, exist_ok=True)
            out_lib = resolved_cache / f"libstate_codec_rht128_{mode_tag}_{digest}{ext}"
            need_build = force_rebuild or not out_lib.is_file()
        except OSError:
            _LIB_CACHE[cache_key] = None
            return "numpy", None

        if need_build:
            tag = f"{os.getpid()}_{threading.get_ident()}"
            tmp_cpp = resolved_cache / f".tmp_{tag}_{digest}.cpp"
            tmp_lib = resolved_cache / f".tmp_{tag}_{out_lib.name}"
            try:
                try:
                    tmp_cpp.write_bytes(src_bytes)
                except OSError:
                    _LIB_CACHE[cache_key] = None
                    return "numpy", None
                cmd = [
                    cxx,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                ]
                if force_portable:
                    cmd.append("-DSTATE_CODEC_FORCE_PORTABLE=1")
                elif machine in ("arm64", "aarch64") and sys_name == "darwin":
                    cmd.append("-mcpu=native")
                if sys_name != "darwin" or force_portable:
                    cmd.append("-pthread")
                cmd.extend([str(tmp_cpp), "-o", str(tmp_lib)])
                try:
                    subprocess.run(
                        cmd,
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    os.replace(tmp_lib, out_lib)
                except (subprocess.CalledProcessError, OSError):
                    try:
                        if tmp_lib.exists():
                            tmp_lib.unlink()
                    except OSError:
                        pass
                    if not force_portable:
                        fallback_cmd = [
                            cxx,
                            "-O3",
                            "-std=c++17",
                            "-shared",
                            "-fPIC",
                            "-DSTATE_CODEC_FORCE_PORTABLE=1",
                            "-pthread",
                            str(tmp_cpp),
                            "-o",
                            str(tmp_lib),
                        ]
                        try:
                            subprocess.run(
                                fallback_cmd,
                                check=True,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                            )
                            os.replace(tmp_lib, out_lib)
                        except (subprocess.CalledProcessError, OSError):
                            try:
                                if tmp_lib.exists():
                                    tmp_lib.unlink()
                            except OSError:
                                pass
                            _LIB_CACHE[cache_key] = None
                            return "numpy", None
                    else:
                        _LIB_CACHE[cache_key] = None
                        return "numpy", None
            finally:
                try:
                    if tmp_cpp.exists():
                        tmp_cpp.unlink()
                except OSError:
                    pass

        try:
            lib = _bind_state_codec_lib(ctypes.CDLL(str(out_lib)))
            isa_bytes = lib.state_codec_kernel_isa()
            isa_name = isa_bytes.decode("ascii") if isa_bytes else ""
            if isa_name not in ("neon", "portable_cpp"):
                raise ValueError(f"Unexpected state_codec_kernel_isa: {isa_name!r}")
        except (OSError, AttributeError, UnicodeDecodeError, ValueError):
            _LIB_CACHE[cache_key] = None
            return "numpy", None

        _LIB_CACHE[cache_key] = lib
        return isa_name, lib


def state_codec_available(*, force_portable: bool = False) -> bool:
    """Return True when a compiled C++17 RHT-128 shared library is available."""
    _, lib = get_state_codec_lib(force_portable=force_portable)
    return lib is not None


def default_n_threads() -> int:
    """Default thread count for RHT-128 CPU encode/decode (capped at 8 threads)."""
    return min(8, max(1, int(os.cpu_count() or 1)))


def _resolve_backend(backend: CodecBackend) -> tuple[str, ctypes.CDLL | None]:
    norm = str(backend).strip().lower()
    if norm == "numpy":
        return "numpy", None
    if norm == "portable_cpp":
        isa, lib = get_state_codec_lib(force_portable=True)
        if lib is None:
            raise RuntimeError("backend='portable_cpp' requested but C++17 compiler is unavailable")
        return isa, lib
    if norm == "neon":
        isa, lib = get_state_codec_lib(force_portable=False)
        if lib is None or isa != "neon":
            raise RuntimeError(f"backend='neon' requested but resolved ISA is {isa!r}")
        return isa, lib
    if norm == "auto":
        return get_state_codec_lib(force_portable=False)
    raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'neon', 'portable_cpp', or 'numpy'")


def _splitmix64_next(state: int) -> tuple[int, int]:
    st = (state + _GOLDEN_GAMMA) & _MASK64
    z = st
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return st, (z ^ (z >> 31)) & _MASK64


def derive_layer_seed(base_seed: int = RHT128_DEFAULT_SEED, layer_idx: int = 0) -> int:
    """Deterministically mix ``(base_seed, layer_idx)`` into a uint64 SplitMix64 seed."""
    if isinstance(base_seed, bool) or isinstance(layer_idx, bool):
        raise TypeError("base_seed and layer_idx must be integers, not bool")
    if int(layer_idx) < 0:
        raise ValueError(f"layer_idx must be non-negative, got {layer_idx}")
    st = ((int(base_seed) & _MASK64) ^ ((int(layer_idx) & _MASK64) * _GOLDEN_GAMMA)) & _MASK64
    _, mixed = _splitmix64_next(st)
    return mixed


def rht128_signs(seed: int = RHT128_DEFAULT_SEED, head_idx: int = 0) -> "np.ndarray":
    """Return the deterministic 128-element ``+/-1.0`` float32 Rademacher sign vector for ``(seed, head_idx)``."""
    import numpy as np

    if isinstance(seed, bool) or isinstance(head_idx, bool):
        raise TypeError("seed and head_idx must be integers, not bool")
    if int(head_idx) < 0:
        raise ValueError(f"head_idx must be non-negative, got {head_idx}")
    st = ((int(seed) & _MASK64) ^ ((int(head_idx) & _MASK64) * _GOLDEN_GAMMA)) & _MASK64
    st, w0 = _splitmix64_next(st)
    _, w1 = _splitmix64_next(st)
    out = np.empty((RHT128_BLOCK_SIZE,), dtype=np.float32)
    for i in range(64):
        out[i] = np.float32(1.0) if ((w0 >> i) & 1) else np.float32(-1.0)
    for i in range(64):
        out[64 + i] = np.float32(1.0) if ((w1 >> i) & 1) else np.float32(-1.0)
    return out


def _infer_rows_per_head(shape: tuple[int, ...], rows_per_head: int | None) -> int:
    if rows_per_head is not None:
        if isinstance(rows_per_head, bool):
            raise TypeError("rows_per_head must be an int or None")
        rph = int(rows_per_head)
        if rph < 0 or rph > 0x7FFFFFFFFFFFFFFF:
            raise ValueError(f"rows_per_head must be in [0, 2^63 - 1], got {rows_per_head}")
        return rph
    if len(shape) >= 3:
        return int(shape[-2]) * (int(shape[-1]) // RHT128_BLOCK_SIZE)
    return 0  # Single head (head_idx = 0) for 1D/2D inputs


def _normalize_n_threads(n_threads: int) -> int:
    if isinstance(n_threads, bool):
        raise TypeError("n_threads must be an int, not bool")
    nt = int(n_threads)
    if nt <= 0:
        return default_n_threads()
    return min(64, nt)


def _energy_to_snr_db(sig_energy: float, err_energy: float) -> float:
    if not (math.isfinite(sig_energy) and math.isfinite(err_energy)):
        return float("-inf")
    if err_energy <= 0.0:
        return float("inf")
    if sig_energy <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig_energy / err_energy)


def _fwht128_numpy_exact(a: "np.ndarray") -> "np.ndarray":
    """Exact float32 7-stage butterfly FWHT-128 matching C++ stage order (h=1,2,4,8,16,32,64)."""
    import numpy as np

    x = np.array(a, dtype=np.float32, copy=True).reshape(-1, 128)
    h = 1
    with np.errstate(over="ignore", invalid="ignore"):
        while h < 128:
            xv = x.reshape(-1, 128 // (2 * h), 2, h)
            u = xv[:, :, 0, :].copy()
            v = xv[:, :, 1, :].copy()
            xv[:, :, 0, :] = u + v
            xv[:, :, 1, :] = u - v
            h <<= 1
    return x


def _rht128_encode_numpy(
    arr_f32: "np.ndarray",
    *,
    seed: int,
    rows_per_head: int,
    compute_snr: bool,
) -> tuple["np.ndarray", "np.ndarray", float, bool]:
    import numpy as np

    n_rows = int(arr_f32.size) // RHT128_BLOCK_SIZE
    codes = np.zeros((n_rows, RHT128_BLOCK_SIZE), dtype=np.int8)
    scales = np.zeros((n_rows, RHT128_GROUPS_PER_BLOCK), dtype=np.uint16)
    if n_rows == 0:
        return codes, scales, (float("inf") if compute_snr else float("nan")), False

    flat = arr_f32.reshape(n_rows, RHT128_BLOCK_SIZE)
    inv_sqrt128 = np.float32(RHT128_INV_SQRT128)
    has_nonfin = False
    sig_energy = 0.0
    err_energy = 0.0

    # Process head-by-head in vectorized NumPy blocks (bit-exact with C++ per-row math).
    block_rows = rows_per_head if rows_per_head > 0 else n_rows
    n_blocks = (n_rows + block_rows - 1) // block_rows
    for b_idx in range(n_blocks):
        r0 = b_idx * block_rows
        r1 = min(n_rows, r0 + block_rows)
        head_id = b_idx if rows_per_head > 0 else 0
        signs = rht128_signs(seed, head_id)
        chunk = flat[r0:r1]

        row_fin = np.all(np.isfinite(chunk), axis=1)
        if not bool(np.all(row_fin)):
            has_nonfin = True
        if not bool(np.any(row_fin)):
            continue

        valid_rows = np.flatnonzero(row_fin)
        valid_chunk = chunk[valid_rows]
        row_nz = np.any(valid_chunk != np.float32(0.0), axis=1)
        rot = _fwht128_numpy_exact(valid_chunk * signs[None, :])
        rot_s = (rot * inv_sqrt128).reshape(-1, RHT128_GROUPS_PER_BLOCK, RHT128_GROUP_SIZE)

        grp_fin = np.all(np.isfinite(rot_s), axis=2)
        if not bool(np.all(grp_fin)):
            has_nonfin = True

        safe_rot = np.where(grp_fin[:, :, None], rot_s, np.float32(0.0))
        amax = np.max(np.abs(safe_rot), axis=2)
        if bool(np.any(row_nz & ~np.any(amax > np.float32(0.0), axis=1))):
            has_nonfin = True
        nonzero = grp_fin & (amax > np.float32(0.0))

        sc_f = np.minimum(amax / np.float32(127.0), np.float32(65504.0))
        sc_u16 = sc_f.astype(np.float16).view(np.uint16)
        sc_u16 = np.where(nonzero & (sc_u16 == 0), np.uint16(1), sc_u16)
        sc_u16 = np.where(nonzero, sc_u16, np.uint16(0))

        sc_q = sc_u16.view(np.float16).astype(np.float32)
        inv_sc = np.where(nonzero, np.float32(1.0) / np.where(nonzero, sc_q, np.float32(1.0)), np.float32(0.0))

        scaled = np.clip(safe_rot * inv_sc[:, :, None], np.float32(-127.0), np.float32(127.0))
        q_blk = np.rint(scaled).astype(np.int8)
        q_blk = np.where(nonzero[:, :, None], q_blk, np.int8(0))

        codes[r0 + valid_rows] = q_blk.reshape(-1, RHT128_BLOCK_SIZE)
        scales[r0 + valid_rows] = sc_u16

        if compute_snr:
            active_mask = nonzero[:, :, None]
            fv = np.where(active_mask, safe_rot, np.float32(0.0)).astype(np.float64)
            dq = (q_blk.astype(np.float32) * sc_q[:, :, None]).astype(np.float32)
            dv = np.where(active_mask, safe_rot - dq, np.float32(0.0)).astype(np.float64)
            sig_energy += float(np.sum(fv * fv))
            err_energy += float(np.sum(dv * dv))

    if compute_snr:
        snr = float("-inf") if has_nonfin else _energy_to_snr_db(sig_energy, err_energy)
    else:
        snr = float("nan")
    return codes, scales, snr, has_nonfin


def _rht128_decode_numpy(
    codes_i8: "np.ndarray",
    scales_u16: "np.ndarray",
    *,
    seed: int,
    rows_per_head: int,
    out_flat: "np.ndarray",
) -> None:
    import numpy as np

    n_rows = int(codes_i8.shape[0])
    if n_rows == 0:
        return
    inv_sqrt128 = np.float32(RHT128_INV_SQRT128)
    block_rows = rows_per_head if rows_per_head > 0 else n_rows
    n_blocks = (n_rows + block_rows - 1) // block_rows
    for b_idx in range(n_blocks):
        r0 = b_idx * block_rows
        r1 = min(n_rows, r0 + block_rows)
        head_id = b_idx if rows_per_head > 0 else 0
        signs = rht128_signs(seed, head_id)
        q_blk = codes_i8[r0:r1].reshape(-1, RHT128_GROUPS_PER_BLOCK, RHT128_GROUP_SIZE).astype(np.float32)
        s_blk = scales_u16[r0:r1].view(np.float16).astype(np.float32)[:, :, None]
        deq = (q_blk * s_blk).reshape(-1, RHT128_BLOCK_SIZE)
        inv = _fwht128_numpy_exact(deq)
        out_flat[r0:r1] = (inv * inv_sqrt128) * signs[None, :]


@dataclass(frozen=True)
class Rht128EncodedState:
    """Raw RHT-128 + StateTier ``g=32`` FP16-scale encoded representation."""

    codes_i8: Any  # np.ndarray(int8) contiguous
    scales_u16: Any  # np.ndarray(uint16) contiguous (IEEE-754 float16 bit patterns)
    shape: tuple[int, ...]
    seed: int
    rows_per_head: int
    snr_db: float
    has_nonfinite: bool
    isa: str

    @property
    def raw_nbytes(self) -> int:
        return int(math.prod(self.shape)) * 4

    @property
    def compressed_nbytes(self) -> int:
        return int(self.codes_i8.nbytes) + int(self.scales_u16.nbytes)


@dataclass(frozen=True)
class RestingStatePacket:
    """Adaptive resting GDN state packet with 1-bit FP16 passthrough & fail-closed FP32 fallback."""

    mode: PacketMode
    fp16_passthrough: bool
    shape: tuple[int, ...]
    seed: int
    rows_per_head: int
    codes_i8: Any | None  # np.ndarray(int8) when mode == "rht128_vint8_g32_fp16"
    scales_u16: Any | None  # np.ndarray(uint16) when mode == "rht128_vint8_g32_fp16"
    raw_payload: Any | None  # np.ndarray(uint16 fp16 bits) or np.ndarray(float32) when passthrough
    snr_db: float
    raw_nbytes: int
    compressed_nbytes: int
    fallback_reason: str
    isa: str


def rht128_encode(
    x: Any,
    *,
    seed: int = RHT128_DEFAULT_SEED,
    rows_per_head: int | None = None,
    compute_snr: bool = True,
    n_threads: int = 0,
    backend: CodecBackend = "auto",
    out_codes: Any | None = None,
    out_scales: Any | None = None,
) -> Rht128EncodedState:
    """Encode an FP32 tensor with ``shape[-1] % 128 == 0`` using RHT-128 + StateTier ``g=32`` FP16 scales."""
    import numpy as np

    if isinstance(seed, bool):
        raise TypeError("seed must be an integer, not bool")
    seed_u64 = int(seed) & _MASK64
    raw = np.asarray(x, dtype=np.float32)
    if raw.ndim == 0:
        raise ValueError("Expected >= 1D array with last dim multiple of 128, got scalar shape ()")
    arr = np.ascontiguousarray(raw, dtype=np.float32)
    shape = tuple(int(d) for d in arr.shape)
    if shape[-1] == 0 or (shape[-1] % RHT128_BLOCK_SIZE) != 0:
        raise ValueError(
            f"Last dimension must be a positive multiple of {RHT128_BLOCK_SIZE}, got shape {shape}"
        )
    rph = _infer_rows_per_head(shape, rows_per_head)
    n_rows = int(arr.size) // RHT128_BLOCK_SIZE
    scales_shape = shape[:-1] + (shape[-1] // RHT128_GROUP_SIZE,)

    if out_codes is not None:
        if (
            not isinstance(out_codes, np.ndarray)
            or out_codes.dtype != np.int8
            or not out_codes.flags.c_contiguous
            or not out_codes.flags.writeable
            or tuple(out_codes.shape) != shape
        ):
            raise ValueError(f"out_codes must be a writeable C-contiguous int8 ndarray of shape {shape}")
        codes = out_codes
    else:
        codes = np.empty(shape, dtype=np.int8)

    if out_scales is not None:
        if (
            not isinstance(out_scales, np.ndarray)
            or out_scales.dtype != np.uint16
            or not out_scales.flags.c_contiguous
            or not out_scales.flags.writeable
            or tuple(out_scales.shape) != scales_shape
        ):
            raise ValueError(f"out_scales must be a writeable C-contiguous uint16 ndarray of shape {scales_shape}")
        scales = out_scales
    else:
        scales = np.empty(scales_shape, dtype=np.uint16)

    if (
        np.shares_memory(arr, codes)
        or np.shares_memory(raw, codes)
        or np.shares_memory(arr, scales)
        or np.shares_memory(raw, scales)
        or np.shares_memory(codes, scales)
    ):
        raise ValueError("out_codes and out_scales must not overlap with input x or each other")

    nt = _normalize_n_threads(n_threads)
    isa, lib = _resolve_backend(backend)

    if n_rows == 0:
        return Rht128EncodedState(
            codes_i8=codes,
            scales_u16=scales,
            shape=shape,
            seed=seed_u64,
            rows_per_head=rph,
            snr_db=float("inf") if compute_snr else float("nan"),
            has_nonfinite=False,
            isa=isa,
        )

    if lib is None:
        codes_2d, scales_2d, snr, has_nf = _rht128_encode_numpy(
            arr, seed=seed_u64, rows_per_head=rph, compute_snr=bool(compute_snr)
        )
        np.copyto(codes, codes_2d.reshape(shape))
        np.copyto(scales, scales_2d.reshape(scales_shape))
        return Rht128EncodedState(
            codes_i8=codes,
            scales_u16=scales,
            shape=shape,
            seed=seed_u64,
            rows_per_head=rph,
            snr_db=snr,
            has_nonfinite=has_nf,
            isa="numpy",
        )

    c_sig = ctypes.c_double(0.0)
    c_err = ctypes.c_double(0.0)
    c_nf = ctypes.c_int(0)
    rc = lib.state_codec_rht128_encode(
        arr.ctypes.data,
        codes.ctypes.data,
        scales.ctypes.data,
        ctypes.c_int64(n_rows),
        ctypes.c_int64(rph),
        ctypes.c_uint64(seed_u64),
        ctypes.c_int(nt),
        ctypes.byref(c_sig) if compute_snr else None,
        ctypes.byref(c_err) if compute_snr else None,
        ctypes.byref(c_nf),
    )
    if rc != 0:
        raise RuntimeError(f"state_codec_rht128_encode failed with rc={rc}")
    has_nf = bool(c_nf.value != 0)
    if compute_snr:
        snr = float("-inf") if has_nf else _energy_to_snr_db(float(c_sig.value), float(c_err.value))
    else:
        snr = float("nan")
    return Rht128EncodedState(
        codes_i8=codes,
        scales_u16=scales,
        shape=shape,
        seed=seed_u64,
        rows_per_head=rph,
        snr_db=snr,
        has_nonfinite=has_nf,
        isa=isa,
    )


def rht128_decode(
    codes_i8: Any,
    scales_u16: Any,
    *,
    shape: tuple[int, ...] | None = None,
    seed: int = RHT128_DEFAULT_SEED,
    rows_per_head: int | None = None,
    n_threads: int = 0,
    backend: CodecBackend = "auto",
    out: Any | None = None,
) -> "np.ndarray":
    """Decode RHT-128 ``int8`` codes + ``uint16`` FP16 scales back to contiguous ``float32``."""
    import numpy as np

    if isinstance(seed, bool):
        raise TypeError("seed must be an integer, not bool")
    seed_u64 = int(seed) & _MASK64
    q_raw = np.asarray(codes_i8)
    q_arr = np.ascontiguousarray(q_raw, dtype=np.int8)
    s_raw = np.asarray(scales_u16)
    if s_raw.dtype == np.float16:
        s_arr = np.ascontiguousarray(s_raw.view(np.uint16), dtype=np.uint16)
    else:
        s_arr = np.ascontiguousarray(s_raw, dtype=np.uint16)

    raw_shape = q_arr.shape if shape is None else shape
    if any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or int(d) < 0 for d in raw_shape):
        raise ValueError(f"Invalid target shape: {raw_shape!r}")
    target_shape = tuple(int(d) for d in raw_shape)
    if len(target_shape) == 0:
        raise ValueError(f"Invalid target shape: {target_shape}")
    if target_shape[-1] == 0 or (target_shape[-1] % RHT128_BLOCK_SIZE) != 0:
        raise ValueError(
            f"Last dimension must be a positive multiple of {RHT128_BLOCK_SIZE}, got shape {target_shape}"
        )
    expected_elems = int(math.prod(target_shape))
    expected_scales = expected_elems // RHT128_GROUP_SIZE
    if int(q_arr.size) != expected_elems:
        raise ValueError(f"codes_i8 element count mismatch: expected {expected_elems}, got {q_arr.size}")
    if int(s_arr.size) != expected_scales:
        raise ValueError(f"scales_u16 element count mismatch: expected {expected_scales}, got {s_arr.size}")

    rph = _infer_rows_per_head(target_shape, rows_per_head)
    n_rows = expected_elems // RHT128_BLOCK_SIZE

    if out is not None:
        dst = out
        if (
            not isinstance(dst, np.ndarray)
            or dst.dtype != np.float32
            or not dst.flags.c_contiguous
            or not dst.flags.writeable
            or tuple(dst.shape) != target_shape
        ):
            raise ValueError(
                f"out must be a writeable C-contiguous float32 ndarray of shape {target_shape}, "
                f"got dtype={getattr(dst, 'dtype', None)} shape={getattr(dst, 'shape', None)}"
            )
    else:
        dst = np.empty(target_shape, dtype=np.float32)

    if (
        np.shares_memory(q_arr, dst)
        or np.shares_memory(q_raw, dst)
        or np.shares_memory(s_arr, dst)
        or np.shares_memory(s_raw, dst)
    ):
        raise ValueError("out buffer must not overlap with codes_i8 or scales_u16")

    nt = _normalize_n_threads(n_threads)
    _, lib = _resolve_backend(backend)

    if n_rows == 0:
        return dst
    if lib is None:
        _rht128_decode_numpy(
            q_arr.reshape(n_rows, RHT128_BLOCK_SIZE),
            s_arr.reshape(n_rows, RHT128_GROUPS_PER_BLOCK),
            seed=seed_u64,
            rows_per_head=rph,
            out_flat=dst.reshape(n_rows, RHT128_BLOCK_SIZE),
        )
        return dst

    rc = lib.state_codec_rht128_decode(
        q_arr.ctypes.data,
        s_arr.ctypes.data,
        dst.ctypes.data,
        ctypes.c_int64(n_rows),
        ctypes.c_int64(rph),
        ctypes.c_uint64(seed_u64),
        ctypes.c_int(nt),
    )
    if rc != 0:
        raise RuntimeError(f"state_codec_rht128_decode failed with rc={rc}")
    return dst


def _fp16_encode_checked(
    arr_f32: "np.ndarray",
    *,
    n_threads: int,
    isa: str,
    lib: ctypes.CDLL | None,
) -> tuple["np.ndarray", float, bool]:
    import numpy as np

    shape = tuple(int(d) for d in arr_f32.shape)
    n_elems = int(arr_f32.size)
    if n_elems == 0:
        return np.empty(shape, dtype=np.uint16), float("inf"), False

    if lib is None:
        if not bool(np.all(np.isfinite(arr_f32))):
            return np.zeros(shape, dtype=np.uint16), float("-inf"), True
        with np.errstate(over="ignore", invalid="ignore"):
            f16 = arr_f32.astype(np.float16)
        u16 = np.ascontiguousarray(f16.view(np.uint16), dtype=np.uint16)
        if bool(np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00))):
            return u16, float("-inf"), True
        back = f16.astype(np.float32)
        f64 = arr_f32.astype(np.float64)
        e64 = (arr_f32 - back).astype(np.float64)
        snr = _energy_to_snr_db(float(np.sum(f64 * f64)), float(np.sum(e64 * e64)))
        return u16, snr, False

    u16 = np.empty(shape, dtype=np.uint16)
    c_sig = ctypes.c_double(0.0)
    c_err = ctypes.c_double(0.0)
    c_nf = ctypes.c_int(0)
    rc = lib.state_codec_fp16_encode(
        arr_f32.ctypes.data,
        u16.ctypes.data,
        ctypes.c_int64(n_elems),
        ctypes.c_int(n_threads),
        ctypes.byref(c_sig),
        ctypes.byref(c_err),
        ctypes.byref(c_nf),
    )
    if rc != 0:
        raise RuntimeError(f"state_codec_fp16_encode failed with rc={rc}")
    has_nf = bool(c_nf.value != 0)
    snr = float("-inf") if has_nf else _energy_to_snr_db(float(c_sig.value), float(c_err.value))
    return u16, snr, has_nf


def _fp16_decode_fast(
    u16: "np.ndarray",
    *,
    shape: tuple[int, ...],
    n_threads: int,
    lib: ctypes.CDLL | None,
    out: Any | None = None,
) -> "np.ndarray":
    import numpy as np

    if any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or int(d) < 0 for d in shape):
        raise ValueError(f"Invalid target shape for FP16 decode: {shape!r}")
    target_shape = tuple(int(d) for d in shape)
    expected_elems = int(math.prod(target_shape)) if len(target_shape) > 0 else 1

    raw_u16 = np.asarray(u16)
    if raw_u16.dtype == np.float16:
        src = np.ascontiguousarray(raw_u16.view(np.uint16), dtype=np.uint16)
    elif raw_u16.dtype == np.uint16:
        src = np.ascontiguousarray(raw_u16, dtype=np.uint16)
    else:
        raise ValueError(f"Expected uint16 or float16 FP16 payload, got dtype={raw_u16.dtype!r}")

    if int(src.size) != expected_elems:
        raise ValueError(
            f"FP16 payload element count mismatch for shape {target_shape}: "
            f"expected {expected_elems}, got {src.size}"
        )

    if out is not None:
        dst = out
        if (
            not isinstance(dst, np.ndarray)
            or dst.dtype != np.float32
            or not dst.flags.c_contiguous
            or not dst.flags.writeable
            or tuple(dst.shape) != target_shape
        ):
            raise ValueError(f"out must be a writeable C-contiguous float32 ndarray of shape {target_shape}")
    else:
        dst = np.empty(target_shape, dtype=np.float32)
    if np.shares_memory(src, dst) or np.shares_memory(raw_u16, dst):
        raise ValueError("out buffer must not overlap with input FP16 payload")
    if expected_elems == 0:
        return dst
    if lib is None:
        with np.errstate(over="ignore", invalid="ignore"):
            f32_vals = src.view(np.float16).astype(np.float32).reshape(target_shape)
        np.copyto(dst, f32_vals)
        return dst
    rc = lib.state_codec_fp16_decode(
        src.ctypes.data,
        dst.ctypes.data,
        ctypes.c_int64(expected_elems),
        ctypes.c_int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"state_codec_fp16_decode failed with rc={rc}")
    return dst


def encode_resting_state(
    x: Any,
    *,
    layer_idx: int = 1,
    seed: int = RHT128_DEFAULT_SEED,
    min_snr_db: float = RHT128_DEFAULT_MIN_SNR_DB,
    layer0_passthrough: Layer0PassthroughMode = "fp16",
    rows_per_head: int | None = None,
    n_threads: int = 0,
    backend: CodecBackend = "auto",
) -> RestingStatePacket:
    """Adaptive resting GDN state encoder with Layer-0 & ``< min_snr_db`` FP16 passthrough + FP32 safety fallback.

    Tier selection:
      1. Ineligible shape (``ndim == 0`` or ``shape[-1] % 128 != 0`` or ``size == 0``): lossless raw FP32.
      2. ``layer_idx == 0`` with ``layer0_passthrough == 'fp16'``: FP16 passthrough if finite and
         ``fp16_snr >= min_snr_db``; otherwise lossless raw FP32.
      3. ``layer_idx == 0`` with ``layer0_passthrough == 'fp32'``: lossless raw FP32.
      4. Otherwise: encode with ``rht128_vint8_g32_fp16`` using per-layer SplitMix64 seed.
         - If finite and ``snr_db >= min_snr_db`` -> accept ``rht128_vint8_g32_fp16`` (``3.765x`` shrink).
         - If finite and ``snr_db < min_snr_db`` -> try FP16 passthrough (accept if finite and
           ``fp16_snr >= min_snr_db``); else lossless raw FP32.
         - If non-finite (``NaN``/``Inf`` or FWHT overflow) -> lossless raw FP32 (preserves exact bits).
    """
    import numpy as np

    if isinstance(layer_idx, bool) or int(layer_idx) < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    if layer0_passthrough not in ("fp16", "fp32", "none"):
        raise ValueError(
            f"layer0_passthrough must be 'fp16', 'fp32', or 'none', got {layer0_passthrough!r}"
        )
    min_snr = float(min_snr_db)
    if not math.isfinite(min_snr):
        raise ValueError(f"min_snr_db must be finite, got {min_snr_db!r}")

    raw = np.asarray(x, dtype=np.float32)
    arr = raw.copy() if raw.ndim == 0 else np.ascontiguousarray(raw, dtype=np.float32)
    shape = tuple(int(d) for d in arr.shape)
    raw_nbytes = int(arr.nbytes)
    layer_seed = derive_layer_seed(seed, int(layer_idx))
    nt = _normalize_n_threads(n_threads)
    isa, lib = _resolve_backend(backend)

    def _fp32_packet(reason: str, rph_val: int) -> RestingStatePacket:
        return RestingStatePacket(
            mode="fp32",
            fp16_passthrough=False,
            shape=shape,
            seed=layer_seed,
            rows_per_head=rph_val,
            codes_i8=None,
            scales_u16=None,
            raw_payload=arr.copy(),
            snr_db=float("inf"),
            raw_nbytes=raw_nbytes,
            compressed_nbytes=raw_nbytes,
            fallback_reason=reason,
            isa=isa,
        )

    if arr.ndim == 0 or arr.size == 0 or shape[-1] == 0 or (shape[-1] % RHT128_BLOCK_SIZE) != 0:
        return _fp32_packet("shape_ineligible", 0)

    rph = _infer_rows_per_head(shape, rows_per_head)

    if int(layer_idx) == 0 and layer0_passthrough == "fp32":
        return _fp32_packet("layer0", rph)

    if int(layer_idx) == 0 and layer0_passthrough == "fp16":
        u16, f16_snr, f16_nf = _fp16_encode_checked(arr, n_threads=nt, isa=isa, lib=lib)
        if not f16_nf and f16_snr >= min_snr:
            return RestingStatePacket(
                mode="fp16",
                fp16_passthrough=True,
                shape=shape,
                seed=layer_seed,
                rows_per_head=rph,
                codes_i8=None,
                scales_u16=None,
                raw_payload=u16,
                snr_db=f16_snr,
                raw_nbytes=raw_nbytes,
                compressed_nbytes=int(u16.nbytes),
                fallback_reason="layer0",
                isa=isa,
            )
        reason = "nonfinite" if not bool(np.all(np.isfinite(arr))) else "fp16_overflow"
        return _fp32_packet(reason, rph)

    enc = rht128_encode(
        arr,
        seed=layer_seed,
        rows_per_head=rph,
        compute_snr=True,
        n_threads=nt,
        backend=backend,
    )
    if not enc.has_nonfinite and enc.snr_db >= min_snr:
        return RestingStatePacket(
            mode=RHT128_CODEC_NAME,
            fp16_passthrough=False,
            shape=shape,
            seed=layer_seed,
            rows_per_head=rph,
            codes_i8=enc.codes_i8,
            scales_u16=enc.scales_u16,
            raw_payload=None,
            snr_db=enc.snr_db,
            raw_nbytes=raw_nbytes,
            compressed_nbytes=enc.compressed_nbytes,
            fallback_reason="",
            isa=enc.isa,
        )

    # Check whether input itself had NaN/Inf (preserve bit-exact FP32) vs finite low-SNR / FWHT overflow -> try FP16.
    if not bool(np.all(np.isfinite(arr))):
        return _fp32_packet("nonfinite", rph)

    u16, f16_snr, f16_nf = _fp16_encode_checked(arr, n_threads=nt, isa=isa, lib=lib)
    if not f16_nf and f16_snr >= min_snr:
        return RestingStatePacket(
            mode="fp16",
            fp16_passthrough=True,
            shape=shape,
            seed=layer_seed,
            rows_per_head=rph,
            codes_i8=None,
            scales_u16=None,
            raw_payload=u16,
            snr_db=f16_snr,
            raw_nbytes=raw_nbytes,
            compressed_nbytes=int(u16.nbytes),
            fallback_reason="snr_below_threshold",
            isa=isa,
        )
    return _fp32_packet("fp16_overflow", rph)


def decode_resting_state(
    packet: RestingStatePacket,
    *,
    n_threads: int = 0,
    backend: CodecBackend = "auto",
    out: Any | None = None,
) -> "np.ndarray":
    """Decode a :class:`RestingStatePacket` back to contiguous ``float32``."""
    import numpy as np

    nt = _normalize_n_threads(n_threads)
    if packet.mode == RHT128_CODEC_NAME:
        if packet.codes_i8 is None or packet.scales_u16 is None:
            raise ValueError("Corrupt RestingStatePacket: missing codes_i8/scales_u16")
        return rht128_decode(
            packet.codes_i8,
            packet.scales_u16,
            shape=packet.shape,
            seed=packet.seed,
            rows_per_head=packet.rows_per_head,
            n_threads=nt,
            backend=backend,
            out=out,
        )
    if packet.mode == "fp16":
        if packet.raw_payload is None:
            raise ValueError("Corrupt RestingStatePacket: missing FP16 payload")
        _, lib = _resolve_backend(backend)
        return _fp16_decode_fast(
            packet.raw_payload,
            shape=packet.shape,
            n_threads=nt,
            lib=lib,
            out=out,
        )
    if packet.mode == "fp32":
        if packet.raw_payload is None:
            raise ValueError("Corrupt RestingStatePacket: missing FP32 payload")
        _resolve_backend(backend)
        if any(
            isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or int(d) < 0
            for d in packet.shape
        ):
            raise ValueError(f"Invalid target shape for FP32 decode: {packet.shape!r}")
        target_shape = tuple(int(d) for d in packet.shape)
        expected_elems = int(math.prod(target_shape)) if len(target_shape) > 0 else 1
        orig_raw = np.asarray(packet.raw_payload)
        raw_src = np.asarray(orig_raw, dtype=np.float32)
        if int(raw_src.size) != expected_elems:
            raise ValueError(
                f"FP32 payload element count mismatch for shape {target_shape}: "
                f"expected {expected_elems}, got {raw_src.size}"
            )
        src = (
            raw_src.reshape(())
            if len(target_shape) == 0
            else np.ascontiguousarray(raw_src, dtype=np.float32).reshape(target_shape)
        )
        if out is not None:
            if (
                not isinstance(out, np.ndarray)
                or out.dtype != np.float32
                or not out.flags.c_contiguous
                or not out.flags.writeable
                or tuple(out.shape) != target_shape
            ):
                raise ValueError(
                    f"out must be a writeable C-contiguous float32 ndarray of shape {target_shape}, "
                    f"got dtype={getattr(out, 'dtype', None)} shape={getattr(out, 'shape', None)}"
                )
            if np.shares_memory(src, out) or np.shares_memory(raw_src, out) or np.shares_memory(orig_raw, out):
                raise ValueError("out buffer must not overlap with packet raw_payload")
            np.copyto(out, src)
            return out
        return src.copy()
    raise ValueError(f"Unsupported RestingStatePacket mode: {packet.mode!r}")


def encode_resting_state_layers(
    layers: list[Any] | tuple[Any, ...],
    *,
    seed: int = RHT128_DEFAULT_SEED,
    min_snr_db: float = RHT128_DEFAULT_MIN_SNR_DB,
    layer0_passthrough: Layer0PassthroughMode = "fp16",
    n_threads: int = 0,
    backend: CodecBackend = "auto",
) -> tuple[list[RestingStatePacket], int]:
    """Encode a sequence of per-layer resting GDN states and return ``(packets, fp16_passthrough_mask)``."""
    packets: list[RestingStatePacket] = []
    fp16_mask = 0
    for idx, state in enumerate(layers):
        pkt = encode_resting_state(
            state,
            layer_idx=idx,
            seed=seed,
            min_snr_db=min_snr_db,
            layer0_passthrough=layer0_passthrough,
            n_threads=n_threads,
            backend=backend,
        )
        packets.append(pkt)
        if pkt.fp16_passthrough:
            fp16_mask |= 1 << idx
    return packets, fp16_mask


def decode_resting_state_layers(
    packets: list[RestingStatePacket] | tuple[RestingStatePacket, ...],
    *,
    n_threads: int = 0,
    backend: CodecBackend = "auto",
) -> list["np.ndarray"]:
    """Decode a sequence of :class:`RestingStatePacket` objects back to float32 arrays."""
    return [decode_resting_state(pkt, n_threads=n_threads, backend=backend) for pkt in packets]


def pack_resting_state_bytes(packet: RestingStatePacket) -> bytes:
    """Serialize a :class:`RestingStatePacket` into fail-closed ``RHT1`` binary wire framing."""
    import numpy as np

    if any(
        isinstance(d, (bool, np.bool_))
        or not isinstance(d, (int, np.integer))
        or int(d) < 0
        or int(d) > 0x7FFFFFFFFFFFFFFF
        for d in packet.shape
    ):
        raise ValueError(f"Unsupported shape for RHT1 wire framing: {packet.shape!r}")
    shape = tuple(int(d) for d in packet.shape)
    ndim = len(shape)
    if ndim > 8:
        raise ValueError(f"Unsupported shape for RHT1 wire framing: {shape}")
    if (
        isinstance(packet.rows_per_head, (bool, np.bool_))
        or not isinstance(packet.rows_per_head, (int, np.integer))
        or int(packet.rows_per_head) < 0
        or int(packet.rows_per_head) > 0x7FFFFFFFFFFFFFFF
    ):
        raise ValueError(f"Invalid rows_per_head for RHT1 wire framing: {packet.rows_per_head!r}")

    elems = int(math.prod(shape)) if ndim > 0 else 1

    if packet.mode == RHT128_CODEC_NAME:
        if ndim == 0 or shape[-1] == 0 or (shape[-1] % RHT128_BLOCK_SIZE) != 0:
            raise ValueError(f"Invalid RHT-128 compressed shape for RHT1 wire framing: {shape}")
        if packet.codes_i8 is None or packet.scales_u16 is None:
            raise ValueError("Missing RHT-128 payload buffers")
        q_raw = np.asarray(packet.codes_i8)
        if q_raw.dtype != np.int8:
            raise ValueError(f"Expected int8 codes_i8 for RHT1 wire framing, got dtype={q_raw.dtype!r}")
        q_arr = np.ascontiguousarray(q_raw, dtype=np.int8)
        if int(q_arr.size) != elems:
            raise ValueError(
                f"codes_i8 element count mismatch for shape {shape}: expected {elems}, got {q_arr.size}"
            )
        s_raw = np.asarray(packet.scales_u16)
        if s_raw.dtype == np.float16:
            s_arr = np.ascontiguousarray(s_raw.view(np.uint16), dtype=np.uint16)
        elif s_raw.dtype == np.uint16:
            s_arr = np.ascontiguousarray(s_raw, dtype=np.uint16)
        else:
            raise ValueError(
                f"Expected uint16 or float16 scales_u16 for RHT1 wire framing, got dtype={s_raw.dtype!r}"
            )
        expected_scales = elems // RHT128_GROUP_SIZE
        if int(s_arr.size) != expected_scales:
            raise ValueError(
                f"scales_u16 element count mismatch for shape {shape}: expected {expected_scales}, got {s_arr.size}"
            )
        flags = 0
        payload_parts = (q_arr.tobytes(), s_arr.tobytes())
        payload_len = len(payload_parts[0]) + len(payload_parts[1])
    elif packet.mode == "fp16":
        if packet.raw_payload is None:
            raise ValueError("Missing FP16 payload buffer")
        f16_raw = np.asarray(packet.raw_payload)
        if f16_raw.dtype == np.float16:
            f16_arr = np.ascontiguousarray(f16_raw.view(np.uint16), dtype=np.uint16)
        elif f16_raw.dtype == np.uint16:
            f16_arr = np.ascontiguousarray(f16_raw, dtype=np.uint16)
        else:
            raise ValueError(
                f"Expected uint16 or float16 FP16 payload for RHT1 wire framing, got dtype={f16_raw.dtype!r}"
            )
        if int(f16_arr.size) != elems:
            raise ValueError(
                f"FP16 payload element count mismatch for shape {shape}: expected {elems}, got {f16_arr.size}"
            )
        flags = RHT128_FLAG_FP16_PASSTHROUGH
        payload_parts = (f16_arr.tobytes(),)
        payload_len = len(payload_parts[0])
    elif packet.mode == "fp32":
        if packet.raw_payload is None:
            raise ValueError("Missing FP32 payload buffer")
        f32_raw = np.asarray(packet.raw_payload, dtype=np.float32)
        if int(f32_raw.size) != elems:
            raise ValueError(
                f"FP32 payload element count mismatch for shape {shape}: expected {elems}, got {f32_raw.size}"
            )
        f32_bytes = (
            f32_raw.tobytes()
            if f32_raw.ndim == 0
            else np.ascontiguousarray(f32_raw, dtype=np.float32).tobytes()
        )
        flags = RHT128_FLAG_FP32_PASSTHROUGH
        payload_parts = (f32_bytes,)
        payload_len = len(f32_bytes)
    else:
        raise ValueError(f"Unsupported packet mode: {packet.mode!r}")

    hdr = struct.pack(
        _WIRE_HDR_FMT,
        RHT128_WIRE_MAGIC,
        RHT128_WIRE_VERSION,
        flags,
        ndim,
        int(packet.seed) & _MASK64,
        int(packet.rows_per_head),
        payload_len,
    )
    dims = struct.pack(f"<{ndim}Q", *shape) if ndim > 0 else b""
    return b"".join((hdr, dims, *payload_parts))


def unpack_resting_state_bytes(data: bytes | bytearray | memoryview) -> RestingStatePacket:
    """Deserialize fail-closed ``RHT1`` binary wire bytes into a :class:`RestingStatePacket`."""
    import numpy as np

    mv = memoryview(data).cast("B")
    payload_mv: memoryview | None = None
    try:
        if len(mv) < _WIRE_HDR_SIZE:
            raise ValueError(f"Truncated RHT1 header: expected >= {_WIRE_HDR_SIZE} bytes, got {len(mv)}")
        magic, version, flags, ndim, seed, rph, payload_len = struct.unpack_from(_WIRE_HDR_FMT, mv, 0)
        if magic != RHT128_WIRE_MAGIC:
            raise ValueError(f"Invalid RHT1 magic: {magic!r}")
        if version != RHT128_WIRE_VERSION:
            raise ValueError(f"Unsupported RHT1 wire version: {version}")
        if ndim > 8:
            raise ValueError(f"Invalid RHT1 ndim: {ndim}")
        if rph > 0x7FFFFFFFFFFFFFFF:
            raise ValueError(f"Invalid RHT1 rows_per_head: {rph}")
        allowed_flags = RHT128_FLAG_FP16_PASSTHROUGH | RHT128_FLAG_FP32_PASSTHROUGH
        if (flags & ~allowed_flags) != 0 or flags == allowed_flags:
            raise ValueError(f"Invalid RHT1 flags: {flags:#x}")
        dims_end = _WIRE_HDR_SIZE + ndim * 8
        if len(mv) < dims_end:
            raise ValueError("Truncated RHT1 shape dimensions")
        shape = tuple(int(d) for d in struct.unpack_from(f"<{ndim}Q", mv, _WIRE_HDR_SIZE)) if ndim > 0 else ()
        if any(d > 0x7FFFFFFFFFFFFFFF for d in shape):
            raise ValueError(f"RHT1 shape dimension exceeds int64 max: {shape}")
        if len(mv) != dims_end + payload_len:
            raise ValueError(
                f"RHT1 payload length mismatch: expected {dims_end + payload_len} bytes, got {len(mv)}"
            )
        elems = int(math.prod(shape)) if ndim > 0 else 1
        raw_nbytes = elems * 4
        payload_mv = mv[dims_end:]

        if flags == RHT128_FLAG_FP32_PASSTHROUGH:
            if payload_len != raw_nbytes:
                raise ValueError(f"RHT1 FP32 payload size mismatch: expected {raw_nbytes}, got {payload_len}")
            arr = np.frombuffer(payload_mv, dtype=np.float32).copy().reshape(shape)
            return RestingStatePacket(
                mode="fp32",
                fp16_passthrough=False,
                shape=shape,
                seed=int(seed),
                rows_per_head=int(rph),
                codes_i8=None,
                scales_u16=None,
                raw_payload=arr,
                snr_db=float("inf"),
                raw_nbytes=raw_nbytes,
                compressed_nbytes=payload_len,
                fallback_reason="",
                isa="wire",
            )

        if flags == RHT128_FLAG_FP16_PASSTHROUGH:
            expected_f16 = elems * 2
            if payload_len != expected_f16:
                raise ValueError(f"RHT1 FP16 payload size mismatch: expected {expected_f16}, got {payload_len}")
            u16 = np.frombuffer(payload_mv, dtype=np.uint16).copy().reshape(shape)
            return RestingStatePacket(
                mode="fp16",
                fp16_passthrough=True,
                shape=shape,
                seed=int(seed),
                rows_per_head=int(rph),
                codes_i8=None,
                scales_u16=None,
                raw_payload=u16,
                snr_db=float("nan"),
                raw_nbytes=raw_nbytes,
                compressed_nbytes=payload_len,
                fallback_reason="",
                isa="wire",
            )

        if ndim == 0 or shape[-1] == 0 or (shape[-1] % RHT128_BLOCK_SIZE) != 0:
            raise ValueError(f"Invalid RHT-128 compressed shape: {shape}")
        expected_q = elems
        expected_s = (elems // RHT128_GROUP_SIZE) * 2
        if payload_len != expected_q + expected_s:
            raise ValueError(
                f"RHT1 compressed payload size mismatch: expected {expected_q + expected_s}, got {payload_len}"
            )
        codes = np.frombuffer(payload_mv, dtype=np.int8, count=expected_q, offset=0).copy().reshape(shape)
        scales = (
            np.frombuffer(payload_mv, dtype=np.uint16, count=expected_s // 2, offset=expected_q)
            .copy()
            .reshape(shape[:-1] + (shape[-1] // RHT128_GROUP_SIZE,))
        )
        return RestingStatePacket(
            mode=RHT128_CODEC_NAME,
            fp16_passthrough=False,
            shape=shape,
            seed=int(seed),
            rows_per_head=int(rph),
            codes_i8=codes,
            scales_u16=scales,
            raw_payload=None,
            snr_db=float("nan"),
            raw_nbytes=raw_nbytes,
            compressed_nbytes=payload_len,
            fallback_reason="",
            isa="wire",
        )
    finally:
        if payload_mv is not None:
            payload_mv.release()
        mv.release()


__all__ = [
    "CodecBackend",
    "Layer0PassthroughMode",
    "PacketMode",
    "RHT128_BLOCK_SIZE",
    "RHT128_CODEC_NAME",
    "RHT128_DEFAULT_MIN_SNR_DB",
    "RHT128_DEFAULT_SEED",
    "RHT128_FLAG_FP16_PASSTHROUGH",
    "RHT128_FLAG_FP32_PASSTHROUGH",
    "RHT128_GROUPS_PER_BLOCK",
    "RHT128_GROUP_SIZE",
    "RHT128_INV_SQRT128",
    "RHT128_WIRE_MAGIC",
    "RHT128_WIRE_VERSION",
    "RestingStatePacket",
    "Rht128EncodedState",
    "decode_resting_state",
    "decode_resting_state_layers",
    "default_n_threads",
    "derive_layer_seed",
    "encode_resting_state",
    "encode_resting_state_layers",
    "get_state_codec_cpp_source",
    "get_state_codec_lib",
    "pack_resting_state_bytes",
    "rht128_decode",
    "rht128_encode",
    "rht128_signs",
    "state_codec_available",
    "unpack_resting_state_bytes",
]
