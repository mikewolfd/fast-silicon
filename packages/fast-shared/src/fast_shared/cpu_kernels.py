"""Cross-platform C++17 retrieval & BM25 kernels for Apple Silicon and non-Apple CPUs.

Provides ISA capability detection (`detect_cpu_isa`), backend resolution (`resolve_cpu_backend`),
and cached JIT-compiled C++17 shared libraries spanning:
  - ``neon`` (ARMv8.2/8.4-A DotProd ``vdotq_s32`` + 64B NEON Hamming; default on M-series & Graviton)
  - ``neon_i8mm`` (ARMv8.6-A ``vmmlaq_s32`` opt-in; disabled in auto due to permute overhead on M4 Pro)
  - ``avx512`` (x86_64 AVX-512 BW + VNNI ``vpdpbusd`` + ``vpopcntq``)
  - ``avx2`` (x86_64 AVX2 non-saturating ``cvtepi8_epi16`` + ``madd_epi16`` + ``popcntll``)
  - ``portable_cpp`` (pure multi-core C++17 scalar + ``popcnt64``, works on any CPU architecture)
  - ``numpy`` (pure Python/NumPy fallback)
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Literal, Mapping

if TYPE_CHECKING:
    import numpy as np

NF4_DEFAULT_RHT_SEED: int = 2026

CpuBackendMode = Literal["auto", "neon_i8mm", "neon", "avx512", "avx2", "portable_cpp", "numpy"]
VALID_CPU_BACKEND_MODES: frozenset[str] = frozenset(
    {"auto", "neon_i8mm", "neon", "avx512", "avx2", "portable_cpp", "numpy"}
)

_ISA_CACHE: dict[str, Any] | None = None
_ISA_LOCK = threading.Lock()
_LIB_CACHE: dict[tuple[str, str], ctypes.CDLL | None] = {}
_LIB_LOCK = threading.Lock()


def _sysctl_str(key: str) -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", key],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).strip()
    except Exception:
        return ""


def _sysctl_int(key: str, default: int = 0) -> int:
    raw = _sysctl_str(key)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _parse_proc_cpuinfo_tokens(text: str, field_names: tuple[str, ...]) -> set[str]:
    tokens: set[str] = set()
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() in field_names:
            tokens.update(tok.strip().lower() for tok in v.split() if tok.strip())
    return tokens


def detect_cpu_isa(*, refresh: bool = False) -> dict[str, Any]:
    """Detect host CPU ISA capabilities across macOS, Linux, and generic platforms."""
    global _ISA_CACHE
    if _ISA_CACHE is not None and not refresh:
        return dict(_ISA_CACHE)
    with _ISA_LOCK:
        if _ISA_CACHE is not None and not refresh:
            return dict(_ISA_CACHE)

        sys_name = platform.system()
        mach = platform.machine().lower()
        is_arm64 = mach in ("arm64", "aarch64")
        is_x86_64 = mach in ("x86_64", "amd64")

        cpu_count = int(os.cpu_count() or 1)
        p_cores = cpu_count
        arm_dotprod = False
        arm_i8mm = False
        x86_avx2 = False
        x86_popcnt = False
        x86_avx512_vnni = False
        x86_avx512_vpopcntdq = False

        if sys_name == "Darwin":
            if is_arm64:
                p_val = _sysctl_int("hw.perflevel0.physicalcpu", 0)
                if p_val > 0:
                    p_cores = p_val
                arm_dotprod = _sysctl_int("hw.optional.arm.FEAT_DotProd", 0) == 1
                arm_i8mm = _sysctl_int("hw.optional.arm.FEAT_I8MM", 0) == 1
            elif is_x86_64:
                p_val = _sysctl_int("hw.physicalcpu", 0)
                if p_val > 0:
                    p_cores = p_val
                feats = {
                    t.lower()
                    for t in (
                        _sysctl_str("machdep.cpu.features")
                        + " "
                        + _sysctl_str("machdep.cpu.leaf7_features")
                    ).split()
                    if t
                }
                x86_avx2 = "avx2" in feats
                x86_popcnt = "popcnt" in feats
                x86_avx512_vnni = ("avx512f" in feats and "avx512bw" in feats and "avx512vnni" in feats)
                x86_avx512_vpopcntdq = "avx512vpopcntdq" in feats
        elif sys_name == "Linux":
            cpuinfo_path = Path("/proc/cpuinfo")
            if cpuinfo_path.is_file():
                info_txt = cpuinfo_path.read_text(errors="replace")
                if is_arm64:
                    feats = _parse_proc_cpuinfo_tokens(info_txt, ("features",))
                    arm_dotprod = "asimddp" in feats
                    arm_i8mm = "i8mm" in feats
                elif is_x86_64:
                    flags = _parse_proc_cpuinfo_tokens(info_txt, ("flags",))
                    x86_avx2 = "avx2" in flags
                    x86_popcnt = "popcnt" in flags
                    x86_avx512_vnni = (
                        "avx512f" in flags and "avx512bw" in flags and "avx512_vnni" in flags
                    )
                    x86_avx512_vpopcntdq = "avx512_vpopcntdq" in flags

        has_cxx = bool(_find_cxx_compiler())
        if not has_cxx:
            recommended = "numpy"
        elif is_arm64 and arm_dotprod:
            recommended = "neon"
        elif is_x86_64 and x86_avx512_vnni and x86_avx512_vpopcntdq:
            recommended = "avx512"
        elif is_x86_64 and x86_avx2 and x86_popcnt:
            recommended = "avx2"
        else:
            recommended = "portable_cpp"

        info: dict[str, Any] = {
            "system": sys_name,
            "machine": mach,
            "cpu_count": cpu_count,
            "p_cores": max(1, p_cores),
            "has_cxx": has_cxx,
            "arm_dotprod": arm_dotprod,
            "arm_i8mm": arm_i8mm,
            "x86_avx2": x86_avx2,
            "x86_popcnt": x86_popcnt,
            "x86_avx512_vnni": x86_avx512_vnni,
            "x86_avx512_vpopcntdq": x86_avx512_vpopcntdq,
            "recommended_backend": recommended,
        }
        _ISA_CACHE = info
        return dict(info)


def _find_cxx_compiler() -> str | None:
    for candidate in ("clang++", "g++", "c++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def resolve_cpu_backend(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
    isa_info: Mapping[str, Any] | None = None,
) -> str:
    """Resolve effective CPU kernel backend (`neon`, `neon_i8mm`, `avx512`, `avx2`, `portable_cpp`, or `numpy`)."""
    req = str(cpu_backend).strip().lower()
    if req not in VALID_CPU_BACKEND_MODES:
        raise ValueError(
            f"cpu_backend must be one of {sorted(VALID_CPU_BACKEND_MODES)}, got {cpu_backend!r}"
        )
    if not use_neon or os.environ.get("FAST_SILICON_DISABLE_NEON_INDEX") == "1":
        return "numpy"

    if req == "auto":
        env_req = os.environ.get("FAST_SILICON_CPU_BACKEND", "").strip().lower()
        if env_req:
            if env_req not in VALID_CPU_BACKEND_MODES:
                raise ValueError(
                    f"FAST_SILICON_CPU_BACKEND must be one of {sorted(VALID_CPU_BACKEND_MODES)}, got {env_req!r}"
                )
            req = env_req

    if req == "numpy":
        return "numpy"

    isa = dict(isa_info) if isa_info is not None else detect_cpu_isa()
    if not isa.get("has_cxx", True):
        return "numpy"

    if req == "auto":
        return str(isa.get("recommended_backend") or "portable_cpp")

    mach = str(isa.get("machine") or "").lower()
    is_arm64 = mach in ("arm64", "aarch64")
    is_x86_64 = mach in ("x86_64", "amd64")

    if req == "neon_i8mm":
        if is_arm64 and isa.get("arm_i8mm"):
            return "neon_i8mm"
        return str(isa.get("recommended_backend") or "portable_cpp")
    if req == "neon":
        if is_arm64 and isa.get("arm_dotprod"):
            return "neon"
        return str(isa.get("recommended_backend") or "portable_cpp")
    if req == "avx512":
        if is_x86_64 and isa.get("x86_avx512_vnni") and isa.get("x86_avx512_vpopcntdq"):
            return "avx512"
        return str(isa.get("recommended_backend") or "portable_cpp")
    if req == "avx2":
        if is_x86_64 and isa.get("x86_avx2") and isa.get("x86_popcnt"):
            return "avx2"
        return str(isa.get("recommended_backend") or "portable_cpp")
    return "portable_cpp"


def cpu_compile_flags(
    mode: str,
    *,
    system: str | None = None,
    arch: str | None = None,
    shared: bool = True,
) -> list[str]:
    """Return deterministic C++17 compiler flags for a target CPU backend and architecture."""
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
        darwin_arch = "arm64" if eff_arch in ("arm64", "aarch64") else ("x86_64" if eff_arch in ("x86_64", "amd64") else eff_arch)
        flags.extend(["-arch", darwin_arch])

    if eff_arch in ("arm64", "aarch64"):
        if mode == "neon_i8mm":
            if eff_sys == "Darwin":
                flags.extend(["-march=armv8.6-a+dotprod+i8mm+fp16", "-DFS_ENABLE_I8MM=1", "-DFS_ENABLE_DOTPROD=1"])
            else:
                flags.extend(["-march=armv8.6-a+dotprod+i8mm", "-DFS_ENABLE_I8MM=1", "-DFS_ENABLE_DOTPROD=1"])
        elif mode == "neon":
            if eff_sys == "Darwin":
                flags.extend(["-march=armv8.4-a+dotprod+fp16", "-DFS_ENABLE_I8MM=0", "-DFS_ENABLE_DOTPROD=1"])
            else:
                flags.extend(["-march=armv8.2-a+dotprod", "-DFS_ENABLE_I8MM=0", "-DFS_ENABLE_DOTPROD=1"])
        else:
            flags.extend(["-DFS_ENABLE_I8MM=0", "-DFS_ENABLE_DOTPROD=0"])
    elif eff_arch in ("x86_64", "amd64"):
        if mode == "avx512":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vnni",
                    "-mavx512vpopcntdq",
                    "-DFS_ENABLE_AVX512=1",
                ]
            )
        elif mode == "avx2":
            flags.extend(["-mavx2", "-mpopcnt", "-DFS_ENABLE_AVX2=1"])
        else:
            flags.extend(["-DFS_ENABLE_AVX512=0", "-DFS_ENABLE_AVX2=0"])
    return flags


_RETRIEVAL_CPP_SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define FS_ARM64 1
#else
#define FS_ARM64 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FS_X86_64 1
#else
#define FS_X86_64 0
#endif

#ifndef FS_ENABLE_I8MM
#define FS_ENABLE_I8MM 0
#endif

#ifndef FS_ENABLE_DOTPROD
#define FS_ENABLE_DOTPROD 1
#endif

#ifndef FS_ENABLE_AVX512
#define FS_ENABLE_AVX512 0
#endif

#ifndef FS_ENABLE_AVX2
#define FS_ENABLE_AVX2 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FS_NOINLINE __attribute__((noinline))
#else
#define FS_NOINLINE
#endif

namespace {

static inline uint32_t popcnt64(uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

static inline float fp16_bits_to_f32(uint16_t h) {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__)
    _Float16 f;
    std::memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

static int detect_worker_threads(int max_hint) {
    if (max_hint == 1) return 1;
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
    if (max_hint > 0 && max_hint < threads) {
        threads = max_hint;
    }
    return std::max(1, std::min(threads, 64));
}

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
#if defined(__APPLE__)
    struct Ctx {
        Fn* fp;
    } ctx{&fn};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        [](void* raw, size_t idx) {
            (*static_cast<Ctx*>(raw)->fp)(static_cast<int>(idx));
        }
    );
#else
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_tasks - 1));
    for (int t = 1; t < n_tasks; ++t) {
        workers.emplace_back([&, t]() { fn(t); });
    }
    fn(0);
    for (auto& w : workers) {
        w.join();
    }
#endif
}

struct ScoreId {
    float score;
    int32_t id;
};

static inline bool is_better_hit(float sc_a, int32_t id_a, float sc_b, int32_t id_b) {
    if (sc_a != sc_b) return sc_a > sc_b;
    return id_a < id_b;
}

struct HitWorseFirst {
    bool operator()(const ScoreId& lhs, const ScoreId& rhs) const {
        return is_better_hit(lhs.score, lhs.id, rhs.score, rhs.id);
    }
};

static inline void topk_push(std::vector<ScoreId>& heap, int eff_k, float score, int32_t id) {
    if (eff_k <= 0) return;
    if (static_cast<int>(heap.size()) < eff_k) {
        heap.push_back(ScoreId{score, id});
        std::push_heap(heap.begin(), heap.end(), HitWorseFirst{});
    } else if (is_better_hit(score, id, heap[0].score, heap[0].id)) {
        std::pop_heap(heap.begin(), heap.end(), HitWorseFirst{});
        heap.back() = ScoreId{score, id};
        std::push_heap(heap.begin(), heap.end(), HitWorseFirst{});
    }
}

static inline void topk_finalize(
    std::vector<ScoreId>& heap,
    int eff_k,
    int top_k,
    int32_t* out_idx,
    float* out_sc
) {
    std::sort(heap.begin(), heap.end(), [](const ScoreId& a, const ScoreId& b) {
        return is_better_hit(a.score, a.id, b.score, b.id);
    });
    const int n_fill = std::min(eff_k, static_cast<int>(heap.size()));
    for (int k = 0; k < n_fill; ++k) {
        out_idx[k] = heap[k].id;
        out_sc[k] = heap[k].score;
    }
    for (int k = n_fill; k < top_k; ++k) {
        out_idx[k] = -1;
        out_sc[k] = -1e30f;
    }
}

static inline int32_t dot_i8_1(const int8_t* __restrict__ qr, const int8_t* __restrict__ dr, int D) {
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    for (; k + 64 <= D; k += 64) {
        acc0 = vdotq_s32(acc0, vld1q_s8(qr + k + 0), vld1q_s8(dr + k + 0));
        acc1 = vdotq_s32(acc1, vld1q_s8(qr + k + 16), vld1q_s8(dr + k + 16));
        acc2 = vdotq_s32(acc2, vld1q_s8(qr + k + 32), vld1q_s8(dr + k + 32));
        acc3 = vdotq_s32(acc3, vld1q_s8(qr + k + 48), vld1q_s8(dr + k + 48));
    }
    for (; k + 16 <= D; k += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(qr + k), vld1q_s8(dr + k));
    }
    int32_t dot = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
#elif FS_X86_64 && FS_ENABLE_AVX512
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i q_sum_v = _mm512_setzero_si512();
    const __m512i ones_i8 = _mm512_set1_epi8(1);
    for (; k + 128 <= D; k += 128) {
        __m512i q0 = _mm512_loadu_si512(qr + k);
        __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dr + k), sign_flip);
        __m512i q1 = _mm512_loadu_si512(qr + k + 64);
        __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(dr + k + 64), sign_flip);
        acc0 = _mm512_dpbusd_epi32(acc0, d0, q0);
        acc1 = _mm512_dpbusd_epi32(acc1, d1, q1);
        q_sum_v = _mm512_dpbusd_epi32(q_sum_v, ones_i8, q0);
        q_sum_v = _mm512_dpbusd_epi32(q_sum_v, ones_i8, q1);
    }
    for (; k + 64 <= D; k += 64) {
        __m512i q0 = _mm512_loadu_si512(qr + k);
        __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dr + k), sign_flip);
        acc0 = _mm512_dpbusd_epi32(acc0, d0, q0);
        q_sum_v = _mm512_dpbusd_epi32(q_sum_v, ones_i8, q0);
    }
    int32_t biased_dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
    int32_t q_sum = _mm512_reduce_add_epi32(q_sum_v);
    int32_t dot = biased_dot - 128 * q_sum;
#elif FS_X86_64 && FS_ENABLE_AVX2
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (; k + 32 <= D; k += 32) {
        __m256i q0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + k)));
        __m256i d0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dr + k)));
        __m256i q1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + k + 16)));
        __m256i d1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dr + k + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(q0, d0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(q1, d1));
    }
    for (; k + 16 <= D; k += 16) {
        __m256i q0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + k)));
        __m256i d0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dr + k)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(q0, d0));
    }
    __m256i sum256 = _mm256_add_epi32(acc0, acc1);
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum256), _mm256_extracti128_si256(sum256, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0x4E));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0xB1));
    int32_t dot = _mm_cvtsi128_si32(sum128);
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (; k + 4 <= D; k += 4) {
        s0 += static_cast<int32_t>(qr[k + 0]) * static_cast<int32_t>(dr[k + 0]);
        s1 += static_cast<int32_t>(qr[k + 1]) * static_cast<int32_t>(dr[k + 1]);
        s2 += static_cast<int32_t>(qr[k + 2]) * static_cast<int32_t>(dr[k + 2]);
        s3 += static_cast<int32_t>(qr[k + 3]) * static_cast<int32_t>(dr[k + 3]);
    }
    int32_t dot = (s0 + s1) + (s2 + s3);
#endif
    for (; k < D; ++k) {
        dot += static_cast<int32_t>(qr[k]) * static_cast<int32_t>(dr[k]);
    }
    return dot;
}

static inline void dot_i8_4q_1d(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2,
    const int8_t* __restrict__ q3,
    const int8_t* __restrict__ dr,
    int D,
    int32_t* __restrict__ out4
) {
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
    for (; k + 32 <= D; k += 32) {
        int8x16_t d_lo = vld1q_s8(dr + k);
        int8x16_t d_hi = vld1q_s8(dr + k + 16);
        a0 = vdotq_s32(a0, vld1q_s8(q0 + k), d_lo);
        b0 = vdotq_s32(b0, vld1q_s8(q0 + k + 16), d_hi);
        a1 = vdotq_s32(a1, vld1q_s8(q1 + k), d_lo);
        b1 = vdotq_s32(b1, vld1q_s8(q1 + k + 16), d_hi);
        a2 = vdotq_s32(a2, vld1q_s8(q2 + k), d_lo);
        b2 = vdotq_s32(b2, vld1q_s8(q2 + k + 16), d_hi);
        a3 = vdotq_s32(a3, vld1q_s8(q3 + k), d_lo);
        b3 = vdotq_s32(b3, vld1q_s8(q3 + k + 16), d_hi);
    }
    for (; k + 16 <= D; k += 16) {
        int8x16_t d_lo = vld1q_s8(dr + k);
        a0 = vdotq_s32(a0, vld1q_s8(q0 + k), d_lo);
        a1 = vdotq_s32(a1, vld1q_s8(q1 + k), d_lo);
        a2 = vdotq_s32(a2, vld1q_s8(q2 + k), d_lo);
        a3 = vdotq_s32(a3, vld1q_s8(q3 + k), d_lo);
    }
    int32_t s0 = vaddvq_s32(vaddq_s32(a0, b0));
    int32_t s1 = vaddvq_s32(vaddq_s32(a1, b1));
    int32_t s2 = vaddvq_s32(vaddq_s32(a2, b2));
    int32_t s3 = vaddvq_s32(vaddq_s32(a3, b3));
#elif FS_X86_64 && FS_ENABLE_AVX512
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i ones_i8 = _mm512_set1_epi8(1);
    __m512i qs0 = _mm512_setzero_si512(), qs1 = _mm512_setzero_si512();
    __m512i qs2 = _mm512_setzero_si512(), qs3 = _mm512_setzero_si512();
    for (; k + 64 <= D; k += 64) {
        __m512i d = _mm512_xor_si512(_mm512_loadu_si512(dr + k), sign_flip);
        __m512i vq0 = _mm512_loadu_si512(q0 + k);
        __m512i vq1 = _mm512_loadu_si512(q1 + k);
        __m512i vq2 = _mm512_loadu_si512(q2 + k);
        __m512i vq3 = _mm512_loadu_si512(q3 + k);
        a0 = _mm512_dpbusd_epi32(a0, d, vq0); qs0 = _mm512_dpbusd_epi32(qs0, ones_i8, vq0);
        a1 = _mm512_dpbusd_epi32(a1, d, vq1); qs1 = _mm512_dpbusd_epi32(qs1, ones_i8, vq1);
        a2 = _mm512_dpbusd_epi32(a2, d, vq2); qs2 = _mm512_dpbusd_epi32(qs2, ones_i8, vq2);
        a3 = _mm512_dpbusd_epi32(a3, d, vq3); qs3 = _mm512_dpbusd_epi32(qs3, ones_i8, vq3);
    }
    int32_t s0 = _mm512_reduce_add_epi32(a0) - 128 * _mm512_reduce_add_epi32(qs0);
    int32_t s1 = _mm512_reduce_add_epi32(a1) - 128 * _mm512_reduce_add_epi32(qs1);
    int32_t s2 = _mm512_reduce_add_epi32(a2) - 128 * _mm512_reduce_add_epi32(qs2);
    int32_t s3 = _mm512_reduce_add_epi32(a3) - 128 * _mm512_reduce_add_epi32(qs3);
#elif FS_X86_64 && FS_ENABLE_AVX2
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (; k + 16 <= D; k += 16) {
        __m256i d = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dr + k)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + k)))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + k)))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q2 + k)))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q3 + k)))));
    }
    auto hsum = [](__m256i v) -> int32_t {
        __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
        lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
        return _mm_cvtsi128_si32(lo);
    };
    int32_t s0 = hsum(a0), s1 = hsum(a1), s2 = hsum(a2), s3 = hsum(a3);
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#endif
    for (; k < D; ++k) {
        int32_t dv = static_cast<int32_t>(dr[k]);
        s0 += dv * static_cast<int32_t>(q0[k]);
        s1 += dv * static_cast<int32_t>(q1[k]);
        s2 += dv * static_cast<int32_t>(q2[k]);
        s3 += dv * static_cast<int32_t>(q3[k]);
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
}

#if FS_ARM64 && FS_ENABLE_I8MM
static inline void dot_i8_4q_2d_i8mm(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2,
    const int8_t* __restrict__ q3,
    const int8_t* __restrict__ d0,
    const int8_t* __restrict__ d1,
    int D,
    int32_t* __restrict__ out_d0_4,
    int32_t* __restrict__ out_d1_4
) {
    int32x4_t c_0_01 = vdupq_n_s32(0);
    int32x4_t c_0_23 = vdupq_n_s32(0);
    int k = 0;
    for (; k + 16 <= D; k += 16) {
        int8x16_t vd0 = vld1q_s8(d0 + k);
        int8x16_t vd1 = vld1q_s8(d1 + k);
        int8x16_t vq0 = vld1q_s8(q0 + k);
        int8x16_t vq1 = vld1q_s8(q1 + k);
        int8x16_t vq2 = vld1q_s8(q2 + k);
        int8x16_t vq3 = vld1q_s8(q3 + k);

        int8x16_t d_lo = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(vd0), vreinterpretq_s64_s8(vd1)));
        int8x16_t d_hi = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(vd0), vreinterpretq_s64_s8(vd1)));
        int8x16_t q01_lo = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(vq0), vreinterpretq_s64_s8(vq1)));
        int8x16_t q01_hi = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(vq0), vreinterpretq_s64_s8(vq1)));
        int8x16_t q23_lo = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(vq2), vreinterpretq_s64_s8(vq3)));
        int8x16_t q23_hi = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(vq2), vreinterpretq_s64_s8(vq3)));

        c_0_01 = vmmlaq_s32(c_0_01, d_lo, q01_lo);
        c_0_01 = vmmlaq_s32(c_0_01, d_hi, q01_hi);
        c_0_23 = vmmlaq_s32(c_0_23, d_lo, q23_lo);
        c_0_23 = vmmlaq_s32(c_0_23, d_hi, q23_hi);
    }
    int32_t d0_0 = vgetq_lane_s32(c_0_01, 0), d0_1 = vgetq_lane_s32(c_0_01, 1);
    int32_t d1_0 = vgetq_lane_s32(c_0_01, 2), d1_1 = vgetq_lane_s32(c_0_01, 3);
    int32_t d0_2 = vgetq_lane_s32(c_0_23, 0), d0_3 = vgetq_lane_s32(c_0_23, 1);
    int32_t d1_2 = vgetq_lane_s32(c_0_23, 2), d1_3 = vgetq_lane_s32(c_0_23, 3);
    for (; k < D; ++k) {
        int32_t a0 = static_cast<int32_t>(d0[k]), a1 = static_cast<int32_t>(d1[k]);
        int32_t w0 = static_cast<int32_t>(q0[k]), w1 = static_cast<int32_t>(q1[k]);
        int32_t w2 = static_cast<int32_t>(q2[k]), w3 = static_cast<int32_t>(q3[k]);
        d0_0 += a0 * w0; d0_1 += a0 * w1; d0_2 += a0 * w2; d0_3 += a0 * w3;
        d1_0 += a1 * w0; d1_1 += a1 * w1; d1_2 += a1 * w2; d1_3 += a1 * w3;
    }
    out_d0_4[0] = d0_0; out_d0_4[1] = d0_1; out_d0_4[2] = d0_2; out_d0_4[3] = d0_3;
    out_d1_4[0] = d1_0; out_d1_4[1] = d1_1; out_d1_4[2] = d1_2; out_d1_4[3] = d1_3;
}

static inline void dot_i8_2q_2d_i8mm(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const int8_t* __restrict__ d0,
    const int8_t* __restrict__ d1,
    int D,
    int32_t* __restrict__ out_d0_2,
    int32_t* __restrict__ out_d1_2
) {
    int32x4_t c = vdupq_n_s32(0);
    int k = 0;
    for (; k + 16 <= D; k += 16) {
        int8x16_t vd0 = vld1q_s8(d0 + k);
        int8x16_t vd1 = vld1q_s8(d1 + k);
        int8x16_t vq0 = vld1q_s8(q0 + k);
        int8x16_t vq1 = vld1q_s8(q1 + k);
        int8x16_t d_lo = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(vd0), vreinterpretq_s64_s8(vd1)));
        int8x16_t d_hi = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(vd0), vreinterpretq_s64_s8(vd1)));
        int8x16_t q_lo = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(vq0), vreinterpretq_s64_s8(vq1)));
        int8x16_t q_hi = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(vq0), vreinterpretq_s64_s8(vq1)));
        c = vmmlaq_s32(c, d_lo, q_lo);
        c = vmmlaq_s32(c, d_hi, q_hi);
    }
    int32_t s00 = vgetq_lane_s32(c, 0), s01 = vgetq_lane_s32(c, 1);
    int32_t s10 = vgetq_lane_s32(c, 2), s11 = vgetq_lane_s32(c, 3);
    for (; k < D; ++k) {
        int32_t a0 = static_cast<int32_t>(d0[k]), a1 = static_cast<int32_t>(d1[k]);
        int32_t b0 = static_cast<int32_t>(q0[k]), b1 = static_cast<int32_t>(q1[k]);
        s00 += a0 * b0; s01 += a0 * b1;
        s10 += a1 * b0; s11 += a1 * b1;
    }
    out_d0_2[0] = s00; out_d0_2[1] = s01;
    out_d1_2[0] = s10; out_d1_2[1] = s11;
}
#endif

static inline uint32_t hamming_distance(const uint8_t* __restrict__ qb, const uint8_t* __restrict__ db, int n_bytes) {
    uint32_t dist = 0;
    int b = 0;
#if FS_ARM64
    uint32x4_t acc = vdupq_n_u32(0);
    for (; b + 64 <= n_bytes; b += 64) {
        uint8x16_t p0 = vcntq_u8(veorq_u8(vld1q_u8(qb + b + 0), vld1q_u8(db + b + 0)));
        uint8x16_t p1 = vcntq_u8(veorq_u8(vld1q_u8(qb + b + 16), vld1q_u8(db + b + 16)));
        uint8x16_t p2 = vcntq_u8(veorq_u8(vld1q_u8(qb + b + 32), vld1q_u8(db + b + 32)));
        uint8x16_t p3 = vcntq_u8(veorq_u8(vld1q_u8(qb + b + 48), vld1q_u8(db + b + 48)));
        uint8x16_t sum8 = vaddq_u8(vaddq_u8(p0, p1), vaddq_u8(p2, p3));
        acc = vpadalq_u16(acc, vpaddlq_u8(sum8));
    }
    for (; b + 16 <= n_bytes; b += 16) {
        uint8x16_t p = vcntq_u8(veorq_u8(vld1q_u8(qb + b), vld1q_u8(db + b)));
        acc = vpadalq_u16(acc, vpaddlq_u8(p));
    }
    dist += vaddvq_u32(acc);
#elif FS_X86_64 && FS_ENABLE_AVX512
    __m512i acc = _mm512_setzero_si512();
    for (; b + 64 <= n_bytes; b += 64) {
        __m512i xr = _mm512_xor_si512(_mm512_loadu_si512(qb + b), _mm512_loadu_si512(db + b));
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(xr));
    }
    dist += static_cast<uint32_t>(_mm512_reduce_add_epi64(acc));
#endif
    for (; b + 32 <= n_bytes; b += 32) {
        uint64_t q0, q1, q2, q3, d0, d1, d2, d3;
        std::memcpy(&q0, qb + b + 0, 8); std::memcpy(&d0, db + b + 0, 8);
        std::memcpy(&q1, qb + b + 8, 8); std::memcpy(&d1, db + b + 8, 8);
        std::memcpy(&q2, qb + b + 16, 8); std::memcpy(&d2, db + b + 16, 8);
        std::memcpy(&q3, qb + b + 24, 8); std::memcpy(&d3, db + b + 24, 8);
        dist += popcnt64(q0 ^ d0) + popcnt64(q1 ^ d1) + popcnt64(q2 ^ d2) + popcnt64(q3 ^ d3);
    }
    for (; b + 8 <= n_bytes; b += 8) {
        uint64_t q0, d0;
        std::memcpy(&q0, qb + b, 8);
        std::memcpy(&d0, db + b, 8);
        dist += popcnt64(q0 ^ d0);
    }
    for (; b < n_bytes; ++b) {
        dist += popcnt64(static_cast<uint64_t>(qb[b] ^ db[b]));
    }
    return dist;
}

static inline float reduce_window_scores(
    const float* __restrict__ w_scores,
    int n_win,
    int agg_mode,
    float hybrid_alpha
) {
    if (n_win <= 0) return -1e30f;
    if (agg_mode == 0) {
        float mx = w_scores[0];
        for (int i = 1; i < n_win; ++i) {
            if (w_scores[i] > mx) mx = w_scores[i];
        }
        return mx;
    }
    if (agg_mode == 3) {
        double sum = 0.0;
        for (int i = 0; i < n_win; ++i) sum += static_cast<double>(w_scores[i]);
        return static_cast<float>(sum / static_cast<double>(n_win));
    }
    if (agg_mode == 1) {
        float mx = w_scores[0];
        double sum = static_cast<double>(w_scores[0]);
        for (int i = 1; i < n_win; ++i) {
            float v = w_scores[i];
            if (v > mx) mx = v;
            sum += static_cast<double>(v);
        }
        float mean_v = static_cast<float>(sum / static_cast<double>(n_win));
        return hybrid_alpha * mx + (1.0f - hybrid_alpha) * mean_v;
    }
    if (n_win == 1) return w_scores[0];
    float m1 = w_scores[0], m2 = w_scores[1];
    if (m2 > m1) std::swap(m1, m2);
    for (int i = 2; i < n_win; ++i) {
        float v = w_scores[i];
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    return 0.5f * (m1 + m2);
}

static void score_int8_q_tile_slab(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_sc_f32,
    const int8_t* __restrict__ d_i8,
    const float* __restrict__ d_sc_f32,
    int Q,
    int q0,
    int q1,
    int d0,
    int d1,
    int N,
    int D,
    float* __restrict__ out_scores
) {
    (void)Q;
    int qi = q0;
    for (; qi + 4 <= q1; qi += 4) {
        const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
        const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
        const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
        const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
        const float qs0 = q_sc_f32[qi + 0], qs1 = q_sc_f32[qi + 1];
        const float qs2 = q_sc_f32[qi + 2], qs3 = q_sc_f32[qi + 3];
        float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
        float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;
        float* o2 = out_scores + static_cast<size_t>(qi + 2) * N;
        float* o3 = out_scores + static_cast<size_t>(qi + 3) * N;
        int di = d0;
#if FS_ARM64 && FS_ENABLE_I8MM
        for (; di + 2 <= d1; di += 2) {
            int32_t d0_4[4], d1_4[4];
            dot_i8_4q_2d_i8mm(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, d_i8 + static_cast<size_t>(di + 1) * D, D, d0_4, d1_4);
            const float ds0 = d_sc_f32[di], ds1 = d_sc_f32[di + 1];
            o0[di] = static_cast<float>(d0_4[0]) * (qs0 * ds0);
            o1[di] = static_cast<float>(d0_4[1]) * (qs1 * ds0);
            o2[di] = static_cast<float>(d0_4[2]) * (qs2 * ds0);
            o3[di] = static_cast<float>(d0_4[3]) * (qs3 * ds0);
            o0[di + 1] = static_cast<float>(d1_4[0]) * (qs0 * ds1);
            o1[di + 1] = static_cast<float>(d1_4[1]) * (qs1 * ds1);
            o2[di + 1] = static_cast<float>(d1_4[2]) * (qs2 * ds1);
            o3[di + 1] = static_cast<float>(d1_4[3]) * (qs3 * ds1);
        }
#endif
        for (; di < d1; ++di) {
            int32_t d4[4];
            dot_i8_4q_1d(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, D, d4);
            const float ds = d_sc_f32[di];
            o0[di] = static_cast<float>(d4[0]) * (qs0 * ds);
            o1[di] = static_cast<float>(d4[1]) * (qs1 * ds);
            o2[di] = static_cast<float>(d4[2]) * (qs2 * ds);
            o3[di] = static_cast<float>(d4[3]) * (qs3 * ds);
        }
    }
#if FS_ARM64 && FS_ENABLE_I8MM
    for (; qi + 2 <= q1; qi += 2) {
        const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
        const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
        const float qs0 = q_sc_f32[qi + 0], qs1 = q_sc_f32[qi + 1];
        float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
        float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;
        int di = d0;
        for (; di + 2 <= d1; di += 2) {
            int32_t d0_2[2], d1_2[2];
            dot_i8_2q_2d_i8mm(qr0, qr1, d_i8 + static_cast<size_t>(di) * D, d_i8 + static_cast<size_t>(di + 1) * D, D, d0_2, d1_2);
            const float ds0 = d_sc_f32[di], ds1 = d_sc_f32[di + 1];
            o0[di] = static_cast<float>(d0_2[0]) * (qs0 * ds0);
            o1[di] = static_cast<float>(d0_2[1]) * (qs1 * ds0);
            o0[di + 1] = static_cast<float>(d1_2[0]) * (qs0 * ds1);
            o1[di + 1] = static_cast<float>(d1_2[1]) * (qs1 * ds1);
        }
        for (; di < d1; ++di) {
            const int8_t* dr = d_i8 + static_cast<size_t>(di) * D;
            const float ds = d_sc_f32[di];
            o0[di] = static_cast<float>(dot_i8_1(qr0, dr, D)) * (qs0 * ds);
            o1[di] = static_cast<float>(dot_i8_1(qr1, dr, D)) * (qs1 * ds);
        }
    }
#endif
    for (; qi < q1; ++qi) {
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
        const float qs = q_sc_f32[qi];
        float* o = out_scores + static_cast<size_t>(qi) * N;
        for (int di = d0; di < d1; ++di) {
            o[di] = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D, D)) * (qs * d_sc_f32[di]);
        }
    }
}

static inline int find_hist_cutoff(const int* hist_counts, int hist_len, int target_r, int& rem_eq) {
    int acc = 0;
    for (int b = 0; b < hist_len; ++b) {
        int c = hist_counts[b];
        if (acc + c >= target_r) {
            rem_eq = target_r - acc;
            return b;
        }
        acc += c;
    }
    rem_eq = 0;
    return hist_len - 1;
}

static constexpr double FS_PI = 3.14159265358979323846;

static inline uint16_t f32_to_fp16_bits(float v) {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__)
    _Float16 f = static_cast<_Float16>(v);
    uint16_t h = 0;
    std::memcpy(&h, &f, sizeof(h));
    return h;
#else
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

struct FlatTopK {
    ScoreId* data;
    int size;
    int cap;
    float thresh;

    inline void init(ScoreId* ptr, int k) {
        data = ptr;
        size = 0;
        cap = k;
        thresh = -1e30f;
    }

    inline void push(float score, int32_t id) {
        if (cap <= 0) return;
        if (size < cap) {
            data[size++] = ScoreId{score, id};
            std::push_heap(data, data + size, HitWorseFirst{});
            if (size == cap) thresh = data[0].score;
        } else if (is_better_hit(score, id, data[0].score, data[0].id)) {
            std::pop_heap(data, data + size, HitWorseFirst{});
            data[size - 1] = ScoreId{score, id};
            std::push_heap(data, data + size, HitWorseFirst{});
            thresh = data[0].score;
        }
    }
};

static inline void topk_finalize_buf(
    ScoreId* buf, int n_items, int eff_k, int top_k, int32_t* out_idx, float* out_sc
) {
    const int n_fill = std::min(eff_k, n_items);
    if (n_items > n_fill) {
        std::nth_element(buf, buf + n_fill, buf + n_items, [](const ScoreId& a, const ScoreId& b) {
            return is_better_hit(a.score, a.id, b.score, b.id);
        });
    }
    std::sort(buf, buf + n_fill, [](const ScoreId& a, const ScoreId& b) {
        return is_better_hit(a.score, a.id, b.score, b.id);
    });
    for (int k = 0; k < n_fill; ++k) { out_idx[k] = buf[k].id; out_sc[k] = buf[k].score; }
    for (int k = n_fill; k < top_k; ++k) { out_idx[k] = -1; out_sc[k] = -1e30f; }
}

// ============================================================================
// Fast Deterministic 2-Pass Block-64/32 Orthogonal RHT (SplitMix64 signs)
// ============================================================================

static inline uint64_t splitmix64_step(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int resolve_rht_block_size(int D) {
    if (D >= 64 && (D % 64) == 0) return 64;
    if (D >= 32 && (D % 32) == 0) return 32;
    return 1;
}

static void make_rht_signs(int D, uint64_t seed, float* r1, float* r2) {
    uint64_t st = seed ^ (static_cast<uint64_t>(D) * 0x517CC1B727220A95ULL);
    for (int i = 0; i < D; ++i) r1[i] = (splitmix64_step(st) & 1ULL) ? 1.0f : -1.0f;
    for (int i = 0; i < D; ++i) r2[i] = (splitmix64_step(st) & 1ULL) ? 1.0f : -1.0f;
}

static inline void fwht_inplace_block(float* __restrict__ a, int blk) {
    for (int step = 1; step < blk; step <<= 1) {
        const int jump = step << 1;
        for (int i = 0; i < blk; i += jump) {
            int j = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
            if (step >= 4) {
                for (; j + 4 <= step; j += 4) {
                    float32x4_t u = vld1q_f32(a + i + j);
                    float32x4_t v = vld1q_f32(a + i + step + j);
                    vst1q_f32(a + i + j, vaddq_f32(u, v));
                    vst1q_f32(a + i + step + j, vsubq_f32(u, v));
                }
            }
#endif
            for (; j < step; ++j) {
                float u = a[i + j], v = a[i + step + j];
                a[i + j] = u + v;
                a[i + step + j] = u - v;
            }
        }
    }
    const float inv_s = (blk == 64) ? 0.125f : static_cast<float>(1.0 / std::sqrt(static_cast<double>(blk)));
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    float32x4_t vs = vdupq_n_f32(inv_s);
    for (; k + 4 <= blk; k += 4) vst1q_f32(a + k, vmulq_f32(vld1q_f32(a + k), vs));
#endif
    for (; k < blk; ++k) a[k] *= inv_s;
}

static void rht_forward_row(
    const float* __restrict__ src, const float* __restrict__ r1, const float* __restrict__ r2,
    int D, int blk, float* __restrict__ tmp, float* __restrict__ dst
) {
    if (blk <= 1) { if (src != dst) std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float)); return; }
    const int n_blk = D / blk;
    for (int i = 0; i < D; ++i) tmp[i] = src[i] * r1[i];
    for (int b = 0; b < n_blk; ++b) fwht_inplace_block(tmp + b * blk, blk);
    for (int b = 0; b < n_blk; ++b)
        for (int j = 0; j < blk; ++j) {
            const int dst_idx = j * n_blk + b;
            dst[dst_idx] = tmp[b * blk + j] * r2[dst_idx];
        }
    for (int b = 0; b < n_blk; ++b) fwht_inplace_block(dst + b * blk, blk);
}

static void rht_inverse_row(
    const float* __restrict__ src, const float* __restrict__ r1, const float* __restrict__ r2,
    int D, int blk, float* __restrict__ tmp, float* __restrict__ dst
) {
    if (blk <= 1) { if (src != dst) std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float)); return; }
    const int n_blk = D / blk;
    std::memcpy(tmp, src, static_cast<size_t>(D) * sizeof(float));
    for (int b = 0; b < n_blk; ++b) fwht_inplace_block(tmp + b * blk, blk);
    for (int i = 0; i < D; ++i) tmp[i] *= r2[i];
    for (int b = 0; b < n_blk; ++b)
        for (int j = 0; j < blk; ++j) dst[b * blk + j] = tmp[j * n_blk + b];
    for (int b = 0; b < n_blk; ++b) fwht_inplace_block(dst + b * blk, blk);
    for (int i = 0; i < D; ++i) dst[i] *= r1[i];
}

// ============================================================================
// PHASE 1A: Zero-Spill FS_NOINLINE pq4d_c16 FastScan Inner Kernels
// ============================================================================

#if FS_ARM64 && FS_ENABLE_DOTPROD
static FS_NOINLINE void neon_transpose_16x16_u8(
    const uint8_t* __restrict__ src, size_t src_stride, uint8_t* __restrict__ dst, size_t dst_stride
) {
    uint8x16_t r[16];
    for (int i = 0; i < 16; ++i) r[i] = vld1q_u8(src + static_cast<size_t>(i) * src_stride);
    uint8x16_t t0[16];
    for (int i = 0; i < 8; ++i) {
        t0[2 * i + 0] = vtrn1q_u8(r[2 * i], r[2 * i + 1]);
        t0[2 * i + 1] = vtrn2q_u8(r[2 * i], r[2 * i + 1]);
    }
    uint16x8_t t1[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            uint16x8_t a = vreinterpretq_u16_u8(t0[4 * i + j]);
            uint16x8_t b = vreinterpretq_u16_u8(t0[4 * i + 2 + j]);
            t1[4 * i + j] = vtrn1q_u16(a, b);
            t1[4 * i + 2 + j] = vtrn2q_u16(a, b);
        }
    uint32x4_t t2[16];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) {
            uint32x4_t a = vreinterpretq_u32_u16(t1[8 * i + j]);
            uint32x4_t b = vreinterpretq_u32_u16(t1[8 * i + 4 + j]);
            t2[8 * i + j] = vtrn1q_u32(a, b);
            t2[8 * i + 4 + j] = vtrn2q_u32(a, b);
        }
    for (int j = 0; j < 8; ++j) {
        uint64x2_t a = vreinterpretq_u64_u32(t2[j]);
        uint64x2_t b = vreinterpretq_u64_u32(t2[8 + j]);
        vst1q_u8(dst + static_cast<size_t>(j) * dst_stride, vreinterpretq_u8_u64(vtrn1q_u64(a, b)));
        vst1q_u8(dst + static_cast<size_t>(8 + j) * dst_stride, vreinterpretq_u8_u64(vtrn2q_u64(a, b)));
    }
}

// 32 docs x 4 queries, LUT-6bit (2-step u8 unroll, 4*63=252 <= 255), ZERO register spills!
static FS_NOINLINE void pq4d_blk32_4q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t q0_0=vdupq_n_u16(0), q0_1=vdupq_n_u16(0), q0_2=vdupq_n_u16(0), q0_3=vdupq_n_u16(0);
    uint16x8_t q1_0=vdupq_n_u16(0), q1_1=vdupq_n_u16(0), q1_2=vdupq_n_u16(0), q1_3=vdupq_n_u16(0);
    uint16x8_t q2_0=vdupq_n_u16(0), q2_1=vdupq_n_u16(0), q2_2=vdupq_n_u16(0), q2_3=vdupq_n_u16(0);
    uint16x8_t q3_0=vdupq_n_u16(0), q3_1=vdupq_n_u16(0), q3_2=vdupq_n_u16(0), q3_3=vdupq_n_u16(0);
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        uint8x16_t c00 = vld1q_u8(blk + o0), c01 = vld1q_u8(blk + o0 + 16);
        uint8x16_t lo00 = vandq_u8(c00, m0f), hi00 = vshrq_n_u8(c00, 4);
        uint8x16_t lo01 = vandq_u8(c01, m0f), hi01 = vshrq_n_u8(c01, 4);
        uint8x16_t c10 = vld1q_u8(blk + o1), c11 = vld1q_u8(blk + o1 + 16);
        uint8x16_t lo10 = vandq_u8(c10, m0f), hi10 = vshrq_n_u8(c10, 4);
        uint8x16_t lo11 = vandq_u8(c11, m0f), hi11 = vshrq_n_u8(c11, 4);
        auto st2 = [&](const uint8_t* lq, uint16x8_t& a0, uint16x8_t& a1, uint16x8_t& a2, uint16x8_t& a3) {
            uint8x16_t ll0 = vld1q_u8(lq + o0), lh0 = vld1q_u8(lq + o0 + 16);
            uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll0, lo00), vqtbl1q_u8(lh0, hi00));
            uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll0, lo01), vqtbl1q_u8(lh0, hi01));
            uint8x16_t ll1 = vld1q_u8(lq + o1), lh1 = vld1q_u8(lq + o1 + 16);
            s0 = vaddq_u8(s0, vaddq_u8(vqtbl1q_u8(ll1, lo10), vqtbl1q_u8(lh1, hi10)));
            s1 = vaddq_u8(s1, vaddq_u8(vqtbl1q_u8(ll1, lo11), vqtbl1q_u8(lh1, hi11)));
            a0 = vaddw_u8(a0, vget_low_u8(s0)); a1 = vaddw_high_u8(a1, s0);
            a2 = vaddw_u8(a2, vget_low_u8(s1)); a3 = vaddw_high_u8(a3, s1);
        };
        st2(l0, q0_0, q0_1, q0_2, q0_3); st2(l1, q1_0, q1_1, q1_2, q1_3);
        st2(l2, q2_0, q2_1, q2_2, q2_3); st2(l3, q3_0, q3_1, q3_2, q3_3);
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        uint8x16_t c0 = vld1q_u8(blk + o0), c1 = vld1q_u8(blk + o0 + 16);
        uint8x16_t lo0 = vandq_u8(c0, m0f), hi0 = vshrq_n_u8(c0, 4);
        uint8x16_t lo1 = vandq_u8(c1, m0f), hi1 = vshrq_n_u8(c1, 4);
        auto st1 = [&](const uint8_t* lq, uint16x8_t& a0, uint16x8_t& a1, uint16x8_t& a2, uint16x8_t& a3) {
            uint8x16_t ll = vld1q_u8(lq + o0), lh = vld1q_u8(lq + o0 + 16);
            uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll, lo0), vqtbl1q_u8(lh, hi0));
            uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll, lo1), vqtbl1q_u8(lh, hi1));
            a0 = vaddw_u8(a0, vget_low_u8(s0)); a1 = vaddw_high_u8(a1, s0);
            a2 = vaddw_u8(a2, vget_low_u8(s1)); a3 = vaddw_high_u8(a3, s1);
        };
        st1(l0, q0_0, q0_1, q0_2, q0_3); st1(l1, q1_0, q1_1, q1_2, q1_3);
        st1(l2, q2_0, q2_1, q2_2, q2_3); st1(l3, q3_0, q3_1, q3_2, q3_3);
    }
    vst1q_u16(out4x32+0, q0_0);  vst1q_u16(out4x32+8, q0_1);  vst1q_u16(out4x32+16, q0_2);  vst1q_u16(out4x32+24, q0_3);
    vst1q_u16(out4x32+32, q1_0); vst1q_u16(out4x32+40, q1_1); vst1q_u16(out4x32+48, q1_2);  vst1q_u16(out4x32+56, q1_3);
    vst1q_u16(out4x32+64, q2_0); vst1q_u16(out4x32+72, q2_1); vst1q_u16(out4x32+80, q2_2);  vst1q_u16(out4x32+88, q2_3);
    vst1q_u16(out4x32+96, q3_0); vst1q_u16(out4x32+104, q3_1); vst1q_u16(out4x32+112, q3_2); vst1q_u16(out4x32+120, q3_3);
}

// 64 docs x 1 query, LUT-6bit (2-step u8 unroll), ZERO register spills!
static FS_NOINLINE void pq4d_blk64_1q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t a0=vdupq_n_u16(0), a1=vdupq_n_u16(0), a2=vdupq_n_u16(0), a3=vdupq_n_u16(0);
    uint16x8_t b0=vdupq_n_u16(0), b1=vdupq_n_u16(0), b2=vdupq_n_u16(0), b3=vdupq_n_u16(0);
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        uint8x16_t ll0 = vld1q_u8(lq + o0), lh0 = vld1q_u8(lq + o0 + 16);
        uint8x16_t x0 = vld1q_u8(blk0 + o0), x1 = vld1q_u8(blk0 + o0 + 16);
        uint8x16_t x2 = vld1q_u8(blk1 + o0), x3 = vld1q_u8(blk1 + o0 + 16);
        uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x0, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x0, 4)));
        uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x1, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x1, 4)));
        uint8x16_t s2 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x2, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x2, 4)));
        uint8x16_t s3 = vaddq_u8(vqtbl1q_u8(ll0, vandq_u8(x3, m0f)), vqtbl1q_u8(lh0, vshrq_n_u8(x3, 4)));

        uint8x16_t ll1 = vld1q_u8(lq + o1), lh1 = vld1q_u8(lq + o1 + 16);
        x0 = vld1q_u8(blk0 + o1); x1 = vld1q_u8(blk0 + o1 + 16);
        x2 = vld1q_u8(blk1 + o1); x3 = vld1q_u8(blk1 + o1 + 16);
        s0 = vaddq_u8(s0, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x0, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x0, 4))));
        s1 = vaddq_u8(s1, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x1, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x1, 4))));
        s2 = vaddq_u8(s2, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x2, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x2, 4))));
        s3 = vaddq_u8(s3, vaddq_u8(vqtbl1q_u8(ll1, vandq_u8(x3, m0f)), vqtbl1q_u8(lh1, vshrq_n_u8(x3, 4))));

        a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
        a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
        b0=vaddw_u8(b0,vget_low_u8(s2)); b1=vaddw_high_u8(b1,s2);
        b2=vaddw_u8(b2,vget_low_u8(s3)); b3=vaddw_high_u8(b3,s3);
    }
    if (m < n_bytes) {
        const size_t off = static_cast<size_t>(m) * 32;
        uint8x16_t ll = vld1q_u8(lq + off), lh = vld1q_u8(lq + off + 16);
        uint8x16_t x0 = vld1q_u8(blk0 + off), x1 = vld1q_u8(blk0 + off + 16);
        uint8x16_t x2 = vld1q_u8(blk1 + off), x3 = vld1q_u8(blk1 + off + 16);
        uint8x16_t s0 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x0, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x0, 4)));
        uint8x16_t s1 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x1, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x1, 4)));
        uint8x16_t s2 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x2, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x2, 4)));
        uint8x16_t s3 = vaddq_u8(vqtbl1q_u8(ll, vandq_u8(x3, m0f)), vqtbl1q_u8(lh, vshrq_n_u8(x3, 4)));
        a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
        a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
        b0=vaddw_u8(b0,vget_low_u8(s2)); b1=vaddw_high_u8(b1,s2);
        b2=vaddw_u8(b2,vget_low_u8(s3)); b3=vaddw_high_u8(b3,s3);
    }
    vst1q_u16(out64+0, a0);  vst1q_u16(out64+8, a1);  vst1q_u16(out64+16, a2); vst1q_u16(out64+24, a3);
    vst1q_u16(out64+32, b0); vst1q_u16(out64+40, b1); vst1q_u16(out64+48, b2); vst1q_u16(out64+56, b3);
}

// 32 docs x 4 queries, 0 register spills inside m-loop!
template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_4q_u16_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t q0_0=vdupq_n_u16(0), q0_1=vdupq_n_u16(0), q0_2=vdupq_n_u16(0), q0_3=vdupq_n_u16(0);
    uint16x8_t q1_0=vdupq_n_u16(0), q1_1=vdupq_n_u16(0), q1_2=vdupq_n_u16(0), q1_3=vdupq_n_u16(0);
    uint16x8_t q2_0=vdupq_n_u16(0), q2_1=vdupq_n_u16(0), q2_2=vdupq_n_u16(0), q2_3=vdupq_n_u16(0);
    uint16x8_t q3_0=vdupq_n_u16(0), q3_1=vdupq_n_u16(0), q3_2=vdupq_n_u16(0), q3_3=vdupq_n_u16(0);
    for (int m = 0; m < n_bytes; ++m) {
        const uint8_t* bp = blk + static_cast<size_t>(m) * 32;
        uint8x16_t c0 = vld1q_u8(bp + 0), c1 = vld1q_u8(bp + 16);
        uint8x16_t lo0 = vandq_u8(c0, m0f), hi0 = vshrq_n_u8(c0, 4);
        uint8x16_t lo1 = vandq_u8(c1, m0f), hi1 = vshrq_n_u8(c1, 4);
        const size_t loff = static_cast<size_t>(m) * 32;
        auto step = [&](const uint8_t* lq, uint16x8_t& a0, uint16x8_t& a1, uint16x8_t& a2, uint16x8_t& a3) {
            uint8x16_t ll = vld1q_u8(lq + loff), lh = vld1q_u8(lq + loff + 16);
            uint8x16_t v0l = vqtbl1q_u8(ll, lo0), v0h = vqtbl1q_u8(lh, hi0);
            uint8x16_t v1l = vqtbl1q_u8(ll, lo1), v1h = vqtbl1q_u8(lh, hi1);
            if constexpr (LUT7) {
                uint8x16_t s0 = vaddq_u8(v0l, v0h), s1 = vaddq_u8(v1l, v1h);
                a0 = vaddw_u8(a0, vget_low_u8(s0)); a1 = vaddw_high_u8(a1, s0);
                a2 = vaddw_u8(a2, vget_low_u8(s1)); a3 = vaddw_high_u8(a3, s1);
            } else {
                a0 = vaddw_u8(a0, vget_low_u8(v0l)); a1 = vaddw_high_u8(a1, v0l);
                a0 = vaddw_u8(a0, vget_low_u8(v0h)); a1 = vaddw_high_u8(a1, v0h);
                a2 = vaddw_u8(a2, vget_low_u8(v1l)); a3 = vaddw_high_u8(a3, v1l);
                a2 = vaddw_u8(a2, vget_low_u8(v1h)); a3 = vaddw_high_u8(a3, v1h);
            }
        };
        step(l0, q0_0, q0_1, q0_2, q0_3);
        step(l1, q1_0, q1_1, q1_2, q1_3);
        step(l2, q2_0, q2_1, q2_2, q2_3);
        step(l3, q3_0, q3_1, q3_2, q3_3);
    }
    vst1q_u16(out4x32+0, q0_0);  vst1q_u16(out4x32+8, q0_1);  vst1q_u16(out4x32+16, q0_2);  vst1q_u16(out4x32+24, q0_3);
    vst1q_u16(out4x32+32, q1_0); vst1q_u16(out4x32+40, q1_1); vst1q_u16(out4x32+48, q1_2);  vst1q_u16(out4x32+56, q1_3);
    vst1q_u16(out4x32+64, q2_0); vst1q_u16(out4x32+72, q2_1); vst1q_u16(out4x32+80, q2_2);  vst1q_u16(out4x32+88, q2_3);
    vst1q_u16(out4x32+96, q3_0); vst1q_u16(out4x32+104, q3_1); vst1q_u16(out4x32+112, q3_2); vst1q_u16(out4x32+120, q3_3);
}

// 64 docs x 1 query, 0 register spills inside m-loop!
template <bool LUT7>
static FS_NOINLINE void pq4d_blk64_1q_u16_kernel(
    const uint8_t* __restrict__ blk0,
    const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq,
    int n_bytes, uint16_t* __restrict__ out64
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t a0=vdupq_n_u16(0), a1=vdupq_n_u16(0), a2=vdupq_n_u16(0), a3=vdupq_n_u16(0);
    uint16x8_t b0=vdupq_n_u16(0), b1=vdupq_n_u16(0), b2=vdupq_n_u16(0), b3=vdupq_n_u16(0);
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        uint8x16_t ll = vld1q_u8(lq + off), lh = vld1q_u8(lq + off + 16);
        uint8x16_t x0 = vld1q_u8(blk0 + off), x1 = vld1q_u8(blk0 + off + 16);
        uint8x16_t x2 = vld1q_u8(blk1 + off), x3 = vld1q_u8(blk1 + off + 16);
        uint8x16_t v0l=vqtbl1q_u8(ll, vandq_u8(x0, m0f)), v0h=vqtbl1q_u8(lh, vshrq_n_u8(x0, 4));
        uint8x16_t v1l=vqtbl1q_u8(ll, vandq_u8(x1, m0f)), v1h=vqtbl1q_u8(lh, vshrq_n_u8(x1, 4));
        uint8x16_t v2l=vqtbl1q_u8(ll, vandq_u8(x2, m0f)), v2h=vqtbl1q_u8(lh, vshrq_n_u8(x2, 4));
        uint8x16_t v3l=vqtbl1q_u8(ll, vandq_u8(x3, m0f)), v3h=vqtbl1q_u8(lh, vshrq_n_u8(x3, 4));
        if constexpr (LUT7) {
            uint8x16_t s0=vaddq_u8(v0l,v0h), s1=vaddq_u8(v1l,v1h), s2=vaddq_u8(v2l,v2h), s3=vaddq_u8(v3l,v3h);
            a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
            a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
            b0=vaddw_u8(b0,vget_low_u8(s2)); b1=vaddw_high_u8(b1,s2);
            b2=vaddw_u8(b2,vget_low_u8(s3)); b3=vaddw_high_u8(b3,s3);
        } else {
            a0=vaddw_u8(a0,vget_low_u8(v0l)); a1=vaddw_high_u8(a1,v0l); a0=vaddw_u8(a0,vget_low_u8(v0h)); a1=vaddw_high_u8(a1,v0h);
            a2=vaddw_u8(a2,vget_low_u8(v1l)); a3=vaddw_high_u8(a3,v1l); a2=vaddw_u8(a2,vget_low_u8(v1h)); a3=vaddw_high_u8(a3,v1h);
            b0=vaddw_u8(b0,vget_low_u8(v2l)); b1=vaddw_high_u8(b1,v2l); b0=vaddw_u8(b0,vget_low_u8(v2h)); b1=vaddw_high_u8(b1,v2h);
            b2=vaddw_u8(b2,vget_low_u8(v3l)); b3=vaddw_high_u8(b3,v3l); b2=vaddw_u8(b2,vget_low_u8(v3h)); b3=vaddw_high_u8(b3,v3h);
        }
    }
    vst1q_u16(out64+0, a0);  vst1q_u16(out64+8, a1);  vst1q_u16(out64+16, a2); vst1q_u16(out64+24, a3);
    vst1q_u16(out64+32, b0); vst1q_u16(out64+40, b1); vst1q_u16(out64+48, b2); vst1q_u16(out64+56, b3);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_1q_u16_kernel(
    const uint8_t* __restrict__ blk, const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out32
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    uint16x8_t a0=vdupq_n_u16(0), a1=vdupq_n_u16(0), a2=vdupq_n_u16(0), a3=vdupq_n_u16(0);
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        uint8x16_t ll = vld1q_u8(lq + off), lh = vld1q_u8(lq + off + 16);
        uint8x16_t x0 = vld1q_u8(blk + off), x1 = vld1q_u8(blk + off + 16);
        uint8x16_t v0l=vqtbl1q_u8(ll, vandq_u8(x0, m0f)), v0h=vqtbl1q_u8(lh, vshrq_n_u8(x0, 4));
        uint8x16_t v1l=vqtbl1q_u8(ll, vandq_u8(x1, m0f)), v1h=vqtbl1q_u8(lh, vshrq_n_u8(x1, 4));
        if constexpr (LUT7) {
            uint8x16_t s0=vaddq_u8(v0l,v0h), s1=vaddq_u8(v1l,v1h);
            a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
            a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
        } else {
            a0=vaddw_u8(a0,vget_low_u8(v0l)); a1=vaddw_high_u8(a1,v0l); a0=vaddw_u8(a0,vget_low_u8(v0h)); a1=vaddw_high_u8(a1,v0h);
            a2=vaddw_u8(a2,vget_low_u8(v1l)); a3=vaddw_high_u8(a3,v1l); a2=vaddw_u8(a2,vget_low_u8(v1h)); a3=vaddw_high_u8(a3,v1h);
        }
    }
    vst1q_u16(out32+0, a0); vst1q_u16(out32+8, a1); vst1q_u16(out32+16, a2); vst1q_u16(out32+24, a3);
}
#endif

static void build_pq4d_luts_u8(
    const float* __restrict__ q_c_rot,
    const float* __restrict__ codebook_f32,
    int Q, int D, int has_scale_bias, int q_max_int, int workers,
    uint8_t* __restrict__ out_luts,
    float* __restrict__ out_scales,
    float* __restrict__ out_biases,
    float* __restrict__ out_f32_luts
) {
    const int G = D / 4;
    float cb0[16], cb1[16], cb2[16], cb3[16], cb_hn2[16];
    for (int c = 0; c < 16; ++c) {
        cb0[c] = codebook_f32[c * 4 + 0]; cb1[c] = codebook_f32[c * 4 + 1];
        cb2[c] = codebook_f32[c * 4 + 2]; cb3[c] = codebook_f32[c * 4 + 3];
        cb_hn2[c] = has_scale_bias ? 0.0f : (0.5f * (cb0[c]*cb0[c] + cb1[c]*cb1[c] + cb2[c]*cb2[c] + cb3[c]*cb3[c]));
    }
    const float qmax_f = static_cast<float>(q_max_int);

    auto build_q = [&](int qi) {
        const float* qr = q_c_rot + static_cast<size_t>(qi) * D;
        std::vector<float> local_t;
        float* t_buf = out_f32_luts ? (out_f32_luts + static_cast<size_t>(qi) * G * 16) : nullptr;
        if (!t_buf) { local_t.resize(static_cast<size_t>(G) * 16); t_buf = local_t.data(); }
        std::vector<float> mins(static_cast<size_t>(G));
        double sum_min = 0.0;
        float max_span = 0.0f;

#if FS_ARM64 && FS_ENABLE_DOTPROD
        const float32x4_t c0_0=vld1q_f32(cb0+0), c0_1=vld1q_f32(cb0+4), c0_2=vld1q_f32(cb0+8), c0_3=vld1q_f32(cb0+12);
        const float32x4_t c1_0=vld1q_f32(cb1+0), c1_1=vld1q_f32(cb1+4), c1_2=vld1q_f32(cb1+8), c1_3=vld1q_f32(cb1+12);
        const float32x4_t c2_0=vld1q_f32(cb2+0), c2_1=vld1q_f32(cb2+4), c2_2=vld1q_f32(cb2+8), c2_3=vld1q_f32(cb2+12);
        const float32x4_t c3_0=vld1q_f32(cb3+0), c3_1=vld1q_f32(cb3+4), c3_2=vld1q_f32(cb3+8), c3_3=vld1q_f32(cb3+12);
        const float32x4_t hn_0=vld1q_f32(cb_hn2+0), hn_1=vld1q_f32(cb_hn2+4), hn_2=vld1q_f32(cb_hn2+8), hn_3=vld1q_f32(cb_hn2+12);
        for (int g = 0; g < G; ++g) {
            float32x4_t q0=vdupq_n_f32(qr[g*4+0]), q1=vdupq_n_f32(qr[g*4+1]), q2=vdupq_n_f32(qr[g*4+2]), q3=vdupq_n_f32(qr[g*4+3]);
            float32x4_t v0 = vsubq_f32(vmlaq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(q0, c0_0), q1, c1_0), q2, c2_0), q3, c3_0), hn_0);
            float32x4_t v1 = vsubq_f32(vmlaq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(q0, c0_1), q1, c1_1), q2, c2_1), q3, c3_1), hn_1);
            float32x4_t v2 = vsubq_f32(vmlaq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(q0, c0_2), q1, c1_2), q2, c2_2), q3, c3_2), hn_2);
            float32x4_t v3 = vsubq_f32(vmlaq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(q0, c0_3), q1, c1_3), q2, c2_3), q3, c3_3), hn_3);
            float* tg = t_buf + static_cast<size_t>(g) * 16;
            vst1q_f32(tg+0, v0); vst1q_f32(tg+4, v1); vst1q_f32(tg+8, v2); vst1q_f32(tg+12, v3);
            float mn = vminvq_f32(vminq_f32(vminq_f32(v0, v1), vminq_f32(v2, v3)));
            float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
            mins[g] = mn; sum_min += static_cast<double>(mn);
            float span = mx - mn; if (span > max_span) max_span = span;
        }
#else
        for (int g = 0; g < G; ++g) {
            const float q0=qr[g*4+0], q1=qr[g*4+1], q2=qr[g*4+2], q3=qr[g*4+3];
            float* tg = t_buf + static_cast<size_t>(g) * 16;
            float mn = 1e30f, mx = -1e30f;
            for (int c = 0; c < 16; ++c) {
                float v = q0*cb0[c] + q1*cb1[c] + q2*cb2[c] + q3*cb3[c] - cb_hn2[c];
                tg[c] = v; if (v < mn) mn = v; if (v > mx) mx = v;
            }
            mins[g] = mn; sum_min += static_cast<double>(mn);
            float span = mx - mn; if (span > max_span) max_span = span;
        }
#endif
        const float sc = (max_span > 1e-12f) ? (max_span / qmax_f) : 0.0f;
        const float inv_sc = (max_span > 1e-12f) ? (qmax_f / max_span) : 0.0f;
        out_scales[qi] = sc; out_biases[qi] = static_cast<float>(sum_min);
        uint8_t* dst = out_luts + static_cast<size_t>(qi) * G * 16;

#if FS_ARM64 && FS_ENABLE_DOTPROD
        const float32x4_t v_inv = vdupq_n_f32(inv_sc);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_qmax = vdupq_n_f32(qmax_f);
        for (int g = 0; g < G; ++g) {
            const float32x4_t v_mn = vdupq_n_f32(mins[g]);
            const float* tg = t_buf + static_cast<size_t>(g) * 16;
            auto q4 = [&](int off) -> uint32x4_t {
                float32x4_t x = vmulq_f32(vsubq_f32(vld1q_f32(tg + off), v_mn), v_inv);
                return vcvtnq_u32_f32(vmaxq_f32(v_zero, vminq_f32(v_qmax, x)));
            };
            uint16x8_t p01 = vcombine_u16(vmovn_u32(q4(0)), vmovn_u32(q4(4)));
            uint16x8_t p23 = vcombine_u16(vmovn_u32(q4(8)), vmovn_u32(q4(12)));
            vst1q_u8(dst + static_cast<size_t>(g) * 16, vcombine_u8(vmovn_u16(p01), vmovn_u16(p23)));
        }
#else
        for (int g = 0; g < G; ++g) {
            const float mn = mins[g];
            const float* tg = t_buf + static_cast<size_t>(g) * 16;
            uint8_t* dg = dst + static_cast<size_t>(g) * 16;
            for (int c = 0; c < 16; ++c) {
                int iv = static_cast<int>(std::lrintf((tg[c] - mn) * inv_sc));
                dg[c] = static_cast<uint8_t>(std::max(0, std::min(q_max_int, iv)));
            }
        }
#endif
    };

    // Only pay a separate barrier for LUT build when Q >= 64!
    if (workers > 1 && Q >= 64) {
        const int nt = std::min(workers, Q);
        parallel_for_chunks(nt, [&](int tid) {
            const int q0 = (tid * Q) / nt, q1 = ((tid + 1) * Q) / nt;
            for (int qi = q0; qi < q1; ++qi) build_q(qi);
        });
    } else {
        for (int qi = 0; qi < Q; ++qi) build_q(qi);
    }
}

static inline float pq4d_exact_doc_score_f32(
    const uint8_t* __restrict__ packed_blocks, const uint8_t* __restrict__ raw_codes_u8,
    int doc_id, int n_bytes,
    const float* __restrict__ f32_lut_q, float q_const, const uint16_t* __restrict__ sb_u16
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (raw_codes_u8 != nullptr) {
        const uint8_t* rp = raw_codes_u8 + static_cast<size_t>(doc_id) * n_bytes;
        int m = 0;
        for (; m + 4 <= n_bytes; m += 4) {
            const uint8_t b0 = rp[m+0], b1 = rp[m+1], b2 = rp[m+2], b3 = rp[m+3];
            const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
            s0 += l0[0 + (b0 & 0x0Fu)] + l0[16 + (b0 >> 4)];
            s1 += l0[32 + (b1 & 0x0Fu)] + l0[48 + (b1 >> 4)];
            s2 += l0[64 + (b2 & 0x0Fu)] + l0[80 + (b2 >> 4)];
            s3 += l0[96 + (b3 & 0x0Fu)] + l0[112 + (b3 >> 4)];
        }
        for (; m < n_bytes; ++m) {
            const uint8_t b = rp[m];
            const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
            s0 += l0[b & 0x0Fu] + l0[16 + (b >> 4)];
        }
    } else {
        const int blk = doc_id >> 5, lane = doc_id & 31;
        const uint8_t* bp = packed_blocks + static_cast<size_t>(blk) * static_cast<size_t>(n_bytes) * 32 + lane;
        int m = 0;
        for (; m + 4 <= n_bytes; m += 4) {
            const uint8_t b0 = bp[static_cast<size_t>(m+0) * 32], b1 = bp[static_cast<size_t>(m+1) * 32];
            const uint8_t b2 = bp[static_cast<size_t>(m+2) * 32], b3 = bp[static_cast<size_t>(m+3) * 32];
            const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
            s0 += l0[0 + (b0 & 0x0Fu)] + l0[16 + (b0 >> 4)];
            s1 += l0[32 + (b1 & 0x0Fu)] + l0[48 + (b1 >> 4)];
            s2 += l0[64 + (b2 & 0x0Fu)] + l0[80 + (b2 >> 4)];
            s3 += l0[96 + (b3 & 0x0Fu)] + l0[112 + (b3 >> 4)];
        }
        for (; m < n_bytes; ++m) {
            const uint8_t b = bp[static_cast<size_t>(m) * 32];
            const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
            s0 += l0[b & 0x0Fu] + l0[16 + (b >> 4)];
        }
    }
    const float sum = (s0 + s1) + (s2 + s3);
    if (sb_u16 != nullptr) {
        return q_const + fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 1])
             + sum * fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 0]);
    }
    return q_const + sum;
}

static inline float pq4d_exact_row_score_f32(
    const uint8_t* __restrict__ row_codes, int doc_id, int n_bytes,
    const float* __restrict__ f32_lut_q, float q_const, const uint16_t* __restrict__ sb_u16
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int m = 0;
    for (; m + 4 <= n_bytes; m += 4) {
        const uint8_t b0 = row_codes[m+0], b1 = row_codes[m+1], b2 = row_codes[m+2], b3 = row_codes[m+3];
        const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
        s0 += l0[0 + (b0 & 0x0Fu)] + l0[16 + (b0 >> 4)];
        s1 += l0[32 + (b1 & 0x0Fu)] + l0[48 + (b1 >> 4)];
        s2 += l0[64 + (b2 & 0x0Fu)] + l0[80 + (b2 >> 4)];
        s3 += l0[96 + (b3 & 0x0Fu)] + l0[112 + (b3 >> 4)];
    }
    for (; m < n_bytes; ++m) {
        const uint8_t b = row_codes[m];
        const float* l0 = f32_lut_q + static_cast<size_t>(m) * 32;
        s0 += l0[b & 0x0Fu] + l0[16 + (b >> 4)];
    }
    const float sum = (s0 + s1) + (s2 + s3);
    if (sb_u16 != nullptr) {
        return q_const + fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 1])
             + sum * fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 0]);
    }
    return q_const + sum;
}

#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
static inline void pq4d_finalize_u16buf_to_f32(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    const float32x4_t v_sc = vdupq_n_f32(lut_scale);
    const float32x4_t v_bi = vdupq_n_f32(lut_bias);
    const float32x4_t v_qc = vdupq_n_f32(q_const);
    const float32x4_t v_base = vdupq_n_f32(q_const + lut_bias);
    int j = 0;
    if (sb_u16 != nullptr) {
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            float32x4_t r0 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
            float32x4_t r1 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
            float16x4x2_t sb0 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j)*2));
            float16x4x2_t sb1 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j + 4)*2));
            vst1q_f32(out_f32 + j,     vmlaq_f32(vaddq_f32(v_qc, vcvt_f32_f16(sb0.val[1])), r0, vcvt_f32_f16(sb0.val[0])));
            vst1q_f32(out_f32 + j + 4, vmlaq_f32(vaddq_f32(v_qc, vcvt_f32_f16(sb1.val[1])), r1, vcvt_f32_f16(sb1.val[0])));
        }
        for (; j < valid; ++j) {
            float raw = lut_bias + static_cast<float>(sums16[j]) * lut_scale;
            out_f32[j] = q_const + fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+1])
                       + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+0]);
        }
    } else {
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            vst1q_f32(out_f32 + j,     vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc));
            vst1q_f32(out_f32 + j + 4, vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc));
        }
        for (; j < valid; ++j) out_f32[j] = (q_const + lut_bias) + static_cast<float>(sums16[j]) * lut_scale;
    }
}

// Fused u16->f32 finalize returning block max in registers (0 extra loads, 0 DRAM writes!).
static inline float pq4d_finalize_u16buf_to_f32_max(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    const float32x4_t v_sc = vdupq_n_f32(lut_scale);
    const float32x4_t v_bi = vdupq_n_f32(lut_bias);
    const float32x4_t v_qc = vdupq_n_f32(q_const);
    const float32x4_t v_base = vdupq_n_f32(q_const + lut_bias);
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    int j = 0;
    if (sb_u16 != nullptr) {
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            float32x4_t r0 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
            float32x4_t r1 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
            float16x4x2_t sb0 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j)*2));
            float16x4x2_t sb1 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j + 4)*2));
            float32x4_t s0 = vmlaq_f32(vaddq_f32(v_qc, vcvt_f32_f16(sb0.val[1])), r0, vcvt_f32_f16(sb0.val[0]));
            float32x4_t s1 = vmlaq_f32(vaddq_f32(v_qc, vcvt_f32_f16(sb1.val[1])), r1, vcvt_f32_f16(sb1.val[0]));
            if (out_f32 != nullptr) { vst1q_f32(out_f32 + j, s0); vst1q_f32(out_f32 + j + 4, s1); }
            vmx = vmaxq_f32(vmx, vmaxq_f32(s0, s1));
        }
        float mx = (j > 0) ? vmaxvq_f32(vmx) : -1e30f;
        for (; j < valid; ++j) {
            float raw = lut_bias + static_cast<float>(sums16[j]) * lut_scale;
            float s = q_const + fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+1])
                    + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+0]);
            if (out_f32 != nullptr) out_f32[j] = s;
            if (s > mx) mx = s;
        }
        return mx;
    }
    for (; j + 8 <= valid; j += 8) {
        uint16x8_t a = vld1q_u16(sums16 + j);
        float32x4_t s0 = vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
        float32x4_t s1 = vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
        if (out_f32 != nullptr) { vst1q_f32(out_f32 + j, s0); vst1q_f32(out_f32 + j + 4, s1); }
        vmx = vmaxq_f32(vmx, vmaxq_f32(s0, s1));
    }
    float mx = (j > 0) ? vmaxvq_f32(vmx) : -1e30f;
    for (; j < valid; ++j) {
        float s = (q_const + lut_bias) + static_cast<float>(sums16[j]) * lut_scale;
        if (out_f32 != nullptr) out_f32[j] = s;
        if (s > mx) mx = s;
    }
    return mx;
}

static FS_NOINLINE void pq4d_push_f32_to_heap(const float* __restrict__ sc, int valid, int d_base, FlatTopK& heap) {
    for (int j = 0; j < valid; ++j) {
        if (heap.size < heap.cap || sc[j] > heap.thresh) heap.push(sc[j], d_base + j);
    }
}

static inline void pq4d_push_u16buf_topk(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, FlatTopK& heap
) {
    if (sb_u16 == nullptr && valid == 32 && heap.size == heap.cap) {
        uint16x8_t m01 = vmaxq_u16(vld1q_u16(sums16+0), vld1q_u16(sums16+8));
        uint16x8_t m23 = vmaxq_u16(vld1q_u16(sums16+16), vld1q_u16(sums16+24));
        const uint16_t mx = vmaxvq_u16(vmaxq_u16(m01, m23));
        if ((q_const + lut_bias) + static_cast<float>(mx) * lut_scale <= heap.thresh) return;
    }
    alignas(16) float sc[32];
    const float bmax = pq4d_finalize_u16buf_to_f32_max(sums16, valid, lut_scale, lut_bias, q_const, sb_u16, d_base, sc);
    if (heap.size < heap.cap || bmax > heap.thresh) {
        pq4d_push_f32_to_heap(sc, valid, d_base, heap);
    }
}
#endif

template <bool LUT7>
static FS_NOINLINE void pq4d_accum_block32_1q_u32(
    const uint8_t* __restrict__ blk, const uint8_t* __restrict__ lut_q, int n_bytes, uint32_t* __restrict__ out32
) {
#if FS_ARM64 && FS_ENABLE_DOTPROD
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    uint32x4_t u0=vdupq_n_u32(0), u1=vdupq_n_u32(0), u2=vdupq_n_u32(0), u3=vdupq_n_u32(0);
    uint32x4_t u4=vdupq_n_u32(0), u5=vdupq_n_u32(0), u6=vdupq_n_u32(0), u7=vdupq_n_u32(0);
    const int step_m = LUT7 ? 256 : 128;
    for (int m0 = 0; m0 < n_bytes; m0 += step_m) {
        const int m1 = std::min(n_bytes, m0 + step_m);
        uint16x8_t a0=vdupq_n_u16(0), a1=vdupq_n_u16(0), a2=vdupq_n_u16(0), a3=vdupq_n_u16(0);
        for (int m = m0; m < m1; ++m) {
            const size_t off = static_cast<size_t>(m) * 32;
            uint8x16_t c0 = vld1q_u8(blk + off), c1 = vld1q_u8(blk + off + 16);
            uint8x16_t ll = vld1q_u8(lut_q + off), lh = vld1q_u8(lut_q + off + 16);
            uint8x16_t v0l=vqtbl1q_u8(ll, vandq_u8(c0, mask0f)), v0h=vqtbl1q_u8(lh, vshrq_n_u8(c0, 4));
            uint8x16_t v1l=vqtbl1q_u8(ll, vandq_u8(c1, mask0f)), v1h=vqtbl1q_u8(lh, vshrq_n_u8(c1, 4));
            if constexpr (LUT7) {
                uint8x16_t s0=vaddq_u8(v0l,v0h), s1=vaddq_u8(v1l,v1h);
                a0=vaddw_u8(a0,vget_low_u8(s0)); a1=vaddw_high_u8(a1,s0);
                a2=vaddw_u8(a2,vget_low_u8(s1)); a3=vaddw_high_u8(a3,s1);
            } else {
                a0=vaddw_u8(a0,vget_low_u8(v0l)); a1=vaddw_high_u8(a1,v0l); a0=vaddw_u8(a0,vget_low_u8(v0h)); a1=vaddw_high_u8(a1,v0h);
                a2=vaddw_u8(a2,vget_low_u8(v1l)); a3=vaddw_high_u8(a3,v1l); a2=vaddw_u8(a2,vget_low_u8(v1h)); a3=vaddw_high_u8(a3,v1h);
            }
        }
        u0=vaddw_u16(u0,vget_low_u16(a0)); u1=vaddw_high_u16(u1,a0);
        u2=vaddw_u16(u2,vget_low_u16(a1)); u3=vaddw_high_u16(u3,a1);
        u4=vaddw_u16(u4,vget_low_u16(a2)); u5=vaddw_high_u16(u5,a2);
        u6=vaddw_u16(u6,vget_low_u16(a3)); u7=vaddw_high_u16(u7,a3);
    }
    vst1q_u32(out32+0,u0); vst1q_u32(out32+4,u1); vst1q_u32(out32+8,u2); vst1q_u32(out32+12,u3);
    vst1q_u32(out32+16,u4); vst1q_u32(out32+20,u5); vst1q_u32(out32+24,u6); vst1q_u32(out32+28,u7);
#elif FS_X86_64 && (FS_ENABLE_AVX2 || FS_ENABLE_AVX512)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    std::memset(out32, 0, 32 * sizeof(uint32_t));
    const int step_m = LUT7 ? 256 : 128;
    for (int m0 = 0; m0 < n_bytes; m0 += step_m) {
        const int m1 = std::min(n_bytes, m0 + step_m);
        __m256i a_lo = zero, a_hi = zero;
        for (int m = m0; m < m1; ++m) {
            const size_t off = static_cast<size_t>(m) * 32;
            __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + off));
            __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_q + off)));
            __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_q + off + 16)));
            __m256i vl = _mm256_shuffle_epi8(ll, _mm256_and_si256(c, mask0f));
            __m256i vh = _mm256_shuffle_epi8(lh, _mm256_and_si256(_mm256_srli_epi16(c, 4), mask0f));
            if constexpr (LUT7) {
                __m256i s = _mm256_add_epi8(vl, vh);
                a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(s, zero));
                a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(s, zero));
            } else {
                a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(vl, zero));
                a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(vl, zero));
                a_lo = _mm256_add_epi16(a_lo, _mm256_unpacklo_epi8(vh, zero));
                a_hi = _mm256_add_epi16(a_hi, _mm256_unpackhi_epi8(vh, zero));
            }
        }
        uint16_t tlo[16], thi[16];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tlo), a_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(thi), a_hi);
        for (int j = 0; j < 8; ++j) {
            out32[0+j] += tlo[j]; out32[8+j] += thi[j]; out32[16+j] += tlo[8+j]; out32[24+j] += thi[8+j];
        }
    }
#else
    std::memset(out32, 0, 32 * sizeof(uint32_t));
    for (int m = 0; m < n_bytes; ++m) {
        const uint8_t* bp = blk + static_cast<size_t>(m) * 32;
        const uint8_t* l0 = lut_q + static_cast<size_t>(m) * 32;
        const uint8_t* l1 = l0 + 16;
        for (int j = 0; j < 32; ++j) {
            uint8_t b = bp[j];
            out32[j] += static_cast<uint32_t>(l0[b & 0x0Fu]) + static_cast<uint32_t>(l1[b >> 4]);
        }
    }
#endif
}

static inline void pq4d_finalize_u32_to_f32(
    const uint32_t* __restrict__ sums, int count, float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    if (sb_u16 != nullptr) {
        for (int j = 0; j < count; ++j) {
            float raw = lut_bias + static_cast<float>(sums[j]) * lut_scale;
            out_f32[j] = q_const + fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+1])
                       + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+0]);
        }
    } else {
        const float base = q_const + lut_bias;
        for (int j = 0; j < count; ++j) out_f32[j] = base + static_cast<float>(sums[j]) * lut_scale;
    }
}

template <int LUT_BITS>
static void pq4d_c16_scores_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int max_threads, float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    constexpr int QMAX = (LUT_BITS == 6) ? 63 : ((LUT_BITS == 7) ? 127 : 255);
    constexpr bool LUT7_OR_6 = (LUT_BITS <= 7);
    const int G = D / 4, n_bytes = D / 8, n_blocks = (N + 31) / 32;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_worker_threads(max_threads);

    std::vector<uint8_t> luts(static_cast<size_t>(Q) * lut_stride);
    std::vector<float> l_sc(static_cast<size_t>(Q)), l_bi(static_cast<size_t>(Q));
    build_pq4d_luts_u8(q_c_rot, codebook_f32, Q, D, scale_bias_u16 != nullptr ? 1 : 0, QMAX, workers, luts.data(), l_sc.data(), l_bi.data(), nullptr);

    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : std::min(workers, std::max(1, n_blocks / 16));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int b0 = (tid * n_blocks) / n_tasks, b1 = ((tid + 1) * n_blocks) / n_tasks;
#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
        if (fast_u16) {
            alignas(16) uint16_t sums4[4 * 32];
            alignas(16) uint16_t sums64[64];
            constexpr int BLK_SLAB = 16;
            for (int bs = b0; bs < b1; bs += BLK_SLAB) {
                const int be = std::min(b1, bs + BLK_SLAB);
                int qi = 0;
                for (; qi + 4 <= Q; qi += 4) {
                    const uint8_t* l0 = luts.data() + static_cast<size_t>(qi+0)*lut_stride;
                    const uint8_t* l1 = luts.data() + static_cast<size_t>(qi+1)*lut_stride;
                    const uint8_t* l2 = luts.data() + static_cast<size_t>(qi+2)*lut_stride;
                    const uint8_t* l3 = luts.data() + static_cast<size_t>(qi+3)*lut_stride;
                    for (int blk = bs; blk < be; ++blk) {
                        if constexpr (LUT_BITS == 6) pq4d_blk32_4q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                        else pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                        const int d0 = blk * 32, valid = std::min(32, N - d0);
                        for (int q = 0; q < 4; ++q) {
                            pq4d_finalize_u16buf_to_f32(sums4 + q*32, valid, l_sc[qi+q], l_bi[qi+q], q_const[qi+q], scale_bias_u16, d0, out_scores + static_cast<size_t>(qi+q)*N + d0);
                        }
                    }
                }
                for (; qi < Q; ++qi) {
                    const uint8_t* lq = luts.data() + static_cast<size_t>(qi)*lut_stride;
                    float* out_q = out_scores + static_cast<size_t>(qi)*N;
                    int blk = bs;
                    for (; blk + 2 <= be; blk += 2) {
                        if constexpr (LUT_BITS == 6) pq4d_blk64_1q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, packed_blocks + static_cast<size_t>(blk+1)*blk_stride, lq, n_bytes, sums64);
                        else pq4d_blk64_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, packed_blocks + static_cast<size_t>(blk+1)*blk_stride, lq, n_bytes, sums64);
                        const int d0 = blk*32, d1 = (blk+1)*32;
                        pq4d_finalize_u16buf_to_f32(sums64, 32, l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, out_q + d0);
                        pq4d_finalize_u16buf_to_f32(sums64 + 32, std::min(32, N - d1), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d1, out_q + d1);
                    }
                    for (; blk < be; ++blk) {
                        pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lq, n_bytes, sums64);
                        const int d0 = blk*32;
                        pq4d_finalize_u16buf_to_f32(sums64, std::min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, out_q + d0);
                    }
                }
            }
            return;
        }
#endif
        uint32_t sums[32];
        for (int qi = 0; qi < Q; ++qi) {
            const uint8_t* lq = luts.data() + static_cast<size_t>(qi)*lut_stride;
            float* out_q = out_scores + static_cast<size_t>(qi)*N;
            for (int blk = b0; blk < b1; ++blk) {
                const int d0 = blk*32;
                pq4d_accum_block32_1q_u32<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lq, n_bytes, sums);
                pq4d_finalize_u32_to_f32(sums, std::min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, out_q + d0);
            }
        }
    });
}

template <int LUT_BITS>
static void pq4d_c16_topk_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int top_k, int polish_extra, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (N <= 0) {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
        return;
    }
    constexpr int QMAX = (LUT_BITS == 6) ? 63 : ((LUT_BITS == 7) ? 127 : 255);
    constexpr bool LUT7_OR_6 = (LUT_BITS <= 7);
    const int eff_k = std::min(top_k, N);
    const int eff_over = (polish_extra > 0) ? std::min(N, eff_k + polish_extra) : eff_k;
    const int G = D / 4, n_bytes = D / 8, n_blocks = (N + 31) / 32;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_worker_threads(max_threads);

    std::vector<uint8_t> luts(static_cast<size_t>(Q) * lut_stride);
    std::vector<float> f32_luts;
    if (polish_extra > 0) f32_luts.resize(static_cast<size_t>(Q) * lut_stride);
    std::vector<float> l_sc(static_cast<size_t>(Q)), l_bi(static_cast<size_t>(Q));
    build_pq4d_luts_u8(
        q_c_rot, codebook_f32, Q, D, scale_bias_u16 != nullptr ? 1 : 0, QMAX, workers,
        luts.data(), l_sc.data(), l_bi.data(), polish_extra > 0 ? f32_luts.data() : nullptr
    );

    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);

    // For batched queries (Q >= 16), parallelize directly over 4-query groups:
    // ONE barrier, ZERO cross-thread heap merge, 100% parallel FP32 polish!
    const int n_q_groups = (Q + 3) / 4;
    if (workers > 1 && Q >= 16 && work >= (2ULL << 20)) {
        const int n_q_tasks = std::min(workers, n_q_groups);
        parallel_for_chunks(n_q_tasks, [&](int tid) {
            const int g0 = (tid * n_q_groups) / n_q_tasks;
            const int g1 = ((tid + 1) * n_q_groups) / n_q_tasks;
            const int q_start = g0 * 4;
            const int q_end = std::min(Q, g1 * 4);
            const int q_cnt = q_end - q_start;
            if (q_cnt <= 0) return;

            std::vector<ScoreId> local_buf(static_cast<size_t>(q_cnt) * eff_over);
            std::vector<FlatTopK> heaps(static_cast<size_t>(q_cnt));
            for (int lq = 0; lq < q_cnt; ++lq) heaps[lq].init(local_buf.data() + static_cast<size_t>(lq) * eff_over, eff_over);

#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
            const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
            if (fast_u16) {
                alignas(16) uint16_t sums4[4 * 32];
                alignas(16) uint16_t sums64[64];
                constexpr int BLK_SLAB = 16;
                for (int bs = 0; bs < n_blocks; bs += BLK_SLAB) {
                    const int be = std::min(n_blocks, bs + BLK_SLAB);
                    int lq = 0;
                    for (; lq + 4 <= q_cnt; lq += 4) {
                        const int qi = q_start + lq;
                        FlatTopK& h0 = heaps[lq+0]; FlatTopK& h1 = heaps[lq+1];
                        FlatTopK& h2 = heaps[lq+2]; FlatTopK& h3 = heaps[lq+3];
                        const uint8_t* l0 = luts.data() + static_cast<size_t>(qi+0)*lut_stride;
                        const uint8_t* l1 = luts.data() + static_cast<size_t>(qi+1)*lut_stride;
                        const uint8_t* l2 = luts.data() + static_cast<size_t>(qi+2)*lut_stride;
                        const uint8_t* l3 = luts.data() + static_cast<size_t>(qi+3)*lut_stride;
                        for (int blk = bs; blk < be; ++blk) {
                            if constexpr (LUT_BITS == 6) pq4d_blk32_4q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                            else pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                            const int d0 = blk * 32, valid = std::min(32, N - d0);
                            pq4d_push_u16buf_topk(sums4 + 0,  valid, l_sc[qi+0], l_bi[qi+0], q_const[qi+0], scale_bias_u16, d0, h0);
                            pq4d_push_u16buf_topk(sums4 + 32, valid, l_sc[qi+1], l_bi[qi+1], q_const[qi+1], scale_bias_u16, d0, h1);
                            pq4d_push_u16buf_topk(sums4 + 64, valid, l_sc[qi+2], l_bi[qi+2], q_const[qi+2], scale_bias_u16, d0, h2);
                            pq4d_push_u16buf_topk(sums4 + 96, valid, l_sc[qi+3], l_bi[qi+3], q_const[qi+3], scale_bias_u16, d0, h3);
                        }
                    }
                    for (; lq < q_cnt; ++lq) {
                        const int qi = q_start + lq;
                        FlatTopK& h = heaps[lq];
                        const uint8_t* lptr = luts.data() + static_cast<size_t>(qi)*lut_stride;
                        int blk = bs;
                        for (; blk + 2 <= be; blk += 2) {
                            if constexpr (LUT_BITS == 6) pq4d_blk64_1q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, packed_blocks + static_cast<size_t>(blk+1)*blk_stride, lptr, n_bytes, sums64);
                            else pq4d_blk64_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, packed_blocks + static_cast<size_t>(blk+1)*blk_stride, lptr, n_bytes, sums64);
                            const int d0 = blk*32, d1 = (blk+1)*32;
                            pq4d_push_u16buf_topk(sums64, 32, l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                            pq4d_push_u16buf_topk(sums64 + 32, std::min(32, N - d1), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d1, h);
                        }
                        for (; blk < be; ++blk) {
                            pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lptr, n_bytes, sums64);
                            const int d0 = blk*32;
                            pq4d_push_u16buf_topk(sums64, std::min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                        }
                    }
                }
            } else
#endif
            {
                uint32_t sums[32];
                float sc_buf[32];
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const int qi = q_start + lq;
                    FlatTopK& h = heaps[lq];
                    const uint8_t* lptr = luts.data() + static_cast<size_t>(qi)*lut_stride;
                    for (int blk = 0; blk < n_blocks; ++blk) {
                        const int d0 = blk*32, valid = std::min(32, N - d0);
                        pq4d_accum_block32_1q_u32<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lptr, n_bytes, sums);
                        pq4d_finalize_u32_to_f32(sums, valid, l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, sc_buf);
                        for (int j = 0; j < valid; ++j) if (h.size < h.cap || sc_buf[j] > h.thresh) h.push(sc_buf[j], d0 + j);
                    }
                }
            }

            for (int lq = 0; lq < q_cnt; ++lq) {
                const int qi = q_start + lq;
                ScoreId* buf = local_buf.data() + static_cast<size_t>(lq) * eff_over;
                const int sz = heaps[lq].size;
                if (polish_extra > 0) {
                    const float* f32_lq = f32_luts.data() + static_cast<size_t>(qi) * lut_stride;
                    const float qc = q_const[qi];
                    for (int i = 0; i < sz; ++i) buf[i].score = pq4d_exact_doc_score_f32(packed_blocks, raw_codes_u8, buf[i].id, n_bytes, f32_lq, qc, scale_bias_u16);
                }
                topk_finalize_buf(buf, sz, eff_k, top_k,
                                  out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
            }
        });
        return;
    }

    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : std::min(workers, std::max(1, n_blocks / 16));

    std::vector<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_over);
    std::vector<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int b0 = (tid * n_blocks) / n_tasks, b1 = ((tid + 1) * n_blocks) / n_tasks;
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid * Q) * eff_over;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid * Q);

#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
        if (fast_u16) {
            std::vector<FlatTopK> heaps(static_cast<size_t>(Q));
            for (int qi = 0; qi < Q; ++qi) heaps[qi].init(tbuf + static_cast<size_t>(qi)*eff_over, eff_over);
            alignas(16) uint16_t sums4[4 * 32];
            alignas(16) uint16_t sums64[64];
            constexpr int BLK_SLAB = 16;
            for (int bs = b0; bs < b1; bs += BLK_SLAB) {
                const int be = std::min(b1, bs + BLK_SLAB);
                int qi = 0;
                for (; qi + 4 <= Q; qi += 4) {
                    FlatTopK& h0 = heaps[qi+0]; FlatTopK& h1 = heaps[qi+1];
                    FlatTopK& h2 = heaps[qi+2]; FlatTopK& h3 = heaps[qi+3];
                    const uint8_t* l0 = luts.data() + static_cast<size_t>(qi+0)*lut_stride;
                    const uint8_t* l1 = luts.data() + static_cast<size_t>(qi+1)*lut_stride;
                    const uint8_t* l2 = luts.data() + static_cast<size_t>(qi+2)*lut_stride;
                    const uint8_t* l3 = luts.data() + static_cast<size_t>(qi+3)*lut_stride;
                    for (int blk = bs; blk < be; ++blk) {
                        if constexpr (LUT_BITS == 6) pq4d_blk32_4q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                        else pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                        const int d0 = blk * 32, valid = std::min(32, N - d0);
                        pq4d_push_u16buf_topk(sums4 + 0,  valid, l_sc[qi+0], l_bi[qi+0], q_const[qi+0], scale_bias_u16, d0, h0);
                        pq4d_push_u16buf_topk(sums4 + 32, valid, l_sc[qi+1], l_bi[qi+1], q_const[qi+1], scale_bias_u16, d0, h1);
                        pq4d_push_u16buf_topk(sums4 + 64, valid, l_sc[qi+2], l_bi[qi+2], q_const[qi+2], scale_bias_u16, d0, h2);
                        pq4d_push_u16buf_topk(sums4 + 96, valid, l_sc[qi+3], l_bi[qi+3], q_const[qi+3], scale_bias_u16, d0, h3);
                    }
                }
                for (; qi < Q; ++qi) {
                    FlatTopK& h = heaps[qi];
                    const uint8_t* lq = luts.data() + static_cast<size_t>(qi)*lut_stride;
                    int blk = bs;
                    for (; blk + 2 <= be; blk += 2) {
                        if constexpr (LUT_BITS == 6) pq4d_blk64_1q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, packed_blocks + static_cast<size_t>(blk+1)*blk_stride, lq, n_bytes, sums64);
                        else pq4d_blk64_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, packed_blocks + static_cast<size_t>(blk+1)*blk_stride, lq, n_bytes, sums64);
                        const int d0 = blk*32, d1 = (blk+1)*32;
                        pq4d_push_u16buf_topk(sums64, 32, l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                        pq4d_push_u16buf_topk(sums64 + 32, std::min(32, N - d1), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d1, h);
                    }
                    for (; blk < be; ++blk) {
                        pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lq, n_bytes, sums64);
                        const int d0 = blk*32;
                        pq4d_push_u16buf_topk(sums64, std::min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                    }
                }
            }
            for (int qi = 0; qi < Q; ++qi) tsz[qi] = heaps[qi].size;
            return;
        }
#endif
        uint32_t sums[32];
        float sc_buf[32];
        for (int qi = 0; qi < Q; ++qi) {
            FlatTopK h; h.init(tbuf + static_cast<size_t>(qi)*eff_over, eff_over);
            const uint8_t* lq = luts.data() + static_cast<size_t>(qi)*lut_stride;
            for (int blk = b0; blk < b1; ++blk) {
                const int d0 = blk*32, valid = std::min(32, N - d0);
                pq4d_accum_block32_1q_u32<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lq, n_bytes, sums);
                pq4d_finalize_u32_to_f32(sums, valid, l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, sc_buf);
                for (int j = 0; j < valid; ++j) if (h.size < h.cap || sc_buf[j] > h.thresh) h.push(sc_buf[j], d0 + j);
            }
            tsz[qi] = h.size;
        }
    });

    auto finalize_q = [&](int qi) {
        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks * eff_over));
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid * Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid * Q + qi) * eff_over;
            merged.insert(merged.end(), src, src + sz);
        }
        if (polish_extra > 0) {
            const int take = std::min(eff_over, static_cast<int>(merged.size()));
            if (static_cast<int>(merged.size()) > take) {
                std::nth_element(merged.begin(), merged.begin() + take, merged.end(), [](const ScoreId& a, const ScoreId& b) {
                    return is_better_hit(a.score, a.id, b.score, b.id);
                });
                merged.resize(static_cast<size_t>(take));
            }
            const float* f32_lq = f32_luts.data() + static_cast<size_t>(qi) * lut_stride;
            const float qc = q_const[qi];
            for (auto& hit : merged) hit.score = pq4d_exact_doc_score_f32(packed_blocks, raw_codes_u8, hit.id, n_bytes, f32_lq, qc, scale_bias_u16);
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    };

    // Only launch a polish barrier if Q >= 64 (avoids double-barrier tax at Q=1..32!)
    if (workers > 1 && Q >= 64 && polish_extra > 0) {
        const int nt = std::min(workers, Q);
        parallel_for_chunks(nt, [&](int tid) {
            const int q0 = (tid * Q) / nt, q1 = ((tid + 1) * Q) / nt;
            for (int qi = q0; qi < q1; ++qi) finalize_q(qi);
        });
    } else {
        for (int qi = 0; qi < Q; ++qi) finalize_q(qi);
    }
}

// ============================================================================
// PHASE 1B: Zero-Materialization Fused MaxSim for pq4d_c16 (0 MB temp matrix!)
// ============================================================================

template <int LUT_BITS>
static void pq4d_c16_maxsim_scores_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int polish_top_r, int max_threads,
    float* __restrict__ out_doc_scores
) {
    if (N_docs <= 0) return;
    if (Q_toks <= 0) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = (doc_offsets[d+1] > doc_offsets[d]) ? 0.0f : -1e30f;
        return;
    }
    const int N_toks = doc_offsets[N_docs];
    if (N_toks <= 0) { for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f; return; }

    constexpr int QMAX = (LUT_BITS == 6) ? 63 : ((LUT_BITS == 7) ? 127 : 255);
    constexpr bool LUT7_OR_6 = (LUT_BITS <= 7);
    const int G = D / 4, n_bytes = D / 8;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_worker_threads(max_threads);

    std::vector<uint8_t> luts(static_cast<size_t>(Q_toks) * lut_stride);
    std::vector<float> f32_luts;
    if (polish_top_r > 0) f32_luts.resize(static_cast<size_t>(Q_toks) * lut_stride);
    std::vector<float> l_sc(static_cast<size_t>(Q_toks)), l_bi(static_cast<size_t>(Q_toks));
    build_pq4d_luts_u8(
        q_c_rot, codebook_f32, Q_toks, D, scale_bias_u16 != nullptr ? 1 : 0, QMAX, workers,
        luts.data(), l_sc.data(), l_bi.data(), polish_top_r > 0 ? f32_luts.data() : nullptr
    );

    const uint64_t work = static_cast<uint64_t>(Q_toks) * static_cast<uint64_t>(N_toks) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : std::min(workers, std::max(1, N_docs / 32));

    std::vector<int> doc_splits(static_cast<size_t>(n_tasks + 1), 0);
    doc_splits[n_tasks] = N_docs;
    for (int t = 1; t < n_tasks; ++t) {
        const int target_w = static_cast<int>((static_cast<int64_t>(t) * N_toks) / n_tasks);
        const int32_t* it = std::lower_bound(doc_offsets, doc_offsets + N_docs + 1, target_w);
        doc_splits[t] = std::max(doc_splits[t - 1], std::min(static_cast<int>(it - doc_offsets), N_docs));
    }

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int doc0 = doc_splits[tid], doc1 = doc_splits[tid + 1];
        if (doc0 >= doc1) return;

        constexpr int Q_STRIP = 64;
        std::vector<float> cur_max(static_cast<size_t>(Q_toks), -1e30f);
        alignas(16) float strip_sc[Q_STRIP * 32];

        auto score_4q_block = [&](const uint8_t* blk_ptr, int blk_t0, int blk_valid, int qt, float* dst4x32) {
#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
            const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
            if (fast_u16) {
                alignas(16) uint16_t sums4[4 * 32];
                if constexpr (LUT_BITS == 6) {
                    pq4d_blk32_4q_lut6_2u_kernel(
                        blk_ptr,
                        luts.data() + static_cast<size_t>(qt+0)*lut_stride, luts.data() + static_cast<size_t>(qt+1)*lut_stride,
                        luts.data() + static_cast<size_t>(qt+2)*lut_stride, luts.data() + static_cast<size_t>(qt+3)*lut_stride,
                        n_bytes, sums4
                    );
                } else {
                    pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(
                        blk_ptr,
                        luts.data() + static_cast<size_t>(qt+0)*lut_stride, luts.data() + static_cast<size_t>(qt+1)*lut_stride,
                        luts.data() + static_cast<size_t>(qt+2)*lut_stride, luts.data() + static_cast<size_t>(qt+3)*lut_stride,
                        n_bytes, sums4
                    );
                }
                for (int q = 0; q < 4; ++q) {
                    pq4d_finalize_u16buf_to_f32(sums4 + q*32, blk_valid, l_sc[qt+q], l_bi[qt+q], q_const[qt+q], scale_bias_u16, blk_t0, dst4x32 + q*32);
                }
                return;
            }
#endif
            uint32_t sums[32];
            for (int q = 0; q < 4; ++q) {
                pq4d_accum_block32_1q_u32<LUT7_OR_6>(blk_ptr, luts.data() + static_cast<size_t>(qt+q)*lut_stride, n_bytes, sums);
                pq4d_finalize_u32_to_f32(sums, blk_valid, l_sc[qt+q], l_bi[qt+q], q_const[qt+q], scale_bias_u16, blk_t0, dst4x32 + q*32);
            }
        };

        auto score_1q_block = [&](const uint8_t* blk_ptr, int blk_t0, int blk_valid, int qt, float* dst32) {
            uint32_t sums[32];
            pq4d_accum_block32_1q_u32<LUT7_OR_6>(blk_ptr, luts.data() + static_cast<size_t>(qt)*lut_stride, n_bytes, sums);
            pq4d_finalize_u32_to_f32(sums, blk_valid, l_sc[qt], l_bi[qt], q_const[qt], scale_bias_u16, blk_t0, dst32);
        };

        int cur_doc = doc0;
        while (cur_doc < doc1 && doc_offsets[cur_doc + 1] == doc_offsets[cur_doc]) out_doc_scores[cur_doc++] = -1e30f;
        if (cur_doc >= doc1) return;

        const int blk_start = doc_offsets[cur_doc] / 32;
        const int blk_end = (doc_offsets[doc1] + 31) / 32;

        for (int blk = blk_start; blk < blk_end && cur_doc < doc1; ++blk) {
            const int blk_t0 = blk * 32;
            const int blk_valid = std::min(32, N_toks - blk_t0);
            const uint8_t* blk_ptr = packed_blocks + static_cast<size_t>(blk) * blk_stride;

            const int doc_t0 = doc_offsets[cur_doc], doc_t1 = doc_offsets[cur_doc + 1];
            if (blk_t0 >= doc_t0 && blk_t0 + blk_valid <= doc_t1) {
                int qt = 0;
                for (; qt + 4 <= Q_toks; qt += 4) {
#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
                    const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
                    if (fast_u16) {
                        alignas(16) uint16_t sums4[4 * 32];
                        if constexpr (LUT_BITS == 6) {
                            pq4d_blk32_4q_lut6_2u_kernel(
                                blk_ptr,
                                luts.data() + static_cast<size_t>(qt+0)*lut_stride, luts.data() + static_cast<size_t>(qt+1)*lut_stride,
                                luts.data() + static_cast<size_t>(qt+2)*lut_stride, luts.data() + static_cast<size_t>(qt+3)*lut_stride,
                                n_bytes, sums4
                            );
                        } else {
                            pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(
                                blk_ptr,
                                luts.data() + static_cast<size_t>(qt+0)*lut_stride, luts.data() + static_cast<size_t>(qt+1)*lut_stride,
                                luts.data() + static_cast<size_t>(qt+2)*lut_stride, luts.data() + static_cast<size_t>(qt+3)*lut_stride,
                                n_bytes, sums4
                            );
                        }
                        for (int q = 0; q < 4; ++q) {
                            float bm = pq4d_finalize_u16buf_to_f32_max(sums4 + q*32, blk_valid, l_sc[qt+q], l_bi[qt+q], q_const[qt+q], scale_bias_u16, blk_t0, nullptr);
                            if (bm > cur_max[qt + q]) cur_max[qt + q] = bm;
                        }
                        continue;
                    }
#endif
                    score_4q_block(blk_ptr, blk_t0, blk_valid, qt, strip_sc);
                    for (int q = 0; q < 4; ++q) {
                        const float* row = strip_sc + q * 32;
                        float mx = cur_max[qt + q];
                        for (int j = 0; j < blk_valid; ++j) if (row[j] > mx) mx = row[j];
                        cur_max[qt + q] = mx;
                    }
                }
                for (; qt < Q_toks; ++qt) {
                    score_1q_block(blk_ptr, blk_t0, blk_valid, qt, strip_sc);
                    float mx = cur_max[qt];
                    for (int j = 0; j < blk_valid; ++j) if (strip_sc[j] > mx) mx = strip_sc[j];
                    cur_max[qt] = mx;
                }
                if (blk_t0 + blk_valid == doc_t1) {
                    float total = 0.0f;
                    for (int q = 0; q < Q_toks; ++q) { total += cur_max[q]; cur_max[q] = -1e30f; }
                    out_doc_scores[cur_doc++] = total;
                    while (cur_doc < doc1 && doc_offsets[cur_doc + 1] == doc_offsets[cur_doc]) out_doc_scores[cur_doc++] = -1e30f;
                }
                continue;
            }

            struct DocSpan { int doc; int l0; int l1; bool finishes; };
            DocSpan spans[32];
            int n_spans = 0, tmp_doc = cur_doc;
            int lane = std::max(0, doc_offsets[tmp_doc] - blk_t0);
            while (tmp_doc < doc1 && lane < blk_valid) {
                const int dt0 = doc_offsets[tmp_doc], dt1 = doc_offsets[tmp_doc + 1];
                if (dt1 <= dt0) { out_doc_scores[tmp_doc++] = -1e30f; continue; }
                const int s0 = std::max(lane, dt0 - blk_t0), s1 = std::min(blk_valid, dt1 - blk_t0);
                if (s1 > s0) {
                    spans[n_spans++] = DocSpan{tmp_doc, s0, s1, (blk_t0 + s1) == dt1};
                    lane = s1;
                    if ((blk_t0 + s1) == dt1) ++tmp_doc; else break;
                } else {
                    ++tmp_doc;
                }
            }
            float span_totals[32];
            for (int si = 0; si < n_spans; ++si) span_totals[si] = 0.0f;

            for (int qs0 = 0; qs0 < Q_toks; qs0 += Q_STRIP) {
                const int qs1 = std::min(Q_toks, qs0 + Q_STRIP);
                int qt = qs0;
                for (; qt + 4 <= qs1; qt += 4) score_4q_block(blk_ptr, blk_t0, blk_valid, qt, strip_sc + (qt - qs0)*32);
                for (; qt < qs1; ++qt) score_1q_block(blk_ptr, blk_t0, blk_valid, qt, strip_sc + (qt - qs0)*32);
                for (int si = 0; si < n_spans; ++si) {
                    const auto& sp = spans[si];
                    const bool is_carry = (si == 0 && doc_offsets[sp.doc] < blk_t0);
                    for (int q = qs0; q < qs1; ++q) {
                        const float* row = strip_sc + (q - qs0) * 32;
                        float mx = is_carry ? cur_max[q] : -1e30f;
                        for (int l = sp.l0; l < sp.l1; ++l) if (row[l] > mx) mx = row[l];
                        if (sp.finishes) { span_totals[si] += mx; if (is_carry) cur_max[q] = -1e30f; }
                        else { cur_max[q] = mx; }
                    }
                }
            }
            for (int si = 0; si < n_spans; ++si) if (spans[si].finishes) out_doc_scores[spans[si].doc] = span_totals[si];
            cur_doc = tmp_doc;
            while (cur_doc < doc1 && doc_offsets[cur_doc + 1] == doc_offsets[cur_doc]) out_doc_scores[cur_doc++] = -1e30f;
        }
        while (cur_doc < doc1) out_doc_scores[cur_doc++] = -1e30f;
    });

    if (polish_top_r > 0) {
        const int r_eff = std::min(N_docs, polish_top_r);
        std::vector<int32_t> cand(static_cast<size_t>(N_docs));
        for (int d = 0; d < N_docs; ++d) cand[d] = d;
        if (r_eff < N_docs) {
            std::nth_element(cand.begin(), cand.begin() + r_eff, cand.end(), [&](int32_t a, int32_t b) {
                return out_doc_scores[a] > out_doc_scores[b];
            });
            cand.resize(static_cast<size_t>(r_eff));
        }
        const int p_tasks = (workers > 1 && r_eff >= 8) ? std::min(workers, r_eff) : 1;
        parallel_for_chunks(p_tasks, [&](int tid) {
            const int c0 = (tid * r_eff) / p_tasks, c1 = ((tid + 1) * r_eff) / p_tasks;
            std::vector<uint8_t> doc_codes_buf;
            for (int ci = c0; ci < c1; ++ci) {
                const int d = cand[ci], j0 = doc_offsets[d], j1 = doc_offsets[d + 1];
                const int n_dt = j1 - j0;
                if (n_dt <= 0) continue;
                const uint8_t* doc_rows = nullptr;
                if (raw_codes_u8 != nullptr) {
                    doc_rows = raw_codes_u8 + static_cast<size_t>(j0) * n_bytes;
                } else {
                    doc_codes_buf.resize(static_cast<size_t>(n_dt) * n_bytes);
                    for (int lt = 0; lt < n_dt; ++lt) {
                        const int j = j0 + lt;
                        const uint8_t* bp = packed_blocks + static_cast<size_t>(j >> 5) * blk_stride + (j & 31);
                        uint8_t* dst = doc_codes_buf.data() + static_cast<size_t>(lt) * n_bytes;
                        for (int m = 0; m < n_bytes; ++m) dst[m] = bp[static_cast<size_t>(m) * 32];
                    }
                    doc_rows = doc_codes_buf.data();
                }
                float total = 0.0f;
                for (int qt = 0; qt < Q_toks; ++qt) {
                    const float* flq = f32_luts.data() + static_cast<size_t>(qt) * lut_stride;
                    const float qc = q_const[qt];
                    float mx = -1e30f;
                    for (int lt = 0; lt < n_dt; ++lt) {
                        float sc = pq4d_exact_row_score_f32(doc_rows + static_cast<size_t>(lt) * n_bytes, j0 + lt, n_bytes, flq, qc, scale_bias_u16);
                        if (sc > mx) mx = sc;
                    }
                    total += mx;
                }
                out_doc_scores[d] = total;
            }
        });
    }
}

// ============================================================================
// PHASE 1C: Zero-Spill FS_NOINLINE gw1b_4bq NEON vcntq_u8 / AVX2 / popcnt64
// ============================================================================

static FS_NOINLINE void gw1b_4bq_hamming4_1d_kernel(
    const uint8_t* __restrict__ qp0, const uint8_t* __restrict__ qp1,
    const uint8_t* __restrict__ qp2, const uint8_t* __restrict__ qp3,
    const uint8_t* __restrict__ db, int n_bytes, uint32_t* __restrict__ out_h4
) {
    uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    int b = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    uint32x4_t a0 = vdupq_n_u32(0), a1 = vdupq_n_u32(0), a2 = vdupq_n_u32(0), a3 = vdupq_n_u32(0);
    for (; b + 32 <= n_bytes; b += 32) {
        uint8x16_t d0 = vld1q_u8(db+b+0), d1 = vld1q_u8(db+b+16);
        auto step = [&](const uint8_t* qp, uint32x4_t& acc) {
            uint8x16_t c0 = vcntq_u8(veorq_u8(d0, vld1q_u8(qp+b+0)));
            uint8x16_t c1 = vcntq_u8(veorq_u8(d1, vld1q_u8(qp+b+16)));
            acc = vpadalq_u16(acc, vpaddlq_u8(vaddq_u8(c0, c1)));
        };
        step(qp0, a0); step(qp1, a1); step(qp2, a2); step(qp3, a3);
    }
    for (; b + 16 <= n_bytes; b += 16) {
        uint8x16_t d0 = vld1q_u8(db + b);
        a0 = vpadalq_u16(a0, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(qp0+b)))));
        a1 = vpadalq_u16(a1, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(qp1+b)))));
        a2 = vpadalq_u16(a2, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(qp2+b)))));
        a3 = vpadalq_u16(a3, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(qp3+b)))));
    }
    h0 = vaddvq_u32(a0); h1 = vaddvq_u32(a1); h2 = vaddvq_u32(a2); h3 = vaddvq_u32(a3);
#elif FS_X86_64 && (FS_ENABLE_AVX2 || FS_ENABLE_AVX512)
    const __m256i lut = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    );
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (; b + 32 <= n_bytes; b += 32) {
        __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + b));
        auto step = [&](const uint8_t* qp, __m256i& acc) {
            __m256i x = _mm256_xor_si256(d, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + b)));
            __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, m0f));
            __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_add_epi8(lo, hi), zero));
        };
        step(qp0, a0); step(qp1, a1); step(qp2, a2); step(qp3, a3);
    }
    auto hsum = [](__m256i v) -> uint32_t {
        uint64_t t[4]; _mm256_storeu_si256(reinterpret_cast<__m256i*>(t), v);
        return static_cast<uint32_t>(t[0] + t[1] + t[2] + t[3]);
    };
    h0 = hsum(a0); h1 = hsum(a1); h2 = hsum(a2); h3 = hsum(a3);
#endif
    for (; b + 8 <= n_bytes; b += 8) {
        uint64_t dv, q0, q1, q2, q3;
        std::memcpy(&dv, db+b, 8); std::memcpy(&q0, qp0+b, 8); std::memcpy(&q1, qp1+b, 8);
        std::memcpy(&q2, qp2+b, 8); std::memcpy(&q3, qp3+b, 8);
        h0 += popcnt64(dv^q0); h1 += popcnt64(dv^q1); h2 += popcnt64(dv^q2); h3 += popcnt64(dv^q3);
    }
    for (; b < n_bytes; ++b) {
        uint64_t dv = db[b];
        h0 += popcnt64(dv^qp0[b]); h1 += popcnt64(dv^qp1[b]); h2 += popcnt64(dv^qp2[b]); h3 += popcnt64(dv^qp3[b]);
    }
    out_h4[0] = h0; out_h4[1] = h1; out_h4[2] = h2; out_h4[3] = h3;
}

// ============================================================================
// PHASE 2: Zero-Spill FS_NOINLINE nf4_vqtbl & binary_nf4 Kernels
// ============================================================================

alignas(16) static constexpr int8_t NF4_LUT_I8[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6,
       6,  18,  31,  44,  58,  75,  96, 127
};

static constexpr float NF4_MIDPOINTS_I8[15] = {
    -111.5f, -85.5f, -66.5f, -51.0f, -37.5f, -24.5f, -12.0f,
       0.0f,
      12.0f,  24.5f,  37.5f,  51.0f,  66.5f,  85.5f, 111.5f
};

static constexpr float NF4_GAUSS_SCALE = 46.47600f;

static FS_NOINLINE void hamming_distance_4q_1d(
    const uint8_t* __restrict__ q0, const uint8_t* __restrict__ q1,
    const uint8_t* __restrict__ q2, const uint8_t* __restrict__ q3,
    const uint8_t* __restrict__ db, int n_bytes, uint16_t* __restrict__ out4
) {
    uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    int b = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    uint32x4_t a0 = vdupq_n_u32(0), a1 = vdupq_n_u32(0), a2 = vdupq_n_u32(0), a3 = vdupq_n_u32(0);
    for (; b + 64 <= n_bytes; b += 64) {
        uint8x16_t v0 = vld1q_u8(db+b+0), v1 = vld1q_u8(db+b+16), v2 = vld1q_u8(db+b+32), v3 = vld1q_u8(db+b+48);
        auto step = [&](const uint8_t* qp, uint32x4_t& acc) {
            uint8x16_t p0 = vcntq_u8(veorq_u8(v0, vld1q_u8(qp+b+0)));
            uint8x16_t p1 = vcntq_u8(veorq_u8(v1, vld1q_u8(qp+b+16)));
            uint8x16_t p2 = vcntq_u8(veorq_u8(v2, vld1q_u8(qp+b+32)));
            uint8x16_t p3 = vcntq_u8(veorq_u8(v3, vld1q_u8(qp+b+48)));
            acc = vpadalq_u16(acc, vpaddlq_u8(vaddq_u8(vaddq_u8(p0, p1), vaddq_u8(p2, p3))));
        };
        step(q0, a0); step(q1, a1); step(q2, a2); step(q3, a3);
    }
    for (; b + 16 <= n_bytes; b += 16) {
        uint8x16_t v0 = vld1q_u8(db + b);
        a0 = vpadalq_u16(a0, vpaddlq_u8(vcntq_u8(veorq_u8(v0, vld1q_u8(q0+b)))));
        a1 = vpadalq_u16(a1, vpaddlq_u8(vcntq_u8(veorq_u8(v0, vld1q_u8(q1+b)))));
        a2 = vpadalq_u16(a2, vpaddlq_u8(vcntq_u8(veorq_u8(v0, vld1q_u8(q2+b)))));
        a3 = vpadalq_u16(a3, vpaddlq_u8(vcntq_u8(veorq_u8(v0, vld1q_u8(q3+b)))));
    }
    d0 = vaddvq_u32(a0); d1 = vaddvq_u32(a1); d2 = vaddvq_u32(a2); d3 = vaddvq_u32(a3);
#endif
    for (; b + 8 <= n_bytes; b += 8) {
        uint64_t dv, w0, w1, w2, w3;
        std::memcpy(&dv, db+b, 8); std::memcpy(&w0, q0+b, 8); std::memcpy(&w1, q1+b, 8);
        std::memcpy(&w2, q2+b, 8); std::memcpy(&w3, q3+b, 8);
        d0 += popcnt64(dv^w0); d1 += popcnt64(dv^w1); d2 += popcnt64(dv^w2); d3 += popcnt64(dv^w3);
    }
    for (; b < n_bytes; ++b) {
        uint64_t dv = db[b];
        d0 += popcnt64(dv^q0[b]); d1 += popcnt64(dv^q1[b]); d2 += popcnt64(dv^q2[b]); d3 += popcnt64(dv^q3[b]);
    }
    out4[0]=static_cast<uint16_t>(d0); out4[1]=static_cast<uint16_t>(d1);
    out4[2]=static_cast<uint16_t>(d2); out4[3]=static_cast<uint16_t>(d3);
}

static void prepare_q_eo_i8(const int8_t* __restrict__ q_i8, int Q, int D, int8_t* __restrict__ q_eo) {
    const int d_vec = (D / 32) * 32;
    for (int qi = 0; qi < Q; ++qi) {
        const int8_t* src = q_i8 + static_cast<size_t>(qi) * D;
        int8_t* dst = q_eo + static_cast<size_t>(qi) * D;
        int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
        for (; k < d_vec; k += 32) {
            int8x16x2_t pair = vld2q_s8(src + k);
            vst1q_s8(dst + k + 0, pair.val[0]);
            vst1q_s8(dst + k + 16, pair.val[1]);
        }
#else
        for (; k < d_vec; k += 32) {
            for (int j = 0; j < 16; ++j) { dst[k + j] = src[k + 2*j]; dst[k + 16 + j] = src[k + 2*j + 1]; }
        }
#endif
        for (; k < D; ++k) dst[k] = src[k];
    }
}

static FS_NOINLINE int32_t dot_nf4_1q_1d(const int8_t* __restrict__ qe, const uint8_t* __restrict__ dn, int D) {
    int k = 0;
    int32_t dot = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    const int8x16_t lut = vld1q_s8(NF4_LUT_I8);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0);
    for (; k + 64 <= D; k += 64) {
        uint8x16_t p0 = vld1q_u8(dn + (k >> 1));
        uint8x16_t p1 = vld1q_u8(dn + (k >> 1) + 16);
        a0 = vdotq_s32(a0, vld1q_s8(qe + k + 0),  vqtbl1q_s8(lut, vandq_u8(p0, m0f)));
        a1 = vdotq_s32(a1, vld1q_s8(qe + k + 16), vqtbl1q_s8(lut, vshrq_n_u8(p0, 4)));
        a2 = vdotq_s32(a2, vld1q_s8(qe + k + 32), vqtbl1q_s8(lut, vandq_u8(p1, m0f)));
        a3 = vdotq_s32(a3, vld1q_s8(qe + k + 48), vqtbl1q_s8(lut, vshrq_n_u8(p1, 4)));
    }
    for (; k + 32 <= D; k += 32) {
        uint8x16_t p0 = vld1q_u8(dn + (k >> 1));
        a0 = vdotq_s32(a0, vld1q_s8(qe + k + 0),  vqtbl1q_s8(lut, vandq_u8(p0, m0f)));
        a1 = vdotq_s32(a1, vld1q_s8(qe + k + 16), vqtbl1q_s8(lut, vshrq_n_u8(p0, 4)));
    }
    dot = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
#elif FS_X86_64 && (FS_ENABLE_AVX2 || FS_ENABLE_AVX512)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_I8)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    for (; k + 32 <= D; k += 32) {
        __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i d256 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), m0f128), _mm_and_si128(p, m0f128)));
        __m256i de = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(d256));
        __m256i do_ = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(d256, 1));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qe + k))), de));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qe + k + 16))), do_));
    }
    __m256i s256 = _mm256_add_epi32(a0, a1);
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
    dot = _mm_cvtsi128_si32(s128);
#else
    const int d_vec = (D / 32) * 32;
    for (; k < d_vec; k += 32) {
        const uint8_t* p = dn + (k >> 1);
        for (int j = 0; j < 16; ++j) {
            uint8_t b = p[j];
            dot += static_cast<int32_t>(qe[k + j]) * static_cast<int32_t>(NF4_LUT_I8[b & 0x0Fu]);
            dot += static_cast<int32_t>(qe[k + 16 + j]) * static_cast<int32_t>(NF4_LUT_I8[b >> 4]);
        }
    }
#endif
    for (; k < D; ++k) {
        uint8_t b = dn[k >> 1];
        dot += static_cast<int32_t>(qe[k]) * static_cast<int32_t>(NF4_LUT_I8[(k & 1) ? (b >> 4) : (b & 0x0Fu)]);
    }
    return dot;
}

// 4 queries x 2 docs: loads q0..q3 ONCE per 2 docs, 16 independent accumulators, ZERO spills!
static FS_NOINLINE void dot_nf4_4q_2d(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const uint8_t* __restrict__ dn0, const uint8_t* __restrict__ dn1,
    int D, int32_t* __restrict__ out_d0_4, int32_t* __restrict__ out_d1_4
) {
#if FS_ARM64 && FS_ENABLE_DOTPROD
    const int8x16_t lut = vld1q_s8(NF4_LUT_I8);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    int32x4_t a0=vdupq_n_s32(0), b0=vdupq_n_s32(0), a1=vdupq_n_s32(0), b1=vdupq_n_s32(0);
    int32x4_t a2=vdupq_n_s32(0), b2=vdupq_n_s32(0), a3=vdupq_n_s32(0), b3=vdupq_n_s32(0);
    int32x4_t c0=vdupq_n_s32(0), d0=vdupq_n_s32(0), c1=vdupq_n_s32(0), d1=vdupq_n_s32(0);
    int32x4_t c2=vdupq_n_s32(0), d2=vdupq_n_s32(0), c3=vdupq_n_s32(0), d3=vdupq_n_s32(0);
    int k = 0;
    for (; k + 32 <= D; k += 32) {
        const int off = k >> 1;
        uint8x16_t p0 = vld1q_u8(dn0 + off), p1 = vld1q_u8(dn1 + off);
        int8x16_t e0 = vqtbl1q_s8(lut, vandq_u8(p0, m0f)), o0 = vqtbl1q_s8(lut, vshrq_n_u8(p0, 4));
        int8x16_t e1 = vqtbl1q_s8(lut, vandq_u8(p1, m0f)), o1 = vqtbl1q_s8(lut, vshrq_n_u8(p1, 4));
        int8x16_t qe, qo;
        qe = vld1q_s8(q0 + k); qo = vld1q_s8(q0 + k + 16);
        a0 = vdotq_s32(a0, qe, e0); b0 = vdotq_s32(b0, qo, o0); c0 = vdotq_s32(c0, qe, e1); d0 = vdotq_s32(d0, qo, o1);
        qe = vld1q_s8(q1 + k); qo = vld1q_s8(q1 + k + 16);
        a1 = vdotq_s32(a1, qe, e0); b1 = vdotq_s32(b1, qo, o0); c1 = vdotq_s32(c1, qe, e1); d1 = vdotq_s32(d1, qo, o1);
        qe = vld1q_s8(q2 + k); qo = vld1q_s8(q2 + k + 16);
        a2 = vdotq_s32(a2, qe, e0); b2 = vdotq_s32(b2, qo, o0); c2 = vdotq_s32(c2, qe, e1); d2 = vdotq_s32(d2, qo, o1);
        qe = vld1q_s8(q3 + k); qo = vld1q_s8(q3 + k + 16);
        a3 = vdotq_s32(a3, qe, e0); b3 = vdotq_s32(b3, qo, o0); c3 = vdotq_s32(c3, qe, e1); d3 = vdotq_s32(d3, qo, o1);
    }
    int32_t r0[4] = {vaddvq_s32(vaddq_s32(a0,b0)), vaddvq_s32(vaddq_s32(a1,b1)), vaddvq_s32(vaddq_s32(a2,b2)), vaddvq_s32(vaddq_s32(a3,b3))};
    int32_t r1[4] = {vaddvq_s32(vaddq_s32(c0,d0)), vaddvq_s32(vaddq_s32(c1,d1)), vaddvq_s32(vaddq_s32(c2,d2)), vaddvq_s32(vaddq_s32(c3,d3))};
    for (; k < D; ++k) {
        int bi = k >> 1;
        int32_t v0 = NF4_LUT_I8[(k & 1) ? (dn0[bi] >> 4) : (dn0[bi] & 0x0Fu)];
        int32_t v1 = NF4_LUT_I8[(k & 1) ? (dn1[bi] >> 4) : (dn1[bi] & 0x0Fu)];
        r0[0]+=q0[k]*v0; r0[1]+=q1[k]*v0; r0[2]+=q2[k]*v0; r0[3]+=q3[k]*v0;
        r1[0]+=q0[k]*v1; r1[1]+=q1[k]*v1; r1[2]+=q2[k]*v1; r1[3]+=q3[k]*v1;
    }
    for (int i = 0; i < 4; ++i) { out_d0_4[i] = r0[i]; out_d1_4[i] = r1[i]; }
#else
    out_d0_4[0]=dot_nf4_1q_1d(q0,dn0,D); out_d0_4[1]=dot_nf4_1q_1d(q1,dn0,D); out_d0_4[2]=dot_nf4_1q_1d(q2,dn0,D); out_d0_4[3]=dot_nf4_1q_1d(q3,dn0,D);
    out_d1_4[0]=dot_nf4_1q_1d(q0,dn1,D); out_d1_4[1]=dot_nf4_1q_1d(q1,dn1,D); out_d1_4[2]=dot_nf4_1q_1d(q2,dn1,D); out_d1_4[3]=dot_nf4_1q_1d(q3,dn1,D);
#endif
}

static FS_NOINLINE void dot_nf4_4q_1d(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const uint8_t* __restrict__ dn, int D, int32_t* __restrict__ out4
) {
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    const int8x16_t lut = vld1q_s8(NF4_LUT_I8);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    int32x4_t a0=vdupq_n_s32(0), b0=vdupq_n_s32(0), a1=vdupq_n_s32(0), b1=vdupq_n_s32(0);
    int32x4_t a2=vdupq_n_s32(0), b2=vdupq_n_s32(0), a3=vdupq_n_s32(0), b3=vdupq_n_s32(0);
    for (; k + 32 <= D; k += 32) {
        uint8x16_t p = vld1q_u8(dn + (k >> 1));
        int8x16_t de = vqtbl1q_s8(lut, vandq_u8(p, m0f)), do_ = vqtbl1q_s8(lut, vshrq_n_u8(p, 4));
        a0=vdotq_s32(a0,vld1q_s8(q0+k),de); b0=vdotq_s32(b0,vld1q_s8(q0+k+16),do_);
        a1=vdotq_s32(a1,vld1q_s8(q1+k),de); b1=vdotq_s32(b1,vld1q_s8(q1+k+16),do_);
        a2=vdotq_s32(a2,vld1q_s8(q2+k),de); b2=vdotq_s32(b2,vld1q_s8(q2+k+16),do_);
        a3=vdotq_s32(a3,vld1q_s8(q3+k),de); b3=vdotq_s32(b3,vld1q_s8(q3+k+16),do_);
    }
    int32_t s0=vaddvq_s32(vaddq_s32(a0,b0)), s1=vaddvq_s32(vaddq_s32(a1,b1));
    int32_t s2=vaddvq_s32(vaddq_s32(a2,b2)), s3=vaddvq_s32(vaddq_s32(a3,b3));
#elif FS_X86_64 && (FS_ENABLE_AVX2 || FS_ENABLE_AVX512)
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_I8)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
    for (; k + 32 <= D; k += 32) {
        __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i d256 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), m0f128), _mm_and_si128(p, m0f128)));
        __m256i de = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(d256));
        __m256i do_ = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(d256, 1));
        auto step = [&](const int8_t* qr, __m256i& acc) {
            __m256i qe = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + k)));
            __m256i qo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + k + 16)));
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(qe, de), _mm256_madd_epi16(qo, do_)));
        };
        step(q0, a0); step(q1, a1); step(q2, a2); step(q3, a3);
    }
    auto hsum = [](__m256i v) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    };
    int32_t s0=hsum(a0), s1=hsum(a1), s2=hsum(a2), s3=hsum(a3);
#else
    int32_t s0=0, s1=0, s2=0, s3=0;
    const int d_vec = (D / 32) * 32;
    for (; k < d_vec; k += 32) {
        const uint8_t* p = dn + (k >> 1);
        for (int j = 0; j < 16; ++j) {
            uint8_t b = p[j]; int32_t ve = NF4_LUT_I8[b & 0x0Fu], vo = NF4_LUT_I8[b >> 4];
            s0+=q0[k+j]*ve+q0[k+16+j]*vo; s1+=q1[k+j]*ve+q1[k+16+j]*vo;
            s2+=q2[k+j]*ve+q2[k+16+j]*vo; s3+=q3[k+j]*ve+q3[k+16+j]*vo;
        }
    }
#endif
    for (; k < D; ++k) {
        uint8_t b = dn[k >> 1]; int32_t dv = NF4_LUT_I8[(k & 1) ? (b >> 4) : (b & 0x0Fu)];
        s0+=q0[k]*dv; s1+=q1[k]*dv; s2+=q2[k]*dv; s3+=q3[k]*dv;
    }
    out4[0]=s0; out4[1]=s1; out4[2]=s2; out4[3]=s3;
}

// 8 queries x 2 docs SDOT: 16 accumulators, even-then-odd pass => ZERO register spills!
static FS_NOINLINE void dot_nf4_8q_2d_sdot(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const int8_t* __restrict__ q4, const int8_t* __restrict__ q5,
    const int8_t* __restrict__ q6, const int8_t* __restrict__ q7,
    const uint8_t* __restrict__ dn0, const uint8_t* __restrict__ dn1,
    int D, int32_t* __restrict__ o0, int32_t* __restrict__ o1
) {
#if FS_ARM64 && FS_ENABLE_DOTPROD
    const int8x16_t lut = vld1q_s8(NF4_LUT_I8);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0);
    int32x4_t a4=vdupq_n_s32(0), a5=vdupq_n_s32(0), a6=vdupq_n_s32(0), a7=vdupq_n_s32(0);
    int32x4_t b0=vdupq_n_s32(0), b1=vdupq_n_s32(0), b2=vdupq_n_s32(0), b3=vdupq_n_s32(0);
    int32x4_t b4=vdupq_n_s32(0), b5=vdupq_n_s32(0), b6=vdupq_n_s32(0), b7=vdupq_n_s32(0);
    int k = 0;
    for (; k + 32 <= D; k += 32) {
        const int off = k >> 1;
        uint8x16_t p0 = vld1q_u8(dn0 + off), p1 = vld1q_u8(dn1 + off);
        int8x16_t d0e = vqtbl1q_s8(lut, vandq_u8(p0, m0f));
        int8x16_t d1e = vqtbl1q_s8(lut, vandq_u8(p1, m0f));
        int8x16_t t0=vld1q_s8(q0+k), t1=vld1q_s8(q1+k), t2=vld1q_s8(q2+k), t3=vld1q_s8(q3+k);
        a0=vdotq_s32(a0,t0,d0e); b0=vdotq_s32(b0,t0,d1e);
        a1=vdotq_s32(a1,t1,d0e); b1=vdotq_s32(b1,t1,d1e);
        a2=vdotq_s32(a2,t2,d0e); b2=vdotq_s32(b2,t2,d1e);
        a3=vdotq_s32(a3,t3,d0e); b3=vdotq_s32(b3,t3,d1e);
        int8x16_t t4=vld1q_s8(q4+k), t5=vld1q_s8(q5+k), t6=vld1q_s8(q6+k), t7=vld1q_s8(q7+k);
        a4=vdotq_s32(a4,t4,d0e); b4=vdotq_s32(b4,t4,d1e);
        a5=vdotq_s32(a5,t5,d0e); b5=vdotq_s32(b5,t5,d1e);
        a6=vdotq_s32(a6,t6,d0e); b6=vdotq_s32(b6,t6,d1e);
        a7=vdotq_s32(a7,t7,d0e); b7=vdotq_s32(b7,t7,d1e);

        int8x16_t d0o = vqtbl1q_s8(lut, vshrq_n_u8(p0, 4));
        int8x16_t d1o = vqtbl1q_s8(lut, vshrq_n_u8(p1, 4));
        t0=vld1q_s8(q0+k+16); t1=vld1q_s8(q1+k+16); t2=vld1q_s8(q2+k+16); t3=vld1q_s8(q3+k+16);
        a0=vdotq_s32(a0,t0,d0o); b0=vdotq_s32(b0,t0,d1o);
        a1=vdotq_s32(a1,t1,d0o); b1=vdotq_s32(b1,t1,d1o);
        a2=vdotq_s32(a2,t2,d0o); b2=vdotq_s32(b2,t2,d1o);
        a3=vdotq_s32(a3,t3,d0o); b3=vdotq_s32(b3,t3,d1o);
        t4=vld1q_s8(q4+k+16); t5=vld1q_s8(q5+k+16); t6=vld1q_s8(q6+k+16); t7=vld1q_s8(q7+k+16);
        a4=vdotq_s32(a4,t4,d0o); b4=vdotq_s32(b4,t4,d1o);
        a5=vdotq_s32(a5,t5,d0o); b5=vdotq_s32(b5,t5,d1o);
        a6=vdotq_s32(a6,t6,d0o); b6=vdotq_s32(b6,t6,d1o);
        a7=vdotq_s32(a7,t7,d0o); b7=vdotq_s32(b7,t7,d1o);
    }
    int32_t r0[8] = {
        vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3),
        vaddvq_s32(a4), vaddvq_s32(a5), vaddvq_s32(a6), vaddvq_s32(a7)
    };
    int32_t r1[8] = {
        vaddvq_s32(b0), vaddvq_s32(b1), vaddvq_s32(b2), vaddvq_s32(b3),
        vaddvq_s32(b4), vaddvq_s32(b5), vaddvq_s32(b6), vaddvq_s32(b7)
    };
    for (; k < D; ++k) {
        const int bi = k >> 1;
        const int32_t v0 = NF4_LUT_I8[(k & 1) ? (dn0[bi] >> 4) : (dn0[bi] & 0x0Fu)];
        const int32_t v1 = NF4_LUT_I8[(k & 1) ? (dn1[bi] >> 4) : (dn1[bi] & 0x0Fu)];
        r0[0]+=q0[k]*v0; r0[1]+=q1[k]*v0; r0[2]+=q2[k]*v0; r0[3]+=q3[k]*v0;
        r0[4]+=q4[k]*v0; r0[5]+=q5[k]*v0; r0[6]+=q6[k]*v0; r0[7]+=q7[k]*v0;
        r1[0]+=q0[k]*v1; r1[1]+=q1[k]*v1; r1[2]+=q2[k]*v1; r1[3]+=q3[k]*v1;
        r1[4]+=q4[k]*v1; r1[5]+=q5[k]*v1; r1[6]+=q6[k]*v1; r1[7]+=q7[k]*v1;
    }
    for (int i = 0; i < 8; ++i) { o0[i] = r0[i]; o1[i] = r1[i]; }
#else
    dot_nf4_4q_1d(q0, q1, q2, q3, dn0, D, o0);
    dot_nf4_4q_1d(q4, q5, q6, q7, dn0, D, o0 + 4);
    dot_nf4_4q_1d(q0, q1, q2, q3, dn1, D, o1);
    dot_nf4_4q_1d(q4, q5, q6, q7, dn1, D, o1 + 4);
#endif
}

static inline uint8_t nf4_quantize_scalar_code(float scaled_val) {
    int idx = (scaled_val >= NF4_MIDPOINTS_I8[7]) ? 8 : 0;
    idx += (scaled_val >= NF4_MIDPOINTS_I8[idx + 3]) ? 4 : 0;
    idx += (scaled_val >= NF4_MIDPOINTS_I8[idx + 1]) ? 2 : 0;
    if (idx < 15 && scaled_val >= NF4_MIDPOINTS_I8[idx]) idx += 1;
    return static_cast<uint8_t>(idx);
}


} // namespace

extern "C" {

void fast_cpu_int8_scores(
    const int8_t* __restrict__ q_i8,
    const uint16_t* __restrict__ q_sc_u16,
    const int8_t* __restrict__ d_i8,
    const uint16_t* __restrict__ d_sc_u16,
    int Q,
    int N,
    int D,
    int max_threads,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0) return;
    std::vector<float> q_sc(static_cast<size_t>(Q));
    std::vector<float> d_sc(static_cast<size_t>(N));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);
    for (int di = 0; di < N; ++di) d_sc[di] = fp16_bits_to_f32(d_sc_u16[di]);

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(std::max(1, D));
    if (workers <= 1 || work < (16ULL << 20)) {
        score_int8_q_tile_slab(q_i8, q_sc.data(), d_i8, d_sc.data(), Q, 0, Q, 0, N, N, D, out_scores);
        return;
    }

    if (Q >= workers * 2) {
        const int n_tasks = std::min(workers, (Q + 3) / 4);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q_blocks = (Q + 3) / 4;
            const int b0 = (tid * q_blocks) / n_tasks;
            const int b1 = ((tid + 1) * q_blocks) / n_tasks;
            const int q0 = b0 * 4;
            const int q1 = std::min(Q, b1 * 4);
            if (q0 < q1) {
                score_int8_q_tile_slab(q_i8, q_sc.data(), d_i8, d_sc.data(), Q, q0, q1, 0, N, N, D, out_scores);
            }
        });
    } else {
        const int n_tasks = std::min(workers, std::max(1, N / 1024));
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_tasks);
            const int d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_tasks);
            if (d0 < d1) {
                score_int8_q_tile_slab(q_i8, q_sc.data(), d_i8, d_sc.data(), Q, 0, Q, d0, d1, N, D, out_scores);
            }
        });
    }
}

void fast_cpu_int8_topk(
    const int8_t* __restrict__ q_i8,
    const uint16_t* __restrict__ q_sc_u16,
    const int8_t* __restrict__ d_i8,
    const uint16_t* __restrict__ d_sc_u16,
    int Q,
    int N,
    int D,
    int top_k,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (N <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
        return;
    }

    const int eff_k = std::min(top_k, N);
    std::vector<float> q_sc(static_cast<size_t>(Q));
    std::vector<float> d_sc(static_cast<size_t>(N));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);
    for (int di = 0; di < N; ++di) d_sc[di] = fp16_bits_to_f32(d_sc_u16[di]);

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(std::max(1, D));

    auto run_range = [&](int q0, int q1, int d0, int d1, std::vector<ScoreId>* dest_heaps, int heap_stride, int do_finalize) {
        std::vector<ScoreId> local_heaps[4];
        for (int h = 0; h < 4; ++h) local_heaps[h].reserve(static_cast<size_t>(eff_k));

        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            auto* h0 = dest_heaps ? &dest_heaps[static_cast<size_t>(qi + 0) * heap_stride] : &local_heaps[0];
            auto* h1 = dest_heaps ? &dest_heaps[static_cast<size_t>(qi + 1) * heap_stride] : &local_heaps[1];
            auto* h2 = dest_heaps ? &dest_heaps[static_cast<size_t>(qi + 2) * heap_stride] : &local_heaps[2];
            auto* h3 = dest_heaps ? &dest_heaps[static_cast<size_t>(qi + 3) * heap_stride] : &local_heaps[3];
            if (!dest_heaps) {
                h0->clear(); h1->clear(); h2->clear(); h3->clear();
            }
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_sc[qi + 0], qs1 = q_sc[qi + 1];
            const float qs2 = q_sc[qi + 2], qs3 = q_sc[qi + 3];
            int di = d0;
#if FS_ARM64 && FS_ENABLE_I8MM
            for (; di + 2 <= d1; di += 2) {
                int32_t d0_4[4], d1_4[4];
                dot_i8_4q_2d_i8mm(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, d_i8 + static_cast<size_t>(di + 1) * D, D, d0_4, d1_4);
                const float ds0 = d_sc[di], ds1 = d_sc[di + 1];
                topk_push(*h0, eff_k, static_cast<float>(d0_4[0]) * (qs0 * ds0), di);
                topk_push(*h1, eff_k, static_cast<float>(d0_4[1]) * (qs1 * ds0), di);
                topk_push(*h2, eff_k, static_cast<float>(d0_4[2]) * (qs2 * ds0), di);
                topk_push(*h3, eff_k, static_cast<float>(d0_4[3]) * (qs3 * ds0), di);
                topk_push(*h0, eff_k, static_cast<float>(d1_4[0]) * (qs0 * ds1), di + 1);
                topk_push(*h1, eff_k, static_cast<float>(d1_4[1]) * (qs1 * ds1), di + 1);
                topk_push(*h2, eff_k, static_cast<float>(d1_4[2]) * (qs2 * ds1), di + 1);
                topk_push(*h3, eff_k, static_cast<float>(d1_4[3]) * (qs3 * ds1), di + 1);
            }
#endif
            for (; di < d1; ++di) {
                int32_t d4[4];
                dot_i8_4q_1d(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, D, d4);
                const float ds = d_sc[di];
                topk_push(*h0, eff_k, static_cast<float>(d4[0]) * (qs0 * ds), di);
                topk_push(*h1, eff_k, static_cast<float>(d4[1]) * (qs1 * ds), di);
                topk_push(*h2, eff_k, static_cast<float>(d4[2]) * (qs2 * ds), di);
                topk_push(*h3, eff_k, static_cast<float>(d4[3]) * (qs3 * ds), di);
            }
            if (do_finalize) {
                topk_finalize(*h0, eff_k, top_k, out_indices + static_cast<size_t>(qi + 0) * top_k, out_scores + static_cast<size_t>(qi + 0) * top_k);
                topk_finalize(*h1, eff_k, top_k, out_indices + static_cast<size_t>(qi + 1) * top_k, out_scores + static_cast<size_t>(qi + 1) * top_k);
                topk_finalize(*h2, eff_k, top_k, out_indices + static_cast<size_t>(qi + 2) * top_k, out_scores + static_cast<size_t>(qi + 2) * top_k);
                topk_finalize(*h3, eff_k, top_k, out_indices + static_cast<size_t>(qi + 3) * top_k, out_scores + static_cast<size_t>(qi + 3) * top_k);
            }
        }
        for (; qi < q1; ++qi) {
            auto* h = dest_heaps ? &dest_heaps[static_cast<size_t>(qi) * heap_stride] : &local_heaps[0];
            if (!dest_heaps) h->clear();
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qs = q_sc[qi];
            for (int di = d0; di < d1; ++di) {
                float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D, D)) * (qs * d_sc[di]);
                topk_push(*h, eff_k, sc, di);
            }
            if (do_finalize) {
                topk_finalize(*h, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            }
        }
    };

    if (workers <= 1 || work < (8ULL << 20)) {
        run_range(0, Q, 0, N, nullptr, 1, 1);
        return;
    }

    if (Q >= workers * 2) {
        const int n_tasks = std::min(workers, (Q + 3) / 4);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q_blocks = (Q + 3) / 4;
            const int b0 = (tid * q_blocks) / n_tasks;
            const int b1 = ((tid + 1) * q_blocks) / n_tasks;
            const int q0 = b0 * 4;
            const int q1 = std::min(Q, b1 * 4);
            if (q0 < q1) run_range(q0, q1, 0, N, nullptr, 1, 1);
        });
        return;
    }

    const int n_tasks = std::min(workers, std::max(1, N / 2048));
    std::vector<ScoreId> partial;
    std::vector<std::vector<ScoreId>> per_shard(static_cast<size_t>(n_tasks * Q));
    for (auto& vh : per_shard) vh.reserve(static_cast<size_t>(eff_k));
    (void)partial;
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_tasks);
        run_range(0, Q, d0, d1, per_shard.data() + static_cast<size_t>(tid) * Q, 1, 0);
    });

    std::vector<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const auto& h = per_shard[static_cast<size_t>(tid * Q + qi)];
            merged.insert(merged.end(), h.begin(), h.end());
        }
        topk_finalize(merged, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    }
}

void fast_cpu_binary_topr_rerank_int8(
    const uint8_t* __restrict__ q_bits,
    const int8_t* __restrict__ q_i8,
    const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits,
    const int8_t* __restrict__ d_i8,
    const uint16_t* __restrict__ d_sc_u16,
    int Q,
    int N,
    int n_bytes,
    int D_rerank,
    int top_r,
    int top_k,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (N <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
        return;
    }

    const int eff_r = std::min(std::max(top_k, top_r), N);
    const int eff_k = std::min(top_k, eff_r);
    const int hist_len = std::max(1, n_bytes * 8) + 1;

    std::vector<float> q_sc(static_cast<size_t>(Q));
    std::vector<float> d_sc(static_cast<size_t>(N));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);
    for (int di = 0; di < N; ++di) d_sc[di] = fp16_bits_to_f32(d_sc_u16[di]);

    const int workers = detect_worker_threads(max_threads);

    auto run_single_query = [&](int qi, std::vector<uint32_t>& dists, std::vector<int>& hist, std::vector<ScoreId>& cand_heap) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D_rerank;
        const float qs = q_sc[qi];

        cand_heap.clear();
        if (eff_r >= N) {
            for (int di = 0; di < N; ++di) {
                float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank)) * (qs * d_sc[di]);
                topk_push(cand_heap, eff_k, sc, di);
            }
            topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            return;
        }

        std::fill(hist.begin(), hist.end(), 0);
        for (int di = 0; di < N; ++di) {
            uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(di) * n_bytes, n_bytes);
            dists[di] = d;
            hist[d] += 1;
        }
        int rem_eq = 0;
        const uint32_t cut_u = static_cast<uint32_t>(find_hist_cutoff(hist.data(), hist_len, eff_r, rem_eq));
        for (int di = 0; di < N; ++di) {
            uint32_t d = dists[di];
            if (d < cut_u) {
                float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank)) * (qs * d_sc[di]);
                topk_push(cand_heap, eff_k, sc, di);
            } else if (d == cut_u && rem_eq > 0) {
                --rem_eq;
                float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank)) * (qs * d_sc[di]);
                topk_push(cand_heap, eff_k, sc, di);
            }
        }
        topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    };

    if (workers <= 1 || (static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(std::max(1, n_bytes))) < (2ULL << 20)) {
        std::vector<uint32_t> dists(static_cast<size_t>(N));
        std::vector<int> hist(static_cast<size_t>(hist_len));
        std::vector<ScoreId> cand_heap;
        cand_heap.reserve(static_cast<size_t>(eff_k));
        for (int qi = 0; qi < Q; ++qi) run_single_query(qi, dists, hist, cand_heap);
        return;
    }

    if (Q >= workers) {
        const int n_tasks = std::min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks;
            const int q1 = ((tid + 1) * Q) / n_tasks;
            std::vector<uint32_t> dists(static_cast<size_t>(N));
            std::vector<int> hist(static_cast<size_t>(hist_len));
            std::vector<ScoreId> cand_heap;
            cand_heap.reserve(static_cast<size_t>(eff_k));
            for (int qi = q0; qi < q1; ++qi) run_single_query(qi, dists, hist, cand_heap);
        });
        return;
    }

    const int n_tasks = std::min(workers, std::max(1, N / 4096));
    std::vector<uint32_t> dists(static_cast<size_t>(N));
    std::vector<int> shard_hists(static_cast<size_t>(n_tasks * hist_len));
    std::vector<int> merged_hist(static_cast<size_t>(hist_len));
    std::vector<int32_t> short_ids(static_cast<size_t>(eff_r));
    std::vector<ScoreId> cand_heap;
    cand_heap.reserve(static_cast<size_t>(eff_k));

    for (int qi = 0; qi < Q; ++qi) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D_rerank;
        const float qs = q_sc[qi];

        if (eff_r >= N) {
            cand_heap.clear();
            for (int di = 0; di < N; ++di) {
                float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank)) * (qs * d_sc[di]);
                topk_push(cand_heap, eff_k, sc, di);
            }
            topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            continue;
        }

        std::fill(shard_hists.begin(), shard_hists.end(), 0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_tasks);
            const int d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_tasks);
            int* h = shard_hists.data() + static_cast<size_t>(tid) * hist_len;
            for (int di = d0; di < d1; ++di) {
                uint32_t dist = hamming_distance(qb, d_bits + static_cast<size_t>(di) * n_bytes, n_bytes);
                dists[di] = dist;
                h[dist] += 1;
            }
        });
        for (int b = 0; b < hist_len; ++b) {
            int s = 0;
            for (int tid = 0; tid < n_tasks; ++tid) s += shard_hists[static_cast<size_t>(tid * hist_len + b)];
            merged_hist[b] = s;
        }
        int rem_eq = 0;
        const uint32_t cut_u = static_cast<uint32_t>(find_hist_cutoff(merged_hist.data(), hist_len, eff_r, rem_eq));
        int gathered = 0;
        for (int di = 0; di < N; ++di) {
            uint32_t d = dists[di];
            if (d < cut_u) {
                short_ids[gathered++] = di;
            } else if (d == cut_u && rem_eq > 0) {
                --rem_eq;
                short_ids[gathered++] = di;
            }
        }
        cand_heap.clear();
        for (int r = 0; r < gathered; ++r) {
            int32_t di = short_ids[r];
            float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank)) * (qs * d_sc[di]);
            topk_push(cand_heap, eff_k, sc, di);
        }
        topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    }
}

void fast_cpu_int8_doc_topk(
    const int8_t* __restrict__ q_i8,
    const uint16_t* __restrict__ q_sc_u16,
    const int8_t* __restrict__ d_i8,
    const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q,
    int num_docs,
    int D,
    int agg_mode,
    float hybrid_alpha,
    int top_k,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
        return;
    }

    const int eff_k = std::min(top_k, num_docs);
    const int W = doc_offsets[num_docs];
    std::vector<float> q_sc(static_cast<size_t>(Q));
    std::vector<float> d_sc(static_cast<size_t>(W));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);
    for (int wi = 0; wi < W; ++wi) d_sc[wi] = fp16_bits_to_f32(d_sc_u16[wi]);

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) {
        int nw = doc_offsets[doc + 1] - doc_offsets[doc];
        if (nw > max_win_doc) max_win_doc = nw;
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(std::max(1, W)) * static_cast<uint64_t>(std::max(1, D));

    auto eval_docs_q_range = [&](int doc_start, int doc_end, int q0, int q1, std::vector<ScoreId>* out_heaps, int heap_stride) {
        std::vector<float> win_buf[4];
        for (int b = 0; b < 4; ++b) win_buf[b].resize(static_cast<size_t>(max_win_doc));

        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_sc[qi + 0], qs1 = q_sc[qi + 1];
            const float qs2 = q_sc[qi + 2], qs3 = q_sc[qi + 3];
            auto& h0 = out_heaps[static_cast<size_t>((qi + 0) * heap_stride)];
            auto& h1 = out_heaps[static_cast<size_t>((qi + 1) * heap_stride)];
            auto& h2 = out_heaps[static_cast<size_t>((qi + 2) * heap_stride)];
            auto& h3 = out_heaps[static_cast<size_t>((qi + 3) * heap_stride)];

            for (int doc = doc_start; doc < doc_end; ++doc) {
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1], nw = w1 - w0;
                if (nw <= 0) {
                    topk_push(h0, eff_k, -1e30f, doc); topk_push(h1, eff_k, -1e30f, doc);
                    topk_push(h2, eff_k, -1e30f, doc); topk_push(h3, eff_k, -1e30f, doc);
                    continue;
                }
                if (agg_mode == 0) {
                    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                    int wi = w0;
#if FS_ARM64 && FS_ENABLE_I8MM
                    for (; wi + 2 <= w1; wi += 2) {
                        int32_t d0_4[4], d1_4[4];
                        dot_i8_4q_2d_i8mm(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, d_i8 + static_cast<size_t>(wi + 1) * D, D, d0_4, d1_4);
                        const float ds0 = d_sc[wi], ds1 = d_sc[wi + 1];
                        m0 = std::max(m0, std::max(static_cast<float>(d0_4[0]) * (qs0 * ds0), static_cast<float>(d1_4[0]) * (qs0 * ds1)));
                        m1 = std::max(m1, std::max(static_cast<float>(d0_4[1]) * (qs1 * ds0), static_cast<float>(d1_4[1]) * (qs1 * ds1)));
                        m2 = std::max(m2, std::max(static_cast<float>(d0_4[2]) * (qs2 * ds0), static_cast<float>(d1_4[2]) * (qs2 * ds1)));
                        m3 = std::max(m3, std::max(static_cast<float>(d0_4[3]) * (qs3 * ds0), static_cast<float>(d1_4[3]) * (qs3 * ds1)));
                    }
#endif
                    for (; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_i8_4q_1d(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, D, d4);
                        const float ds = d_sc[wi];
                        m0 = std::max(m0, static_cast<float>(d4[0]) * (qs0 * ds));
                        m1 = std::max(m1, static_cast<float>(d4[1]) * (qs1 * ds));
                        m2 = std::max(m2, static_cast<float>(d4[2]) * (qs2 * ds));
                        m3 = std::max(m3, static_cast<float>(d4[3]) * (qs3 * ds));
                    }
                    topk_push(h0, eff_k, m0, doc); topk_push(h1, eff_k, m1, doc);
                    topk_push(h2, eff_k, m2, doc); topk_push(h3, eff_k, m3, doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_i8_4q_1d(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, D, d4);
                        const float ds = d_sc[wi];
                        const int loc = wi - w0;
                        win_buf[0][loc] = static_cast<float>(d4[0]) * (qs0 * ds);
                        win_buf[1][loc] = static_cast<float>(d4[1]) * (qs1 * ds);
                        win_buf[2][loc] = static_cast<float>(d4[2]) * (qs2 * ds);
                        win_buf[3][loc] = static_cast<float>(d4[3]) * (qs3 * ds);
                    }
                    topk_push(h0, eff_k, reduce_window_scores(win_buf[0].data(), nw, agg_mode, hybrid_alpha), doc);
                    topk_push(h1, eff_k, reduce_window_scores(win_buf[1].data(), nw, agg_mode, hybrid_alpha), doc);
                    topk_push(h2, eff_k, reduce_window_scores(win_buf[2].data(), nw, agg_mode, hybrid_alpha), doc);
                    topk_push(h3, eff_k, reduce_window_scores(win_buf[3].data(), nw, agg_mode, hybrid_alpha), doc);
                }
            }
        }
        for (; qi < q1; ++qi) {
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qs = q_sc[qi];
            auto& h = out_heaps[static_cast<size_t>(qi * heap_stride)];
            for (int doc = doc_start; doc < doc_end; ++doc) {
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1], nw = w1 - w0;
                if (nw <= 0) {
                    topk_push(h, eff_k, -1e30f, doc);
                    continue;
                }
                if (agg_mode == 0) {
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        if (sc > mx) mx = sc;
                    }
                    topk_push(h, eff_k, mx, doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        win_buf[0][wi - w0] = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    }
                    topk_push(h, eff_k, reduce_window_scores(win_buf[0].data(), nw, agg_mode, hybrid_alpha), doc);
                }
            }
        }
    };

    if (workers <= 1 || work < (8ULL << 20)) {
        std::vector<std::vector<ScoreId>> q_heaps(static_cast<size_t>(Q));
        for (auto& vh : q_heaps) vh.reserve(static_cast<size_t>(eff_k));
        eval_docs_q_range(0, num_docs, 0, Q, q_heaps.data(), 1);
        for (int qi = 0; qi < Q; ++qi) {
            topk_finalize(q_heaps[qi], eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
        }
        return;
    }

    if (Q >= workers * 2) {
        const int n_tasks = std::min(workers, (Q + 3) / 4);
        std::vector<std::vector<ScoreId>> q_heaps(static_cast<size_t>(Q));
        for (auto& vh : q_heaps) vh.reserve(static_cast<size_t>(eff_k));
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q_blocks = (Q + 3) / 4;
            const int b0 = (tid * q_blocks) / n_tasks;
            const int b1 = ((tid + 1) * q_blocks) / n_tasks;
            const int q0 = b0 * 4;
            const int q1 = std::min(Q, b1 * 4);
            if (q0 < q1) eval_docs_q_range(0, num_docs, q0, q1, q_heaps.data(), 1);
        });
        for (int qi = 0; qi < Q; ++qi) {
            topk_finalize(q_heaps[qi], eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
        }
        return;
    }

    const int n_tasks = std::min(workers, std::max(1, num_docs / 256));
    std::vector<int> doc_splits(static_cast<size_t>(n_tasks + 1), 0);
    doc_splits[n_tasks] = num_docs;
    for (int t = 1; t < n_tasks; ++t) {
        const int target_w = static_cast<int>((static_cast<int64_t>(t) * W) / n_tasks);
        const int32_t* it = std::lower_bound(doc_offsets, doc_offsets + num_docs + 1, target_w);
        int pos = static_cast<int>(it - doc_offsets);
        doc_splits[t] = std::max(doc_splits[t - 1], std::min(pos, num_docs));
    }

    std::vector<std::vector<ScoreId>> partial(static_cast<size_t>(n_tasks * Q));
    for (auto& vh : partial) vh.reserve(static_cast<size_t>(eff_k));
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = doc_splits[tid], d1 = doc_splits[tid + 1];
        if (d0 < d1) eval_docs_q_range(d0, d1, 0, Q, partial.data() + static_cast<size_t>(tid) * Q, 1);
    });

    std::vector<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const auto& h = partial[static_cast<size_t>(tid * Q + qi)];
            merged.insert(merged.end(), h.begin(), h.end());
        }
        topk_finalize(merged, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    }
}

void fast_cpu_binary_doc_rerank_int8(
    const uint8_t* __restrict__ q_bits,
    const int8_t* __restrict__ q_i8,
    const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits,
    const int8_t* __restrict__ d_i8,
    const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ window_to_doc,
    int Q,
    int num_docs,
    int num_windows,
    int n_bytes,
    int D_rerank,
    int win_top_r,
    int agg_mode,
    float hybrid_alpha,
    int top_k,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0 || num_windows <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
        return;
    }

    const int eff_wr = std::min(std::max(1, win_top_r), num_windows);
    const int eff_k = std::min(top_k, num_docs);
    const int hist_len = std::max(1, n_bytes * 8) + 1;

    std::vector<float> q_sc(static_cast<size_t>(Q));
    std::vector<float> d_sc(static_cast<size_t>(num_windows));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);
    for (int wi = 0; wi < num_windows; ++wi) d_sc[wi] = fp16_bits_to_f32(d_sc_u16[wi]);

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) {
        int nw = doc_offsets[doc + 1] - doc_offsets[doc];
        if (nw > max_win_doc) max_win_doc = nw;
    }
    const int workers = detect_worker_threads(max_threads);

    auto score_shortlisted_docs = [&](int qi, const std::vector<uint32_t>& dists, int cutoff_dist, int rem_eq, std::vector<uint8_t>& seen_doc, std::vector<int32_t>& cand_docs, std::vector<float>& win_buf, std::vector<ScoreId>& cand_heap) {
        const uint32_t cut_u = static_cast<uint32_t>(cutoff_dist);
        cand_docs.clear();
        for (int wi = 0; wi < num_windows; ++wi) {
            uint32_t d = dists[wi];
            bool take = (d < cut_u);
            if (!take && d == cut_u && rem_eq > 0) { --rem_eq; take = true; }
            if (take) {
                int32_t doc = window_to_doc[wi];
                if (doc >= 0 && doc < num_docs && !seen_doc[doc]) {
                    seen_doc[doc] = 1u;
                    cand_docs.push_back(doc);
                }
            }
        }
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D_rerank;
        const float qs = q_sc[qi];
        cand_heap.clear();
        for (int32_t doc : cand_docs) {
            seen_doc[doc] = 0u;
            const int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1], nw = w1 - w0;
            if (nw <= 0) {
                topk_push(cand_heap, eff_k, -1e30f, doc);
                continue;
            }
            if (agg_mode == 0) {
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(wi) * D_rerank, D_rerank)) * (qs * d_sc[wi]);
                    if (sc > mx) mx = sc;
                }
                topk_push(cand_heap, eff_k, mx, doc);
            } else {
                for (int wi = w0; wi < w1; ++wi) {
                    win_buf[wi - w0] = static_cast<float>(dot_i8_1(qr, d_i8 + static_cast<size_t>(wi) * D_rerank, D_rerank)) * (qs * d_sc[wi]);
                }
                topk_push(cand_heap, eff_k, reduce_window_scores(win_buf.data(), nw, agg_mode, hybrid_alpha), doc);
            }
        }
        topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    };

    if (workers <= 1 || (static_cast<uint64_t>(Q) * static_cast<uint64_t>(num_windows) * static_cast<uint64_t>(std::max(1, n_bytes))) < (2ULL << 20)) {
        std::vector<uint32_t> dists(static_cast<size_t>(num_windows));
        std::vector<int> hist(static_cast<size_t>(hist_len));
        std::vector<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
        std::vector<int32_t> cand_docs;
        std::vector<float> win_buf(static_cast<size_t>(max_win_doc));
        std::vector<ScoreId> cand_heap;
        cand_docs.reserve(static_cast<size_t>(eff_wr));
        cand_heap.reserve(static_cast<size_t>(eff_k));
        for (int qi = 0; qi < Q; ++qi) {
            const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
            std::fill(hist.begin(), hist.end(), 0);
            for (int wi = 0; wi < num_windows; ++wi) {
                uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                dists[wi] = d;
                hist[d] += 1;
            }
            int rem_eq = 0;
            int cut = find_hist_cutoff(hist.data(), hist_len, eff_wr, rem_eq);
            score_shortlisted_docs(qi, dists, cut, rem_eq, seen_doc, cand_docs, win_buf, cand_heap);
        }
        return;
    }

    if (Q >= workers) {
        const int n_tasks = std::min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks;
            const int q1 = ((tid + 1) * Q) / n_tasks;
            std::vector<uint32_t> dists(static_cast<size_t>(num_windows));
            std::vector<int> hist(static_cast<size_t>(hist_len));
            std::vector<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
            std::vector<int32_t> cand_docs;
            std::vector<float> win_buf(static_cast<size_t>(max_win_doc));
            std::vector<ScoreId> cand_heap;
            cand_docs.reserve(static_cast<size_t>(eff_wr));
            cand_heap.reserve(static_cast<size_t>(eff_k));
            for (int qi = q0; qi < q1; ++qi) {
                const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
                std::fill(hist.begin(), hist.end(), 0);
                for (int wi = 0; wi < num_windows; ++wi) {
                    uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                    dists[wi] = d;
                    hist[d] += 1;
                }
                int rem_eq = 0;
                int cut = find_hist_cutoff(hist.data(), hist_len, eff_wr, rem_eq);
                score_shortlisted_docs(qi, dists, cut, rem_eq, seen_doc, cand_docs, win_buf, cand_heap);
            }
        });
        return;
    }

    const int n_tasks = std::min(workers, std::max(1, num_windows / 4096));
    std::vector<uint32_t> dists(static_cast<size_t>(num_windows));
    std::vector<int> shard_hists(static_cast<size_t>(n_tasks * hist_len));
    std::vector<int> merged_hist(static_cast<size_t>(hist_len));
    std::vector<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
    std::vector<int32_t> cand_docs;
    std::vector<float> win_buf(static_cast<size_t>(max_win_doc));
    std::vector<ScoreId> cand_heap;
    cand_docs.reserve(static_cast<size_t>(eff_wr));
    cand_heap.reserve(static_cast<size_t>(eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
        std::fill(shard_hists.begin(), shard_hists.end(), 0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int w0 = static_cast<int>((static_cast<int64_t>(tid) * num_windows) / n_tasks);
            const int w1 = static_cast<int>((static_cast<int64_t>(tid + 1) * num_windows) / n_tasks);
            int* h = shard_hists.data() + static_cast<size_t>(tid) * hist_len;
            for (int wi = w0; wi < w1; ++wi) {
                uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                dists[wi] = d;
                h[d] += 1;
            }
        });
        for (int b = 0; b < hist_len; ++b) {
            int s = 0;
            for (int tid = 0; tid < n_tasks; ++tid) s += shard_hists[static_cast<size_t>(tid * hist_len + b)];
            merged_hist[b] = s;
        }
        int rem_eq = 0;
        int cut = find_hist_cutoff(merged_hist.data(), hist_len, eff_wr, rem_eq);
        score_shortlisted_docs(qi, dists, cut, rem_eq, seen_doc, cand_docs, win_buf, cand_heap);
    }
}


void fast_cpu_rht_transform(
    const float* __restrict__ in_f32, int N, int D, uint64_t seed, int inverse, int max_threads,
    float* __restrict__ out_f32
) {
    if (N <= 0 || D <= 0) return;
    const int blk = resolve_rht_block_size(D);
    if (blk <= 1) { if (in_f32 != out_f32) std::memcpy(out_f32, in_f32, static_cast<size_t>(N)*D*sizeof(float)); return; }
    std::vector<float> r1(static_cast<size_t>(D)), r2(static_cast<size_t>(D));
    make_rht_signs(D, seed, r1.data(), r2.data());
    const int workers = detect_worker_threads(max_threads);
    const int n_tasks = (workers <= 1 || static_cast<uint64_t>(N)*D < (1ULL << 17)) ? 1 : std::min(workers, std::max(1, N / 64));
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int r0 = (tid * N) / n_tasks, r1_i = ((tid + 1) * N) / n_tasks;
        std::vector<float> tmp(static_cast<size_t>(D));
        for (int row = r0; row < r1_i; ++row) {
            const float* s = in_f32 + static_cast<size_t>(row) * D;
            float* d = out_f32 + static_cast<size_t>(row) * D;
            if (inverse) rht_inverse_row(s, r1.data(), r2.data(), D, blk, tmp.data(), d);
            else rht_forward_row(s, r1.data(), r2.data(), D, blk, tmp.data(), d);
        }
    });
}

void fast_cpu_pq4d_c16_pack_blocks(
    const uint8_t* __restrict__ codes_u8, int N, int n_bytes, int max_threads, uint8_t* __restrict__ packed_blocks
) {
    if (N <= 0 || n_bytes <= 0) return;
    const int n_blocks = (N + 31) / 32;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const int workers = detect_worker_threads(max_threads);
    const int n_tasks = (workers <= 1 || static_cast<uint64_t>(N)*n_bytes < (1ULL << 19)) ? 1 : std::min(workers, std::max(1, n_blocks / 16));
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int b0 = (tid * n_blocks) / n_tasks, b1 = ((tid + 1) * n_blocks) / n_tasks;
        for (int blk = b0; blk < b1; ++blk) {
            const int d_base = blk * 32;
            uint8_t* dst = packed_blocks + static_cast<size_t>(blk) * blk_stride;
            if (d_base + 32 <= N) {
                int m = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
                for (; m + 16 <= n_bytes; m += 16) {
                    neon_transpose_16x16_u8(codes_u8 + static_cast<size_t>(d_base)*n_bytes + m, static_cast<size_t>(n_bytes), dst + static_cast<size_t>(m)*32, 32);
                    neon_transpose_16x16_u8(codes_u8 + static_cast<size_t>(d_base+16)*n_bytes + m, static_cast<size_t>(n_bytes), dst + static_cast<size_t>(m)*32 + 16, 32);
                }
#endif
                for (; m < n_bytes; ++m) {
                    uint8_t* dm = dst + static_cast<size_t>(m)*32;
                    for (int j = 0; j < 32; ++j) dm[j] = codes_u8[static_cast<size_t>(d_base+j)*n_bytes + m];
                }
            } else {
                const int valid = N - d_base;
                for (int m = 0; m < n_bytes; ++m) {
                    uint8_t* dm = dst + static_cast<size_t>(m)*32;
                    for (int j = 0; j < valid; ++j) dm[j] = codes_u8[static_cast<size_t>(d_base+j)*n_bytes + m];
                    for (int j = valid; j < 32; ++j) dm[j] = 0u;
                }
            }
        }
    });
}

void fast_cpu_pq4d_c16_scores(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16, int Q, int N, int D, int lut_bits, int max_threads,
    float* __restrict__ out_scores
) {
    if (lut_bits == 6) pq4d_c16_scores_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
    else if (lut_bits == 7) pq4d_c16_scores_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
    else pq4d_c16_scores_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
}

void fast_cpu_pq4d_c16_topk(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, int Q, int N, int D, int top_k, int lut_bits, int polish_extra, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (lut_bits == 6) pq4d_c16_topk_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, Q, N, D, top_k, polish_extra, max_threads, out_indices, out_scores);
    else if (lut_bits == 7) pq4d_c16_topk_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, Q, N, D, top_k, polish_extra, max_threads, out_indices, out_scores);
    else pq4d_c16_topk_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, Q, N, D, top_k, polish_extra, max_threads, out_indices, out_scores);
}

void fast_cpu_pq4d_c16_maxsim_scores(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int lut_bits, int polish_top_r, int max_threads,
    float* __restrict__ out_doc_scores
) {
    if (lut_bits == 6) pq4d_c16_maxsim_scores_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, polish_top_r, max_threads, out_doc_scores);
    else if (lut_bits == 7) pq4d_c16_maxsim_scores_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, polish_top_r, max_threads, out_doc_scores);
    else pq4d_c16_maxsim_scores_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, polish_top_r, max_threads, out_doc_scores);
}

void fast_cpu_gw1b_4bq_scores(
    const uint8_t* __restrict__ q_planes_u8, const float* __restrict__ q_delta, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int max_threads, float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    const int n_bytes = D / 8;
    const float scale_c = static_cast<float>(std::sqrt(FS_PI / 2.0) / std::sqrt(static_cast<double>(D)));
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : std::min(workers, std::max(1, N / 1024));
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        constexpr int D_SLAB = 4096;
        for (int ds = d0; ds < d1; ds += D_SLAB) {
            const int de = std::min(d1, ds + D_SLAB);
            for (int qi = 0; qi < Q; ++qi) {
                const uint8_t* qb = q_planes_u8 + static_cast<size_t>(qi)*4*n_bytes;
                const float qm = scale_c * q_delta[qi], qc = q_const[qi];
                float* out_q = out_scores + static_cast<size_t>(qi)*N;
                for (int di = ds; di < de; ++di) {
                    uint32_t h4[4];
                    gw1b_4bq_hamming4_1d_kernel(qb, qb+n_bytes, qb+2*n_bytes, qb+3*n_bytes, d_bits_u8 + static_cast<size_t>(di)*n_bytes, n_bytes, h4);
                    const int32_t acc = 15*D - 2*static_cast<int32_t>(h4[0] + (h4[1]<<1) + (h4[2]<<2) + (h4[3]<<3));
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    out_q[di] = qc + qm * static_cast<float>(acc) * d_rn - 0.5f * d_rn * d_rn;
                }
            }
        }
    });
}

void fast_cpu_gw1b_4bq_topk(
    const uint8_t* __restrict__ q_planes_u8, const float* __restrict__ q_delta, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int top_k, int max_threads, int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (N <= 0) {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
        return;
    }
    const int eff_k = std::min(top_k, N), n_bytes = D / 8;
    const float scale_c = static_cast<float>(std::sqrt(FS_PI / 2.0) / std::sqrt(static_cast<double>(D)));
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : std::min(workers, std::max(1, N / 1024));
    std::vector<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    std::vector<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid*Q)*eff_k;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid*Q);
        for (int qi = 0; qi < Q; ++qi) {
            FlatTopK h; h.init(tbuf + static_cast<size_t>(qi)*eff_k, eff_k);
            const uint8_t* qb = q_planes_u8 + static_cast<size_t>(qi)*4*n_bytes;
            const float qm = scale_c * q_delta[qi], qc = q_const[qi];
            for (int di = d0; di < d1; ++di) {
                uint32_t h4[4];
                gw1b_4bq_hamming4_1d_kernel(qb, qb+n_bytes, qb+2*n_bytes, qb+3*n_bytes, d_bits_u8 + static_cast<size_t>(di)*n_bytes, n_bytes, h4);
                const int32_t acc = 15*D - 2*static_cast<int32_t>(h4[0] + (h4[1]<<1) + (h4[2]<<2) + (h4[3]<<3));
                const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                const float sc = qc + qm * static_cast<float>(acc) * d_rn - 0.5f * d_rn * d_rn;
                if (h.size < h.cap || sc > h.thresh) h.push(sc, di);
            }
            tsz[qi] = h.size;
        }
    });

    std::vector<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid*Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid*Q + qi)*eff_k;
            merged.insert(merged.end(), src, src + sz);
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

void fast_cpu_nf4_quantize(
    const float* __restrict__ vecs_f32, int N, int D, int use_rht, uint64_t rht_seed, int max_threads,
    uint8_t* __restrict__ out_codes, uint16_t* __restrict__ out_scales,
    uint8_t* __restrict__ out_bin_u8, int bin_bits
) {
    if (N <= 0 || D <= 0) return;
    const int n_bytes = (D + 1) / 2;
    const int blk = use_rht ? resolve_rht_block_size(D) : 1;
    std::vector<float> r1, r2;
    if (blk > 1) { r1.resize(static_cast<size_t>(D)); r2.resize(static_cast<size_t>(D)); make_rht_signs(D, rht_seed, r1.data(), r2.data()); }
    const int bin_bytes = (out_bin_u8 != nullptr && bin_bits > 0) ? ((bin_bits + 7) / 8) : 0;
    const int workers = detect_worker_threads(max_threads);
    const int n_tasks = (workers <= 1 || static_cast<uint64_t>(N)*D < (1ULL << 17)) ? 1 : std::min(workers, std::max(1, N / 256));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int r0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int r1_i = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        std::vector<float> tmp(static_cast<size_t>(D)), rot(static_cast<size_t>(D));
        std::vector<uint8_t> codes_row(static_cast<size_t>(D));
        const float mul = NF4_GAUSS_SCALE / static_cast<float>(std::sqrt(1.0 / static_cast<double>(D)));

        for (int row = r0; row < r1_i; ++row) {
            const float* x = vecs_f32 + static_cast<size_t>(row) * D;
            double x_n2 = 0.0;
            for (int k = 0; k < D; ++k) x_n2 += static_cast<double>(x[k]) * static_cast<double>(x[k]);
            if (x_n2 <= 1e-24) {
                std::memset(out_codes + static_cast<size_t>(row)*n_bytes, 0, static_cast<size_t>(n_bytes));
                out_scales[row] = f32_to_fp16_bits(0.0f);
                if (bin_bytes > 0) std::memset(out_bin_u8 + static_cast<size_t>(row)*bin_bytes, 0, static_cast<size_t>(bin_bytes));
                continue;
            }
            const float inv_norm = static_cast<float>(1.0 / std::sqrt(x_n2));
            for (int k = 0; k < D; ++k) rot[k] = x[k] * inv_norm;
            if (blk > 1) rht_forward_row(rot.data(), r1.data(), r2.data(), D, blk, tmp.data(), rot.data());

            double dot_xv = 0.0, v_n2 = 0.0;
            for (int k = 0; k < D; ++k) {
                const float xn = rot[k];
                const uint8_t c = nf4_quantize_scalar_code(xn * mul);
                codes_row[k] = c;
                const double v = static_cast<double>(NF4_LUT_I8[c]);
                dot_xv += static_cast<double>(xn) * v;
                v_n2 += v * v;
            }
            double s_opt = (v_n2 > 1e-12) ? (dot_xv / v_n2) : 0.0;
            s_opt = std::max(0.0, std::min(65504.0, s_opt));

            uint8_t* dst = out_codes + static_cast<size_t>(row) * n_bytes;
            int k = 0;
            for (; k + 1 < D; k += 2) dst[k >> 1] = static_cast<uint8_t>((codes_row[k] & 0x0Fu) | ((codes_row[k+1] & 0x0Fu) << 4));
            if (k < D) dst[k >> 1] = static_cast<uint8_t>(codes_row[k] & 0x0Fu);
            out_scales[row] = f32_to_fp16_bits(static_cast<float>(s_opt));

            if (bin_bytes > 0) {
                uint8_t* bdst = out_bin_u8 + static_cast<size_t>(row) * bin_bytes;
                std::memset(bdst, 0, static_cast<size_t>(bin_bytes));
                const int lim = std::min(bin_bits, D);
                for (int bi = 0; bi < lim; ++bi) if (rot[bi] > 0.0f) bdst[bi >> 3] |= static_cast<uint8_t>(0x80u >> (bi & 7));
            }
        }
    });
}

void fast_cpu_nf4_scores(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int D, int max_threads, float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    const int n_bytes = (D + 1) / 2;
    std::vector<int8_t> q_eo(static_cast<size_t>(Q) * D);
    prepare_q_eo_i8(q_i8, Q, D, q_eo.data());
    std::vector<float> q_sc(static_cast<size_t>(Q));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (4ULL << 20)) ? 1 : std::min(workers, std::max(1, N / 1024));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        constexpr int D_SLAB = 2048;
        for (int ds = d0; ds < d1; ds += D_SLAB) {
            const int de = std::min(d1, ds + D_SLAB);
            int qi = 0;
            for (; qi + 8 <= Q; qi += 8) {
                const int8_t* q0 = q_eo.data() + static_cast<size_t>(qi+0)*D;
                const int8_t* q1 = q_eo.data() + static_cast<size_t>(qi+1)*D;
                const int8_t* q2 = q_eo.data() + static_cast<size_t>(qi+2)*D;
                const int8_t* q3 = q_eo.data() + static_cast<size_t>(qi+3)*D;
                const int8_t* q4 = q_eo.data() + static_cast<size_t>(qi+4)*D;
                const int8_t* q5 = q_eo.data() + static_cast<size_t>(qi+5)*D;
                const int8_t* q6 = q_eo.data() + static_cast<size_t>(qi+6)*D;
                const int8_t* q7 = q_eo.data() + static_cast<size_t>(qi+7)*D;
                float qs[8]; float* op[8];
                for (int t = 0; t < 8; ++t) { qs[t] = q_sc[qi+t]; op[t] = out_scores + static_cast<size_t>(qi+t)*N; }
                int di = ds;
                for (; di + 2 <= de; di += 2) {
                    int32_t r0[8], r1[8];
                    dot_nf4_8q_2d_sdot(q0, q1, q2, q3, q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, d_nf4 + static_cast<size_t>(di+1)*n_bytes, D, r0, r1);
                    const float s0 = fp16_bits_to_f32(d_sc_u16[di]), s1 = fp16_bits_to_f32(d_sc_u16[di+1]);
                    for (int t = 0; t < 8; ++t) { op[t][di] = static_cast<float>(r0[t]) * (qs[t] * s0); op[t][di+1] = static_cast<float>(r1[t]) * (qs[t] * s1); }
                }
                for (; di < de; ++di) {
                    int32_t d4a[4], d4b[4];
                    dot_nf4_4q_1d(q0, q1, q2, q3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, d4a);
                    dot_nf4_4q_1d(q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, D, d4b);
                    const float dsc = fp16_bits_to_f32(d_sc_u16[di]);
                    for (int t = 0; t < 4; ++t) { op[t][di] = static_cast<float>(d4a[t]) * (qs[t] * dsc); op[t+4][di] = static_cast<float>(d4b[t]) * (qs[t+4] * dsc); }
                }
            }
            for (; qi + 4 <= Q; qi += 4) {
                const int8_t* qr0 = q_eo.data() + static_cast<size_t>(qi+0)*D;
                const int8_t* qr1 = q_eo.data() + static_cast<size_t>(qi+1)*D;
                const int8_t* qr2 = q_eo.data() + static_cast<size_t>(qi+2)*D;
                const int8_t* qr3 = q_eo.data() + static_cast<size_t>(qi+3)*D;
                const float qs0=q_sc[qi+0], qs1=q_sc[qi+1], qs2=q_sc[qi+2], qs3=q_sc[qi+3];
                float* o0=out_scores+static_cast<size_t>(qi+0)*N; float* o1=out_scores+static_cast<size_t>(qi+1)*N;
                float* o2=out_scores+static_cast<size_t>(qi+2)*N; float* o3=out_scores+static_cast<size_t>(qi+3)*N;
                int di = ds;
                for (; di + 2 <= de; di += 2) {
                    int32_t r0[4], r1[4];
                    dot_nf4_4q_2d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, d_nf4 + static_cast<size_t>(di+1)*n_bytes, D, r0, r1);
                    const float s0 = fp16_bits_to_f32(d_sc_u16[di]), s1 = fp16_bits_to_f32(d_sc_u16[di+1]);
                    o0[di]=r0[0]*(qs0*s0); o1[di]=r0[1]*(qs1*s0); o2[di]=r0[2]*(qs2*s0); o3[di]=r0[3]*(qs3*s0);
                    o0[di+1]=r1[0]*(qs0*s1); o1[di+1]=r1[1]*(qs1*s1); o2[di+1]=r1[2]*(qs2*s1); o3[di+1]=r1[3]*(qs3*s1);
                }
                for (; di < de; ++di) {
                    int32_t d4[4];
                    dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, d4);
                    const float dsc = fp16_bits_to_f32(d_sc_u16[di]);
                    o0[di]=d4[0]*(qs0*dsc); o1[di]=d4[1]*(qs1*dsc); o2[di]=d4[2]*(qs2*dsc); o3[di]=d4[3]*(qs3*dsc);
                }
            }
            for (; qi < Q; ++qi) {
                const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D;
                const float qs = q_sc[qi];
                float* o = out_scores + static_cast<size_t>(qi)*N;
                for (int di = ds; di < de; ++di) {
                    o[di] = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes, D))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                }
            }
        }
    });
}

void fast_cpu_nf4_topk(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int D, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (N <= 0) {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
        return;
    }
    const int eff_k = std::min(top_k, N), n_bytes = (D + 1) / 2;
    std::vector<int8_t> q_eo(static_cast<size_t>(Q) * D);
    prepare_q_eo_i8(q_i8, Q, D, q_eo.data());
    std::vector<float> q_sc(static_cast<size_t>(Q));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (4ULL << 20)) ? 1 : std::min(workers, std::max(1, N / 1024));

    std::vector<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    std::vector<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid*Q)*eff_k;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid*Q);
        std::vector<FlatTopK> heaps(static_cast<size_t>(Q));
        for (int qi = 0; qi < Q; ++qi) heaps[qi].init(tbuf + static_cast<size_t>(qi)*eff_k, eff_k);

        constexpr int D_SLAB = 2048;
        for (int ds = d0; ds < d1; ds += D_SLAB) {
            const int de = std::min(d1, ds + D_SLAB);
            int qi = 0;
            for (; qi + 8 <= Q; qi += 8) {
                const int8_t* q0 = q_eo.data() + static_cast<size_t>(qi+0)*D;
                const int8_t* q1 = q_eo.data() + static_cast<size_t>(qi+1)*D;
                const int8_t* q2 = q_eo.data() + static_cast<size_t>(qi+2)*D;
                const int8_t* q3 = q_eo.data() + static_cast<size_t>(qi+3)*D;
                const int8_t* q4 = q_eo.data() + static_cast<size_t>(qi+4)*D;
                const int8_t* q5 = q_eo.data() + static_cast<size_t>(qi+5)*D;
                const int8_t* q6 = q_eo.data() + static_cast<size_t>(qi+6)*D;
                const int8_t* q7 = q_eo.data() + static_cast<size_t>(qi+7)*D;
                float qs[8];
                for (int t = 0; t < 8; ++t) qs[t] = q_sc[qi+t];
                int di = ds;
                for (; di + 2 <= de; di += 2) {
                    int32_t r0[8], r1[8];
                    dot_nf4_8q_2d_sdot(q0, q1, q2, q3, q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, d_nf4 + static_cast<size_t>(di+1)*n_bytes, D, r0, r1);
                    const float s0 = fp16_bits_to_f32(d_sc_u16[di]), s1 = fp16_bits_to_f32(d_sc_u16[di+1]);
                    for (int t = 0; t < 8; ++t) {
                        auto& h = heaps[qi + t];
                        const float sc0 = static_cast<float>(r0[t]) * (qs[t] * s0);
                        if (h.size < h.cap || sc0 > h.thresh) h.push(sc0, di);
                        const float sc1 = static_cast<float>(r1[t]) * (qs[t] * s1);
                        if (h.size < h.cap || sc1 > h.thresh) h.push(sc1, di + 1);
                    }
                }
                for (; di < de; ++di) {
                    int32_t d4a[4], d4b[4];
                    dot_nf4_4q_1d(q0, q1, q2, q3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, d4a);
                    dot_nf4_4q_1d(q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, D, d4b);
                    const float dsc = fp16_bits_to_f32(d_sc_u16[di]);
                    for (int t = 0; t < 4; ++t) {
                        const float sca = static_cast<float>(d4a[t]) * (qs[t] * dsc);
                        if (heaps[qi+t].size < heaps[qi+t].cap || sca > heaps[qi+t].thresh) heaps[qi+t].push(sca, di);
                        const float scb = static_cast<float>(d4b[t]) * (qs[t+4] * dsc);
                        if (heaps[qi+t+4].size < heaps[qi+t+4].cap || scb > heaps[qi+t+4].thresh) heaps[qi+t+4].push(scb, di);
                    }
                }
            }
            for (; qi + 4 <= Q; qi += 4) {
                const int8_t* qr0 = q_eo.data() + static_cast<size_t>(qi+0)*D;
                const int8_t* qr1 = q_eo.data() + static_cast<size_t>(qi+1)*D;
                const int8_t* qr2 = q_eo.data() + static_cast<size_t>(qi+2)*D;
                const int8_t* qr3 = q_eo.data() + static_cast<size_t>(qi+3)*D;
                const float qs0=q_sc[qi+0], qs1=q_sc[qi+1], qs2=q_sc[qi+2], qs3=q_sc[qi+3];
                auto& h0=heaps[qi+0]; auto& h1=heaps[qi+1]; auto& h2=heaps[qi+2]; auto& h3=heaps[qi+3];
                int di = ds;
                for (; di + 2 <= de; di += 2) {
                    int32_t r0[4], r1[4];
                    dot_nf4_4q_2d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, d_nf4 + static_cast<size_t>(di+1)*n_bytes, D, r0, r1);
                    const float dsc0 = fp16_bits_to_f32(d_sc_u16[di]), dsc1 = fp16_bits_to_f32(d_sc_u16[di+1]);
                    float s0=r0[0]*(qs0*dsc0), s1=r0[1]*(qs1*dsc0), s2=r0[2]*(qs2*dsc0), s3=r0[3]*(qs3*dsc0);
                    if (h0.size < h0.cap || s0 > h0.thresh) h0.push(s0, di);
                    if (h1.size < h1.cap || s1 > h1.thresh) h1.push(s1, di);
                    if (h2.size < h2.cap || s2 > h2.thresh) h2.push(s2, di);
                    if (h3.size < h3.cap || s3 > h3.thresh) h3.push(s3, di);
                    s0=r1[0]*(qs0*dsc1); s1=r1[1]*(qs1*dsc1); s2=r1[2]*(qs2*dsc1); s3=r1[3]*(qs3*dsc1);
                    if (h0.size < h0.cap || s0 > h0.thresh) h0.push(s0, di+1);
                    if (h1.size < h1.cap || s1 > h1.thresh) h1.push(s1, di+1);
                    if (h2.size < h2.cap || s2 > h2.thresh) h2.push(s2, di+1);
                    if (h3.size < h3.cap || s3 > h3.thresh) h3.push(s3, di+1);
                }
                for (; di < de; ++di) {
                    int32_t d4[4];
                    dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, d4);
                    const float dsc = fp16_bits_to_f32(d_sc_u16[di]);
                    float s0=d4[0]*(qs0*dsc), s1=d4[1]*(qs1*dsc), s2=d4[2]*(qs2*dsc), s3=d4[3]*(qs3*dsc);
                    if (h0.size < h0.cap || s0 > h0.thresh) h0.push(s0, di);
                    if (h1.size < h1.cap || s1 > h1.thresh) h1.push(s1, di);
                    if (h2.size < h2.cap || s2 > h2.thresh) h2.push(s2, di);
                    if (h3.size < h3.cap || s3 > h3.thresh) h3.push(s3, di);
                }
            }
            for (; qi < Q; ++qi) {
                const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D;
                const float qs = q_sc[qi];
                auto& h = heaps[qi];
                for (int di = ds; di < de; ++di) {
                    const float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes, D))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                    if (h.size < h.cap || sc > h.thresh) h.push(sc, di);
                }
            }
        }
        for (int qi = 0; qi < Q; ++qi) tsz[qi] = heaps[qi].size;
    });

    if (n_tasks == 1) {
        for (int qi = 0; qi < Q; ++qi) {
            topk_finalize_buf(flat_heaps.data() + static_cast<size_t>(qi)*eff_k, heap_sizes[qi], eff_k, top_k,
                              out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
        }
        return;
    }
    std::vector<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid*Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid*Q + qi)*eff_k;
            merged.insert(merged.end(), src, src + sz);
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

void fast_cpu_binary_topr_rerank_nf4(
    const uint8_t* __restrict__ q_bits, const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits, const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int n_bytes_bin, int D_rerank, int top_r, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (N <= 0) {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
        return;
    }
    const int eff_r = std::min(std::max(top_k, top_r), N);
    const int eff_k = std::min(top_k, eff_r);
    const int n_bytes_nf4 = (D_rerank + 1) / 2;
    const int hist_len = std::max(1, n_bytes_bin * 8) + 1;

    if (eff_r >= N) {
        fast_cpu_nf4_topk(q_i8, q_sc_u16, d_nf4, d_sc_u16, Q, N, D_rerank, top_k, max_threads, out_indices, out_scores);
        return;
    }

    std::vector<int8_t> q_eo(static_cast<size_t>(Q) * D_rerank);
    prepare_q_eo_i8(q_i8, Q, D_rerank, q_eo.data());
    std::vector<float> q_sc(static_cast<size_t>(Q));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(std::max(1, n_bytes_bin));

    if (workers > 1 && Q >= workers && work >= (1ULL << 20)) {
        const int n_tasks = std::min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks, q1 = ((tid + 1) * Q) / n_tasks;
            std::vector<uint16_t> d4_buf(static_cast<size_t>(4) * N);
            std::vector<int> hists(static_cast<size_t>(4) * hist_len);
            std::vector<ScoreId> cand_heap;
            cand_heap.reserve(static_cast<size_t>(eff_k));

            int qi = q0;
            for (; qi + 4 <= q1; qi += 4) {
                std::fill(hists.begin(), hists.end(), 0);
                const uint8_t* qb0=q_bits+static_cast<size_t>(qi+0)*n_bytes_bin;
                const uint8_t* qb1=q_bits+static_cast<size_t>(qi+1)*n_bytes_bin;
                const uint8_t* qb2=q_bits+static_cast<size_t>(qi+2)*n_bytes_bin;
                const uint8_t* qb3=q_bits+static_cast<size_t>(qi+3)*n_bytes_bin;
                uint16_t* o0=d4_buf.data()+0*N; uint16_t* o1=d4_buf.data()+1*N;
                uint16_t* o2=d4_buf.data()+2*N; uint16_t* o3=d4_buf.data()+3*N;
                int* h0=hists.data()+0*hist_len; int* h1=hists.data()+1*hist_len;
                int* h2=hists.data()+2*hist_len; int* h3=hists.data()+3*hist_len;
                for (int di = 0; di < N; ++di) {
                    uint16_t d4[4];
                    hamming_distance_4q_1d(qb0, qb1, qb2, qb3, d_bits + static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin, d4);
                    o0[di]=d4[0]; h0[d4[0]]+=1; o1[di]=d4[1]; h1[d4[1]]+=1;
                    o2[di]=d4[2]; h2[d4[2]]+=1; o3[di]=d4[3]; h3[d4[3]]+=1;
                }
                for (int t = 0; t < 4; ++t) {
                    int rem = 0;
                    const uint16_t cut = static_cast<uint16_t>(find_hist_cutoff(hists.data()+t*hist_len, hist_len, eff_r, rem));
                    const uint16_t* dst = d4_buf.data() + static_cast<size_t>(t)*N;
                    const int8_t* qr = q_eo.data() + static_cast<size_t>(qi+t)*D_rerank;
                    const float qs = q_sc[qi+t];
                    cand_heap.clear();
                    for (int di = 0; di < N; ++di) {
                        uint16_t d = dst[di];
                        if (d < cut || (d == cut && rem > 0)) {
                            if (d == cut) --rem;
                            float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes_nf4, D_rerank))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                            topk_push(cand_heap, eff_k, sc, di);
                        }
                    }
                    topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                                      out_indices+static_cast<size_t>(qi+t)*top_k, out_scores+static_cast<size_t>(qi+t)*top_k);
                }
            }
            for (; qi < q1; ++qi) {
                int* h0 = hists.data(); std::fill(h0, h0 + hist_len, 0);
                const uint8_t* qb = q_bits + static_cast<size_t>(qi)*n_bytes_bin;
                uint16_t* o0 = d4_buf.data();
                for (int di = 0; di < N; ++di) {
                    uint16_t d = static_cast<uint16_t>(hamming_distance(qb, d_bits+static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin));
                    o0[di] = d; h0[d] += 1;
                }
                int rem = 0;
                const uint16_t cut = static_cast<uint16_t>(find_hist_cutoff(h0, hist_len, eff_r, rem));
                const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D_rerank;
                const float qs = q_sc[qi];
                cand_heap.clear();
                for (int di = 0; di < N; ++di) {
                    uint16_t d = o0[di];
                    if (d < cut || (d == cut && rem > 0)) {
                        if (d == cut) --rem;
                        float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes_nf4, D_rerank))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                        topk_push(cand_heap, eff_k, sc, di);
                    }
                }
                topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                                  out_indices+static_cast<size_t>(qi)*top_k, out_scores+static_cast<size_t>(qi)*top_k);
            }
        });
        return;
    }

    const int n_tasks = (workers <= 1 || work < (1ULL << 20)) ? 1 : std::min(workers, std::max(1, N / 2048));
    std::vector<uint16_t> all_dists(static_cast<size_t>(Q) * N);
    std::vector<int> shard_hists(static_cast<size_t>(n_tasks) * Q * hist_len, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        int qi = 0;
        for (; qi + 4 <= Q; qi += 4) {
            const uint8_t* qb0=q_bits+static_cast<size_t>(qi+0)*n_bytes_bin;
            const uint8_t* qb1=q_bits+static_cast<size_t>(qi+1)*n_bytes_bin;
            const uint8_t* qb2=q_bits+static_cast<size_t>(qi+2)*n_bytes_bin;
            const uint8_t* qb3=q_bits+static_cast<size_t>(qi+3)*n_bytes_bin;
            uint16_t* o0=all_dists.data()+static_cast<size_t>(qi+0)*N; uint16_t* o1=all_dists.data()+static_cast<size_t>(qi+1)*N;
            uint16_t* o2=all_dists.data()+static_cast<size_t>(qi+2)*N; uint16_t* o3=all_dists.data()+static_cast<size_t>(qi+3)*N;
            int* h0=shard_hists.data()+static_cast<size_t>((tid*Q+qi+0)*hist_len);
            int* h1=shard_hists.data()+static_cast<size_t>((tid*Q+qi+1)*hist_len);
            int* h2=shard_hists.data()+static_cast<size_t>((tid*Q+qi+2)*hist_len);
            int* h3=shard_hists.data()+static_cast<size_t>((tid*Q+qi+3)*hist_len);
            for (int di = d0; di < d1; ++di) {
                uint16_t d4[4];
                hamming_distance_4q_1d(qb0, qb1, qb2, qb3, d_bits + static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin, d4);
                o0[di]=d4[0]; h0[d4[0]]+=1; o1[di]=d4[1]; h1[d4[1]]+=1;
                o2[di]=d4[2]; h2[d4[2]]+=1; o3[di]=d4[3]; h3[d4[3]]+=1;
            }
        }
        for (; qi < Q; ++qi) {
            const uint8_t* qb = q_bits + static_cast<size_t>(qi)*n_bytes_bin;
            uint16_t* o = all_dists.data() + static_cast<size_t>(qi)*N;
            int* h = shard_hists.data() + static_cast<size_t>((tid*Q+qi)*hist_len);
            for (int di = d0; di < d1; ++di) {
                uint16_t d = static_cast<uint16_t>(hamming_distance(qb, d_bits+static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin));
                o[di] = d; h[d] += 1;
            }
        }
    });

    std::vector<int> cuts(static_cast<size_t>(Q)), rems(static_cast<size_t>(Q)), mh(static_cast<size_t>(hist_len));
    for (int qi = 0; qi < Q; ++qi) {
        for (int b = 0; b < hist_len; ++b) {
            int s = 0;
            for (int tid = 0; tid < n_tasks; ++tid) s += shard_hists[static_cast<size_t>((tid*Q+qi)*hist_len + b)];
            mh[b] = s;
        }
        cuts[qi] = find_hist_cutoff(mh.data(), hist_len, eff_r, rems[qi]);
    }

    // Inline rerank for small Q (only R=256 NF4 dots/q -> ~0.015 ms/q, avoids 2nd barrier!)
    std::vector<ScoreId> cand_heap;
    cand_heap.reserve(static_cast<size_t>(eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        const uint16_t* dst = all_dists.data() + static_cast<size_t>(qi)*N;
        const uint16_t cut = static_cast<uint16_t>(cuts[qi]);
        int rem = rems[qi];
        const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D_rerank;
        const float qs = q_sc[qi];
        cand_heap.clear();
        for (int di = 0; di < N; ++di) {
            uint16_t d = dst[di];
            if (d < cut || (d == cut && rem > 0)) {
                if (d == cut) --rem;
                float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes_nf4, D_rerank))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                topk_push(cand_heap, eff_k, sc, di);
            }
        }
        topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                          out_indices+static_cast<size_t>(qi)*top_k, out_scores+static_cast<size_t>(qi)*top_k);
    }
}

void fast_cpu_nf4_doc_topk(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q, int num_docs, int D, int agg_mode, float hybrid_alpha, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0) {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
        return;
    }
    const int eff_k = std::min(top_k, num_docs), W = doc_offsets[num_docs], n_bytes = (D + 1) / 2;
    std::vector<int8_t> q_eo(static_cast<size_t>(Q) * D);
    prepare_q_eo_i8(q_i8, Q, D, q_eo.data());
    std::vector<float> q_sc(static_cast<size_t>(Q));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) { int nw = doc_offsets[doc+1] - doc_offsets[doc]; if (nw > max_win_doc) max_win_doc = nw; }
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(std::max(1, W)) * static_cast<uint64_t>(std::max(1, n_bytes));
    const int n_tasks = (workers <= 1 || work < (4ULL << 20)) ? 1 : std::min(workers, std::max(1, num_docs / 128));

    std::vector<int> doc_splits(static_cast<size_t>(n_tasks + 1), 0);
    doc_splits[n_tasks] = num_docs;
    for (int t = 1; t < n_tasks; ++t) {
        const int target_w = static_cast<int>((static_cast<int64_t>(t)*W)/n_tasks);
        const int32_t* it = std::lower_bound(doc_offsets, doc_offsets + num_docs + 1, target_w);
        doc_splits[t] = std::max(doc_splits[t-1], std::min(static_cast<int>(it - doc_offsets), num_docs));
    }

    std::vector<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    std::vector<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = doc_splits[tid], d1 = doc_splits[tid + 1];
        if (d0 >= d1) return;
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid*Q)*eff_k;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid*Q);
        std::vector<float> win_buf[4];
        for (int b = 0; b < 4; ++b) win_buf[b].resize(static_cast<size_t>(max_win_doc));

        int qi = 0;
        for (; qi + 4 <= Q; qi += 4) {
            FlatTopK h0, h1, h2, h3;
            h0.init(tbuf+static_cast<size_t>(qi+0)*eff_k, eff_k); h1.init(tbuf+static_cast<size_t>(qi+1)*eff_k, eff_k);
            h2.init(tbuf+static_cast<size_t>(qi+2)*eff_k, eff_k); h3.init(tbuf+static_cast<size_t>(qi+3)*eff_k, eff_k);
            const int8_t* qr0=q_eo.data()+static_cast<size_t>(qi+0)*D; const int8_t* qr1=q_eo.data()+static_cast<size_t>(qi+1)*D;
            const int8_t* qr2=q_eo.data()+static_cast<size_t>(qi+2)*D; const int8_t* qr3=q_eo.data()+static_cast<size_t>(qi+3)*D;
            const float qs0=q_sc[qi+0], qs1=q_sc[qi+1], qs2=q_sc[qi+2], qs3=q_sc[qi+3];
            for (int doc = d0; doc < d1; ++doc) {
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc+1], nw = w1 - w0;
                if (nw <= 0) { h0.push(-1e30f,doc); h1.push(-1e30f,doc); h2.push(-1e30f,doc); h3.push(-1e30f,doc); continue; }
                if (agg_mode == 0) {
                    float m0=-1e30f, m1=-1e30f, m2=-1e30f, m3=-1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(wi)*n_bytes, D, d4);
                        const float ds = fp16_bits_to_f32(d_sc_u16[wi]);
                        m0=std::max(m0,d4[0]*(qs0*ds)); m1=std::max(m1,d4[1]*(qs1*ds));
                        m2=std::max(m2,d4[2]*(qs2*ds)); m3=std::max(m3,d4[3]*(qs3*ds));
                    }
                    h0.push(m0,doc); h1.push(m1,doc); h2.push(m2,doc); h3.push(m3,doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(wi)*n_bytes, D, d4);
                        const float ds = fp16_bits_to_f32(d_sc_u16[wi]);
                        const int loc = wi - w0;
                        win_buf[0][loc]=d4[0]*(qs0*ds); win_buf[1][loc]=d4[1]*(qs1*ds);
                        win_buf[2][loc]=d4[2]*(qs2*ds); win_buf[3][loc]=d4[3]*(qs3*ds);
                    }
                    h0.push(reduce_window_scores(win_buf[0].data(), nw, agg_mode, hybrid_alpha), doc);
                    h1.push(reduce_window_scores(win_buf[1].data(), nw, agg_mode, hybrid_alpha), doc);
                    h2.push(reduce_window_scores(win_buf[2].data(), nw, agg_mode, hybrid_alpha), doc);
                    h3.push(reduce_window_scores(win_buf[3].data(), nw, agg_mode, hybrid_alpha), doc);
                }
            }
            tsz[qi+0]=h0.size; tsz[qi+1]=h1.size; tsz[qi+2]=h2.size; tsz[qi+3]=h3.size;
        }
        for (; qi < Q; ++qi) {
            FlatTopK h; h.init(tbuf + static_cast<size_t>(qi)*eff_k, eff_k);
            const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D;
            const float qs = q_sc[qi];
            for (int doc = d0; doc < d1; ++doc) {
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc+1], nw = w1 - w0;
                if (nw <= 0) { h.push(-1e30f, doc); continue; }
                if (agg_mode == 0) {
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes, D))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                        if (sc > mx) mx = sc;
                    }
                    h.push(mx, doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        win_buf[0][wi - w0] = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes, D))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                    }
                    h.push(reduce_window_scores(win_buf[0].data(), nw, agg_mode, hybrid_alpha), doc);
                }
            }
            tsz[qi] = h.size;
        }
    });

    std::vector<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid*Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid*Q + qi)*eff_k;
            merged.insert(merged.end(), src, src + sz);
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

void fast_cpu_binary_doc_rerank_nf4(
    const uint8_t* __restrict__ q_bits, const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits, const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets, const int32_t* __restrict__ window_to_doc,
    int Q, int num_docs, int num_windows, int n_bytes_bin, int D_rerank,
    int win_top_r, int agg_mode, float hybrid_alpha, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0 || num_windows <= 0) {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
        return;
    }
    const int eff_wr = std::min(std::max(1, win_top_r), num_windows), eff_k = std::min(top_k, num_docs);
    const int n_bytes_nf4 = (D_rerank + 1) / 2, hist_len = std::max(1, n_bytes_bin * 8) + 1;

    std::vector<int8_t> q_eo(static_cast<size_t>(Q) * D_rerank);
    prepare_q_eo_i8(q_i8, Q, D_rerank, q_eo.data());
    std::vector<float> q_sc(static_cast<size_t>(Q));
    for (int qi = 0; qi < Q; ++qi) q_sc[qi] = fp16_bits_to_f32(q_sc_u16[qi]);

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) { int nw = doc_offsets[doc+1] - doc_offsets[doc]; if (nw > max_win_doc) max_win_doc = nw; }
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(num_windows) * static_cast<uint64_t>(std::max(1, n_bytes_bin));
    const int n_tasks = (workers <= 1 || work < (1ULL << 20)) ? 1 : std::min(workers, std::max(1, num_windows / 2048));

    std::vector<uint16_t> dists(static_cast<size_t>(num_windows));
    std::vector<int> shard_hists(static_cast<size_t>(n_tasks * hist_len)), merged_hist(static_cast<size_t>(hist_len));
    std::vector<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
    std::vector<int32_t> cand_docs; cand_docs.reserve(static_cast<size_t>(eff_wr));
    std::vector<float> win_buf(static_cast<size_t>(max_win_doc));
    std::vector<ScoreId> cand_heap; cand_heap.reserve(static_cast<size_t>(eff_k));

    for (int qi = 0; qi < Q; ++qi) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes_bin;
        std::fill(shard_hists.begin(), shard_hists.end(), 0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int w0 = static_cast<int>((static_cast<int64_t>(tid)*num_windows)/n_tasks);
            const int w1 = static_cast<int>((static_cast<int64_t>(tid+1)*num_windows)/n_tasks);
            int* h = shard_hists.data() + static_cast<size_t>(tid)*hist_len;
            for (int wi = w0; wi < w1; ++wi) {
                uint16_t d = static_cast<uint16_t>(hamming_distance(qb, d_bits+static_cast<size_t>(wi)*n_bytes_bin, n_bytes_bin));
                dists[wi] = d; h[d] += 1;
            }
        });
        for (int b = 0; b < hist_len; ++b) {
            int s = 0;
            for (int tid = 0; tid < n_tasks; ++tid) s += shard_hists[static_cast<size_t>(tid*hist_len + b)];
            merged_hist[b] = s;
        }
        int rem_eq = 0;
        const uint16_t cut_u = static_cast<uint16_t>(find_hist_cutoff(merged_hist.data(), hist_len, eff_wr, rem_eq));
        cand_docs.clear();
        for (int wi = 0; wi < num_windows; ++wi) {
            uint16_t d = dists[wi];
            bool take = (d < cut_u) || (d == cut_u && rem_eq > 0);
            if (d == cut_u && take) --rem_eq;
            if (take) {
                int32_t doc = window_to_doc[wi];
                if (doc >= 0 && doc < num_docs && !seen_doc[doc]) { seen_doc[doc] = 1u; cand_docs.push_back(doc); }
            }
        }
        const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D_rerank;
        const float qs = q_sc[qi];
        cand_heap.clear();
        for (int32_t doc : cand_docs) {
            seen_doc[doc] = 0u;
            const int w0 = doc_offsets[doc], w1 = doc_offsets[doc+1], nw = w1 - w0;
            if (nw <= 0) { topk_push(cand_heap, eff_k, -1e30f, doc); continue; }
            if (agg_mode == 0) {
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes_nf4, D_rerank))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                    if (sc > mx) mx = sc;
                }
                topk_push(cand_heap, eff_k, mx, doc);
            } else {
                for (int wi = w0; wi < w1; ++wi) {
                    win_buf[wi-w0] = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes_nf4, D_rerank))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                }
                topk_push(cand_heap, eff_k, reduce_window_scores(win_buf.data(), nw, agg_mode, hybrid_alpha), doc);
            }
        }
        topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}


} // extern "C"
"""

_BM25_CPP_SOURCE = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

namespace {

static int detect_worker_threads(int max_hint) {
    if (max_hint == 1) return 1;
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
    if (max_hint > 0 && max_hint < threads) threads = max_hint;
    return std::max(1, std::min(threads, 64));
}

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
#if defined(__APPLE__)
    struct Ctx { Fn* fp; } ctx{&fn};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        [](void* raw, size_t idx) { (*static_cast<Ctx*>(raw)->fp)(static_cast<int>(idx)); }
    );
#else
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_tasks - 1));
    for (int t = 1; t < n_tasks; ++t) workers.emplace_back([&, t]() { fn(t); });
    fn(0);
    for (auto& w : workers) w.join();
#endif
}

struct Hit { float score; int32_t id; };

static inline bool is_better(float sa, int32_t ia, float sb, int32_t ib) {
    if (sa != sb) return sa > sb;
    return ia < ib;
}

struct HitWorse {
    bool operator()(const Hit& a, const Hit& b) const {
        return is_better(a.score, a.id, b.score, b.id);
    }
};

static inline void topk_push(std::vector<Hit>& heap, int eff_k, float score, int32_t id) {
    if (eff_k <= 0) return;
    if (static_cast<int>(heap.size()) < eff_k) {
        heap.push_back(Hit{score, id});
        std::push_heap(heap.begin(), heap.end(), HitWorse{});
    } else if (is_better(score, id, heap[0].score, heap[0].id)) {
        std::pop_heap(heap.begin(), heap.end(), HitWorse{});
        heap.back() = Hit{score, id};
        std::push_heap(heap.begin(), heap.end(), HitWorse{});
    }
}

static inline float reduce_windows(
    const float* __restrict__ acc,
    int w0,
    int w1,
    int agg_mode,
    float hybrid_alpha
) {
    const int nw = w1 - w0;
    if (nw <= 0) return -1e30f;
    if (agg_mode == 0) {
        float mx = acc[w0];
        for (int wi = w0 + 1; wi < w1; ++wi) {
            if (acc[wi] > mx) mx = acc[wi];
        }
        return mx;
    }
    if (agg_mode == 3) {
        float sum = 0.0f;
        for (int wi = w0; wi < w1; ++wi) sum += acc[wi];
        return sum / static_cast<float>(nw);
    }
    if (agg_mode == 1) {
        float mx = acc[w0], sum = acc[w0];
        for (int wi = w0 + 1; wi < w1; ++wi) {
            float v = acc[wi];
            if (v > mx) mx = v;
            sum += v;
        }
        return hybrid_alpha * mx + (1.0f - hybrid_alpha) * (sum / static_cast<float>(nw));
    }
    if (nw == 1) return acc[w0];
    float m1 = acc[w0], m2 = acc[w0 + 1];
    if (m2 > m1) std::swap(m1, m2);
    for (int wi = w0 + 2; wi < w1; ++wi) {
        float v = acc[wi];
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    return 0.5f * (m1 + m2);
}

static inline void finalize_topk(
    std::vector<Hit>& heap,
    int eff_k,
    int top_k,
    int32_t* out_idx,
    float* out_sc
) {
    std::sort(heap.begin(), heap.end(), [](const Hit& a, const Hit& b) {
        return is_better(a.score, a.id, b.score, b.id);
    });
    const int n_fill = std::min(eff_k, static_cast<int>(heap.size()));
    for (int i = 0; i < n_fill; ++i) {
        out_idx[i] = heap[i].id;
        out_sc[i] = heap[i].score;
    }
    for (int i = n_fill; i < top_k; ++i) {
        out_idx[i] = -1;
        out_sc[i] = -1e30f;
    }
}

struct PostingCursor {
    const int32_t* docs;
    const float* scores;
    int64_t pos;
    int64_t end;
    int64_t blk_pos;
    int64_t blk_end;
    float tf_weight;
    float max_term_score;
    int32_t cur_doc;
};

static inline void cursor_advance_to(PostingCursor& c, int32_t target, int32_t sentinel_doc) {
    const int32_t* p = c.docs + c.pos;
    const int32_t* e = c.docs + c.end;
    if (c.end - c.pos > 16) p = std::lower_bound(p, e, target);
    else while (p < e && *p < target) ++p;
    c.pos = static_cast<int64_t>(p - c.docs);
    c.cur_doc = (c.pos < c.end) ? c.docs[c.pos] : sentinel_doc;
}

} // namespace

extern "C" {

void fast_cpu_bm25_build_blocks(
    const int64_t* __restrict__ term_offsets,
    const int32_t* __restrict__ posting_doc_ids,
    const float* __restrict__ posting_scores,
    int vocab_size,
    int block_size,
    int64_t* __restrict__ term_blk_offsets,
    int32_t* __restrict__ blk_max_doc,
    float* __restrict__ blk_max_score,
    float* __restrict__ term_max_score
) {
    term_blk_offsets[0] = 0;
    int64_t b_acc = 0;
    for (int tid = 0; tid < vocab_size; ++tid) {
        const int64_t s0 = term_offsets[tid], s1 = term_offsets[tid + 1];
        float t_mx = 0.0f;
        for (int64_t p = s0; p < s1; p += block_size) {
            const int64_t pe = std::min(s1, p + block_size);
            float b_mx = 0.0f;
            for (int64_t x = p; x < pe; ++x) {
                if (posting_scores[x] > b_mx) b_mx = posting_scores[x];
            }
            blk_max_doc[b_acc] = posting_doc_ids[pe - 1];
            blk_max_score[b_acc] = b_mx;
            if (b_mx > t_mx) t_mx = b_mx;
            ++b_acc;
        }
        term_max_score[tid] = t_mx;
        term_blk_offsets[tid + 1] = b_acc;
    }
}

void fast_cpu_bm25_topk(
    const int64_t* __restrict__ term_offsets,
    const int32_t* __restrict__ posting_doc_ids,
    const float* __restrict__ posting_scores,
    const int64_t* __restrict__ term_blk_offsets,
    const int32_t* __restrict__ blk_max_doc,
    const float* __restrict__ blk_max_score,
    const float* __restrict__ term_max_score,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ window_to_doc,
    int num_windows,
    int num_docs,
    int block_size,
    int agg_mode,
    float hybrid_alpha,
    int positive_only,
    int Q,
    const int64_t* __restrict__ q_offsets,
    const int32_t* __restrict__ q_tids,
    const float* __restrict__ q_tfs,
    int top_k,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    (void)block_size;
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0 || num_windows <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
        return;
    }

    const int eff_k = std::min(top_k, num_docs);
    const bool has_blocks = (term_blk_offsets != nullptr && blk_max_doc != nullptr && blk_max_score != nullptr && term_max_score != nullptr && doc_offsets == nullptr);
    const int workers = detect_worker_threads(max_threads);

    auto solve_one_query = [&](
        int qi,
        std::vector<float>& acc,
        std::vector<uint8_t>& seen,
        std::vector<int32_t>& touched,
        std::vector<Hit>& heap,
        std::vector<PostingCursor>& cursors
    ) {
        const int64_t qt0 = q_offsets[qi], qt1 = q_offsets[qi + 1];
        const int n_terms = static_cast<int>(qt1 - qt0);
        heap.clear();

        if (n_terms == 0) {
            int filled = 0;
            if (!positive_only) {
                if (doc_offsets == nullptr) {
                    const int take = std::min(eff_k, num_docs);
                    for (int d = 0; d < take; ++d) {
                        out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                        out_scores[static_cast<size_t>(qi) * top_k + filled] = 0.0f;
                        ++filled;
                    }
                } else {
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (doc_offsets[d + 1] > doc_offsets[d]) {
                            out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                            out_scores[static_cast<size_t>(qi) * top_k + filled] = 0.0f;
                            ++filled;
                        }
                    }
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (doc_offsets[d + 1] <= doc_offsets[d]) {
                            out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                            out_scores[static_cast<size_t>(qi) * top_k + filled] = -1e30f;
                            ++filled;
                        }
                    }
                }
            }
            for (int k = filled; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
            return;
        }

        int64_t total_postings = 0;
        int64_t min_term_postings = static_cast<int64_t>(num_windows) + 1;
        for (int64_t p = qt0; p < qt1; ++p) {
            int32_t tid = q_tids[p];
            int64_t tp = (term_offsets[tid + 1] - term_offsets[tid]);
            total_postings += tp;
            if (tp > 0 && tp < min_term_postings) min_term_postings = tp;
        }

        if (
            has_blocks
            && n_terms >= 2
            && eff_k <= 256
            && total_postings > static_cast<int64_t>(eff_k) * 8
            && min_term_postings <= std::max<int64_t>(1024, num_docs / 16)
            && total_postings <= (static_cast<int64_t>(num_docs) * 3) / 4
        ) {
            cursors.clear();
            const int32_t sentinel = num_windows;
            for (int64_t p = qt0; p < qt1; ++p) {
                int32_t tid = q_tids[p];
                int64_t s0 = term_offsets[tid], s1 = term_offsets[tid + 1];
                if (s1 <= s0) continue;
                float qtf = q_tfs[p];
                PostingCursor c{posting_doc_ids, posting_scores, s0, s1, term_blk_offsets[tid], term_blk_offsets[tid + 1], qtf, qtf * term_max_score[tid], posting_doc_ids[s0]};
                cursors.push_back(c);
            }
            if (cursors.empty()) {
                finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
                return;
            }
            const int m = static_cast<int>(cursors.size());
            std::vector<int> order(static_cast<size_t>(m));
            for (int i = 0; i < m; ++i) order[i] = i;

            while (true) {
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return cursors[a].cur_doc < cursors[b].cur_doc;
                });
                if (cursors[order[0]].cur_doc >= sentinel) break;

                const float threshold = (static_cast<int>(heap.size()) == eff_k && heap[0].score > 0.0f) ? heap[0].score : 0.0f;
                double upper = 0.0;
                int pivot_idx = -1;
                int32_t pivot_doc = sentinel;
                for (int i = 0; i < m; ++i) {
                    const auto& c = cursors[order[i]];
                    if (c.cur_doc >= sentinel) break;
                    upper += static_cast<double>(c.max_term_score);
                    if (upper + 1e-5 >= static_cast<double>(threshold) && threshold > 0.0f) {
                        pivot_idx = i;
                        pivot_doc = c.cur_doc;
                        break;
                    }
                }
                if (threshold == 0.0f) {
                    pivot_idx = 0;
                    pivot_doc = cursors[order[0]].cur_doc;
                }
                if (pivot_idx < 0 || pivot_doc >= sentinel) break;
                while (pivot_idx + 1 < m && cursors[order[pivot_idx + 1]].cur_doc == pivot_doc) ++pivot_idx;

                if (cursors[order[0]].cur_doc == pivot_doc) {
                    if (threshold > 0.0f) {
                        double bm_upper = 0.0;
                        for (int i = 0; i <= pivot_idx; ++i) {
                            PostingCursor& c = cursors[order[i]];
                            while (c.blk_pos < c.blk_end && blk_max_doc[c.blk_pos] < pivot_doc) ++c.blk_pos;
                            if (c.blk_pos < c.blk_end) bm_upper += static_cast<double>(c.tf_weight * blk_max_score[c.blk_pos]);
                        }
                        if (bm_upper + 1e-5 < static_cast<double>(threshold)) {
                            int32_t next_blk_jump = sentinel;
                            for (int i = 0; i <= pivot_idx; ++i) {
                                const auto& c = cursors[order[i]];
                                if (c.blk_pos < c.blk_end && blk_max_doc[c.blk_pos] + 1 < next_blk_jump) next_blk_jump = blk_max_doc[c.blk_pos] + 1;
                            }
                            if (pivot_idx + 1 < m && cursors[order[pivot_idx + 1]].cur_doc < next_blk_jump) next_blk_jump = cursors[order[pivot_idx + 1]].cur_doc;
                            if (next_blk_jump <= pivot_doc) next_blk_jump = pivot_doc + 1;
                            cursor_advance_to(cursors[order[0]], next_blk_jump, sentinel);
                            continue;
                        }
                    }
                    float exact_sc = 0.0f;
                    for (int i = 0; i < m; ++i) {
                        PostingCursor& c = cursors[i];
                        if (c.cur_doc == pivot_doc) {
                            exact_sc += c.tf_weight * c.scores[c.pos];
                            ++c.pos;
                            c.cur_doc = (c.pos < c.end) ? c.docs[c.pos] : sentinel;
                        }
                    }
                    if (!positive_only || exact_sc > 0.0f) topk_push(heap, eff_k, exact_sc, pivot_doc);
                } else {
                    cursor_advance_to(cursors[order[0]], pivot_doc, sentinel);
                }
            }

            if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
                std::vector<uint8_t> in_heap(static_cast<size_t>(std::min(num_docs, eff_k + static_cast<int>(heap.size()) + 16)), 0u);
                std::vector<int32_t> pos_seen;
                for (const auto& h : heap) {
                    if (h.id < static_cast<int32_t>(in_heap.size())) in_heap[h.id] = 1u;
                    else pos_seen.push_back(h.id);
                }
                for (int32_t d = 0; d < num_docs && static_cast<int>(heap.size()) < eff_k; ++d) {
                    if (d < static_cast<int32_t>(in_heap.size())) {
                        if (!in_heap[d]) topk_push(heap, eff_k, 0.0f, d);
                    } else if (std::find(pos_seen.begin(), pos_seen.end(), d) == pos_seen.end()) {
                        topk_push(heap, eff_k, 0.0f, d);
                    }
                }
            }
            finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            return;
        }

        touched.clear();
        for (int64_t p = qt0; p < qt1; ++p) {
            const int32_t tid = q_tids[p];
            const float w = q_tfs[p];
            const int64_t s0 = term_offsets[tid], s1 = term_offsets[tid + 1];
            for (int64_t idx = s0; idx < s1; ++idx) {
                const int32_t wid = posting_doc_ids[idx];
                if (!seen[wid]) {
                    seen[wid] = 1u;
                    touched.push_back(wid);
                    acc[wid] = w * posting_scores[idx];
                } else {
                    acc[wid] += w * posting_scores[idx];
                }
            }
        }

        if (doc_offsets == nullptr) {
            if (positive_only || static_cast<int>(touched.size()) >= eff_k) {
                for (int32_t doc : touched) {
                    float sc = acc[doc];
                    if (!positive_only || sc > 0.0f) topk_push(heap, eff_k, sc, doc);
                }
            }
            if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
                for (int32_t doc : touched) topk_push(heap, eff_k, acc[doc], doc);
                for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                    if (!seen[doc]) topk_push(heap, eff_k, 0.0f, doc);
                }
            }
            for (int32_t wid : touched) { seen[wid] = 0u; acc[wid] = 0.0f; }
            finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            return;
        }

        std::vector<int32_t> cand_docs;
        std::vector<uint8_t> doc_seen(static_cast<size_t>(num_docs), 0u);
        cand_docs.reserve(touched.size());
        for (int32_t wid : touched) {
            int32_t doc = window_to_doc[wid];
            if (doc >= 0 && doc < num_docs && !doc_seen[doc]) {
                doc_seen[doc] = 1u;
                cand_docs.push_back(doc);
            }
        }
        for (int32_t doc : cand_docs) {
            float sc = reduce_windows(acc.data(), doc_offsets[doc], doc_offsets[doc + 1], agg_mode, hybrid_alpha);
            if (!positive_only || sc > 0.0f) topk_push(heap, eff_k, sc, doc);
        }
        if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
            for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                if (!doc_seen[doc] && (doc_offsets[doc + 1] > doc_offsets[doc])) topk_push(heap, eff_k, 0.0f, doc);
            }
            for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                if (!doc_seen[doc] && (doc_offsets[doc + 1] <= doc_offsets[doc])) topk_push(heap, eff_k, -1e30f, doc);
            }
        }
        for (int32_t wid : touched) { seen[wid] = 0u; acc[wid] = 0.0f; }
        finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    };

    if (workers <= 1 || Q < 2 || num_windows < 2048) {
        std::vector<float> acc(static_cast<size_t>(num_windows), 0.0f);
        std::vector<uint8_t> seen(static_cast<size_t>(num_windows), 0u);
        std::vector<int32_t> touched;
        std::vector<Hit> heap;
        std::vector<PostingCursor> cursors;
        touched.reserve(static_cast<size_t>(std::min(num_windows, 4096)));
        heap.reserve(static_cast<size_t>(eff_k));
        for (int qi = 0; qi < Q; ++qi) solve_one_query(qi, acc, seen, touched, heap, cursors);
        return;
    }

    const int n_tasks = std::min(workers, Q);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int q0 = (tid * Q) / n_tasks;
        const int q1 = ((tid + 1) * Q) / n_tasks;
        std::vector<float> acc(static_cast<size_t>(num_windows), 0.0f);
        std::vector<uint8_t> seen(static_cast<size_t>(num_windows), 0u);
        std::vector<int32_t> touched;
        std::vector<Hit> heap;
        std::vector<PostingCursor> cursors;
        touched.reserve(static_cast<size_t>(std::min(num_windows, 4096)));
        heap.reserve(static_cast<size_t>(eff_k));
        for (int qi = q0; qi < q1; ++qi) solve_one_query(qi, acc, seen, touched, heap, cursors);
    });
}

} // extern "C"
"""


def _compile_shared_kernel(kind: str, source: str, mode: str) -> ctypes.CDLL | None:
    cxx = _find_cxx_compiler()
    if not cxx:
        return None
    flags = cpu_compile_flags(mode, shared=True)
    digest = hashlib.sha256((kind + "|" + source + "|" + " ".join(flags)).encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(os.environ.get("FAST_SILICON_CACHE_DIR") or (Path.home() / ".cache" / "fast_silicon"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = cache_dir / f"libfast_{kind}_{mode}_{platform.machine().lower()}_{digest}{ext}"
    if not lib_path.is_file():
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cpp", dir=str(cache_dir), delete=False, encoding="utf-8"
        ) as tf:
            tf.write(source)
            src_path = Path(tf.name)
        tmp_lib = cache_dir / f".tmp_{kind}_{os.getpid()}_{digest}{ext}"
        try:
            subprocess.run([cxx, *flags, str(src_path), "-o", str(tmp_lib)], check=True, capture_output=True, timeout=30)
            os.replace(tmp_lib, lib_path)
        finally:
            src_path.unlink(missing_ok=True)
            tmp_lib.unlink(missing_ok=True)
    return ctypes.CDLL(str(lib_path))


def _bind_retrieval_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_int8_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_cpu_int8_scores.restype = None
    lib.fast_cpu_int8_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_int8_topk.restype = None
    lib.fast_cpu_binary_topr_rerank_int8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_topr_rerank_int8.restype = None
    lib.fast_cpu_int8_doc_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_int8_doc_topk.restype = None
    lib.fast_cpu_binary_doc_rerank_int8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_doc_rerank_int8.restype = None
    lib.fast_cpu_rht_transform.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_rht_transform.restype = None
    lib.fast_cpu_pq4d_c16_pack_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_pack_blocks.restype = None
    lib.fast_cpu_pq4d_c16_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_scores.restype = None
    lib.fast_cpu_pq4d_c16_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_topk.restype = None
    lib.fast_cpu_pq4d_c16_maxsim_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_maxsim_scores.restype = None
    lib.fast_cpu_gw1b_4bq_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_4bq_scores.restype = None
    lib.fast_cpu_gw1b_4bq_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_4bq_topk.restype = None
    lib.fast_cpu_nf4_quantize.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.fast_cpu_nf4_quantize.restype = None
    lib.fast_cpu_nf4_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.fast_cpu_nf4_scores.restype = None
    lib.fast_cpu_nf4_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_nf4_topk.restype = None
    lib.fast_cpu_binary_topr_rerank_nf4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_topr_rerank_nf4.restype = None
    lib.fast_cpu_nf4_doc_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_nf4_doc_topk.restype = None
    lib.fast_cpu_binary_doc_rerank_nf4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_doc_rerank_nf4.restype = None
    return lib


def _bind_bm25_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_bm25_build_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_bm25_build_blocks.restype = None
    lib.fast_cpu_bm25_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_bm25_topk.restype = None
    return lib


def _get_kernel(
    kind: Literal["retrieval", "bm25"],
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    resolved = resolve_cpu_backend(cpu_backend, use_neon=use_neon)
    if resolved == "numpy":
        return "numpy", None
    candidates = [resolved] if resolved == "portable_cpp" else [resolved, "portable_cpp"]
    source = _RETRIEVAL_CPP_SOURCE if kind == "retrieval" else _BM25_CPP_SOURCE
    binder = _bind_retrieval_argtypes if kind == "retrieval" else _bind_bm25_argtypes
    for cand in candidates:
        key = (kind, cand)
        with _LIB_LOCK:
            if key in _LIB_CACHE:
                cached = _LIB_CACHE[key]
                if cached is not None:
                    return cand, cached
                continue
        try:
            lib = _compile_shared_kernel(kind, source, cand)
            bound = binder(lib) if lib is not None else None
        except Exception:
            bound = None
        with _LIB_LOCK:
            _LIB_CACHE[key] = bound
        if bound is not None:
            return cand, bound
    return "numpy", None


def get_cpu_retrieval_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for vector index operations."""
    return _get_kernel("retrieval", cpu_backend=cpu_backend, use_neon=use_neon)


def get_cpu_bm25_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for native CSR / Block-Max WAND BM25."""
    return _get_kernel("bm25", cpu_backend=cpu_backend, use_neon=use_neon)


def _resolve_rht_block_size(dim: int) -> int:
    if dim >= 64 and (dim % 64) == 0:
        return 64
    if dim >= 32 and (dim % 32) == 0:
        return 32
    return 1


def _make_rht_signs_np(dim: int, seed: int) -> tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    mask = 0xFFFFFFFFFFFFFFFF
    st = (int(seed) ^ ((int(dim) * 0x517CC1B727220A95) & mask)) & mask

    def _gen(n: int) -> np.ndarray:
        nonlocal st
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            st = (st + 0x9E3779B97F4A7C15) & mask
            z = st
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            z = z ^ (z >> 31)
            out[i] = 1.0 if (z & 1) else -1.0
        return out

    return _gen(dim), _gen(dim)


def _fwht_blocks_np(x: "np.ndarray", blk: int) -> "np.ndarray":
    import numpy as np

    # x: [N, n_blk, blk]
    y = x.astype(np.float32, copy=True)
    step = 1
    while step < blk:
        y = y.reshape(y.shape[0], y.shape[1], blk // (2 * step), 2, step)
        u = y[:, :, :, 0, :].copy()
        v = y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :] = u + v
        y[:, :, :, 1, :] = u - v
        y = y.reshape(y.shape[0], y.shape[1], blk)
        step <<= 1
    y *= np.float32(1.0 / math.sqrt(float(blk)))
    return y


def rht_transform_cpu(
    vecs: "np.ndarray",
    *,
    seed: int = NF4_DEFAULT_RHT_SEED,
    inverse: bool = False,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Apply deterministic 2-pass block-64/32 orthogonal RHT (`H_blk @ diag(r2) @ P @ H_blk @ diag(r1)`)."""
    import numpy as np

    arr = np.asarray(vecs, dtype=np.float32)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"vecs must be 1D or 2D, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    if n == 0 or dim == 0:
        out = arr.copy()
        return out[0] if was_1d else out

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        out = np.empty_like(arr)
        lib.fast_cpu_rht_transform(
            arr.ctypes.data,
            int(n),
            int(dim),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if inverse else 0,
            int(max_threads),
            out.ctypes.data,
        )
        return out[0] if was_1d else out

    blk = _resolve_rht_block_size(dim)
    if blk <= 1:
        out = arr.copy()
        return out[0] if was_1d else out
    r1, r2 = _make_rht_signs_np(dim, seed)
    n_blk = dim // blk
    if not inverse:
        y = _fwht_blocks_np((arr * r1[None, :]).reshape(n, n_blk, blk), blk)
        y = np.transpose(y, (0, 2, 1)).reshape(n, dim) * r2[None, :]
        y = _fwht_blocks_np(y.reshape(n, n_blk, blk), blk).reshape(n, dim)
    else:
        y = _fwht_blocks_np(arr.reshape(n, n_blk, blk), blk).reshape(n, dim) * r2[None, :]
        y = np.transpose(y.reshape(n, blk, n_blk), (0, 2, 1))
        y = _fwht_blocks_np(y, blk).reshape(n, dim) * r1[None, :]
    out = np.ascontiguousarray(y, dtype=np.float32)
    return out[0] if was_1d else out


def _as_pq4d_codes_u8(codes: "np.ndarray") -> "np.ndarray":
    import numpy as np

    arr = np.asarray(codes)
    if arr.ndim != 2:
        raise ValueError(f"pq4d codes must be 2D, got shape {arr.shape}")
    if arr.dtype == np.uint32:
        c32 = np.ascontiguousarray(arr, dtype=np.uint32)
        return c32.view(np.uint8).reshape(int(c32.shape[0]), int(c32.shape[1]) * 4)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    raise ValueError(f"pq4d codes must have dtype uint32 or uint8, got {arr.dtype}")


def pack_pq4d_c16_fastscan_blocks(
    codes: "np.ndarray",
    *,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Lazily transpose `.vpack v3` `pq4d_c16` `[N, D/32] uint32` (or `[N, D/8] uint8`) into `[ceil(N/32), D/8, 32]` FastScan blocks."""
    import numpy as np

    codes_u8 = _as_pq4d_codes_u8(codes)
    n, n_bytes = int(codes_u8.shape[0]), int(codes_u8.shape[1])
    n_blocks = (n + 31) // 32
    if n == 0 or n_bytes == 0:
        return np.empty((n_blocks, n_bytes, 32), dtype=np.uint8)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        packed = np.empty((n_blocks, n_bytes, 32), dtype=np.uint8)
        lib.fast_cpu_pq4d_c16_pack_blocks(
            codes_u8.ctypes.data, int(n), int(n_bytes), int(max_threads), packed.ctypes.data
        )
        return packed

    pad_n = n_blocks * 32
    if pad_n == n:
        work = codes_u8
    else:
        work = np.zeros((pad_n, n_bytes), dtype=np.uint8)
        work[:n] = codes_u8
    return np.ascontiguousarray(
        work.reshape(n_blocks, 32, n_bytes).transpose(0, 2, 1), dtype=np.uint8
    )


def _unpack_pq4d_fastscan_to_codes_u8_np(packed_blocks: "np.ndarray", num_vectors: int) -> "np.ndarray":
    import numpy as np

    pb = np.asarray(packed_blocks, dtype=np.uint8)
    if num_vectors == 0:
        return np.empty((0, int(pb.shape[1])), dtype=np.uint8)
    return np.ascontiguousarray(
        pb.transpose(0, 2, 1).reshape(-1, int(pb.shape[1]))[:num_vectors], dtype=np.uint8
    )


def _pq4d_c16_score_dense_numpy_ref(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codebook_f32: "np.ndarray",
    codes_u8: "np.ndarray",
    scale_bias_f16: "np.ndarray | None",
) -> "np.ndarray":
    import numpy as np

    q_n, dim = int(q_c_rot.shape[0]), int(q_c_rot.shape[1])
    n_docs = int(codes_u8.shape[0])
    if q_n == 0 or n_docs == 0:
        return np.empty((q_n, n_docs), dtype=np.float32)
    g = dim // 4
    nibbles = np.empty((n_docs, g), dtype=np.uint8)
    nibbles[:, 0::2] = codes_u8 & np.uint8(0x0F)
    nibbles[:, 1::2] = codes_u8 >> np.uint8(4)
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    d_hat = cb[nibbles].reshape(n_docs, dim)
    dots = np.ascontiguousarray(q_c_rot, dtype=np.float32) @ d_hat.T
    qc = np.asarray(q_const, dtype=np.float32)[:, None]
    if scale_bias_f16 is not None:
        sb = np.asarray(scale_bias_f16, dtype=np.float32)
        return np.ascontiguousarray(qc + sb[:, 1][None, :] + dots * sb[:, 0][None, :], dtype=np.float32)
    c_half_n2 = np.float32(0.5) * np.sum(cb * cb, axis=-1)
    bias_leg = -np.sum(c_half_n2[nibbles], axis=-1, dtype=np.float32)[None, :]
    return np.ascontiguousarray(qc + bias_leg + dots, dtype=np.float32)


def pq4d_c16_score_dense_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codebook_f32: "np.ndarray",
    packed_blocks: "np.ndarray",
    scale_bias_f16: "np.ndarray | None" = None,
    *,
    num_vectors: int | None = None,
    lut_bits: int = 6,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Score `[Q, D]` rotated queries against FastScan-packed `.vpack v3` `pq4d_c16` blocks (`[Q, N]` float32)."""
    import numpy as np

    if lut_bits not in (6, 7, 8):
        raise ValueError(f"lut_bits must be 6, 7, or 8, got {lut_bits!r}")
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    pb = np.ascontiguousarray(packed_blocks, dtype=np.uint8)
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 8) != 0:
        raise ValueError(f"pq4d_c16 requires dim > 0 and divisible by 8, got {dim}")
    if pb.ndim != 3 or int(pb.shape[1]) != dim // 8 or int(pb.shape[2]) != 32:
        raise ValueError(f"packed_blocks must have shape [n_blocks, {dim // 8}, 32], got {pb.shape}")
    if scale_bias_f16 is not None:
        sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
        n_vecs = int(sb.shape[0]) if num_vectors is None else int(num_vectors)
        if sb.ndim != 2 or sb.shape != (n_vecs, 2):
            raise ValueError(f"scale_bias_f16 must have shape ({n_vecs}, 2), got {sb.shape}")
        sb_u16 = sb.view(np.uint16)
        sb_ptr = int(sb_u16.ctypes.data) if n_vecs > 0 else 0
    else:
        n_vecs = int(pb.shape[0]) * 32 if num_vectors is None else int(num_vectors)
        sb = None
        sb_u16 = None
        sb_ptr = 0
    if n_vecs < 0 or n_vecs > int(pb.shape[0]) * 32:
        raise ValueError(f"num_vectors={n_vecs} out of range for {pb.shape[0]} packed blocks")
    if q_n == 0 or n_vecs == 0:
        empty = np.empty((q_n, n_vecs), dtype=np.float32)
        return empty[0] if was_1d else empty

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        out = np.empty((q_n, n_vecs), dtype=np.float32)
        lib.fast_cpu_pq4d_c16_scores(
            qr.ctypes.data,
            qc.ctypes.data,
            cb.ctypes.data,
            pb.ctypes.data,
            sb_ptr,
            int(q_n),
            int(n_vecs),
            int(dim),
            int(lut_bits),
            int(max_threads),
            out.ctypes.data,
        )
        return out[0] if was_1d else out

    codes_u8 = _unpack_pq4d_fastscan_to_codes_u8_np(pb, n_vecs)
    out = _pq4d_c16_score_dense_numpy_ref(qr, qc, cb, codes_u8, sb)
    return out[0] if was_1d else out


def pq4d_c16_topk_dense_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codebook_f32: "np.ndarray",
    packed_blocks: "np.ndarray",
    scale_bias_f16: "np.ndarray | None" = None,
    *,
    num_vectors: int | None = None,
    k: int = 10,
    raw_codes: "np.ndarray | None" = None,
    lut_bits: int = 6,
    polish_extra: int = 48,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused NEON/AVX2 FastScan Top-K + exact FP32 polish for `.vpack v3` `pq4d_c16`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if lut_bits not in (6, 7, 8):
        raise ValueError(f"lut_bits must be 6, 7, or 8, got {lut_bits!r}")
    if polish_extra < 0:
        raise ValueError(f"polish_extra must be non-negative, got {polish_extra}")
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    pb = np.ascontiguousarray(packed_blocks, dtype=np.uint8)
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 8) != 0:
        raise ValueError(f"pq4d_c16 requires dim > 0 and divisible by 8, got {dim}")
    if pb.ndim != 3 or int(pb.shape[1]) != dim // 8 or int(pb.shape[2]) != 32:
        raise ValueError(f"packed_blocks must have shape [n_blocks, {dim // 8}, 32], got {pb.shape}")

    raw_u8 = _as_pq4d_codes_u8(raw_codes) if raw_codes is not None else None
    if scale_bias_f16 is not None:
        sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
        n_vecs = int(sb.shape[0]) if num_vectors is None else int(num_vectors)
        if sb.ndim != 2 or sb.shape != (n_vecs, 2):
            raise ValueError(f"scale_bias_f16 must have shape ({n_vecs}, 2), got {sb.shape}")
        sb_u16 = sb.view(np.uint16)
        sb_ptr = int(sb_u16.ctypes.data) if n_vecs > 0 else 0
    else:
        inferred = int(raw_u8.shape[0]) if raw_u8 is not None else int(pb.shape[0]) * 32
        n_vecs = inferred if num_vectors is None else int(num_vectors)
        sb = None
        sb_u16 = None
        sb_ptr = 0
    if raw_u8 is not None and raw_u8.shape != (n_vecs, dim // 8):
        raise ValueError(f"raw_codes byte view must have shape ({n_vecs}, {dim // 8}), got {raw_u8.shape}")
    if q_n == 0 or n_vecs == 0:
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        lib.fast_cpu_pq4d_c16_topk(
            qr.ctypes.data,
            qc.ctypes.data,
            cb.ctypes.data,
            pb.ctypes.data,
            int(raw_u8.ctypes.data) if raw_u8 is not None else 0,
            sb_ptr,
            int(q_n),
            int(n_vecs),
            int(dim),
            int(k),
            int(lut_bits),
            int(polish_extra),
            int(max_threads),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    codes_u8 = raw_u8 if raw_u8 is not None else _unpack_pq4d_fastscan_to_codes_u8_np(pb, n_vecs)
    sc = _pq4d_c16_score_dense_numpy_ref(qr, qc, cb, codes_u8, sb)
    eff_k = min(int(k), n_vecs)
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    all_ids = np.arange(n_vecs, dtype=np.int32)
    for qi in range(q_n):
        order = np.lexsort((all_ids, -sc[qi]))[:eff_k]
        out_i[qi, :eff_k] = order
        out_s[qi, :eff_k] = sc[qi, order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def pq4d_c16_score_maxsim_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codebook_f32: "np.ndarray",
    packed_blocks: "np.ndarray",
    doc_offsets: "np.ndarray",
    scale_bias_f16: "np.ndarray | None" = None,
    *,
    raw_codes: "np.ndarray | None" = None,
    lut_bits: int = 6,
    polish_top_r: int = 64,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Zero-materialization Fused MaxSim scorer over FastScan-packed `.vpack v3` `pq4d_c16` (`[N_docs]` float32)."""
    import numpy as np

    if lut_bits not in (6, 7, 8):
        raise ValueError(f"lut_bits must be 6, 7, or 8, got {lut_bits!r}")
    if polish_top_r < 0:
        raise ValueError(f"polish_top_r must be non-negative, got {polish_top_r}")
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 2D [Q_toks, D], got shape {qr.shape}")
    qc = np.ascontiguousarray(q_const, dtype=np.float32)
    cb = np.ascontiguousarray(codebook_f32, dtype=np.float32)
    pb = np.ascontiguousarray(packed_blocks, dtype=np.uint8)
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    q_toks, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 8) != 0:
        raise ValueError(f"pq4d_c16 requires dim > 0 and divisible by 8, got {dim}")
    if pb.ndim != 3 or int(pb.shape[1]) != dim // 8 or int(pb.shape[2]) != 32:
        raise ValueError(f"packed_blocks must have shape [n_blocks, {dim // 8}, 32], got {pb.shape}")
    if n_toks > int(pb.shape[0]) * 32:
        raise ValueError(f"doc_offsets[-1]={n_toks} exceeds packed_blocks capacity {int(pb.shape[0]) * 32}")
    if n_docs == 0:
        return np.empty((0,), dtype=np.float32)

    raw_u8 = _as_pq4d_codes_u8(raw_codes) if raw_codes is not None else None
    if raw_u8 is not None and raw_u8.shape != (n_toks, dim // 8):
        raise ValueError(f"raw_codes byte view must have shape ({n_toks}, {dim // 8}), got {raw_u8.shape}")
    if scale_bias_f16 is not None:
        sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
        if sb.ndim != 2 or sb.shape != (n_toks, 2):
            raise ValueError(f"scale_bias_f16 must have shape ({n_toks}, 2), got {sb.shape}")
        sb_u16 = sb.view(np.uint16)
        sb_ptr = int(sb_u16.ctypes.data) if n_toks > 0 else 0
    else:
        sb = None
        sb_u16 = None
        sb_ptr = 0

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        out = np.empty((n_docs,), dtype=np.float32)
        lib.fast_cpu_pq4d_c16_maxsim_scores(
            qr.ctypes.data,
            qc.ctypes.data,
            cb.ctypes.data,
            pb.ctypes.data,
            int(raw_u8.ctypes.data) if raw_u8 is not None else 0,
            sb_ptr,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            int(lut_bits),
            int(polish_top_r),
            int(max_threads),
            out.ctypes.data,
        )
        return out

    if q_toks == 0:
        return np.where(np.diff(offs) > 0, np.float32(0.0), np.float32(-1e30)).astype(np.float32)
    if n_toks == 0:
        return np.full((n_docs,), -1e30, dtype=np.float32)
    codes_u8 = raw_u8 if raw_u8 is not None else _unpack_pq4d_fastscan_to_codes_u8_np(pb, n_toks)
    tok_sc = _pq4d_c16_score_dense_numpy_ref(qr, qc, cb, codes_u8, sb)
    out = np.full((n_docs,), -1e30, dtype=np.float32)
    for d in range(n_docs):
        s0, s1 = int(offs[d]), int(offs[d + 1])
        if s1 > s0:
            out[d] = float(np.sum(np.max(tok_sc[:, s0:s1], axis=1)))
    return out


def gw1b_4bq_score_dense_fast(
    q_planes_u32: "np.ndarray",
    q_delta: "np.ndarray",
    q_const: "np.ndarray",
    d_bits_u32: "np.ndarray",
    d_norms_f16: "np.ndarray",
    dim: int,
    *,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Single-pass NEON `vcntq_u8` / AVX2 / `popcnt64` 4-bit RaBitQ asymmetric scorer over `.vpack v3` `gw1b_fwht` (`[Q, N]`)."""
    import numpy as np

    qp = np.ascontiguousarray(q_planes_u32, dtype=np.uint32)
    was_2d = qp.ndim == 2
    if was_2d:
        qp = qp[None, :, :]
    if qp.ndim != 3 or int(qp.shape[1]) != 4:
        raise ValueError(f"q_planes_u32 must have shape [Q, 4, D/32], got {qp.shape}")
    qd = np.ascontiguousarray(np.atleast_1d(q_delta), dtype=np.float32)
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    db = np.ascontiguousarray(d_bits_u32, dtype=np.uint32)
    dn = np.ascontiguousarray(d_norms_f16, dtype=np.float16)
    q_n = int(qp.shape[0])
    n_docs = int(db.shape[0])
    if dim <= 0 or (dim % 32) != 0:
        raise ValueError(f"gw1b_4bq requires dim > 0 and divisible by 32, got {dim}")
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_2d else empty

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qp_u8 = qp.view(np.uint8)
        db_u8 = db.view(np.uint8)
        dn_u16 = dn.view(np.uint16)
        out = np.empty((q_n, n_docs), dtype=np.float32)
        lib.fast_cpu_gw1b_4bq_scores(
            qp_u8.ctypes.data,
            qd.ctypes.data,
            qc.ctypes.data,
            db_u8.ctypes.data,
            dn_u16.ctypes.data,
            int(q_n),
            int(n_docs),
            int(dim),
            int(max_threads),
            out.ctypes.data,
        )
        return out[0] if was_2d else out

    scale_c = np.float32(math.sqrt(math.pi / 2.0) / math.sqrt(float(dim)))
    d_rn = dn.astype(np.float32)
    half_rd2 = np.float32(0.5) * d_rn * d_rn
    bitwise_count = getattr(np, "bitwise_count", None)
    pop_lut = None if bitwise_count is not None else np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    db_bytes = None if bitwise_count is not None else db.view(np.uint8).reshape(n_docs, dim // 8)
    out = np.empty((q_n, n_docs), dtype=np.float32)
    for qi in range(q_n):
        acc = np.zeros((n_docs,), dtype=np.int32)
        for bp in range(4):
            if bitwise_count is not None:
                ham = np.sum(bitwise_count(np.bitwise_xor(db, qp[qi, bp : bp + 1])), axis=-1, dtype=np.int32)
            else:
                assert pop_lut is not None and db_bytes is not None
                qb = qp[qi, bp].view(np.uint8)
                ham = np.sum(pop_lut[np.bitwise_xor(db_bytes, qb[None, :])], axis=-1, dtype=np.int32)
            acc += (1 << bp) * (dim - 2 * ham)
        out[qi] = np.float32(qc[qi]) + (scale_c * np.float32(qd[qi])) * acc.astype(np.float32) * d_rn - half_rd2
    return out[0] if was_2d else out


def gw1b_4bq_topk_dense_fast(
    q_planes_u32: "np.ndarray",
    q_delta: "np.ndarray",
    q_const: "np.ndarray",
    d_bits_u32: "np.ndarray",
    d_norms_f16: "np.ndarray",
    dim: int,
    *,
    k: int = 10,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused Top-K 4-bit RaBitQ asymmetric scorer over `.vpack v3` `gw1b_fwht` (`(indices, scores)`)."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    qp = np.ascontiguousarray(q_planes_u32, dtype=np.uint32)
    was_2d = qp.ndim == 2
    if was_2d:
        qp = qp[None, :, :]
    if qp.ndim != 3 or int(qp.shape[1]) != 4:
        raise ValueError(f"q_planes_u32 must have shape [Q, 4, D/32], got {qp.shape}")
    qd = np.ascontiguousarray(np.atleast_1d(q_delta), dtype=np.float32)
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    db = np.ascontiguousarray(d_bits_u32, dtype=np.uint32)
    dn = np.ascontiguousarray(d_norms_f16, dtype=np.float16)
    q_n = int(qp.shape[0])
    n_docs = int(db.shape[0])
    if dim <= 0 or (dim % 32) != 0:
        raise ValueError(f"gw1b_4bq requires dim > 0 and divisible by 32, got {dim}")
    if q_n == 0 or n_docs == 0:
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_2d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qp_u8 = qp.view(np.uint8)
        db_u8 = db.view(np.uint8)
        dn_u16 = dn.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        lib.fast_cpu_gw1b_4bq_topk(
            qp_u8.ctypes.data,
            qd.ctypes.data,
            qc.ctypes.data,
            db_u8.ctypes.data,
            dn_u16.ctypes.data,
            int(q_n),
            int(n_docs),
            int(dim),
            int(k),
            int(max_threads),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        return (out_i[0], out_s[0]) if was_2d else (out_i, out_s)

    sc = gw1b_4bq_score_dense_fast(
        qp, qd, qc, db, dn, dim, use_neon=False, cpu_backend="numpy", max_threads=max_threads
    )
    eff_k = min(int(k), n_docs)
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    all_ids = np.arange(n_docs, dtype=np.int32)
    for qi in range(q_n):
        order = np.lexsort((all_ids, -sc[qi]))[:eff_k]
        out_i[qi, :eff_k] = order
        out_s[qi, :eff_k] = sc[qi, order]
    return (out_i[0], out_s[0]) if was_2d else (out_i, out_s)


__all__ = [
    "CpuBackendMode",
    "NF4_DEFAULT_RHT_SEED",
    "VALID_CPU_BACKEND_MODES",
    "cpu_compile_flags",
    "detect_cpu_isa",
    "get_cpu_bm25_lib",
    "get_cpu_retrieval_lib",
    "gw1b_4bq_score_dense_fast",
    "gw1b_4bq_topk_dense_fast",
    "pack_pq4d_c16_fastscan_blocks",
    "pq4d_c16_score_dense_fastscan",
    "pq4d_c16_score_maxsim_fastscan",
    "pq4d_c16_topk_dense_fastscan",
    "resolve_cpu_backend",
    "rht_transform_cpu",
]
