"""Cross-platform C++17 retrieval & BM25 kernels for Apple Silicon and Linux/x86_64 CPUs.

Provides granular ISA capability detection (`detect_cpu_isa`), cgroup v1/v2 vCPU quota
detection (`detect_cgroup_cpu_limit`), backend resolution (`resolve_cpu_backend`),
cached JIT-compiled C++17 shared libraries, and a single runtime-dispatched multi-ISA
x86_64 shared library builder (`build_multi_isa_x86_shared_lib`) spanning:
  - ``neon`` (ARMv8.2/8.4-A DotProd ``vdotq_s32`` + 64B NEON Hamming; default on M-series & Graviton)
  - ``neon_i8mm`` (ARMv8.6-A ``vmmlaq_s32`` opt-in; disabled in auto due to permute overhead on M4 Pro)
  - ``avx512`` (x86_64 Ice Lake / Sapphire–Granite Rapids / Zen 4–5: AVX-512 BW+DQ+VL+VNNI+VPOPCNTDQ+FMA+F16C)
  - ``avx512_vnni`` (x86_64 Cascade Lake: AVX-512 BW+DQ+VL+VNNI+FMA+F16C without VPOPCNTDQ)
  - ``avx512_bw`` (x86_64 Skylake-SP: AVX-512 BW+DQ+VL+FMA+F16C without VNNI/VPOPCNTDQ)
  - ``avx2_vnni`` (x86_64 Alder / Raptor / Arrow Lake: AVX2+FMA+F16C+POPCNT + VEX AVX-VNNI)
  - ``avx2`` (x86_64 Haswell–Comet Lake / Zen 1–3: AVX2+POPCNT + FMA/F16C when supported)
  - ``sse42`` (x86_64-v2 older VMs: SSSE3+SSE4.2+POPCNT 128-bit SIMD)
  - ``portable_cpp`` (pure multi-core C++17 scalar + ``popcnt64``, works on any CPU architecture)
  - ``numpy`` (pure Python/NumPy fallback)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np

NF4_DEFAULT_RHT_SEED: int = 2026

CpuBackendMode = Literal[
    "auto",
    "neon_i8mm",
    "neon",
    "avx512",
    "avx512_vnni",
    "avx512_bw",
    "avx2_vnni",
    "avx2",
    "sse42",
    "portable_cpp",
    "numpy",
]
VALID_CPU_BACKEND_MODES: frozenset[str] = frozenset(
    {
        "auto",
        "neon_i8mm",
        "neon",
        "avx512",
        "avx512_vnni",
        "avx512_bw",
        "avx2_vnni",
        "avx2",
        "sse42",
        "portable_cpp",
        "numpy",
    }
)
X86_MULTI_ISA_TIERS: tuple[str, ...] = (
    "portable_cpp",
    "sse42",
    "avx2",
    "avx2_vnni",
    "avx512_bw",
    "avx512_vnni",
    "avx512",
)

_ISA_CACHE: dict[str, Any] | None = None
_ISA_LOCK = threading.Lock()
_LIB_CACHE: dict[tuple[str, str], ctypes.CDLL | None] = {}
_LIB_LOCK = threading.Lock()
_CXX_FINGERPRINT_CACHE: dict[str, tuple[str, str]] = {}
_CXX_FINGERPRINT_LOCK = threading.Lock()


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


def _parse_proc_cpuinfo_first_scalar(text: str, field_name: str) -> str:
    target = field_name.strip().lower()
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() == target:
            val = v.strip()
            if val:
                return val
    return ""


def _parse_cgroup_v2_cpu_max_text(text: str) -> int | None:
    parts = text.strip().split()
    if len(parts) < 2:
        return None
    if parts[0].lower() == "max":
        return None
    try:
        quota = int(parts[0])
        period = int(parts[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, (quota + period - 1) // period)


def _parse_cgroup_v1_quota_text(quota_text: str, period_text: str) -> int | None:
    try:
        quota = int(quota_text.strip())
        period = int(period_text.strip())
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, (quota + period - 1) // period)


def detect_cgroup_cpu_limit(
    *,
    cgroup_v2_path: str | Path | None = None,
    cgroup_v1_quota_path: str | Path | None = None,
    cgroup_v1_period_path: str | Path | None = None,
    proc_self_cgroup_path: str | Path | None = None,
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> int | None:
    """Detect Linux cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) vCPU cap.

    Returns ``ceil(quota / period)`` (>= 1) when CPU bandwidth is capped, or ``None`` when unconstrained.
    """
    explicit = any(
        p is not None
        for p in (cgroup_v2_path, cgroup_v1_quota_path, cgroup_v1_period_path, proc_self_cgroup_path)
    )
    limits: list[int] = []

    v2_paths: list[Path] = []
    if cgroup_v2_path is not None:
        v2_paths.append(Path(cgroup_v2_path))
    elif not explicit:
        v2_paths.append(Path("/sys/fs/cgroup/cpu.max"))

    # Nested cgroup v2 lookup via /proc/self/cgroup when default paths or explicit self-cgroup path are used
    self_cg = Path(proc_self_cgroup_path) if proc_self_cgroup_path is not None else (
        Path("/proc/self/cgroup") if not explicit else None
    )
    if self_cg is not None and self_cg.is_file():
        try:
            for line in self_cg.read_text(errors="replace").splitlines():
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                    rel = parts[2].lstrip("/")
                    if rel:
                        cand = Path(cgroup_root) / rel / "cpu.max"
                        if cand not in v2_paths:
                            v2_paths.append(cand)
                    break
        except OSError:
            pass

    for p in v2_paths:
        if p.is_file():
            try:
                lim = _parse_cgroup_v2_cpu_max_text(p.read_text(errors="replace"))
                if lim is not None:
                    limits.append(lim)
            except OSError:
                pass

    q_path = Path(cgroup_v1_quota_path) if cgroup_v1_quota_path is not None else (
        Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") if not explicit else None
    )
    p_path = Path(cgroup_v1_period_path) if cgroup_v1_period_path is not None else (
        Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us") if not explicit else None
    )
    if q_path is not None and p_path is not None and q_path.is_file() and p_path.is_file():
        try:
            lim = _parse_cgroup_v1_quota_text(
                q_path.read_text(errors="replace"),
                p_path.read_text(errors="replace"),
            )
            if lim is not None:
                limits.append(lim)
        except OSError:
            pass

    return min(limits) if limits else None


def _compute_x86_avx512_downclock_risk(
    *,
    vendor: str,
    family: int,
    model: int,
    stepping: int,
    has_avx512_bw: bool,
    has_avx512_vpopcntdq: bool,
) -> bool:
    """Detect Intel Skylake-SP / Cascade Lake AVX-512 heavy-frequency downclocking risk."""
    if not has_avx512_bw or has_avx512_vpopcntdq:
        return False
    is_intel = vendor in ("", "GenuineIntel")
    if not is_intel:
        return False
    if family == 6 and model == 85:
        return stepping < 8 or stepping < 0
    # Masked VM / hypervisor presenting Intel AVX-512F+BW+DQ+VL without VPOPCNTDQ
    return True


def _recommend_x86_backend(
    isa: Mapping[str, Any],
    *,
    avoid_skylake_avx512: bool | None = None,
) -> str:
    if avoid_skylake_avx512 is None:
        avoid_skylake_avx512 = os.environ.get("FAST_SILICON_AVOID_SKYLAKE_AVX512") == "1"

    xcr0_avx = bool(isa.get("x86_xcr0_avx", True))
    xcr0_avx512 = bool(isa.get("x86_xcr0_avx512", True))
    has_avx512_vnni = bool(isa.get("x86_avx512_vnni")) and xcr0_avx512
    has_avx512_bw = bool(isa.get("x86_avx512_bw", has_avx512_vnni)) and xcr0_avx512
    has_avx512_vpopcntdq = bool(isa.get("x86_avx512_vpopcntdq")) and xcr0_avx512
    downclock_risk = bool(isa.get("x86_avx512_downclock_risk", False))

    has_avx2 = bool(isa.get("x86_avx2")) and bool(isa.get("x86_popcnt")) and xcr0_avx
    has_fma = bool(isa.get("x86_fma", False)) and xcr0_avx
    has_f16c = bool(isa.get("x86_f16c", False)) and xcr0_avx
    has_avx_vnni = bool(isa.get("x86_avx_vnni", False)) and has_avx2 and has_fma and has_f16c
    has_sse42 = (
        bool(isa.get("x86_ssse3", False))
        and bool(isa.get("x86_sse42", False))
        and bool(isa.get("x86_popcnt", False))
    )

    if has_avx512_vnni and has_avx512_vpopcntdq:
        return "avx512"
    if has_avx512_vnni:
        if avoid_skylake_avx512 and downclock_risk:
            if has_avx_vnni:
                return "avx2_vnni"
            if has_avx2:
                return "avx2"
        return "avx512_vnni"
    if has_avx512_bw:
        if avoid_skylake_avx512 and downclock_risk:
            if has_avx_vnni:
                return "avx2_vnni"
            if has_avx2:
                return "avx2"
        return "avx512_bw"
    if has_avx_vnni:
        return "avx2_vnni"
    if has_avx2:
        return "avx2"
    if has_sse42:
        return "sse42"
    return "portable_cpp"


def parse_linux_x86_cpuinfo(
    info_txt: str,
    *,
    osxsave: bool | None = None,
    xcr0: int | None = None,
    has_cxx: bool = True,
    avoid_skylake_avx512: bool | None = None,
) -> dict[str, Any]:
    """Parse Linux `/proc/cpuinfo` text into granular x86_64 ISA capabilities + Skylake quirk flags.

    When `osxsave` or `xcr0` are supplied (from hardware `CPUID` + `xgetbv(0)` or tests),
    AVX/YMM features strictly require `OSXSAVE` and `(XCR0 & 0x6) == 0x6`, and AVX-512
    features strictly require `OSXSAVE` and `(XCR0 & 0xE6) == 0xE6`.
    """
    flags = _parse_proc_cpuinfo_tokens(info_txt, ("flags",))
    vendor = _parse_proc_cpuinfo_first_scalar(info_txt, "vendor_id")
    try:
        family = int(_parse_proc_cpuinfo_first_scalar(info_txt, "cpu family") or "0")
    except ValueError:
        family = 0
    try:
        model = int(_parse_proc_cpuinfo_first_scalar(info_txt, "model") or "0")
    except ValueError:
        model = 0
    try:
        stepping_raw = _parse_proc_cpuinfo_first_scalar(info_txt, "stepping")
        stepping = int(stepping_raw) if stepping_raw else -1
    except ValueError:
        stepping = -1

    if osxsave is None:
        eff_osxsave = ("osxsave" in flags) or ("xsave" in flags) or (xcr0 is not None and xcr0 != 0)
    else:
        eff_osxsave = bool(osxsave)

    if xcr0 is not None:
        xcr0_avx = eff_osxsave and ((int(xcr0) & 0x6) == 0x6)
        xcr0_avx512 = eff_osxsave and ((int(xcr0) & 0xE6) == 0xE6)
    elif osxsave is not None:
        xcr0_avx = eff_osxsave
        xcr0_avx512 = eff_osxsave
    else:
        # Offline /proc/cpuinfo parsing: Linux masks AVX/AVX-512 out of flags when XSAVE is disabled;
        # live x86_64 detection in detect_cpu_isa() always verifies hardware OSXSAVE + XCR0 via xgetbv.
        xcr0_avx = True
        xcr0_avx512 = True

    ssse3 = "ssse3" in flags
    sse42 = "sse4_2" in flags
    popcnt = "popcnt" in flags
    avx = ("avx" in flags) and xcr0_avx
    avx2 = ("avx2" in flags) and xcr0_avx
    fma = ("fma" in flags) and xcr0_avx
    f16c = ("f16c" in flags) and xcr0_avx
    avx_vnni = ("avx_vnni" in flags) and avx2 and xcr0_avx

    avx512f = ("avx512f" in flags) and xcr0_avx512
    avx512bw = ("avx512bw" in flags) and xcr0_avx512
    avx512dq = ("avx512dq" in flags) and xcr0_avx512
    avx512vl = ("avx512vl" in flags) and xcr0_avx512
    avx512_bw = avx512f and avx512bw and avx512dq and avx512vl
    avx512_vnni = avx512_bw and ("avx512_vnni" in flags)
    avx512_vpopcntdq = avx512_bw and ("avx512_vpopcntdq" in flags)

    downclock_risk = _compute_x86_avx512_downclock_risk(
        vendor=vendor,
        family=family,
        model=model,
        stepping=stepping,
        has_avx512_bw=avx512_bw,
        has_avx512_vpopcntdq=avx512_vpopcntdq,
    )

    out: dict[str, Any] = {
        "system": "Linux",
        "machine": "x86_64",
        "has_cxx": bool(has_cxx),
        "arm_dotprod": False,
        "arm_i8mm": False,
        "x86_vendor": vendor,
        "x86_family": family,
        "x86_model": model,
        "x86_stepping": stepping,
        "x86_osxsave": eff_osxsave,
        "x86_xcr0": int(xcr0) if xcr0 is not None else None,
        "x86_xcr0_avx": xcr0_avx,
        "x86_xcr0_avx512": xcr0_avx512,
        "x86_ssse3": ssse3,
        "x86_sse42": sse42,
        "x86_popcnt": popcnt,
        "x86_avx": avx,
        "x86_avx2": avx2,
        "x86_fma": fma,
        "x86_f16c": f16c,
        "x86_avx_vnni": avx_vnni,
        "x86_avx512f": avx512f,
        "x86_avx512bw": avx512bw,
        "x86_avx512dq": avx512dq,
        "x86_avx512vl": avx512vl,
        "x86_avx512_bw": avx512_bw,
        "x86_avx512_vnni": avx512_vnni,
        "x86_avx512_vpopcntdq": avx512_vpopcntdq,
        "x86_avx512_downclock_risk": downclock_risk,
    }
    out["recommended_backend"] = (
        "numpy"
        if not has_cxx
        else _recommend_x86_backend(out, avoid_skylake_avx512=avoid_skylake_avx512)
    )
    return out


_X86_CPUID_PROBE_CPP = r"""
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

extern "C" {

struct FsX86ProbeResult {
    uint64_t xcr0;
    uint32_t feature_bits;
    int32_t family;
    int32_t model;
    int32_t stepping;
    char vendor[16];
};

// feature_bits bit layout:
// 0: ssse3, 1: sse42, 2: popcnt, 3: osxsave, 4: xcr0_avx, 5: xcr0_avx512,
// 6: avx, 7: fma, 8: f16c, 9: avx2, 10: avx_vnni,
// 11: avx512f, 12: avx512bw, 13: avx512dq, 14: avx512vl,
// 15: avx512_vnni, 16: avx512_vpopcntdq
void fast_cpu_probe_x86_cpuid(FsX86ProbeResult* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->stepping = -1;
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(0, 0, a, b, c, d);
    const unsigned int max_leaf = a;
    std::memcpy(out->vendor + 0, &b, 4);
    std::memcpy(out->vendor + 4, &d, 4);
    std::memcpy(out->vendor + 8, &c, 4);
    out->vendor[12] = '\0';

    uint32_t bits = 0;
    bool osxsave = false;
    bool xcr0_avx = false;
    bool xcr0_avx512 = false;
    bool avx_hw = false;
    bool fma_hw = false;
    bool f16c_hw = false;

    if (max_leaf >= 1u) {
        __cpuid_count(1, 0, a, b, c, d);
        const int stepping = static_cast<int>(a & 0xFu);
        const int base_model = static_cast<int>((a >> 4) & 0xFu);
        const int base_family = static_cast<int>((a >> 8) & 0xFu);
        const int ext_model = static_cast<int>((a >> 16) & 0xFu);
        const int ext_family = static_cast<int>((a >> 20) & 0xFFu);
        out->family = (base_family == 0xF) ? (base_family + ext_family) : base_family;
        out->model = (base_family == 6 || base_family == 0xF) ? ((ext_model << 4) | base_model) : base_model;
        out->stepping = stepping;

        if ((c >> 9) & 1u) bits |= (1u << 0);   // ssse3
        if ((c >> 20) & 1u) bits |= (1u << 1);  // sse4.2
        if ((c >> 23) & 1u) bits |= (1u << 2);  // popcnt
        osxsave = (((c >> 27) & 1u) != 0u);
        avx_hw = (((c >> 28) & 1u) != 0u);
        fma_hw = (((c >> 12) & 1u) != 0u);
        f16c_hw = (((c >> 29) & 1u) != 0u);
        if (osxsave) {
            bits |= (1u << 3);
            uint32_t xlo = 0, xhi = 0;
            __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
            out->xcr0 = (static_cast<uint64_t>(xhi) << 32) | static_cast<uint64_t>(xlo);
            xcr0_avx = ((out->xcr0 & 0x6ULL) == 0x6ULL);
            xcr0_avx512 = ((out->xcr0 & 0xE6ULL) == 0xE6ULL);
            if (xcr0_avx) bits |= (1u << 4);
            if (xcr0_avx512) bits |= (1u << 5);
        }
        if (avx_hw && xcr0_avx) bits |= (1u << 6);
        if (fma_hw && xcr0_avx) bits |= (1u << 7);
        if (f16c_hw && xcr0_avx) bits |= (1u << 8);
    }

    if (max_leaf >= 7u) {
        unsigned int a7 = 0, b7 = 0, c7 = 0, d7 = 0;
        __cpuid_count(7, 0, a7, b7, c7, d7);
        const bool avx2_ok = (((b7 >> 5) & 1u) != 0u) && avx_hw && xcr0_avx;
        if (avx2_ok) bits |= (1u << 9);
        if (xcr0_avx512) {
            if ((b7 >> 16) & 1u) bits |= (1u << 11);  // avx512f
            if ((b7 >> 30) & 1u) bits |= (1u << 12);  // avx512bw
            if ((b7 >> 17) & 1u) bits |= (1u << 13);  // avx512dq
            if ((b7 >> 31) & 1u) bits |= (1u << 14);  // avx512vl
            if ((c7 >> 11) & 1u) bits |= (1u << 15);  // avx512_vnni
            if ((c7 >> 14) & 1u) bits |= (1u << 16);  // avx512_vpopcntdq
        }
        if (a7 >= 1u && avx2_ok) {
            unsigned int a71 = 0, b71 = 0, c71 = 0, d71 = 0;
            __cpuid_count(7, 1, a71, b71, c71, d71);
            if ((a71 >> 4) & 1u) bits |= (1u << 10);  // avx_vnni
        }
    }
    out->feature_bits = bits;
#endif
}

} // extern "C"
"""


class _FsX86ProbeResult(ctypes.Structure):
    _fields_ = [
        ("xcr0", ctypes.c_uint64),
        ("feature_bits", ctypes.c_uint32),
        ("family", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("stepping", ctypes.c_int32),
        ("vendor", ctypes.c_char * 16),
    ]


def _probe_x86_cpuid_xcr0() -> dict[str, Any] | None:
    """Compile (cached) and run baseline-SSE2 CPUID + `xgetbv(0)` (`XCR0`) probe on live x86_64 hosts."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    cxx = _find_cxx_compiler()
    if not cxx:
        return None
    try:
        lib = _compile_shared_kernel("x86probe", _X86_CPUID_PROBE_CPP, "portable_cpp")
        if lib is None:
            return None
        lib.fast_cpu_probe_x86_cpuid.argtypes = [ctypes.POINTER(_FsX86ProbeResult)]
        lib.fast_cpu_probe_x86_cpuid.restype = None
        res = _FsX86ProbeResult()
        lib.fast_cpu_probe_x86_cpuid(ctypes.byref(res))
        bits = int(res.feature_bits)
        vendor = bytes(res.vendor).split(b"\x00", 1)[0].decode("ascii", errors="replace")
        avx512f = bool(bits & (1 << 11))
        avx512bw = bool(bits & (1 << 12))
        avx512dq = bool(bits & (1 << 13))
        avx512vl = bool(bits & (1 << 14))
        avx512_bw = avx512f and avx512bw and avx512dq and avx512vl
        avx512_vnni = avx512_bw and bool(bits & (1 << 15))
        avx512_vpopcntdq = avx512_bw and bool(bits & (1 << 16))
        return {
            "x86_vendor": vendor,
            "x86_family": int(res.family),
            "x86_model": int(res.model),
            "x86_stepping": int(res.stepping),
            "x86_osxsave": bool(bits & (1 << 3)),
            "x86_xcr0": int(res.xcr0),
            "x86_xcr0_avx": bool(bits & (1 << 4)),
            "x86_xcr0_avx512": bool(bits & (1 << 5)),
            "x86_ssse3": bool(bits & (1 << 0)),
            "x86_sse42": bool(bits & (1 << 1)),
            "x86_popcnt": bool(bits & (1 << 2)),
            "x86_avx": bool(bits & (1 << 6)),
            "x86_fma": bool(bits & (1 << 7)),
            "x86_f16c": bool(bits & (1 << 8)),
            "x86_avx2": bool(bits & (1 << 9)),
            "x86_avx_vnni": bool(bits & (1 << 10)),
            "x86_avx512f": avx512f,
            "x86_avx512bw": avx512bw,
            "x86_avx512dq": avx512dq,
            "x86_avx512vl": avx512vl,
            "x86_avx512_bw": avx512_bw,
            "x86_avx512_vnni": avx512_vnni,
            "x86_avx512_vpopcntdq": avx512_vpopcntdq,
        }
    except Exception:
        return None


def detect_cpu_isa(*, refresh: bool = False) -> dict[str, Any]:
    """Detect host CPU ISA capabilities and cgroup vCPU quota across macOS, Linux, and generic platforms."""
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
        cgroup_limit = detect_cgroup_cpu_limit() if sys_name == "Linux" else None
        effective_cpu_count = min(cpu_count, cgroup_limit) if cgroup_limit is not None else cpu_count
        p_cores = effective_cpu_count

        arm_dotprod = False
        arm_i8mm = False

        x86_vendor = ""
        x86_family = 0
        x86_model = 0
        x86_stepping = -1
        x86_osxsave = False
        x86_xcr0: int | None = None
        x86_xcr0_avx = False
        x86_xcr0_avx512 = False
        x86_ssse3 = False
        x86_sse42 = False
        x86_popcnt = False
        x86_avx = False
        x86_avx2 = False
        x86_fma = False
        x86_f16c = False
        x86_avx_vnni = False
        x86_avx512f = False
        x86_avx512bw = False
        x86_avx512dq = False
        x86_avx512vl = False
        x86_avx512_bw = False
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
                        + " "
                        + _sysctl_str("machdep.cpu.extfeatures")
                    ).split()
                    if t
                }
                x86_vendor = _sysctl_str("machdep.cpu.vendor")
                x86_family = _sysctl_int("machdep.cpu.family", 0)
                x86_model = _sysctl_int("machdep.cpu.model", 0)
                x86_stepping = _sysctl_int("machdep.cpu.stepping", -1)
                x86_ssse3 = ("ssse3" in feats) or (_sysctl_int("hw.optional.supplementalsse3", 0) == 1)
                x86_sse42 = ("sse4.2" in feats) or ("sse4_2" in feats) or (_sysctl_int("hw.optional.sse4_2", 0) == 1)
                x86_popcnt = ("popcnt" in feats) or (_sysctl_int("hw.optional.popcnt", 0) == 1)
                x86_avx = ("avx1.0" in feats) or ("avx" in feats) or (_sysctl_int("hw.optional.avx1_0", 0) == 1)
                x86_avx2 = ("avx2" in feats) or (_sysctl_int("hw.optional.avx2_0", 0) == 1)
                x86_fma = ("fma" in feats) or (_sysctl_int("hw.optional.fma", 0) == 1)
                x86_f16c = ("f16c" in feats) or (_sysctl_int("hw.optional.f16c", 0) == 1)
                x86_avx_vnni = "avxvnni" in feats or "avx_vnni" in feats
                x86_avx512f = ("avx512f" in feats) or (_sysctl_int("hw.optional.avx512f", 0) == 1)
                x86_avx512bw = ("avx512bw" in feats) or (_sysctl_int("hw.optional.avx512bw", 0) == 1)
                x86_avx512dq = ("avx512dq" in feats) or (_sysctl_int("hw.optional.avx512dq", 0) == 1)
                x86_avx512vl = ("avx512vl" in feats) or (_sysctl_int("hw.optional.avx512vl", 0) == 1)
                x86_avx512_bw = x86_avx512f and x86_avx512bw and x86_avx512dq and x86_avx512vl
                x86_avx512_vnni = x86_avx512_bw and ("avx512vnni" in feats or "avx512_vnni" in feats)
                x86_avx512_vpopcntdq = x86_avx512_bw and (
                    "avx512vpopcntdq" in feats or "avx512_vpopcntdq" in feats
                )
                x86_osxsave = "osxsave" in feats or x86_avx
                x86_xcr0_avx = x86_osxsave and x86_avx
                x86_xcr0_avx512 = x86_osxsave and x86_avx512f
        elif sys_name == "Linux":
            cpuinfo_path = Path("/proc/cpuinfo")
            if cpuinfo_path.is_file():
                info_txt = cpuinfo_path.read_text(errors="replace")
                if is_arm64:
                    feats = _parse_proc_cpuinfo_tokens(info_txt, ("features",))
                    arm_dotprod = "asimddp" in feats
                    arm_i8mm = "i8mm" in feats
                elif is_x86_64:
                    parsed = parse_linux_x86_cpuinfo(info_txt, has_cxx=True)
                    x86_vendor = str(parsed["x86_vendor"])
                    x86_family = int(parsed["x86_family"])
                    x86_model = int(parsed["x86_model"])
                    x86_stepping = int(parsed["x86_stepping"])
                    x86_osxsave = bool(parsed["x86_osxsave"])
                    x86_xcr0_avx = bool(parsed["x86_xcr0_avx"])
                    x86_xcr0_avx512 = bool(parsed["x86_xcr0_avx512"])
                    x86_ssse3 = bool(parsed["x86_ssse3"])
                    x86_sse42 = bool(parsed["x86_sse42"])
                    x86_popcnt = bool(parsed["x86_popcnt"])
                    x86_avx = bool(parsed["x86_avx"])
                    x86_avx2 = bool(parsed["x86_avx2"])
                    x86_fma = bool(parsed["x86_fma"])
                    x86_f16c = bool(parsed["x86_f16c"])
                    x86_avx_vnni = bool(parsed["x86_avx_vnni"])
                    x86_avx512f = bool(parsed["x86_avx512f"])
                    x86_avx512bw = bool(parsed["x86_avx512bw"])
                    x86_avx512dq = bool(parsed["x86_avx512dq"])
                    x86_avx512vl = bool(parsed["x86_avx512vl"])
                    x86_avx512_bw = bool(parsed["x86_avx512_bw"])
                    x86_avx512_vnni = bool(parsed["x86_avx512_vnni"])
                    x86_avx512_vpopcntdq = bool(parsed["x86_avx512_vpopcntdq"])

        cxx = _find_cxx_compiler()
        has_cxx = bool(cxx)

        # On live x86_64 hosts with a C++ compiler, ALWAYS verify hardware CPUID + OSXSAVE + xgetbv(0) (XCR0)!
        if is_x86_64 and has_cxx:
            hw = _probe_x86_cpuid_xcr0()
            if hw is not None:
                x86_vendor = str(hw["x86_vendor"]) or x86_vendor
                if int(hw["x86_family"]) > 0:
                    x86_family = int(hw["x86_family"])
                    x86_model = int(hw["x86_model"])
                    x86_stepping = int(hw["x86_stepping"])
                x86_osxsave = bool(hw["x86_osxsave"])
                x86_xcr0 = int(hw["x86_xcr0"])
                x86_xcr0_avx = bool(hw["x86_xcr0_avx"])
                x86_xcr0_avx512 = bool(hw["x86_xcr0_avx512"])
                x86_ssse3 = bool(hw["x86_ssse3"])
                x86_sse42 = bool(hw["x86_sse42"])
                x86_popcnt = bool(hw["x86_popcnt"])
                x86_avx = bool(hw["x86_avx"])
                x86_fma = bool(hw["x86_fma"])
                x86_f16c = bool(hw["x86_f16c"])
                x86_avx2 = bool(hw["x86_avx2"])
                x86_avx_vnni = bool(hw["x86_avx_vnni"])
                x86_avx512f = bool(hw["x86_avx512f"])
                x86_avx512bw = bool(hw["x86_avx512bw"])
                x86_avx512dq = bool(hw["x86_avx512dq"])
                x86_avx512vl = bool(hw["x86_avx512vl"])
                x86_avx512_bw = bool(hw["x86_avx512_bw"])
                x86_avx512_vnni = bool(hw["x86_avx512_vnni"])
                x86_avx512_vpopcntdq = bool(hw["x86_avx512_vpopcntdq"])

        x86_avx512_downclock_risk = _compute_x86_avx512_downclock_risk(
            vendor=x86_vendor,
            family=x86_family,
            model=x86_model,
            stepping=x86_stepping,
            has_avx512_bw=x86_avx512_bw,
            has_avx512_vpopcntdq=x86_avx512_vpopcntdq,
        )

        info: dict[str, Any] = {
            "system": sys_name,
            "machine": mach,
            "cpu_count": cpu_count,
            "cgroup_cpu_limit": cgroup_limit,
            "effective_cpu_count": max(1, effective_cpu_count),
            "p_cores": max(1, p_cores),
            "has_cxx": has_cxx,
            "cxx_compiler": cxx or "",
            "arm_dotprod": arm_dotprod,
            "arm_i8mm": arm_i8mm,
            "x86_vendor": x86_vendor,
            "x86_family": x86_family,
            "x86_model": x86_model,
            "x86_stepping": x86_stepping,
            "x86_osxsave": x86_osxsave,
            "x86_xcr0": x86_xcr0,
            "x86_xcr0_avx": x86_xcr0_avx,
            "x86_xcr0_avx512": x86_xcr0_avx512,
            "x86_ssse3": x86_ssse3,
            "x86_sse42": x86_sse42,
            "x86_popcnt": x86_popcnt,
            "x86_avx": x86_avx,
            "x86_avx2": x86_avx2,
            "x86_fma": x86_fma,
            "x86_f16c": x86_f16c,
            "x86_avx_vnni": x86_avx_vnni,
            "x86_avx512f": x86_avx512f,
            "x86_avx512bw": x86_avx512bw,
            "x86_avx512dq": x86_avx512dq,
            "x86_avx512vl": x86_avx512vl,
            "x86_avx512_bw": x86_avx512_bw,
            "x86_avx512_vnni": x86_avx512_vnni,
            "x86_avx512_vpopcntdq": x86_avx512_vpopcntdq,
            "x86_avx512_downclock_risk": x86_avx512_downclock_risk,
        }
        if not has_cxx:
            recommended = "numpy"
        elif is_arm64 and arm_dotprod:
            recommended = "neon"
        elif is_x86_64:
            recommended = _recommend_x86_backend(info)
        else:
            recommended = "portable_cpp"
        info["recommended_backend"] = recommended

        _ISA_CACHE = info
        return dict(info)


def _find_cxx_compiler() -> str | None:
    env_cxx = os.environ.get("FAST_SILICON_CXX", "").strip()
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found
    for candidate in ("clang++", "g++", "c++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _compiler_fingerprint(cxx: str) -> tuple[str, str]:
    """Return `(short_tag, full_version_id)` cached per compiler binary path for NFS-safe cache keys."""
    with _CXX_FINGERPRINT_LOCK:
        cached = _CXX_FINGERPRINT_CACHE.get(cxx)
        if cached is not None:
            return cached
    ver_txt = ""
    try:
        proc = subprocess.run(
            [cxx, "--version"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        ver_txt = (proc.stdout or proc.stderr or "").strip()
    except Exception:
        ver_txt = Path(cxx).name
    first_line = ver_txt.splitlines()[0] if ver_txt else Path(cxx).name
    low = first_line.lower()
    if "clang" in low:
        family = "clang"
    elif "g++" in low or "gcc" in low or "free software foundation" in ver_txt.lower():
        family = "gcc"
    else:
        family = "cxx"
    libc_tag = "_".join(t for t in platform.libc_ver() if t) if platform.system() == "Linux" else platform.mac_ver()[0]
    abi_id = f"{first_line}|ptr{struct.calcsize('P') * 8}|{libc_tag}"
    ver_hash = hashlib.sha256(abi_id.encode("utf-8")).hexdigest()[:8]
    result = (f"{family}_{ver_hash}", abi_id)
    with _CXX_FINGERPRINT_LOCK:
        _CXX_FINGERPRINT_CACHE[cxx] = result
    return result


def resolve_cpu_backend(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
    isa_info: Mapping[str, Any] | None = None,
) -> str:
    """Resolve effective CPU kernel backend across ARM64, varying-AVX x86_64, portable C++, and NumPy."""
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

    mach = str(isa.get("machine") or "").lower()
    is_arm64 = mach in ("arm64", "aarch64")
    is_x86_64 = mach in ("x86_64", "amd64")

    def _x86_best() -> str:
        return _recommend_x86_backend(isa)

    if req == "auto":
        if is_x86_64:
            return _x86_best()
        return str(isa.get("recommended_backend") or "portable_cpp")

    if req == "neon_i8mm":
        if is_arm64 and isa.get("arm_i8mm"):
            return "neon_i8mm"
        return str(isa.get("recommended_backend") or "portable_cpp")
    if req == "neon":
        if is_arm64 and isa.get("arm_dotprod"):
            return "neon"
        return str(isa.get("recommended_backend") or "portable_cpp")

    if is_x86_64:
        xcr0_avx = bool(isa.get("x86_xcr0_avx", True))
        xcr0_avx512 = bool(isa.get("x86_xcr0_avx512", True))
        has_avx512_vnni = bool(isa.get("x86_avx512_vnni")) and xcr0_avx512
        has_avx512_bw = bool(isa.get("x86_avx512_bw", has_avx512_vnni)) and xcr0_avx512
        has_avx512_vpop = bool(isa.get("x86_avx512_vpopcntdq")) and xcr0_avx512
        has_avx2 = bool(isa.get("x86_avx2")) and bool(isa.get("x86_popcnt")) and xcr0_avx
        has_avx_vnni = bool(isa.get("x86_avx_vnni")) and has_avx2
        has_sse42 = (
            bool(isa.get("x86_ssse3", False))
            and bool(isa.get("x86_sse42", False))
            and bool(isa.get("x86_popcnt", False))
        )
        if req == "avx512":
            if has_avx512_vnni and has_avx512_vpop:
                return "avx512"
            return _x86_best()
        if req == "avx512_vnni":
            if has_avx512_vnni:
                return "avx512_vnni"
            return _x86_best()
        if req == "avx512_bw":
            if has_avx512_bw:
                return "avx512_bw"
            return _x86_best()
        if req == "avx2_vnni":
            if has_avx_vnni:
                return "avx2_vnni"
            return _x86_best()
        if req == "avx2":
            if has_avx2:
                return "avx2"
            return _x86_best()
        if req == "sse42":
            if has_sse42:
                return "sse42"
            return "portable_cpp"
        return "portable_cpp"

    if req in ("avx512", "avx512_vnni", "avx512_bw", "avx2_vnni", "avx2", "sse42"):
        return str(isa.get("recommended_backend") or "portable_cpp")
    return "portable_cpp"


def cpu_compile_flags(
    mode: str,
    *,
    system: str | None = None,
    arch: str | None = None,
    shared: bool = True,
    isa_info: Mapping[str, Any] | None = None,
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
        darwin_arch = (
            "arm64"
            if eff_arch in ("arm64", "aarch64")
            else ("x86_64" if eff_arch in ("x86_64", "amd64") else eff_arch)
        )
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
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mavx512vnni",
                    "-mavx512vpopcntdq",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-DFS_ENABLE_AVX512=1",
                    "-DFS_ENABLE_AVX512_BW=1",
                    "-DFS_ENABLE_AVX512_VNNI=1",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=1",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx512_vnni":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mavx512vnni",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=1",
                    "-DFS_ENABLE_AVX512_VNNI=1",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx512_bw":
            flags.extend(
                [
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512dq",
                    "-mavx512vl",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=1",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx2_vnni":
            flags.extend(
                [
                    "-mavx2",
                    "-mfma",
                    "-mf16c",
                    "-mpopcnt",
                    "-mavxvnni",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=1",
                    "-DFS_ENABLE_AVX2=1",
                    "-DFS_ENABLE_FMA=1",
                    "-DFS_ENABLE_F16C=1",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "avx2":
            use_fma = bool(isa_info.get("x86_fma", True)) if isa_info is not None else True
            use_f16c = bool(isa_info.get("x86_f16c", True)) if isa_info is not None else True
            flags.extend(["-mavx2", "-mpopcnt"])
            if use_fma:
                flags.append("-mfma")
            if use_f16c:
                flags.append("-mf16c")
            flags.extend(
                [
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=1",
                    f"-DFS_ENABLE_FMA={1 if use_fma else 0}",
                    f"-DFS_ENABLE_F16C={1 if use_f16c else 0}",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        elif mode == "sse42":
            flags.extend(
                [
                    "-mssse3",
                    "-msse4.2",
                    "-mpopcnt",
                    "-mno-avx",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=0",
                    "-DFS_ENABLE_FMA=0",
                    "-DFS_ENABLE_F16C=0",
                    "-DFS_ENABLE_SSE42=1",
                ]
            )
        else:
            flags.extend(
                [
                    "-mno-avx",
                    "-DFS_ENABLE_AVX512=0",
                    "-DFS_ENABLE_AVX512_BW=0",
                    "-DFS_ENABLE_AVX512_VNNI=0",
                    "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                    "-DFS_ENABLE_AVX2_VNNI=0",
                    "-DFS_ENABLE_AVX2=0",
                    "-DFS_ENABLE_FMA=0",
                    "-DFS_ENABLE_F16C=0",
                    "-DFS_ENABLE_SSE42=0",
                ]
            )
    else:
        flags.extend(
            [
                "-DFS_ENABLE_AVX512=0",
                "-DFS_ENABLE_AVX512_BW=0",
                "-DFS_ENABLE_AVX512_VNNI=0",
                "-DFS_ENABLE_AVX512_VPOPCNTDQ=0",
                "-DFS_ENABLE_AVX2_VNNI=0",
                "-DFS_ENABLE_AVX2=0",
                "-DFS_ENABLE_FMA=0",
                "-DFS_ENABLE_F16C=0",
                "-DFS_ENABLE_SSE42=0",
            ]
        )
    return flags


_COMMON_RUNTIME_CPP = r"""
#if defined(FS_EXTERNAL_PARALLEL_RUNTIME) && FS_EXTERNAL_PARALLEL_RUNTIME
extern "C" {
int fs_dispatch_detect_worker_threads(int max_hint);
void fs_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx);
}

namespace {

static inline int detect_worker_threads(int max_hint) {
    return fs_dispatch_detect_worker_threads(max_hint);
}

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
    struct Ctx {
        Fn* fp;
    } ctx{&fn};
    fs_dispatch_parallel_for(
        n_tasks,
        [](void* raw, int idx) { (*static_cast<Ctx*>(raw)->fp)(idx); },
        &ctx
    );
}

} // namespace
#else
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif

namespace {

#if defined(__linux__) || defined(FS_ENABLE_CGROUP_PARSER)
static int fs_parse_cgroup_v2_file(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char buf[128];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    if (n == 0) return 0;
    if (std::strncmp(buf, "max", 3) == 0) return 0;
    long long quota = 0;
    long long period = 0;
    if (std::sscanf(buf, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0) {
        long long lim = (quota + period - 1) / period;
        if (lim < 1) lim = 1;
        if (lim > 64) lim = 64;
        return static_cast<int>(lim);
    }
    return 0;
}

static int fs_parse_cgroup_v1_files(const char* q_path, const char* p_path) {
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

static int detect_cgroup_cpu_limit() {
    int best = 0;
    auto consider = [&](int lim) {
        if (lim > 0 && (best == 0 || lim < best)) best = lim;
    };
    consider(fs_parse_cgroup_v2_file("/sys/fs/cgroup/cpu.max"));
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
                    static constexpr char kPre[] = "/sys/fs/cgroup/";
                    static constexpr char kSuf[] = "/cpu.max";
                    char path[512];
                    std::memcpy(path, kPre, sizeof(kPre) - 1);
                    std::memcpy(path + (sizeof(kPre) - 1), rel, len);
                    std::memcpy(path + (sizeof(kPre) - 1) + len, kSuf, sizeof(kSuf));
                    consider(fs_parse_cgroup_v2_file(path));
                }
                break;
            }
        }
        std::fclose(fself);
    }
    consider(fs_parse_cgroup_v1_files(
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    ));
    return best;
}
#else
static int detect_cgroup_cpu_limit() {
    return 0;
}
#endif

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
    const int cg_lim = detect_cgroup_cpu_limit();
    if (cg_lim > 0 && cg_lim < threads) {
        threads = cg_lim;
    }
    if (max_hint > 0 && max_hint < threads) {
        threads = max_hint;
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    return threads;
}

#if !defined(__APPLE__) || defined(FS_FORCE_STD_THREAD_POOL)
static thread_local bool g_fs_in_parallel_region = false;

struct FsPersistentPool {
    std::mutex dispatch_mu;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    void (*cur_fn)(void*, int) = nullptr;
    void* cur_ctx = nullptr;
    int cur_n_tasks = 0;
    int active_workers = 0;
    uint64_t generation = 0;
    std::atomic<int> remaining{0};
    std::atomic<int> next_task{0};
    bool stop = false;
    pid_t owner_pid = 0;

    explicit FsPersistentPool(int init_workers) : owner_pid(getpid()) {
        const int target = init_workers < 0 ? 0 : (init_workers > 63 ? 63 : init_workers);
        workers.reserve(static_cast<size_t>(target));
        for (int w = 0; w < target; ++w) {
            workers.emplace_back([this, w]() { worker_loop(w, 0ULL); });
        }
    }

    void ensure_workers(int needed) {
        if (needed <= static_cast<int>(workers.size())) return;
        const int target = needed > 63 ? 63 : needed;
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t cur_gen = generation;
        while (static_cast<int>(workers.size()) < target) {
            const int w = static_cast<int>(workers.size());
            workers.emplace_back([this, w, cur_gen]() { worker_loop(w, cur_gen); });
        }
    }

    void worker_loop(int worker_id, uint64_t init_gen) {
        uint64_t seen_gen = init_gen;
        while (true) {
            void (*fn)(void*, int) = nullptr;
            void* ctx = nullptr;
            int n_tasks = 0;
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || generation != seen_gen; });
                if (stop) return;
                seen_gen = generation;
                active = (worker_id < active_workers);
                if (active) {
                    fn = cur_fn;
                    ctx = cur_ctx;
                    n_tasks = cur_n_tasks;
                }
            }
            if (active) {
                g_fs_in_parallel_region = true;
                try {
                    const int first_tid = worker_id + 1;
                    if (first_tid < n_tasks) {
                        fn(ctx, first_tid);
                    }
                    while (true) {
                        const int extra = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (extra >= n_tasks) break;
                        fn(ctx, extra);
                    }
                } catch (...) {
                }
                g_fs_in_parallel_region = false;
                if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        }
    }

    void run(int n_tasks, void (*fn)(void*, int), void* ctx) {
        std::lock_guard<std::mutex> call_lk(dispatch_mu);
        const int want_workers = (n_tasks - 1 > 63) ? 63 : (n_tasks - 1);
        ensure_workers(want_workers);
        const int n_active = (want_workers < static_cast<int>(workers.size()))
                                 ? want_workers
                                 : static_cast<int>(workers.size());
        if (n_active <= 0) {
            g_fs_in_parallel_region = true;
            for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
            g_fs_in_parallel_region = false;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = fn;
            cur_ctx = ctx;
            cur_n_tasks = n_tasks;
            active_workers = n_active;
            next_task.store(n_active + 1, std::memory_order_relaxed);
            remaining.store(n_active, std::memory_order_release);
            ++generation;
        }
        cv_work.notify_all();

        g_fs_in_parallel_region = true;
        try {
            fn(ctx, 0);
            while (true) {
                const int extra = next_task.fetch_add(1, std::memory_order_relaxed);
                if (extra >= n_tasks) break;
                fn(ctx, extra);
            }
        } catch (...) {
            g_fs_in_parallel_region = false;
            if (remaining.load(std::memory_order_acquire) != 0) {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
            }
            throw;
        }
        g_fs_in_parallel_region = false;

        if (remaining.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
        }
    }
};

static pthread_mutex_t g_fs_pool_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_fs_atfork_once = PTHREAD_ONCE_INIT;
static std::atomic<FsPersistentPool*> g_fs_pool{nullptr};

static void fs_pool_atfork_prepare() {
    pthread_mutex_lock(&g_fs_pool_init_mu);
    FsPersistentPool* pool = g_fs_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        pool->dispatch_mu.lock();
        pool->mu.lock();
    }
}

static void fs_pool_atfork_parent() {
    FsPersistentPool* pool = g_fs_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        pool->mu.unlock();
        pool->dispatch_mu.unlock();
    }
    pthread_mutex_unlock(&g_fs_pool_init_mu);
}

static void fs_pool_atfork_child() {
    // Discard parent's dead worker threads & mutex state; child lazily creates a fresh pool.
    g_fs_pool.store(nullptr, std::memory_order_release);
    g_fs_in_parallel_region = false;
    pthread_mutex_unlock(&g_fs_pool_init_mu);
}

static void fs_register_atfork() {
    pthread_atfork(fs_pool_atfork_prepare, fs_pool_atfork_parent, fs_pool_atfork_child);
}

static FsPersistentPool* get_persistent_pool(int min_workers) {
    pthread_once(&g_fs_atfork_once, fs_register_atfork);
    const pid_t self_pid = getpid();
    FsPersistentPool* pool = g_fs_pool.load(std::memory_order_acquire);
    if (pool != nullptr && pool->owner_pid == self_pid) {
        return pool;
    }
    pthread_mutex_lock(&g_fs_pool_init_mu);
    pool = g_fs_pool.load(std::memory_order_relaxed);
    if (pool == nullptr || pool->owner_pid != self_pid) {
        const int default_w = detect_worker_threads(0) - 1;
        const int init_w = (min_workers > default_w) ? min_workers : default_w;
        pool = new FsPersistentPool(init_w > 0 ? init_w : 1);
        g_fs_pool.store(pool, std::memory_order_release);
    }
    pthread_mutex_unlock(&g_fs_pool_init_mu);
    return pool;
}

static void fs_parallel_for_raw(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    if (g_fs_in_parallel_region) {
        for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
        return;
    }
    FsPersistentPool* pool = get_persistent_pool(n_tasks - 1);
    pool->run(n_tasks, fn, ctx);
}
#else
static void fs_parallel_for_raw(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    struct Ctx {
        void (*fp)(void*, int);
        void* inner;
    } wrap{fn, ctx};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &wrap,
        [](void* raw, size_t idx) {
            auto* w = static_cast<Ctx*>(raw);
            w->fp(w->inner, static_cast<int>(idx));
        }
    );
}
#endif

template <typename Fn>
static void parallel_for_chunks(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(0);
        return;
    }
    struct Ctx {
        Fn* fp;
    } ctx{&fn};
    fs_parallel_for_raw(
        n_tasks,
        [](void* raw, int idx) { (*static_cast<Ctx*>(raw)->fp)(idx); },
        &ctx
    );
}

} // namespace

#if defined(FS_EXPORT_PARALLEL_RUNTIME) && FS_EXPORT_PARALLEL_RUNTIME
extern "C" {
int fs_dispatch_detect_worker_threads(int max_hint) {
    return detect_worker_threads(max_hint);
}
void fs_dispatch_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx) {
    fs_parallel_for_raw(n_tasks, fn, ctx);
}
} // extern "C"
#endif
#endif
"""

_RETRIEVAL_CPP_HEAD = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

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

#ifndef FS_ENABLE_AVX512_BW
#define FS_ENABLE_AVX512_BW FS_ENABLE_AVX512
#endif

#ifndef FS_ENABLE_AVX512_VNNI
#define FS_ENABLE_AVX512_VNNI FS_ENABLE_AVX512
#endif

#ifndef FS_ENABLE_AVX512_VPOPCNTDQ
#define FS_ENABLE_AVX512_VPOPCNTDQ FS_ENABLE_AVX512
#endif

#ifndef FS_ENABLE_AVX2_VNNI
#define FS_ENABLE_AVX2_VNNI 0
#endif

#ifndef FS_ENABLE_AVX2
#define FS_ENABLE_AVX2 FS_ENABLE_AVX512_BW
#endif

#ifndef FS_ENABLE_FMA
#define FS_ENABLE_FMA FS_ENABLE_AVX512_BW
#endif

#ifndef FS_ENABLE_F16C
#define FS_ENABLE_F16C FS_ENABLE_AVX512_BW
#endif

#ifndef FS_ENABLE_SSE42
#define FS_ENABLE_SSE42 FS_ENABLE_AVX2
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FS_NOINLINE __attribute__((noinline))
#else
#define FS_NOINLINE
#endif

#define FS_CAT_IMPL(a, b) a##b
#define FS_CAT(a, b) FS_CAT_IMPL(a, b)
#if defined(FS_SYM_PREFIX)
#define FS_EXPORT(name) FS_CAT(FS_SYM_PREFIX, name)
#if defined(__GNUC__) || defined(__clang__)
#define FS_API __attribute__((visibility("hidden")))
#else
#define FS_API
#endif
#else
#define FS_EXPORT(name) FS_CAT(fast_cpu_, name)
#if defined(__GNUC__) || defined(__clang__)
#define FS_API __attribute__((visibility("default")))
#else
#define FS_API
#endif
#endif
"""

_RETRIEVAL_CPP_BODY = r"""
namespace {

// Internal-linkage POD buffer: guarantees ZERO weak COMDAT STL symbols in multi-ISA tier objects.
template <typename T>
class FsVec {
    static_assert(std::is_trivially_copyable<T>::value, "FsVec requires trivially copyable T");
    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;

    void grow_to(size_t new_cap) {
        if (new_cap <= cap_) return;
        T* np = static_cast<T*>(std::malloc(new_cap * sizeof(T)));
        if (!np) throw std::bad_alloc();
        if (size_ > 0 && ptr_ != nullptr) {
            std::memcpy(np, ptr_, size_ * sizeof(T));
        }
        std::free(ptr_);
        ptr_ = np;
        cap_ = new_cap;
    }

public:
    FsVec() = default;
    explicit FsVec(size_t n) {
        if (n > 0) {
            grow_to(n);
            std::memset(ptr_, 0, n * sizeof(T));
            size_ = n;
        }
    }
    FsVec(size_t n, const T& val) {
        if (n > 0) {
            grow_to(n);
            for (size_t i = 0; i < n; ++i) ptr_[i] = val;
            size_ = n;
        }
    }
    FsVec(const FsVec&) = delete;
    FsVec& operator=(const FsVec&) = delete;
    FsVec(FsVec&& o) noexcept : ptr_(o.ptr_), size_(o.size_), cap_(o.cap_) {
        o.ptr_ = nullptr; o.size_ = 0; o.cap_ = 0;
    }
    FsVec& operator=(FsVec&& o) noexcept {
        if (this != &o) {
            std::free(ptr_);
            ptr_ = o.ptr_; size_ = o.size_; cap_ = o.cap_;
            o.ptr_ = nullptr; o.size_ = 0; o.cap_ = 0;
        }
        return *this;
    }
    ~FsVec() { std::free(ptr_); }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    T* begin() noexcept { return ptr_; }
    T* end() noexcept { return ptr_ + size_; }
    const T* begin() const noexcept { return ptr_; }
    const T* end() const noexcept { return ptr_ + size_; }
    T& back() noexcept { return ptr_[size_ - 1]; }
    const T& back() const noexcept { return ptr_[size_ - 1]; }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }

    void clear() noexcept { size_ = 0; }
    void reserve(size_t n) { if (n > cap_) grow_to(n); }
    void resize(size_t n) {
        if (n > cap_) grow_to(n);
        if (n > size_) std::memset(ptr_ + size_, 0, (n - size_) * sizeof(T));
        size_ = n;
    }
    void resize(size_t n, const T& val) {
        if (n > cap_) grow_to(n);
        for (size_t i = size_; i < n; ++i) ptr_[i] = val;
        size_ = n;
    }
    void fill(const T& val) noexcept {
        for (size_t i = 0; i < size_; ++i) ptr_[i] = val;
    }
    void push_back(const T& val) {
        if (size_ == cap_) grow_to(cap_ == 0 ? 16 : cap_ * 2);
        ptr_[size_++] = val;
    }
    void append(const T* src, size_t cnt) {
        if (cnt == 0) return;
        if (size_ + cnt > cap_) {
            size_t nc = cap_ == 0 ? 16 : cap_ * 2;
            while (nc < size_ + cnt) nc *= 2;
            grow_to(nc);
        }
        std::memcpy(ptr_ + size_, src, cnt * sizeof(T));
        size_ += cnt;
    }
};

template <typename T>
static inline T fs_min(T a, T b) { return (a < b) ? a : b; }

template <typename T>
static inline T fs_max(T a, T b) { return (a > b) ? a : b; }

template <typename T>
static inline void fs_swap(T& a, T& b) { T tmp = a; a = b; b = tmp; }

static inline const int32_t* fs_lower_bound_i32(const int32_t* first, const int32_t* last, int32_t value) {
    size_t len = static_cast<size_t>(last - first);
    while (len > 0) {
        const size_t half = len >> 1;
        const int32_t* mid = first + half;
        if (*mid < value) {
            first = mid + 1;
            len -= half + 1;
        } else {
            len = half;
        }
    }
    return first;
}

static inline uint32_t popcnt64(uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

static inline bool bitset_allows_doc(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int doc_id
) {
    if (allow_bitset == nullptr) return true;
    const int w = doc_id >> 6;
    if (w < 0 || w >= bitset_words) return false;
    return ((allow_bitset[w] >> (doc_id & 63)) & 1ULL) != 0ULL;
}

static inline uint32_t bitset_block32_mask(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int blk, int valid
) {
    if (valid <= 0) return 0u;
    const uint32_t valid_mask = (valid >= 32) ? 0xFFFFFFFFu : ((1u << valid) - 1u);
    if (allow_bitset == nullptr) return valid_mask;
    const int w = blk >> 1;
    if (w < 0 || w >= bitset_words) return 0u;
    const uint32_t raw = static_cast<uint32_t>((allow_bitset[w] >> ((blk & 1) * 32)) & 0xFFFFFFFFULL);
    return raw & valid_mask;
}

static inline float fp16_bits_to_f32(uint16_t h) {
#if FS_X86_64 && FS_ENABLE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#elif FS_ARM64 && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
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

static inline void convert_fp16_array_to_f32(const uint16_t* __restrict__ src, int n, float* __restrict__ dst) {
    int i = 0;
#if FS_X86_64 && FS_ENABLE_AVX512_BW && FS_ENABLE_F16C
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
#endif
#if FS_X86_64 && FS_ENABLE_AVX2 && FS_ENABLE_F16C
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
#endif
    for (; i < n; ++i) dst[i] = fp16_bits_to_f32(src[i]);
}

#if FS_X86_64 && FS_ENABLE_AVX2
[[maybe_unused]] static inline __m256 fs_fmadd_ps256(__m256 a, __m256 b, __m256 c) {
#if FS_ENABLE_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

[[maybe_unused]] static inline int32_t fs_hsum_epi32_256(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

[[maybe_unused]] static inline uint32_t fs_hsum_epu64_256(__m256i v) {
    __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s128 = _mm_add_epi64(s128, _mm_unpackhi_epi64(s128, s128));
    return static_cast<uint32_t>(_mm_cvtsi128_si64(s128));
}
#endif

#if FS_X86_64 && FS_ENABLE_SSE42
[[maybe_unused]] static inline int32_t fs_hsum_epi32_128(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

[[maybe_unused]] static inline uint32_t fs_hsum_epu64_128(__m128i v) {
    v = _mm_add_epi64(v, _mm_unpackhi_epi64(v, v));
    return static_cast<uint32_t>(_mm_cvtsi128_si64(v));
}
#endif

struct ScoreId {
    float score;
    int32_t id;
};

static inline bool is_better_hit(float sc_a, int32_t id_a, float sc_b, int32_t id_b) {
    const bool na = std::isnan(sc_a);
    const bool nb = std::isnan(sc_b);
    if (na != nb) return !na;
    if (na) return id_a < id_b;
    if (sc_a != sc_b) return sc_a > sc_b;
    return id_a < id_b;
}

struct HitWorseFirst {
    bool operator()(const ScoreId& lhs, const ScoreId& rhs) const {
        return is_better_hit(lhs.score, lhs.id, rhs.score, rhs.id);
    }
};

struct HitBetterFirst {
    bool operator()(const ScoreId& a, const ScoreId& b) const {
        return is_better_hit(a.score, a.id, b.score, b.id);
    }
};

static inline void topk_push(FsVec<ScoreId>& heap, int eff_k, float score, int32_t id) {
    if (eff_k <= 0 || std::isnan(score)) return;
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
    FsVec<ScoreId>& heap,
    int eff_k,
    int top_k,
    int32_t* out_idx,
    float* out_sc
) {
    std::sort(heap.begin(), heap.end(), HitBetterFirst{});
    const int n_fill = fs_min(eff_k, static_cast<int>(heap.size()));
    for (int k = 0; k < n_fill; ++k) {
        out_idx[k] = heap[k].id;
        out_sc[k] = heap[k].score;
    }
    for (int k = n_fill; k < top_k; ++k) {
        out_idx[k] = -1;
        out_sc[k] = -1e30f;
    }
}

// Precompute 128 * sum(qr[0..L-1]) ONCE per query outside the document loop for VNNI u8*i8 dot products.
static inline int32_t compute_q_i8_vnni_bias(const int8_t* __restrict__ qr, int D) {
#if FS_X86_64 && FS_ENABLE_AVX512_VNNI
    const int lim = (D / 64) * 64;
    if (lim <= 0) return 0;
    const __m512i ones = _mm512_set1_epi8(1);
    __m512i sv = _mm512_setzero_si512();
    for (int k = 0; k < lim; k += 64) {
        sv = _mm512_dpbusd_epi32(sv, ones, _mm512_loadu_si512(qr + k));
    }
    return 128 * _mm512_reduce_add_epi32(sv);
#elif FS_X86_64 && FS_ENABLE_AVX2_VNNI
    const int lim = (D / 32) * 32;
    if (lim <= 0) return 0;
    const __m256i ones = _mm256_set1_epi8(1);
    __m256i sv = _mm256_setzero_si256();
    for (int k = 0; k < lim; k += 32) {
        sv = _mm256_dpbusd_avx_epi32(sv, ones, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k)));
    }
    return 128 * fs_hsum_epi32_256(sv);
#else
    (void)qr; (void)D;
    return 0;
#endif
}

static inline int32_t dot_i8_1_qbias(
    const int8_t* __restrict__ qr, const int8_t* __restrict__ dr, int D, int32_t q_bias
) {
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    (void)q_bias;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VNNI
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(0x80));
    for (; k + 128 <= D; k += 128) {
        __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dr + k), sign_flip);
        __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(dr + k + 64), sign_flip);
        acc0 = _mm512_dpbusd_epi32(acc0, d0, _mm512_loadu_si512(qr + k));
        acc1 = _mm512_dpbusd_epi32(acc1, d1, _mm512_loadu_si512(qr + k + 64));
    }
    for (; k + 64 <= D; k += 64) {
        __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(dr + k), sign_flip);
        acc0 = _mm512_dpbusd_epi32(acc0, d0, _mm512_loadu_si512(qr + k));
    }
    int32_t dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1)) - q_bias;
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    (void)q_bias;
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    for (; k + 64 <= D; k += 64) {
        __m512i q0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k)));
        __m512i d0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k)));
        __m512i q1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k + 32)));
        __m512i d1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k + 32)));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(q0, d0));
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(q1, d1));
    }
    for (; k + 32 <= D; k += 32) {
        __m512i q0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k)));
        __m512i d0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k)));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(q0, d0));
    }
    int32_t dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif FS_X86_64 && FS_ENABLE_AVX2_VNNI
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
    for (; k + 64 <= D; k += 64) {
        __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k)), sign_flip);
        __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k + 32)), sign_flip);
        acc0 = _mm256_dpbusd_avx_epi32(acc0, d0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k)));
        acc1 = _mm256_dpbusd_avx_epi32(acc1, d1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k + 32)));
    }
    for (; k + 32 <= D; k += 32) {
        __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k)), sign_flip);
        acc0 = _mm256_dpbusd_avx_epi32(acc0, d0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k)));
    }
    int32_t dot = fs_hsum_epi32_256(_mm256_add_epi32(acc0, acc1)) - q_bias;
#elif FS_X86_64 && FS_ENABLE_AVX2
    (void)q_bias;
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
    int32_t dot = fs_hsum_epi32_256(_mm256_add_epi32(acc0, acc1));
#elif FS_X86_64 && FS_ENABLE_SSE42
    (void)q_bias;
    __m128i acc0 = _mm_setzero_si128();
    __m128i acc1 = _mm_setzero_si128();
    for (; k + 16 <= D; k += 16) {
        __m128i q0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k)));
        __m128i d0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dr + k)));
        __m128i q1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k + 8)));
        __m128i d1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dr + k + 8)));
        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(q0, d0));
        acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(q1, d1));
    }
    for (; k + 8 <= D; k += 8) {
        __m128i q0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k)));
        __m128i d0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dr + k)));
        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(q0, d0));
    }
    int32_t dot = fs_hsum_epi32_128(_mm_add_epi32(acc0, acc1));
#else
    (void)q_bias;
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

static inline void dot_i8_4q_1d_qbias(
    const int8_t* __restrict__ q0,
    const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2,
    const int8_t* __restrict__ q3,
    const int8_t* __restrict__ dr,
    int D,
    int32_t qb0, int32_t qb1, int32_t qb2, int32_t qb3,
    int32_t* __restrict__ out4
) {
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VNNI
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(0x80));
    for (; k + 64 <= D; k += 64) {
        __m512i d = _mm512_xor_si512(_mm512_loadu_si512(dr + k), sign_flip);
        a0 = _mm512_dpbusd_epi32(a0, d, _mm512_loadu_si512(q0 + k));
        a1 = _mm512_dpbusd_epi32(a1, d, _mm512_loadu_si512(q1 + k));
        a2 = _mm512_dpbusd_epi32(a2, d, _mm512_loadu_si512(q2 + k));
        a3 = _mm512_dpbusd_epi32(a3, d, _mm512_loadu_si512(q3 + k));
    }
    int32_t s0 = _mm512_reduce_add_epi32(a0) - qb0;
    int32_t s1 = _mm512_reduce_add_epi32(a1) - qb1;
    int32_t s2 = _mm512_reduce_add_epi32(a2) - qb2;
    int32_t s3 = _mm512_reduce_add_epi32(a3) - qb3;
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (; k + 32 <= D; k += 32) {
        __m512i d = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k)));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(d, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + k)))));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(d, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + k)))));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(d, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + k)))));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(d, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + k)))));
    }
    int32_t s0 = _mm512_reduce_add_epi32(a0), s1 = _mm512_reduce_add_epi32(a1);
    int32_t s2 = _mm512_reduce_add_epi32(a2), s3 = _mm512_reduce_add_epi32(a3);
#elif FS_X86_64 && FS_ENABLE_AVX2_VNNI
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
    for (; k + 32 <= D; k += 32) {
        __m256i d = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + k)), sign_flip);
        a0 = _mm256_dpbusd_avx_epi32(a0, d, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + k)));
        a1 = _mm256_dpbusd_avx_epi32(a1, d, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + k)));
        a2 = _mm256_dpbusd_avx_epi32(a2, d, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + k)));
        a3 = _mm256_dpbusd_avx_epi32(a3, d, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + k)));
    }
    int32_t s0 = fs_hsum_epi32_256(a0) - qb0;
    int32_t s1 = fs_hsum_epi32_256(a1) - qb1;
    int32_t s2 = fs_hsum_epi32_256(a2) - qb2;
    int32_t s3 = fs_hsum_epi32_256(a3) - qb3;
#elif FS_X86_64 && FS_ENABLE_AVX2
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (; k + 16 <= D; k += 16) {
        __m256i d = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dr + k)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + k)))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + k)))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q2 + k)))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(d, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q3 + k)))));
    }
    int32_t s0 = fs_hsum_epi32_256(a0), s1 = fs_hsum_epi32_256(a1);
    int32_t s2 = fs_hsum_epi32_256(a2), s3 = fs_hsum_epi32_256(a3);
#elif FS_X86_64 && FS_ENABLE_SSE42
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
    __m128i a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
    for (; k + 8 <= D; k += 8) {
        __m128i d = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(dr + k)));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(d, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + k)))));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(d, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + k)))));
        a2 = _mm_add_epi32(a2, _mm_madd_epi16(d, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q2 + k)))));
        a3 = _mm_add_epi32(a3, _mm_madd_epi16(d, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q3 + k)))));
    }
    int32_t s0 = fs_hsum_epi32_128(a0), s1 = fs_hsum_epi32_128(a1);
    int32_t s2 = fs_hsum_epi32_128(a2), s3 = fs_hsum_epi32_128(a3);
#else
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VPOPCNTDQ
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    for (; b + 128 <= n_bytes; b += 128) {
        __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(qb + b), _mm512_loadu_si512(db + b));
        __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(qb + b + 64), _mm512_loadu_si512(db + b + 64));
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(x0));
        acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(x1));
    }
    for (; b + 64 <= n_bytes; b += 64) {
        __m512i xr = _mm512_xor_si512(_mm512_loadu_si512(qb + b), _mm512_loadu_si512(db + b));
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(xr));
    }
    dist += static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)));
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    const __m128i lut128 = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i acc = zero;
    for (; b + 128 <= n_bytes; b += 128) {
        __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(qb + b), _mm512_loadu_si512(db + b));
        __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(qb + b + 64), _mm512_loadu_si512(db + b + 64));
        __m512i p0 = _mm512_add_epi8(
            _mm512_shuffle_epi8(lut, _mm512_and_si512(x0, m0f)),
            _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x0, 4), m0f))
        );
        __m512i p1 = _mm512_add_epi8(
            _mm512_shuffle_epi8(lut, _mm512_and_si512(x1, m0f)),
            _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x1, 4), m0f))
        );
        acc = _mm512_add_epi64(acc, _mm512_sad_epu8(_mm512_add_epi8(p0, p1), zero));
    }
    for (; b + 64 <= n_bytes; b += 64) {
        __m512i x = _mm512_xor_si512(_mm512_loadu_si512(qb + b), _mm512_loadu_si512(db + b));
        __m512i p = _mm512_add_epi8(
            _mm512_shuffle_epi8(lut, _mm512_and_si512(x, m0f)),
            _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f))
        );
        acc = _mm512_add_epi64(acc, _mm512_sad_epu8(p, zero));
    }
    dist += static_cast<uint32_t>(_mm512_reduce_add_epi64(acc));
#elif FS_X86_64 && FS_ENABLE_AVX2
    // Muła 256-bit vpshufb popcount (4x32B=128B unrolled per sad_epu8, max byte sum 32 <= 255)
    const __m256i lut = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    );
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    auto pop32 = [&](int off) -> __m256i {
        __m256i x = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + off))
        );
        return _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(x, m0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f))
        );
    };
    for (; b + 128 <= n_bytes; b += 128) {
        __m256i s = _mm256_add_epi8(_mm256_add_epi8(pop32(b + 0), pop32(b + 32)),
                                    _mm256_add_epi8(pop32(b + 64), pop32(b + 96)));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(s, zero));
    }
    for (; b + 32 <= n_bytes; b += 32) {
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(pop32(b), zero));
    }
    dist += fs_hsum_epu64_256(acc);
#elif FS_X86_64 && FS_ENABLE_SSE42
    const __m128i lut = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = zero;
    auto pop16 = [&](int off) -> __m128i {
        __m128i x = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(db + off))
        );
        return _mm_add_epi8(
            _mm_shuffle_epi8(lut, _mm_and_si128(x, m0f)),
            _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(x, 4), m0f))
        );
    };
    for (; b + 64 <= n_bytes; b += 64) {
        __m128i s = _mm_add_epi8(_mm_add_epi8(pop16(b + 0), pop16(b + 16)),
                                 _mm_add_epi8(pop16(b + 32), pop16(b + 48)));
        acc = _mm_add_epi64(acc, _mm_sad_epu8(s, zero));
    }
    for (; b + 16 <= n_bytes; b += 16) {
        acc = _mm_add_epi64(acc, _mm_sad_epu8(pop16(b), zero));
    }
    dist += fs_hsum_epu64_128(acc);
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
    if (m2 > m1) fs_swap(m1, m2);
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
    const int32_t* __restrict__ q_bias_i32,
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
        const int32_t qb0 = q_bias_i32[qi + 0], qb1 = q_bias_i32[qi + 1];
        const int32_t qb2 = q_bias_i32[qi + 2], qb3 = q_bias_i32[qi + 3];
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
            dot_i8_4q_1d_qbias(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, D, qb0, qb1, qb2, qb3, d4);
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
        const int32_t qb0 = q_bias_i32[qi + 0], qb1 = q_bias_i32[qi + 1];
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
            o0[di] = static_cast<float>(dot_i8_1_qbias(qr0, dr, D, qb0)) * (qs0 * ds);
            o1[di] = static_cast<float>(dot_i8_1_qbias(qr1, dr, D, qb1)) * (qs1 * ds);
        }
    }
#endif
    for (; qi < q1; ++qi) {
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
        const float qs = q_sc_f32[qi];
        const int32_t qb = q_bias_i32[qi];
        float* o = out_scores + static_cast<size_t>(qi) * N;
        for (int di = d0; di < d1; ++di) {
            o[di] = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D, D, qb)) * (qs * d_sc_f32[di]);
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
#if FS_X86_64 && FS_ENABLE_F16C
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT), 0));
#elif FS_ARM64 && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
    _Float16 f = static_cast<_Float16>(v);
    uint16_t h = 0;
    std::memcpy(&h, &f, sizeof(h));
    return h;
#else
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp_u = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp_u == 0xFFu) {
        return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    int32_t exp = static_cast<int32_t>(exp_u) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        uint32_t full = mant | 0x00800000u;
        int shift = 14 - exp;
        uint32_t lsb = (full >> shift) & 1u;
        uint32_t half = 1u << (shift - 1);
        uint32_t rounded = (full + (half - 1u) + lsb) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t round_bias = 0x00000FFFu + ((mant >> 13) & 1u);
    uint32_t mant_r = mant + round_bias;
    if (mant_r & 0x00800000u) {
        mant_r = 0;
        exp += 1;
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant_r >> 13));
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
        if (cap <= 0 || std::isnan(score)) return;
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
    const int n_fill = fs_min(eff_k, n_items);
    if (n_items > n_fill) {
        std::nth_element(buf, buf + n_fill, buf + n_items, HitBetterFirst{});
    }
    std::sort(buf, buf + n_fill, HitBetterFirst{});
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
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
            if (step >= 16) {
                for (; j + 16 <= step; j += 16) {
                    __m512 u = _mm512_loadu_ps(a + i + j);
                    __m512 v = _mm512_loadu_ps(a + i + step + j);
                    _mm512_storeu_ps(a + i + j, _mm512_add_ps(u, v));
                    _mm512_storeu_ps(a + i + step + j, _mm512_sub_ps(u, v));
                }
            }
            if (step >= 8) {
                for (; j + 8 <= step; j += 8) {
                    __m256 u = _mm256_loadu_ps(a + i + j);
                    __m256 v = _mm256_loadu_ps(a + i + step + j);
                    _mm256_storeu_ps(a + i + j, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(a + i + step + j, _mm256_sub_ps(u, v));
                }
            }
            if (step >= 4) {
                for (; j + 4 <= step; j += 4) {
                    __m128 u = _mm_loadu_ps(a + i + j);
                    __m128 v = _mm_loadu_ps(a + i + step + j);
                    _mm_storeu_ps(a + i + j, _mm_add_ps(u, v));
                    _mm_storeu_ps(a + i + step + j, _mm_sub_ps(u, v));
                }
            }
#elif FS_X86_64 && FS_ENABLE_AVX2
            if (step >= 8) {
                for (; j + 8 <= step; j += 8) {
                    __m256 u = _mm256_loadu_ps(a + i + j);
                    __m256 v = _mm256_loadu_ps(a + i + step + j);
                    _mm256_storeu_ps(a + i + j, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(a + i + step + j, _mm256_sub_ps(u, v));
                }
            }
            if (step >= 4) {
                for (; j + 4 <= step; j += 4) {
                    __m128 u = _mm_loadu_ps(a + i + j);
                    __m128 v = _mm_loadu_ps(a + i + step + j);
                    _mm_storeu_ps(a + i + j, _mm_add_ps(u, v));
                    _mm_storeu_ps(a + i + step + j, _mm_sub_ps(u, v));
                }
            }
#elif FS_X86_64 && FS_ENABLE_SSE42
            if (step >= 4) {
                for (; j + 4 <= step; j += 4) {
                    __m128 u = _mm_loadu_ps(a + i + j);
                    __m128 v = _mm_loadu_ps(a + i + step + j);
                    _mm_storeu_ps(a + i + j, _mm_add_ps(u, v));
                    _mm_storeu_ps(a + i + step + j, _mm_sub_ps(u, v));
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
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    __m512 vs = _mm512_set1_ps(inv_s);
    for (; k + 16 <= blk; k += 16) _mm512_storeu_ps(a + k, _mm512_mul_ps(_mm512_loadu_ps(a + k), vs));
#elif FS_X86_64 && FS_ENABLE_AVX2
    __m256 vs = _mm256_set1_ps(inv_s);
    for (; k + 8 <= blk; k += 8) _mm256_storeu_ps(a + k, _mm256_mul_ps(_mm256_loadu_ps(a + k), vs));
#elif FS_X86_64 && FS_ENABLE_SSE42
    __m128 vs = _mm_set1_ps(inv_s);
    for (; k + 4 <= blk; k += 4) _mm_storeu_ps(a + k, _mm_mul_ps(_mm_loadu_ps(a + k), vs));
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

#if (FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))) || (FS_X86_64 && (FS_ENABLE_AVX512_BW || FS_ENABLE_AVX2 || FS_ENABLE_SSE42))
#define FS_HAS_PQ4D_FAST_U16 1
#else
#define FS_HAS_PQ4D_FAST_U16 0
#endif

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

#if FS_X86_64 && FS_ENABLE_SSE42
static FS_NOINLINE void x86_transpose_16x16_u8(
    const uint8_t* __restrict__ src, size_t src_stride, uint8_t* __restrict__ dst, size_t dst_stride
) {
    __m128i r[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<size_t>(i) * src_stride));
    __m128i a[16];
    for (int i = 0; i < 8; ++i) {
        a[2 * i + 0] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        a[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    __m128i b[16];
    for (int i = 0; i < 4; ++i)
        for (int c8 = 0; c8 < 2; ++c8) {
            b[4 * i + 2 * c8 + 0] = _mm_unpacklo_epi16(a[4 * i + c8], a[4 * i + 2 + c8]);
            b[4 * i + 2 * c8 + 1] = _mm_unpackhi_epi16(a[4 * i + c8], a[4 * i + 2 + c8]);
        }
    __m128i c[16];
    for (int i = 0; i < 2; ++i)
        for (int c4 = 0; c4 < 4; ++c4) {
            c[8 * i + 2 * c4 + 0] = _mm_unpacklo_epi32(b[8 * i + c4], b[8 * i + 4 + c4]);
            c[8 * i + 2 * c4 + 1] = _mm_unpackhi_epi32(b[8 * i + c4], b[8 * i + 4 + c4]);
        }
    for (int c2 = 0; c2 < 8; ++c2) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(2 * c2 + 0) * dst_stride), _mm_unpacklo_epi64(c[c2], c[8 + c2]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(2 * c2 + 1) * dst_stride), _mm_unpackhi_epi64(c[c2], c[8 + c2]));
    }
}
#endif

#if FS_X86_64 && FS_ENABLE_AVX512_BW
static inline void avx512_store_u16_32_from_256(__m256i slo, __m256i shi, uint16_t* dst32) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 0),  _mm256_castsi256_si128(slo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 8),  _mm256_castsi256_si128(shi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 16), _mm256_extracti128_si256(slo, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 24), _mm256_extracti128_si256(shi, 1));
}

// 32 docs x 4 queries, AVX-512 BW (true 512-bit _mm512_shuffle_epi8, 4-step LUT6 unroll, ZERO spills!)
static FS_NOINLINE void pq4d_blk32_4q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
    __m512i a2l = zero, a2h = zero, a3l = zero, a3h = zero;
    int m = 0;
    for (; m + 4 <= n_bytes; m += 4) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 2) * 32;
        __m512i c0 = _mm512_loadu_si512(blk + o0);
        __m512i lo0 = _mm512_and_si512(c0, m0f), hi0 = _mm512_and_si512(_mm512_srli_epi16(c0, 4), m0f);
        __m512i c1 = _mm512_loadu_si512(blk + o1);
        __m512i lo1 = _mm512_and_si512(c1, m0f), hi1 = _mm512_and_si512(_mm512_srli_epi16(c1, 4), m0f);
        auto st4 = [&](const uint8_t* lq, __m512i& al, __m512i& ah) {
            __m512i lr0 = _mm512_loadu_si512(lq + o0);
            __m512i ll0 = _mm512_shuffle_i32x4(lr0, lr0, 0xA0), lh0 = _mm512_shuffle_i32x4(lr0, lr0, 0xF5);
            __m512i s0 = _mm512_add_epi8(_mm512_shuffle_epi8(ll0, lo0), _mm512_shuffle_epi8(lh0, hi0));
            __m512i lr1 = _mm512_loadu_si512(lq + o1);
            __m512i ll1 = _mm512_shuffle_i32x4(lr1, lr1, 0xA0), lh1 = _mm512_shuffle_i32x4(lr1, lr1, 0xF5);
            __m512i s1 = _mm512_add_epi8(_mm512_shuffle_epi8(ll1, lo1), _mm512_shuffle_epi8(lh1, hi1));
            __m512i s = _mm512_add_epi8(s0, s1);
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
        };
        st4(l0, a0l, a0h); st4(l1, a1l, a1h); st4(l2, a2l, a2h); st4(l3, a3l, a3h);
    }
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m512i c0 = _mm512_loadu_si512(blk + o0);
        __m512i lo0 = _mm512_and_si512(c0, m0f), hi0 = _mm512_and_si512(_mm512_srli_epi16(c0, 4), m0f);
        auto st2 = [&](const uint8_t* lq, __m512i& al, __m512i& ah) {
            __m512i lr0 = _mm512_loadu_si512(lq + o0);
            __m512i ll0 = _mm512_shuffle_i32x4(lr0, lr0, 0xA0), lh0 = _mm512_shuffle_i32x4(lr0, lr0, 0xF5);
            __m512i s = _mm512_add_epi8(_mm512_shuffle_epi8(ll0, lo0), _mm512_shuffle_epi8(lh0, hi0));
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
        };
        st2(l0, a0l, a0h); st2(l1, a1l, a1h); st2(l2, a2l, a2h); st2(l3, a3l, a3h);
    }
    __m256i q0l = _mm256_add_epi16(_mm512_castsi512_si256(a0l), _mm512_extracti64x4_epi64(a0l, 1));
    __m256i q0h = _mm256_add_epi16(_mm512_castsi512_si256(a0h), _mm512_extracti64x4_epi64(a0h, 1));
    __m256i q1l = _mm256_add_epi16(_mm512_castsi512_si256(a1l), _mm512_extracti64x4_epi64(a1l, 1));
    __m256i q1h = _mm256_add_epi16(_mm512_castsi512_si256(a1h), _mm512_extracti64x4_epi64(a1h, 1));
    __m256i q2l = _mm256_add_epi16(_mm512_castsi512_si256(a2l), _mm512_extracti64x4_epi64(a2l, 1));
    __m256i q2h = _mm256_add_epi16(_mm512_castsi512_si256(a2h), _mm512_extracti64x4_epi64(a2h, 1));
    __m256i q3l = _mm256_add_epi16(_mm512_castsi512_si256(a3l), _mm512_extracti64x4_epi64(a3l, 1));
    __m256i q3h = _mm256_add_epi16(_mm512_castsi512_si256(a3h), _mm512_extracti64x4_epi64(a3h, 1));
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        const __m256i m0f2 = _mm256_set1_epi8(0x0F), z2 = _mm256_setzero_si256();
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        __m256i lo = _mm256_and_si256(c, m0f2), hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), m0f2);
        auto st1 = [&](const uint8_t* lq, __m256i& al, __m256i& ah) {
            __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
            __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
            __m256i s = _mm256_add_epi8(_mm256_shuffle_epi8(ll, lo), _mm256_shuffle_epi8(lh, hi));
            al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(s, z2));
            ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(s, z2));
        };
        st1(l0, q0l, q0h); st1(l1, q1l, q1h); st1(l2, q2l, q2h); st1(l3, q3l, q3h);
    }
    avx512_store_u16_32_from_256(q0l, q0h, out4x32 + 0);
    avx512_store_u16_32_from_256(q1l, q1h, out4x32 + 32);
    avx512_store_u16_32_from_256(q2l, q2h, out4x32 + 64);
    avx512_store_u16_32_from_256(q3l, q3h, out4x32 + 96);
}

// 64 docs simultaneously in 512-bit ZMM, LUT-6bit 2-step u8 unroll!
static FS_NOINLINE void pq4d_blk64_1q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i al = zero, ah = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        __m512i ll0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        __m512i lh0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        __m512i c0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o0))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o0)), 1
        );
        __m512i s0 = _mm512_add_epi8(
            _mm512_shuffle_epi8(ll0, _mm512_and_si512(c0, m0f)),
            _mm512_shuffle_epi8(lh0, _mm512_and_si512(_mm512_srli_epi16(c0, 4), m0f))
        );
        __m512i ll1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1)));
        __m512i lh1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16)));
        __m512i c1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o1))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o1)), 1
        );
        __m512i s1 = _mm512_add_epi8(
            _mm512_shuffle_epi8(ll1, _mm512_and_si512(c1, m0f)),
            _mm512_shuffle_epi8(lh1, _mm512_and_si512(_mm512_srli_epi16(c1, 4), m0f))
        );
        __m512i s = _mm512_add_epi8(s0, s1);
        al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
        ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m512i ll0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        __m512i lh0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        __m512i c0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o0))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o0)), 1
        );
        __m512i s = _mm512_add_epi8(
            _mm512_shuffle_epi8(ll0, _mm512_and_si512(c0, m0f)),
            _mm512_shuffle_epi8(lh0, _mm512_and_si512(_mm512_srli_epi16(c0, 4), m0f))
        );
        al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
        ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 0),  _mm512_extracti32x4_epi32(al, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 8),  _mm512_extracti32x4_epi32(ah, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 16), _mm512_extracti32x4_epi32(al, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 24), _mm512_extracti32x4_epi32(ah, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 32), _mm512_extracti32x4_epi32(al, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 40), _mm512_extracti32x4_epi32(ah, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 48), _mm512_extracti32x4_epi32(al, 3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 56), _mm512_extracti32x4_epi32(ah, 3));
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_4q_u16_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
    __m512i a2l = zero, a2h = zero, a3l = zero, a3h = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m512i c0 = _mm512_loadu_si512(blk + o0);
        __m512i lo0 = _mm512_and_si512(c0, m0f), hi0 = _mm512_and_si512(_mm512_srli_epi16(c0, 4), m0f);
        auto st2 = [&](const uint8_t* lq, __m512i& al, __m512i& ah) {
            __m512i lr0 = _mm512_loadu_si512(lq + o0);
            __m512i ll0 = _mm512_shuffle_i32x4(lr0, lr0, 0xA0), lh0 = _mm512_shuffle_i32x4(lr0, lr0, 0xF5);
            __m512i vl = _mm512_shuffle_epi8(ll0, lo0), vh = _mm512_shuffle_epi8(lh0, hi0);
            if constexpr (LUT7) {
                __m512i s = _mm512_add_epi8(vl, vh);
                al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
                ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
            } else {
                al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(vl, zero));
                ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(vl, zero));
                al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(vh, zero));
                ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(vh, zero));
            }
        };
        st2(l0, a0l, a0h); st2(l1, a1l, a1h); st2(l2, a2l, a2h); st2(l3, a3l, a3h);
    }
    __m256i q0l = _mm256_add_epi16(_mm512_castsi512_si256(a0l), _mm512_extracti64x4_epi64(a0l, 1));
    __m256i q0h = _mm256_add_epi16(_mm512_castsi512_si256(a0h), _mm512_extracti64x4_epi64(a0h, 1));
    __m256i q1l = _mm256_add_epi16(_mm512_castsi512_si256(a1l), _mm512_extracti64x4_epi64(a1l, 1));
    __m256i q1h = _mm256_add_epi16(_mm512_castsi512_si256(a1h), _mm512_extracti64x4_epi64(a1h, 1));
    __m256i q2l = _mm256_add_epi16(_mm512_castsi512_si256(a2l), _mm512_extracti64x4_epi64(a2l, 1));
    __m256i q2h = _mm256_add_epi16(_mm512_castsi512_si256(a2h), _mm512_extracti64x4_epi64(a2h, 1));
    __m256i q3l = _mm256_add_epi16(_mm512_castsi512_si256(a3l), _mm512_extracti64x4_epi64(a3l, 1));
    __m256i q3h = _mm256_add_epi16(_mm512_castsi512_si256(a3h), _mm512_extracti64x4_epi64(a3h, 1));
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        const __m256i m0f2 = _mm256_set1_epi8(0x0F), z2 = _mm256_setzero_si256();
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        __m256i lo = _mm256_and_si256(c, m0f2), hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), m0f2);
        auto st1 = [&](const uint8_t* lq, __m256i& al, __m256i& ah) {
            __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
            __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
            __m256i vl = _mm256_shuffle_epi8(ll, lo), vh = _mm256_shuffle_epi8(lh, hi);
            if constexpr (LUT7) {
                __m256i s = _mm256_add_epi8(vl, vh);
                al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(s, z2));
                ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(s, z2));
            } else {
                al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(vl, z2));
                ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(vl, z2));
                al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(vh, z2));
                ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(vh, z2));
            }
        };
        st1(l0, q0l, q0h); st1(l1, q1l, q1h); st1(l2, q2l, q2h); st1(l3, q3l, q3h);
    }
    avx512_store_u16_32_from_256(q0l, q0h, out4x32 + 0);
    avx512_store_u16_32_from_256(q1l, q1h, out4x32 + 32);
    avx512_store_u16_32_from_256(q2l, q2h, out4x32 + 64);
    avx512_store_u16_32_from_256(q3l, q3h, out4x32 + 96);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk64_1q_u16_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i al = zero, ah = zero;
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        __m512i ll = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off)));
        __m512i lh = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off + 16)));
        __m512i c = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + off))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + off)), 1
        );
        __m512i vl = _mm512_shuffle_epi8(ll, _mm512_and_si512(c, m0f));
        __m512i vh = _mm512_shuffle_epi8(lh, _mm512_and_si512(_mm512_srli_epi16(c, 4), m0f));
        if constexpr (LUT7) {
            __m512i s = _mm512_add_epi8(vl, vh);
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
        } else {
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(vl, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(vl, zero));
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(vh, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(vh, zero));
        }
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 0),  _mm512_extracti32x4_epi32(al, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 8),  _mm512_extracti32x4_epi32(ah, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 16), _mm512_extracti32x4_epi32(al, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 24), _mm512_extracti32x4_epi32(ah, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 32), _mm512_extracti32x4_epi32(al, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 40), _mm512_extracti32x4_epi32(ah, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 48), _mm512_extracti32x4_epi32(al, 3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 56), _mm512_extracti32x4_epi32(ah, 3));
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_1q_u16_kernel(
    const uint8_t* __restrict__ blk, const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out32
) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i al = zero, ah = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m512i c = _mm512_loadu_si512(blk + o0);
        __m512i lr = _mm512_loadu_si512(lq + o0);
        __m512i ll = _mm512_shuffle_i32x4(lr, lr, 0xA0), lh = _mm512_shuffle_i32x4(lr, lr, 0xF5);
        __m512i vl = _mm512_shuffle_epi8(ll, _mm512_and_si512(c, m0f));
        __m512i vh = _mm512_shuffle_epi8(lh, _mm512_and_si512(_mm512_srli_epi16(c, 4), m0f));
        if constexpr (LUT7) {
            __m512i s = _mm512_add_epi8(vl, vh);
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(s, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(s, zero));
        } else {
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(vl, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(vl, zero));
            al = _mm512_add_epi16(al, _mm512_unpacklo_epi8(vh, zero));
            ah = _mm512_add_epi16(ah, _mm512_unpackhi_epi8(vh, zero));
        }
    }
    __m256i slo = _mm256_add_epi16(_mm512_castsi512_si256(al), _mm512_extracti64x4_epi64(al, 1));
    __m256i shi = _mm256_add_epi16(_mm512_castsi512_si256(ah), _mm512_extracti64x4_epi64(ah, 1));
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        const __m256i m0f2 = _mm256_set1_epi8(0x0F), z2 = _mm256_setzero_si256();
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        __m256i vl = _mm256_shuffle_epi8(ll, _mm256_and_si256(c, m0f2));
        __m256i vh = _mm256_shuffle_epi8(lh, _mm256_and_si256(_mm256_srli_epi16(c, 4), m0f2));
        if constexpr (LUT7) {
            __m256i s = _mm256_add_epi8(vl, vh);
            slo = _mm256_add_epi16(slo, _mm256_unpacklo_epi8(s, z2));
            shi = _mm256_add_epi16(shi, _mm256_unpackhi_epi8(s, z2));
        } else {
            slo = _mm256_add_epi16(slo, _mm256_unpacklo_epi8(vl, z2));
            shi = _mm256_add_epi16(shi, _mm256_unpackhi_epi8(vl, z2));
            slo = _mm256_add_epi16(slo, _mm256_unpacklo_epi8(vh, z2));
            shi = _mm256_add_epi16(shi, _mm256_unpackhi_epi8(vh, z2));
        }
    }
    avx512_store_u16_32_from_256(slo, shi, out32);
}

#elif FS_X86_64 && FS_ENABLE_AVX2
static inline void avx2_store_u16_32(__m256i slo, __m256i shi, uint16_t* dst32) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 0),  _mm256_castsi256_si128(slo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 8),  _mm256_castsi256_si128(shi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 16), _mm256_extracti128_si256(slo, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst32 + 24), _mm256_extracti128_si256(shi, 1));
}

// 32 docs x 4 queries, AVX2 256-bit vpshufb, LUT-6bit 2-step u8 unroll (8 YMM accs -> minimal spills!)
static FS_NOINLINE void pq4d_blk32_4q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
    __m256i a2l = zero, a2h = zero, a3l = zero, a3h = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        __m256i lo0 = _mm256_and_si256(c0, m0f), hi0 = _mm256_and_si256(_mm256_srli_epi16(c0, 4), m0f);
        __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o1));
        __m256i lo1 = _mm256_and_si256(c1, m0f), hi1 = _mm256_and_si256(_mm256_srli_epi16(c1, 4), m0f);
        auto st2 = [&](const uint8_t* lq, __m256i& al, __m256i& ah) {
            __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
            __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
            __m256i s0 = _mm256_add_epi8(_mm256_shuffle_epi8(ll0, lo0), _mm256_shuffle_epi8(lh0, hi0));
            __m256i ll1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1)));
            __m256i lh1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16)));
            __m256i s1 = _mm256_add_epi8(_mm256_shuffle_epi8(ll1, lo1), _mm256_shuffle_epi8(lh1, hi1));
            __m256i s = _mm256_add_epi8(s0, s1);
            al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(s, zero));
            ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(s, zero));
        };
        st2(l0, a0l, a0h); st2(l1, a1l, a1h); st2(l2, a2l, a2h); st2(l3, a3l, a3h);
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + o0));
        __m256i lo0 = _mm256_and_si256(c0, m0f), hi0 = _mm256_and_si256(_mm256_srli_epi16(c0, 4), m0f);
        auto st1 = [&](const uint8_t* lq, __m256i& al, __m256i& ah) {
            __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
            __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
            __m256i s = _mm256_add_epi8(_mm256_shuffle_epi8(ll0, lo0), _mm256_shuffle_epi8(lh0, hi0));
            al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(s, zero));
            ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(s, zero));
        };
        st1(l0, a0l, a0h); st1(l1, a1l, a1h); st1(l2, a2l, a2h); st1(l3, a3l, a3h);
    }
    avx2_store_u16_32(a0l, a0h, out4x32 + 0);
    avx2_store_u16_32(a1l, a1h, out4x32 + 32);
    avx2_store_u16_32(a2l, a2h, out4x32 + 64);
    avx2_store_u16_32(a3l, a3h, out4x32 + 96);
}

static FS_NOINLINE void pq4d_blk64_1q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o0));
        __m256i s0 = _mm256_add_epi8(_mm256_shuffle_epi8(ll0, _mm256_and_si256(x0, m0f)), _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f)));
        __m256i s1 = _mm256_add_epi8(_mm256_shuffle_epi8(ll0, _mm256_and_si256(x1, m0f)), _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f)));

        __m256i ll1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1)));
        __m256i lh1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16)));
        x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o1));
        x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o1));
        s0 = _mm256_add_epi8(s0, _mm256_add_epi8(_mm256_shuffle_epi8(ll1, _mm256_and_si256(x0, m0f)), _mm256_shuffle_epi8(lh1, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f))));
        s1 = _mm256_add_epi8(s1, _mm256_add_epi8(_mm256_shuffle_epi8(ll1, _mm256_and_si256(x1, m0f)), _mm256_shuffle_epi8(lh1, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f))));

        a0l = _mm256_add_epi16(a0l, _mm256_unpacklo_epi8(s0, zero));
        a0h = _mm256_add_epi16(a0h, _mm256_unpackhi_epi8(s0, zero));
        a1l = _mm256_add_epi16(a1l, _mm256_unpacklo_epi8(s1, zero));
        a1h = _mm256_add_epi16(a1h, _mm256_unpackhi_epi8(s1, zero));
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m256i ll0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0)));
        __m256i lh0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16)));
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + o0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + o0));
        __m256i s0 = _mm256_add_epi8(_mm256_shuffle_epi8(ll0, _mm256_and_si256(x0, m0f)), _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f)));
        __m256i s1 = _mm256_add_epi8(_mm256_shuffle_epi8(ll0, _mm256_and_si256(x1, m0f)), _mm256_shuffle_epi8(lh0, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f)));
        a0l = _mm256_add_epi16(a0l, _mm256_unpacklo_epi8(s0, zero));
        a0h = _mm256_add_epi16(a0h, _mm256_unpackhi_epi8(s0, zero));
        a1l = _mm256_add_epi16(a1l, _mm256_unpacklo_epi8(s1, zero));
        a1h = _mm256_add_epi16(a1h, _mm256_unpackhi_epi8(s1, zero));
    }
    avx2_store_u16_32(a0l, a0h, out64 + 0);
    avx2_store_u16_32(a1l, a1h, out64 + 32);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_4q_u16_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
    __m256i a2l = zero, a2h = zero, a3l = zero, a3h = zero;
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + off));
        __m256i lo = _mm256_and_si256(c, m0f), hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), m0f);
        auto step = [&](const uint8_t* lq, __m256i& al, __m256i& ah) {
            __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off)));
            __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off + 16)));
            __m256i vl = _mm256_shuffle_epi8(ll, lo), vh = _mm256_shuffle_epi8(lh, hi);
            if constexpr (LUT7) {
                __m256i s = _mm256_add_epi8(vl, vh);
                al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(s, zero));
                ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(s, zero));
            } else {
                al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(vl, zero));
                ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(vl, zero));
                al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(vh, zero));
                ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(vh, zero));
            }
        };
        step(l0, a0l, a0h); step(l1, a1l, a1h); step(l2, a2l, a2h); step(l3, a3l, a3h);
    }
    avx2_store_u16_32(a0l, a0h, out4x32 + 0);
    avx2_store_u16_32(a1l, a1h, out4x32 + 32);
    avx2_store_u16_32(a2l, a2h, out4x32 + 64);
    avx2_store_u16_32(a3l, a3h, out4x32 + 96);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk64_1q_u16_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off)));
        __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off + 16)));
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + off));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + off));
        __m256i v0l = _mm256_shuffle_epi8(ll, _mm256_and_si256(x0, m0f));
        __m256i v0h = _mm256_shuffle_epi8(lh, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f));
        __m256i v1l = _mm256_shuffle_epi8(ll, _mm256_and_si256(x1, m0f));
        __m256i v1h = _mm256_shuffle_epi8(lh, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f));
        if constexpr (LUT7) {
            __m256i s0 = _mm256_add_epi8(v0l, v0h), s1 = _mm256_add_epi8(v1l, v1h);
            a0l = _mm256_add_epi16(a0l, _mm256_unpacklo_epi8(s0, zero));
            a0h = _mm256_add_epi16(a0h, _mm256_unpackhi_epi8(s0, zero));
            a1l = _mm256_add_epi16(a1l, _mm256_unpacklo_epi8(s1, zero));
            a1h = _mm256_add_epi16(a1h, _mm256_unpackhi_epi8(s1, zero));
        } else {
            a0l = _mm256_add_epi16(a0l, _mm256_unpacklo_epi8(v0l, zero));
            a0h = _mm256_add_epi16(a0h, _mm256_unpackhi_epi8(v0l, zero));
            a0l = _mm256_add_epi16(a0l, _mm256_unpacklo_epi8(v0h, zero));
            a0h = _mm256_add_epi16(a0h, _mm256_unpackhi_epi8(v0h, zero));
            a1l = _mm256_add_epi16(a1l, _mm256_unpacklo_epi8(v1l, zero));
            a1h = _mm256_add_epi16(a1h, _mm256_unpackhi_epi8(v1l, zero));
            a1l = _mm256_add_epi16(a1l, _mm256_unpacklo_epi8(v1h, zero));
            a1h = _mm256_add_epi16(a1h, _mm256_unpackhi_epi8(v1h, zero));
        }
    }
    avx2_store_u16_32(a0l, a0h, out64 + 0);
    avx2_store_u16_32(a1l, a1h, out64 + 32);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_1q_u16_kernel(
    const uint8_t* __restrict__ blk, const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out32
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i al = zero, ah = zero;
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + off));
        __m256i ll = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off)));
        __m256i lh = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off + 16)));
        __m256i vl = _mm256_shuffle_epi8(ll, _mm256_and_si256(c, m0f));
        __m256i vh = _mm256_shuffle_epi8(lh, _mm256_and_si256(_mm256_srli_epi16(c, 4), m0f));
        if constexpr (LUT7) {
            __m256i s = _mm256_add_epi8(vl, vh);
            al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(s, zero));
            ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(s, zero));
        } else {
            al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(vl, zero));
            ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(vl, zero));
            al = _mm256_add_epi16(al, _mm256_unpacklo_epi8(vh, zero));
            ah = _mm256_add_epi16(ah, _mm256_unpackhi_epi8(vh, zero));
        }
    }
    avx2_store_u16_32(al, ah, out32);
}

#elif FS_X86_64 && FS_ENABLE_SSE42
// SSE4.2 / SSSE3 128-bit pshufb FastScan kernels (2x 16-doc halves => 8 XMM accumulators, ZERO spills!)
static FS_NOINLINE void pq4d_blk32_4q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    for (int half = 0; half < 2; ++half) {
        const size_t h_off = static_cast<size_t>(half) * 16;
        __m128i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
        __m128i a2l = zero, a2h = zero, a3l = zero, a3h = zero;
        int m = 0;
        for (; m + 2 <= n_bytes; m += 2) {
            const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
            __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + o0 + h_off));
            __m128i lo0 = _mm_and_si128(c0, m0f), hi0 = _mm_and_si128(_mm_srli_epi16(c0, 4), m0f);
            __m128i c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + o1 + h_off));
            __m128i lo1 = _mm_and_si128(c1, m0f), hi1 = _mm_and_si128(_mm_srli_epi16(c1, 4), m0f);
            auto st2 = [&](const uint8_t* lq, __m128i& al, __m128i& ah) {
                __m128i ll0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0));
                __m128i lh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16));
                __m128i s0 = _mm_add_epi8(_mm_shuffle_epi8(ll0, lo0), _mm_shuffle_epi8(lh0, hi0));
                __m128i ll1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1));
                __m128i lh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16));
                __m128i s1 = _mm_add_epi8(_mm_shuffle_epi8(ll1, lo1), _mm_shuffle_epi8(lh1, hi1));
                __m128i s = _mm_add_epi8(s0, s1);
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
            };
            st2(l0, a0l, a0h); st2(l1, a1l, a1h); st2(l2, a2l, a2h); st2(l3, a3l, a3h);
        }
        if (m < n_bytes) {
            const size_t o0 = static_cast<size_t>(m) * 32;
            __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + o0 + h_off));
            __m128i lo0 = _mm_and_si128(c0, m0f), hi0 = _mm_and_si128(_mm_srli_epi16(c0, 4), m0f);
            auto st1 = [&](const uint8_t* lq, __m128i& al, __m128i& ah) {
                __m128i ll0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0));
                __m128i lh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16));
                __m128i s = _mm_add_epi8(_mm_shuffle_epi8(ll0, lo0), _mm_shuffle_epi8(lh0, hi0));
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
            };
            st1(l0, a0l, a0h); st1(l1, a1l, a1h); st1(l2, a2l, a2h); st1(l3, a3l, a3h);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 0  + h_off), a0l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 8  + h_off), a0h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 32 + h_off), a1l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 40 + h_off), a1h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 64 + h_off), a2l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 72 + h_off), a2h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 96 + h_off), a3l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 104 + h_off), a3h);
    }
}

static FS_NOINLINE void pq4d_blk64_1q_lut6_2u_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    __m128i b0 = zero, b1 = zero, b2 = zero, b3 = zero;
    int m = 0;
    for (; m + 2 <= n_bytes; m += 2) {
        const size_t o0 = static_cast<size_t>(m) * 32, o1 = static_cast<size_t>(m + 1) * 32;
        __m128i ll0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0));
        __m128i lh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16));
        __m128i ll1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1));
        __m128i lh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o1 + 16));
        auto do16 = [&](const uint8_t* bp0, const uint8_t* bp1, __m128i& al, __m128i& ah) {
            __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0));
            __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1));
            __m128i s0 = _mm_add_epi8(_mm_shuffle_epi8(ll0, _mm_and_si128(x0, m0f)), _mm_shuffle_epi8(lh0, _mm_and_si128(_mm_srli_epi16(x0, 4), m0f)));
            __m128i s1 = _mm_add_epi8(_mm_shuffle_epi8(ll1, _mm_and_si128(x1, m0f)), _mm_shuffle_epi8(lh1, _mm_and_si128(_mm_srli_epi16(x1, 4), m0f)));
            __m128i s = _mm_add_epi8(s0, s1);
            al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
            ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
        };
        do16(blk0 + o0,      blk0 + o1,      a0, a1);
        do16(blk0 + o0 + 16, blk0 + o1 + 16, a2, a3);
        do16(blk1 + o0,      blk1 + o1,      b0, b1);
        do16(blk1 + o0 + 16, blk1 + o1 + 16, b2, b3);
    }
    if (m < n_bytes) {
        const size_t o0 = static_cast<size_t>(m) * 32;
        __m128i ll0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0));
        __m128i lh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16));
        auto do16 = [&](const uint8_t* bp, __m128i& al, __m128i& ah) {
            __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp));
            __m128i s = _mm_add_epi8(_mm_shuffle_epi8(ll0, _mm_and_si128(x, m0f)), _mm_shuffle_epi8(lh0, _mm_and_si128(_mm_srli_epi16(x, 4), m0f)));
            al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
            ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
        };
        do16(blk0 + o0,      a0, a1); do16(blk0 + o0 + 16, a2, a3);
        do16(blk1 + o0,      b0, b1); do16(blk1 + o0 + 16, b2, b3);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 0),  a0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 8),  a1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 16), a2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 24), a3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 32), b0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 40), b1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 48), b2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 56), b3);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_4q_u16_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ l0, const uint8_t* __restrict__ l1,
    const uint8_t* __restrict__ l2, const uint8_t* __restrict__ l3,
    int n_bytes, uint16_t* __restrict__ out4x32
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    for (int half = 0; half < 2; ++half) {
        const size_t h_off = static_cast<size_t>(half) * 16;
        __m128i a0l = zero, a0h = zero, a1l = zero, a1h = zero;
        __m128i a2l = zero, a2h = zero, a3l = zero, a3h = zero;
        for (int m = 0; m < n_bytes; ++m) {
            const size_t o0 = static_cast<size_t>(m) * 32;
            __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + o0 + h_off));
            __m128i lo0 = _mm_and_si128(c0, m0f), hi0 = _mm_and_si128(_mm_srli_epi16(c0, 4), m0f);
            auto step = [&](const uint8_t* lq, __m128i& al, __m128i& ah) {
                __m128i ll = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0));
                __m128i lh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + o0 + 16));
                __m128i vl = _mm_shuffle_epi8(ll, lo0), vh = _mm_shuffle_epi8(lh, hi0);
                if constexpr (LUT7) {
                    __m128i s = _mm_add_epi8(vl, vh);
                    al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
                    ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
                } else {
                    al = _mm_add_epi16(al, _mm_unpacklo_epi8(vl, zero));
                    ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(vl, zero));
                    al = _mm_add_epi16(al, _mm_unpacklo_epi8(vh, zero));
                    ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(vh, zero));
                }
            };
            step(l0, a0l, a0h); step(l1, a1l, a1h); step(l2, a2l, a2h); step(l3, a3l, a3h);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 0  + h_off), a0l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 8  + h_off), a0h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 32 + h_off), a1l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 40 + h_off), a1h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 64 + h_off), a2l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 72 + h_off), a2h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 96 + h_off), a3l);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4x32 + 104 + h_off), a3h);
    }
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk64_1q_u16_kernel(
    const uint8_t* __restrict__ blk0, const uint8_t* __restrict__ blk1,
    const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out64
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    __m128i b0 = zero, b1 = zero, b2 = zero, b3 = zero;
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        __m128i ll = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off));
        __m128i lh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off + 16));
        auto do16 = [&](const uint8_t* bp, __m128i& al, __m128i& ah) {
            __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp));
            __m128i vl = _mm_shuffle_epi8(ll, _mm_and_si128(x, m0f));
            __m128i vh = _mm_shuffle_epi8(lh, _mm_and_si128(_mm_srli_epi16(x, 4), m0f));
            if constexpr (LUT7) {
                __m128i s = _mm_add_epi8(vl, vh);
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
            } else {
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(vl, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(vl, zero));
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(vh, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(vh, zero));
            }
        };
        do16(blk0 + off, a0, a1); do16(blk0 + off + 16, a2, a3);
        do16(blk1 + off, b0, b1); do16(blk1 + off + 16, b2, b3);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 0),  a0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 8),  a1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 16), a2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 24), a3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 32), b0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 40), b1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 48), b2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 56), b3);
}

template <bool LUT7>
static FS_NOINLINE void pq4d_blk32_1q_u16_kernel(
    const uint8_t* __restrict__ blk, const uint8_t* __restrict__ lq, int n_bytes, uint16_t* __restrict__ out32
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        __m128i ll = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off));
        __m128i lh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lq + off + 16));
        auto do16 = [&](const uint8_t* bp, __m128i& al, __m128i& ah) {
            __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp));
            __m128i vl = _mm_shuffle_epi8(ll, _mm_and_si128(x, m0f));
            __m128i vh = _mm_shuffle_epi8(lh, _mm_and_si128(_mm_srli_epi16(x, 4), m0f));
            if constexpr (LUT7) {
                __m128i s = _mm_add_epi8(vl, vh);
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(s, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(s, zero));
            } else {
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(vl, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(vl, zero));
                al = _mm_add_epi16(al, _mm_unpacklo_epi8(vh, zero));
                ah = _mm_add_epi16(ah, _mm_unpackhi_epi8(vh, zero));
            }
        };
        do16(blk + off, a0, a1); do16(blk + off + 16, a2, a3);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 + 0),  a0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 + 8),  a1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 + 16), a2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out32 + 24), a3);
}
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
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
    alignas(64) float cb0[16], cb1[16], cb2[16], cb3[16], cb_hn2[16];
    bool cb_nonfinite = false;
    for (int c = 0; c < 16; ++c) {
        cb0[c] = codebook_f32[c * 4 + 0]; cb1[c] = codebook_f32[c * 4 + 1];
        cb2[c] = codebook_f32[c * 4 + 2]; cb3[c] = codebook_f32[c * 4 + 3];
        cb_hn2[c] = has_scale_bias ? 0.0f : (0.5f * (cb0[c]*cb0[c] + cb1[c]*cb1[c] + cb2[c]*cb2[c] + cb3[c]*cb3[c]));
        if (!std::isfinite(cb0[c]) || !std::isfinite(cb1[c]) || !std::isfinite(cb2[c]) || !std::isfinite(cb3[c]) || !std::isfinite(cb_hn2[c])) {
            cb_nonfinite = true;
        }
    }
    const float qmax_f = static_cast<float>(q_max_int);

    auto build_q = [&](int qi) {
        const float* qr = q_c_rot + static_cast<size_t>(qi) * D;
        FsVec<float> local_t;
        float* t_buf = out_f32_luts ? (out_f32_luts + static_cast<size_t>(qi) * G * 16) : nullptr;
        if (!t_buf) { local_t.resize(static_cast<size_t>(G) * 16); t_buf = local_t.data(); }
        uint8_t* dst = out_luts + static_cast<size_t>(qi) * G * 16;
        bool q_nonfinite = cb_nonfinite;
        if (!q_nonfinite) {
            for (int d = 0; d < D; ++d) {
                if (!std::isfinite(qr[d])) { q_nonfinite = true; break; }
            }
        }
        if (q_nonfinite) {
            out_scales[qi] = std::nanf("");
            out_biases[qi] = std::nanf("");
            std::memset(dst, 0, static_cast<size_t>(G) * 16);
            if (out_f32_luts != nullptr) {
                const float nanv = std::nanf("");
                for (size_t i = 0; i < static_cast<size_t>(G) * 16; ++i) t_buf[i] = nanv;
            }
            return;
        }
        FsVec<float> mins(static_cast<size_t>(G));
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
            float32x4_t v0 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_0), vmulq_f32(q1, c1_0)), vmulq_f32(q2, c2_0)), vmulq_f32(q3, c3_0)), hn_0);
            float32x4_t v1 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_1), vmulq_f32(q1, c1_1)), vmulq_f32(q2, c2_1)), vmulq_f32(q3, c3_1)), hn_1);
            float32x4_t v2 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_2), vmulq_f32(q1, c1_2)), vmulq_f32(q2, c2_2)), vmulq_f32(q3, c3_2)), hn_2);
            float32x4_t v3 = vsubq_f32(vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(q0, c0_3), vmulq_f32(q1, c1_3)), vmulq_f32(q2, c2_3)), vmulq_f32(q3, c3_3)), hn_3);
            float* tg = t_buf + static_cast<size_t>(g) * 16;
            vst1q_f32(tg+0, v0); vst1q_f32(tg+4, v1); vst1q_f32(tg+8, v2); vst1q_f32(tg+12, v3);
            float mn = vminvq_f32(vminq_f32(vminq_f32(v0, v1), vminq_f32(v2, v3)));
            float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
            mins[g] = mn; sum_min += static_cast<double>(mn);
            float span = mx - mn; if (span > max_span) max_span = span;
        }
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
        const __m512 vc0 = _mm512_loadu_ps(cb0), vc1 = _mm512_loadu_ps(cb1);
        const __m512 vc2 = _mm512_loadu_ps(cb2), vc3 = _mm512_loadu_ps(cb3), vhn = _mm512_loadu_ps(cb_hn2);
        for (int g = 0; g < G; ++g) {
            __m512 v = _mm512_mul_ps(_mm512_set1_ps(qr[g * 4 + 0]), vc0);
            v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_set1_ps(qr[g * 4 + 1]), vc1));
            v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_set1_ps(qr[g * 4 + 2]), vc2));
            v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_set1_ps(qr[g * 4 + 3]), vc3));
            v = _mm512_sub_ps(v, vhn);
            _mm512_storeu_ps(t_buf + static_cast<size_t>(g) * 16, v);
            const float mn = _mm512_reduce_min_ps(v);
            const float mx = _mm512_reduce_max_ps(v);
            mins[g] = mn; sum_min += static_cast<double>(mn);
            const float span = mx - mn; if (span > max_span) max_span = span;
        }
#elif FS_X86_64 && FS_ENABLE_AVX2
        const __m256 c0_0 = _mm256_loadu_ps(cb0), c0_1 = _mm256_loadu_ps(cb0 + 8);
        const __m256 c1_0 = _mm256_loadu_ps(cb1), c1_1 = _mm256_loadu_ps(cb1 + 8);
        const __m256 c2_0 = _mm256_loadu_ps(cb2), c2_1 = _mm256_loadu_ps(cb2 + 8);
        const __m256 c3_0 = _mm256_loadu_ps(cb3), c3_1 = _mm256_loadu_ps(cb3 + 8);
        const __m256 hn_0 = _mm256_loadu_ps(cb_hn2), hn_1 = _mm256_loadu_ps(cb_hn2 + 8);
        for (int g = 0; g < G; ++g) {
            __m256 q0 = _mm256_set1_ps(qr[g * 4 + 0]), q1 = _mm256_set1_ps(qr[g * 4 + 1]);
            __m256 q2 = _mm256_set1_ps(qr[g * 4 + 2]), q3 = _mm256_set1_ps(qr[g * 4 + 3]);
            __m256 v0 = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(q0, c0_0), _mm256_mul_ps(q1, c1_0)), _mm256_mul_ps(q2, c2_0)), _mm256_mul_ps(q3, c3_0)), hn_0);
            __m256 v1 = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(q0, c0_1), _mm256_mul_ps(q1, c1_1)), _mm256_mul_ps(q2, c2_1)), _mm256_mul_ps(q3, c3_1)), hn_1);
            float* tg = t_buf + static_cast<size_t>(g) * 16;
            _mm256_storeu_ps(tg + 0, v0); _mm256_storeu_ps(tg + 8, v1);
            __m256 mn8 = _mm256_min_ps(v0, v1), mx8 = _mm256_max_ps(v0, v1);
            __m128 mn4 = _mm_min_ps(_mm256_castps256_ps128(mn8), _mm256_extractf128_ps(mn8, 1));
            __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(mx8), _mm256_extractf128_ps(mx8, 1));
            mn4 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4)); mn4 = _mm_min_ss(mn4, _mm_shuffle_ps(mn4, mn4, 1));
            mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4)); mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
            const float mn = _mm_cvtss_f32(mn4), mx = _mm_cvtss_f32(mx4);
            mins[g] = mn; sum_min += static_cast<double>(mn);
            const float span = mx - mn; if (span > max_span) max_span = span;
        }
#elif FS_X86_64 && FS_ENABLE_SSE42
        const __m128 c0_0=_mm_loadu_ps(cb0+0), c0_1=_mm_loadu_ps(cb0+4), c0_2=_mm_loadu_ps(cb0+8), c0_3=_mm_loadu_ps(cb0+12);
        const __m128 c1_0=_mm_loadu_ps(cb1+0), c1_1=_mm_loadu_ps(cb1+4), c1_2=_mm_loadu_ps(cb1+8), c1_3=_mm_loadu_ps(cb1+12);
        const __m128 c2_0=_mm_loadu_ps(cb2+0), c2_1=_mm_loadu_ps(cb2+4), c2_2=_mm_loadu_ps(cb2+8), c2_3=_mm_loadu_ps(cb2+12);
        const __m128 c3_0=_mm_loadu_ps(cb3+0), c3_1=_mm_loadu_ps(cb3+4), c3_2=_mm_loadu_ps(cb3+8), c3_3=_mm_loadu_ps(cb3+12);
        const __m128 hn_0=_mm_loadu_ps(cb_hn2+0), hn_1=_mm_loadu_ps(cb_hn2+4), hn_2=_mm_loadu_ps(cb_hn2+8), hn_3=_mm_loadu_ps(cb_hn2+12);
        for (int g = 0; g < G; ++g) {
            __m128 q0=_mm_set1_ps(qr[g*4+0]), q1=_mm_set1_ps(qr[g*4+1]), q2=_mm_set1_ps(qr[g*4+2]), q3=_mm_set1_ps(qr[g*4+3]);
            __m128 v0 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(q0,c0_0),_mm_mul_ps(q1,c1_0)),_mm_mul_ps(q2,c2_0)),_mm_mul_ps(q3,c3_0)), hn_0);
            __m128 v1 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(q0,c0_1),_mm_mul_ps(q1,c1_1)),_mm_mul_ps(q2,c2_1)),_mm_mul_ps(q3,c3_1)), hn_1);
            __m128 v2 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(q0,c0_2),_mm_mul_ps(q1,c1_2)),_mm_mul_ps(q2,c2_2)),_mm_mul_ps(q3,c3_2)), hn_2);
            __m128 v3 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(q0,c0_3),_mm_mul_ps(q1,c1_3)),_mm_mul_ps(q2,c2_3)),_mm_mul_ps(q3,c3_3)), hn_3);
            float* tg = t_buf + static_cast<size_t>(g) * 16;
            _mm_storeu_ps(tg+0, v0); _mm_storeu_ps(tg+4, v1); _mm_storeu_ps(tg+8, v2); _mm_storeu_ps(tg+12, v3);
            __m128 mn4 = _mm_min_ps(_mm_min_ps(v0, v1), _mm_min_ps(v2, v3));
            __m128 mx4 = _mm_max_ps(_mm_max_ps(v0, v1), _mm_max_ps(v2, v3));
            mn4 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4)); mn4 = _mm_min_ss(mn4, _mm_shuffle_ps(mn4, mn4, 1));
            mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4)); mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
            const float mn = _mm_cvtss_f32(mn4), mx = _mm_cvtss_f32(mx4);
            mins[g] = mn; sum_min += static_cast<double>(mn);
            const float span = mx - mn; if (span > max_span) max_span = span;
        }
#else
        for (int g = 0; g < G; ++g) {
            const float q0=qr[g*4+0], q1=qr[g*4+1], q2=qr[g*4+2], q3=qr[g*4+3];
            float* tg = t_buf + static_cast<size_t>(g) * 16;
            float mn = 1e30f, mx = -1e30f;
            for (int c = 0; c < 16; ++c) {
                float v = (((q0*cb0[c] + q1*cb1[c]) + q2*cb2[c]) + q3*cb3[c]) - cb_hn2[c];
                tg[c] = v; if (v < mn) mn = v; if (v > mx) mx = v;
            }
            mins[g] = mn; sum_min += static_cast<double>(mn);
            float span = mx - mn; if (span > max_span) max_span = span;
        }
#endif
        if (!std::isfinite(max_span) || !std::isfinite(sum_min)) {
            out_scales[qi] = std::nanf("");
            out_biases[qi] = std::nanf("");
            std::memset(dst, 0, static_cast<size_t>(G) * 16);
            if (out_f32_luts != nullptr) {
                const float nanv = std::nanf("");
                for (size_t i = 0; i < static_cast<size_t>(G) * 16; ++i) t_buf[i] = nanv;
            }
            return;
        }
        const float sc = (max_span > 1e-12f) ? (max_span / qmax_f) : 0.0f;
        const float inv_sc = (max_span > 1e-12f) ? (qmax_f / max_span) : 0.0f;
        out_scales[qi] = sc; out_biases[qi] = static_cast<float>(sum_min);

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
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
        const __m512 v_inv = _mm512_set1_ps(inv_sc);
        const __m512 v_zero = _mm512_setzero_ps();
        const __m512 v_qmax = _mm512_set1_ps(qmax_f);
        for (int g = 0; g < G; ++g) {
            __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(t_buf + static_cast<size_t>(g) * 16), _mm512_set1_ps(mins[g])), v_inv);
            x = _mm512_max_ps(v_zero, _mm512_min_ps(v_qmax, x));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(g) * 16), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(x)));
        }
#elif FS_X86_64 && FS_ENABLE_AVX2
        const __m256 v_inv = _mm256_set1_ps(inv_sc);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_qmax = _mm256_set1_ps(qmax_f);
        for (int g = 0; g < G; ++g) {
            const __m256 v_mn = _mm256_set1_ps(mins[g]);
            const float* tg = t_buf + static_cast<size_t>(g) * 16;
            __m256 x0 = _mm256_max_ps(v_zero, _mm256_min_ps(v_qmax, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(tg), v_mn), v_inv)));
            __m256 x1 = _mm256_max_ps(v_zero, _mm256_min_ps(v_qmax, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(tg + 8), v_mn), v_inv)));
            __m256i i0 = _mm256_cvtps_epi32(x0), i1 = _mm256_cvtps_epi32(x1);
            __m128i p0 = _mm_packus_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packus_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(g) * 16), _mm_packus_epi16(p0, p1));
        }
#elif FS_X86_64 && FS_ENABLE_SSE42
        const __m128 v_inv = _mm_set1_ps(inv_sc);
        const __m128 v_zero = _mm_setzero_ps();
        const __m128 v_qmax = _mm_set1_ps(qmax_f);
        for (int g = 0; g < G; ++g) {
            const __m128 v_mn = _mm_set1_ps(mins[g]);
            const float* tg = t_buf + static_cast<size_t>(g) * 16;
            auto q4 = [&](int off) -> __m128i {
                __m128 x = _mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(tg + off), v_mn), v_inv);
                return _mm_cvtps_epi32(_mm_max_ps(v_zero, _mm_min_ps(v_qmax, x)));
            };
            __m128i p0 = _mm_packus_epi32(q4(0), q4(4));
            __m128i p1 = _mm_packus_epi32(q4(8), q4(12));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(g) * 16), _mm_packus_epi16(p0, p1));
        }
#else
        for (int g = 0; g < G; ++g) {
            const float mn = mins[g];
            const float* tg = t_buf + static_cast<size_t>(g) * 16;
            uint8_t* dg = dst + static_cast<size_t>(g) * 16;
            for (int c = 0; c < 16; ++c) {
                int iv = static_cast<int>(std::lrintf((tg[c] - mn) * inv_sc));
                dg[c] = static_cast<uint8_t>(fs_max(0, fs_min(q_max_int, iv)));
            }
        }
#endif
    };

    // Only pay a separate barrier for LUT build when Q >= 64!
    if (workers > 1 && Q >= 64) {
        const int nt = fs_min(workers, Q);
        parallel_for_chunks(nt, [&](int tid) {
            const int q0 = (tid * Q) / nt, q1 = ((tid + 1) * Q) / nt;
            for (int qi = q0; qi < q1; ++qi) build_q(qi);
        });
    } else {
        for (int qi = 0; qi < Q; ++qi) build_q(qi);
    }
}
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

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
        const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 1]);
        if (bd > 0.0f) return (std::isnan(q_const) || std::isnan(sum)) ? std::nanf("") : 0.0f;
        return q_const + bd + sum * fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 0]);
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
        const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 1]);
        if (bd > 0.0f) return (std::isnan(q_const) || std::isnan(sum)) ? std::nanf("") : 0.0f;
        return q_const + bd + sum * fp16_bits_to_f32(sb_u16[static_cast<size_t>(doc_id)*2 + 0]);
    }
    return q_const + sum;
}

#if FS_HAS_PQ4D_FAST_U16
static inline void pq4d_finalize_u16buf_to_f32(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    int j = 0;
    const bool q_bad = std::isnan(q_const) || std::isnan(lut_scale);
    const float z_val = q_bad ? std::nanf("") : 0.0f;
#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
    const float32x4_t v_sc = vdupq_n_f32(lut_scale);
    const float32x4_t v_bi = vdupq_n_f32(lut_bias);
    const float32x4_t v_qc = vdupq_n_f32(q_const);
    const float32x4_t v_base = vdupq_n_f32(q_const + lut_bias);
    if (sb_u16 != nullptr) {
        const float32x4_t v_z = vdupq_n_f32(0.0f);
        const float32x4_t v_zout = vdupq_n_f32(z_val);
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            float32x4_t r0 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
            float32x4_t r1 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
            float16x4x2_t sb0 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j)*2));
            float16x4x2_t sb1 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j + 4)*2));
            float32x4_t b0 = vcvt_f32_f16(sb0.val[1]);
            float32x4_t b1 = vcvt_f32_f16(sb1.val[1]);
            float32x4_t s0 = vbslq_f32(vcgtq_f32(b0, v_z), v_zout, vmlaq_f32(vaddq_f32(v_qc, b0), r0, vcvt_f32_f16(sb0.val[0])));
            float32x4_t s1 = vbslq_f32(vcgtq_f32(b1, v_z), v_zout, vmlaq_f32(vaddq_f32(v_qc, b1), r1, vcvt_f32_f16(sb1.val[0])));
            vst1q_f32(out_f32 + j, s0);
            vst1q_f32(out_f32 + j + 4, s1);
        }
    } else {
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            vst1q_f32(out_f32 + j,     vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc));
            vst1q_f32(out_f32 + j + 4, vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc));
        }
    }
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256 v_sc = _mm256_set1_ps(lut_scale);
    const __m256 v_bi = _mm256_set1_ps(lut_bias);
    const __m256 v_qc = _mm256_set1_ps(q_const);
    const __m256 v_base = _mm256_set1_ps(q_const + lut_bias);
    if (sb_u16 != nullptr) {
#if FS_ENABLE_F16C
        const __m256 v_z = _mm256_setzero_ps();
        const __m256 v_zout = _mm256_set1_ps(z_val);
        for (; j + 8 <= valid; j += 8) {
            __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + j))));
            __m256 raw = fs_fmadd_ps256(vf, v_sc, v_bi);
            __m256 p0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb_u16 + static_cast<size_t>(d_base + j) * 2)));
            __m256 p1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb_u16 + static_cast<size_t>(d_base + j + 4) * 2)));
            __m256 d_sc = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p0, p1, 0x88)), 0xD8));
            __m256 d_bi = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p0, p1, 0xDD)), 0xD8));
            __m256 s = _mm256_blendv_ps(fs_fmadd_ps256(raw, d_sc, _mm256_add_ps(v_qc, d_bi)), v_zout, _mm256_cmp_ps(d_bi, v_z, _CMP_GT_OQ));
            _mm256_storeu_ps(out_f32 + j, s);
        }
#else
        (void)v_bi; (void)v_qc;
#endif
    } else {
        for (; j + 8 <= valid; j += 8) {
            __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + j))));
            _mm256_storeu_ps(out_f32 + j, fs_fmadd_ps256(vf, v_sc, v_base));
        }
    }
#elif FS_X86_64 && FS_ENABLE_SSE42
    if (sb_u16 == nullptr) {
        const __m128 v_sc = _mm_set1_ps(lut_scale);
        const __m128 v_base = _mm_set1_ps(q_const + lut_bias);
        for (; j + 4 <= valid; j += 4) {
            __m128 vf = _mm_cvtepi32_ps(_mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sums16 + j))));
            _mm_storeu_ps(out_f32 + j, _mm_add_ps(v_base, _mm_mul_ps(vf, v_sc)));
        }
    }
#endif
    if (sb_u16 != nullptr) {
        for (; j < valid; ++j) {
            const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+1]);
            if (bd > 0.0f) {
                out_f32[j] = z_val;
            } else {
                float raw = lut_bias + static_cast<float>(sums16[j]) * lut_scale;
                out_f32[j] = q_const + bd + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+0]);
            }
        }
    } else {
        for (; j < valid; ++j) out_f32[j] = (q_const + lut_bias) + static_cast<float>(sums16[j]) * lut_scale;
    }
}

// Fused u16->f32 finalize returning block max in registers (0 extra loads, 0 DRAM writes!).
static inline float pq4d_finalize_u16buf_to_f32_max(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, float* __restrict__ out_f32
) {
    int j = 0;
    float mx = -1e30f;
    const bool q_bad = std::isnan(q_const) || std::isnan(lut_scale);
    const float z_val = q_bad ? std::nanf("") : 0.0f;
#if FS_ARM64 && FS_ENABLE_DOTPROD && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__FLT16_MANT_DIG__))
    const float32x4_t v_sc = vdupq_n_f32(lut_scale);
    const float32x4_t v_bi = vdupq_n_f32(lut_bias);
    const float32x4_t v_qc = vdupq_n_f32(q_const);
    const float32x4_t v_base = vdupq_n_f32(q_const + lut_bias);
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    if (sb_u16 != nullptr) {
        const float32x4_t v_z = vdupq_n_f32(0.0f);
        const float32x4_t v_zout = vdupq_n_f32(z_val);
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            float32x4_t r0 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
            float32x4_t r1 = vmlaq_f32(v_bi, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
            float16x4x2_t sb0 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j)*2));
            float16x4x2_t sb1 = vld2_f16(reinterpret_cast<const __fp16*>(sb_u16 + static_cast<size_t>(d_base + j + 4)*2));
            float32x4_t b0 = vcvt_f32_f16(sb0.val[1]);
            float32x4_t b1 = vcvt_f32_f16(sb1.val[1]);
            float32x4_t s0 = vbslq_f32(vcgtq_f32(b0, v_z), v_zout, vmlaq_f32(vaddq_f32(v_qc, b0), r0, vcvt_f32_f16(sb0.val[0])));
            float32x4_t s1 = vbslq_f32(vcgtq_f32(b1, v_z), v_zout, vmlaq_f32(vaddq_f32(v_qc, b1), r1, vcvt_f32_f16(sb1.val[0])));
            if (out_f32 != nullptr) { vst1q_f32(out_f32 + j, s0); vst1q_f32(out_f32 + j + 4, s1); }
            vmx = vmaxq_f32(vmx, vmaxq_f32(s0, s1));
        }
    } else {
        for (; j + 8 <= valid; j += 8) {
            uint16x8_t a = vld1q_u16(sums16 + j);
            float32x4_t s0 = vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), v_sc);
            float32x4_t s1 = vmlaq_f32(v_base, vcvtq_f32_u32(vmovl_high_u16(a)), v_sc);
            if (out_f32 != nullptr) { vst1q_f32(out_f32 + j, s0); vst1q_f32(out_f32 + j + 4, s1); }
            vmx = vmaxq_f32(vmx, vmaxq_f32(s0, s1));
        }
    }
    if (j > 0) mx = vmaxvq_f32(vmx);
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256 v_sc = _mm256_set1_ps(lut_scale);
    const __m256 v_bi = _mm256_set1_ps(lut_bias);
    const __m256 v_qc = _mm256_set1_ps(q_const);
    const __m256 v_base = _mm256_set1_ps(q_const + lut_bias);
    __m256 vmx = _mm256_set1_ps(-1e30f);
    if (sb_u16 != nullptr) {
#if FS_ENABLE_F16C
        const __m256 v_z = _mm256_setzero_ps();
        const __m256 v_zout = _mm256_set1_ps(z_val);
        for (; j + 8 <= valid; j += 8) {
            __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + j))));
            __m256 raw = fs_fmadd_ps256(vf, v_sc, v_bi);
            __m256 p0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb_u16 + static_cast<size_t>(d_base + j) * 2)));
            __m256 p1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb_u16 + static_cast<size_t>(d_base + j + 4) * 2)));
            __m256 d_sc = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p0, p1, 0x88)), 0xD8));
            __m256 d_bi = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(p0, p1, 0xDD)), 0xD8));
            __m256 s = _mm256_blendv_ps(fs_fmadd_ps256(raw, d_sc, _mm256_add_ps(v_qc, d_bi)), v_zout, _mm256_cmp_ps(d_bi, v_z, _CMP_GT_OQ));
            if (out_f32 != nullptr) _mm256_storeu_ps(out_f32 + j, s);
            vmx = _mm256_max_ps(vmx, s);
        }
#else
        (void)v_bi; (void)v_qc;
#endif
    } else {
        for (; j + 8 <= valid; j += 8) {
            __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + j))));
            __m256 s = fs_fmadd_ps256(vf, v_sc, v_base);
            if (out_f32 != nullptr) _mm256_storeu_ps(out_f32 + j, s);
            vmx = _mm256_max_ps(vmx, s);
        }
    }
    if (j > 0) {
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmx), _mm256_extractf128_ps(vmx, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        mx = _mm_cvtss_f32(m128);
    }
#elif FS_X86_64 && FS_ENABLE_SSE42
    if (sb_u16 == nullptr) {
        const __m128 v_sc = _mm_set1_ps(lut_scale);
        const __m128 v_base = _mm_set1_ps(q_const + lut_bias);
        __m128 vmx = _mm_set1_ps(-1e30f);
        for (; j + 4 <= valid; j += 4) {
            __m128 vf = _mm_cvtepi32_ps(_mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sums16 + j))));
            __m128 s = _mm_add_ps(v_base, _mm_mul_ps(vf, v_sc));
            if (out_f32 != nullptr) _mm_storeu_ps(out_f32 + j, s);
            vmx = _mm_max_ps(vmx, s);
        }
        if (j > 0) {
            vmx = _mm_max_ps(vmx, _mm_movehl_ps(vmx, vmx));
            vmx = _mm_max_ss(vmx, _mm_shuffle_ps(vmx, vmx, 1));
            mx = _mm_cvtss_f32(vmx);
        }
    }
#endif
    if (sb_u16 != nullptr) {
        for (; j < valid; ++j) {
            const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+1]);
            float s;
            if (bd > 0.0f) {
                s = z_val;
            } else {
                float raw = lut_bias + static_cast<float>(sums16[j]) * lut_scale;
                s = q_const + bd + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+0]);
            }
            if (out_f32 != nullptr) out_f32[j] = s;
            if (std::isnan(s) || s > mx) mx = s;
        }
    } else {
        for (; j < valid; ++j) {
            float s = (q_const + lut_bias) + static_cast<float>(sums16[j]) * lut_scale;
            if (out_f32 != nullptr) out_f32[j] = s;
            if (std::isnan(s) || s > mx) mx = s;
        }
    }
    return q_bad ? std::nanf("") : mx;
}

static FS_NOINLINE void pq4d_push_f32_to_heap(const float* __restrict__ sc, int valid, int d_base, FlatTopK& heap) {
    for (int j = 0; j < valid; ++j) {
        if (heap.size < heap.cap || sc[j] > heap.thresh) heap.push(sc[j], d_base + j);
    }
}

static inline uint16_t pq4d_u16buf_max32(const uint16_t* __restrict__ sums16) {
#if FS_ARM64 && FS_ENABLE_DOTPROD
    uint16x8_t m01 = vmaxq_u16(vld1q_u16(sums16+0), vld1q_u16(sums16+8));
    uint16x8_t m23 = vmaxq_u16(vld1q_u16(sums16+16), vld1q_u16(sums16+24));
    return vmaxvq_u16(vmaxq_u16(m01, m23));
#elif FS_X86_64 && FS_ENABLE_AVX2
    __m256i m256 = _mm256_max_epu16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums16)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums16 + 16))
    );
    __m128i m128 = _mm_max_epu16(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    m128 = _mm_max_epu16(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_max_epu16(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_max_epu16(m128, _mm_srli_si128(m128, 2));
    return static_cast<uint16_t>(_mm_cvtsi128_si32(m128) & 0xFFFF);
#elif FS_X86_64 && FS_ENABLE_SSE42
    __m128i m01 = _mm_max_epu16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + 0)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + 8))
    );
    __m128i m23 = _mm_max_epu16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + 16)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sums16 + 24))
    );
    __m128i m = _mm_max_epu16(m01, m23);
    m = _mm_max_epu16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu16(m, _mm_srli_si128(m, 2));
    return static_cast<uint16_t>(_mm_cvtsi128_si32(m) & 0xFFFF);
#else
    uint16_t mx = 0;
    for (int j = 0; j < 32; ++j) if (sums16[j] > mx) mx = sums16[j];
    return mx;
#endif
}

static inline void pq4d_push_u16buf_topk(
    const uint16_t* __restrict__ sums16, int valid,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, FlatTopK& heap
) {
    if (std::isnan(q_const) || std::isnan(lut_scale)) return;
    if (sb_u16 == nullptr && valid == 32 && heap.size == heap.cap) {
        const uint16_t mx = pq4d_u16buf_max32(sums16);
        if ((q_const + lut_bias) + static_cast<float>(mx) * lut_scale <= heap.thresh) return;
    }
    alignas(32) float sc[32];
    const float bmax = pq4d_finalize_u16buf_to_f32_max(sums16, valid, lut_scale, lut_bias, q_const, sb_u16, d_base, sc);
    if (heap.size < heap.cap || bmax > heap.thresh) {
        pq4d_push_f32_to_heap(sc, valid, d_base, heap);
    }
}

static inline void pq4d_push_u16buf_topk_masked(
    const uint16_t* __restrict__ sums16, int valid, uint32_t blk_mask,
    float lut_scale, float lut_bias, float q_const,
    const uint16_t* __restrict__ sb_u16, int d_base, FlatTopK& heap
) {
    if (blk_mask == 0u || std::isnan(q_const) || std::isnan(lut_scale)) return;
    if (valid == 32 && blk_mask == 0xFFFFFFFFu) {
        pq4d_push_u16buf_topk(sums16, valid, lut_scale, lut_bias, q_const, sb_u16, d_base, heap);
        return;
    }
    alignas(32) float sc[32];
    const float bmax = pq4d_finalize_u16buf_to_f32_max(sums16, valid, lut_scale, lut_bias, q_const, sb_u16, d_base, sc);
    if (heap.size < heap.cap || bmax > heap.thresh) {
        uint32_t m = blk_mask;
        while (m != 0u) {
            const int j = ctz64(static_cast<uint64_t>(m));
            m &= (m - 1u);
            if (j < valid && (heap.size < heap.cap || sc[j] > heap.thresh)) {
                heap.push(sc[j], d_base + j);
            }
        }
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
        const int m1 = fs_min(n_bytes, m0 + step_m);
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
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    std::memset(out32, 0, 32 * sizeof(uint32_t));
    const int step_m = LUT7 ? 256 : 128;
    for (int m0 = 0; m0 < n_bytes; m0 += step_m) {
        const int chunk = fs_min(n_bytes - m0, step_m);
        alignas(32) uint16_t tmp16[32];
        pq4d_blk32_1q_u16_kernel<LUT7>(blk + static_cast<size_t>(m0) * 32, lut_q + static_cast<size_t>(m0) * 32, chunk, tmp16);
        for (int j = 0; j < 32; ++j) out32[j] += tmp16[j];
    }
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    std::memset(out32, 0, 32 * sizeof(uint32_t));
    const int step_m = LUT7 ? 256 : 128;
    for (int m0 = 0; m0 < n_bytes; m0 += step_m) {
        const int m1 = fs_min(n_bytes, m0 + step_m);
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
#elif FS_X86_64 && FS_ENABLE_SSE42
    std::memset(out32, 0, 32 * sizeof(uint32_t));
    const int step_m = LUT7 ? 256 : 128;
    for (int m0 = 0; m0 < n_bytes; m0 += step_m) {
        const int chunk = fs_min(n_bytes - m0, step_m);
        alignas(16) uint16_t tmp16[32];
        pq4d_blk32_1q_u16_kernel<LUT7>(blk + static_cast<size_t>(m0) * 32, lut_q + static_cast<size_t>(m0) * 32, chunk, tmp16);
        for (int j = 0; j < 32; ++j) out32[j] += tmp16[j];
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
        const bool q_bad = std::isnan(q_const) || std::isnan(lut_scale);
        const float z_val = q_bad ? std::nanf("") : 0.0f;
        for (int j = 0; j < count; ++j) {
            const float bd = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+1]);
            if (bd > 0.0f) {
                out_f32[j] = z_val;
            } else {
                float raw = lut_bias + static_cast<float>(sums[j]) * lut_scale;
                out_f32[j] = q_const + bd + raw * fp16_bits_to_f32(sb_u16[static_cast<size_t>(d_base+j)*2+0]);
            }
        }
    } else {
        const float base = q_const + lut_bias;
        for (int j = 0; j < count; ++j) out_f32[j] = base + static_cast<float>(sums[j]) * lut_scale;
    }
}

// Exact int21 (7+7+7 bit) Split-3-Byte LUT FastScan for pq4d_c16 (<= 3e-7 FP32 parity, < 1 MiB LUT).
static FS_NOINLINE void pq4d_blk32_1q_int21_kernel(
    const uint8_t* __restrict__ blk,
    const uint8_t* __restrict__ lut0,
    const uint8_t* __restrict__ lut1,
    const int8_t* __restrict__ lut2,
    int n_bytes,
    int32_t* __restrict__ out32
) {
    std::memset(out32, 0, 32 * sizeof(int32_t));
#if FS_ARM64 && FS_ENABLE_DOTPROD
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    for (int m0 = 0; m0 < n_bytes; m0 += 128) {
        const int m1 = fs_min(n_bytes, m0 + 128);
        uint16x8_t a0_0 = vdupq_n_u16(0), a0_1 = vdupq_n_u16(0), a0_2 = vdupq_n_u16(0), a0_3 = vdupq_n_u16(0);
        uint16x8_t a1_0 = vdupq_n_u16(0), a1_1 = vdupq_n_u16(0), a1_2 = vdupq_n_u16(0), a1_3 = vdupq_n_u16(0);
        int16x8_t  a2_0 = vdupq_n_s16(0), a2_1 = vdupq_n_s16(0), a2_2 = vdupq_n_s16(0), a2_3 = vdupq_n_s16(0);
        for (int m = m0; m < m1; ++m) {
            const size_t off = static_cast<size_t>(m) * 32;
            const uint8x16_t c0 = vld1q_u8(blk + off), c1 = vld1q_u8(blk + off + 16);
            const uint8x16_t lo0 = vandq_u8(c0, mask0f), hi0 = vshrq_n_u8(c0, 4);
            const uint8x16_t lo1 = vandq_u8(c1, mask0f), hi1 = vshrq_n_u8(c1, 4);

            const uint8x16_t l0l = vld1q_u8(lut0 + off), l0h = vld1q_u8(lut0 + off + 16);
            const uint8x16_t s00 = vaddq_u8(vqtbl1q_u8(l0l, lo0), vqtbl1q_u8(l0h, hi0));
            const uint8x16_t s01 = vaddq_u8(vqtbl1q_u8(l0l, lo1), vqtbl1q_u8(l0h, hi1));
            a0_0 = vaddw_u8(a0_0, vget_low_u8(s00)); a0_1 = vaddw_high_u8(a0_1, s00);
            a0_2 = vaddw_u8(a0_2, vget_low_u8(s01)); a0_3 = vaddw_high_u8(a0_3, s01);

            const uint8x16_t l1l = vld1q_u8(lut1 + off), l1h = vld1q_u8(lut1 + off + 16);
            const uint8x16_t s10 = vaddq_u8(vqtbl1q_u8(l1l, lo0), vqtbl1q_u8(l1h, hi0));
            const uint8x16_t s11 = vaddq_u8(vqtbl1q_u8(l1l, lo1), vqtbl1q_u8(l1h, hi1));
            a1_0 = vaddw_u8(a1_0, vget_low_u8(s10)); a1_1 = vaddw_high_u8(a1_1, s10);
            a1_2 = vaddw_u8(a1_2, vget_low_u8(s11)); a1_3 = vaddw_high_u8(a1_3, s11);

            const int8x16_t l2l = vld1q_s8(lut2 + off), l2h = vld1q_s8(lut2 + off + 16);
            const int8x16_t s20 = vaddq_s8(vqtbl1q_s8(l2l, lo0), vqtbl1q_s8(l2h, hi0));
            const int8x16_t s21 = vaddq_s8(vqtbl1q_s8(l2l, lo1), vqtbl1q_s8(l2h, hi1));
            a2_0 = vaddw_s8(a2_0, vget_low_s8(s20)); a2_1 = vaddw_high_s8(a2_1, s20);
            a2_2 = vaddw_s8(a2_2, vget_low_s8(s21)); a2_3 = vaddw_high_s8(a2_3, s21);
        }
        auto flush8 = [](int32_t* dst, uint16x8_t v0, uint16x8_t v1, int16x8_t v2) {
            int32x4_t c0 = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(v2), 14), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(v1), 7))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v0))));
            int32x4_t c1 = vaddq_s32(vaddq_s32(vshll_high_n_s16(v2, 14), vreinterpretq_s32_u32(vshll_high_n_u16(v1, 7))), vreinterpretq_s32_u32(vmovl_high_u16(v0)));
            vst1q_s32(dst + 0, vaddq_s32(vld1q_s32(dst + 0), c0));
            vst1q_s32(dst + 4, vaddq_s32(vld1q_s32(dst + 4), c1));
        };
        flush8(out32 +  0, a0_0, a1_0, a2_0);
        flush8(out32 +  8, a0_1, a1_1, a2_1);
        flush8(out32 + 16, a0_2, a1_2, a2_2);
        flush8(out32 + 24, a0_3, a1_3, a2_3);
    }
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    auto bcast = [](const void* p) -> __m256i {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    };
    for (int m0 = 0; m0 < n_bytes; m0 += 128) {
        const int m1 = fs_min(n_bytes, m0 + 128);
        __m256i a0_lo = zero, a0_hi = zero;
        __m256i a1_lo = zero, a1_hi = zero;
        __m256i a2_lo = zero, a2_hi = zero;
        for (int m = m0; m < m1; ++m) {
            const size_t off = static_cast<size_t>(m) * 32;
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + off));
            const __m256i lo = _mm256_and_si256(c, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), mask0f);

            const __m256i s0 = _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lut0 + off), lo), _mm256_shuffle_epi8(bcast(lut0 + off + 16), hi));
            a0_lo = _mm256_add_epi16(a0_lo, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s0)));
            a0_hi = _mm256_add_epi16(a0_hi, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s0, 1)));

            const __m256i s1 = _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lut1 + off), lo), _mm256_shuffle_epi8(bcast(lut1 + off + 16), hi));
            a1_lo = _mm256_add_epi16(a1_lo, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s1)));
            a1_hi = _mm256_add_epi16(a1_hi, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s1, 1)));

            const __m256i s2 = _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lut2 + off), lo), _mm256_shuffle_epi8(bcast(lut2 + off + 16), hi));
            a2_lo = _mm256_add_epi16(a2_lo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s2)));
            a2_hi = _mm256_add_epi16(a2_hi, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s2, 1)));
        }
        auto flush16 = [](int32_t* dst, __m256i v0, __m256i v1, __m256i v2) {
            __m256i c0 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v2)), 14),
                                 _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v1)), 7)),
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v0))
            );
            __m256i c1 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v2, 1)), 14),
                                 _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v1, 1)), 7)),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v0, 1))
            );
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0)), c0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 8)), c1));
        };
        flush16(out32 +  0, a0_lo, a1_lo, a2_lo);
        flush16(out32 + 16, a0_hi, a1_hi, a2_hi);
    }
#elif FS_X86_64 && FS_ENABLE_SSE42
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    for (int m0 = 0; m0 < n_bytes; m0 += 128) {
        const int m1 = fs_min(n_bytes, m0 + 128);
        __m128i a0_0 = zero, a0_1 = zero, a0_2 = zero, a0_3 = zero;
        __m128i a1_0 = zero, a1_1 = zero, a1_2 = zero, a1_3 = zero;
        __m128i a2_0 = zero, a2_1 = zero, a2_2 = zero, a2_3 = zero;
        for (int m = m0; m < m1; ++m) {
            const size_t off = static_cast<size_t>(m) * 32;
            const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + off));
            const __m128i c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + off + 16));
            const __m128i lo0 = _mm_and_si128(c0, mask0f), hi0 = _mm_and_si128(_mm_srli_epi16(c0, 4), mask0f);
            const __m128i lo1 = _mm_and_si128(c1, mask0f), hi1 = _mm_and_si128(_mm_srli_epi16(c1, 4), mask0f);

            const __m128i l0l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut0 + off));
            const __m128i l0h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut0 + off + 16));
            const __m128i s00 = _mm_add_epi8(_mm_shuffle_epi8(l0l, lo0), _mm_shuffle_epi8(l0h, hi0));
            const __m128i s01 = _mm_add_epi8(_mm_shuffle_epi8(l0l, lo1), _mm_shuffle_epi8(l0h, hi1));
            a0_0 = _mm_add_epi16(a0_0, _mm_cvtepu8_epi16(s00)); a0_1 = _mm_add_epi16(a0_1, _mm_cvtepu8_epi16(_mm_srli_si128(s00, 8)));
            a0_2 = _mm_add_epi16(a0_2, _mm_cvtepu8_epi16(s01)); a0_3 = _mm_add_epi16(a0_3, _mm_cvtepu8_epi16(_mm_srli_si128(s01, 8)));

            const __m128i l1l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut1 + off));
            const __m128i l1h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut1 + off + 16));
            const __m128i s10 = _mm_add_epi8(_mm_shuffle_epi8(l1l, lo0), _mm_shuffle_epi8(l1h, hi0));
            const __m128i s11 = _mm_add_epi8(_mm_shuffle_epi8(l1l, lo1), _mm_shuffle_epi8(l1h, hi1));
            a1_0 = _mm_add_epi16(a1_0, _mm_cvtepu8_epi16(s10)); a1_1 = _mm_add_epi16(a1_1, _mm_cvtepu8_epi16(_mm_srli_si128(s10, 8)));
            a1_2 = _mm_add_epi16(a1_2, _mm_cvtepu8_epi16(s11)); a1_3 = _mm_add_epi16(a1_3, _mm_cvtepu8_epi16(_mm_srli_si128(s11, 8)));

            const __m128i l2l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut2 + off));
            const __m128i l2h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut2 + off + 16));
            const __m128i s20 = _mm_add_epi8(_mm_shuffle_epi8(l2l, lo0), _mm_shuffle_epi8(l2h, hi0));
            const __m128i s21 = _mm_add_epi8(_mm_shuffle_epi8(l2l, lo1), _mm_shuffle_epi8(l2h, hi1));
            a2_0 = _mm_add_epi16(a2_0, _mm_cvtepi8_epi16(s20)); a2_1 = _mm_add_epi16(a2_1, _mm_cvtepi8_epi16(_mm_srli_si128(s20, 8)));
            a2_2 = _mm_add_epi16(a2_2, _mm_cvtepi8_epi16(s21)); a2_3 = _mm_add_epi16(a2_3, _mm_cvtepi8_epi16(_mm_srli_si128(s21, 8)));
        }
        auto flush8 = [](int32_t* dst, __m128i v0, __m128i v1, __m128i v2) {
            __m128i c0 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(v2), 14), _mm_slli_epi32(_mm_cvtepu16_epi32(v1), 7)), _mm_cvtepu16_epi32(v0));
            __m128i c1 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(v2, 8)), 14), _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(v1, 8)), 7)), _mm_cvtepu16_epi32(_mm_srli_si128(v0, 8)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0)), c0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 4)), c1));
        };
        flush8(out32 +  0, a0_0, a1_0, a2_0);
        flush8(out32 +  8, a0_1, a1_1, a2_1);
        flush8(out32 + 16, a0_2, a1_2, a2_2);
        flush8(out32 + 24, a0_3, a1_3, a2_3);
    }
#else
    int32_t s0[32] = {}, s1[32] = {}, s2[32] = {};
    for (int m = 0; m < n_bytes; ++m) {
        const size_t off = static_cast<size_t>(m) * 32;
        const uint8_t* bp = blk + off;
        const uint8_t* l0l = lut0 + off, *l0h = l0l + 16;
        const uint8_t* l1l = lut1 + off, *l1h = l1l + 16;
        const int8_t*  l2l = lut2 + off, *l2h = l2l + 16;
        for (int j = 0; j < 32; ++j) {
            const uint8_t b = bp[j];
            const uint8_t lo = b & 0x0Fu, hi = b >> 4;
            s0[j] += static_cast<int32_t>(l0l[lo]) + static_cast<int32_t>(l0h[hi]);
            s1[j] += static_cast<int32_t>(l1l[lo]) + static_cast<int32_t>(l1h[hi]);
            s2[j] += static_cast<int32_t>(l2l[lo]) + static_cast<int32_t>(l2h[hi]);
        }
    }
    for (int j = 0; j < 32; ++j) out32[j] = (s2[j] * 16384) + (s1[j] * 128) + s0[j];
#endif
}

static void pq4d_c16_scores_int21_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int max_threads, float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    const int G = D / 4, n_bytes = D / 8, n_blocks = (N + 31) / 32;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_worker_threads(max_threads);
    const bool use_sb = (scale_bias_u16 != nullptr);

    float cb_half_n2[16];
    for (int c = 0; c < 16; ++c) {
        const float* cb = codebook_f32 + c * 4;
        cb_half_n2[c] = 0.5f * (cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3]);
    }

    constexpr int Q_CHUNK = 16;
    constexpr double QMAX = 1048575.0;
    FsVec<uint8_t> lut_b0(static_cast<size_t>(Q_CHUNK) * lut_stride);
    FsVec<uint8_t> lut_b1(static_cast<size_t>(Q_CHUNK) * lut_stride);
    FsVec<int8_t>  lut_b2(static_cast<size_t>(Q_CHUNK) * lut_stride);
    FsVec<float>   lut_sc(static_cast<size_t>(Q_CHUNK));
    FsVec<float>   tmp_f32(lut_stride);

    for (int q_base = 0; q_base < Q; q_base += Q_CHUNK) {
        const int q_cnt = fs_min(Q_CHUNK, Q - q_base);
        for (int lq = 0; lq < q_cnt; ++lq) {
            const float* qr = q_c_rot + static_cast<size_t>(q_base + lq) * D;
            uint8_t* p0 = lut_b0.data() + static_cast<size_t>(lq) * lut_stride;
            uint8_t* p1 = lut_b1.data() + static_cast<size_t>(lq) * lut_stride;
            int8_t*  p2 = lut_b2.data() + static_cast<size_t>(lq) * lut_stride;
            bool has_nonfinite = !std::isfinite(q_const[q_base + lq]);
            float max_abs = 0.0f;
            if (!has_nonfinite) {
                for (int g = 0; g < G; ++g) {
                    const float q0 = qr[g*4+0], q1 = qr[g*4+1], q2 = qr[g*4+2], q3 = qr[g*4+3];
                    if (!std::isfinite(q0) || !std::isfinite(q1) || !std::isfinite(q2) || !std::isfinite(q3)) {
                        has_nonfinite = true;
                        break;
                    }
                    float* dst = tmp_f32.data() + static_cast<size_t>(g) * 16;
                    for (int c = 0; c < 16; ++c) {
                        const float* cb = codebook_f32 + c * 4;
                        float v = q0*cb[0] + q1*cb[1] + q2*cb[2] + q3*cb[3];
                        if (!use_sb) v -= cb_half_n2[c];
                        if (!std::isfinite(v)) {
                            has_nonfinite = true;
                            break;
                        }
                        dst[c] = v;
                        const float av = std::fabs(v);
                        if (av > max_abs) max_abs = av;
                    }
                    if (has_nonfinite) break;
                }
            }
            if (has_nonfinite || !std::isfinite(max_abs)) {
                lut_sc[lq] = std::nanf("");
                std::memset(p0, 0, lut_stride);
                std::memset(p1, 0, lut_stride);
                std::memset(p2, 0, lut_stride);
                continue;
            }
            const double s = (max_abs > 0.0f) ? (static_cast<double>(max_abs) / QMAX) : 0.0;
            const double inv_s = (max_abs > 0.0f) ? (QMAX / static_cast<double>(max_abs)) : 0.0;
            lut_sc[lq] = static_cast<float>(s);
            for (size_t i = 0; i < lut_stride; ++i) {
                int32_t iv = static_cast<int32_t>(std::llrint(static_cast<double>(tmp_f32[i]) * inv_s));
                if (iv > 1048575) iv = 1048575;
                if (iv < -1048575) iv = -1048575;
                const uint32_t uv = static_cast<uint32_t>(iv);
                const uint8_t b0 = static_cast<uint8_t>(uv & 0x7Fu);
                const uint8_t b1 = static_cast<uint8_t>((uv >> 7) & 0x7Fu);
                const int8_t  b2 = static_cast<int8_t>((iv - static_cast<int32_t>(b0) - (static_cast<int32_t>(b1) << 7)) / 16384);
                p0[i] = b0;
                p1[i] = b1;
                p2[i] = b2;
            }
        }

        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
        const int n_tasks = (workers <= 1 || work < (1ULL << 20)) ? 1 : fs_min(workers, fs_max(1, n_blocks / 8));
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int b0 = (tid * n_blocks) / n_tasks, b1 = ((tid + 1) * n_blocks) / n_tasks;
            alignas(32) int32_t tot32[32];
            constexpr int BLK_SLAB = 16;
            for (int bs = b0; bs < b1; bs += BLK_SLAB) {
                const int be = fs_min(b1, bs + BLK_SLAB);
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* p0 = lut_b0.data() + static_cast<size_t>(lq) * lut_stride;
                    const uint8_t* p1 = lut_b1.data() + static_cast<size_t>(lq) * lut_stride;
                    const int8_t*  p2 = lut_b2.data() + static_cast<size_t>(lq) * lut_stride;
                    const float ls = lut_sc[lq];
                    const float qc = q_const[q_base + lq];
                    float* out_q = out_scores + static_cast<size_t>(q_base + lq) * N;
                    if (std::isnan(ls)) {
                        for (int blk = bs; blk < be; ++blk) {
                            const int d0 = blk * 32, valid = fs_min(32, N - d0);
                            for (int j = 0; j < valid; ++j) out_q[d0 + j] = std::nanf("");
                        }
                        continue;
                    }
                    for (int blk = bs; blk < be; ++blk) {
                        pq4d_blk32_1q_int21_kernel(packed_blocks + static_cast<size_t>(blk) * blk_stride, p0, p1, p2, n_bytes, tot32);
                        const int d0 = blk * 32, valid = fs_min(32, N - d0);
                        if (use_sb) {
                            for (int j = 0; j < valid; ++j) {
                                const float bd = fp16_bits_to_f32(scale_bias_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                if (bd > 0.0f) {
                                    out_q[d0 + j] = 0.0f;
                                } else {
                                    const float raw = static_cast<float>(tot32[j]) * ls;
                                    const float sd = fp16_bits_to_f32(scale_bias_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                    out_q[d0 + j] = (qc + bd) + raw * sd;
                                }
                            }
                        } else {
                            for (int j = 0; j < valid; ++j) {
                                out_q[d0 + j] = qc + static_cast<float>(tot32[j]) * ls;
                            }
                        }
                    }
                }
            }
        });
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

    FsVec<uint8_t> luts(static_cast<size_t>(Q) * lut_stride);
    FsVec<float> l_sc(static_cast<size_t>(Q)), l_bi(static_cast<size_t>(Q));
    build_pq4d_luts_u8(q_c_rot, codebook_f32, Q, D, scale_bias_u16 != nullptr ? 1 : 0, QMAX, workers, luts.data(), l_sc.data(), l_bi.data(), nullptr);

    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : fs_min(workers, fs_max(1, n_blocks / 16));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int b0 = (tid * n_blocks) / n_tasks, b1 = ((tid + 1) * n_blocks) / n_tasks;
#if FS_HAS_PQ4D_FAST_U16
        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
        if (fast_u16) {
            alignas(32) uint16_t sums4[4 * 32];
            alignas(32) uint16_t sums64[64];
            constexpr int BLK_SLAB = 16;
            for (int bs = b0; bs < b1; bs += BLK_SLAB) {
                const int be = fs_min(b1, bs + BLK_SLAB);
                int qi = 0;
                for (; qi + 4 <= Q; qi += 4) {
                    const uint8_t* l0 = luts.data() + static_cast<size_t>(qi+0)*lut_stride;
                    const uint8_t* l1 = luts.data() + static_cast<size_t>(qi+1)*lut_stride;
                    const uint8_t* l2 = luts.data() + static_cast<size_t>(qi+2)*lut_stride;
                    const uint8_t* l3 = luts.data() + static_cast<size_t>(qi+3)*lut_stride;
                    for (int blk = bs; blk < be; ++blk) {
                        if constexpr (LUT_BITS == 6) pq4d_blk32_4q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                        else pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                        const int d0 = blk * 32, valid = fs_min(32, N - d0);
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
                        pq4d_finalize_u16buf_to_f32(sums64 + 32, fs_min(32, N - d1), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d1, out_q + d1);
                    }
                    for (; blk < be; ++blk) {
                        pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lq, n_bytes, sums64);
                        const int d0 = blk*32;
                        pq4d_finalize_u16buf_to_f32(sums64, fs_min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, out_q + d0);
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
                pq4d_finalize_u32_to_f32(sums, fs_min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, out_q + d0);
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
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ block_ids, int n_selected_blocks,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
    };
    if (N <= 0) { fill_empty(); return; }
    if (block_ids != nullptr && n_selected_blocks <= 0) { fill_empty(); return; }

    constexpr int QMAX = (LUT_BITS == 6) ? 63 : ((LUT_BITS == 7) ? 127 : 255);
    constexpr bool LUT7_OR_6 = (LUT_BITS <= 7);
    const int eff_k = fs_min(top_k, N);
    const int eff_over = (polish_extra > 0) ? fs_min(N, eff_k + polish_extra) : eff_k;
    const int G = D / 4, n_bytes = D / 8, n_blocks = (N + 31) / 32;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const size_t lut_stride = static_cast<size_t>(G) * 16;
    const int workers = detect_worker_threads(max_threads);

    const bool has_filter = (allow_bitset != nullptr || block_ids != nullptr);
    FsVec<int32_t> active_blks;
    FsVec<uint32_t> active_masks;
    int scan_blocks = n_blocks;

    if (has_filter) {
        if (block_ids != nullptr) {
            active_blks.reserve(static_cast<size_t>(n_selected_blocks));
            active_masks.reserve(static_cast<size_t>(n_selected_blocks));
            for (int i = 0; i < n_selected_blocks; ++i) {
                const int blk = block_ids[i];
                if (blk < 0 || blk >= n_blocks) continue;
                const int valid = fs_min(32, N - blk * 32);
                // Single-branch 32-doc block skip when allow_bitset excludes the entire block!
                if (allow_bitset != nullptr) {
                    const int w = blk >> 1;
                    if (w >= bitset_words || (((allow_bitset[w] >> ((blk & 1) * 32)) & 0xFFFFFFFFULL) == 0ULL)) continue;
                }
                const uint32_t mask = bitset_block32_mask(allow_bitset, bitset_words, blk, valid);
                if (mask == 0u) continue;
                active_blks.push_back(blk);
                active_masks.push_back(mask);
            }
        } else {
            active_blks.reserve(static_cast<size_t>(n_blocks));
            active_masks.reserve(static_cast<size_t>(n_blocks));
            for (int blk = 0; blk < n_blocks; ++blk) {
                const int w = blk >> 1;
                if (w >= bitset_words || (((allow_bitset[w] >> ((blk & 1) * 32)) & 0xFFFFFFFFULL) == 0ULL)) continue;
                const int valid = fs_min(32, N - blk * 32);
                const uint32_t mask = bitset_block32_mask(allow_bitset, bitset_words, blk, valid);
                if (mask == 0u) continue;
                active_blks.push_back(blk);
                active_masks.push_back(mask);
            }
        }
        scan_blocks = static_cast<int>(active_blks.size());
        if (scan_blocks == 0) { fill_empty(); return; }
    }

    FsVec<uint8_t> luts(static_cast<size_t>(Q) * lut_stride);
    FsVec<float> f32_luts;
    if (polish_extra > 0) f32_luts.resize(static_cast<size_t>(Q) * lut_stride);
    FsVec<float> l_sc(static_cast<size_t>(Q)), l_bi(static_cast<size_t>(Q));
    build_pq4d_luts_u8(
        q_c_rot, codebook_f32, Q, D, scale_bias_u16 != nullptr ? 1 : 0, QMAX, workers,
        luts.data(), l_sc.data(), l_bi.data(), polish_extra > 0 ? f32_luts.data() : nullptr
    );

    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_blocks) * 32ULL * static_cast<uint64_t>(n_bytes);

    auto scan_range_into_heaps = [&](int q_start, int q_cnt, int sb0, int sb1, FlatTopK* heaps) {
#if FS_HAS_PQ4D_FAST_U16
        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
        if (fast_u16) {
            alignas(32) uint16_t sums4[4 * 32];
            alignas(32) uint16_t sums64[64];
            constexpr int BLK_SLAB = 16;
            if (!has_filter) {
                for (int bs = sb0; bs < sb1; bs += BLK_SLAB) {
                    const int be = fs_min(sb1, bs + BLK_SLAB);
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
                            const int d0 = blk * 32, valid = fs_min(32, N - d0);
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
                            pq4d_push_u16buf_topk(sums64 + 32, fs_min(32, N - d1), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d1, h);
                        }
                        for (; blk < be; ++blk) {
                            pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lptr, n_bytes, sums64);
                            const int d0 = blk*32;
                            pq4d_push_u16buf_topk(sums64, fs_min(32, N - d0), l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                        }
                    }
                }
            } else {
                for (int bs = sb0; bs < sb1; bs += BLK_SLAB) {
                    const int be = fs_min(sb1, bs + BLK_SLAB);
                    int lq = 0;
                    for (; lq + 4 <= q_cnt; lq += 4) {
                        const int qi = q_start + lq;
                        FlatTopK& h0 = heaps[lq+0]; FlatTopK& h1 = heaps[lq+1];
                        FlatTopK& h2 = heaps[lq+2]; FlatTopK& h3 = heaps[lq+3];
                        const uint8_t* l0 = luts.data() + static_cast<size_t>(qi+0)*lut_stride;
                        const uint8_t* l1 = luts.data() + static_cast<size_t>(qi+1)*lut_stride;
                        const uint8_t* l2 = luts.data() + static_cast<size_t>(qi+2)*lut_stride;
                        const uint8_t* l3 = luts.data() + static_cast<size_t>(qi+3)*lut_stride;
                        for (int bi = bs; bi < be; ++bi) {
                            const int blk = active_blks[bi];
                            const uint32_t mask = active_masks[bi];
                            if constexpr (LUT_BITS == 6) pq4d_blk32_4q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                            else pq4d_blk32_4q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, l0, l1, l2, l3, n_bytes, sums4);
                            const int d0 = blk * 32, valid = fs_min(32, N - d0);
                            pq4d_push_u16buf_topk_masked(sums4 + 0,  valid, mask, l_sc[qi+0], l_bi[qi+0], q_const[qi+0], scale_bias_u16, d0, h0);
                            pq4d_push_u16buf_topk_masked(sums4 + 32, valid, mask, l_sc[qi+1], l_bi[qi+1], q_const[qi+1], scale_bias_u16, d0, h1);
                            pq4d_push_u16buf_topk_masked(sums4 + 64, valid, mask, l_sc[qi+2], l_bi[qi+2], q_const[qi+2], scale_bias_u16, d0, h2);
                            pq4d_push_u16buf_topk_masked(sums4 + 96, valid, mask, l_sc[qi+3], l_bi[qi+3], q_const[qi+3], scale_bias_u16, d0, h3);
                        }
                    }
                    for (; lq < q_cnt; ++lq) {
                        const int qi = q_start + lq;
                        FlatTopK& h = heaps[lq];
                        const uint8_t* lptr = luts.data() + static_cast<size_t>(qi)*lut_stride;
                        int bi = bs;
                        for (; bi + 2 <= be; bi += 2) {
                            const int blk0 = active_blks[bi], blk1 = active_blks[bi + 1];
                            if constexpr (LUT_BITS == 6) pq4d_blk64_1q_lut6_2u_kernel(packed_blocks + static_cast<size_t>(blk0)*blk_stride, packed_blocks + static_cast<size_t>(blk1)*blk_stride, lptr, n_bytes, sums64);
                            else pq4d_blk64_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk0)*blk_stride, packed_blocks + static_cast<size_t>(blk1)*blk_stride, lptr, n_bytes, sums64);
                            const int d0 = blk0 * 32, d1 = blk1 * 32;
                            pq4d_push_u16buf_topk_masked(sums64,      fs_min(32, N - d0), active_masks[bi],     l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                            pq4d_push_u16buf_topk_masked(sums64 + 32, fs_min(32, N - d1), active_masks[bi + 1], l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d1, h);
                        }
                        for (; bi < be; ++bi) {
                            const int blk = active_blks[bi];
                            pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lptr, n_bytes, sums64);
                            const int d0 = blk * 32;
                            pq4d_push_u16buf_topk_masked(sums64, fs_min(32, N - d0), active_masks[bi], l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, h);
                        }
                    }
                }
            }
            return;
        }
#endif
        uint32_t sums[32];
        float sc_buf[32];
        for (int lq = 0; lq < q_cnt; ++lq) {
            const int qi = q_start + lq;
            FlatTopK& h = heaps[lq];
            const uint8_t* lptr = luts.data() + static_cast<size_t>(qi)*lut_stride;
            for (int bi = sb0; bi < sb1; ++bi) {
                const int blk = has_filter ? active_blks[bi] : bi;
                const int d0 = blk * 32, valid = fs_min(32, N - d0);
                const uint32_t mask = has_filter ? active_masks[bi] : ((valid >= 32) ? 0xFFFFFFFFu : ((1u << valid) - 1u));
                pq4d_accum_block32_1q_u32<LUT7_OR_6>(packed_blocks + static_cast<size_t>(blk)*blk_stride, lptr, n_bytes, sums);
                pq4d_finalize_u32_to_f32(sums, valid, l_sc[qi], l_bi[qi], q_const[qi], scale_bias_u16, d0, sc_buf);
                if (!has_filter) {
                    for (int j = 0; j < valid; ++j) if (!std::isnan(sc_buf[j]) && (h.size < h.cap || sc_buf[j] > h.thresh)) h.push(sc_buf[j], d0 + j);
                } else {
                    uint32_t m = mask;
                    while (m != 0u) {
                        const int j = ctz64(static_cast<uint64_t>(m));
                        m &= (m - 1u);
                        if (j < valid && !std::isnan(sc_buf[j]) && (h.size < h.cap || sc_buf[j] > h.thresh)) h.push(sc_buf[j], d0 + j);
                    }
                }
            }
        }
    };

    // For batched queries (Q >= 16), parallelize directly over 4-query groups:
    // ONE barrier, ZERO cross-thread heap merge, 100% parallel FP32 polish!
    const int n_q_groups = (Q + 3) / 4;
    if (workers > 1 && Q >= 16 && work >= (2ULL << 20)) {
        const int n_q_tasks = fs_min(workers, n_q_groups);
        parallel_for_chunks(n_q_tasks, [&](int tid) {
            const int g0 = (tid * n_q_groups) / n_q_tasks;
            const int g1 = ((tid + 1) * n_q_groups) / n_q_tasks;
            const int q_start = g0 * 4;
            const int q_end = fs_min(Q, g1 * 4);
            const int q_cnt = q_end - q_start;
            if (q_cnt <= 0) return;

            FsVec<ScoreId> local_buf(static_cast<size_t>(q_cnt) * eff_over);
            FsVec<FlatTopK> heaps(static_cast<size_t>(q_cnt));
            for (int lq = 0; lq < q_cnt; ++lq) heaps[lq].init(local_buf.data() + static_cast<size_t>(lq) * eff_over, eff_over);
            scan_range_into_heaps(q_start, q_cnt, 0, scan_blocks, heaps.data());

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

    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : fs_min(workers, fs_max(1, scan_blocks / 16));

    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_over);
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int sb0 = (tid * scan_blocks) / n_tasks, sb1 = ((tid + 1) * scan_blocks) / n_tasks;
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid * Q) * eff_over;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid * Q);
        FsVec<FlatTopK> heaps(static_cast<size_t>(Q));
        for (int qi = 0; qi < Q; ++qi) heaps[qi].init(tbuf + static_cast<size_t>(qi)*eff_over, eff_over);
        if (sb0 < sb1) scan_range_into_heaps(0, Q, sb0, sb1, heaps.data());
        for (int qi = 0; qi < Q; ++qi) tsz[qi] = heaps[qi].size;
    });

    auto finalize_q = [&](int qi) {
        FsVec<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks * eff_over));
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid * Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid * Q + qi) * eff_over;
            merged.append(src, static_cast<size_t>(sz));
        }
        if (polish_extra > 0) {
            const int take = fs_min(eff_over, static_cast<int>(merged.size()));
            if (static_cast<int>(merged.size()) > take) {
                std::nth_element(merged.begin(), merged.begin() + take, merged.end(), HitBetterFirst{});
                merged.resize(static_cast<size_t>(take));
            }
            const float* f32_lq = f32_luts.data() + static_cast<size_t>(qi) * lut_stride;
            const float qc = q_const[qi];
            for (size_t i = 0; i < merged.size(); ++i) {
                merged[i].score = pq4d_exact_doc_score_f32(packed_blocks, raw_codes_u8, merged[i].id, n_bytes, f32_lq, qc, scale_bias_u16);
            }
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    };

    // Only launch a polish barrier if Q >= 64 (avoids double-barrier tax at Q=1..32!)
    if (workers > 1 && Q >= 64 && polish_extra > 0) {
        const int nt = fs_min(workers, Q);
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
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    if (N_docs <= 0) return;
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);

    FsVec<int32_t> active_docs;
    if (has_filter) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        if (doc_ids != nullptr) {
            if (n_selected_docs <= 0) return;
            active_docs.reserve(static_cast<size_t>(n_selected_docs));
            for (int i = 0; i < n_selected_docs; ++i) {
                const int32_t d = doc_ids[i];
                if (d >= 0 && d < N_docs && bitset_allows_doc(allow_bitset, bitset_words, d)) {
                    active_docs.push_back(d);
                }
            }
        } else {
            active_docs.reserve(static_cast<size_t>(N_docs));
            for (int d = 0; d < N_docs; ++d) {
                if (bitset_allows_doc(allow_bitset, bitset_words, d)) active_docs.push_back(d);
            }
        }
        if (active_docs.empty()) return;
    }

    if (Q_toks <= 0) {
        if (has_filter) {
            for (size_t i = 0; i < active_docs.size(); ++i) {
                const int d = active_docs[i];
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        } else {
            for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
        }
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

    FsVec<uint8_t> luts(static_cast<size_t>(Q_toks) * lut_stride);
    FsVec<float> f32_luts;
    if (polish_top_r > 0) f32_luts.resize(static_cast<size_t>(Q_toks) * lut_stride);
    FsVec<float> l_sc(static_cast<size_t>(Q_toks)), l_bi(static_cast<size_t>(Q_toks));
    build_pq4d_luts_u8(
        q_c_rot, codebook_f32, Q_toks, D, scale_bias_u16 != nullptr ? 1 : 0, QMAX, workers,
        luts.data(), l_sc.data(), l_bi.data(), polish_top_r > 0 ? f32_luts.data() : nullptr
    );

    auto score_4q_block_fn = [&](const uint8_t* blk_ptr, int blk_t0, int blk_valid, int qt, float* dst4x32) {
#if FS_HAS_PQ4D_FAST_U16
        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
        if (fast_u16) {
            alignas(32) uint16_t sums4[4 * 32];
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

    auto score_1q_block_fn = [&](const uint8_t* blk_ptr, int blk_t0, int blk_valid, int qt, float* dst32) {
#if FS_HAS_PQ4D_FAST_U16
        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
        if (fast_u16) {
            alignas(32) uint16_t sums32[32];
            pq4d_blk32_1q_u16_kernel<LUT7_OR_6>(blk_ptr, luts.data() + static_cast<size_t>(qt)*lut_stride, n_bytes, sums32);
            pq4d_finalize_u16buf_to_f32(sums32, blk_valid, l_sc[qt], l_bi[qt], q_const[qt], scale_bias_u16, blk_t0, dst32);
            return;
        }
#endif
        uint32_t sums[32];
        pq4d_accum_block32_1q_u32<LUT7_OR_6>(blk_ptr, luts.data() + static_cast<size_t>(qt)*lut_stride, n_bytes, sums);
        pq4d_finalize_u32_to_f32(sums, blk_valid, l_sc[qt], l_bi[qt], q_const[qt], scale_bias_u16, blk_t0, dst32);
    };

    if (!has_filter) {
        const uint64_t work = static_cast<uint64_t>(Q_toks) * static_cast<uint64_t>(N_toks) * static_cast<uint64_t>(n_bytes);
        const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : fs_min(workers, fs_max(1, N_docs / 32));

        FsVec<int> doc_splits(static_cast<size_t>(n_tasks + 1), 0);
        doc_splits[n_tasks] = N_docs;
        for (int t = 1; t < n_tasks; ++t) {
            const int target_w = static_cast<int>((static_cast<int64_t>(t) * N_toks) / n_tasks);
            const int32_t* it = fs_lower_bound_i32(doc_offsets, doc_offsets + N_docs + 1, target_w);
            doc_splits[t] = fs_max(doc_splits[t - 1], fs_min(static_cast<int>(it - doc_offsets), N_docs));
        }

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int doc0 = doc_splits[tid], doc1 = doc_splits[tid + 1];
            if (doc0 >= doc1) return;

            constexpr int Q_STRIP = 64;
            FsVec<float> cur_max(static_cast<size_t>(Q_toks), -1e30f);
            alignas(32) float strip_sc[Q_STRIP * 32];

            int cur_doc = doc0;
            while (cur_doc < doc1 && doc_offsets[cur_doc + 1] == doc_offsets[cur_doc]) out_doc_scores[cur_doc++] = -1e30f;
            if (cur_doc >= doc1) return;

            const int blk_start = doc_offsets[cur_doc] / 32;
            const int blk_end = (doc_offsets[doc1] + 31) / 32;

            for (int blk = blk_start; blk < blk_end && cur_doc < doc1; ++blk) {
                const int blk_t0 = blk * 32;
                const int blk_valid = fs_min(32, N_toks - blk_t0);
                const uint8_t* blk_ptr = packed_blocks + static_cast<size_t>(blk) * blk_stride;

                const int doc_t0 = doc_offsets[cur_doc], doc_t1 = doc_offsets[cur_doc + 1];
                if (blk_t0 >= doc_t0 && blk_t0 + blk_valid <= doc_t1) {
                    int qt = 0;
                    for (; qt + 4 <= Q_toks; qt += 4) {
#if FS_HAS_PQ4D_FAST_U16
                        const bool fast_u16 = (LUT_BITS == 6) ? (n_bytes <= 512) : (LUT7_OR_6 ? (n_bytes <= 256) : (n_bytes <= 128));
                        if (fast_u16) {
                            alignas(32) uint16_t sums4[4 * 32];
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
                                if (std::isnan(bm) || bm > cur_max[qt + q]) cur_max[qt + q] = bm;
                            }
                            continue;
                        }
#endif
                        score_4q_block_fn(blk_ptr, blk_t0, blk_valid, qt, strip_sc);
                        for (int q = 0; q < 4; ++q) {
                            const float* row = strip_sc + q * 32;
                            float mx = cur_max[qt + q];
                            for (int j = 0; j < blk_valid; ++j) if (std::isnan(row[j]) || row[j] > mx) mx = row[j];
                            cur_max[qt + q] = mx;
                        }
                    }
                    for (; qt < Q_toks; ++qt) {
                        score_1q_block_fn(blk_ptr, blk_t0, blk_valid, qt, strip_sc);
                        float mx = cur_max[qt];
                        for (int j = 0; j < blk_valid; ++j) if (std::isnan(strip_sc[j]) || strip_sc[j] > mx) mx = strip_sc[j];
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
                int lane = fs_max(0, doc_offsets[tmp_doc] - blk_t0);
                while (tmp_doc < doc1 && lane < blk_valid) {
                    const int dt0 = doc_offsets[tmp_doc], dt1 = doc_offsets[tmp_doc + 1];
                    if (dt1 <= dt0) { out_doc_scores[tmp_doc++] = -1e30f; continue; }
                    const int s0 = fs_max(lane, dt0 - blk_t0), s1 = fs_min(blk_valid, dt1 - blk_t0);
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
                    const int qs1 = fs_min(Q_toks, qs0 + Q_STRIP);
                    int qt = qs0;
                    for (; qt + 4 <= qs1; qt += 4) score_4q_block_fn(blk_ptr, blk_t0, blk_valid, qt, strip_sc + (qt - qs0)*32);
                    for (; qt < qs1; ++qt) score_1q_block_fn(blk_ptr, blk_t0, blk_valid, qt, strip_sc + (qt - qs0)*32);
                    for (int si = 0; si < n_spans; ++si) {
                        const auto& sp = spans[si];
                        const bool is_carry = (si == 0 && doc_offsets[sp.doc] < blk_t0);
                        for (int q = qs0; q < qs1; ++q) {
                            const float* row = strip_sc + (q - qs0) * 32;
                            float mx = is_carry ? cur_max[q] : -1e30f;
                            for (int l = sp.l0; l < sp.l1; ++l) if (std::isnan(row[l]) || row[l] > mx) mx = row[l];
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
    } else {
        // Sparse filtered / IVF doc_ids path: ONLY touch FastScan blocks overlapped by active docs!
        const int n_active = static_cast<int>(active_docs.size());
        int64_t active_toks = 0;
        for (int i = 0; i < n_active; ++i) {
            const int d = active_docs[i];
            active_toks += static_cast<int64_t>(doc_offsets[d + 1] - doc_offsets[d]);
        }
        const uint64_t work = static_cast<uint64_t>(Q_toks) * static_cast<uint64_t>(active_toks) * static_cast<uint64_t>(n_bytes);
        const int n_tasks = (workers <= 1 || work < (1ULL << 20)) ? 1 : fs_min(workers, fs_max(1, n_active / 8));

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int i0 = (tid * n_active) / n_tasks, i1 = ((tid + 1) * n_active) / n_tasks;
            if (i0 >= i1) return;
            FsVec<float> blk_cache(static_cast<size_t>(Q_toks) * 32);
            FsVec<float> doc_max(static_cast<size_t>(Q_toks));
            int cached_blk = -1;

            auto ensure_blk = [&](int blk) {
                if (cached_blk == blk) return;
                const int blk_t0 = blk * 32;
                const int blk_valid = fs_min(32, N_toks - blk_t0);
                const uint8_t* blk_ptr = packed_blocks + static_cast<size_t>(blk) * blk_stride;
                int qt = 0;
                for (; qt + 4 <= Q_toks; qt += 4) score_4q_block_fn(blk_ptr, blk_t0, blk_valid, qt, blk_cache.data() + static_cast<size_t>(qt) * 32);
                for (; qt < Q_toks; ++qt) score_1q_block_fn(blk_ptr, blk_t0, blk_valid, qt, blk_cache.data() + static_cast<size_t>(qt) * 32);
                cached_blk = blk;
            };

            for (int i = i0; i < i1; ++i) {
                const int d = active_docs[i];
                const int dt0 = doc_offsets[d], dt1 = doc_offsets[d + 1];
                if (dt1 <= dt0) { out_doc_scores[d] = -1e30f; continue; }
                doc_max.fill(-1e30f);
                const int b0 = dt0 >> 5, b1 = (dt1 + 31) >> 5;
                for (int blk = b0; blk < b1; ++blk) {
                    const int blk_t0 = blk * 32;
                    const int s0 = fs_max(0, dt0 - blk_t0);
                    const int s1 = fs_min(fs_min(32, N_toks - blk_t0), dt1 - blk_t0);
                    if (s0 >= s1) continue;
                    ensure_blk(blk);
                    for (int qt = 0; qt < Q_toks; ++qt) {
                        const float* row = blk_cache.data() + static_cast<size_t>(qt) * 32;
                        float mx = doc_max[qt];
                        for (int l = s0; l < s1; ++l) if (std::isnan(row[l]) || row[l] > mx) mx = row[l];
                        doc_max[qt] = mx;
                    }
                }
                float total = 0.0f;
                for (int qt = 0; qt < Q_toks; ++qt) total += doc_max[qt];
                out_doc_scores[d] = total;
            }
        });
    }

    if (polish_top_r > 0) {
        const int n_pool = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
        const int r_eff = fs_min(n_pool, polish_top_r);
        FsVec<int32_t> cand(static_cast<size_t>(n_pool));
        if (has_filter) {
            std::memcpy(cand.data(), active_docs.data(), static_cast<size_t>(n_pool) * sizeof(int32_t));
        } else {
            for (int d = 0; d < N_docs; ++d) cand[d] = d;
        }
        if (r_eff < n_pool) {
            struct DocScoreDesc {
                const float* sc;
                bool operator()(int32_t a, int32_t b) const { return is_better_hit(sc[a], a, sc[b], b); }
            };
            std::nth_element(cand.begin(), cand.begin() + r_eff, cand.end(), DocScoreDesc{out_doc_scores});
            cand.resize(static_cast<size_t>(r_eff));
        }
        const int p_tasks = (workers > 1 && r_eff >= 8) ? fs_min(workers, r_eff) : 1;
        parallel_for_chunks(p_tasks, [&](int tid) {
            const int c0 = (tid * r_eff) / p_tasks, c1 = ((tid + 1) * r_eff) / p_tasks;
            FsVec<uint8_t> doc_codes_buf;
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
                        if (std::isnan(sc) || sc > mx) mx = sc;
                    }
                    total += mx;
                }
                out_doc_scores[d] = total;
            }
        });
    }
}

template <int LUT_BITS>
static void pq4d_c16_maxsim_topk_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int top_k, int polish_top_r, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int k = 0; k < top_k; ++k) { out_indices[k] = -1; out_scores[k] = -1e30f; }
    };
    if (N_docs <= 0) { fill_empty(); return; }
    if (doc_ids != nullptr && n_selected_docs <= 0) { fill_empty(); return; }

    FsVec<float> doc_scores(static_cast<size_t>(N_docs), -1e30f);
    pq4d_c16_maxsim_scores_impl<LUT_BITS>(
        q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets,
        Q_toks, N_docs, D, polish_top_r, max_threads,
        allow_bitset, bitset_words, doc_ids, n_selected_docs, doc_scores.data()
    );

    const int eff_k = fs_min(top_k, N_docs);
    FsVec<ScoreId> heap;
    heap.reserve(static_cast<size_t>(eff_k));
    if (doc_ids != nullptr) {
        for (int i = 0; i < n_selected_docs; ++i) {
            const int32_t d = doc_ids[i];
            if (d >= 0 && d < N_docs && bitset_allows_doc(allow_bitset, bitset_words, d)) {
                topk_push(heap, eff_k, doc_scores[d], d);
            }
        }
    } else if (allow_bitset != nullptr) {
        for (int d = 0; d < N_docs; ++d) {
            if (bitset_allows_doc(allow_bitset, bitset_words, d)) {
                topk_push(heap, eff_k, doc_scores[d], d);
            }
        }
    } else {
        for (int d = 0; d < N_docs; ++d) {
            topk_push(heap, eff_k, doc_scores[d], d);
        }
    }
    topk_finalize(heap, eff_k, top_k, out_indices, out_scores);
}

// ============================================================================
// PHASE 1C: Zero-Spill FS_NOINLINE gw1b_4bq NEON / AVX-512 / AVX2 / SSE4.2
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VPOPCNTDQ
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (; b + 64 <= n_bytes; b += 64) {
        __m512i d = _mm512_loadu_si512(db + b);
        a0 = _mm512_add_epi64(a0, _mm512_popcnt_epi64(_mm512_xor_si512(d, _mm512_loadu_si512(qp0 + b))));
        a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(_mm512_xor_si512(d, _mm512_loadu_si512(qp1 + b))));
        a2 = _mm512_add_epi64(a2, _mm512_popcnt_epi64(_mm512_xor_si512(d, _mm512_loadu_si512(qp2 + b))));
        a3 = _mm512_add_epi64(a3, _mm512_popcnt_epi64(_mm512_xor_si512(d, _mm512_loadu_si512(qp3 + b))));
    }
    h0 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a0));
    h1 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a1));
    h2 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a2));
    h3 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a3));
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (; b + 64 <= n_bytes; b += 64) {
        __m512i d = _mm512_loadu_si512(db + b);
        auto step = [&](const uint8_t* qp, __m512i& acc) {
            __m512i x = _mm512_xor_si512(d, _mm512_loadu_si512(qp + b));
            __m512i p = _mm512_add_epi8(
                _mm512_shuffle_epi8(lut, _mm512_and_si512(x, m0f)),
                _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f))
            );
            acc = _mm512_add_epi64(acc, _mm512_sad_epu8(p, zero));
        };
        step(qp0, a0); step(qp1, a1); step(qp2, a2); step(qp3, a3);
    }
    h0 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a0));
    h1 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a1));
    h2 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a2));
    h3 = static_cast<uint32_t>(_mm512_reduce_add_epi64(a3));
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256i lut = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    );
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (; b + 64 <= n_bytes; b += 64) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + b));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + b + 32));
        auto step2 = [&](const uint8_t* qp, __m256i& acc) {
            __m256i x0 = _mm256_xor_si256(d0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + b)));
            __m256i x1 = _mm256_xor_si256(d1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + b + 32)));
            __m256i p0 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x0, m0f)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f)));
            __m256i p1 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x1, m0f)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f)));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_add_epi8(p0, p1), zero));
        };
        step2(qp0, a0); step2(qp1, a1); step2(qp2, a2); step2(qp3, a3);
    }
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
    h0 = fs_hsum_epu64_256(a0); h1 = fs_hsum_epu64_256(a1);
    h2 = fs_hsum_epu64_256(a2); h3 = fs_hsum_epu64_256(a3);
#elif FS_X86_64 && FS_ENABLE_SSE42
    const __m128i lut = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (; b + 16 <= n_bytes; b += 16) {
        __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(db + b));
        auto step = [&](const uint8_t* qp, __m128i& acc) {
            __m128i x = _mm_xor_si128(d, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + b)));
            __m128i p = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(x, m0f)), _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(x, 4), m0f)));
            acc = _mm_add_epi64(acc, _mm_sad_epu8(p, zero));
        };
        step(qp0, a0); step(qp1, a1); step(qp2, a2); step(qp3, a3);
    }
    h0 = fs_hsum_epu64_128(a0); h1 = fs_hsum_epu64_128(a1);
    h2 = fs_hsum_epu64_128(a2); h3 = fs_hsum_epu64_128(a3);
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
// PHASE 1D: Multi-ISA C++17 SIMD gw1b_1bq (XOR+POPCNT + cos_lut) Dense & MaxSim
// ============================================================================

static FS_NOINLINE void gw1b_1bq_hamming_4x1_kernel(
    const uint8_t* __restrict__ a0, const uint8_t* __restrict__ a1,
    const uint8_t* __restrict__ a2, const uint8_t* __restrict__ a3,
    const uint8_t* __restrict__ bv, int n_bytes, uint32_t* __restrict__ out_h4
) {
    uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    int b = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    uint32x4_t s0 = vdupq_n_u32(0), s1 = vdupq_n_u32(0), s2 = vdupq_n_u32(0), s3 = vdupq_n_u32(0);
    for (; b + 64 <= n_bytes; b += 64) {
        uint8x16_t d0 = vld1q_u8(bv + b +  0), d1 = vld1q_u8(bv + b + 16);
        uint8x16_t d2 = vld1q_u8(bv + b + 32), d3 = vld1q_u8(bv + b + 48);
        auto step4 = [&](const uint8_t* ap, uint32x4_t& acc) {
            uint8x16_t p0 = vcntq_u8(veorq_u8(d0, vld1q_u8(ap + b +  0)));
            uint8x16_t p1 = vcntq_u8(veorq_u8(d1, vld1q_u8(ap + b + 16)));
            uint8x16_t p2 = vcntq_u8(veorq_u8(d2, vld1q_u8(ap + b + 32)));
            uint8x16_t p3 = vcntq_u8(veorq_u8(d3, vld1q_u8(ap + b + 48)));
            acc = vpadalq_u16(acc, vpaddlq_u8(vaddq_u8(vaddq_u8(p0, p1), vaddq_u8(p2, p3))));
        };
        step4(a0, s0); step4(a1, s1); step4(a2, s2); step4(a3, s3);
    }
    for (; b + 16 <= n_bytes; b += 16) {
        uint8x16_t d0 = vld1q_u8(bv + b);
        s0 = vpadalq_u16(s0, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(a0 + b)))));
        s1 = vpadalq_u16(s1, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(a1 + b)))));
        s2 = vpadalq_u16(s2, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(a2 + b)))));
        s3 = vpadalq_u16(s3, vpaddlq_u8(vcntq_u8(veorq_u8(d0, vld1q_u8(a3 + b)))));
    }
    h0 = vaddvq_u32(s0); h1 = vaddvq_u32(s1); h2 = vaddvq_u32(s2); h3 = vaddvq_u32(s3);
#elif FS_X86_64 && (FS_ENABLE_AVX512_VPOPCNTDQ || FS_ENABLE_AVX512_BW || FS_ENABLE_AVX2 || FS_ENABLE_SSE42)
    gw1b_4bq_hamming4_1d_kernel(a0, a1, a2, a3, bv, n_bytes, out_h4);
    return;
#endif
    for (; b + 8 <= n_bytes; b += 8) {
        uint64_t dv, w0, w1, w2, w3;
        std::memcpy(&dv, bv + b, 8); std::memcpy(&w0, a0 + b, 8); std::memcpy(&w1, a1 + b, 8);
        std::memcpy(&w2, a2 + b, 8); std::memcpy(&w3, a3 + b, 8);
        h0 += popcnt64(dv ^ w0); h1 += popcnt64(dv ^ w1); h2 += popcnt64(dv ^ w2); h3 += popcnt64(dv ^ w3);
    }
    for (; b < n_bytes; ++b) {
        const uint64_t dv = bv[b];
        h0 += popcnt64(dv ^ a0[b]); h1 += popcnt64(dv ^ a1[b]); h2 += popcnt64(dv ^ a2[b]); h3 += popcnt64(dv ^ a3[b]);
    }
    out_h4[0] = h0; out_h4[1] = h1; out_h4[2] = h2; out_h4[3] = h3;
}

static FS_NOINLINE uint32_t gw1b_1bq_hamming_1x1_kernel(
    const uint8_t* __restrict__ av, const uint8_t* __restrict__ bv, int n_bytes
) {
    uint32_t h = 0;
    int b = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    uint32x4_t s = vdupq_n_u32(0);
    for (; b + 64 <= n_bytes; b += 64) {
        uint8x16_t p0 = vcntq_u8(veorq_u8(vld1q_u8(av + b +  0), vld1q_u8(bv + b +  0)));
        uint8x16_t p1 = vcntq_u8(veorq_u8(vld1q_u8(av + b + 16), vld1q_u8(bv + b + 16)));
        uint8x16_t p2 = vcntq_u8(veorq_u8(vld1q_u8(av + b + 32), vld1q_u8(bv + b + 32)));
        uint8x16_t p3 = vcntq_u8(veorq_u8(vld1q_u8(av + b + 48), vld1q_u8(bv + b + 48)));
        s = vpadalq_u16(s, vpaddlq_u8(vaddq_u8(vaddq_u8(p0, p1), vaddq_u8(p2, p3))));
    }
    for (; b + 16 <= n_bytes; b += 16) {
        s = vpadalq_u16(s, vpaddlq_u8(vcntq_u8(veorq_u8(vld1q_u8(av + b), vld1q_u8(bv + b)))));
    }
    h = vaddvq_u32(s);
#elif FS_X86_64 && FS_ENABLE_AVX512_VPOPCNTDQ
    __m512i acc = _mm512_setzero_si512();
    for (; b + 64 <= n_bytes; b += 64) {
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(av + b), _mm512_loadu_si512(bv + b))));
    }
    h = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc));
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512i acc = zero;
    for (; b + 64 <= n_bytes; b += 64) {
        __m512i x = _mm512_xor_si512(_mm512_loadu_si512(av + b), _mm512_loadu_si512(bv + b));
        __m512i p = _mm512_add_epi8(
            _mm512_shuffle_epi8(lut, _mm512_and_si512(x, m0f)),
            _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f))
        );
        acc = _mm512_add_epi64(acc, _mm512_sad_epu8(p, zero));
    }
    h = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc));
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256i lut = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    );
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    for (; b + 64 <= n_bytes; b += 64) {
        __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(av + b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + b)));
        __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(av + b + 32)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + b + 32)));
        __m256i p0 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x0, m0f)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f)));
        __m256i p1 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x1, m0f)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f)));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_add_epi8(p0, p1), zero));
    }
    for (; b + 32 <= n_bytes; b += 32) {
        __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(av + b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bv + b)));
        __m256i p = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, m0f)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f)));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(p, zero));
    }
    h = fs_hsum_epu64_256(acc);
#elif FS_X86_64 && FS_ENABLE_SSE42
    const __m128i lut = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = zero;
    for (; b + 16 <= n_bytes; b += 16) {
        __m128i x = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(av + b)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(bv + b)));
        __m128i p = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(x, m0f)), _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(x, 4), m0f)));
        acc = _mm_add_epi64(acc, _mm_sad_epu8(p, zero));
    }
    h = fs_hsum_epu64_128(acc);
#endif
    for (; b + 8 <= n_bytes; b += 8) {
        uint64_t wa, wb;
        std::memcpy(&wa, av + b, 8); std::memcpy(&wb, bv + b, 8);
        h += popcnt64(wa ^ wb);
    }
    for (; b < n_bytes; ++b) h += popcnt64(static_cast<uint64_t>(av[b] ^ bv[b]));
    return h;
}

static inline void build_gw1b_cos_lut(int D, FsVec<float>& cos_lut) {
    cos_lut.resize(static_cast<size_t>(D) + 1);
    const double step = FS_PI / static_cast<double>(D);
    for (int h = 0; h <= D; ++h) {
        cos_lut[static_cast<size_t>(h)] = static_cast<float>(std::cos(static_cast<double>(h) * step));
    }
}

static void gw1b_1bq_score_dense_impl(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    if (allow_bitset != nullptr && bitset_words <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            float* oq = out_scores + static_cast<size_t>(qi) * N;
            for (int di = 0; di < N; ++di) oq[di] = -1e30f;
        }
        return;
    }
    const int n_bytes = D / 8;
    FsVec<float> cos_lut;
    build_gw1b_cos_lut(D, cos_lut);
    const float* cl = cos_lut.data();

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (1ULL << 19)) ? 1 : fs_min(workers, fs_max(1, N / 512));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_tasks);
        constexpr int D_SLAB = 2048;
        for (int ds = d0; ds < d1; ds += D_SLAB) {
            const int de = fs_min(d1, ds + D_SLAB);
            int qi = 0;
            for (; qi + 4 <= Q; qi += 4) {
                const uint8_t* q0 = q_bits_u8 + static_cast<size_t>(qi + 0) * n_bytes;
                const uint8_t* q1 = q_bits_u8 + static_cast<size_t>(qi + 1) * n_bytes;
                const uint8_t* q2 = q_bits_u8 + static_cast<size_t>(qi + 2) * n_bytes;
                const uint8_t* q3 = q_bits_u8 + static_cast<size_t>(qi + 3) * n_bytes;
                const float qn0 = q_norm[qi + 0], qn1 = q_norm[qi + 1], qn2 = q_norm[qi + 2], qn3 = q_norm[qi + 3];
                const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1], qc2 = q_const[qi + 2], qc3 = q_const[qi + 3];
                const bool nan0 = std::isnan(qc0) || std::isnan(qn0);
                const bool nan1 = std::isnan(qc1) || std::isnan(qn1);
                const bool nan2 = std::isnan(qc2) || std::isnan(qn2);
                const bool nan3 = std::isnan(qc3) || std::isnan(qn3);
                float* o0 = out_scores + static_cast<size_t>(qi + 0) * N;
                float* o1 = out_scores + static_cast<size_t>(qi + 1) * N;
                float* o2 = out_scores + static_cast<size_t>(qi + 2) * N;
                float* o3 = out_scores + static_cast<size_t>(qi + 3) * N;
                for (int di = ds; di < de; ++di) {
                    if (allow_bitset != nullptr && !bitset_allows_doc(allow_bitset, bitset_words, di)) {
                        o0[di] = -1e30f; o1[di] = -1e30f; o2[di] = -1e30f; o3[di] = -1e30f;
                        continue;
                    }
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    if (d_rn < 0.0f) {
                        o0[di] = nan0 ? std::nanf("") : 0.0f;
                        o1[di] = nan1 ? std::nanf("") : 0.0f;
                        o2[di] = nan2 ? std::nanf("") : 0.0f;
                        o3[di] = nan3 ? std::nanf("") : 0.0f;
                        continue;
                    }
                    uint32_t h4[4];
                    gw1b_1bq_hamming_4x1_kernel(q0, q1, q2, q3, d_bits_u8 + static_cast<size_t>(di) * n_bytes, n_bytes, h4);
                    const float half_rd2 = 0.5f * d_rn * d_rn;
                    o0[di] = (qc0 - half_rd2) + (qn0 * d_rn) * cl[h4[0]];
                    o1[di] = (qc1 - half_rd2) + (qn1 * d_rn) * cl[h4[1]];
                    o2[di] = (qc2 - half_rd2) + (qn2 * d_rn) * cl[h4[2]];
                    o3[di] = (qc3 - half_rd2) + (qn3 * d_rn) * cl[h4[3]];
                }
            }
            for (; qi < Q; ++qi) {
                const uint8_t* qp = q_bits_u8 + static_cast<size_t>(qi) * n_bytes;
                const float qn = q_norm[qi], qc = q_const[qi];
                const bool qnan = std::isnan(qc) || std::isnan(qn);
                float* oq = out_scores + static_cast<size_t>(qi) * N;
                int di = ds;
                if (allow_bitset == nullptr) {
                    for (; di + 4 <= de; di += 4) {
                        const float r0 = fp16_bits_to_f32(d_norms_u16[di + 0]);
                        const float r1 = fp16_bits_to_f32(d_norms_u16[di + 1]);
                        const float r2 = fp16_bits_to_f32(d_norms_u16[di + 2]);
                        const float r3 = fp16_bits_to_f32(d_norms_u16[di + 3]);
                        uint32_t h4[4];
                        const uint8_t* db0 = d_bits_u8 + static_cast<size_t>(di) * n_bytes;
                        gw1b_1bq_hamming_4x1_kernel(db0, db0 + n_bytes, db0 + 2 * n_bytes, db0 + 3 * n_bytes, qp, n_bytes, h4);
                        oq[di + 0] = (r0 < 0.0f) ? (qnan ? std::nanf("") : 0.0f) : ((qc - 0.5f * r0 * r0) + (qn * r0) * cl[h4[0]]);
                        oq[di + 1] = (r1 < 0.0f) ? (qnan ? std::nanf("") : 0.0f) : ((qc - 0.5f * r1 * r1) + (qn * r1) * cl[h4[1]]);
                        oq[di + 2] = (r2 < 0.0f) ? (qnan ? std::nanf("") : 0.0f) : ((qc - 0.5f * r2 * r2) + (qn * r2) * cl[h4[2]]);
                        oq[di + 3] = (r3 < 0.0f) ? (qnan ? std::nanf("") : 0.0f) : ((qc - 0.5f * r3 * r3) + (qn * r3) * cl[h4[3]]);
                    }
                }
                for (; di < de; ++di) {
                    if (allow_bitset != nullptr && !bitset_allows_doc(allow_bitset, bitset_words, di)) {
                        oq[di] = -1e30f;
                        continue;
                    }
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    if (d_rn < 0.0f) {
                        oq[di] = qnan ? std::nanf("") : 0.0f;
                        continue;
                    }
                    const uint32_t h = gw1b_1bq_hamming_1x1_kernel(qp, d_bits_u8 + static_cast<size_t>(di) * n_bytes, n_bytes);
                    oq[di] = (qc - 0.5f * d_rn * d_rn) + (qn * d_rn) * cl[h];
                }
            }
        }
    });
}

static void gw1b_1bq_topk_impl(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
    };
    if (N <= 0 || D <= 0 || (allow_bitset != nullptr && bitset_words <= 0)) { fill_empty(); return; }

    FsVec<int32_t> allowed_docs;
    int scan_n = N;
    if (allow_bitset != nullptr) {
        const int max_words = fs_min(bitset_words, (N + 63) >> 6);
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                allowed_docs.push_back(base + b);
            }
        }
        scan_n = static_cast<int>(allowed_docs.size());
        if (scan_n == 0) { fill_empty(); return; }
    }

    const int eff_k = fs_min(top_k, scan_n), n_bytes = D / 8;
    FsVec<float> cos_lut;
    build_gw1b_cos_lut(D, cos_lut);
    const float* cl = cos_lut.data();

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (1ULL << 19)) ? 1 : fs_min(workers, fs_max(1, scan_n / 512));
    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * static_cast<size_t>(Q) * static_cast<size_t>(eff_k));
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * static_cast<size_t>(Q), 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int s0 = static_cast<int>((static_cast<int64_t>(tid) * scan_n) / n_tasks);
        const int s1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_n) / n_tasks);
        ScoreId* tbuf = flat_heaps.data() + (static_cast<size_t>(tid) * static_cast<size_t>(Q)) * static_cast<size_t>(eff_k);
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid) * static_cast<size_t>(Q);
        FsVec<FlatTopK> heaps(static_cast<size_t>(Q));
        for (int qi = 0; qi < Q; ++qi) heaps[qi].init(tbuf + static_cast<size_t>(qi) * eff_k, eff_k);

        int qi = 0;
        for (; qi + 4 <= Q; qi += 4) {
            const uint8_t* q0 = q_bits_u8 + static_cast<size_t>(qi + 0) * n_bytes;
            const uint8_t* q1 = q_bits_u8 + static_cast<size_t>(qi + 1) * n_bytes;
            const uint8_t* q2 = q_bits_u8 + static_cast<size_t>(qi + 2) * n_bytes;
            const uint8_t* q3 = q_bits_u8 + static_cast<size_t>(qi + 3) * n_bytes;
            const float qn0 = q_norm[qi + 0], qn1 = q_norm[qi + 1], qn2 = q_norm[qi + 2], qn3 = q_norm[qi + 3];
            const float qc0 = q_const[qi + 0], qc1 = q_const[qi + 1], qc2 = q_const[qi + 2], qc3 = q_const[qi + 3];
            const bool nan0 = std::isnan(qc0) || std::isnan(qn0);
            const bool nan1 = std::isnan(qc1) || std::isnan(qn1);
            const bool nan2 = std::isnan(qc2) || std::isnan(qn2);
            const bool nan3 = std::isnan(qc3) || std::isnan(qn3);
            FlatTopK& h0 = heaps[qi + 0]; FlatTopK& h1 = heaps[qi + 1];
            FlatTopK& h2 = heaps[qi + 2]; FlatTopK& h3 = heaps[qi + 3];
            for (int si = s0; si < s1; ++si) {
                const int di = (allow_bitset == nullptr) ? si : allowed_docs[si];
                const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                if (d_rn < 0.0f) {
                    if (!nan0 && (h0.size < h0.cap || 0.0f > h0.thresh)) h0.push(0.0f, di);
                    if (!nan1 && (h1.size < h1.cap || 0.0f > h1.thresh)) h1.push(0.0f, di);
                    if (!nan2 && (h2.size < h2.cap || 0.0f > h2.thresh)) h2.push(0.0f, di);
                    if (!nan3 && (h3.size < h3.cap || 0.0f > h3.thresh)) h3.push(0.0f, di);
                    continue;
                }
                uint32_t h4[4];
                gw1b_1bq_hamming_4x1_kernel(q0, q1, q2, q3, d_bits_u8 + static_cast<size_t>(di) * n_bytes, n_bytes, h4);
                const float half_rd2 = 0.5f * d_rn * d_rn;
                const float v0 = (qc0 - half_rd2) + (qn0 * d_rn) * cl[h4[0]];
                const float v1 = (qc1 - half_rd2) + (qn1 * d_rn) * cl[h4[1]];
                const float v2 = (qc2 - half_rd2) + (qn2 * d_rn) * cl[h4[2]];
                const float v3 = (qc3 - half_rd2) + (qn3 * d_rn) * cl[h4[3]];
                if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, di);
                if (!std::isnan(v1) && (h1.size < h1.cap || v1 > h1.thresh)) h1.push(v1, di);
                if (!std::isnan(v2) && (h2.size < h2.cap || v2 > h2.thresh)) h2.push(v2, di);
                if (!std::isnan(v3) && (h3.size < h3.cap || v3 > h3.thresh)) h3.push(v3, di);
            }
        }
        for (; qi < Q; ++qi) {
            const uint8_t* qp = q_bits_u8 + static_cast<size_t>(qi) * n_bytes;
            const float qn = q_norm[qi], qc = q_const[qi];
            const bool qnan = std::isnan(qc) || std::isnan(qn);
            FlatTopK& hp = heaps[qi];
            int si = s0;
            for (; si + 4 <= s1; si += 4) {
                const int d_id0 = (allow_bitset == nullptr) ? (si + 0) : allowed_docs[si + 0];
                const int d_id1 = (allow_bitset == nullptr) ? (si + 1) : allowed_docs[si + 1];
                const int d_id2 = (allow_bitset == nullptr) ? (si + 2) : allowed_docs[si + 2];
                const int d_id3 = (allow_bitset == nullptr) ? (si + 3) : allowed_docs[si + 3];
                uint32_t h4[4];
                gw1b_1bq_hamming_4x1_kernel(
                    d_bits_u8 + static_cast<size_t>(d_id0) * n_bytes,
                    d_bits_u8 + static_cast<size_t>(d_id1) * n_bytes,
                    d_bits_u8 + static_cast<size_t>(d_id2) * n_bytes,
                    d_bits_u8 + static_cast<size_t>(d_id3) * n_bytes,
                    qp, n_bytes, h4
                );
                const int ids[4] = {d_id0, d_id1, d_id2, d_id3};
                for (int r = 0; r < 4; ++r) {
                    const int di = ids[r];
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    const float v = (d_rn < 0.0f) ? (qnan ? std::nanf("") : 0.0f) : ((qc - 0.5f * d_rn * d_rn) + (qn * d_rn) * cl[h4[r]]);
                    if (!std::isnan(v) && (hp.size < hp.cap || v > hp.thresh)) hp.push(v, di);
                }
            }
            for (; si < s1; ++si) {
                const int di = (allow_bitset == nullptr) ? si : allowed_docs[si];
                const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                float v;
                if (d_rn < 0.0f) {
                    v = qnan ? std::nanf("") : 0.0f;
                } else {
                    const uint32_t h = gw1b_1bq_hamming_1x1_kernel(qp, d_bits_u8 + static_cast<size_t>(di) * n_bytes, n_bytes);
                    v = (qc - 0.5f * d_rn * d_rn) + (qn * d_rn) * cl[h];
                }
                if (!std::isnan(v) && (hp.size < hp.cap || v > hp.thresh)) hp.push(v, di);
            }
        }
        for (int q = 0; q < Q; ++q) tsz[q] = heaps[q].size;
    });

    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks) * static_cast<size_t>(eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const size_t slot = static_cast<size_t>(tid) * static_cast<size_t>(Q) + static_cast<size_t>(qi);
            merged.append(flat_heaps.data() + slot * static_cast<size_t>(eff_k), static_cast<size_t>(heap_sizes[slot]));
        }
        topk_finalize_buf(
            merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
            out_indices + static_cast<size_t>(qi) * top_k,
            out_scores  + static_cast<size_t>(qi) * top_k
        );
    }
}

static inline float gw1b_1bq_score_one_doc(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int j0, int j1, int Q_toks, int n_bytes, int agg_mode,
    const float* __restrict__ cl, float* __restrict__ q_max
) {
    if (j1 <= j0) return -1e30f;
    if (Q_toks <= 0) return 0.0f;

    constexpr int Q_CHUNK = 64;
    for (int qs = 0; qs < Q_toks; qs += Q_CHUNK) {
        const int qe = fs_min(Q_toks, qs + Q_CHUNK);
        for (int q = qs; q < qe; ++q) q_max[q] = -1e30f;
        for (int j = j0; j < j1; ++j) {
            const float d_rn = fp16_bits_to_f32(d_norms_u16[j]);
            if (d_rn < 0.0f) {
                for (int q = qs; q < qe; ++q) {
                    const float sc = (std::isnan(q_const[q]) || std::isnan(q_norm[q])) ? std::nanf("") : 0.0f;
                    if (std::isnan(sc) || sc > q_max[q]) q_max[q] = sc;
                }
                continue;
            }
            const uint8_t* d_row = d_bits_u8 + static_cast<size_t>(j) * n_bytes;
            const float half_rd2 = 0.5f * d_rn * d_rn;
            int qt = qs;
            for (; qt + 4 <= qe; qt += 4) {
                uint32_t h4[4];
                gw1b_1bq_hamming_4x1_kernel(
                    q_bits_u8 + static_cast<size_t>(qt + 0) * n_bytes,
                    q_bits_u8 + static_cast<size_t>(qt + 1) * n_bytes,
                    q_bits_u8 + static_cast<size_t>(qt + 2) * n_bytes,
                    q_bits_u8 + static_cast<size_t>(qt + 3) * n_bytes,
                    d_row, n_bytes, h4
                );
                for (int r = 0; r < 4; ++r) {
                    const int q = qt + r;
                    const float sc = (q_const[q] - half_rd2) + (q_norm[q] * d_rn) * cl[h4[r]];
                    if (std::isnan(sc) || sc > q_max[q]) q_max[q] = sc;
                }
            }
            for (; qt < qe; ++qt) {
                const uint32_t h = gw1b_1bq_hamming_1x1_kernel(q_bits_u8 + static_cast<size_t>(qt) * n_bytes, d_row, n_bytes);
                const float sc = (q_const[qt] - half_rd2) + (q_norm[qt] * d_rn) * cl[h];
                if (std::isnan(sc) || sc > q_max[qt]) q_max[qt] = sc;
            }
        }
    }
    if (agg_mode == 2) {
        float mx = q_max[0];
        for (int q = 1; q < Q_toks; ++q) {
            const float v = q_max[q];
            if (std::isnan(v) || v > mx) mx = v;
        }
        return mx;
    }
    float total = 0.0f;
    for (int q = 0; q < Q_toks; ++q) total += q_max[q];
    if (agg_mode == 1) return total / static_cast<float>(Q_toks);
    return total;
}

static inline void build_maxsim_active_docs(
    int N_docs, const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    FsVec<int32_t>& active_docs
) {
    active_docs.clear();
    if (doc_ids != nullptr) {
        if (n_selected_docs <= 0) return;
        FsVec<uint64_t> seen(static_cast<size_t>((N_docs + 63) >> 6), 0ULL);
        active_docs.reserve(static_cast<size_t>(fs_min(n_selected_docs, N_docs)));
        for (int i = 0; i < n_selected_docs; ++i) {
            const int32_t d = doc_ids[i];
            if (d >= 0 && d < N_docs && bitset_allows_doc(allow_bitset, bitset_words, d)) {
                const uint64_t bit = 1ULL << (d & 63);
                if ((seen[static_cast<size_t>(d >> 6)] & bit) == 0ULL) {
                    seen[static_cast<size_t>(d >> 6)] |= bit;
                    active_docs.push_back(d);
                }
            }
        }
    } else if (allow_bitset != nullptr) {
        if (bitset_words <= 0) return;
        const int max_words = fs_min(bitset_words, (N_docs + 63) >> 6);
        active_docs.reserve(static_cast<size_t>(N_docs));
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N_docs - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                active_docs.push_back(base + b);
            }
        }
    }
}

static inline void build_token_balanced_splits(
    bool has_filter, const FsVec<int32_t>& active_docs, const int32_t* __restrict__ doc_offsets,
    int N_docs, int n_tasks, FsVec<int>& splits
) {
    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    splits.resize(static_cast<size_t>(n_tasks + 1));
    splits[0] = 0;
    splits[static_cast<size_t>(n_tasks)] = n_items;
    if (n_tasks <= 1 || n_items <= 0) return;

    if (!has_filter) {
        const int64_t total_toks = static_cast<int64_t>(doc_offsets[N_docs]);
        if (total_toks <= 0) {
            for (int t = 1; t < n_tasks; ++t) splits[t] = (t * n_items) / n_tasks;
            return;
        }
        for (int t = 1; t < n_tasks; ++t) {
            const int target = static_cast<int>((static_cast<int64_t>(t) * total_toks) / n_tasks);
            const int32_t* it = fs_lower_bound_i32(doc_offsets, doc_offsets + N_docs + 1, target);
            splits[t] = fs_max(splits[t - 1], fs_min(static_cast<int>(it - doc_offsets), N_docs));
        }
    } else {
        int64_t total_toks = 0;
        for (int i = 0; i < n_items; ++i) {
            const int d = active_docs[static_cast<size_t>(i)];
            total_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
        if (total_toks <= 0) {
            for (int t = 1; t < n_tasks; ++t) splits[t] = (t * n_items) / n_tasks;
            return;
        }
        int64_t acc = 0;
        int cur = 0;
        for (int t = 1; t < n_tasks; ++t) {
            const int64_t target = (static_cast<int64_t>(t) * total_toks) / n_tasks;
            while (cur < n_items && acc < target) {
                const int d = active_docs[static_cast<size_t>(cur)];
                acc += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
                ++cur;
            }
            splits[t] = fs_max(splits[t - 1], fs_min(cur, n_items));
        }
    }
}

static void gw1b_1bq_maxsim_scores_impl(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    if (N_docs <= 0) return;
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);
    FsVec<int32_t> active_docs;
    if (has_filter) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        build_maxsim_active_docs(N_docs, allow_bitset, bitset_words, doc_ids, n_selected_docs, active_docs);
        if (active_docs.empty()) return;
    }
    if (Q_toks <= 0) {
        if (has_filter) {
            for (size_t i = 0; i < active_docs.size(); ++i) {
                const int d = active_docs[i];
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        } else {
            for (int d = 0; d < N_docs; ++d) {
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        }
        return;
    }
    const int N_toks = doc_offsets[N_docs];
    if (N_toks <= 0 || D <= 0) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        return;
    }

    const int n_bytes = D / 8;
    FsVec<float> cos_lut;
    build_gw1b_cos_lut(D, cos_lut);
    const float* cl = cos_lut.data();

    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    int64_t active_toks = has_filter ? 0 : static_cast<int64_t>(N_toks);
    if (has_filter) {
        for (int i = 0; i < n_items; ++i) {
            const int d = active_docs[static_cast<size_t>(i)];
            active_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
    }
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q_toks) * static_cast<uint64_t>(active_toks) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (1ULL << 19)) ? 1 : fs_min(workers, fs_max(1, n_items / 16));
    FsVec<int> splits;
    build_token_balanced_splits(has_filter, active_docs, doc_offsets, N_docs, n_tasks, splits);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int i0 = splits[tid], i1 = splits[tid + 1];
        if (i0 >= i1) return;
        FsVec<float> q_max(static_cast<size_t>(Q_toks));
        for (int i = i0; i < i1; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            out_doc_scores[d] = gw1b_1bq_score_one_doc(
                q_bits_u8, q_norm, q_const, d_bits_u8, d_norms_u16,
                doc_offsets[d], doc_offsets[d + 1], Q_toks, n_bytes, agg_mode, cl, q_max.data()
            );
        }
    });
}

static void gw1b_1bq_maxsim_topk_impl(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int top_k, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int k = 0; k < top_k; ++k) { out_indices[k] = -1; out_scores[k] = -1e30f; }
    };
    if (N_docs <= 0 || D <= 0) { fill_empty(); return; }
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);
    FsVec<int32_t> active_docs;
    if (has_filter) {
        build_maxsim_active_docs(N_docs, allow_bitset, bitset_words, doc_ids, n_selected_docs, active_docs);
        if (active_docs.empty()) { fill_empty(); return; }
    }
    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    const int eff_k = fs_min(top_k, n_items);
    const int N_toks = doc_offsets[N_docs];

    if (Q_toks <= 0 || N_toks <= 0) {
        FsVec<ScoreId> heap;
        heap.reserve(static_cast<size_t>(eff_k));
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            const float sc = (Q_toks <= 0 && doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            topk_push(heap, eff_k, sc, d);
        }
        topk_finalize(heap, eff_k, top_k, out_indices, out_scores);
        return;
    }

    const int n_bytes = D / 8;
    FsVec<float> cos_lut;
    build_gw1b_cos_lut(D, cos_lut);
    const float* cl = cos_lut.data();

    int64_t active_toks = has_filter ? 0 : static_cast<int64_t>(N_toks);
    if (has_filter) {
        for (int i = 0; i < n_items; ++i) {
            const int d = active_docs[static_cast<size_t>(i)];
            active_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
    }
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q_toks) * static_cast<uint64_t>(active_toks) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (1ULL << 19)) ? 1 : fs_min(workers, fs_max(1, n_items / 16));
    FsVec<int> splits;
    build_token_balanced_splits(has_filter, active_docs, doc_offsets, N_docs, n_tasks, splits);

    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * static_cast<size_t>(eff_k));
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks), 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int i0 = splits[tid], i1 = splits[tid + 1];
        FlatTopK h;
        h.init(flat_heaps.data() + static_cast<size_t>(tid) * static_cast<size_t>(eff_k), eff_k);
        if (i0 < i1) {
            FsVec<float> q_max(static_cast<size_t>(Q_toks));
            for (int i = i0; i < i1; ++i) {
                const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
                const float sc = gw1b_1bq_score_one_doc(
                    q_bits_u8, q_norm, q_const, d_bits_u8, d_norms_u16,
                    doc_offsets[d], doc_offsets[d + 1], Q_toks, n_bytes, agg_mode, cl, q_max.data()
                );
                if (!std::isnan(sc) && (h.size < h.cap || sc >= h.thresh)) h.push(sc, d);
            }
        }
        heap_sizes[tid] = h.size;
    });

    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks) * static_cast<size_t>(eff_k));
    for (int tid = 0; tid < n_tasks; ++tid) {
        merged.append(flat_heaps.data() + static_cast<size_t>(tid) * static_cast<size_t>(eff_k), static_cast<size_t>(heap_sizes[tid]));
    }
    topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_indices, out_scores);
}

// ============================================================================
// PHASE 2: Zero-Spill FS_NOINLINE nf4_vqtbl & binary_nf4 Kernels
// ============================================================================

alignas(16) static constexpr int8_t NF4_LUT_I8[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6,
       6,  18,  31,  44,  58,  75,  96, 127
};

#if FS_X86_64 && (FS_ENABLE_AVX512_VNNI || FS_ENABLE_AVX2_VNNI)
alignas(16) static constexpr uint8_t NF4_LUT_U8_BIASED[16] = {
      1,  32,  53,  70,  84,  97, 110, 122,
    134, 146, 159, 172, 186, 203, 224, 255
};
#endif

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
#elif FS_X86_64 && (FS_ENABLE_AVX512_VPOPCNTDQ || FS_ENABLE_AVX512_BW || FS_ENABLE_AVX2 || FS_ENABLE_SSE42)
    uint32_t h4[4];
    gw1b_4bq_hamming4_1d_kernel(q0, q1, q2, q3, db, n_bytes, h4);
    out4[0] = static_cast<uint16_t>(h4[0]);
    out4[1] = static_cast<uint16_t>(h4[1]);
    out4[2] = static_cast<uint16_t>(h4[2]);
    out4[3] = static_cast<uint16_t>(h4[3]);
    return;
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
#if FS_X86_64 && FS_ENABLE_SSE42
    const __m128i m_even = _mm_setr_epi8(0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i m_odd  = _mm_setr_epi8(1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1);
#endif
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
#elif FS_X86_64 && FS_ENABLE_SSE42
        for (; k < d_vec; k += 32) {
            __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
            __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k + 16));
            __m128i ev = _mm_unpacklo_epi64(_mm_shuffle_epi8(v0, m_even), _mm_shuffle_epi8(v1, m_even));
            __m128i od = _mm_unpacklo_epi64(_mm_shuffle_epi8(v0, m_odd),  _mm_shuffle_epi8(v1, m_odd));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k + 0), ev);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k + 16), od);
        }
#else
        for (; k < d_vec; k += 32) {
            for (int j = 0; j < 16; ++j) { dst[k + j] = src[k + 2*j]; dst[k + 16 + j] = src[k + 2*j + 1]; }
        }
#endif
        for (; k < D; ++k) dst[k] = src[k];
    }
}

static inline int32_t compute_q_nf4_vnni_bias(const int8_t* __restrict__ q_eo_row, int D) {
#if FS_X86_64 && (FS_ENABLE_AVX512_VNNI || FS_ENABLE_AVX2_VNNI)
    const int d_vec = (D / 32) * 32;
    int32_t s = 0;
    for (int k = 0; k < d_vec; ++k) s += static_cast<int32_t>(q_eo_row[k]);
    return 128 * s;
#else
    (void)q_eo_row; (void)D;
    return 0;
#endif
}

static FS_NOINLINE int32_t dot_nf4_1q_1d(const int8_t* __restrict__ qe, const uint8_t* __restrict__ dn, int D, int32_t q_bias = 0) {
    int k = 0;
    int32_t dot = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    (void)q_bias;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VNNI
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m512i acc = _mm512_setzero_si512();
    for (; k + 64 <= D; k += 64) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1) + 16));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i i1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128));
        __m512i d512 = _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1));
        acc = _mm512_dpbusd_epi32(acc, d512, _mm512_loadu_si512(qe + k));
    }
    int32_t biased = _mm512_reduce_add_epi32(acc);
    if (k + 32 <= D) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i d256 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), i0);
        __m256i a256 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qe + k)));
        biased += fs_hsum_epi32_256(a256);
        k += 32;
    }
    dot = biased - q_bias;
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    (void)q_bias;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_I8));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    for (; k + 64 <= D; k += 64) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1) + 16));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i i1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128));
        __m512i d512 = _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1));
        __m512i d0 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(d512));
        __m512i d1 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(d512, 1));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qe + k))), d0));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qe + k + 32))), d1));
    }
    if (k + 32 <= D) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i d256 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), i0);
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qe + k))), _mm512_cvtepi8_epi16(d256)));
        k += 32;
    }
    dot = _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
#elif FS_X86_64 && FS_ENABLE_AVX2_VNNI
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i acc = _mm256_setzero_si256();
    for (; k + 32 <= D; k += 32) {
        __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i d256 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), m0f128), _mm_and_si128(p, m0f128)));
        acc = _mm256_dpbusd_avx_epi32(acc, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qe + k)));
    }
    dot = fs_hsum_epi32_256(acc) - q_bias;
#elif FS_X86_64 && FS_ENABLE_AVX2
    (void)q_bias;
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
    dot = fs_hsum_epi32_256(_mm256_add_epi32(a0, a1));
#elif FS_X86_64 && FS_ENABLE_SSE42
    (void)q_bias;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_I8));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
    for (; k + 32 <= D; k += 32) {
        __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m128i de = _mm_shuffle_epi8(lut, _mm_and_si128(p, m0f));
        __m128i do_ = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(p, 4), m0f));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qe + k + 0))),  _mm_cvtepi8_epi16(de)));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qe + k + 8))),  _mm_cvtepi8_epi16(_mm_srli_si128(de, 8))));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qe + k + 16))), _mm_cvtepi8_epi16(do_)));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qe + k + 24))), _mm_cvtepi8_epi16(_mm_srli_si128(do_, 8))));
    }
    dot = fs_hsum_epi32_128(_mm_add_epi32(a0, a1));
#else
    (void)q_bias;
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

static FS_NOINLINE void dot_nf4_4q_1d(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const uint8_t* __restrict__ dn, int D,
    int32_t qb0, int32_t qb1, int32_t qb2, int32_t qb3,
    int32_t* __restrict__ out4
) {
    int k = 0;
#if FS_ARM64 && FS_ENABLE_DOTPROD
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VNNI
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    for (; k + 64 <= D; k += 64) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1) + 16));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i i1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128));
        __m512i d512 = _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1));
        a0 = _mm512_dpbusd_epi32(a0, d512, _mm512_loadu_si512(q0 + k));
        a1 = _mm512_dpbusd_epi32(a1, d512, _mm512_loadu_si512(q1 + k));
        a2 = _mm512_dpbusd_epi32(a2, d512, _mm512_loadu_si512(q2 + k));
        a3 = _mm512_dpbusd_epi32(a3, d512, _mm512_loadu_si512(q3 + k));
    }
    int32_t s0 = _mm512_reduce_add_epi32(a0), s1 = _mm512_reduce_add_epi32(a1);
    int32_t s2 = _mm512_reduce_add_epi32(a2), s3 = _mm512_reduce_add_epi32(a3);
    if (k + 32 <= D) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i d256 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), i0);
        const __m256i z = _mm256_setzero_si256();
        s0 += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + k))));
        s1 += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + k))));
        s2 += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + k))));
        s3 += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + k))));
        k += 32;
    }
    s0 -= qb0; s1 -= qb1; s2 -= qb2; s3 -= qb3;
#elif FS_X86_64 && FS_ENABLE_AVX512_BW
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_I8));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    for (; k + 64 <= D; k += 64) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1) + 16));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i i1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128));
        __m512i d512 = _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1));
        __m512i d0 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(d512));
        __m512i d1 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(d512, 1));
        auto st = [&](const int8_t* qr, __m512i& acc) {
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k))), d0));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qr + k + 32))), d1));
        };
        st(q0, a0); st(q1, a1); st(q2, a2); st(q3, a3);
    }
    if (k + 32 <= D) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m512i d0 = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), i0));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + k))), d0));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + k))), d0));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + k))), d0));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + k))), d0));
        k += 32;
    }
    int32_t s0 = _mm512_reduce_add_epi32(a0), s1 = _mm512_reduce_add_epi32(a1);
    int32_t s2 = _mm512_reduce_add_epi32(a2), s3 = _mm512_reduce_add_epi32(a3);
#elif FS_X86_64 && FS_ENABLE_AVX2_VNNI
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
    for (; k + 32 <= D; k += 32) {
        __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m256i d256 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), m0f128), _mm_and_si128(p, m0f128)));
        a0 = _mm256_dpbusd_avx_epi32(a0, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + k)));
        a1 = _mm256_dpbusd_avx_epi32(a1, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + k)));
        a2 = _mm256_dpbusd_avx_epi32(a2, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + k)));
        a3 = _mm256_dpbusd_avx_epi32(a3, d256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + k)));
    }
    int32_t s0 = fs_hsum_epi32_256(a0) - qb0, s1 = fs_hsum_epi32_256(a1) - qb1;
    int32_t s2 = fs_hsum_epi32_256(a2) - qb2, s3 = fs_hsum_epi32_256(a3) - qb3;
#elif FS_X86_64 && FS_ENABLE_AVX2
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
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
    int32_t s0=fs_hsum_epi32_256(a0), s1=fs_hsum_epi32_256(a1);
    int32_t s2=fs_hsum_epi32_256(a2), s3=fs_hsum_epi32_256(a3);
#elif FS_X86_64 && FS_ENABLE_SSE42
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_I8));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i a0=_mm_setzero_si128(), a1=_mm_setzero_si128(), a2=_mm_setzero_si128(), a3=_mm_setzero_si128();
    for (; k + 32 <= D; k += 32) {
        __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (k >> 1)));
        __m128i de = _mm_shuffle_epi8(lut, _mm_and_si128(p, m0f));
        __m128i do_ = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(p, 4), m0f));
        __m128i d0 = _mm_cvtepi8_epi16(de), d1 = _mm_cvtepi8_epi16(_mm_srli_si128(de, 8));
        __m128i d2 = _mm_cvtepi8_epi16(do_), d3 = _mm_cvtepi8_epi16(_mm_srli_si128(do_, 8));
        auto step = [&](const int8_t* qr, __m128i& acc) {
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k + 0))),  d0));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k + 8))),  d1));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k + 16))), d2));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + k + 24))), d3));
        };
        step(q0, a0); step(q1, a1); step(q2, a2); step(q3, a3);
    }
    int32_t s0=fs_hsum_epi32_128(a0), s1=fs_hsum_epi32_128(a1);
    int32_t s2=fs_hsum_epi32_128(a2), s3=fs_hsum_epi32_128(a3);
#else
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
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

// 4 queries x 2 docs: loads q0..q3 ONCE per 2 docs, ZERO spills!
static FS_NOINLINE void dot_nf4_4q_2d(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const uint8_t* __restrict__ dn0, const uint8_t* __restrict__ dn1,
    int D, int32_t qb0, int32_t qb1, int32_t qb2, int32_t qb3,
    int32_t* __restrict__ out_d0_4, int32_t* __restrict__ out_d1_4
) {
#if FS_ARM64 && FS_ENABLE_DOTPROD
    (void)qb0; (void)qb1; (void)qb2; (void)qb3;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VNNI
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    __m512i b0=_mm512_setzero_si512(), b1=_mm512_setzero_si512(), b2=_mm512_setzero_si512(), b3=_mm512_setzero_si512();
    int k = 0;
    auto load64 = [&](const uint8_t* dn, int kk) -> __m512i {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (kk >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (kk >> 1) + 16));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i i1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128));
        return _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1));
    };
    for (; k + 64 <= D; k += 64) {
        __m512i d0 = load64(dn0, k), d1 = load64(dn1, k);
        __m512i vq;
        vq = _mm512_loadu_si512(q0 + k); a0 = _mm512_dpbusd_epi32(a0, d0, vq); b0 = _mm512_dpbusd_epi32(b0, d1, vq);
        vq = _mm512_loadu_si512(q1 + k); a1 = _mm512_dpbusd_epi32(a1, d0, vq); b1 = _mm512_dpbusd_epi32(b1, d1, vq);
        vq = _mm512_loadu_si512(q2 + k); a2 = _mm512_dpbusd_epi32(a2, d0, vq); b2 = _mm512_dpbusd_epi32(b2, d1, vq);
        vq = _mm512_loadu_si512(q3 + k); a3 = _mm512_dpbusd_epi32(a3, d0, vq); b3 = _mm512_dpbusd_epi32(b3, d1, vq);
    }
    int32_t r0[4] = {_mm512_reduce_add_epi32(a0), _mm512_reduce_add_epi32(a1), _mm512_reduce_add_epi32(a2), _mm512_reduce_add_epi32(a3)};
    int32_t r1[4] = {_mm512_reduce_add_epi32(b0), _mm512_reduce_add_epi32(b1), _mm512_reduce_add_epi32(b2), _mm512_reduce_add_epi32(b3)};
    if (k + 32 <= D) {
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128), z = _mm256_setzero_si256();
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn0 + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn1 + (k >> 1)));
        __m256i d0 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128)));
        __m256i d1 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128)));
        const int8_t* qs[4] = {q0, q1, q2, q3};
        for (int t = 0; t < 4; ++t) {
            __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[t] + k));
            r0[t] += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d0, vq));
            r1[t] += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d1, vq));
        }
        k += 32;
    }
    r0[0] -= qb0; r0[1] -= qb1; r0[2] -= qb2; r0[3] -= qb3;
    r1[0] -= qb0; r1[1] -= qb1; r1[2] -= qb2; r1[3] -= qb3;
    for (; k < D; ++k) {
        int bi = k >> 1;
        int32_t v0 = NF4_LUT_I8[(k & 1) ? (dn0[bi] >> 4) : (dn0[bi] & 0x0Fu)];
        int32_t v1 = NF4_LUT_I8[(k & 1) ? (dn1[bi] >> 4) : (dn1[bi] & 0x0Fu)];
        r0[0]+=q0[k]*v0; r0[1]+=q1[k]*v0; r0[2]+=q2[k]*v0; r0[3]+=q3[k]*v0;
        r1[0]+=q0[k]*v1; r1[1]+=q1[k]*v1; r1[2]+=q2[k]*v1; r1[3]+=q3[k]*v1;
    }
    for (int i = 0; i < 4; ++i) { out_d0_4[i] = r0[i]; out_d1_4[i] = r1[i]; }
#elif FS_X86_64 && FS_ENABLE_AVX2_VNNI
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED)));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
    __m256i b0=_mm256_setzero_si256(), b1=_mm256_setzero_si256(), b2=_mm256_setzero_si256(), b3=_mm256_setzero_si256();
    int k = 0;
    for (; k + 32 <= D; k += 32) {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn0 + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn1 + (k >> 1)));
        __m256i d0 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128)));
        __m256i d1 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128)));
        __m256i vq;
        vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + k)); a0 = _mm256_dpbusd_avx_epi32(a0, d0, vq); b0 = _mm256_dpbusd_avx_epi32(b0, d1, vq);
        vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + k)); a1 = _mm256_dpbusd_avx_epi32(a1, d0, vq); b1 = _mm256_dpbusd_avx_epi32(b1, d1, vq);
        vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + k)); a2 = _mm256_dpbusd_avx_epi32(a2, d0, vq); b2 = _mm256_dpbusd_avx_epi32(b2, d1, vq);
        vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + k)); a3 = _mm256_dpbusd_avx_epi32(a3, d0, vq); b3 = _mm256_dpbusd_avx_epi32(b3, d1, vq);
    }
    int32_t r0[4] = {fs_hsum_epi32_256(a0)-qb0, fs_hsum_epi32_256(a1)-qb1, fs_hsum_epi32_256(a2)-qb2, fs_hsum_epi32_256(a3)-qb3};
    int32_t r1[4] = {fs_hsum_epi32_256(b0)-qb0, fs_hsum_epi32_256(b1)-qb1, fs_hsum_epi32_256(b2)-qb2, fs_hsum_epi32_256(b3)-qb3};
    for (; k < D; ++k) {
        int bi = k >> 1;
        int32_t v0 = NF4_LUT_I8[(k & 1) ? (dn0[bi] >> 4) : (dn0[bi] & 0x0Fu)];
        int32_t v1 = NF4_LUT_I8[(k & 1) ? (dn1[bi] >> 4) : (dn1[bi] & 0x0Fu)];
        r0[0]+=q0[k]*v0; r0[1]+=q1[k]*v0; r0[2]+=q2[k]*v0; r0[3]+=q3[k]*v0;
        r1[0]+=q0[k]*v1; r1[1]+=q1[k]*v1; r1[2]+=q2[k]*v1; r1[3]+=q3[k]*v1;
    }
    for (int i = 0; i < 4; ++i) { out_d0_4[i] = r0[i]; out_d1_4[i] = r1[i]; }
#else
    dot_nf4_4q_1d(q0, q1, q2, q3, dn0, D, qb0, qb1, qb2, qb3, out_d0_4);
    dot_nf4_4q_1d(q0, q1, q2, q3, dn1, D, qb0, qb1, qb2, qb3, out_d1_4);
#endif
}

// 8 queries x 2 docs: 16 accumulators, ZERO register spills on NEON & AVX-512 VNNI!
static FS_NOINLINE void dot_nf4_8q_2d_sdot(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const int8_t* __restrict__ q4, const int8_t* __restrict__ q5,
    const int8_t* __restrict__ q6, const int8_t* __restrict__ q7,
    const uint8_t* __restrict__ dn0, const uint8_t* __restrict__ dn1,
    int D, const int32_t* __restrict__ qb8, int32_t* __restrict__ o0, int32_t* __restrict__ o1
) {
#if FS_ARM64 && FS_ENABLE_DOTPROD
    (void)qb8;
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
#elif FS_X86_64 && FS_ENABLE_AVX512_VNNI
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(NF4_LUT_U8_BIASED));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512(), a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
    __m512i b0=_mm512_setzero_si512(), b1=_mm512_setzero_si512(), b2=_mm512_setzero_si512(), b3=_mm512_setzero_si512();
    __m512i b4=_mm512_setzero_si512(), b5=_mm512_setzero_si512(), b6=_mm512_setzero_si512(), b7=_mm512_setzero_si512();
    int k = 0;
    auto load64 = [&](const uint8_t* dn, int kk) -> __m512i {
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (kk >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn + (kk >> 1) + 16));
        __m256i i0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128));
        __m256i i1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128));
        return _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1));
    };
    for (; k + 64 <= D; k += 64) {
        __m512i d0 = load64(dn0, k), d1 = load64(dn1, k);
        __m512i vq;
        vq = _mm512_loadu_si512(q0 + k); a0 = _mm512_dpbusd_epi32(a0, d0, vq); b0 = _mm512_dpbusd_epi32(b0, d1, vq);
        vq = _mm512_loadu_si512(q1 + k); a1 = _mm512_dpbusd_epi32(a1, d0, vq); b1 = _mm512_dpbusd_epi32(b1, d1, vq);
        vq = _mm512_loadu_si512(q2 + k); a2 = _mm512_dpbusd_epi32(a2, d0, vq); b2 = _mm512_dpbusd_epi32(b2, d1, vq);
        vq = _mm512_loadu_si512(q3 + k); a3 = _mm512_dpbusd_epi32(a3, d0, vq); b3 = _mm512_dpbusd_epi32(b3, d1, vq);
        vq = _mm512_loadu_si512(q4 + k); a4 = _mm512_dpbusd_epi32(a4, d0, vq); b4 = _mm512_dpbusd_epi32(b4, d1, vq);
        vq = _mm512_loadu_si512(q5 + k); a5 = _mm512_dpbusd_epi32(a5, d0, vq); b5 = _mm512_dpbusd_epi32(b5, d1, vq);
        vq = _mm512_loadu_si512(q6 + k); a6 = _mm512_dpbusd_epi32(a6, d0, vq); b6 = _mm512_dpbusd_epi32(b6, d1, vq);
        vq = _mm512_loadu_si512(q7 + k); a7 = _mm512_dpbusd_epi32(a7, d0, vq); b7 = _mm512_dpbusd_epi32(b7, d1, vq);
    }
    int32_t r0[8] = {
        _mm512_reduce_add_epi32(a0), _mm512_reduce_add_epi32(a1), _mm512_reduce_add_epi32(a2), _mm512_reduce_add_epi32(a3),
        _mm512_reduce_add_epi32(a4), _mm512_reduce_add_epi32(a5), _mm512_reduce_add_epi32(a6), _mm512_reduce_add_epi32(a7)
    };
    int32_t r1[8] = {
        _mm512_reduce_add_epi32(b0), _mm512_reduce_add_epi32(b1), _mm512_reduce_add_epi32(b2), _mm512_reduce_add_epi32(b3),
        _mm512_reduce_add_epi32(b4), _mm512_reduce_add_epi32(b5), _mm512_reduce_add_epi32(b6), _mm512_reduce_add_epi32(b7)
    };
    if (k + 32 <= D) {
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128), z = _mm256_setzero_si256();
        __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn0 + (k >> 1)));
        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dn1 + (k >> 1)));
        __m256i d0 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), m0f128), _mm_and_si128(p0, m0f128)));
        __m256i d1 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), m0f128), _mm_and_si128(p1, m0f128)));
        const int8_t* qs[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
        for (int t = 0; t < 8; ++t) {
            __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs[t] + k));
            r0[t] += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d0, vq));
            r1[t] += fs_hsum_epi32_256(_mm256_dpbusd_epi32(z, d1, vq));
        }
        k += 32;
    }
    for (int t = 0; t < 8; ++t) { r0[t] -= qb8[t]; r1[t] -= qb8[t]; }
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
    dot_nf4_4q_2d(q0, q1, q2, q3, dn0, dn1, D, qb8[0], qb8[1], qb8[2], qb8[3], o0, o1);
    dot_nf4_4q_2d(q4, q5, q6, q7, dn0, dn1, D, qb8[4], qb8[5], qb8[6], qb8[7], o0 + 4, o1 + 4);
#endif
}

static inline uint8_t nf4_quantize_scalar_code(float scaled_val) {
    int idx = (scaled_val >= NF4_MIDPOINTS_I8[7]) ? 8 : 0;
    idx += (scaled_val >= NF4_MIDPOINTS_I8[idx + 3]) ? 4 : 0;
    idx += (scaled_val >= NF4_MIDPOINTS_I8[idx + 1]) ? 2 : 0;
    if (idx < 15 && scaled_val >= NF4_MIDPOINTS_I8[idx]) idx += 1;
    return static_cast<uint8_t>(idx);
}

static inline void nf4_quantize_row_codes(
    const float* __restrict__ rot, int D, float mul, uint8_t* __restrict__ codes_row
) {
    int k = 0;
#if FS_X86_64 && FS_ENABLE_AVX512_BW
    const __m512 vmul = _mm512_set1_ps(mul);
    const __m512i vone = _mm512_set1_epi32(1);
    __m512 vmids[15];
    for (int t = 0; t < 15; ++t) vmids[t] = _mm512_set1_ps(NF4_MIDPOINTS_I8[t]);
    for (; k + 16 <= D; k += 16) {
        __m512 vx = _mm512_mul_ps(_mm512_loadu_ps(rot + k), vmul);
        __m512i idx = _mm512_setzero_si512();
        for (int t = 0; t < 15; ++t) {
            __mmask16 m = _mm512_cmp_ps_mask(vx, vmids[t], _CMP_GE_OQ);
            idx = _mm512_mask_add_epi32(idx, m, idx, vone);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(codes_row + k), _mm512_cvtepi32_epi8(idx));
    }
#elif FS_X86_64 && FS_ENABLE_AVX2
    const __m256 vmul = _mm256_set1_ps(mul);
    __m256 vmids[15];
    for (int t = 0; t < 15; ++t) vmids[t] = _mm256_set1_ps(NF4_MIDPOINTS_I8[t]);
    for (; k + 8 <= D; k += 8) {
        __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(rot + k), vmul);
        __m256i idx = _mm256_setzero_si256();
        for (int t = 0; t < 15; ++t) {
            idx = _mm256_sub_epi32(idx, _mm256_castps_si256(_mm256_cmp_ps(vx, vmids[t], _CMP_GE_OQ)));
        }
        __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(idx), _mm256_extracti128_si256(idx, 1));
        __m128i p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(codes_row + k), p8);
    }
#elif FS_X86_64 && FS_ENABLE_SSE42
    const __m128 vmul = _mm_set1_ps(mul);
    __m128 vmids[15];
    for (int t = 0; t < 15; ++t) vmids[t] = _mm_set1_ps(NF4_MIDPOINTS_I8[t]);
    for (; k + 4 <= D; k += 4) {
        __m128 vx = _mm_mul_ps(_mm_loadu_ps(rot + k), vmul);
        __m128i idx = _mm_setzero_si128();
        for (int t = 0; t < 15; ++t) {
            idx = _mm_sub_epi32(idx, _mm_castps_si128(_mm_cmpge_ps(vx, vmids[t])));
        }
        __m128i p16 = _mm_packus_epi32(idx, idx);
        __m128i p8 = _mm_packus_epi16(p16, p16);
        uint32_t packed4 = static_cast<uint32_t>(_mm_cvtsi128_si32(p8));
        std::memcpy(codes_row + k, &packed4, 4);
    }
#endif
    for (; k < D; ++k) codes_row[k] = nf4_quantize_scalar_code(rot[k] * mul);
}


// ============================================================================
// PHASE 2: Multi-ISA SIMD FastScan (vqtbl1q_u8 / vpshufb) + allow_bitset
// for .vpack v3 e8_2b and l5_r4 (none, dg_55_75, dg_65_75) (`fs-p7wq`)
// ============================================================================

static inline uint32_t fs_popcnt32(uint32_t x) {
    return popcnt64(static_cast<uint64_t>(x));
}

static inline uint32_t bitset_tile16_mask(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int d0, int valid
) {
    if (valid <= 0) return 0u;
    const uint32_t valid_mask = (valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u);
    if (allow_bitset == nullptr) return valid_mask;
    const int w = d0 >> 6;
    if (w < 0 || w >= bitset_words) return 0u;
    const uint32_t raw = static_cast<uint32_t>((allow_bitset[w] >> (d0 & 63)) & 0xFFFFULL);
    return raw & valid_mask;
}

[[maybe_unused]] static inline uint32_t bitset_tile32_mask(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int d0, int valid
) {
    if (valid <= 0) return 0u;
    const uint32_t valid_mask = (valid >= 32) ? 0xFFFFFFFFu : ((1u << valid) - 1u);
    if (allow_bitset == nullptr) return valid_mask;
    const int w = d0 >> 6;
    if (w < 0 || w >= bitset_words) return 0u;
    const uint32_t raw = static_cast<uint32_t>((allow_bitset[w] >> (d0 & 63)) & 0xFFFFFFFFULL);
    return raw & valid_mask;
}

struct L5VPackTables {
    uint32_t rm_lo[256];
    uint32_t rm_hi[256];
    uint32_t u_tab[32];
    uint32_t p_mask;
    float subgain_none[64];
    float subgain_dg55[64];
    float subgain_dg65[64];
};

static int l5_gf32_mul(int a, int b) {
    int res = 0;
    for (int i = 0; i < 5; ++i) {
        if (b & 1) res ^= a;
        int hi = a & 16;
        a = (a << 1) & 31;
        if (hi) a ^= 0b00101;
        b >>= 1;
    }
    return res;
}

static int l5_gf32_pow(int a, int exp) {
    int res = 1, base = a;
    while (exp > 0) {
        if (exp & 1) res = l5_gf32_mul(res, base);
        base = l5_gf32_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static int l5_gf32_trace(int a) {
    int t = a, acc = a;
    for (int i = 0; i < 4; ++i) {
        t = l5_gf32_mul(t, t);
        acc ^= t;
    }
    return acc & 1;
}

static L5VPackTables make_l5_vpack_tables() {
    L5VPackTables tbl;
    std::memset(&tbl, 0, sizeof(tbl));
    uint32_t g_masks[16];
    int row = 0;
    g_masks[row++] = 0xFFFFFFFFu;
    for (int b0 = 0; b0 < 5; ++b0) {
        uint32_t m = 0;
        for (int x = 0; x < 32; ++x) if ((x >> b0) & 1) m |= (1u << x);
        g_masks[row++] = m;
    }
    for (int b0 = 0; b0 < 5; ++b0) {
        for (int b1 = b0 + 1; b1 < 5; ++b1) {
            uint32_t m = 0;
            for (int x = 0; x < 32; ++x) if (((x >> b0) & 1) && ((x >> b1) & 1)) m |= (1u << x);
            g_masks[row++] = m;
        }
    }
    for (int b = 0; b < 256; ++b) {
        uint32_t mlo = 0, mhi = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if ((b >> bit) & 1) {
                mlo ^= g_masks[bit];
                mhi ^= g_masks[bit + 8];
            }
        }
        tbl.rm_lo[b] = mlo;
        tbl.rm_hi[b] = mhi;
    }
    int u_gens[5][32];
    for (int bit = 0; bit < 5; ++bit) {
        for (int x = 0; x < 32; ++x) {
            u_gens[bit][x] = l5_gf32_trace(l5_gf32_mul(1 << bit, l5_gf32_pow(x, 11)));
        }
    }
    uint32_t pm = 0;
    for (int m = 0; m < 32; ++m) {
        uint32_t um = 0;
        int psum = 0;
        for (int x = 0; x < 32; ++x) {
            int acc = 0;
            for (int bit = 0; bit < 5; ++bit) if ((m >> bit) & 1) acc += 2 * u_gens[bit][x];
            if ((acc >> 1) & 1) um |= (1u << x);
            psum += (acc >> 2);
        }
        tbl.u_tab[m] = um;
        if (psum & 1) pm |= (1u << m);
    }
    tbl.p_mask = pm;
    for (int q = 0; q < 64; ++q) {
        tbl.subgain_none[q] = (q == 32) ? 1.0f : static_cast<float>(std::exp2(static_cast<double>(q - 32) / 24.0));
    }
    const double s55 = 3.53 / 2.92;
    const double s65 = 3.53 / 3.29;
    for (int q = 0; q < 32; ++q) {
        const double g = (q == 16) ? 1.0 : std::exp2(static_cast<double>(q - 16) / 24.0);
        tbl.subgain_dg55[q] = static_cast<float>(g * s55);
        tbl.subgain_dg55[32 + q] = static_cast<float>(g);
        tbl.subgain_dg65[q] = static_cast<float>(g * s65);
        tbl.subgain_dg65[32 + q] = static_cast<float>(g);
    }
    return tbl;
}

static const L5VPackTables& get_l5_vpack_tables() {
    static const L5VPackTables tbl = make_l5_vpack_tables();
    return tbl;
}

// ---------- E8_2B int18 (6+6+6 bit) Split-3-Byte LUT + Multi-ISA Kernels ----------

struct E8Lut18 {
    // Interleaved per query, per E8 block: [b0(64B), b1(64B), b2(64B)] = 192 B / E8 block
    FsVec<uint8_t> data;
    FsVec<uint8_t> x7;   // [Q, n_e8 * 4]: (b0, b1, b2_as_u8, 0)
    FsVec<float> scale;  // [Q]
};

static void build_e8_lut18(
    const float* __restrict__ q_rot, int Q, int D, bool symmetric, E8Lut18& out
) {
    const int n_e8 = D / 8;
    const size_t q_dstride = static_cast<size_t>(n_e8) * 192;
    const size_t q_xstride = static_cast<size_t>(n_e8) * 4;
    out.data.resize(static_cast<size_t>(Q) * q_dstride);
    out.x7.resize(static_cast<size_t>(Q) * q_xstride);
    out.scale.resize(static_cast<size_t>(Q));

    const float sh0 = symmetric ? -1.75f : -2.0f;
    FsVec<float> tmp(static_cast<size_t>(n_e8) * 65);
    constexpr double QMAX = 131071.0;

    for (int qi = 0; qi < Q; ++qi) {
        const float* qr = q_rot + static_cast<size_t>(qi) * D;
        uint8_t* pd = out.data.data() + static_cast<size_t>(qi) * q_dstride;
        uint8_t* px = out.x7.data() + static_cast<size_t>(qi) * q_xstride;
        bool has_nonfinite = false;
        for (int d = 0; d < D; ++d) {
            if (!std::isfinite(qr[d])) { has_nonfinite = true; break; }
        }
        float max_abs = 0.0f;
        if (!has_nonfinite) {
            for (int e = 0; e < n_e8; ++e) {
                const float* x = qr + e * 8;
                const float xsum = ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
                if (!std::isfinite(xsum)) { has_nonfinite = true; break; }
                float* dst = tmp.data() + static_cast<size_t>(e) * 65;
                for (int k = 0; k < 16; ++k) {
                    const float ulo = static_cast<float>(k & 3) - 1.5f;
                    const float uhi = static_cast<float>((k >> 2) & 3) - 1.5f;
                    const float v0 = (ulo * x[0]) + (uhi * x[1]);
                    const float v1 = (ulo * x[2]) + (uhi * x[3]);
                    const float v2 = (ulo * x[4]) + (uhi * x[5]);
                    const float u7h = static_cast<float>((k >> 2) & 1) * 2.0f - 1.5f;
                    const float coset = static_cast<float>((k >> 3) & 1);
                    const float v3 = ((ulo * x[6]) + (u7h * x[7])) + ((sh0 + 1.5f + 0.5f * coset) * xsum);
                    if (!std::isfinite(v0) || !std::isfinite(v1) || !std::isfinite(v2) || !std::isfinite(v3)) {
                        has_nonfinite = true;
                        break;
                    }
                    dst[0  + k] = v0;
                    dst[16 + k] = v1;
                    dst[32 + k] = v2;
                    dst[48 + k] = v3;
                    max_abs = fs_max(max_abs, std::fabs(v0));
                    max_abs = fs_max(max_abs, std::fabs(v1));
                    max_abs = fs_max(max_abs, std::fabs(v2));
                    max_abs = fs_max(max_abs, std::fabs(v3));
                }
                if (has_nonfinite) break;
                dst[64] = x[7];
                max_abs = fs_max(max_abs, std::fabs(x[7]));
            }
        }
        if (has_nonfinite || !std::isfinite(max_abs)) {
            out.scale[qi] = std::nanf("");
            std::memset(pd, 0, q_dstride);
            std::memset(px, 0, q_xstride);
            continue;
        }
        const double s = (max_abs > 0.0f) ? (static_cast<double>(max_abs) / QMAX) : 0.0;
        const double inv_s = (max_abs > 0.0f) ? (QMAX / static_cast<double>(max_abs)) : 0.0;
        out.scale[qi] = static_cast<float>(s);

        for (int e = 0; e < n_e8; ++e) {
            const float* src = tmp.data() + static_cast<size_t>(e) * 65;
            uint8_t* eb0 = pd + static_cast<size_t>(e) * 192;
            uint8_t* eb1 = eb0 + 64;
            int8_t*  eb2 = reinterpret_cast<int8_t*>(eb0 + 128);
            for (int i = 0; i < 64; ++i) {
                int32_t iv = static_cast<int32_t>(std::llrint(static_cast<double>(src[i]) * inv_s));
                if (iv > 131071) iv = 131071;
                if (iv < -131071) iv = -131071;
                eb0[i] = static_cast<uint8_t>(iv & 0x3F);
                eb1[i] = static_cast<uint8_t>((iv >> 6) & 0x3F);
                eb2[i] = static_cast<int8_t>(iv >> 12);
            }
            int32_t iv7 = static_cast<int32_t>(std::llrint(static_cast<double>(src[64]) * inv_s));
            if (iv7 > 131071) iv7 = 131071;
            if (iv7 < -131071) iv7 = -131071;
            px[e * 4 + 0] = static_cast<uint8_t>(iv7 & 0x3F);
            px[e * 4 + 1] = static_cast<uint8_t>((iv7 >> 6) & 0x3F);
            px[e * 4 + 2] = static_cast<uint8_t>(static_cast<int8_t>(iv7 >> 12));
            px[e * 4 + 3] = 0;
        }
    }
}

static inline float e8_finalize_score(
    int32_t tot, float lut_scale, float q_const, float d_scale, float d_bias
) {
    if (d_bias > 0.0f) {
        return (std::isnan(q_const) || std::isnan(lut_scale)) ? std::nanf("") : 0.0f;
    }
    return (q_const + d_bias) + ((static_cast<float>(tot) * lut_scale) * d_scale);
}

[[maybe_unused]] static inline float e8_doc1_int18_scalar(
    const uint8_t* __restrict__ row_u8, int n_e8,
    const uint8_t* __restrict__ lut_q, const uint8_t* __restrict__ x7_q,
    float lut_scale, float q_const, float d_scale, float d_bias
) {
    if (d_bias > 0.0f) {
        return (std::isnan(q_const) || std::isnan(lut_scale)) ? std::nanf("") : 0.0f;
    }
    int32_t s0 = 0, s1 = 0, s2 = 0;
    for (int e = 0; e < n_e8; ++e) {
        const uint8_t blo = row_u8[e * 2 + 0];
        const uint8_t bhi = row_u8[e * 2 + 1];
        const uint32_t n0 = blo & 0x0Fu;
        const uint32_t n1 = blo >> 4;
        const uint32_t n2 = bhi & 0x0Fu;
        const uint32_t n3 = bhi >> 4;
        const uint32_t tp = n0 ^ n1 ^ n2;
        const uint32_t p7 = (tp ^ (tp >> 2) ^ n3) & 1u;
        const uint8_t* eb0 = lut_q + static_cast<size_t>(e) * 192;
        const uint8_t* eb1 = eb0 + 64;
        const int8_t*  eb2 = reinterpret_cast<const int8_t*>(eb0 + 128);
        s0 += static_cast<int32_t>(eb0[0 + n0]) + static_cast<int32_t>(eb0[16 + n1])
            + static_cast<int32_t>(eb0[32 + n2]) + static_cast<int32_t>(eb0[48 + n3]);
        s1 += static_cast<int32_t>(eb1[0 + n0]) + static_cast<int32_t>(eb1[16 + n1])
            + static_cast<int32_t>(eb1[32 + n2]) + static_cast<int32_t>(eb1[48 + n3]);
        s2 += static_cast<int32_t>(eb2[0 + n0]) + static_cast<int32_t>(eb2[16 + n1])
            + static_cast<int32_t>(eb2[32 + n2]) + static_cast<int32_t>(eb2[48 + n3]);
        if (p7 != 0u) {
            s0 += static_cast<int32_t>(x7_q[e * 4 + 0]);
            s1 += static_cast<int32_t>(x7_q[e * 4 + 1]);
            s2 += static_cast<int32_t>(static_cast<int8_t>(x7_q[e * 4 + 2]));
        }
    }
    const int32_t tot = (s2 * 4096) + (s1 * 64) + s0;
    const float acc = static_cast<float>(tot) * lut_scale;
    return (q_const + d_bias) + (acc * d_scale);
}

#if FS_ARM64 && FS_ENABLE_DOTPROD
static inline void neon_load_transpose_16x16_e8(
    const uint8_t* __restrict__ codes_u8, int row_bytes, int d0, int valid, int N, int cb, uint8x16_t out[16]
) {
    uint8x16_t r[16];
    if (valid == 16) {
        const uint8_t* base = codes_u8 + static_cast<size_t>(d0) * row_bytes + cb;
        for (int i = 0; i < 16; ++i) r[i] = vld1q_u8(base + static_cast<size_t>(i) * row_bytes);
    } else {
        for (int i = 0; i < 16; ++i) {
            const int idx = (i < valid) ? (d0 + i) : (N - 1);
            r[i] = vld1q_u8(codes_u8 + static_cast<size_t>(idx) * row_bytes + cb);
        }
    }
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
        out[j]     = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
        out[8 + j] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
    }
}

static FS_NOINLINE void e8_tile16_1q_int18_neon(
    const uint8_t* __restrict__ codes_u8, int row_bytes, int d0, int valid, int N,
    const uint8_t* __restrict__ lut0, const uint8_t* __restrict__ x7_0,
    int32_t* __restrict__ out_tot16
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t v_one = vdupq_n_u8(1);
    uint32x4_t u0_0=vdupq_n_u32(0), u0_1=vdupq_n_u32(0), u0_2=vdupq_n_u32(0), u0_3=vdupq_n_u32(0);
    uint32x4_t u1_0=vdupq_n_u32(0), u1_1=vdupq_n_u32(0), u1_2=vdupq_n_u32(0), u1_3=vdupq_n_u32(0);
    int32x4_t  u2_0=vdupq_n_s32(0), u2_1=vdupq_n_s32(0), u2_2=vdupq_n_s32(0), u2_3=vdupq_n_s32(0);

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 128) {
        const int cb_end = fs_min(row_bytes, cb0 + 128);
        uint16x8_t a0l=vdupq_n_u16(0), a0h=vdupq_n_u16(0);
        uint16x8_t a1l=vdupq_n_u16(0), a1h=vdupq_n_u16(0);
        int16x8_t  a2l=vdupq_n_s16(0), a2h=vdupq_n_s16(0);

        for (int cb = cb0; cb < cb_end; cb += 16) {
            uint8x16_t tr[16];
            neon_load_transpose_16x16_e8(codes_u8, row_bytes, d0, valid, N, cb, tr);
            const int e_base = cb >> 1;
            for (int k = 0; k < 8; ++k) {
                const int e = e_base + k;
                const uint8x16_t blo = tr[2 * k + 0], bhi = tr[2 * k + 1];
                const uint8x16_t n0 = vandq_u8(blo, m0f), n1 = vshrq_n_u8(blo, 4);
                const uint8x16_t n2 = vandq_u8(bhi, m0f), n3 = vshrq_n_u8(bhi, 4);
                const uint8x16_t tp = veorq_u8(veorq_u8(n0, n1), n2);
                const uint8x16_t p7 = vandq_u8(veorq_u8(veorq_u8(tp, vshrq_n_u8(tp, 2)), n3), v_one);
                const uint8x16_t pm = vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(p7)));
                const uint8_t* lb0 = lut0 + static_cast<size_t>(e) * 192;
                const uint8_t* lb1 = lb0 + 64;
                const int8_t*  lb2 = reinterpret_cast<const int8_t*>(lb0 + 128);

                uint8x16_t s0 = vaddq_u8(
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0+0), n0), vqtbl1q_u8(vld1q_u8(lb0+16), n1)),
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0+32), n2), vqtbl1q_u8(vld1q_u8(lb0+48), n3))
                );
                uint8x16_t p0 = vandq_u8(pm, vdupq_n_u8(x7_0[e*4+0]));
                a0l = vaddw_u8(a0l, vget_low_u8(s0)); a0h = vaddw_high_u8(a0h, s0);
                a0l = vaddw_u8(a0l, vget_low_u8(p0)); a0h = vaddw_high_u8(a0h, p0);

                uint8x16_t s1 = vaddq_u8(
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1+0), n0), vqtbl1q_u8(vld1q_u8(lb1+16), n1)),
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1+32), n2), vqtbl1q_u8(vld1q_u8(lb1+48), n3))
                );
                uint8x16_t p1 = vandq_u8(pm, vdupq_n_u8(x7_0[e*4+1]));
                a1l = vaddw_u8(a1l, vget_low_u8(s1)); a1h = vaddw_high_u8(a1h, s1);
                a1l = vaddw_u8(a1l, vget_low_u8(p1)); a1h = vaddw_high_u8(a1h, p1);

                int8x16_t s2 = vaddq_s8(
                    vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2+0), n0), vqtbl1q_s8(vld1q_s8(lb2+16), n1)),
                    vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2+32), n2), vqtbl1q_s8(vld1q_s8(lb2+48), n3))
                );
                int8x16_t p2 = vandq_s8(vreinterpretq_s8_u8(pm), vdupq_n_s8(static_cast<int8_t>(x7_0[e*4+2])));
                a2l = vaddw_s8(a2l, vget_low_s8(s2)); a2h = vaddw_high_s8(a2h, s2);
                a2l = vaddw_s8(a2l, vget_low_s8(p2)); a2h = vaddw_high_s8(a2h, p2);
            }
        }
        u0_0 = vaddw_u16(u0_0, vget_low_u16(a0l)); u0_1 = vaddw_high_u16(u0_1, a0l);
        u0_2 = vaddw_u16(u0_2, vget_low_u16(a0h)); u0_3 = vaddw_high_u16(u0_3, a0h);
        u1_0 = vaddw_u16(u1_0, vget_low_u16(a1l)); u1_1 = vaddw_high_u16(u1_1, a1l);
        u1_2 = vaddw_u16(u1_2, vget_low_u16(a1h)); u1_3 = vaddw_high_u16(u1_3, a1h);
        u2_0 = vaddw_s16(u2_0, vget_low_s16(a2l)); u2_1 = vaddw_high_s16(u2_1, a2l);
        u2_2 = vaddw_s16(u2_2, vget_low_s16(a2h)); u2_3 = vaddw_high_s16(u2_3, a2h);
    }

    vst1q_s32(out_tot16 +  0, vaddq_s32(vaddq_s32(vshlq_n_s32(u2_0, 12), vshlq_n_s32(vreinterpretq_s32_u32(u1_0), 6)), vreinterpretq_s32_u32(u0_0)));
    vst1q_s32(out_tot16 +  4, vaddq_s32(vaddq_s32(vshlq_n_s32(u2_1, 12), vshlq_n_s32(vreinterpretq_s32_u32(u1_1), 6)), vreinterpretq_s32_u32(u0_1)));
    vst1q_s32(out_tot16 +  8, vaddq_s32(vaddq_s32(vshlq_n_s32(u2_2, 12), vshlq_n_s32(vreinterpretq_s32_u32(u1_2), 6)), vreinterpretq_s32_u32(u0_2)));
    vst1q_s32(out_tot16 + 12, vaddq_s32(vaddq_s32(vshlq_n_s32(u2_3, 12), vshlq_n_s32(vreinterpretq_s32_u32(u1_3), 6)), vreinterpretq_s32_u32(u0_3)));
}

static FS_NOINLINE void e8_tile16_2q_int18_neon(
    const uint8_t* __restrict__ codes_u8, int row_bytes, int d0, int valid, int N,
    const uint8_t* __restrict__ lut0, const uint8_t* __restrict__ x7_0,
    const uint8_t* __restrict__ lut1, const uint8_t* __restrict__ x7_1,
    int32_t* __restrict__ out_tot0, int32_t* __restrict__ out_tot1
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t v_one = vdupq_n_u8(1);
    std::memset(out_tot0, 0, 16 * sizeof(int32_t));
    std::memset(out_tot1, 0, 16 * sizeof(int32_t));

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 128) {
        const int cb_end = fs_min(row_bytes, cb0 + 128);
        uint16x8_t q0_a0l=vdupq_n_u16(0), q0_a0h=vdupq_n_u16(0), q0_a1l=vdupq_n_u16(0), q0_a1h=vdupq_n_u16(0);
        int16x8_t  q0_a2l=vdupq_n_s16(0), q0_a2h=vdupq_n_s16(0);
        uint16x8_t q1_a0l=vdupq_n_u16(0), q1_a0h=vdupq_n_u16(0), q1_a1l=vdupq_n_u16(0), q1_a1h=vdupq_n_u16(0);
        int16x8_t  q1_a2l=vdupq_n_s16(0), q1_a2h=vdupq_n_s16(0);

        for (int cb = cb0; cb < cb_end; cb += 16) {
            uint8x16_t tr[16];
            neon_load_transpose_16x16_e8(codes_u8, row_bytes, d0, valid, N, cb, tr);
            const int e_base = cb >> 1;
            for (int k = 0; k < 8; ++k) {
                const int e = e_base + k;
                const uint8x16_t blo = tr[2 * k + 0], bhi = tr[2 * k + 1];
                const uint8x16_t n0 = vandq_u8(blo, m0f), n1 = vshrq_n_u8(blo, 4);
                const uint8x16_t n2 = vandq_u8(bhi, m0f), n3 = vshrq_n_u8(bhi, 4);
                const uint8x16_t tp = veorq_u8(veorq_u8(n0, n1), n2);
                const uint8x16_t p7 = vandq_u8(veorq_u8(veorq_u8(tp, vshrq_n_u8(tp, 2)), n3), v_one);
                const uint8x16_t pm = vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(p7)));
                const size_t loff = static_cast<size_t>(e) * 192;

                auto step = [&](const uint8_t* lq, const uint8_t* xq,
                                uint16x8_t& a0l, uint16x8_t& a0h, uint16x8_t& a1l, uint16x8_t& a1h,
                                int16x8_t& a2l, int16x8_t& a2h) {
                    const uint8_t* lb0 = lq + loff;
                    const uint8_t* lb1 = lb0 + 64;
                    const int8_t*  lb2 = reinterpret_cast<const int8_t*>(lb0 + 128);
                    uint8x16_t s0 = vaddq_u8(
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0+0), n0), vqtbl1q_u8(vld1q_u8(lb0+16), n1)),
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0+32), n2), vqtbl1q_u8(vld1q_u8(lb0+48), n3))
                    );
                    uint8x16_t p0 = vandq_u8(pm, vdupq_n_u8(xq[e*4+0]));
                    a0l = vaddw_u8(a0l, vget_low_u8(s0)); a0h = vaddw_high_u8(a0h, s0);
                    a0l = vaddw_u8(a0l, vget_low_u8(p0)); a0h = vaddw_high_u8(a0h, p0);

                    uint8x16_t s1 = vaddq_u8(
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1+0), n0), vqtbl1q_u8(vld1q_u8(lb1+16), n1)),
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1+32), n2), vqtbl1q_u8(vld1q_u8(lb1+48), n3))
                    );
                    uint8x16_t p1 = vandq_u8(pm, vdupq_n_u8(xq[e*4+1]));
                    a1l = vaddw_u8(a1l, vget_low_u8(s1)); a1h = vaddw_high_u8(a1h, s1);
                    a1l = vaddw_u8(a1l, vget_low_u8(p1)); a1h = vaddw_high_u8(a1h, p1);

                    int8x16_t s2 = vaddq_s8(
                        vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2+0), n0), vqtbl1q_s8(vld1q_s8(lb2+16), n1)),
                        vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2+32), n2), vqtbl1q_s8(vld1q_s8(lb2+48), n3))
                    );
                    int8x16_t p2 = vandq_s8(vreinterpretq_s8_u8(pm), vdupq_n_s8(static_cast<int8_t>(xq[e*4+2])));
                    a2l = vaddw_s8(a2l, vget_low_s8(s2)); a2h = vaddw_high_s8(a2h, s2);
                    a2l = vaddw_s8(a2l, vget_low_s8(p2)); a2h = vaddw_high_s8(a2h, p2);
                };
                step(lut0, x7_0, q0_a0l, q0_a0h, q0_a1l, q0_a1h, q0_a2l, q0_a2h);
                step(lut1, x7_1, q1_a0l, q1_a0h, q1_a1l, q1_a1h, q1_a2l, q1_a2h);
            }
        }
        auto flush = [](int32_t* dst, uint16x8_t a0l, uint16x8_t a0h, uint16x8_t a1l, uint16x8_t a1h, int16x8_t a2l, int16x8_t a2h) {
            int32x4_t c0 = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(a2l), 12), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(a1l), 6))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a0l))));
            int32x4_t c1 = vaddq_s32(vaddq_s32(vshll_high_n_s16(a2l, 12), vreinterpretq_s32_u32(vshll_high_n_u16(a1l, 6))), vreinterpretq_s32_u32(vmovl_high_u16(a0l)));
            int32x4_t c2 = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(a2h), 12), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(a1h), 6))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a0h))));
            int32x4_t c3 = vaddq_s32(vaddq_s32(vshll_high_n_s16(a2h, 12), vreinterpretq_s32_u32(vshll_high_n_u16(a1h, 6))), vreinterpretq_s32_u32(vmovl_high_u16(a0h)));
            vst1q_s32(dst+0,  vaddq_s32(vld1q_s32(dst+0),  c0));
            vst1q_s32(dst+4,  vaddq_s32(vld1q_s32(dst+4),  c1));
            vst1q_s32(dst+8,  vaddq_s32(vld1q_s32(dst+8),  c2));
            vst1q_s32(dst+12, vaddq_s32(vld1q_s32(dst+12), c3));
        };
        flush(out_tot0, q0_a0l, q0_a0h, q0_a1l, q0_a1h, q0_a2l, q0_a2h);
        flush(out_tot1, q1_a0l, q1_a0h, q1_a1l, q1_a1h, q1_a2l, q1_a2h);
    }
}

static inline void neon_load_transpose_16x16_e8_rows(
    const uint8_t* __restrict__ codes_u8, int row_bytes, const int32_t* __restrict__ tok_idx, int cb, uint8x16_t out[16]
) {
    uint8x16_t r[16];
    for (int i = 0; i < 16; ++i) {
        r[i] = vld1q_u8(codes_u8 + static_cast<size_t>(tok_idx[i]) * row_bytes + cb);
    }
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
        out[j]     = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
        out[8 + j] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
    }
}

static FS_NOINLINE void e8_tile16_qgroup_int18_neon(
    const uint8_t* __restrict__ codes_u8, int row_bytes, const int32_t* __restrict__ tok_idx,
    int q_cnt, size_t q_dstride, size_t q_xstride,
    const uint8_t* __restrict__ lut_data, const uint8_t* __restrict__ x7_data,
    int32_t (* __restrict__ out_tot)[16]
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t v_one = vdupq_n_u8(1);
    std::memset(out_tot, 0, static_cast<size_t>(q_cnt) * 16 * sizeof(int32_t));

    // Pre-decode up to 32 E8 blocks (64 code bytes) ONCE for all q_cnt queries (up to 32 queries!).
    uint8x16_t n0_arr[32], n1_arr[32], n2_arr[32], n3_arr[32], pm_arr[32];

    auto flush = [](int32_t* dst, uint16x8_t a0l, uint16x8_t a0h, uint16x8_t a1l, uint16x8_t a1h, int16x8_t a2l, int16x8_t a2h) {
        int32x4_t c0 = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(a2l), 12), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(a1l), 6))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a0l))));
        int32x4_t c1 = vaddq_s32(vaddq_s32(vshll_high_n_s16(a2l, 12), vreinterpretq_s32_u32(vshll_high_n_u16(a1l, 6))), vreinterpretq_s32_u32(vmovl_high_u16(a0l)));
        int32x4_t c2 = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(a2h), 12), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(a1h), 6))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a0h))));
        int32x4_t c3 = vaddq_s32(vaddq_s32(vshll_high_n_s16(a2h, 12), vreinterpretq_s32_u32(vshll_high_n_u16(a1h, 6))), vreinterpretq_s32_u32(vmovl_high_u16(a0h)));
        vst1q_s32(dst +  0, vaddq_s32(vld1q_s32(dst +  0), c0));
        vst1q_s32(dst +  4, vaddq_s32(vld1q_s32(dst +  4), c1));
        vst1q_s32(dst +  8, vaddq_s32(vld1q_s32(dst +  8), c2));
        vst1q_s32(dst + 12, vaddq_s32(vld1q_s32(dst + 12), c3));
    };

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 64) {
        const int cb_end = fs_min(row_bytes, cb0 + 64);
        const int e_start = cb0 >> 1;
        int n_blk = 0;
        for (int cb = cb0; cb < cb_end; cb += 16) {
            uint8x16_t tr[16];
            neon_load_transpose_16x16_e8_rows(codes_u8, row_bytes, tok_idx, cb, tr);
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t blo = tr[2 * k + 0], bhi = tr[2 * k + 1];
                const uint8x16_t n0 = vandq_u8(blo, m0f), n1 = vshrq_n_u8(blo, 4);
                const uint8x16_t n2 = vandq_u8(bhi, m0f), n3 = vshrq_n_u8(bhi, 4);
                const uint8x16_t tp = veorq_u8(veorq_u8(n0, n1), n2);
                const uint8x16_t p7 = vandq_u8(veorq_u8(veorq_u8(tp, vshrq_n_u8(tp, 2)), n3), v_one);
                n0_arr[n_blk] = n0;
                n1_arr[n_blk] = n1;
                n2_arr[n_blk] = n2;
                n3_arr[n_blk] = n3;
                pm_arr[n_blk] = vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(p7)));
                ++n_blk;
            }
        }

        int lq = 0;
        for (; lq + 2 <= q_cnt; lq += 2) {
            const uint8_t* l0 = lut_data + static_cast<size_t>(lq + 0) * q_dstride + static_cast<size_t>(e_start) * 192;
            const uint8_t* x0 = x7_data  + static_cast<size_t>(lq + 0) * q_xstride + static_cast<size_t>(e_start) * 4;
            const uint8_t* l1 = lut_data + static_cast<size_t>(lq + 1) * q_dstride + static_cast<size_t>(e_start) * 192;
            const uint8_t* x1 = x7_data  + static_cast<size_t>(lq + 1) * q_xstride + static_cast<size_t>(e_start) * 4;
            uint16x8_t q0_a0l = vdupq_n_u16(0), q0_a0h = vdupq_n_u16(0), q0_a1l = vdupq_n_u16(0), q0_a1h = vdupq_n_u16(0);
            int16x8_t  q0_a2l = vdupq_n_s16(0), q0_a2h = vdupq_n_s16(0);
            uint16x8_t q1_a0l = vdupq_n_u16(0), q1_a0h = vdupq_n_u16(0), q1_a1l = vdupq_n_u16(0), q1_a1h = vdupq_n_u16(0);
            int16x8_t  q1_a2l = vdupq_n_s16(0), q1_a2h = vdupq_n_s16(0);

            for (int kk = 0; kk < n_blk; ++kk) {
                const uint8x16_t n0 = n0_arr[kk], n1 = n1_arr[kk], n2 = n2_arr[kk], n3 = n3_arr[kk], pm = pm_arr[kk];
                const size_t loff = static_cast<size_t>(kk) * 192;
                const size_t xoff = static_cast<size_t>(kk) * 4;
                auto step = [&](const uint8_t* lq_p, const uint8_t* xq_p,
                                uint16x8_t& a0l, uint16x8_t& a0h, uint16x8_t& a1l, uint16x8_t& a1h,
                                int16x8_t& a2l, int16x8_t& a2h) {
                    const uint8_t* lb0 = lq_p + loff;
                    const uint8_t* lb1 = lb0 + 64;
                    const int8_t*  lb2 = reinterpret_cast<const int8_t*>(lb0 + 128);
                    uint8x16_t s0 = vaddq_u8(
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0 +  0), n0), vqtbl1q_u8(vld1q_u8(lb0 + 16), n1)),
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0 + 32), n2), vqtbl1q_u8(vld1q_u8(lb0 + 48), n3))
                    );
                    uint8x16_t p0 = vandq_u8(pm, vdupq_n_u8(xq_p[xoff + 0]));
                    a0l = vaddw_u8(a0l, vget_low_u8(s0)); a0h = vaddw_high_u8(a0h, s0);
                    a0l = vaddw_u8(a0l, vget_low_u8(p0)); a0h = vaddw_high_u8(a0h, p0);

                    uint8x16_t s1 = vaddq_u8(
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1 +  0), n0), vqtbl1q_u8(vld1q_u8(lb1 + 16), n1)),
                        vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1 + 32), n2), vqtbl1q_u8(vld1q_u8(lb1 + 48), n3))
                    );
                    uint8x16_t p1 = vandq_u8(pm, vdupq_n_u8(xq_p[xoff + 1]));
                    a1l = vaddw_u8(a1l, vget_low_u8(s1)); a1h = vaddw_high_u8(a1h, s1);
                    a1l = vaddw_u8(a1l, vget_low_u8(p1)); a1h = vaddw_high_u8(a1h, p1);

                    int8x16_t s2 = vaddq_s8(
                        vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2 +  0), n0), vqtbl1q_s8(vld1q_s8(lb2 + 16), n1)),
                        vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2 + 32), n2), vqtbl1q_s8(vld1q_s8(lb2 + 48), n3))
                    );
                    int8x16_t p2 = vandq_s8(vreinterpretq_s8_u8(pm), vdupq_n_s8(static_cast<int8_t>(xq_p[xoff + 2])));
                    a2l = vaddw_s8(a2l, vget_low_s8(s2)); a2h = vaddw_high_s8(a2h, s2);
                    a2l = vaddw_s8(a2l, vget_low_s8(p2)); a2h = vaddw_high_s8(a2h, p2);
                };
                step(l0, x0, q0_a0l, q0_a0h, q0_a1l, q0_a1h, q0_a2l, q0_a2h);
                step(l1, x1, q1_a0l, q1_a0h, q1_a1l, q1_a1h, q1_a2l, q1_a2h);
            }
            flush(out_tot[lq + 0], q0_a0l, q0_a0h, q0_a1l, q0_a1h, q0_a2l, q0_a2h);
            flush(out_tot[lq + 1], q1_a0l, q1_a0h, q1_a1l, q1_a1h, q1_a2l, q1_a2h);
        }
        for (; lq < q_cnt; ++lq) {
            const uint8_t* l0 = lut_data + static_cast<size_t>(lq) * q_dstride + static_cast<size_t>(e_start) * 192;
            const uint8_t* x0 = x7_data  + static_cast<size_t>(lq) * q_xstride + static_cast<size_t>(e_start) * 4;
            uint16x8_t a0l = vdupq_n_u16(0), a0h = vdupq_n_u16(0), a1l = vdupq_n_u16(0), a1h = vdupq_n_u16(0);
            int16x8_t  a2l = vdupq_n_s16(0), a2h = vdupq_n_s16(0);
            for (int kk = 0; kk < n_blk; ++kk) {
                const uint8x16_t n0 = n0_arr[kk], n1 = n1_arr[kk], n2 = n2_arr[kk], n3 = n3_arr[kk], pm = pm_arr[kk];
                const uint8_t* lb0 = l0 + static_cast<size_t>(kk) * 192;
                const uint8_t* lb1 = lb0 + 64;
                const int8_t*  lb2 = reinterpret_cast<const int8_t*>(lb0 + 128);
                const size_t xoff = static_cast<size_t>(kk) * 4;

                uint8x16_t s0 = vaddq_u8(
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0 +  0), n0), vqtbl1q_u8(vld1q_u8(lb0 + 16), n1)),
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb0 + 32), n2), vqtbl1q_u8(vld1q_u8(lb0 + 48), n3))
                );
                uint8x16_t p0 = vandq_u8(pm, vdupq_n_u8(x0[xoff + 0]));
                a0l = vaddw_u8(a0l, vget_low_u8(s0)); a0h = vaddw_high_u8(a0h, s0);
                a0l = vaddw_u8(a0l, vget_low_u8(p0)); a0h = vaddw_high_u8(a0h, p0);

                uint8x16_t s1 = vaddq_u8(
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1 +  0), n0), vqtbl1q_u8(vld1q_u8(lb1 + 16), n1)),
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(lb1 + 32), n2), vqtbl1q_u8(vld1q_u8(lb1 + 48), n3))
                );
                uint8x16_t p1 = vandq_u8(pm, vdupq_n_u8(x0[xoff + 1]));
                a1l = vaddw_u8(a1l, vget_low_u8(s1)); a1h = vaddw_high_u8(a1h, s1);
                a1l = vaddw_u8(a1l, vget_low_u8(p1)); a1h = vaddw_high_u8(a1h, p1);

                int8x16_t s2 = vaddq_s8(
                    vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2 +  0), n0), vqtbl1q_s8(vld1q_s8(lb2 + 16), n1)),
                    vaddq_s8(vqtbl1q_s8(vld1q_s8(lb2 + 32), n2), vqtbl1q_s8(vld1q_s8(lb2 + 48), n3))
                );
                int8x16_t p2 = vandq_s8(vreinterpretq_s8_u8(pm), vdupq_n_s8(static_cast<int8_t>(x0[xoff + 2])));
                a2l = vaddw_s8(a2l, vget_low_s8(s2)); a2h = vaddw_high_s8(a2h, s2);
                a2l = vaddw_s8(a2l, vget_low_s8(p2)); a2h = vaddw_high_s8(a2h, p2);
            }
            flush(out_tot[lq], a0l, a0h, a1l, a1h, a2l, a2h);
        }
    }
}
#elif FS_X86_64 && FS_ENABLE_AVX2
static inline void x86_load_transpose_16x16_safe(
    const uint8_t* __restrict__ codes_u8, int row_bytes, int d0, int valid, int N, int cb, uint8_t tr[16 * 16]
) {
    if (valid >= 16) {
        x86_transpose_16x16_u8(codes_u8 + static_cast<size_t>(d0) * row_bytes + cb, static_cast<size_t>(row_bytes), tr, 16);
    } else {
        alignas(16) uint8_t tmp[16 * 16];
        for (int i = 0; i < 16; ++i) {
            const int idx = (i < valid) ? (d0 + i) : (N - 1);
            std::memcpy(tmp + i * 16, codes_u8 + static_cast<size_t>(idx) * row_bytes + cb, 16);
        }
        x86_transpose_16x16_u8(tmp, 16, tr, 16);
    }
}

static FS_NOINLINE void e8_tile32_1q_int18_avx2(
    const uint8_t* __restrict__ codes_u8, int row_bytes, int d0, int valid, int N,
    const uint8_t* __restrict__ lut0, const uint8_t* __restrict__ x7_0,
    int32_t* __restrict__ out_tot32
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i v_one = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    std::memset(out_tot32, 0, 32 * sizeof(int32_t));

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 128) {
        const int cb_end = fs_min(row_bytes, cb0 + 128);
        __m256i a0_lo = zero, a0_hi = zero;
        __m256i a1_lo = zero, a1_hi = zero;
        __m256i a2_lo = zero, a2_hi = zero;

        for (int cb = cb0; cb < cb_end; cb += 16) {
            alignas(16) uint8_t tr0[16 * 16], tr1[16 * 16];
            x86_load_transpose_16x16_safe(codes_u8, row_bytes, d0, valid, N, cb, tr0);
            const int rem16 = (valid > 16) ? (valid - 16) : 0;
            if (rem16 > 0) {
                x86_load_transpose_16x16_safe(codes_u8, row_bytes, d0 + 16, rem16, N, cb, tr1);
            } else {
                std::memcpy(tr1, tr0, sizeof(tr1));
            }
            const int e_base = cb >> 1;
            for (int k = 0; k < 8; ++k) {
                const int e = e_base + k;
                const __m256i blo = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tr0 + (2 * k) * 16))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr1 + (2 * k) * 16)), 1
                );
                const __m256i bhi = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tr0 + (2 * k + 1) * 16))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr1 + (2 * k + 1) * 16)), 1
                );
                const __m256i n0 = _mm256_and_si256(blo, m0f);
                const __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(blo, 4), m0f);
                const __m256i n2 = _mm256_and_si256(bhi, m0f);
                const __m256i n3 = _mm256_and_si256(_mm256_srli_epi16(bhi, 4), m0f);
                const __m256i tp = _mm256_xor_si256(_mm256_xor_si256(n0, n1), n2);
                const __m256i tp2 = _mm256_and_si256(_mm256_srli_epi16(tp, 2), v_one);
                const __m256i p7 = _mm256_and_si256(_mm256_xor_si256(_mm256_xor_si256(tp, tp2), n3), v_one);
                const __m256i pm = _mm256_sub_epi8(zero, p7);

                const uint8_t* lb0 = lut0 + static_cast<size_t>(e) * 192;
                const uint8_t* lb1 = lb0 + 64;
                const uint8_t* lb2 = lb0 + 128;

                auto bcast = [](const uint8_t* p) -> __m256i {
                    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
                };

                __m256i s0 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb0 +  0), n0), _mm256_shuffle_epi8(bcast(lb0 + 16), n1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb0 + 32), n2), _mm256_shuffle_epi8(bcast(lb0 + 48), n3))
                );
                __m256i p0 = _mm256_and_si256(pm, _mm256_set1_epi8(static_cast<char>(x7_0[e * 4 + 0])));
                a0_lo = _mm256_add_epi16(a0_lo, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s0)), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(p0))));
                a0_hi = _mm256_add_epi16(a0_hi, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s0, 1)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(p0, 1))));

                __m256i s1 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb1 +  0), n0), _mm256_shuffle_epi8(bcast(lb1 + 16), n1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb1 + 32), n2), _mm256_shuffle_epi8(bcast(lb1 + 48), n3))
                );
                __m256i p1 = _mm256_and_si256(pm, _mm256_set1_epi8(static_cast<char>(x7_0[e * 4 + 1])));
                a1_lo = _mm256_add_epi16(a1_lo, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s1)), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(p1))));
                a1_hi = _mm256_add_epi16(a1_hi, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s1, 1)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(p1, 1))));

                __m256i s2 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb2 +  0), n0), _mm256_shuffle_epi8(bcast(lb2 + 16), n1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb2 + 32), n2), _mm256_shuffle_epi8(bcast(lb2 + 48), n3))
                );
                __m256i p2 = _mm256_and_si256(pm, _mm256_set1_epi8(static_cast<char>(x7_0[e * 4 + 2])));
                a2_lo = _mm256_add_epi16(a2_lo, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(s2)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p2))));
                a2_hi = _mm256_add_epi16(a2_hi, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(s2, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p2, 1))));
            }
        }
        auto flush16 = [](int32_t* dst, __m256i v0, __m256i v1, __m256i v2) {
            __m256i c0 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v2)), 12),
                                 _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v1)), 6)),
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v0))
            );
            __m256i c1 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v2, 1)), 12),
                                 _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v1, 1)), 6)),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v0, 1))
            );
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0)), c0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 8)), c1));
        };
        flush16(out_tot32 +  0, a0_lo, a1_lo, a2_lo);
        flush16(out_tot32 + 16, a0_hi, a1_hi, a2_hi);
    }
}

static inline void x86_load_transpose_16x16_rows(
    const uint8_t* __restrict__ codes_u8, int row_bytes, const int32_t* __restrict__ tok_idx, bool contig, int cb, uint8_t tr[16 * 16]
) {
    if (contig) {
        x86_transpose_16x16_u8(codes_u8 + static_cast<size_t>(tok_idx[0]) * row_bytes + cb, static_cast<size_t>(row_bytes), tr, 16);
    } else {
        alignas(16) uint8_t tmp[16 * 16];
        for (int i = 0; i < 16; ++i) {
            std::memcpy(tmp + i * 16, codes_u8 + static_cast<size_t>(tok_idx[i]) * row_bytes + cb, 16);
        }
        x86_transpose_16x16_u8(tmp, 16, tr, 16);
    }
}

static FS_NOINLINE void e8_tile32_qgroup_int18_avx2(
    const uint8_t* __restrict__ codes_u8, int row_bytes, const int32_t* __restrict__ tok_idx,
    int q_cnt, size_t q_dstride, size_t q_xstride,
    const uint8_t* __restrict__ lut_data, const uint8_t* __restrict__ x7_data,
    int32_t (* __restrict__ out_tot)[32]
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i v_one = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    std::memset(out_tot, 0, static_cast<size_t>(q_cnt) * 32 * sizeof(int32_t));

    bool contig0 = true, contig1 = true;
    for (int i = 1; i < 16; ++i) {
        if (tok_idx[i] != tok_idx[0] + i) { contig0 = false; break; }
    }
    for (int i = 1; i < 16; ++i) {
        if (tok_idx[16 + i] != tok_idx[16] + i) { contig1 = false; break; }
    }

    __m256i n0_arr[32], n1_arr[32], n2_arr[32], n3_arr[32], pm_arr[32];

    auto bcast = [](const uint8_t* p) -> __m256i {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    };
    auto flush16 = [](int32_t* dst, __m256i v0, __m256i v1, __m256i v2) {
        __m256i c0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v2)), 12),
                             _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v1)), 6)),
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v0))
        );
        __m256i c1 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v2, 1)), 12),
                             _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v1, 1)), 6)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v0, 1))
        );
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0)), c0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 8)), c1));
    };

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 64) {
        const int cb_end = fs_min(row_bytes, cb0 + 64);
        const int e_start = cb0 >> 1;
        int n_blk = 0;
        for (int cb = cb0; cb < cb_end; cb += 16) {
            alignas(16) uint8_t tr0[16 * 16], tr1[16 * 16];
            x86_load_transpose_16x16_rows(codes_u8, row_bytes, tok_idx + 0, contig0, cb, tr0);
            x86_load_transpose_16x16_rows(codes_u8, row_bytes, tok_idx + 16, contig1, cb, tr1);
            for (int k = 0; k < 8; ++k) {
                const __m256i blo = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tr0 + (2 * k) * 16))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr1 + (2 * k) * 16)), 1
                );
                const __m256i bhi = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tr0 + (2 * k + 1) * 16))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr1 + (2 * k + 1) * 16)), 1
                );
                const __m256i n0 = _mm256_and_si256(blo, m0f);
                const __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(blo, 4), m0f);
                const __m256i n2 = _mm256_and_si256(bhi, m0f);
                const __m256i n3 = _mm256_and_si256(_mm256_srli_epi16(bhi, 4), m0f);
                const __m256i tp = _mm256_xor_si256(_mm256_xor_si256(n0, n1), n2);
                const __m256i tp2 = _mm256_and_si256(_mm256_srli_epi16(tp, 2), v_one);
                const __m256i p7 = _mm256_and_si256(_mm256_xor_si256(_mm256_xor_si256(tp, tp2), n3), v_one);
                n0_arr[n_blk] = n0;
                n1_arr[n_blk] = n1;
                n2_arr[n_blk] = n2;
                n3_arr[n_blk] = n3;
                pm_arr[n_blk] = _mm256_sub_epi8(zero, p7);
                ++n_blk;
            }
        }

        for (int lq = 0; lq < q_cnt; ++lq) {
            const uint8_t* l0 = lut_data + static_cast<size_t>(lq) * q_dstride + static_cast<size_t>(e_start) * 192;
            const uint8_t* x0 = x7_data  + static_cast<size_t>(lq) * q_xstride + static_cast<size_t>(e_start) * 4;
            __m256i a0_lo = zero, a0_hi = zero, a1_lo = zero, a1_hi = zero, a2_lo = zero, a2_hi = zero;
            for (int kk = 0; kk < n_blk; ++kk) {
                const __m256i n0 = n0_arr[kk], n1 = n1_arr[kk], n2 = n2_arr[kk], n3 = n3_arr[kk], pm = pm_arr[kk];
                const uint8_t* lb0 = l0 + static_cast<size_t>(kk) * 192;
                const uint8_t* lb1 = lb0 + 64;
                const uint8_t* lb2 = lb0 + 128;
                const size_t xoff = static_cast<size_t>(kk) * 4;

                __m256i s0 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb0 +  0), n0), _mm256_shuffle_epi8(bcast(lb0 + 16), n1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb0 + 32), n2), _mm256_shuffle_epi8(bcast(lb0 + 48), n3))
                );
                __m256i p0 = _mm256_and_si256(pm, _mm256_set1_epi8(static_cast<char>(x0[xoff + 0])));
                a0_lo = _mm256_add_epi16(a0_lo, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s0)), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(p0))));
                a0_hi = _mm256_add_epi16(a0_hi, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s0, 1)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(p0, 1))));

                __m256i s1 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb1 +  0), n0), _mm256_shuffle_epi8(bcast(lb1 + 16), n1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb1 + 32), n2), _mm256_shuffle_epi8(bcast(lb1 + 48), n3))
                );
                __m256i p1 = _mm256_and_si256(pm, _mm256_set1_epi8(static_cast<char>(x0[xoff + 1])));
                a1_lo = _mm256_add_epi16(a1_lo, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s1)), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(p1))));
                a1_hi = _mm256_add_epi16(a1_hi, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s1, 1)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(p1, 1))));

                __m256i s2 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb2 +  0), n0), _mm256_shuffle_epi8(bcast(lb2 + 16), n1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lb2 + 32), n2), _mm256_shuffle_epi8(bcast(lb2 + 48), n3))
                );
                __m256i p2 = _mm256_and_si256(pm, _mm256_set1_epi8(static_cast<char>(x0[xoff + 2])));
                a2_lo = _mm256_add_epi16(a2_lo, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(s2)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p2))));
                a2_hi = _mm256_add_epi16(a2_hi, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(s2, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p2, 1))));
            }
            flush16(out_tot[lq] +  0, a0_lo, a1_lo, a2_lo);
            flush16(out_tot[lq] + 16, a0_hi, a1_hi, a2_hi);
        }
    }
}
#elif FS_X86_64 && FS_ENABLE_SSE42
static FS_NOINLINE void e8_tile16_1q_int18_sse42(
    const uint8_t* __restrict__ codes_u8, int row_bytes, int d0, int valid, int N,
    const uint8_t* __restrict__ lut0, const uint8_t* __restrict__ x7_0,
    int32_t* __restrict__ out_tot16
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v_one = _mm_set1_epi8(1);
    const __m128i zero = _mm_setzero_si128();
    std::memset(out_tot16, 0, 16 * sizeof(int32_t));

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 128) {
        const int cb_end = fs_min(row_bytes, cb0 + 128);
        __m128i a0_lo = zero, a0_hi = zero;
        __m128i a1_lo = zero, a1_hi = zero;
        __m128i a2_lo = zero, a2_hi = zero;

        for (int cb = cb0; cb < cb_end; cb += 16) {
            alignas(16) uint8_t tr[16 * 16];
            if (valid >= 16) {
                x86_transpose_16x16_u8(codes_u8 + static_cast<size_t>(d0) * row_bytes + cb, static_cast<size_t>(row_bytes), tr, 16);
            } else {
                alignas(16) uint8_t tmp[16 * 16];
                for (int i = 0; i < 16; ++i) {
                    const int idx = (i < valid) ? (d0 + i) : (N - 1);
                    std::memcpy(tmp + i * 16, codes_u8 + static_cast<size_t>(idx) * row_bytes + cb, 16);
                }
                x86_transpose_16x16_u8(tmp, 16, tr, 16);
            }
            const int e_base = cb >> 1;
            for (int k = 0; k < 8; ++k) {
                const int e = e_base + k;
                const __m128i blo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr + (2 * k) * 16));
                const __m128i bhi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr + (2 * k + 1) * 16));
                const __m128i n0 = _mm_and_si128(blo, m0f);
                const __m128i n1 = _mm_and_si128(_mm_srli_epi16(blo, 4), m0f);
                const __m128i n2 = _mm_and_si128(bhi, m0f);
                const __m128i n3 = _mm_and_si128(_mm_srli_epi16(bhi, 4), m0f);
                const __m128i tp = _mm_xor_si128(_mm_xor_si128(n0, n1), n2);
                const __m128i tp2 = _mm_and_si128(_mm_srli_epi16(tp, 2), v_one);
                const __m128i p7 = _mm_and_si128(_mm_xor_si128(_mm_xor_si128(tp, tp2), n3), v_one);
                const __m128i pm = _mm_sub_epi8(zero, p7);

                const uint8_t* lb0 = lut0 + static_cast<size_t>(e) * 192;
                const uint8_t* lb1 = lb0 + 64;
                const uint8_t* lb2 = lb0 + 128;

                __m128i s0 = _mm_add_epi8(
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0+0)), n0),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0+16)), n1)),
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0+32)), n2),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0+48)), n3))
                );
                __m128i p0 = _mm_and_si128(pm, _mm_set1_epi8(static_cast<char>(x7_0[e * 4 + 0])));
                a0_lo = _mm_add_epi16(a0_lo, _mm_add_epi16(_mm_cvtepu8_epi16(s0), _mm_cvtepu8_epi16(p0)));
                a0_hi = _mm_add_epi16(a0_hi, _mm_add_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(s0, 8)), _mm_cvtepu8_epi16(_mm_srli_si128(p0, 8))));

                __m128i s1 = _mm_add_epi8(
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1+0)), n0),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1+16)), n1)),
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1+32)), n2),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1+48)), n3))
                );
                __m128i p1 = _mm_and_si128(pm, _mm_set1_epi8(static_cast<char>(x7_0[e * 4 + 1])));
                a1_lo = _mm_add_epi16(a1_lo, _mm_add_epi16(_mm_cvtepu8_epi16(s1), _mm_cvtepu8_epi16(p1)));
                a1_hi = _mm_add_epi16(a1_hi, _mm_add_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(s1, 8)), _mm_cvtepu8_epi16(_mm_srli_si128(p1, 8))));

                __m128i s2 = _mm_add_epi8(
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2+0)), n0),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2+16)), n1)),
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2+32)), n2),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2+48)), n3))
                );
                __m128i p2 = _mm_and_si128(pm, _mm_set1_epi8(static_cast<char>(x7_0[e * 4 + 2])));
                a2_lo = _mm_add_epi16(a2_lo, _mm_add_epi16(_mm_cvtepi8_epi16(s2), _mm_cvtepi8_epi16(p2)));
                a2_hi = _mm_add_epi16(a2_hi, _mm_add_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(s2, 8)), _mm_cvtepi8_epi16(_mm_srli_si128(p2, 8))));
            }
        }
        auto flush8 = [](int32_t* dst, __m128i v0, __m128i v1, __m128i v2) {
            __m128i c0 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(v2), 12), _mm_slli_epi32(_mm_cvtepu16_epi32(v1), 6)), _mm_cvtepu16_epi32(v0));
            __m128i c1 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(v2, 8)), 12), _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(v1, 8)), 6)), _mm_cvtepu16_epi32(_mm_srli_si128(v0, 8)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0)), c0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 4)), c1));
        };
        flush8(out_tot16 + 0, a0_lo, a1_lo, a2_lo);
        flush8(out_tot16 + 8, a0_hi, a1_hi, a2_hi);
    }
}

static FS_NOINLINE void e8_tile16_qgroup_int18_sse42(
    const uint8_t* __restrict__ codes_u8, int row_bytes, const int32_t* __restrict__ tok_idx,
    int q_cnt, size_t q_dstride, size_t q_xstride,
    const uint8_t* __restrict__ lut_data, const uint8_t* __restrict__ x7_data,
    int32_t (* __restrict__ out_tot)[16]
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v_one = _mm_set1_epi8(1);
    const __m128i zero = _mm_setzero_si128();
    std::memset(out_tot, 0, static_cast<size_t>(q_cnt) * 16 * sizeof(int32_t));

    bool contig = true;
    for (int i = 1; i < 16; ++i) {
        if (tok_idx[i] != tok_idx[0] + i) { contig = false; break; }
    }

    __m128i n0_arr[32], n1_arr[32], n2_arr[32], n3_arr[32], pm_arr[32];
    auto flush8 = [](int32_t* dst, __m128i v0, __m128i v1, __m128i v2) {
        __m128i c0 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(v2), 12), _mm_slli_epi32(_mm_cvtepu16_epi32(v1), 6)), _mm_cvtepu16_epi32(v0));
        __m128i c1 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(v2, 8)), 12), _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(v1, 8)), 6)), _mm_cvtepu16_epi32(_mm_srli_si128(v0, 8)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0)), c0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 4)), c1));
    };

    for (int cb0 = 0; cb0 < row_bytes; cb0 += 64) {
        const int cb_end = fs_min(row_bytes, cb0 + 64);
        const int e_start = cb0 >> 1;
        int n_blk = 0;
        for (int cb = cb0; cb < cb_end; cb += 16) {
            alignas(16) uint8_t tr[16 * 16];
            if (contig) {
                x86_transpose_16x16_u8(codes_u8 + static_cast<size_t>(tok_idx[0]) * row_bytes + cb, static_cast<size_t>(row_bytes), tr, 16);
            } else {
                alignas(16) uint8_t tmp[16 * 16];
                for (int i = 0; i < 16; ++i) {
                    std::memcpy(tmp + i * 16, codes_u8 + static_cast<size_t>(tok_idx[i]) * row_bytes + cb, 16);
                }
                x86_transpose_16x16_u8(tmp, 16, tr, 16);
            }
            for (int k = 0; k < 8; ++k) {
                const __m128i blo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr + (2 * k) * 16));
                const __m128i bhi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tr + (2 * k + 1) * 16));
                const __m128i n0 = _mm_and_si128(blo, m0f);
                const __m128i n1 = _mm_and_si128(_mm_srli_epi16(blo, 4), m0f);
                const __m128i n2 = _mm_and_si128(bhi, m0f);
                const __m128i n3 = _mm_and_si128(_mm_srli_epi16(bhi, 4), m0f);
                const __m128i tp = _mm_xor_si128(_mm_xor_si128(n0, n1), n2);
                const __m128i tp2 = _mm_and_si128(_mm_srli_epi16(tp, 2), v_one);
                const __m128i p7 = _mm_and_si128(_mm_xor_si128(_mm_xor_si128(tp, tp2), n3), v_one);
                n0_arr[n_blk] = n0;
                n1_arr[n_blk] = n1;
                n2_arr[n_blk] = n2;
                n3_arr[n_blk] = n3;
                pm_arr[n_blk] = _mm_sub_epi8(zero, p7);
                ++n_blk;
            }
        }

        for (int lq = 0; lq < q_cnt; ++lq) {
            const uint8_t* l0 = lut_data + static_cast<size_t>(lq) * q_dstride + static_cast<size_t>(e_start) * 192;
            const uint8_t* x0 = x7_data  + static_cast<size_t>(lq) * q_xstride + static_cast<size_t>(e_start) * 4;
            __m128i a0_lo = zero, a0_hi = zero, a1_lo = zero, a1_hi = zero, a2_lo = zero, a2_hi = zero;
            for (int kk = 0; kk < n_blk; ++kk) {
                const __m128i n0 = n0_arr[kk], n1 = n1_arr[kk], n2 = n2_arr[kk], n3 = n3_arr[kk], pm = pm_arr[kk];
                const uint8_t* lb0 = l0 + static_cast<size_t>(kk) * 192;
                const uint8_t* lb1 = lb0 + 64;
                const uint8_t* lb2 = lb0 + 128;
                const size_t xoff = static_cast<size_t>(kk) * 4;

                __m128i s0 = _mm_add_epi8(
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0 +  0)), n0),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0 + 16)), n1)),
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0 + 32)), n2),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb0 + 48)), n3))
                );
                __m128i p0 = _mm_and_si128(pm, _mm_set1_epi8(static_cast<char>(x0[xoff + 0])));
                a0_lo = _mm_add_epi16(a0_lo, _mm_add_epi16(_mm_cvtepu8_epi16(s0), _mm_cvtepu8_epi16(p0)));
                a0_hi = _mm_add_epi16(a0_hi, _mm_add_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(s0, 8)), _mm_cvtepu8_epi16(_mm_srli_si128(p0, 8))));

                __m128i s1 = _mm_add_epi8(
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1 +  0)), n0),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1 + 16)), n1)),
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1 + 32)), n2),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb1 + 48)), n3))
                );
                __m128i p1 = _mm_and_si128(pm, _mm_set1_epi8(static_cast<char>(x0[xoff + 1])));
                a1_lo = _mm_add_epi16(a1_lo, _mm_add_epi16(_mm_cvtepu8_epi16(s1), _mm_cvtepu8_epi16(p1)));
                a1_hi = _mm_add_epi16(a1_hi, _mm_add_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(s1, 8)), _mm_cvtepu8_epi16(_mm_srli_si128(p1, 8))));

                __m128i s2 = _mm_add_epi8(
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2 +  0)), n0),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2 + 16)), n1)),
                    _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2 + 32)), n2),
                                 _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lb2 + 48)), n3))
                );
                __m128i p2 = _mm_and_si128(pm, _mm_set1_epi8(static_cast<char>(x0[xoff + 2])));
                a2_lo = _mm_add_epi16(a2_lo, _mm_add_epi16(_mm_cvtepi8_epi16(s2), _mm_cvtepi8_epi16(p2)));
                a2_hi = _mm_add_epi16(a2_hi, _mm_add_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(s2, 8)), _mm_cvtepi8_epi16(_mm_srli_si128(p2, 8))));
            }
            flush8(out_tot[lq] + 0, a0_lo, a1_lo, a2_lo);
            flush8(out_tot[lq] + 8, a0_hi, a1_hi, a2_hi);
        }
    }
}
#else
static void e8_tile16_qgroup_int18_scalar(
    const uint8_t* __restrict__ codes_u8, int row_bytes, const int32_t* __restrict__ tok_idx, int fill,
    int q_cnt, size_t q_dstride, size_t q_xstride,
    const uint8_t* __restrict__ lut_data, const uint8_t* __restrict__ x7_data,
    int32_t (* __restrict__ out_tot)[16]
) {
    const int n_e8 = row_bytes >> 1;
    for (int j = 0; j < fill; ++j) {
        const uint8_t* row_u8 = codes_u8 + static_cast<size_t>(tok_idx[j]) * row_bytes;
        for (int lq = 0; lq < q_cnt; ++lq) {
            const uint8_t* lut_q = lut_data + static_cast<size_t>(lq) * q_dstride;
            const uint8_t* x7_q  = x7_data  + static_cast<size_t>(lq) * q_xstride;
            int32_t s0 = 0, s1 = 0, s2 = 0;
            for (int e = 0; e < n_e8; ++e) {
                const uint8_t blo = row_u8[e * 2 + 0];
                const uint8_t bhi = row_u8[e * 2 + 1];
                const uint32_t n0 = blo & 0x0Fu, n1 = blo >> 4;
                const uint32_t n2 = bhi & 0x0Fu, n3 = bhi >> 4;
                const uint32_t tp = n0 ^ n1 ^ n2;
                const uint32_t p7 = (tp ^ (tp >> 2) ^ n3) & 1u;
                const uint8_t* eb0 = lut_q + static_cast<size_t>(e) * 192;
                const uint8_t* eb1 = eb0 + 64;
                const int8_t*  eb2 = reinterpret_cast<const int8_t*>(eb0 + 128);
                s0 += static_cast<int32_t>(eb0[0 + n0]) + static_cast<int32_t>(eb0[16 + n1])
                    + static_cast<int32_t>(eb0[32 + n2]) + static_cast<int32_t>(eb0[48 + n3]);
                s1 += static_cast<int32_t>(eb1[0 + n0]) + static_cast<int32_t>(eb1[16 + n1])
                    + static_cast<int32_t>(eb1[32 + n2]) + static_cast<int32_t>(eb1[48 + n3]);
                s2 += static_cast<int32_t>(eb2[0 + n0]) + static_cast<int32_t>(eb2[16 + n1])
                    + static_cast<int32_t>(eb2[32 + n2]) + static_cast<int32_t>(eb2[48 + n3]);
                if (p7 != 0u) {
                    s0 += static_cast<int32_t>(x7_q[e * 4 + 0]);
                    s1 += static_cast<int32_t>(x7_q[e * 4 + 1]);
                    s2 += static_cast<int32_t>(static_cast<int8_t>(x7_q[e * 4 + 2]));
                }
            }
            out_tot[lq][j] = (s2 * 4096) + (s1 * 64) + s0;
        }
    }
}
#endif

static void e8_2b_scores_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    int Q, int N, int D, int symmetric, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0 || (D % 64) != 0) return;
    if (allow_bitset != nullptr && bitset_words <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            float* oq = out_scores + static_cast<size_t>(qi) * N;
            for (int i = 0; i < N; ++i) oq[i] = -1e30f;
        }
        return;
    }
    const int n_e8 = D / 8;
    const int row_bytes = D / 4;
    const size_t q_dstride = static_cast<size_t>(n_e8) * 192;
    const size_t q_xstride = static_cast<size_t>(n_e8) * 4;
    const uint8_t* codes_u8 = reinterpret_cast<const uint8_t*>(codes_u32);
    const int workers = detect_worker_threads(max_threads);

#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    const int n_tiles = (N + TILE - 1) / TILE;
    // Cap LUT working set strictly below 1 MiB for any Q!
    constexpr int Q_CHUNK = 32;
    E8Lut18 lut;

    for (int q_base = 0; q_base < Q; q_base += Q_CHUNK) {
        const int q_cnt = fs_min(Q_CHUNK, Q - q_base);
        build_e8_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, symmetric != 0, lut);
        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_e8);
        const int n_tasks = (workers <= 1 || work < (1ULL << 18)) ? 1 : fs_min(workers, fs_max(1, n_tiles / 8));

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int t0 = static_cast<int>((static_cast<int64_t>(tid) * n_tiles) / n_tasks);
            const int t1 = static_cast<int>((static_cast<int64_t>(tid + 1) * n_tiles) / n_tasks);
            constexpr int SLAB = 64;
            for (int ts = t0; ts < t1; ts += SLAB) {
                const int te = fs_min(t1, ts + SLAB);
#if FS_ARM64 && FS_ENABLE_DOTPROD
                int lq = 0;
                for (; lq + 2 <= q_cnt; lq += 2) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const uint8_t* l1 = lut.data.data() + static_cast<size_t>(lq + 1) * q_dstride;
                    const uint8_t* x1 = lut.x7.data()   + static_cast<size_t>(lq + 1) * q_xstride;
                    const float ls0 = lut.scale[lq], ls1 = lut.scale[lq + 1];
                    const float qc0 = q_const[q_base + lq], qc1 = q_const[q_base + lq + 1];
                    float* o0 = out_scores + static_cast<size_t>(q_base + lq) * N;
                    float* o1 = out_scores + static_cast<size_t>(q_base + lq + 1) * N;
                    alignas(16) int32_t tot0[16], tot1[16];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int j = 0; j < valid; ++j) { o0[d0 + j] = -1e30f; o1[d0 + j] = -1e30f; }
                            continue;
                        }
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            for (int j = 0; j < valid; ++j) {
                                if ((mask & (1u << j)) == 0u) { o0[d0 + j] = -1e30f; o1[d0 + j] = -1e30f; }
                                else {
                                    const uint8_t* rptr = codes_u8 + static_cast<size_t>(d0 + j) * row_bytes;
                                    const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                    const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                    o0[d0 + j] = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                                    o1[d0 + j] = e8_doc1_int18_scalar(rptr, n_e8, l1, x1, ls1, qc1, sc, bi);
                                }
                            }
                            continue;
                        }
                        e8_tile16_2q_int18_neon(codes_u8, row_bytes, d0, valid, N, l0, x0, l1, x1, tot0, tot1);
                        for (int j = 0; j < valid; ++j) {
                            if ((mask & (1u << j)) == 0u) { o0[d0 + j] = -1e30f; o1[d0 + j] = -1e30f; }
                            else {
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                o0[d0 + j] = e8_finalize_score(tot0[j], ls0, qc0, sc, bi);
                                o1[d0 + j] = e8_finalize_score(tot1[j], ls1, qc1, sc, bi);
                            }
                        }
                    }
                }
                for (; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    float* o0 = out_scores + static_cast<size_t>(q_base + lq) * N;
                    alignas(16) int32_t tot0[16];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int j = 0; j < valid; ++j) o0[d0 + j] = -1e30f;
                            continue;
                        }
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            for (int j = 0; j < valid; ++j) {
                                if ((mask & (1u << j)) == 0u) o0[d0 + j] = -1e30f;
                                else {
                                    const uint8_t* rptr = codes_u8 + static_cast<size_t>(d0 + j) * row_bytes;
                                    const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                    const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                    o0[d0 + j] = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                                }
                            }
                            continue;
                        }
                        e8_tile16_1q_int18_neon(codes_u8, row_bytes, d0, valid, N, l0, x0, tot0);
                        for (int j = 0; j < valid; ++j) {
                            if ((mask & (1u << j)) == 0u) o0[d0 + j] = -1e30f;
                            else {
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                o0[d0 + j] = e8_finalize_score(tot0[j], ls0, qc0, sc, bi);
                            }
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_AVX2
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    float* o0 = out_scores + static_cast<size_t>(q_base + lq) * N;
                    alignas(32) int32_t tot32[32];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 32, valid = fs_min(32, N - d0);
                        const uint32_t mask = bitset_tile32_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int j = 0; j < valid; ++j) o0[d0 + j] = -1e30f;
                            continue;
                        }
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            for (int j = 0; j < valid; ++j) {
                                if ((mask & (1u << j)) == 0u) o0[d0 + j] = -1e30f;
                                else {
                                    const uint8_t* rptr = codes_u8 + static_cast<size_t>(d0 + j) * row_bytes;
                                    const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                    const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                    o0[d0 + j] = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                                }
                            }
                            continue;
                        }
                        e8_tile32_1q_int18_avx2(codes_u8, row_bytes, d0, valid, N, l0, x0, tot32);
                        for (int j = 0; j < valid; ++j) {
                            if ((mask & (1u << j)) == 0u) o0[d0 + j] = -1e30f;
                            else {
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                o0[d0 + j] = e8_finalize_score(tot32[j], ls0, qc0, sc, bi);
                            }
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_SSE42
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    float* o0 = out_scores + static_cast<size_t>(q_base + lq) * N;
                    alignas(16) int32_t tot16[16];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int j = 0; j < valid; ++j) o0[d0 + j] = -1e30f;
                            continue;
                        }
                        e8_tile16_1q_int18_sse42(codes_u8, row_bytes, d0, valid, N, l0, x0, tot16);
                        for (int j = 0; j < valid; ++j) {
                            if ((mask & (1u << j)) == 0u) o0[d0 + j] = -1e30f;
                            else {
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                o0[d0 + j] = e8_finalize_score(tot16[j], ls0, qc0, sc, bi);
                            }
                        }
                    }
                }
#else
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    float* o0 = out_scores + static_cast<size_t>(q_base + lq) * N;
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int j = 0; j < valid; ++j) o0[d0 + j] = -1e30f;
                            continue;
                        }
                        for (int j = 0; j < valid; ++j) {
                            if ((mask & (1u << j)) == 0u) o0[d0 + j] = -1e30f;
                            else {
                                const uint8_t* rptr = codes_u8 + static_cast<size_t>(d0 + j) * row_bytes;
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                                o0[d0 + j] = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                            }
                        }
                    }
                }
#endif
            }
        });
    }
}

static void e8_2b_topk_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    int Q, int N, int D, int symmetric, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
    };
    if (N <= 0 || D <= 0 || (D % 64) != 0 || (allow_bitset != nullptr && bitset_words <= 0)) {
        fill_empty();
        return;
    }

    const int eff_k = fs_min(top_k, N);
    const int n_e8 = D / 8;
    const int row_bytes = D / 4;
    const size_t q_dstride = static_cast<size_t>(n_e8) * 192;
    const size_t q_xstride = static_cast<size_t>(n_e8) * 4;
    const uint8_t* codes_u8 = reinterpret_cast<const uint8_t*>(codes_u32);
    const int workers = detect_worker_threads(max_threads);

#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    const int n_tiles = (N + TILE - 1) / TILE;

    FsVec<int32_t> active_tiles;
    FsVec<uint32_t> active_masks;
    int scan_tiles = n_tiles;
    if (allow_bitset != nullptr) {
        active_tiles.reserve(static_cast<size_t>(n_tiles));
        active_masks.reserve(static_cast<size_t>(n_tiles));
        for (int t = 0; t < n_tiles; ++t) {
            const int d0 = t * TILE;
            const int valid = fs_min(TILE, N - d0);
            const uint32_t mask = (TILE == 32)
                ? bitset_tile32_mask(allow_bitset, bitset_words, d0, valid)
                : bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
            if (mask == 0u) continue;
            active_tiles.push_back(t);
            active_masks.push_back(mask);
        }
        scan_tiles = static_cast<int>(active_tiles.size());
        if (scan_tiles == 0) { fill_empty(); return; }
    }

    constexpr int Q_CHUNK = 32;
    E8Lut18 lut;
    for (int q_base = 0; q_base < Q; q_base += Q_CHUNK) {
        const int q_cnt = fs_min(Q_CHUNK, Q - q_base);
        build_e8_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, symmetric != 0, lut);
        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(scan_tiles) * static_cast<uint64_t>(TILE) * static_cast<uint64_t>(n_e8);
        const int n_tasks = (workers <= 1 || work < (1ULL << 18)) ? 1 : fs_min(workers, fs_max(1, scan_tiles / 8));

        FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * static_cast<size_t>(q_cnt) * static_cast<size_t>(eff_k));
        FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * static_cast<size_t>(q_cnt), 0);

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int s0 = static_cast<int>((static_cast<int64_t>(tid) * scan_tiles) / n_tasks);
            const int s1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_tiles) / n_tasks);
            ScoreId* tbuf = flat_heaps.data() + (static_cast<size_t>(tid) * static_cast<size_t>(q_cnt)) * static_cast<size_t>(eff_k);
            int* tsz = heap_sizes.data() + static_cast<size_t>(tid) * static_cast<size_t>(q_cnt);
            FsVec<FlatTopK> heaps(static_cast<size_t>(q_cnt));
            for (int lq = 0; lq < q_cnt; ++lq) heaps[lq].init(tbuf + static_cast<size_t>(lq) * eff_k, eff_k);
            if (s0 >= s1) return;

            constexpr int SLAB = 64;
            for (int ss = s0; ss < s1; ss += SLAB) {
                const int se = fs_min(s1, ss + SLAB);
#if FS_ARM64 && FS_ENABLE_DOTPROD
                int lq = 0;
                for (; lq + 2 <= q_cnt; lq += 2) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const uint8_t* l1 = lut.data.data() + static_cast<size_t>(lq + 1) * q_dstride;
                    const uint8_t* x1 = lut.x7.data()   + static_cast<size_t>(lq + 1) * q_xstride;
                    const float ls0 = lut.scale[lq], ls1 = lut.scale[lq + 1];
                    const float qc0 = q_const[q_base + lq], qc1 = q_const[q_base + lq + 1];
                    FlatTopK& h0 = heaps[lq];
                    FlatTopK& h1 = heaps[lq + 1];
                    alignas(16) int32_t tot0[16], tot1[16];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            uint32_t m = mask;
                            while (m != 0u) {
                                const int j = ctz64(static_cast<uint64_t>(m));
                                m &= (m - 1u);
                                const int id = d0 + j;
                                const uint8_t* rptr = codes_u8 + static_cast<size_t>(id) * row_bytes;
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                                const float v0 = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                                const float v1 = e8_doc1_int18_scalar(rptr, n_e8, l1, x1, ls1, qc1, sc, bi);
                                if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                                if (!std::isnan(v1) && (h1.size < h1.cap || v1 > h1.thresh)) h1.push(v1, id);
                            }
                            continue;
                        }
                        e8_tile16_2q_int18_neon(codes_u8, row_bytes, d0, valid, N, l0, x0, l1, x1, tot0, tot1);
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            const float v0 = e8_finalize_score(tot0[j], ls0, qc0, sc, bi);
                            const float v1 = e8_finalize_score(tot1[j], ls1, qc1, sc, bi);
                            if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                            if (!std::isnan(v1) && (h1.size < h1.cap || v1 > h1.thresh)) h1.push(v1, id);
                        }
                    }
                }
                for (; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    FlatTopK& h0 = heaps[lq];
                    alignas(16) int32_t tot0[16];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            uint32_t m = mask;
                            while (m != 0u) {
                                const int j = ctz64(static_cast<uint64_t>(m));
                                m &= (m - 1u);
                                const int id = d0 + j;
                                const uint8_t* rptr = codes_u8 + static_cast<size_t>(id) * row_bytes;
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                                const float v0 = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                                if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                            }
                            continue;
                        }
                        e8_tile16_1q_int18_neon(codes_u8, row_bytes, d0, valid, N, l0, x0, tot0);
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            const float v0 = e8_finalize_score(tot0[j], ls0, qc0, sc, bi);
                            if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_AVX2
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    FlatTopK& h0 = heaps[lq];
                    alignas(32) int32_t tot32[32];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 32, valid = fs_min(32, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 32) ? 0xFFFFFFFFu : ((1u << valid) - 1u));
                        e8_tile32_1q_int18_avx2(codes_u8, row_bytes, d0, valid, N, l0, x0, tot32);
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            const float v0 = e8_finalize_score(tot32[j], ls0, qc0, sc, bi);
                            if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_SSE42
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    FlatTopK& h0 = heaps[lq];
                    alignas(16) int32_t tot16[16];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        e8_tile16_1q_int18_sse42(codes_u8, row_bytes, d0, valid, N, l0, x0, tot16);
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            const float v0 = e8_finalize_score(tot16[j], ls0, qc0, sc, bi);
                            if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                        }
                    }
                }
#else
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* l0 = lut.data.data() + static_cast<size_t>(lq) * q_dstride;
                    const uint8_t* x0 = lut.x7.data()   + static_cast<size_t>(lq) * q_xstride;
                    const float ls0 = lut.scale[lq], qc0 = q_const[q_base + lq];
                    FlatTopK& h0 = heaps[lq];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        uint32_t m = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const uint8_t* rptr = codes_u8 + static_cast<size_t>(id) * row_bytes;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            const float v0 = e8_doc1_int18_scalar(rptr, n_e8, l0, x0, ls0, qc0, sc, bi);
                            if (!std::isnan(v0) && (h0.size < h0.cap || v0 > h0.thresh)) h0.push(v0, id);
                        }
                    }
                }
#endif
            }
            for (int lq = 0; lq < q_cnt; ++lq) tsz[lq] = heaps[lq].size;
        });

        FsVec<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks) * static_cast<size_t>(eff_k));
        for (int lq = 0; lq < q_cnt; ++lq) {
            merged.clear();
            for (int tid = 0; tid < n_tasks; ++tid) {
                const size_t slot = static_cast<size_t>(tid) * static_cast<size_t>(q_cnt) + static_cast<size_t>(lq);
                const int sz = heap_sizes[slot];
                const ScoreId* src = flat_heaps.data() + slot * static_cast<size_t>(eff_k);
                merged.append(src, static_cast<size_t>(sz));
            }
            const int qi = q_base + lq;
            topk_finalize_buf(
                merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                out_indices + static_cast<size_t>(qi) * top_k,
                out_scores  + static_cast<size_t>(qi) * top_k
            );
        }
    }
}

struct MaxSimTileSpan {
    int item_idx;
    int lane_start;
    int lane_end;
    bool starts_doc;
    bool ends_doc;
};

static inline void e8_2b_maxsim_scan_slice(
    const uint8_t* __restrict__ codes_u8, const uint16_t* __restrict__ sb_u16,
    const int32_t* __restrict__ doc_offsets,
    int row_bytes, size_t q_dstride, size_t q_xstride,
    const E8Lut18& lut, const float* __restrict__ q_const_chunk, int q_cnt, int q_base, int agg_mode,
    bool has_filter, const FsVec<int32_t>& active_docs,
    int i0, int i1,
    float* __restrict__ out_target, bool target_indexed_by_doc, int item_base_offset
) {
#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    constexpr int E8_Q_CHUNK = 32;
    alignas(32) int32_t tot_buf[E8_Q_CHUNK][TILE];
    FsVec<float> carry_max(static_cast<size_t>(q_cnt));
    float sc_arr[TILE], bi_arr[TILE];
    int32_t tile_tok[TILE];
    MaxSimTileSpan spans[TILE];

    auto doc_of = [&](int item_idx) -> int {
        return has_filter ? active_docs[static_cast<size_t>(item_idx)] : item_idx;
    };
    auto write_empty = [&](int item_idx) {
        const int idx = target_indexed_by_doc ? doc_of(item_idx) : (item_idx - item_base_offset);
        out_target[idx] = -1e30f;
    };
    auto write_chunk_val = [&](int item_idx, float chunk_val) {
        const int idx = target_indexed_by_doc ? doc_of(item_idx) : (item_idx - item_base_offset);
        if (q_base == 0) {
            out_target[idx] = chunk_val;
        } else if (agg_mode == 2) {
            if (std::isnan(chunk_val) || chunk_val > out_target[idx]) out_target[idx] = chunk_val;
        } else {
            out_target[idx] += chunk_val;
        }
    };

    int cur_item = i0;
    int cur_tok = 0, cur_end = 0;

    while (cur_item < i1) {
        int n_spans = 0;
        int fill = 0;
        while (fill < TILE && cur_item < i1) {
            const int d = doc_of(cur_item);
            const int t0 = doc_offsets[d], t1 = doc_offsets[d + 1];
            if (cur_tok >= cur_end) {
                if (t1 <= t0) {
                    write_empty(cur_item);
                    ++cur_item;
                    continue;
                }
                cur_tok = t0;
                cur_end = t1;
            }
            const bool starts = (cur_tok == t0);
            const int take = fs_min(TILE - fill, cur_end - cur_tok);
            for (int k = 0; k < take; ++k) tile_tok[fill + k] = cur_tok + k;
            const int lane_s = fill;
            fill += take;
            cur_tok += take;
            const bool ends = (cur_tok == cur_end);
            spans[n_spans++] = MaxSimTileSpan{cur_item, lane_s, fill, starts, ends};
            if (ends) {
                ++cur_item;
                cur_tok = 0;
                cur_end = 0;
            }
        }
        if (fill == 0) break;
        const int32_t pad_tok = tile_tok[fill - 1];
        for (int k = fill; k < TILE; ++k) tile_tok[k] = pad_tok;

#if FS_ARM64 && FS_ENABLE_DOTPROD
        e8_tile16_qgroup_int18_neon(codes_u8, row_bytes, tile_tok, q_cnt, q_dstride, q_xstride, lut.data.data(), lut.x7.data(), tot_buf);
#elif FS_X86_64 && FS_ENABLE_AVX2
        e8_tile32_qgroup_int18_avx2(codes_u8, row_bytes, tile_tok, q_cnt, q_dstride, q_xstride, lut.data.data(), lut.x7.data(), tot_buf);
#elif FS_X86_64 && FS_ENABLE_SSE42
        e8_tile16_qgroup_int18_sse42(codes_u8, row_bytes, tile_tok, q_cnt, q_dstride, q_xstride, lut.data.data(), lut.x7.data(), tot_buf);
#else
        e8_tile16_qgroup_int18_scalar(codes_u8, row_bytes, tile_tok, fill, q_cnt, q_dstride, q_xstride, lut.data.data(), lut.x7.data(), tot_buf);
#endif

        for (int j = 0; j < fill; ++j) {
            const int tok = tile_tok[j];
            sc_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(tok) * 2 + 0]);
            bi_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(tok) * 2 + 1]);
        }

        for (int s = 0; s < n_spans; ++s) {
            const MaxSimTileSpan& sp = spans[s];
            if (sp.starts_doc && sp.ends_doc) {
                float chunk_val = 0.0f;
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float ls = lut.scale[lq], qcv = q_const_chunk[lq];
                    const int32_t* tq = tot_buf[lq];
                    float mx = e8_finalize_score(tq[sp.lane_start], ls, qcv, sc_arr[sp.lane_start], bi_arr[sp.lane_start]);
                    for (int j = sp.lane_start + 1; j < sp.lane_end; ++j) {
                        const float v = e8_finalize_score(tq[j], ls, qcv, sc_arr[j], bi_arr[j]);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    if (agg_mode == 2) {
                        if (lq == 0 || std::isnan(mx) || mx > chunk_val) chunk_val = mx;
                    } else {
                        chunk_val += mx;
                    }
                }
                write_chunk_val(sp.item_idx, chunk_val);
            } else if (sp.starts_doc) {
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float ls = lut.scale[lq], qcv = q_const_chunk[lq];
                    const int32_t* tq = tot_buf[lq];
                    float mx = e8_finalize_score(tq[sp.lane_start], ls, qcv, sc_arr[sp.lane_start], bi_arr[sp.lane_start]);
                    for (int j = sp.lane_start + 1; j < sp.lane_end; ++j) {
                        const float v = e8_finalize_score(tq[j], ls, qcv, sc_arr[j], bi_arr[j]);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    carry_max[lq] = mx;
                }
            } else if (!sp.ends_doc) {
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float ls = lut.scale[lq], qcv = q_const_chunk[lq];
                    const int32_t* tq = tot_buf[lq];
                    float mx = carry_max[lq];
                    for (int j = sp.lane_start; j < sp.lane_end; ++j) {
                        const float v = e8_finalize_score(tq[j], ls, qcv, sc_arr[j], bi_arr[j]);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    carry_max[lq] = mx;
                }
            } else {
                float chunk_val = 0.0f;
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float ls = lut.scale[lq], qcv = q_const_chunk[lq];
                    const int32_t* tq = tot_buf[lq];
                    float mx = carry_max[lq];
                    for (int j = sp.lane_start; j < sp.lane_end; ++j) {
                        const float v = e8_finalize_score(tq[j], ls, qcv, sc_arr[j], bi_arr[j]);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    if (agg_mode == 2) {
                        if (lq == 0 || std::isnan(mx) || mx > chunk_val) chunk_val = mx;
                    } else {
                        chunk_val += mx;
                    }
                }
                write_chunk_val(sp.item_idx, chunk_val);
            }
        }
    }
}

static void e8_2b_maxsim_scores_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    if (N_docs <= 0) return;
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);
    FsVec<int32_t> active_docs;
    if (has_filter) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        build_maxsim_active_docs(N_docs, allow_bitset, bitset_words, doc_ids, n_selected_docs, active_docs);
        if (active_docs.empty()) return;
    }
    if (Q_toks <= 0) {
        if (has_filter) {
            for (size_t i = 0; i < active_docs.size(); ++i) {
                const int d = active_docs[i];
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        } else {
            for (int d = 0; d < N_docs; ++d) {
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        }
        return;
    }
    const int N_toks = doc_offsets[N_docs];
    if (N_toks <= 0 || D <= 0 || (D % 64) != 0) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        return;
    }

    const int n_e8 = D / 8;
    const int row_bytes = D / 4;
    const size_t q_dstride = static_cast<size_t>(n_e8) * 192;
    const size_t q_xstride = static_cast<size_t>(n_e8) * 4;
    const uint8_t* codes_u8 = reinterpret_cast<const uint8_t*>(codes_u32);

    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    int64_t active_toks = has_filter ? 0 : static_cast<int64_t>(N_toks);
    if (has_filter) {
        for (int i = 0; i < n_items; ++i) {
            const int d = active_docs[static_cast<size_t>(i)];
            active_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
    }
    if (active_toks <= 0) {
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            out_doc_scores[d] = -1e30f;
        }
        return;
    }

    const int workers = detect_worker_threads(max_threads);
#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    constexpr int E8_Q_CHUNK = 32;
    E8Lut18 lut;

    for (int q_base = 0; q_base < Q_toks; q_base += E8_Q_CHUNK) {
        const int q_cnt = fs_min(E8_Q_CHUNK, Q_toks - q_base);
        build_e8_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, symmetric != 0, lut);
        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(active_toks) * static_cast<uint64_t>(n_e8);
        const int max_by_toks = fs_max(1, static_cast<int>(active_toks / (TILE * 8)));
        const int n_tasks = (workers <= 1 || work < (1ULL << 18)) ? 1 : fs_min(workers, fs_min(max_by_toks, fs_max(1, n_items)));
        FsVec<int> splits;
        build_token_balanced_splits(has_filter, active_docs, doc_offsets, N_docs, n_tasks, splits);

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int i0 = splits[tid], i1 = splits[tid + 1];
            if (i0 >= i1) return;
            e8_2b_maxsim_scan_slice(
                codes_u8, sb_u16, doc_offsets, row_bytes, q_dstride, q_xstride,
                lut, q_const + q_base, q_cnt, q_base, agg_mode,
                has_filter, active_docs, i0, i1, out_doc_scores, true, 0
            );
        });
    }

    if (agg_mode == 1) {
        const float denom = static_cast<float>(Q_toks);
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            if (doc_offsets[d + 1] > doc_offsets[d]) {
                out_doc_scores[d] = out_doc_scores[d] / denom;
            }
        }
    }
}

static void e8_2b_maxsim_topk_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int top_k, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int k = 0; k < top_k; ++k) { out_indices[k] = -1; out_scores[k] = -1e30f; }
    };
    if (N_docs <= 0 || D <= 0 || (D % 64) != 0) { fill_empty(); return; }
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);
    FsVec<int32_t> active_docs;
    if (has_filter) {
        build_maxsim_active_docs(N_docs, allow_bitset, bitset_words, doc_ids, n_selected_docs, active_docs);
        if (active_docs.empty()) { fill_empty(); return; }
    }
    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    const int eff_k = fs_min(top_k, n_items);
    const int N_toks = doc_offsets[N_docs];

    if (Q_toks <= 0 || N_toks <= 0) {
        FsVec<ScoreId> heap;
        heap.reserve(static_cast<size_t>(eff_k));
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            const float sc = (Q_toks <= 0 && doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            topk_push(heap, eff_k, sc, d);
        }
        topk_finalize(heap, eff_k, top_k, out_indices, out_scores);
        return;
    }

    const int n_e8 = D / 8;
    const int row_bytes = D / 4;
    const size_t q_dstride = static_cast<size_t>(n_e8) * 192;
    const size_t q_xstride = static_cast<size_t>(n_e8) * 4;
    const uint8_t* codes_u8 = reinterpret_cast<const uint8_t*>(codes_u32);
    const int workers = detect_worker_threads(max_threads);

#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    constexpr int E8_Q_CHUNK = 32;
    constexpr int DOC_SLAB = 65536; // <= 256 KB slab accumulator
    E8Lut18 lut;
    FsVec<ScoreId> global_heap;
    global_heap.reserve(static_cast<size_t>(eff_k));
    FsVec<float> slab_scores;

    for (int slab_start = 0; slab_start < n_items; slab_start += DOC_SLAB) {
        const int slab_end = fs_min(n_items, slab_start + DOC_SLAB);
        const int slab_n = slab_end - slab_start;
        slab_scores.resize(static_cast<size_t>(slab_n));

        int64_t slab_toks = 0;
        for (int i = slab_start; i < slab_end; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            slab_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
        if (slab_toks <= 0) {
            for (int i = slab_start; i < slab_end; ++i) {
                const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
                topk_push(global_heap, eff_k, -1e30f, d);
            }
            continue;
        }

        for (int q_base = 0; q_base < Q_toks; q_base += E8_Q_CHUNK) {
            const int q_cnt = fs_min(E8_Q_CHUNK, Q_toks - q_base);
            build_e8_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, symmetric != 0, lut);
            const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(slab_toks) * static_cast<uint64_t>(n_e8);
            const int max_by_toks = fs_max(1, static_cast<int>(slab_toks / (TILE * 8)));
            const int n_tasks = (workers <= 1 || work < (1ULL << 18)) ? 1 : fs_min(workers, fs_min(max_by_toks, fs_max(1, slab_n)));

            FsVec<int> splits(static_cast<size_t>(n_tasks + 1));
            splits[0] = slab_start;
            splits[static_cast<size_t>(n_tasks)] = slab_end;
            if (n_tasks > 1) {
                int64_t acc = 0;
                int cur = slab_start;
                for (int t = 1; t < n_tasks; ++t) {
                    const int64_t target = (static_cast<int64_t>(t) * slab_toks) / n_tasks;
                    while (cur < slab_end && acc < target) {
                        const int d = has_filter ? active_docs[static_cast<size_t>(cur)] : cur;
                        acc += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
                        ++cur;
                    }
                    splits[t] = fs_max(splits[t - 1], fs_min(cur, slab_end));
                }
            }

            parallel_for_chunks(n_tasks, [&](int tid) {
                const int i0 = splits[tid], i1 = splits[tid + 1];
                if (i0 >= i1) return;
                e8_2b_maxsim_scan_slice(
                    codes_u8, sb_u16, doc_offsets, row_bytes, q_dstride, q_xstride,
                    lut, q_const + q_base, q_cnt, q_base, agg_mode,
                    has_filter, active_docs, i0, i1, slab_scores.data(), false, slab_start
                );
            });
        }

        const float denom = static_cast<float>(Q_toks);
        for (int local_i = 0; local_i < slab_n; ++local_i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(slab_start + local_i)] : (slab_start + local_i);
            float sc = slab_scores[static_cast<size_t>(local_i)];
            if (agg_mode == 1 && doc_offsets[d + 1] > doc_offsets[d]) sc = sc / denom;
            if (!std::isnan(sc)) topk_push(global_heap, eff_k, sc, d);
        }
    }
    topk_finalize(global_heap, eff_k, top_k, out_indices, out_scores);
}

// ---------- L5_R4 int18 (6+6+6 bit) Split-3-Byte LUT + Multi-ISA Kernels ----------

struct L5Lut18 {
    // Interleaved per query, per 32D block (B = D/32), per nibble (0..7):
    // [b0(16B), b1(16B), b2(16B)] = 48 B / nibble = 384 B / 32D block (6 KB @ 512D, 12 KB @ 1024D)
    FsVec<uint8_t> data;
    FsVec<float> blk_scale; // [Q, B]
    FsVec<float> qsum;      // [Q, B]
};

static void build_l5_lut18(
    const float* __restrict__ q_rot, int Q, int D, L5Lut18& out
) {
    const int B = D / 32;
    const size_t q_stride = static_cast<size_t>(B) * 384;
    out.data.resize(static_cast<size_t>(Q) * q_stride);
    out.blk_scale.resize(static_cast<size_t>(Q) * B);
    out.qsum.resize(static_cast<size_t>(Q) * B);

    float tmp[128];
    constexpr double QMAX = 131071.0;

    for (int qi = 0; qi < Q; ++qi) {
        const float* qr = q_rot + static_cast<size_t>(qi) * D;
        uint8_t* pd = out.data.data() + static_cast<size_t>(qi) * q_stride;
        float* ps = out.blk_scale.data() + static_cast<size_t>(qi) * B;
        float* pq = out.qsum.data() + static_cast<size_t>(qi) * B;

        bool row_nonfinite = false;
        for (int d = 0; d < D; ++d) {
            if (!std::isfinite(qr[d])) { row_nonfinite = true; break; }
        }
        if (row_nonfinite) {
            for (int bi = 0; bi < B; ++bi) {
                ps[bi] = std::nanf("");
                pq[bi] = std::nanf("");
            }
            std::memset(pd, 0, q_stride);
            continue;
        }

        for (int bi = 0; bi < B; ++bi) {
            const float* qb = qr + bi * 32;
            uint8_t* blk_dst = pd + static_cast<size_t>(bi) * 384;
            float qs = 0.0f, max_abs = 0.0f;
            bool blk_nonfinite = false;
            for (int nb = 0; nb < 8; ++nb) {
                const float x0 = qb[nb * 4 + 0], x1 = qb[nb * 4 + 1];
                const float x2 = qb[nb * 4 + 2], x3 = qb[nb * 4 + 3];
                qs += (x0 + x1) + (x2 + x3);
                float* d = tmp + nb * 16;
                for (int k = 0; k < 16; ++k) {
                    const float s0 = ((k & 1) ? x0 : -x0) + ((k & 2) ? x1 : -x1);
                    const float s1 = ((k & 4) ? x2 : -x2) + ((k & 8) ? x3 : -x3);
                    const float v = s0 + s1;
                    if (!std::isfinite(v)) { blk_nonfinite = true; break; }
                    d[k] = v;
                    max_abs = fs_max(max_abs, std::fabs(v));
                }
                if (blk_nonfinite) break;
            }
            if (blk_nonfinite || !std::isfinite(qs) || !std::isfinite(max_abs)) {
                pq[bi] = std::nanf("");
                ps[bi] = std::nanf("");
                std::memset(blk_dst, 0, 384);
                continue;
            }
            pq[bi] = qs;
            const double s = (max_abs > 0.0f) ? (static_cast<double>(max_abs) / QMAX) : 0.0;
            const double inv_s = (max_abs > 0.0f) ? (QMAX / static_cast<double>(max_abs)) : 0.0;
            ps[bi] = static_cast<float>(s);
            for (int nb = 0; nb < 8; ++nb) {
                uint8_t* b0 = blk_dst + nb * 48;
                uint8_t* b1 = b0 + 16;
                int8_t*  b2 = reinterpret_cast<int8_t*>(b0 + 32);
                const float* src = tmp + nb * 16;
                for (int k = 0; k < 16; ++k) {
                    int32_t iv = static_cast<int32_t>(std::llrint(static_cast<double>(src[k]) * inv_s));
                    if (iv > 131071) iv = 131071;
                    if (iv < -131071) iv = -131071;
                    b0[k] = static_cast<uint8_t>(iv & 0x3F);
                    b1[k] = static_cast<uint8_t>((iv >> 6) & 0x3F);
                    b2[k] = static_cast<int8_t>(iv >> 12);
                }
            }
        }
    }
}

[[maybe_unused]] static inline int32_t l5_mask_dot1_int18_scalar(uint32_t mask, const uint8_t* __restrict__ lut_blk) {
    int32_t s0 = 0, s1 = 0, s2 = 0;
    for (int nb = 0; nb < 8; ++nb) {
        const uint32_t k = (mask >> (nb * 4)) & 0xFu;
        const uint8_t* p = lut_blk + nb * 48;
        s0 += static_cast<int32_t>(p[0  + k]);
        s1 += static_cast<int32_t>(p[16 + k]);
        s2 += static_cast<int32_t>(reinterpret_cast<const int8_t*>(p + 32)[k]);
    }
    return (s2 * 4096) + (s1 * 64) + s0;
}

static inline float l5_finalize_score(
    float acc, float q_const, float d_scale, float d_bias, float blk_scale0
) {
    if (d_bias > 0.0f) {
        return (std::isnan(q_const) || std::isnan(blk_scale0) || std::isnan(acc)) ? std::nanf("") : 0.0f;
    }
    return (q_const + d_bias) + (acc * d_scale);
}

template <int COMPAND_MODE>
[[maybe_unused]] static inline float l5_doc1_int18_scalar(
    const uint32_t* __restrict__ row, int B, int symmetric,
    const uint8_t* __restrict__ lut_q, const float* __restrict__ blk_scale_q, const float* __restrict__ qsum_q,
    float q_const, float d_scale, float d_bias
) {
    if (d_bias > 0.0f) {
        if (std::isnan(q_const)) return std::nanf("");
        for (int bi = 0; bi < B; ++bi) {
            if (std::isnan(blk_scale_q[bi])) return std::nanf("");
        }
        return 0.0f;
    }
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;
    float acc = 0.0f;
    for (int bi = 0; bi < B; ++bi) {
        const uint32_t w0 = row[bi];
        const uint32_t z1 = row[B + bi];
        const uint32_t ap = row[2 * B + (bi >> 1)];
        const uint32_t a = ((bi & 1) ? (ap >> 16) : ap) & 0xFFFFu;
        const uint32_t m4w = row[2 * B + (B >> 1) + (bi >> 2)];
        const uint32_t m = (m4w >> ((bi & 3) * 5)) & 31u;
        const uint32_t sg6 = (m4w >> (20 + (((bi >> 1) & 1) * 6))) & 0x3Fu;
        const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
        const uint32_t u_m = tbl.u_tab[m];
        const uint32_t b_mask = c_mask ^ u_m;
        const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
        const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
        const uint32_t z0_mask = z_lsb_31 | (z31 << 31);
        const uint8_t* lut_blk = lut_q + static_cast<size_t>(bi) * 384;
        const int32_t db  = l5_mask_dot1_int18_scalar(b_mask,  lut_blk);
        const int32_t dz0 = l5_mask_dot1_int18_scalar(z0_mask, lut_blk);
        const int32_t dz1 = l5_mask_dot1_int18_scalar(z1,      lut_blk);
        const float hsh = sh_base + static_cast<float>(w0 >> 31);
        float dv;
        if constexpr (COMPAND_MODE == 0) {
            const int32_t comb = db + (dz0 * 2) + (dz1 * 4);
            dv = (hsh * qsum_q[bi]) + (static_cast<float>(comb) * blk_scale_q[bi]);
        } else {
            const float hcz1 = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            const float sum_f = static_cast<float>(db + (dz0 * 2)) + (hcz1 * static_cast<float>(dz1));
            dv = (hsh * qsum_q[bi]) + (sum_f * blk_scale_q[bi]);
        }
        acc += dv * subgain_lut[sg6];
    }
    return (q_const + d_bias) + (acc * d_scale);
}

#if FS_ARM64 && FS_ENABLE_DOTPROD
static inline void l5_3masks_dot16_from_vld4_neon(
    const uint8x16x4_t& bm, const uint8x16x4_t& z0m, const uint8x16x4_t& z1m,
    const uint8_t* __restrict__ lut_blk,
    int32x4_t out_db[4], int32x4_t out_dz0[4], int32x4_t out_dz1[4]
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    auto run_half = [&](int c_start,
                        uint8x16_t& sb0, uint8x16_t& sb1, int8x16_t& sb2,
                        uint8x16_t& sz00, uint8x16_t& sz01, int8x16_t& sz02,
                        uint8x16_t& sz10, uint8x16_t& sz11, int8x16_t& sz12) {
        const int nb0 = c_start * 2;
        const uint8_t* p0 = lut_blk + nb0 * 48;
        uint8x16_t t0 = vld1q_u8(p0), t1 = vld1q_u8(p0 + 16);
        int8x16_t  t2 = vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 32));
        uint8x16_t nb = vandq_u8(bm.val[c_start], m0f), nz0 = vandq_u8(z0m.val[c_start], m0f), nz1 = vandq_u8(z1m.val[c_start], m0f);
        sb0  = vqtbl1q_u8(t0, nb);  sb1  = vqtbl1q_u8(t1, nb);  sb2  = vqtbl1q_s8(t2, nb);
        sz00 = vqtbl1q_u8(t0, nz0); sz01 = vqtbl1q_u8(t1, nz0); sz02 = vqtbl1q_s8(t2, nz0);
        sz10 = vqtbl1q_u8(t0, nz1); sz11 = vqtbl1q_u8(t1, nz1); sz12 = vqtbl1q_s8(t2, nz1);

        auto acc_nib = [&](const uint8_t* pk, uint8x16_t kb, uint8x16_t kz0, uint8x16_t kz1) {
            uint8x16_t u0 = vld1q_u8(pk), u1 = vld1q_u8(pk + 16);
            int8x16_t  u2 = vld1q_s8(reinterpret_cast<const int8_t*>(pk + 32));
            sb0  = vaddq_u8(sb0,  vqtbl1q_u8(u0, kb));  sb1  = vaddq_u8(sb1,  vqtbl1q_u8(u1, kb));  sb2  = vaddq_s8(sb2,  vqtbl1q_s8(u2, kb));
            sz00 = vaddq_u8(sz00, vqtbl1q_u8(u0, kz0)); sz01 = vaddq_u8(sz01, vqtbl1q_u8(u1, kz0)); sz02 = vaddq_s8(sz02, vqtbl1q_s8(u2, kz0));
            sz10 = vaddq_u8(sz10, vqtbl1q_u8(u0, kz1)); sz11 = vaddq_u8(sz11, vqtbl1q_u8(u1, kz1)); sz12 = vaddq_s8(sz12, vqtbl1q_s8(u2, kz1));
        };
        acc_nib(lut_blk + (nb0 + 1) * 48, vshrq_n_u8(bm.val[c_start], 4), vshrq_n_u8(z0m.val[c_start], 4), vshrq_n_u8(z1m.val[c_start], 4));
        acc_nib(lut_blk + (nb0 + 2) * 48, vandq_u8(bm.val[c_start + 1], m0f), vandq_u8(z0m.val[c_start + 1], m0f), vandq_u8(z1m.val[c_start + 1], m0f));
        acc_nib(lut_blk + (nb0 + 3) * 48, vshrq_n_u8(bm.val[c_start + 1], 4), vshrq_n_u8(z0m.val[c_start + 1], 4), vshrq_n_u8(z1m.val[c_start + 1], 4));
    };

    uint8x16_t a_b0, a_b1, a_z00, a_z01, a_z10, a_z11;
    int8x16_t  a_b2, a_z02, a_z12;
    run_half(0, a_b0, a_b1, a_b2, a_z00, a_z01, a_z02, a_z10, a_z11, a_z12);
    uint8x16_t c_b0, c_b1, c_z00, c_z01, c_z10, c_z11;
    int8x16_t  c_b2, c_z02, c_z12;
    run_half(2, c_b0, c_b1, c_b2, c_z00, c_z01, c_z02, c_z10, c_z11, c_z12);

    auto finish_one = [](uint8x16_t x0, uint8x16_t y0, uint8x16_t x1, uint8x16_t y1, int8x16_t x2, int8x16_t y2, int32x4_t dst[4]) {
        uint16x8_t p0l = vaddl_u8(vget_low_u8(x0), vget_low_u8(y0)), p0h = vaddl_high_u8(x0, y0);
        uint16x8_t p1l = vaddl_u8(vget_low_u8(x1), vget_low_u8(y1)), p1h = vaddl_high_u8(x1, y1);
        int16x8_t  p2l = vaddl_s8(vget_low_s8(x2), vget_low_s8(y2)), p2h = vaddl_high_s8(x2, y2);
        dst[0] = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(p2l), 12), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(p1l), 6))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p0l))));
        dst[1] = vaddq_s32(vaddq_s32(vshll_high_n_s16(p2l, 12), vreinterpretq_s32_u32(vshll_high_n_u16(p1l, 6))), vreinterpretq_s32_u32(vmovl_high_u16(p0l)));
        dst[2] = vaddq_s32(vaddq_s32(vshll_n_s16(vget_low_s16(p2h), 12), vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(p1h), 6))), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p0h))));
        dst[3] = vaddq_s32(vaddq_s32(vshll_high_n_s16(p2h, 12), vreinterpretq_s32_u32(vshll_high_n_u16(p1h, 6))), vreinterpretq_s32_u32(vmovl_high_u16(p0h)));
    };
    finish_one(a_b0,  c_b0,  a_b1,  c_b1,  a_b2,  c_b2,  out_db);
    finish_one(a_z00, c_z00, a_z01, c_z01, a_z02, c_z02, out_dz0);
    finish_one(a_z10, c_z10, a_z11, c_z11, a_z12, c_z12, out_dz1);
}

template <int COMPAND_MODE>
static FS_NOINLINE void l5_tile16_qgroup_int18_neon(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, int d0, int valid, int N, int symmetric,
    int q_start, int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float out_acc[][16]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;

    const uint32_t* rows[16];
    for (int j = 0; j < 16; ++j) {
        rows[j] = codes_u32 + static_cast<size_t>((j < valid) ? (d0 + j) : (N - 1)) * n_words;
    }

    float32x4_t acc_reg[4][4];
    for (int lq = 0; lq < q_cnt; ++lq) {
        for (int r = 0; r < 4; ++r) acc_reg[lq][r] = vdupq_n_f32(0.0f);
    }

    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;

    alignas(16) uint32_t b_arr[16], z0_arr[16], z1_arr[16];
    alignas(16) float h_sh[16], sub_m[16], hcz1[16];

    for (int bi = 0; bi < B; ++bi) {
        const int ap_idx = 2 * B + (bi >> 1);
        const int ap_sh = (bi & 1) * 16;
        const int m4_idx = 2 * B + (B >> 1) + (bi >> 2);
        const int m_sh = (bi & 3) * 5;
        const int sg_sh = 20 + (((bi >> 1) & 1) * 6);
        const bool update_sg = ((bi & 1) == 0);

        for (int j = 0; j < 16; ++j) {
            const uint32_t* row = rows[j];
            const uint32_t w0 = row[bi];
            const uint32_t z1 = row[B + bi];
            const uint32_t a = (row[ap_idx] >> ap_sh) & 0xFFFFu;
            const uint32_t m4w = row[m4_idx];
            const uint32_t m = (m4w >> m_sh) & 31u;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            b_arr[j] = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            z0_arr[j] = z_lsb_31 | (z31 << 31);
            z1_arr[j] = z1;
            h_sh[j] = sh_base + static_cast<float>(w0 >> 31);
            if (update_sg) {
                const uint32_t sg6 = (m4w >> sg_sh) & 0x3Fu;
                sub_m[j] = subgain_lut[sg6];
                if constexpr (COMPAND_MODE != 0) hcz1[j] = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            }
        }

        const uint8x16x4_t bm  = vld4q_u8(reinterpret_cast<const uint8_t*>(b_arr));
        const uint8x16x4_t z0m = vld4q_u8(reinterpret_cast<const uint8_t*>(z0_arr));
        const uint8x16x4_t z1m = vld4q_u8(reinterpret_cast<const uint8_t*>(z1_arr));

        const float32x4_t v_hsh[4] = { vld1q_f32(h_sh+0), vld1q_f32(h_sh+4), vld1q_f32(h_sh+8), vld1q_f32(h_sh+12) };
        const float32x4_t v_sub[4] = { vld1q_f32(sub_m+0), vld1q_f32(sub_m+4), vld1q_f32(sub_m+8), vld1q_f32(sub_m+12) };
        float32x4_t v_hcz1[4];
        if constexpr (COMPAND_MODE != 0) {
            v_hcz1[0] = vld1q_f32(hcz1+0); v_hcz1[1] = vld1q_f32(hcz1+4);
            v_hcz1[2] = vld1q_f32(hcz1+8); v_hcz1[3] = vld1q_f32(hcz1+12);
        }

        for (int lq = 0; lq < q_cnt; ++lq) {
            const int qi = q_start + lq;
            const uint8_t* lut_blk = lut_data + static_cast<size_t>(qi) * q_lut_stride + static_cast<size_t>(bi) * 384;
            int32x4_t db[4], dz0[4], dz1[4];
            l5_3masks_dot16_from_vld4_neon(bm, z0m, z1m, lut_blk, db, dz0, dz1);
            const float32x4_t v_qs = vdupq_n_f32(qsum_all[static_cast<size_t>(qi) * B + bi]);
            const float32x4_t v_sc = vdupq_n_f32(blk_scale[static_cast<size_t>(qi) * B + bi]);

            for (int r = 0; r < 4; ++r) {
                float32x4_t dv;
                if constexpr (COMPAND_MODE == 0) {
                    int32x4_t comb = vaddq_s32(vaddq_s32(db[r], vshlq_n_s32(dz0[r], 1)), vshlq_n_s32(dz1[r], 2));
                    dv = vaddq_f32(vmulq_f32(v_hsh[r], v_qs), vmulq_f32(vcvtq_f32_s32(comb), v_sc));
                } else {
                    int32x4_t bz0 = vaddq_s32(db[r], vshlq_n_s32(dz0[r], 1));
                    float32x4_t sum_f = vaddq_f32(vcvtq_f32_s32(bz0), vmulq_f32(v_hcz1[r], vcvtq_f32_s32(dz1[r])));
                    dv = vaddq_f32(vmulq_f32(v_hsh[r], v_qs), vmulq_f32(sum_f, v_sc));
                }
                acc_reg[lq][r] = vaddq_f32(acc_reg[lq][r], vmulq_f32(dv, v_sub[r]));
            }
        }
    }

    for (int lq = 0; lq < q_cnt; ++lq) {
        vst1q_f32(out_acc[lq] +  0, acc_reg[lq][0]);
        vst1q_f32(out_acc[lq] +  4, acc_reg[lq][1]);
        vst1q_f32(out_acc[lq] +  8, acc_reg[lq][2]);
        vst1q_f32(out_acc[lq] + 12, acc_reg[lq][3]);
    }
}

template <int COMPAND_MODE>
static FS_NOINLINE void l5_tile16_qgroup_tokidx_int18_neon(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, const int32_t* __restrict__ tok_idx, int symmetric,
    int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float (* __restrict__ out_acc)[16]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;

    const uint32_t* rows[16];
    for (int j = 0; j < 16; ++j) rows[j] = codes_u32 + static_cast<size_t>(tok_idx[j]) * n_words;

    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;

    alignas(16) uint32_t b_arr[16], z0_arr[16], z1_arr[16];
    alignas(16) float h_sh[16], sub_m[16], hcz1[16];

    for (int bi = 0; bi < B; ++bi) {
        const int ap_idx = 2 * B + (bi >> 1);
        const int ap_sh = (bi & 1) * 16;
        const int m4_idx = 2 * B + (B >> 1) + (bi >> 2);
        const int m_sh = (bi & 3) * 5;
        const int sg_sh = 20 + (((bi >> 1) & 1) * 6);
        const bool update_sg = ((bi & 1) == 0);

        for (int j = 0; j < 16; ++j) {
            const uint32_t* row = rows[j];
            const uint32_t w0 = row[bi];
            const uint32_t z1 = row[B + bi];
            const uint32_t a = (row[ap_idx] >> ap_sh) & 0xFFFFu;
            const uint32_t m4w = row[m4_idx];
            const uint32_t m = (m4w >> m_sh) & 31u;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            b_arr[j] = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            z0_arr[j] = z_lsb_31 | (z31 << 31);
            z1_arr[j] = z1;
            h_sh[j] = sh_base + static_cast<float>(w0 >> 31);
            if (update_sg) {
                const uint32_t sg6 = (m4w >> sg_sh) & 0x3Fu;
                sub_m[j] = subgain_lut[sg6];
                if constexpr (COMPAND_MODE != 0) hcz1[j] = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            }
        }

        const uint8x16x4_t bm  = vld4q_u8(reinterpret_cast<const uint8_t*>(b_arr));
        const uint8x16x4_t z0m = vld4q_u8(reinterpret_cast<const uint8_t*>(z0_arr));
        const uint8x16x4_t z1m = vld4q_u8(reinterpret_cast<const uint8_t*>(z1_arr));

        const float32x4_t v_hsh[4] = { vld1q_f32(h_sh + 0), vld1q_f32(h_sh + 4), vld1q_f32(h_sh + 8), vld1q_f32(h_sh + 12) };
        const float32x4_t v_sub[4] = { vld1q_f32(sub_m + 0), vld1q_f32(sub_m + 4), vld1q_f32(sub_m + 8), vld1q_f32(sub_m + 12) };
        float32x4_t v_hcz1[4];
        if constexpr (COMPAND_MODE != 0) {
            v_hcz1[0] = vld1q_f32(hcz1 + 0); v_hcz1[1] = vld1q_f32(hcz1 + 4);
            v_hcz1[2] = vld1q_f32(hcz1 + 8); v_hcz1[3] = vld1q_f32(hcz1 + 12);
        }

        for (int lq = 0; lq < q_cnt; ++lq) {
            const uint8_t* lut_blk = lut_data + static_cast<size_t>(lq) * q_lut_stride + static_cast<size_t>(bi) * 384;
            int32x4_t db[4], dz0[4], dz1[4];
            l5_3masks_dot16_from_vld4_neon(bm, z0m, z1m, lut_blk, db, dz0, dz1);
            const float32x4_t v_qs = vdupq_n_f32(qsum_all[static_cast<size_t>(lq) * B + bi]);
            const float32x4_t v_sc = vdupq_n_f32(blk_scale[static_cast<size_t>(lq) * B + bi]);
            float* dst = out_acc[lq];

            for (int r = 0; r < 4; ++r) {
                float32x4_t dv;
                if constexpr (COMPAND_MODE == 0) {
                    int32x4_t comb = vaddq_s32(vaddq_s32(db[r], vshlq_n_s32(dz0[r], 1)), vshlq_n_s32(dz1[r], 2));
                    dv = vaddq_f32(vmulq_f32(v_hsh[r], v_qs), vmulq_f32(vcvtq_f32_s32(comb), v_sc));
                } else {
                    int32x4_t bz0 = vaddq_s32(db[r], vshlq_n_s32(dz0[r], 1));
                    float32x4_t sum_f = vaddq_f32(vcvtq_f32_s32(bz0), vmulq_f32(v_hcz1[r], vcvtq_f32_s32(dz1[r])));
                    dv = vaddq_f32(vmulq_f32(v_hsh[r], v_qs), vmulq_f32(sum_f, v_sc));
                }
                float32x4_t term = vmulq_f32(dv, v_sub[r]);
                if (bi == 0) {
                    vst1q_f32(dst + r * 4, term);
                } else {
                    vst1q_f32(dst + r * 4, vaddq_f32(vld1q_f32(dst + r * 4), term));
                }
            }
        }
    }
}
#elif FS_X86_64 && FS_ENABLE_SSE42
static inline void x86_deinterleave_16x4_u8(const uint32_t* __restrict__ src16, __m128i out4[4]) {
    const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 +  0)), shuf);
    __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 +  4)), shuf);
    __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 +  8)), shuf);
    __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 + 12)), shuf);
    __m128i t0 = _mm_unpacklo_epi32(s0, s1);
    __m128i t1 = _mm_unpackhi_epi32(s0, s1);
    __m128i t2 = _mm_unpacklo_epi32(s2, s3);
    __m128i t3 = _mm_unpackhi_epi32(s2, s3);
    out4[0] = _mm_unpacklo_epi64(t0, t2);
    out4[1] = _mm_unpackhi_epi64(t0, t2);
    out4[2] = _mm_unpacklo_epi64(t1, t3);
    out4[3] = _mm_unpackhi_epi64(t1, t3);
}

#if FS_ENABLE_AVX2
static inline void l5_mask_dot32_int18_avx2(
    const __m256i mbytes[4], const uint8_t* __restrict__ lut_blk, int32_t* __restrict__ out32
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    auto bcast = [](const uint8_t* p) -> __m256i {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    };
    const __m256i n0 = _mm256_and_si256(mbytes[0], m0f);
    const __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(mbytes[0], 4), m0f);
    const __m256i n2 = _mm256_and_si256(mbytes[1], m0f);
    const __m256i n3 = _mm256_and_si256(_mm256_srli_epi16(mbytes[1], 4), m0f);
    const __m256i n4 = _mm256_and_si256(mbytes[2], m0f);
    const __m256i n5 = _mm256_and_si256(_mm256_srli_epi16(mbytes[2], 4), m0f);
    const __m256i n6 = _mm256_and_si256(mbytes[3], m0f);
    const __m256i n7 = _mm256_and_si256(_mm256_srli_epi16(mbytes[3], 4), m0f);

    auto sum4_plane = [&](int off, __m256i k0, __m256i k1, __m256i k2, __m256i k3, int nb_base) -> __m256i {
        return _mm256_add_epi8(
            _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lut_blk + (nb_base + 0) * 48 + off), k0),
                            _mm256_shuffle_epi8(bcast(lut_blk + (nb_base + 1) * 48 + off), k1)),
            _mm256_add_epi8(_mm256_shuffle_epi8(bcast(lut_blk + (nb_base + 2) * 48 + off), k2),
                            _mm256_shuffle_epi8(bcast(lut_blk + (nb_base + 3) * 48 + off), k3))
        );
    };

    const __m256i s0a = sum4_plane(0,  n0, n1, n2, n3, 0);
    const __m256i s0b = sum4_plane(0,  n4, n5, n6, n7, 4);
    const __m256i s1a = sum4_plane(16, n0, n1, n2, n3, 0);
    const __m256i s1b = sum4_plane(16, n4, n5, n6, n7, 4);
    const __m256i s2a = sum4_plane(32, n0, n1, n2, n3, 0);
    const __m256i s2b = sum4_plane(32, n4, n5, n6, n7, 4);

    auto finish16 = [](int32_t* dst, __m128i x0, __m128i y0, __m128i x1, __m128i y1, __m128i x2, __m128i y2) {
        __m256i p0 = _mm256_add_epi16(_mm256_cvtepu8_epi16(x0), _mm256_cvtepu8_epi16(y0));
        __m256i p1 = _mm256_add_epi16(_mm256_cvtepu8_epi16(x1), _mm256_cvtepu8_epi16(y1));
        __m256i p2 = _mm256_add_epi16(_mm256_cvtepi8_epi16(x2), _mm256_cvtepi8_epi16(y2));
        __m256i c0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(p2)), 12),
                             _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(p1)), 6)),
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(p0))
        );
        __m256i c1 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(p2, 1)), 12),
                             _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(p1, 1)), 6)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(p0, 1))
        );
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), c0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), c1);
    };
    finish16(out32 +  0, _mm256_castsi256_si128(s0a), _mm256_castsi256_si128(s0b),
             _mm256_castsi256_si128(s1a), _mm256_castsi256_si128(s1b),
             _mm256_castsi256_si128(s2a), _mm256_castsi256_si128(s2b));
    finish16(out32 + 16, _mm256_extracti128_si256(s0a, 1), _mm256_extracti128_si256(s0b, 1),
             _mm256_extracti128_si256(s1a, 1), _mm256_extracti128_si256(s1b, 1),
             _mm256_extracti128_si256(s2a, 1), _mm256_extracti128_si256(s2b, 1));
}

template <int COMPAND_MODE>
static FS_NOINLINE void l5_tile32_qgroup_int18_avx2(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, int d0, int valid, int N, int symmetric,
    int q_start, int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float out_acc[][32]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;

    const uint32_t* rows[32];
    for (int j = 0; j < 32; ++j) rows[j] = codes_u32 + static_cast<size_t>((j < valid) ? (d0 + j) : (N - 1)) * n_words;
    std::memset(out_acc, 0, static_cast<size_t>(q_cnt) * 32 * sizeof(float));

    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;

    alignas(32) uint32_t b_arr[32], z0_arr[32], z1_arr[32];
    alignas(32) float h_sh[32], sub_m[32], hcz1[32];
    alignas(32) int32_t db[32], dz0[32], dz1[32];

    for (int bi = 0; bi < B; ++bi) {
        const int ap_idx = 2 * B + (bi >> 1), ap_sh = (bi & 1) * 16;
        const int m4_idx = 2 * B + (B >> 1) + (bi >> 2), m_sh = (bi & 3) * 5;
        const int sg_sh = 20 + (((bi >> 1) & 1) * 6);
        const bool update_sg = ((bi & 1) == 0);
        for (int j = 0; j < 32; ++j) {
            const uint32_t* row = rows[j];
            const uint32_t w0 = row[bi], z1 = row[B + bi];
            const uint32_t a = (row[ap_idx] >> ap_sh) & 0xFFFFu;
            const uint32_t m4w = row[m4_idx], m = (m4w >> m_sh) & 31u;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            b_arr[j] = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            z0_arr[j] = z_lsb_31 | (z31 << 31);
            z1_arr[j] = z1;
            h_sh[j] = sh_base + static_cast<float>(w0 >> 31);
            if (update_sg) {
                const uint32_t sg6 = (m4w >> sg_sh) & 0x3Fu;
                sub_m[j] = subgain_lut[sg6];
                if constexpr (COMPAND_MODE != 0) hcz1[j] = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            }
        }
        auto deint32 = [](const uint32_t* src32, __m256i dst4[4]) {
            __m128i lo4[4], hi4[4];
            x86_deinterleave_16x4_u8(src32 + 0, lo4);
            x86_deinterleave_16x4_u8(src32 + 16, hi4);
            for (int c = 0; c < 4; ++c) dst4[c] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo4[c]), hi4[c], 1);
        };
        __m256i bm[4], z0m[4], z1m[4];
        deint32(b_arr, bm); deint32(z0_arr, z0m); deint32(z1_arr, z1m);

        for (int lq = 0; lq < q_cnt; ++lq) {
            const int qi = q_start + lq;
            const uint8_t* lut_blk = lut_data + static_cast<size_t>(qi) * q_lut_stride + static_cast<size_t>(bi) * 384;
            l5_mask_dot32_int18_avx2(bm, lut_blk, db);
            l5_mask_dot32_int18_avx2(z0m, lut_blk, dz0);
            l5_mask_dot32_int18_avx2(z1m, lut_blk, dz1);
            const __m256 v_qs = _mm256_set1_ps(qsum_all[static_cast<size_t>(qi) * B + bi]);
            const __m256 v_sc = _mm256_set1_ps(blk_scale[static_cast<size_t>(qi) * B + bi]);
            for (int r = 0; r < 4; ++r) {
                const int off = r * 8;
                __m256i vdb  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + off));
                __m256i vdz0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dz0 + off));
                __m256i vdz1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dz1 + off));
                __m256 vhsh = _mm256_loadu_ps(h_sh + off);
                __m256 vsub = _mm256_loadu_ps(sub_m + off);
                __m256 dv;
                if constexpr (COMPAND_MODE == 0) {
                    __m256i comb = _mm256_add_epi32(_mm256_add_epi32(vdb, _mm256_slli_epi32(vdz0, 1)), _mm256_slli_epi32(vdz1, 2));
                    dv = _mm256_add_ps(_mm256_mul_ps(vhsh, v_qs), _mm256_mul_ps(_mm256_cvtepi32_ps(comb), v_sc));
                } else {
                    __m256i bz0 = _mm256_add_epi32(vdb, _mm256_slli_epi32(vdz0, 1));
                    __m256 sum_f = _mm256_add_ps(_mm256_cvtepi32_ps(bz0), _mm256_mul_ps(_mm256_loadu_ps(hcz1 + off), _mm256_cvtepi32_ps(vdz1)));
                    dv = _mm256_add_ps(_mm256_mul_ps(vhsh, v_qs), _mm256_mul_ps(sum_f, v_sc));
                }
                __m256 cur = _mm256_loadu_ps(out_acc[lq] + off);
                _mm256_storeu_ps(out_acc[lq] + off, _mm256_add_ps(cur, _mm256_mul_ps(dv, vsub)));
            }
        }
    }
}

template <int COMPAND_MODE>
static FS_NOINLINE void l5_tile32_qgroup_tokidx_int18_avx2(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, const int32_t* __restrict__ tok_idx, int symmetric,
    int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float (* __restrict__ out_acc)[32]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;

    const uint32_t* rows[32];
    for (int j = 0; j < 32; ++j) rows[j] = codes_u32 + static_cast<size_t>(tok_idx[j]) * n_words;

    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;

    alignas(32) uint32_t b_arr[32], z0_arr[32], z1_arr[32];
    alignas(32) float h_sh[32], sub_m[32], hcz1[32];
    alignas(32) int32_t db[32], dz0[32], dz1[32];

    for (int bi = 0; bi < B; ++bi) {
        const int ap_idx = 2 * B + (bi >> 1), ap_sh = (bi & 1) * 16;
        const int m4_idx = 2 * B + (B >> 1) + (bi >> 2), m_sh = (bi & 3) * 5;
        const int sg_sh = 20 + (((bi >> 1) & 1) * 6);
        const bool update_sg = ((bi & 1) == 0);
        for (int j = 0; j < 32; ++j) {
            const uint32_t* row = rows[j];
            const uint32_t w0 = row[bi], z1 = row[B + bi];
            const uint32_t a = (row[ap_idx] >> ap_sh) & 0xFFFFu;
            const uint32_t m4w = row[m4_idx], m = (m4w >> m_sh) & 31u;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            b_arr[j] = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            z0_arr[j] = z_lsb_31 | (z31 << 31);
            z1_arr[j] = z1;
            h_sh[j] = sh_base + static_cast<float>(w0 >> 31);
            if (update_sg) {
                const uint32_t sg6 = (m4w >> sg_sh) & 0x3Fu;
                sub_m[j] = subgain_lut[sg6];
                if constexpr (COMPAND_MODE != 0) hcz1[j] = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            }
        }
        auto deint32 = [](const uint32_t* src32, __m256i dst4[4]) {
            __m128i lo4[4], hi4[4];
            x86_deinterleave_16x4_u8(src32 + 0, lo4);
            x86_deinterleave_16x4_u8(src32 + 16, hi4);
            for (int c = 0; c < 4; ++c) dst4[c] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo4[c]), hi4[c], 1);
        };
        __m256i bm[4], z0m[4], z1m[4];
        deint32(b_arr, bm); deint32(z0_arr, z0m); deint32(z1_arr, z1m);

        for (int lq = 0; lq < q_cnt; ++lq) {
            const uint8_t* lut_blk = lut_data + static_cast<size_t>(lq) * q_lut_stride + static_cast<size_t>(bi) * 384;
            l5_mask_dot32_int18_avx2(bm, lut_blk, db);
            l5_mask_dot32_int18_avx2(z0m, lut_blk, dz0);
            l5_mask_dot32_int18_avx2(z1m, lut_blk, dz1);
            const __m256 v_qs = _mm256_set1_ps(qsum_all[static_cast<size_t>(lq) * B + bi]);
            const __m256 v_sc = _mm256_set1_ps(blk_scale[static_cast<size_t>(lq) * B + bi]);
            for (int r = 0; r < 4; ++r) {
                const int off = r * 8;
                __m256i vdb  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + off));
                __m256i vdz0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dz0 + off));
                __m256i vdz1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dz1 + off));
                __m256 vhsh = _mm256_loadu_ps(h_sh + off);
                __m256 vsub = _mm256_loadu_ps(sub_m + off);
                __m256 dv;
                if constexpr (COMPAND_MODE == 0) {
                    __m256i comb = _mm256_add_epi32(_mm256_add_epi32(vdb, _mm256_slli_epi32(vdz0, 1)), _mm256_slli_epi32(vdz1, 2));
                    dv = _mm256_add_ps(_mm256_mul_ps(vhsh, v_qs), _mm256_mul_ps(_mm256_cvtepi32_ps(comb), v_sc));
                } else {
                    __m256i bz0 = _mm256_add_epi32(vdb, _mm256_slli_epi32(vdz0, 1));
                    __m256 sum_f = _mm256_add_ps(_mm256_cvtepi32_ps(bz0), _mm256_mul_ps(_mm256_loadu_ps(hcz1 + off), _mm256_cvtepi32_ps(vdz1)));
                    dv = _mm256_add_ps(_mm256_mul_ps(vhsh, v_qs), _mm256_mul_ps(sum_f, v_sc));
                }
                __m256 term = _mm256_mul_ps(dv, vsub);
                if (bi == 0) {
                    _mm256_storeu_ps(out_acc[lq] + off, term);
                } else {
                    _mm256_storeu_ps(out_acc[lq] + off, _mm256_add_ps(_mm256_loadu_ps(out_acc[lq] + off), term));
                }
            }
        }
    }
}
#else
static inline void l5_mask_dot16_int18_sse42(
    const __m128i mbytes[4], const uint8_t* __restrict__ lut_blk, int32_t* __restrict__ out16
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i n0 = _mm_and_si128(mbytes[0], m0f), n1 = _mm_and_si128(_mm_srli_epi16(mbytes[0], 4), m0f);
    const __m128i n2 = _mm_and_si128(mbytes[1], m0f), n3 = _mm_and_si128(_mm_srli_epi16(mbytes[1], 4), m0f);
    const __m128i n4 = _mm_and_si128(mbytes[2], m0f), n5 = _mm_and_si128(_mm_srli_epi16(mbytes[2], 4), m0f);
    const __m128i n6 = _mm_and_si128(mbytes[3], m0f), n7 = _mm_and_si128(_mm_srli_epi16(mbytes[3], 4), m0f);
    auto sum4_plane = [&](int off, __m128i k0, __m128i k1, __m128i k2, __m128i k3, int nb_base) -> __m128i {
        return _mm_add_epi8(
            _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_blk + (nb_base+0)*48 + off)), k0),
                         _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_blk + (nb_base+1)*48 + off)), k1)),
            _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_blk + (nb_base+2)*48 + off)), k2),
                         _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_blk + (nb_base+3)*48 + off)), k3))
        );
    };
    const __m128i s0a = sum4_plane(0,  n0, n1, n2, n3, 0), s0b = sum4_plane(0,  n4, n5, n6, n7, 4);
    const __m128i s1a = sum4_plane(16, n0, n1, n2, n3, 0), s1b = sum4_plane(16, n4, n5, n6, n7, 4);
    const __m128i s2a = sum4_plane(32, n0, n1, n2, n3, 0), s2b = sum4_plane(32, n4, n5, n6, n7, 4);

    auto finish8 = [](int32_t* dst, __m128i x0, __m128i y0, __m128i x1, __m128i y1, __m128i x2, __m128i y2) {
        __m128i p0 = _mm_add_epi16(_mm_cvtepu8_epi16(x0), _mm_cvtepu8_epi16(y0));
        __m128i p1 = _mm_add_epi16(_mm_cvtepu8_epi16(x1), _mm_cvtepu8_epi16(y1));
        __m128i p2 = _mm_add_epi16(_mm_cvtepi8_epi16(x2), _mm_cvtepi8_epi16(y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0),
            _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(p2), 12), _mm_slli_epi32(_mm_cvtepu16_epi32(p1), 6)), _mm_cvtepu16_epi32(p0)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4),
            _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(p2, 8)), 12), _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p1, 8)), 6)), _mm_cvtepu16_epi32(_mm_srli_si128(p0, 8))));
    };
    finish8(out16 + 0, s0a, s0b, s1a, s1b, s2a, s2b);
    finish8(out16 + 8, _mm_srli_si128(s0a, 8), _mm_srli_si128(s0b, 8), _mm_srli_si128(s1a, 8), _mm_srli_si128(s1b, 8), _mm_srli_si128(s2a, 8), _mm_srli_si128(s2b, 8));
}

template <int COMPAND_MODE>
static FS_NOINLINE void l5_tile16_qgroup_int18_sse42(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, int d0, int valid, int N, int symmetric,
    int q_start, int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float out_acc[][16]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;
    const uint32_t* rows[16];
    for (int j = 0; j < 16; ++j) rows[j] = codes_u32 + static_cast<size_t>((j < valid) ? (d0 + j) : (N - 1)) * n_words;
    std::memset(out_acc, 0, static_cast<size_t>(q_cnt) * 16 * sizeof(float));

    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;
    alignas(16) uint32_t b_arr[16], z0_arr[16], z1_arr[16];
    alignas(16) float h_sh[16], sub_m[16], hcz1[16];
    alignas(16) int32_t db[16], dz0[16], dz1[16];

    for (int bi = 0; bi < B; ++bi) {
        const int ap_idx = 2 * B + (bi >> 1), ap_sh = (bi & 1) * 16;
        const int m4_idx = 2 * B + (B >> 1) + (bi >> 2), m_sh = (bi & 3) * 5;
        const int sg_sh = 20 + (((bi >> 1) & 1) * 6);
        const bool update_sg = ((bi & 1) == 0);
        for (int j = 0; j < 16; ++j) {
            const uint32_t* row = rows[j];
            const uint32_t w0 = row[bi], z1 = row[B + bi];
            const uint32_t a = (row[ap_idx] >> ap_sh) & 0xFFFFu;
            const uint32_t m4w = row[m4_idx], m = (m4w >> m_sh) & 31u;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            b_arr[j] = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            z0_arr[j] = z_lsb_31 | (z31 << 31);
            z1_arr[j] = z1;
            h_sh[j] = sh_base + static_cast<float>(w0 >> 31);
            if (update_sg) {
                const uint32_t sg6 = (m4w >> sg_sh) & 0x3Fu;
                sub_m[j] = subgain_lut[sg6];
                if constexpr (COMPAND_MODE != 0) hcz1[j] = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            }
        }
        __m128i bm[4], z0m[4], z1m[4];
        x86_deinterleave_16x4_u8(b_arr, bm);
        x86_deinterleave_16x4_u8(z0_arr, z0m);
        x86_deinterleave_16x4_u8(z1_arr, z1m);

        for (int lq = 0; lq < q_cnt; ++lq) {
            const int qi = q_start + lq;
            const uint8_t* lut_blk = lut_data + static_cast<size_t>(qi) * q_lut_stride + static_cast<size_t>(bi) * 384;
            l5_mask_dot16_int18_sse42(bm, lut_blk, db);
            l5_mask_dot16_int18_sse42(z0m, lut_blk, dz0);
            l5_mask_dot16_int18_sse42(z1m, lut_blk, dz1);
            const float qs = qsum_all[static_cast<size_t>(qi) * B + bi];
            const float sc = blk_scale[static_cast<size_t>(qi) * B + bi];
            for (int j = 0; j < 16; ++j) {
                float dv;
                if constexpr (COMPAND_MODE == 0) {
                    dv = (h_sh[j] * qs) + (static_cast<float>(db[j] + (dz0[j] * 2) + (dz1[j] * 4)) * sc);
                } else {
                    const float sum_f = static_cast<float>(db[j] + (dz0[j] * 2)) + (hcz1[j] * static_cast<float>(dz1[j]));
                    dv = (h_sh[j] * qs) + (sum_f * sc);
                }
                out_acc[lq][j] += dv * sub_m[j];
            }
        }
    }
}

template <int COMPAND_MODE>
static FS_NOINLINE void l5_tile16_qgroup_tokidx_int18_sse42(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, const int32_t* __restrict__ tok_idx, int symmetric,
    int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float (* __restrict__ out_acc)[16]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;
    const uint32_t* rows[16];
    for (int j = 0; j < 16; ++j) rows[j] = codes_u32 + static_cast<size_t>(tok_idx[j]) * n_words;

    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;
    alignas(16) uint32_t b_arr[16], z0_arr[16], z1_arr[16];
    alignas(16) float h_sh[16], sub_m[16], hcz1[16];
    alignas(16) int32_t db[16], dz0[16], dz1[16];

    for (int bi = 0; bi < B; ++bi) {
        const int ap_idx = 2 * B + (bi >> 1), ap_sh = (bi & 1) * 16;
        const int m4_idx = 2 * B + (B >> 1) + (bi >> 2), m_sh = (bi & 3) * 5;
        const int sg_sh = 20 + (((bi >> 1) & 1) * 6);
        const bool update_sg = ((bi & 1) == 0);
        for (int j = 0; j < 16; ++j) {
            const uint32_t* row = rows[j];
            const uint32_t w0 = row[bi], z1 = row[B + bi];
            const uint32_t a = (row[ap_idx] >> ap_sh) & 0xFFFFu;
            const uint32_t m4w = row[m4_idx], m = (m4w >> m_sh) & 31u;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            b_arr[j] = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            z0_arr[j] = z_lsb_31 | (z31 << 31);
            z1_arr[j] = z1;
            h_sh[j] = sh_base + static_cast<float>(w0 >> 31);
            if (update_sg) {
                const uint32_t sg6 = (m4w >> sg_sh) & 0x3Fu;
                sub_m[j] = subgain_lut[sg6];
                if constexpr (COMPAND_MODE != 0) hcz1[j] = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            }
        }
        __m128i bm[4], z0m[4], z1m[4];
        x86_deinterleave_16x4_u8(b_arr, bm);
        x86_deinterleave_16x4_u8(z0_arr, z0m);
        x86_deinterleave_16x4_u8(z1_arr, z1m);

        for (int lq = 0; lq < q_cnt; ++lq) {
            const uint8_t* lut_blk = lut_data + static_cast<size_t>(lq) * q_lut_stride + static_cast<size_t>(bi) * 384;
            l5_mask_dot16_int18_sse42(bm, lut_blk, db);
            l5_mask_dot16_int18_sse42(z0m, lut_blk, dz0);
            l5_mask_dot16_int18_sse42(z1m, lut_blk, dz1);
            const float qs = qsum_all[static_cast<size_t>(lq) * B + bi];
            const float sc = blk_scale[static_cast<size_t>(lq) * B + bi];
            for (int j = 0; j < 16; ++j) {
                float dv;
                if constexpr (COMPAND_MODE == 0) {
                    dv = (h_sh[j] * qs) + (static_cast<float>(db[j] + (dz0[j] * 2) + (dz1[j] * 4)) * sc);
                } else {
                    const float sum_f = static_cast<float>(db[j] + (dz0[j] * 2)) + (hcz1[j] * static_cast<float>(dz1[j]));
                    dv = (h_sh[j] * qs) + (sum_f * sc);
                }
                const float term = dv * sub_m[j];
                if (bi == 0) out_acc[lq][j] = term;
                else out_acc[lq][j] += term;
            }
        }
    }
}
#endif
#else
template <int COMPAND_MODE>
static void l5_tile16_qgroup_tokidx_int18_scalar(
    const uint32_t* __restrict__ codes_u32, int n_words, int B, const int32_t* __restrict__ tok_idx, int fill, int symmetric,
    int q_cnt,
    const uint8_t* __restrict__ lut_data, const float* __restrict__ blk_scale, const float* __restrict__ qsum_all,
    float (* __restrict__ out_acc)[16]
) {
    const L5VPackTables& tbl = get_l5_vpack_tables();
    const float* subgain_lut = (COMPAND_MODE == 0) ? tbl.subgain_none : ((COMPAND_MODE == 1) ? tbl.subgain_dg55 : tbl.subgain_dg65);
    const size_t q_lut_stride = static_cast<size_t>(B) * 384;
    const float sh_base = symmetric ? -0.5f : 7.0f;
    const float half_cz1_m0 = (COMPAND_MODE == 1) ? 2.75f : ((COMPAND_MODE == 2) ? 3.25f : 4.0f);
    const float half_cz1_m1 = (COMPAND_MODE == 0) ? 4.0f : 3.75f;

    for (int j = 0; j < fill; ++j) {
        const uint32_t* row = codes_u32 + static_cast<size_t>(tok_idx[j]) * n_words;
        for (int lq = 0; lq < q_cnt; ++lq) out_acc[lq][j] = 0.0f;
        for (int bi = 0; bi < B; ++bi) {
            const uint32_t w0 = row[bi];
            const uint32_t z1 = row[B + bi];
            const uint32_t ap = row[2 * B + (bi >> 1)];
            const uint32_t a = ((bi & 1) ? (ap >> 16) : ap) & 0xFFFFu;
            const uint32_t m4w = row[2 * B + (B >> 1) + (bi >> 2)];
            const uint32_t m = (m4w >> ((bi & 3) * 5)) & 31u;
            const uint32_t sg6 = (m4w >> (20 + (((bi >> 1) & 1) * 6))) & 0x3Fu;
            const uint32_t c_mask = tbl.rm_lo[a & 0xFFu] ^ tbl.rm_hi[a >> 8];
            const uint32_t u_m = tbl.u_tab[m];
            const uint32_t b_mask = c_mask ^ u_m;
            const uint32_t z_lsb_31 = w0 & 0x7FFFFFFFu;
            const uint32_t z31 = (fs_popcnt32(z_lsb_31) ^ fs_popcnt32(c_mask & u_m) ^ (tbl.p_mask >> m)) & 1u;
            const uint32_t z0_mask = z_lsb_31 | (z31 << 31);
            const float hsh = sh_base + static_cast<float>(w0 >> 31);
            const float sub = subgain_lut[sg6];
            const float hcz1 = ((sg6 & 0x20u) != 0u) ? half_cz1_m1 : half_cz1_m0;
            for (int lq = 0; lq < q_cnt; ++lq) {
                const uint8_t* lut_blk = lut_data + static_cast<size_t>(lq) * q_lut_stride + static_cast<size_t>(bi) * 384;
                const int32_t db  = l5_mask_dot1_int18_scalar(b_mask,  lut_blk);
                const int32_t dz0 = l5_mask_dot1_int18_scalar(z0_mask, lut_blk);
                const int32_t dz1 = l5_mask_dot1_int18_scalar(z1,      lut_blk);
                const float qs = qsum_all[static_cast<size_t>(lq) * B + bi];
                const float sc = blk_scale[static_cast<size_t>(lq) * B + bi];
                float dv;
                if constexpr (COMPAND_MODE == 0) {
                    dv = (hsh * qs) + (static_cast<float>(db + (dz0 * 2) + (dz1 * 4)) * sc);
                } else {
                    const float sum_f = static_cast<float>(db + (dz0 * 2)) + (hcz1 * static_cast<float>(dz1));
                    dv = (hsh * qs) + (sum_f * sc);
                }
                out_acc[lq][j] += dv * sub;
            }
        }
    }
}
#endif

template <int COMPAND_MODE>
static void l5_r4_scores_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    int Q, int N, int D, int symmetric, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0 || (D % 128) != 0) return;
    if (allow_bitset != nullptr && bitset_words <= 0) {
        for (int qi = 0; qi < Q; ++qi) {
            float* oq = out_scores + static_cast<size_t>(qi) * N;
            for (int i = 0; i < N; ++i) oq[i] = -1e30f;
        }
        return;
    }
    const int B = D / 32;
    const int n_words = (D / 128) * 11;
    [[maybe_unused]] const size_t q_lut_stride = static_cast<size_t>(B) * 384;
    const int workers = detect_worker_threads(max_threads);

#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    const int n_tiles = (N + TILE - 1) / TILE;
    // Cap LUT working set strictly below 1 MiB for any Q!
    constexpr int Q_CHUNK = 64;
    L5Lut18 lut;

    for (int q_base = 0; q_base < Q; q_base += Q_CHUNK) {
        const int q_cnt = fs_min(Q_CHUNK, Q - q_base);
        build_l5_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, lut);
        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(N) * static_cast<uint64_t>(B);
        const int n_tasks = (workers <= 1 || work < (1ULL << 17)) ? 1 : fs_min(workers, fs_max(1, n_tiles / 8));

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int t0 = static_cast<int>((static_cast<int64_t>(tid) * n_tiles) / n_tasks);
            const int t1 = static_cast<int>((static_cast<int64_t>(tid + 1) * n_tiles) / n_tasks);
            constexpr int SLAB = 64;
            for (int ts = t0; ts < t1; ts += SLAB) {
                const int te = fs_min(t1, ts + SLAB);
#if FS_ARM64 && FS_ENABLE_DOTPROD
                for (int qs = 0; qs < q_cnt; qs += 4) {
                    const int qc = fs_min(4, q_cnt - qs);
                    alignas(16) float acc_buf[4][16];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int lq = 0; lq < qc; ++lq) {
                                float* oq = out_scores + static_cast<size_t>(q_base + qs + lq) * N + d0;
                                for (int j = 0; j < valid; ++j) oq[j] = -1e30f;
                            }
                            continue;
                        }
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            for (int j = 0; j < valid; ++j) {
                                const int id = d0 + j;
                                if ((mask & (1u << j)) == 0u) {
                                    for (int lq = 0; lq < qc; ++lq) out_scores[static_cast<size_t>(q_base + qs + lq) * N + id] = -1e30f;
                                } else {
                                    const uint32_t* row = codes_u32 + static_cast<size_t>(id) * n_words;
                                    const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                                    const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                                    for (int lq = 0; lq < qc; ++lq) {
                                        const int qi = qs + lq;
                                        out_scores[static_cast<size_t>(q_base + qi) * N + id] = l5_doc1_int18_scalar<COMPAND_MODE>(
                                            row, B, symmetric,
                                            lut.data.data() + static_cast<size_t>(qi) * q_lut_stride,
                                            lut.blk_scale.data() + static_cast<size_t>(qi) * B,
                                            lut.qsum.data() + static_cast<size_t>(qi) * B,
                                            q_const[q_base + qi], sc, bi
                                        );
                                    }
                                }
                            }
                            continue;
                        }
                        l5_tile16_qgroup_int18_neon<COMPAND_MODE>(
                            codes_u32, n_words, B, d0, valid, N, symmetric,
                            qs, qc, lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
                        );
                        float sc_arr[16], bi_arr[16];
                        for (int j = 0; j < valid; ++j) {
                            sc_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                            bi_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                        }
                        for (int lq = 0; lq < qc; ++lq) {
                            const int qi = q_base + qs + lq;
                            const float qcv = q_const[qi];
                            const float bs0 = lut.blk_scale[static_cast<size_t>(qs + lq) * B];
                            float* oq = out_scores + static_cast<size_t>(qi) * N + d0;
                            for (int j = 0; j < valid; ++j) {
                                if ((mask & (1u << j)) == 0u) oq[j] = -1e30f;
                                else oq[j] = l5_finalize_score(acc_buf[lq][j], qcv, sc_arr[j], bi_arr[j], bs0);
                            }
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_AVX2
                for (int qs = 0; qs < q_cnt; qs += 4) {
                    const int qc = fs_min(4, q_cnt - qs);
                    alignas(32) float acc_buf[4][32];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 32, valid = fs_min(32, N - d0);
                        const uint32_t mask = bitset_tile32_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int lq = 0; lq < qc; ++lq) {
                                float* oq = out_scores + static_cast<size_t>(q_base + qs + lq) * N + d0;
                                for (int j = 0; j < valid; ++j) oq[j] = -1e30f;
                            }
                            continue;
                        }
                        l5_tile32_qgroup_int18_avx2<COMPAND_MODE>(
                            codes_u32, n_words, B, d0, valid, N, symmetric,
                            qs, qc, lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
                        );
                        float sc_arr[32], bi_arr[32];
                        for (int j = 0; j < valid; ++j) {
                            sc_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                            bi_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                        }
                        for (int lq = 0; lq < qc; ++lq) {
                            const int qi = q_base + qs + lq;
                            const float qcv = q_const[qi];
                            const float bs0 = lut.blk_scale[static_cast<size_t>(qs + lq) * B];
                            float* oq = out_scores + static_cast<size_t>(qi) * N + d0;
                            for (int j = 0; j < valid; ++j) {
                                if ((mask & (1u << j)) == 0u) oq[j] = -1e30f;
                                else oq[j] = l5_finalize_score(acc_buf[lq][j], qcv, sc_arr[j], bi_arr[j], bs0);
                            }
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_SSE42
                for (int qs = 0; qs < q_cnt; qs += 4) {
                    const int qc = fs_min(4, q_cnt - qs);
                    alignas(16) float acc_buf[4][16];
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int lq = 0; lq < qc; ++lq) {
                                float* oq = out_scores + static_cast<size_t>(q_base + qs + lq) * N + d0;
                                for (int j = 0; j < valid; ++j) oq[j] = -1e30f;
                            }
                            continue;
                        }
                        l5_tile16_qgroup_int18_sse42<COMPAND_MODE>(
                            codes_u32, n_words, B, d0, valid, N, symmetric,
                            qs, qc, lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
                        );
                        float sc_arr[16], bi_arr[16];
                        for (int j = 0; j < valid; ++j) {
                            sc_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 0]);
                            bi_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(d0 + j) * 2 + 1]);
                        }
                        for (int lq = 0; lq < qc; ++lq) {
                            const int qi = q_base + qs + lq;
                            const float qcv = q_const[qi];
                            const float bs0 = lut.blk_scale[static_cast<size_t>(qs + lq) * B];
                            float* oq = out_scores + static_cast<size_t>(qi) * N + d0;
                            for (int j = 0; j < valid; ++j) {
                                if ((mask & (1u << j)) == 0u) oq[j] = -1e30f;
                                else oq[j] = l5_finalize_score(acc_buf[lq][j], qcv, sc_arr[j], bi_arr[j], bs0);
                            }
                        }
                    }
                }
#else
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* lptr = lut.data.data() + static_cast<size_t>(lq) * q_lut_stride;
                    const float* sptr = lut.blk_scale.data() + static_cast<size_t>(lq) * B;
                    const float* qptr = lut.qsum.data() + static_cast<size_t>(lq) * B;
                    const float qcv = q_const[q_base + lq];
                    float* oq = out_scores + static_cast<size_t>(q_base + lq) * N;
                    for (int t = ts; t < te; ++t) {
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
                        if (mask == 0u) {
                            for (int j = 0; j < valid; ++j) oq[d0 + j] = -1e30f;
                            continue;
                        }
                        for (int j = 0; j < valid; ++j) {
                            const int id = d0 + j;
                            if ((mask & (1u << j)) == 0u) oq[id] = -1e30f;
                            else {
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                                oq[id] = l5_doc1_int18_scalar<COMPAND_MODE>(
                                    codes_u32 + static_cast<size_t>(id) * n_words, B, symmetric,
                                    lptr, sptr, qptr, qcv, sc, bi
                                );
                            }
                        }
                    }
                }
#endif
            }
        });
    }
}

template <int COMPAND_MODE>
static void l5_r4_topk_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    int Q, int N, int D, int symmetric, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
    };
    if (N <= 0 || D <= 0 || (D % 128) != 0 || (allow_bitset != nullptr && bitset_words <= 0)) {
        fill_empty();
        return;
    }

    const int eff_k = fs_min(top_k, N);
    const int B = D / 32;
    const int n_words = (D / 128) * 11;
    [[maybe_unused]] const size_t q_lut_stride = static_cast<size_t>(B) * 384;
    const int workers = detect_worker_threads(max_threads);

#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    const int n_tiles = (N + TILE - 1) / TILE;

    FsVec<int32_t> active_tiles;
    FsVec<uint32_t> active_masks;
    int scan_tiles = n_tiles;
    if (allow_bitset != nullptr) {
        active_tiles.reserve(static_cast<size_t>(n_tiles));
        active_masks.reserve(static_cast<size_t>(n_tiles));
        for (int t = 0; t < n_tiles; ++t) {
            const int d0 = t * TILE;
            const int valid = fs_min(TILE, N - d0);
            const uint32_t mask = (TILE == 32)
                ? bitset_tile32_mask(allow_bitset, bitset_words, d0, valid)
                : bitset_tile16_mask(allow_bitset, bitset_words, d0, valid);
            if (mask == 0u) continue;
            active_tiles.push_back(t);
            active_masks.push_back(mask);
        }
        scan_tiles = static_cast<int>(active_tiles.size());
        if (scan_tiles == 0) { fill_empty(); return; }
    }

    constexpr int Q_CHUNK = 64;
    L5Lut18 lut;
    for (int q_base = 0; q_base < Q; q_base += Q_CHUNK) {
        const int q_cnt = fs_min(Q_CHUNK, Q - q_base);
        build_l5_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, lut);
        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(scan_tiles) * static_cast<uint64_t>(TILE) * static_cast<uint64_t>(B);
        const int n_tasks = (workers <= 1 || work < (1ULL << 17)) ? 1 : fs_min(workers, fs_max(1, scan_tiles / 8));

        FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * static_cast<size_t>(q_cnt) * static_cast<size_t>(eff_k));
        FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * static_cast<size_t>(q_cnt), 0);

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int s0 = static_cast<int>((static_cast<int64_t>(tid) * scan_tiles) / n_tasks);
            const int s1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_tiles) / n_tasks);
            ScoreId* tbuf = flat_heaps.data() + (static_cast<size_t>(tid) * static_cast<size_t>(q_cnt)) * static_cast<size_t>(eff_k);
            int* tsz = heap_sizes.data() + static_cast<size_t>(tid) * static_cast<size_t>(q_cnt);
            FsVec<FlatTopK> heaps(static_cast<size_t>(q_cnt));
            for (int lq = 0; lq < q_cnt; ++lq) heaps[lq].init(tbuf + static_cast<size_t>(lq) * eff_k, eff_k);
            if (s0 >= s1) return;

            constexpr int SLAB = 64;
            for (int ss = s0; ss < s1; ss += SLAB) {
                const int se = fs_min(s1, ss + SLAB);
#if FS_ARM64 && FS_ENABLE_DOTPROD
                for (int qs = 0; qs < q_cnt; qs += 4) {
                    const int qc = fs_min(4, q_cnt - qs);
                    alignas(16) float acc_buf[4][16];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        if (allow_bitset != nullptr && fs_popcnt32(mask) <= 2u) {
                            uint32_t m = mask;
                            while (m != 0u) {
                                const int j = ctz64(static_cast<uint64_t>(m));
                                m &= (m - 1u);
                                const int id = d0 + j;
                                const uint32_t* row = codes_u32 + static_cast<size_t>(id) * n_words;
                                const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                                const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                                for (int lq = 0; lq < qc; ++lq) {
                                    const int qi = qs + lq;
                                    const float v = l5_doc1_int18_scalar<COMPAND_MODE>(
                                        row, B, symmetric,
                                        lut.data.data() + static_cast<size_t>(qi) * q_lut_stride,
                                        lut.blk_scale.data() + static_cast<size_t>(qi) * B,
                                        lut.qsum.data() + static_cast<size_t>(qi) * B,
                                        q_const[q_base + qi], sc, bi
                                    );
                                    FlatTopK& h = heaps[qi];
                                    if (!std::isnan(v) && (h.size < h.cap || v > h.thresh)) h.push(v, id);
                                }
                            }
                            continue;
                        }
                        l5_tile16_qgroup_int18_neon<COMPAND_MODE>(
                            codes_u32, n_words, B, d0, valid, N, symmetric,
                            qs, qc, lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
                        );
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            for (int lq = 0; lq < qc; ++lq) {
                                const int qi = qs + lq;
                                const float bs0 = lut.blk_scale[static_cast<size_t>(qi) * B];
                                const float v = l5_finalize_score(acc_buf[lq][j], q_const[q_base + qi], sc, bi, bs0);
                                FlatTopK& h = heaps[qi];
                                if (!std::isnan(v) && (h.size < h.cap || v > h.thresh)) h.push(v, id);
                            }
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_AVX2
                for (int qs = 0; qs < q_cnt; qs += 4) {
                    const int qc = fs_min(4, q_cnt - qs);
                    alignas(32) float acc_buf[4][32];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 32, valid = fs_min(32, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 32) ? 0xFFFFFFFFu : ((1u << valid) - 1u));
                        l5_tile32_qgroup_int18_avx2<COMPAND_MODE>(
                            codes_u32, n_words, B, d0, valid, N, symmetric,
                            qs, qc, lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
                        );
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            for (int lq = 0; lq < qc; ++lq) {
                                const int qi = qs + lq;
                                const float bs0 = lut.blk_scale[static_cast<size_t>(qi) * B];
                                const float v = l5_finalize_score(acc_buf[lq][j], q_const[q_base + qi], sc, bi, bs0);
                                FlatTopK& h = heaps[qi];
                                if (!std::isnan(v) && (h.size < h.cap || v > h.thresh)) h.push(v, id);
                            }
                        }
                    }
                }
#elif FS_X86_64 && FS_ENABLE_SSE42
                for (int qs = 0; qs < q_cnt; qs += 4) {
                    const int qc = fs_min(4, q_cnt - qs);
                    alignas(16) float acc_buf[4][16];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        const uint32_t mask = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        l5_tile16_qgroup_int18_sse42<COMPAND_MODE>(
                            codes_u32, n_words, B, d0, valid, N, symmetric,
                            qs, qc, lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
                        );
                        uint32_t m = mask;
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            for (int lq = 0; lq < qc; ++lq) {
                                const int qi = qs + lq;
                                const float bs0 = lut.blk_scale[static_cast<size_t>(qi) * B];
                                const float v = l5_finalize_score(acc_buf[lq][j], q_const[q_base + qi], sc, bi, bs0);
                                FlatTopK& h = heaps[qi];
                                if (!std::isnan(v) && (h.size < h.cap || v > h.thresh)) h.push(v, id);
                            }
                        }
                    }
                }
#else
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const uint8_t* lptr = lut.data.data() + static_cast<size_t>(lq) * q_lut_stride;
                    const float* sptr = lut.blk_scale.data() + static_cast<size_t>(lq) * B;
                    const float* qptr = lut.qsum.data() + static_cast<size_t>(lq) * B;
                    const float qcv = q_const[q_base + lq];
                    FlatTopK& h = heaps[lq];
                    for (int si = ss; si < se; ++si) {
                        const int t = (allow_bitset != nullptr) ? active_tiles[si] : si;
                        const int d0 = t * 16, valid = fs_min(16, N - d0);
                        uint32_t m = (allow_bitset != nullptr) ? active_masks[si] : ((valid >= 16) ? 0xFFFFu : ((1u << valid) - 1u));
                        while (m != 0u) {
                            const int j = ctz64(static_cast<uint64_t>(m));
                            m &= (m - 1u);
                            const int id = d0 + j;
                            const float sc = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 0]);
                            const float bi = fp16_bits_to_f32(sb_u16[static_cast<size_t>(id) * 2 + 1]);
                            const float v = l5_doc1_int18_scalar<COMPAND_MODE>(
                                codes_u32 + static_cast<size_t>(id) * n_words, B, symmetric,
                                lptr, sptr, qptr, qcv, sc, bi
                            );
                            if (!std::isnan(v) && (h.size < h.cap || v > h.thresh)) h.push(v, id);
                        }
                    }
                }
#endif
            }
            for (int lq = 0; lq < q_cnt; ++lq) tsz[lq] = heaps[lq].size;
        });

        FsVec<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks) * static_cast<size_t>(eff_k));
        for (int lq = 0; lq < q_cnt; ++lq) {
            merged.clear();
            for (int tid = 0; tid < n_tasks; ++tid) {
                const size_t slot = static_cast<size_t>(tid) * static_cast<size_t>(q_cnt) + static_cast<size_t>(lq);
                const int sz = heap_sizes[slot];
                const ScoreId* src = flat_heaps.data() + slot * static_cast<size_t>(eff_k);
                merged.append(src, static_cast<size_t>(sz));
            }
            const int qi = q_base + lq;
            topk_finalize_buf(
                merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                out_indices + static_cast<size_t>(qi) * top_k,
                out_scores  + static_cast<size_t>(qi) * top_k
            );
        }
    }
}

template <int COMPAND_MODE>
static inline void l5_r4_maxsim_scan_slice(
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    const int32_t* __restrict__ doc_offsets,
    int n_words, int B, int symmetric,
    const L5Lut18& lut, const float* __restrict__ q_const_chunk, int q_cnt, int q_base, int agg_mode,
    bool has_filter, const FsVec<int32_t>& active_docs,
    int i0, int i1,
    float* __restrict__ out_target, bool target_indexed_by_doc, int item_base_offset
) {
#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    constexpr int L5_Q_CHUNK = 32;
    alignas(32) float acc_buf[L5_Q_CHUNK][TILE];
    FsVec<float> carry_max(static_cast<size_t>(q_cnt));
    float sc_arr[TILE], bi_arr[TILE];
    int32_t tile_tok[TILE];
    MaxSimTileSpan spans[TILE];

    auto doc_of = [&](int item_idx) -> int {
        return has_filter ? active_docs[static_cast<size_t>(item_idx)] : item_idx;
    };
    auto write_empty = [&](int item_idx) {
        const int idx = target_indexed_by_doc ? doc_of(item_idx) : (item_idx - item_base_offset);
        out_target[idx] = -1e30f;
    };
    auto write_chunk_val = [&](int item_idx, float chunk_val) {
        const int idx = target_indexed_by_doc ? doc_of(item_idx) : (item_idx - item_base_offset);
        if (q_base == 0) {
            out_target[idx] = chunk_val;
        } else if (agg_mode == 2) {
            if (std::isnan(chunk_val) || chunk_val > out_target[idx]) out_target[idx] = chunk_val;
        } else {
            out_target[idx] += chunk_val;
        }
    };

    int cur_item = i0;
    int cur_tok = 0, cur_end = 0;

    while (cur_item < i1) {
        int n_spans = 0;
        int fill = 0;
        while (fill < TILE && cur_item < i1) {
            const int d = doc_of(cur_item);
            const int t0 = doc_offsets[d], t1 = doc_offsets[d + 1];
            if (cur_tok >= cur_end) {
                if (t1 <= t0) {
                    write_empty(cur_item);
                    ++cur_item;
                    continue;
                }
                cur_tok = t0;
                cur_end = t1;
            }
            const bool starts = (cur_tok == t0);
            const int take = fs_min(TILE - fill, cur_end - cur_tok);
            for (int k = 0; k < take; ++k) tile_tok[fill + k] = cur_tok + k;
            const int lane_s = fill;
            fill += take;
            cur_tok += take;
            const bool ends = (cur_tok == cur_end);
            spans[n_spans++] = MaxSimTileSpan{cur_item, lane_s, fill, starts, ends};
            if (ends) {
                ++cur_item;
                cur_tok = 0;
                cur_end = 0;
            }
        }
        if (fill == 0) break;
        const int32_t pad_tok = tile_tok[fill - 1];
        for (int k = fill; k < TILE; ++k) tile_tok[k] = pad_tok;

#if FS_ARM64 && FS_ENABLE_DOTPROD
        l5_tile16_qgroup_tokidx_int18_neon<COMPAND_MODE>(
            codes_u32, n_words, B, tile_tok, symmetric, q_cnt,
            lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
        );
#elif FS_X86_64 && FS_ENABLE_AVX2
        l5_tile32_qgroup_tokidx_int18_avx2<COMPAND_MODE>(
            codes_u32, n_words, B, tile_tok, symmetric, q_cnt,
            lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
        );
#elif FS_X86_64 && FS_ENABLE_SSE42
        l5_tile16_qgroup_tokidx_int18_sse42<COMPAND_MODE>(
            codes_u32, n_words, B, tile_tok, symmetric, q_cnt,
            lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
        );
#else
        l5_tile16_qgroup_tokidx_int18_scalar<COMPAND_MODE>(
            codes_u32, n_words, B, tile_tok, fill, symmetric, q_cnt,
            lut.data.data(), lut.blk_scale.data(), lut.qsum.data(), acc_buf
        );
#endif

        for (int j = 0; j < fill; ++j) {
            const int tok = tile_tok[j];
            sc_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(tok) * 2 + 0]);
            bi_arr[j] = fp16_bits_to_f32(sb_u16[static_cast<size_t>(tok) * 2 + 1]);
        }

        for (int s = 0; s < n_spans; ++s) {
            const MaxSimTileSpan& sp = spans[s];
            if (sp.starts_doc && sp.ends_doc) {
                float chunk_val = 0.0f;
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float qcv = q_const_chunk[lq];
                    const float bs0 = lut.blk_scale[static_cast<size_t>(lq) * B];
                    const float* aq = acc_buf[lq];
                    float mx = l5_finalize_score(aq[sp.lane_start], qcv, sc_arr[sp.lane_start], bi_arr[sp.lane_start], bs0);
                    for (int j = sp.lane_start + 1; j < sp.lane_end; ++j) {
                        const float v = l5_finalize_score(aq[j], qcv, sc_arr[j], bi_arr[j], bs0);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    if (agg_mode == 2) {
                        if (lq == 0 || std::isnan(mx) || mx > chunk_val) chunk_val = mx;
                    } else {
                        chunk_val += mx;
                    }
                }
                write_chunk_val(sp.item_idx, chunk_val);
            } else if (sp.starts_doc) {
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float qcv = q_const_chunk[lq];
                    const float bs0 = lut.blk_scale[static_cast<size_t>(lq) * B];
                    const float* aq = acc_buf[lq];
                    float mx = l5_finalize_score(aq[sp.lane_start], qcv, sc_arr[sp.lane_start], bi_arr[sp.lane_start], bs0);
                    for (int j = sp.lane_start + 1; j < sp.lane_end; ++j) {
                        const float v = l5_finalize_score(aq[j], qcv, sc_arr[j], bi_arr[j], bs0);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    carry_max[lq] = mx;
                }
            } else if (!sp.ends_doc) {
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float qcv = q_const_chunk[lq];
                    const float bs0 = lut.blk_scale[static_cast<size_t>(lq) * B];
                    const float* aq = acc_buf[lq];
                    float mx = carry_max[lq];
                    for (int j = sp.lane_start; j < sp.lane_end; ++j) {
                        const float v = l5_finalize_score(aq[j], qcv, sc_arr[j], bi_arr[j], bs0);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    carry_max[lq] = mx;
                }
            } else {
                float chunk_val = 0.0f;
                for (int lq = 0; lq < q_cnt; ++lq) {
                    const float qcv = q_const_chunk[lq];
                    const float bs0 = lut.blk_scale[static_cast<size_t>(lq) * B];
                    const float* aq = acc_buf[lq];
                    float mx = carry_max[lq];
                    for (int j = sp.lane_start; j < sp.lane_end; ++j) {
                        const float v = l5_finalize_score(aq[j], qcv, sc_arr[j], bi_arr[j], bs0);
                        if (std::isnan(v) || v > mx) mx = v;
                    }
                    if (agg_mode == 2) {
                        if (lq == 0 || std::isnan(mx) || mx > chunk_val) chunk_val = mx;
                    } else {
                        chunk_val += mx;
                    }
                }
                write_chunk_val(sp.item_idx, chunk_val);
            }
        }
    }
}

template <int COMPAND_MODE>
static void l5_r4_maxsim_scores_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    if (N_docs <= 0) return;
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);
    FsVec<int32_t> active_docs;
    if (has_filter) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        build_maxsim_active_docs(N_docs, allow_bitset, bitset_words, doc_ids, n_selected_docs, active_docs);
        if (active_docs.empty()) return;
    }
    if (Q_toks <= 0) {
        if (has_filter) {
            for (size_t i = 0; i < active_docs.size(); ++i) {
                const int d = active_docs[i];
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        } else {
            for (int d = 0; d < N_docs; ++d) {
                out_doc_scores[d] = (doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            }
        }
        return;
    }
    const int N_toks = doc_offsets[N_docs];
    if (N_toks <= 0 || D <= 0 || (D % 128) != 0) {
        for (int d = 0; d < N_docs; ++d) out_doc_scores[d] = -1e30f;
        return;
    }

    const int B = D / 32;
    const int n_words = (D / 128) * 11;
    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    int64_t active_toks = has_filter ? 0 : static_cast<int64_t>(N_toks);
    if (has_filter) {
        for (int i = 0; i < n_items; ++i) {
            const int d = active_docs[static_cast<size_t>(i)];
            active_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
    }
    if (active_toks <= 0) {
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            out_doc_scores[d] = -1e30f;
        }
        return;
    }

    const int workers = detect_worker_threads(max_threads);
#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    constexpr int L5_Q_CHUNK = 32;
    L5Lut18 lut;

    for (int q_base = 0; q_base < Q_toks; q_base += L5_Q_CHUNK) {
        const int q_cnt = fs_min(L5_Q_CHUNK, Q_toks - q_base);
        build_l5_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, lut);
        const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(active_toks) * static_cast<uint64_t>(B);
        const int max_by_toks = fs_max(1, static_cast<int>(active_toks / (TILE * 8)));
        const int n_tasks = (workers <= 1 || work < (1ULL << 17)) ? 1 : fs_min(workers, fs_min(max_by_toks, fs_max(1, n_items)));
        FsVec<int> splits;
        build_token_balanced_splits(has_filter, active_docs, doc_offsets, N_docs, n_tasks, splits);

        parallel_for_chunks(n_tasks, [&](int tid) {
            const int i0 = splits[tid], i1 = splits[tid + 1];
            if (i0 >= i1) return;
            l5_r4_maxsim_scan_slice<COMPAND_MODE>(
                codes_u32, sb_u16, doc_offsets, n_words, B, symmetric,
                lut, q_const + q_base, q_cnt, q_base, agg_mode,
                has_filter, active_docs, i0, i1, out_doc_scores, true, 0
            );
        });
    }

    if (agg_mode == 1) {
        const float denom = static_cast<float>(Q_toks);
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            if (doc_offsets[d + 1] > doc_offsets[d]) {
                out_doc_scores[d] = out_doc_scores[d] / denom;
            }
        }
    }
}

template <int COMPAND_MODE>
static void l5_r4_maxsim_topk_impl(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ sb_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int top_k, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int k = 0; k < top_k; ++k) { out_indices[k] = -1; out_scores[k] = -1e30f; }
    };
    if (N_docs <= 0 || D <= 0 || (D % 128) != 0) { fill_empty(); return; }
    const bool has_filter = (allow_bitset != nullptr || doc_ids != nullptr);
    FsVec<int32_t> active_docs;
    if (has_filter) {
        build_maxsim_active_docs(N_docs, allow_bitset, bitset_words, doc_ids, n_selected_docs, active_docs);
        if (active_docs.empty()) { fill_empty(); return; }
    }
    const int n_items = has_filter ? static_cast<int>(active_docs.size()) : N_docs;
    const int eff_k = fs_min(top_k, n_items);
    const int N_toks = doc_offsets[N_docs];

    if (Q_toks <= 0 || N_toks <= 0) {
        FsVec<ScoreId> heap;
        heap.reserve(static_cast<size_t>(eff_k));
        for (int i = 0; i < n_items; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            const float sc = (Q_toks <= 0 && doc_offsets[d + 1] > doc_offsets[d]) ? 0.0f : -1e30f;
            topk_push(heap, eff_k, sc, d);
        }
        topk_finalize(heap, eff_k, top_k, out_indices, out_scores);
        return;
    }

    const int B = D / 32;
    const int n_words = (D / 128) * 11;
    const int workers = detect_worker_threads(max_threads);

#if FS_X86_64 && FS_ENABLE_AVX2
    constexpr int TILE = 32;
#else
    constexpr int TILE = 16;
#endif
    constexpr int L5_Q_CHUNK = 32;
    constexpr int DOC_SLAB = 65536;
    L5Lut18 lut;
    FsVec<ScoreId> global_heap;
    global_heap.reserve(static_cast<size_t>(eff_k));
    FsVec<float> slab_scores;

    for (int slab_start = 0; slab_start < n_items; slab_start += DOC_SLAB) {
        const int slab_end = fs_min(n_items, slab_start + DOC_SLAB);
        const int slab_n = slab_end - slab_start;
        slab_scores.resize(static_cast<size_t>(slab_n));

        int64_t slab_toks = 0;
        for (int i = slab_start; i < slab_end; ++i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
            slab_toks += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
        }
        if (slab_toks <= 0) {
            for (int i = slab_start; i < slab_end; ++i) {
                const int d = has_filter ? active_docs[static_cast<size_t>(i)] : i;
                topk_push(global_heap, eff_k, -1e30f, d);
            }
            continue;
        }

        for (int q_base = 0; q_base < Q_toks; q_base += L5_Q_CHUNK) {
            const int q_cnt = fs_min(L5_Q_CHUNK, Q_toks - q_base);
            build_l5_lut18(q_c_rot + static_cast<size_t>(q_base) * D, q_cnt, D, lut);
            const uint64_t work = static_cast<uint64_t>(q_cnt) * static_cast<uint64_t>(slab_toks) * static_cast<uint64_t>(B);
            const int max_by_toks = fs_max(1, static_cast<int>(slab_toks / (TILE * 8)));
            const int n_tasks = (workers <= 1 || work < (1ULL << 17)) ? 1 : fs_min(workers, fs_min(max_by_toks, fs_max(1, slab_n)));

            FsVec<int> splits(static_cast<size_t>(n_tasks + 1));
            splits[0] = slab_start;
            splits[static_cast<size_t>(n_tasks)] = slab_end;
            if (n_tasks > 1) {
                int64_t acc = 0;
                int cur = slab_start;
                for (int t = 1; t < n_tasks; ++t) {
                    const int64_t target = (static_cast<int64_t>(t) * slab_toks) / n_tasks;
                    while (cur < slab_end && acc < target) {
                        const int d = has_filter ? active_docs[static_cast<size_t>(cur)] : cur;
                        acc += static_cast<int64_t>(fs_max(0, doc_offsets[d + 1] - doc_offsets[d]));
                        ++cur;
                    }
                    splits[t] = fs_max(splits[t - 1], fs_min(cur, slab_end));
                }
            }

            parallel_for_chunks(n_tasks, [&](int tid) {
                const int i0 = splits[tid], i1 = splits[tid + 1];
                if (i0 >= i1) return;
                l5_r4_maxsim_scan_slice<COMPAND_MODE>(
                    codes_u32, sb_u16, doc_offsets, n_words, B, symmetric,
                    lut, q_const + q_base, q_cnt, q_base, agg_mode,
                    has_filter, active_docs, i0, i1, slab_scores.data(), false, slab_start
                );
            });
        }

        const float denom = static_cast<float>(Q_toks);
        for (int local_i = 0; local_i < slab_n; ++local_i) {
            const int d = has_filter ? active_docs[static_cast<size_t>(slab_start + local_i)] : (slab_start + local_i);
            float sc = slab_scores[static_cast<size_t>(local_i)];
            if (agg_mode == 1 && doc_offsets[d + 1] > doc_offsets[d]) sc = sc / denom;
            if (!std::isnan(sc)) topk_push(global_heap, eff_k, sc, d);
        }
    }
    topk_finalize(global_heap, eff_k, top_k, out_indices, out_scores);
}

} // namespace

extern "C" {

FS_API void FS_EXPORT(int8_scores)(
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
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<float> d_sc(static_cast<size_t>(N));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    convert_fp16_array_to_f32(d_sc_u16, N, d_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_i8_vnni_bias(q_i8 + static_cast<size_t>(qi) * D, D);
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(fs_max(1, D));
    if (workers <= 1 || work < (16ULL << 20)) {
        score_int8_q_tile_slab(q_i8, q_sc.data(), q_bias.data(), d_i8, d_sc.data(), Q, 0, Q, 0, N, N, D, out_scores);
        return;
    }

    if (Q >= workers * 2) {
        const int n_tasks = fs_min(workers, (Q + 3) / 4);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q_blocks = (Q + 3) / 4;
            const int b0 = (tid * q_blocks) / n_tasks;
            const int b1 = ((tid + 1) * q_blocks) / n_tasks;
            const int q0 = b0 * 4;
            const int q1 = fs_min(Q, b1 * 4);
            if (q0 < q1) {
                score_int8_q_tile_slab(q_i8, q_sc.data(), q_bias.data(), d_i8, d_sc.data(), Q, q0, q1, 0, N, N, D, out_scores);
            }
        });
    } else {
        const int n_tasks = fs_min(workers, fs_max(1, N / 1024));
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int d0 = static_cast<int>((static_cast<int64_t>(tid) * N) / n_tasks);
            const int d1 = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_tasks);
            if (d0 < d1) {
                score_int8_q_tile_slab(q_i8, q_sc.data(), q_bias.data(), d_i8, d_sc.data(), Q, 0, Q, d0, d1, N, D, out_scores);
            }
        });
    }
}

FS_API void FS_EXPORT(int8_topk_filtered)(
    const int8_t* __restrict__ q_i8,
    const uint16_t* __restrict__ q_sc_u16,
    const int8_t* __restrict__ d_i8,
    const uint16_t* __restrict__ d_sc_u16,
    int Q,
    int N,
    int D,
    int top_k,
    int max_threads,
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (N <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    const int eff_k = fs_min(top_k, N);
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<float> d_sc(static_cast<size_t>(N));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    convert_fp16_array_to_f32(d_sc_u16, N, d_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_i8_vnni_bias(q_i8 + static_cast<size_t>(qi) * D, D);
    }

    FsVec<int32_t> allowed_docs;
    int scan_n = N;
    if (allow_bitset != nullptr) {
        const int max_words = fs_min(bitset_words, (N + 63) >> 6);
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                allowed_docs.push_back(base + b);
            }
        }
        scan_n = static_cast<int>(allowed_docs.size());
        if (scan_n == 0) { fill_empty(); return; }
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(fs_max(1, D));

    auto run_range = [&](int q0, int q1, int s0, int s1, ScoreId* dest_buf, int* dest_sz, int q_base_out, int do_finalize) {
        FsVec<ScoreId> local_buf;
        if (dest_buf == nullptr) local_buf.resize(static_cast<size_t>(4) * eff_k);

        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            FlatTopK h0, h1, h2, h3;
            if (dest_buf != nullptr) {
                h0.init(dest_buf + static_cast<size_t>(qi - q_base_out + 0) * eff_k, eff_k);
                h1.init(dest_buf + static_cast<size_t>(qi - q_base_out + 1) * eff_k, eff_k);
                h2.init(dest_buf + static_cast<size_t>(qi - q_base_out + 2) * eff_k, eff_k);
                h3.init(dest_buf + static_cast<size_t>(qi - q_base_out + 3) * eff_k, eff_k);
            } else {
                h0.init(local_buf.data() + static_cast<size_t>(0) * eff_k, eff_k);
                h1.init(local_buf.data() + static_cast<size_t>(1) * eff_k, eff_k);
                h2.init(local_buf.data() + static_cast<size_t>(2) * eff_k, eff_k);
                h3.init(local_buf.data() + static_cast<size_t>(3) * eff_k, eff_k);
            }
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_sc[qi + 0], qs1 = q_sc[qi + 1];
            const float qs2 = q_sc[qi + 2], qs3 = q_sc[qi + 3];
            const int32_t qb0 = q_bias[qi + 0], qb1 = q_bias[qi + 1];
            const int32_t qb2 = q_bias[qi + 2], qb3 = q_bias[qi + 3];
            if (allow_bitset == nullptr) {
                int di = s0;
#if FS_ARM64 && FS_ENABLE_I8MM
                for (; di + 2 <= s1; di += 2) {
                    int32_t d0_4[4], d1_4[4];
                    dot_i8_4q_2d_i8mm(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, d_i8 + static_cast<size_t>(di + 1) * D, D, d0_4, d1_4);
                    const float ds0 = d_sc[di], ds1 = d_sc[di + 1];
                    h0.push(static_cast<float>(d0_4[0]) * (qs0 * ds0), di);
                    h1.push(static_cast<float>(d0_4[1]) * (qs1 * ds0), di);
                    h2.push(static_cast<float>(d0_4[2]) * (qs2 * ds0), di);
                    h3.push(static_cast<float>(d0_4[3]) * (qs3 * ds0), di);
                    h0.push(static_cast<float>(d1_4[0]) * (qs0 * ds1), di + 1);
                    h1.push(static_cast<float>(d1_4[1]) * (qs1 * ds1), di + 1);
                    h2.push(static_cast<float>(d1_4[2]) * (qs2 * ds1), di + 1);
                    h3.push(static_cast<float>(d1_4[3]) * (qs3 * ds1), di + 1);
                }
#endif
                for (; di < s1; ++di) {
                    int32_t d4[4];
                    dot_i8_4q_1d_qbias(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, D, qb0, qb1, qb2, qb3, d4);
                    const float ds = d_sc[di];
                    h0.push(static_cast<float>(d4[0]) * (qs0 * ds), di);
                    h1.push(static_cast<float>(d4[1]) * (qs1 * ds), di);
                    h2.push(static_cast<float>(d4[2]) * (qs2 * ds), di);
                    h3.push(static_cast<float>(d4[3]) * (qs3 * ds), di);
                }
            } else {
                int si = s0;
#if FS_ARM64 && FS_ENABLE_I8MM
                for (; si + 2 <= s1; si += 2) {
                    const int di0 = allowed_docs[si], di1 = allowed_docs[si + 1];
                    int32_t d0_4[4], d1_4[4];
                    dot_i8_4q_2d_i8mm(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di0) * D, d_i8 + static_cast<size_t>(di1) * D, D, d0_4, d1_4);
                    const float ds0 = d_sc[di0], ds1 = d_sc[di1];
                    h0.push(static_cast<float>(d0_4[0]) * (qs0 * ds0), di0);
                    h1.push(static_cast<float>(d0_4[1]) * (qs1 * ds0), di0);
                    h2.push(static_cast<float>(d0_4[2]) * (qs2 * ds0), di0);
                    h3.push(static_cast<float>(d0_4[3]) * (qs3 * ds0), di0);
                    h0.push(static_cast<float>(d1_4[0]) * (qs0 * ds1), di1);
                    h1.push(static_cast<float>(d1_4[1]) * (qs1 * ds1), di1);
                    h2.push(static_cast<float>(d1_4[2]) * (qs2 * ds1), di1);
                    h3.push(static_cast<float>(d1_4[3]) * (qs3 * ds1), di1);
                }
#endif
                for (; si < s1; ++si) {
                    const int di = allowed_docs[si];
                    int32_t d4[4];
                    dot_i8_4q_1d_qbias(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(di) * D, D, qb0, qb1, qb2, qb3, d4);
                    const float ds = d_sc[di];
                    h0.push(static_cast<float>(d4[0]) * (qs0 * ds), di);
                    h1.push(static_cast<float>(d4[1]) * (qs1 * ds), di);
                    h2.push(static_cast<float>(d4[2]) * (qs2 * ds), di);
                    h3.push(static_cast<float>(d4[3]) * (qs3 * ds), di);
                }
            }
            if (do_finalize) {
                topk_finalize_buf(h0.data, h0.size, eff_k, top_k, out_indices + static_cast<size_t>(qi + 0) * top_k, out_scores + static_cast<size_t>(qi + 0) * top_k);
                topk_finalize_buf(h1.data, h1.size, eff_k, top_k, out_indices + static_cast<size_t>(qi + 1) * top_k, out_scores + static_cast<size_t>(qi + 1) * top_k);
                topk_finalize_buf(h2.data, h2.size, eff_k, top_k, out_indices + static_cast<size_t>(qi + 2) * top_k, out_scores + static_cast<size_t>(qi + 2) * top_k);
                topk_finalize_buf(h3.data, h3.size, eff_k, top_k, out_indices + static_cast<size_t>(qi + 3) * top_k, out_scores + static_cast<size_t>(qi + 3) * top_k);
            } else if (dest_sz != nullptr) {
                dest_sz[qi - q_base_out + 0] = h0.size;
                dest_sz[qi - q_base_out + 1] = h1.size;
                dest_sz[qi - q_base_out + 2] = h2.size;
                dest_sz[qi - q_base_out + 3] = h3.size;
            }
        }
        for (; qi < q1; ++qi) {
            FlatTopK h;
            if (dest_buf != nullptr) h.init(dest_buf + static_cast<size_t>(qi - q_base_out) * eff_k, eff_k);
            else h.init(local_buf.data(), eff_k);
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qs = q_sc[qi];
            const int32_t qb = q_bias[qi];
            if (allow_bitset == nullptr) {
                for (int di = s0; di < s1; ++di) {
                    float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D, D, qb)) * (qs * d_sc[di]);
                    h.push(sc, di);
                }
            } else {
                for (int si = s0; si < s1; ++si) {
                    const int di = allowed_docs[si];
                    float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D, D, qb)) * (qs * d_sc[di]);
                    h.push(sc, di);
                }
            }
            if (do_finalize) {
                topk_finalize_buf(h.data, h.size, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            } else if (dest_sz != nullptr) {
                dest_sz[qi - q_base_out] = h.size;
            }
        }
    };

    if (workers <= 1 || work < (8ULL << 20)) {
        run_range(0, Q, 0, scan_n, nullptr, nullptr, 0, 1);
        return;
    }

    if (Q >= workers * 2) {
        const int n_tasks = fs_min(workers, (Q + 3) / 4);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q_blocks = (Q + 3) / 4;
            const int b0 = (tid * q_blocks) / n_tasks;
            const int b1 = ((tid + 1) * q_blocks) / n_tasks;
            const int q0 = b0 * 4;
            const int q1 = fs_min(Q, b1 * 4);
            if (q0 < q1) run_range(q0, q1, 0, scan_n, nullptr, nullptr, 0, 1);
        });
        return;
    }

    const int n_tasks = fs_min(workers, fs_max(1, scan_n / 2048));
    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int s0 = static_cast<int>((static_cast<int64_t>(tid) * scan_n) / n_tasks);
        const int s1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_n) / n_tasks);
        run_range(0, Q, s0, s1, flat_heaps.data() + static_cast<size_t>(tid) * Q * eff_k, heap_sizes.data() + static_cast<size_t>(tid) * Q, 0, 0);
    });

    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid * Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid * Q + qi) * eff_k;
            merged.append(src, static_cast<size_t>(sz));
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    }
}

FS_API void FS_EXPORT(int8_topk)(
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
    FS_EXPORT(int8_topk_filtered)(q_i8, q_sc_u16, d_i8, d_sc_u16, Q, N, D, top_k, max_threads, nullptr, 0, out_indices, out_scores);
}

FS_API void FS_EXPORT(binary_topr_rerank_int8_filtered)(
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
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (N <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    FsVec<int32_t> allowed_docs;
    int scan_n = N;
    if (allow_bitset != nullptr) {
        const int max_words = fs_min(bitset_words, (N + 63) >> 6);
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                allowed_docs.push_back(base + b);
            }
        }
        scan_n = static_cast<int>(allowed_docs.size());
        if (scan_n == 0) { fill_empty(); return; }
    }

    const int eff_r = fs_min(fs_max(top_k, top_r), scan_n);
    const int eff_k = fs_min(top_k, eff_r);
    if (eff_r >= scan_n) {
        FS_EXPORT(int8_topk_filtered)(q_i8, q_sc_u16, d_i8, d_sc_u16, Q, N, D_rerank, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
        return;
    }

    const int hist_len = fs_max(1, n_bytes * 8) + 1;
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<float> d_sc(static_cast<size_t>(N));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    convert_fp16_array_to_f32(d_sc_u16, N, d_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_i8_vnni_bias(q_i8 + static_cast<size_t>(qi) * D_rerank, D_rerank);
    }

    const int workers = detect_worker_threads(max_threads);

    auto run_single_query = [&](int qi, FsVec<uint32_t>& dists, FsVec<int>& hist, FsVec<ScoreId>& cand_heap) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D_rerank;
        const float qs = q_sc[qi];
        const int32_t qbias = q_bias[qi];

        cand_heap.clear();
        hist.fill(0);
        if (allow_bitset == nullptr) {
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
                    float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank, qbias)) * (qs * d_sc[di]);
                    topk_push(cand_heap, eff_k, sc, di);
                } else if (d == cut_u && rem_eq > 0) {
                    --rem_eq;
                    float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank, qbias)) * (qs * d_sc[di]);
                    topk_push(cand_heap, eff_k, sc, di);
                }
            }
        } else {
            for (int si = 0; si < scan_n; ++si) {
                const int di = allowed_docs[si];
                uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(di) * n_bytes, n_bytes);
                dists[si] = d;
                hist[d] += 1;
            }
            int rem_eq = 0;
            const uint32_t cut_u = static_cast<uint32_t>(find_hist_cutoff(hist.data(), hist_len, eff_r, rem_eq));
            for (int si = 0; si < scan_n; ++si) {
                uint32_t d = dists[si];
                if (d < cut_u || (d == cut_u && rem_eq > 0)) {
                    if (d == cut_u) --rem_eq;
                    const int di = allowed_docs[si];
                    float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank, qbias)) * (qs * d_sc[di]);
                    topk_push(cand_heap, eff_k, sc, di);
                }
            }
        }
        topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    };

    if (workers <= 1 || (static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(fs_max(1, n_bytes))) < (2ULL << 20)) {
        FsVec<uint32_t> dists(static_cast<size_t>(scan_n));
        FsVec<int> hist(static_cast<size_t>(hist_len));
        FsVec<ScoreId> cand_heap;
        cand_heap.reserve(static_cast<size_t>(eff_k));
        for (int qi = 0; qi < Q; ++qi) run_single_query(qi, dists, hist, cand_heap);
        return;
    }

    if (Q >= workers) {
        const int n_tasks = fs_min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks;
            const int q1 = ((tid + 1) * Q) / n_tasks;
            FsVec<uint32_t> dists(static_cast<size_t>(scan_n));
            FsVec<int> hist(static_cast<size_t>(hist_len));
            FsVec<ScoreId> cand_heap;
            cand_heap.reserve(static_cast<size_t>(eff_k));
            for (int qi = q0; qi < q1; ++qi) run_single_query(qi, dists, hist, cand_heap);
        });
        return;
    }

    const int n_tasks = fs_min(workers, fs_max(1, scan_n / 4096));
    FsVec<uint32_t> dists(static_cast<size_t>(scan_n));
    FsVec<int> shard_hists(static_cast<size_t>(n_tasks * hist_len));
    FsVec<int> merged_hist(static_cast<size_t>(hist_len));
    FsVec<int32_t> short_ids(static_cast<size_t>(eff_r));
    FsVec<ScoreId> cand_heap;
    cand_heap.reserve(static_cast<size_t>(eff_k));

    for (int qi = 0; qi < Q; ++qi) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D_rerank;
        const float qs = q_sc[qi];
        const int32_t qbias = q_bias[qi];

        shard_hists.fill(0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int s0 = static_cast<int>((static_cast<int64_t>(tid) * scan_n) / n_tasks);
            const int s1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_n) / n_tasks);
            int* h = shard_hists.data() + static_cast<size_t>(tid) * hist_len;
            if (allow_bitset == nullptr) {
                for (int di = s0; di < s1; ++di) {
                    uint32_t dist = hamming_distance(qb, d_bits + static_cast<size_t>(di) * n_bytes, n_bytes);
                    dists[di] = dist;
                    h[dist] += 1;
                }
            } else {
                for (int si = s0; si < s1; ++si) {
                    const int di = allowed_docs[si];
                    uint32_t dist = hamming_distance(qb, d_bits + static_cast<size_t>(di) * n_bytes, n_bytes);
                    dists[si] = dist;
                    h[dist] += 1;
                }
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
        for (int si = 0; si < scan_n; ++si) {
            uint32_t d = dists[si];
            if (d < cut_u) {
                short_ids[gathered++] = (allow_bitset == nullptr) ? si : allowed_docs[si];
            } else if (d == cut_u && rem_eq > 0) {
                --rem_eq;
                short_ids[gathered++] = (allow_bitset == nullptr) ? si : allowed_docs[si];
            }
        }
        cand_heap.clear();
        for (int r = 0; r < gathered; ++r) {
            int32_t di = short_ids[r];
            float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(di) * D_rerank, D_rerank, qbias)) * (qs * d_sc[di]);
            topk_push(cand_heap, eff_k, sc, di);
        }
        topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    }
}

FS_API void FS_EXPORT(binary_topr_rerank_int8)(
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
    FS_EXPORT(binary_topr_rerank_int8_filtered)(
        q_bits, q_i8, q_sc_u16, d_bits, d_i8, d_sc_u16, Q, N, n_bytes, D_rerank, top_r, top_k, max_threads, nullptr, 0, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(int8_doc_topk_filtered)(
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
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (num_docs <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    const int eff_k = fs_min(top_k, num_docs);
    const int W = doc_offsets[num_docs];
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<float> d_sc(static_cast<size_t>(W));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    convert_fp16_array_to_f32(d_sc_u16, W, d_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_i8_vnni_bias(q_i8 + static_cast<size_t>(qi) * D, D);
    }

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) {
        int nw = doc_offsets[doc + 1] - doc_offsets[doc];
        if (nw > max_win_doc) max_win_doc = nw;
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(fs_max(1, W)) * static_cast<uint64_t>(fs_max(1, D));

    auto eval_docs_q_range = [&](int doc_start, int doc_end, int q0, int q1, ScoreId* out_buf, int* out_sz) {
        FsVec<float> win_buf(static_cast<size_t>(4) * max_win_doc);

        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_sc[qi + 0], qs1 = q_sc[qi + 1];
            const float qs2 = q_sc[qi + 2], qs3 = q_sc[qi + 3];
            const int32_t qb0 = q_bias[qi + 0], qb1 = q_bias[qi + 1];
            const int32_t qb2 = q_bias[qi + 2], qb3 = q_bias[qi + 3];
            FlatTopK h0, h1, h2, h3;
            h0.init(out_buf + static_cast<size_t>(qi + 0) * eff_k, eff_k);
            h1.init(out_buf + static_cast<size_t>(qi + 1) * eff_k, eff_k);
            h2.init(out_buf + static_cast<size_t>(qi + 2) * eff_k, eff_k);
            h3.init(out_buf + static_cast<size_t>(qi + 3) * eff_k, eff_k);

            for (int doc = doc_start; doc < doc_end; ++doc) {
                if (allow_bitset != nullptr && !bitset_allows_doc(allow_bitset, bitset_words, doc)) continue;
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1], nw = w1 - w0;
                if (nw <= 0) {
                    h0.push(-1e30f, doc); h1.push(-1e30f, doc);
                    h2.push(-1e30f, doc); h3.push(-1e30f, doc);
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
                        m0 = fs_max(m0, fs_max(static_cast<float>(d0_4[0]) * (qs0 * ds0), static_cast<float>(d1_4[0]) * (qs0 * ds1)));
                        m1 = fs_max(m1, fs_max(static_cast<float>(d0_4[1]) * (qs1 * ds0), static_cast<float>(d1_4[1]) * (qs1 * ds1)));
                        m2 = fs_max(m2, fs_max(static_cast<float>(d0_4[2]) * (qs2 * ds0), static_cast<float>(d1_4[2]) * (qs2 * ds1)));
                        m3 = fs_max(m3, fs_max(static_cast<float>(d0_4[3]) * (qs3 * ds0), static_cast<float>(d1_4[3]) * (qs3 * ds1)));
                    }
#endif
                    for (; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_i8_4q_1d_qbias(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, D, qb0, qb1, qb2, qb3, d4);
                        const float ds = d_sc[wi];
                        m0 = fs_max(m0, static_cast<float>(d4[0]) * (qs0 * ds));
                        m1 = fs_max(m1, static_cast<float>(d4[1]) * (qs1 * ds));
                        m2 = fs_max(m2, static_cast<float>(d4[2]) * (qs2 * ds));
                        m3 = fs_max(m3, static_cast<float>(d4[3]) * (qs3 * ds));
                    }
                    h0.push(m0, doc); h1.push(m1, doc); h2.push(m2, doc); h3.push(m3, doc);
                } else {
                    float* wb0 = win_buf.data() + static_cast<size_t>(0) * max_win_doc;
                    float* wb1 = win_buf.data() + static_cast<size_t>(1) * max_win_doc;
                    float* wb2 = win_buf.data() + static_cast<size_t>(2) * max_win_doc;
                    float* wb3 = win_buf.data() + static_cast<size_t>(3) * max_win_doc;
                    for (int wi = w0; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_i8_4q_1d_qbias(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, D, qb0, qb1, qb2, qb3, d4);
                        const float ds = d_sc[wi];
                        const int loc = wi - w0;
                        wb0[loc] = static_cast<float>(d4[0]) * (qs0 * ds);
                        wb1[loc] = static_cast<float>(d4[1]) * (qs1 * ds);
                        wb2[loc] = static_cast<float>(d4[2]) * (qs2 * ds);
                        wb3[loc] = static_cast<float>(d4[3]) * (qs3 * ds);
                    }
                    h0.push(reduce_window_scores(wb0, nw, agg_mode, hybrid_alpha), doc);
                    h1.push(reduce_window_scores(wb1, nw, agg_mode, hybrid_alpha), doc);
                    h2.push(reduce_window_scores(wb2, nw, agg_mode, hybrid_alpha), doc);
                    h3.push(reduce_window_scores(wb3, nw, agg_mode, hybrid_alpha), doc);
                }
            }
            out_sz[qi + 0] = h0.size; out_sz[qi + 1] = h1.size;
            out_sz[qi + 2] = h2.size; out_sz[qi + 3] = h3.size;
        }
        for (; qi < q1; ++qi) {
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qs = q_sc[qi];
            const int32_t qb = q_bias[qi];
            FlatTopK h;
            h.init(out_buf + static_cast<size_t>(qi) * eff_k, eff_k);
            float* wb0 = win_buf.data();
            for (int doc = doc_start; doc < doc_end; ++doc) {
                if (allow_bitset != nullptr && !bitset_allows_doc(allow_bitset, bitset_words, doc)) continue;
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1], nw = w1 - w0;
                if (nw <= 0) { h.push(-1e30f, doc); continue; }
                if (agg_mode == 0) {
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(wi) * D, D, qb)) * (qs * d_sc[wi]);
                        if (sc > mx) mx = sc;
                    }
                    h.push(mx, doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        wb0[wi - w0] = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(wi) * D, D, qb)) * (qs * d_sc[wi]);
                    }
                    h.push(reduce_window_scores(wb0, nw, agg_mode, hybrid_alpha), doc);
                }
            }
            out_sz[qi] = h.size;
        }
    };

    if (workers <= 1 || work < (8ULL << 20)) {
        FsVec<ScoreId> flat(static_cast<size_t>(Q) * eff_k);
        FsVec<int> sz(static_cast<size_t>(Q), 0);
        eval_docs_q_range(0, num_docs, 0, Q, flat.data(), sz.data());
        for (int qi = 0; qi < Q; ++qi) {
            topk_finalize_buf(flat.data() + static_cast<size_t>(qi) * eff_k, sz[qi], eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
        }
        return;
    }

    if (Q >= workers * 2) {
        const int n_tasks = fs_min(workers, (Q + 3) / 4);
        FsVec<ScoreId> flat(static_cast<size_t>(Q) * eff_k);
        FsVec<int> sz(static_cast<size_t>(Q), 0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q_blocks = (Q + 3) / 4;
            const int b0 = (tid * q_blocks) / n_tasks;
            const int b1 = ((tid + 1) * q_blocks) / n_tasks;
            const int q0 = b0 * 4;
            const int q1 = fs_min(Q, b1 * 4);
            if (q0 < q1) eval_docs_q_range(0, num_docs, q0, q1, flat.data(), sz.data());
        });
        for (int qi = 0; qi < Q; ++qi) {
            topk_finalize_buf(flat.data() + static_cast<size_t>(qi) * eff_k, sz[qi], eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
        }
        return;
    }

    const int n_tasks = fs_min(workers, fs_max(1, num_docs / 256));
    FsVec<int> doc_splits(static_cast<size_t>(n_tasks + 1), 0);
    doc_splits[n_tasks] = num_docs;
    for (int t = 1; t < n_tasks; ++t) {
        const int target_w = static_cast<int>((static_cast<int64_t>(t) * W) / n_tasks);
        const int32_t* it = fs_lower_bound_i32(doc_offsets, doc_offsets + num_docs + 1, target_w);
        int pos = static_cast<int>(it - doc_offsets);
        doc_splits[t] = fs_max(doc_splits[t - 1], fs_min(pos, num_docs));
    }

    FsVec<ScoreId> partial_buf(static_cast<size_t>(n_tasks) * Q * eff_k);
    FsVec<int> partial_sz(static_cast<size_t>(n_tasks) * Q, 0);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = doc_splits[tid], d1 = doc_splits[tid + 1];
        if (d0 < d1) {
            eval_docs_q_range(d0, d1, 0, Q, partial_buf.data() + static_cast<size_t>(tid) * Q * eff_k, partial_sz.data() + static_cast<size_t>(tid) * Q);
        }
    });

    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int s = partial_sz[static_cast<size_t>(tid * Q + qi)];
            const ScoreId* src = partial_buf.data() + static_cast<size_t>(tid * Q + qi) * eff_k;
            merged.append(src, static_cast<size_t>(s));
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    }
}

FS_API void FS_EXPORT(int8_doc_topk)(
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
    FS_EXPORT(int8_doc_topk_filtered)(
        q_i8, q_sc_u16, d_i8, d_sc_u16, doc_offsets, Q, num_docs, D, agg_mode, hybrid_alpha, top_k, max_threads, nullptr, 0, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(binary_doc_rerank_int8_filtered)(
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
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (num_docs <= 0 || num_windows <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    FsVec<int32_t> active_wins;
    int scan_wins = num_windows;
    if (allow_bitset != nullptr) {
        active_wins.reserve(static_cast<size_t>(num_windows));
        for (int wi = 0; wi < num_windows; ++wi) {
            const int32_t doc = window_to_doc[wi];
            if (doc >= 0 && doc < num_docs && bitset_allows_doc(allow_bitset, bitset_words, doc)) {
                active_wins.push_back(wi);
            }
        }
        scan_wins = static_cast<int>(active_wins.size());
        if (scan_wins == 0) { fill_empty(); return; }
    }

    const int eff_wr = fs_min(fs_max(1, win_top_r), scan_wins);
    const int eff_k = fs_min(top_k, num_docs);
    const int hist_len = fs_max(1, n_bytes * 8) + 1;

    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<float> d_sc(static_cast<size_t>(num_windows));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    convert_fp16_array_to_f32(d_sc_u16, num_windows, d_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_i8_vnni_bias(q_i8 + static_cast<size_t>(qi) * D_rerank, D_rerank);
    }

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) {
        int nw = doc_offsets[doc + 1] - doc_offsets[doc];
        if (nw > max_win_doc) max_win_doc = nw;
    }
    const int workers = detect_worker_threads(max_threads);

    auto score_shortlisted_docs = [&](int qi, const FsVec<uint32_t>& dists, int cutoff_dist, int rem_eq, FsVec<uint8_t>& seen_doc, FsVec<int32_t>& cand_docs, FsVec<float>& win_buf, FsVec<ScoreId>& cand_heap) {
        const uint32_t cut_u = static_cast<uint32_t>(cutoff_dist);
        cand_docs.clear();
        for (int si = 0; si < scan_wins; ++si) {
            uint32_t d = dists[si];
            bool take = (d < cut_u);
            if (!take && d == cut_u && rem_eq > 0) { --rem_eq; take = true; }
            if (take) {
                const int wi = (allow_bitset == nullptr) ? si : active_wins[si];
                int32_t doc = window_to_doc[wi];
                if (doc >= 0 && doc < num_docs && !seen_doc[doc]) {
                    seen_doc[doc] = 1u;
                    cand_docs.push_back(doc);
                }
            }
        }
        const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D_rerank;
        const float qs = q_sc[qi];
        const int32_t qbias = q_bias[qi];
        cand_heap.clear();
        for (size_t ci = 0; ci < cand_docs.size(); ++ci) {
            int32_t doc = cand_docs[ci];
            seen_doc[doc] = 0u;
            const int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1], nw = w1 - w0;
            if (nw <= 0) {
                topk_push(cand_heap, eff_k, -1e30f, doc);
                continue;
            }
            if (agg_mode == 0) {
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(wi) * D_rerank, D_rerank, qbias)) * (qs * d_sc[wi]);
                    if (sc > mx) mx = sc;
                }
                topk_push(cand_heap, eff_k, mx, doc);
            } else {
                for (int wi = w0; wi < w1; ++wi) {
                    win_buf[wi - w0] = static_cast<float>(dot_i8_1_qbias(qr, d_i8 + static_cast<size_t>(wi) * D_rerank, D_rerank, qbias)) * (qs * d_sc[wi]);
                }
                topk_push(cand_heap, eff_k, reduce_window_scores(win_buf.data(), nw, agg_mode, hybrid_alpha), doc);
            }
        }
        topk_finalize(cand_heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    };

    if (workers <= 1 || (static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_wins) * static_cast<uint64_t>(fs_max(1, n_bytes))) < (2ULL << 20)) {
        FsVec<uint32_t> dists(static_cast<size_t>(scan_wins));
        FsVec<int> hist(static_cast<size_t>(hist_len));
        FsVec<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
        FsVec<int32_t> cand_docs;
        FsVec<float> win_buf(static_cast<size_t>(max_win_doc));
        FsVec<ScoreId> cand_heap;
        cand_docs.reserve(static_cast<size_t>(eff_wr));
        cand_heap.reserve(static_cast<size_t>(eff_k));
        for (int qi = 0; qi < Q; ++qi) {
            const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
            hist.fill(0);
            for (int si = 0; si < scan_wins; ++si) {
                const int wi = (allow_bitset == nullptr) ? si : active_wins[si];
                uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                dists[si] = d;
                hist[d] += 1;
            }
            int rem_eq = 0;
            int cut = find_hist_cutoff(hist.data(), hist_len, eff_wr, rem_eq);
            score_shortlisted_docs(qi, dists, cut, rem_eq, seen_doc, cand_docs, win_buf, cand_heap);
        }
        return;
    }

    if (Q >= workers) {
        const int n_tasks = fs_min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks;
            const int q1 = ((tid + 1) * Q) / n_tasks;
            FsVec<uint32_t> dists(static_cast<size_t>(scan_wins));
            FsVec<int> hist(static_cast<size_t>(hist_len));
            FsVec<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
            FsVec<int32_t> cand_docs;
            FsVec<float> win_buf(static_cast<size_t>(max_win_doc));
            FsVec<ScoreId> cand_heap;
            cand_docs.reserve(static_cast<size_t>(eff_wr));
            cand_heap.reserve(static_cast<size_t>(eff_k));
            for (int qi = q0; qi < q1; ++qi) {
                const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
                hist.fill(0);
                for (int si = 0; si < scan_wins; ++si) {
                    const int wi = (allow_bitset == nullptr) ? si : active_wins[si];
                    uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                    dists[si] = d;
                    hist[d] += 1;
                }
                int rem_eq = 0;
                int cut = find_hist_cutoff(hist.data(), hist_len, eff_wr, rem_eq);
                score_shortlisted_docs(qi, dists, cut, rem_eq, seen_doc, cand_docs, win_buf, cand_heap);
            }
        });
        return;
    }

    const int n_tasks = fs_min(workers, fs_max(1, scan_wins / 4096));
    FsVec<uint32_t> dists(static_cast<size_t>(scan_wins));
    FsVec<int> shard_hists(static_cast<size_t>(n_tasks * hist_len));
    FsVec<int> merged_hist(static_cast<size_t>(hist_len));
    FsVec<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
    FsVec<int32_t> cand_docs;
    FsVec<float> win_buf(static_cast<size_t>(max_win_doc));
    FsVec<ScoreId> cand_heap;
    cand_docs.reserve(static_cast<size_t>(eff_wr));
    cand_heap.reserve(static_cast<size_t>(eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes;
        shard_hists.fill(0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int s0 = static_cast<int>((static_cast<int64_t>(tid) * scan_wins) / n_tasks);
            const int s1 = static_cast<int>((static_cast<int64_t>(tid + 1) * scan_wins) / n_tasks);
            int* h = shard_hists.data() + static_cast<size_t>(tid) * hist_len;
            for (int si = s0; si < s1; ++si) {
                const int wi = (allow_bitset == nullptr) ? si : active_wins[si];
                uint32_t d = hamming_distance(qb, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                dists[si] = d;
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

FS_API void FS_EXPORT(binary_doc_rerank_int8)(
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
    FS_EXPORT(binary_doc_rerank_int8_filtered)(
        q_bits, q_i8, q_sc_u16, d_bits, d_i8, d_sc_u16, doc_offsets, window_to_doc,
        Q, num_docs, num_windows, n_bytes, D_rerank, win_top_r, agg_mode, hybrid_alpha, top_k, max_threads,
        nullptr, 0, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(rht_transform)(
    const float* __restrict__ in_f32, int N, int D, uint64_t seed, int inverse, int max_threads,
    float* __restrict__ out_f32
) {
    if (N <= 0 || D <= 0) return;
    const int blk = resolve_rht_block_size(D);
    if (blk <= 1) { if (in_f32 != out_f32) std::memcpy(out_f32, in_f32, static_cast<size_t>(N)*D*sizeof(float)); return; }
    FsVec<float> r1(static_cast<size_t>(D)), r2(static_cast<size_t>(D));
    make_rht_signs(D, seed, r1.data(), r2.data());
    const int workers = detect_worker_threads(max_threads);
    const int n_tasks = (workers <= 1 || static_cast<uint64_t>(N)*D < (1ULL << 17)) ? 1 : fs_min(workers, fs_max(1, N / 64));
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int r0 = (tid * N) / n_tasks, r1_i = ((tid + 1) * N) / n_tasks;
        FsVec<float> tmp(static_cast<size_t>(D));
        for (int row = r0; row < r1_i; ++row) {
            const float* s = in_f32 + static_cast<size_t>(row) * D;
            float* d = out_f32 + static_cast<size_t>(row) * D;
            if (inverse) rht_inverse_row(s, r1.data(), r2.data(), D, blk, tmp.data(), d);
            else rht_forward_row(s, r1.data(), r2.data(), D, blk, tmp.data(), d);
        }
    });
}

FS_API void FS_EXPORT(pq4d_c16_pack_blocks)(
    const uint8_t* __restrict__ codes_u8, int N, int n_bytes, int max_threads, uint8_t* __restrict__ packed_blocks
) {
    if (N <= 0 || n_bytes <= 0) return;
    const int n_blocks = (N + 31) / 32;
    const size_t blk_stride = static_cast<size_t>(n_bytes) * 32;
    const int workers = detect_worker_threads(max_threads);
    const int n_tasks = (workers <= 1 || static_cast<uint64_t>(N)*n_bytes < (1ULL << 19)) ? 1 : fs_min(workers, fs_max(1, n_blocks / 16));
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
#elif FS_X86_64 && FS_ENABLE_SSE42
                for (; m + 16 <= n_bytes; m += 16) {
                    x86_transpose_16x16_u8(codes_u8 + static_cast<size_t>(d_base)*n_bytes + m, static_cast<size_t>(n_bytes), dst + static_cast<size_t>(m)*32, 32);
                    x86_transpose_16x16_u8(codes_u8 + static_cast<size_t>(d_base+16)*n_bytes + m, static_cast<size_t>(n_bytes), dst + static_cast<size_t>(m)*32 + 16, 32);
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

FS_API void FS_EXPORT(pq4d_c16_scores)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint16_t* __restrict__ scale_bias_u16, int Q, int N, int D, int lut_bits, int max_threads,
    float* __restrict__ out_scores
) {
    if (lut_bits == 21 && D <= 8192) pq4d_c16_scores_int21_impl(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
    else if (lut_bits == 6) pq4d_c16_scores_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
    else if (lut_bits == 7) pq4d_c16_scores_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
    else pq4d_c16_scores_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, scale_bias_u16, Q, N, D, max_threads, out_scores);
}

FS_API void FS_EXPORT(pq4d_c16_topk_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, int Q, int N, int D, int top_k, int lut_bits, int polish_extra, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ block_ids, int n_selected_blocks,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (lut_bits == 6) {
        pq4d_c16_topk_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, Q, N, D, top_k, polish_extra, max_threads, allow_bitset, bitset_words, block_ids, n_selected_blocks, out_indices, out_scores);
    } else if (lut_bits == 7) {
        pq4d_c16_topk_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, Q, N, D, top_k, polish_extra, max_threads, allow_bitset, bitset_words, block_ids, n_selected_blocks, out_indices, out_scores);
    } else {
        pq4d_c16_topk_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, Q, N, D, top_k, polish_extra, max_threads, allow_bitset, bitset_words, block_ids, n_selected_blocks, out_indices, out_scores);
    }
}

FS_API void FS_EXPORT(pq4d_c16_topk)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, int Q, int N, int D, int top_k, int lut_bits, int polish_extra, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(pq4d_c16_topk_filtered)(
        q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16,
        Q, N, D, top_k, lut_bits, polish_extra, max_threads, nullptr, 0, nullptr, 0, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(pq4d_c16_maxsim_scores_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int lut_bits, int polish_top_r, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    if (lut_bits == 6) {
        pq4d_c16_maxsim_scores_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, polish_top_r, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores);
    } else if (lut_bits == 7) {
        pq4d_c16_maxsim_scores_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, polish_top_r, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores);
    } else {
        pq4d_c16_maxsim_scores_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, polish_top_r, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores);
    }
}

FS_API void FS_EXPORT(pq4d_c16_maxsim_scores)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int lut_bits, int polish_top_r, int max_threads,
    float* __restrict__ out_doc_scores
) {
    FS_EXPORT(pq4d_c16_maxsim_scores_filtered)(
        q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets,
        Q_toks, N_docs, D, lut_bits, polish_top_r, max_threads, nullptr, 0, nullptr, 0, out_doc_scores
    );
}

FS_API void FS_EXPORT(pq4d_c16_maxsim_topk_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const float* __restrict__ codebook_f32, const uint8_t* __restrict__ packed_blocks,
    const uint8_t* __restrict__ raw_codes_u8,
    const uint16_t* __restrict__ scale_bias_u16, const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int top_k, int lut_bits, int polish_top_r, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (lut_bits == 6) {
        pq4d_c16_maxsim_topk_impl<6>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, top_k, polish_top_r, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores);
    } else if (lut_bits == 7) {
        pq4d_c16_maxsim_topk_impl<7>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, top_k, polish_top_r, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores);
    } else {
        pq4d_c16_maxsim_topk_impl<8>(q_c_rot, q_const, codebook_f32, packed_blocks, raw_codes_u8, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, top_k, polish_top_r, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores);
    }
}

FS_API void FS_EXPORT(gw1b_4bq_scores)(
    const uint8_t* __restrict__ q_planes_u8, const float* __restrict__ q_delta, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int max_threads, float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    const int n_bytes = D / 8;
    const float scale_c = static_cast<float>(std::sqrt(FS_PI / 2.0) / std::sqrt(static_cast<double>(D)));
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : fs_min(workers, fs_max(1, N / 1024));
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        constexpr int D_SLAB = 4096;
        for (int ds = d0; ds < d1; ds += D_SLAB) {
            const int de = fs_min(d1, ds + D_SLAB);
            for (int qi = 0; qi < Q; ++qi) {
                const uint8_t* qb = q_planes_u8 + static_cast<size_t>(qi)*4*n_bytes;
                const float qm = scale_c * q_delta[qi], qc = q_const[qi];
                float* out_q = out_scores + static_cast<size_t>(qi)*N;
                for (int di = ds; di < de; ++di) {
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    if (d_rn < 0.0f) {
                        out_q[di] = (std::isnan(qc) || std::isnan(qm)) ? std::nanf("") : 0.0f;
                        continue;
                    }
                    uint32_t h4[4];
                    gw1b_4bq_hamming4_1d_kernel(qb, qb+n_bytes, qb+2*n_bytes, qb+3*n_bytes, d_bits_u8 + static_cast<size_t>(di)*n_bytes, n_bytes, h4);
                    const int32_t acc = 15*D - 2*static_cast<int32_t>(h4[0] + (h4[1]<<1) + (h4[2]<<2) + (h4[3]<<3));
                    out_q[di] = qc + qm * static_cast<float>(acc) * d_rn - 0.5f * d_rn * d_rn;
                }
            }
        }
    });
}

FS_API void FS_EXPORT(gw1b_4bq_topk_filtered)(
    const uint8_t* __restrict__ q_planes_u8, const float* __restrict__ q_delta, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
    };
    if (N <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    FsVec<int32_t> allowed_docs;
    int scan_n = N;
    if (allow_bitset != nullptr) {
        const int max_words = fs_min(bitset_words, (N + 63) >> 6);
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                allowed_docs.push_back(base + b);
            }
        }
        scan_n = static_cast<int>(allowed_docs.size());
        if (scan_n == 0) { fill_empty(); return; }
    }

    const int eff_k = fs_min(top_k, scan_n), n_bytes = D / 8;
    const float scale_c = static_cast<float>(std::sqrt(FS_PI / 2.0) / std::sqrt(static_cast<double>(D)));
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (2ULL << 20)) ? 1 : fs_min(workers, fs_max(1, scan_n / 1024));
    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int s0 = static_cast<int>((static_cast<int64_t>(tid)*scan_n)/n_tasks);
        const int s1 = static_cast<int>((static_cast<int64_t>(tid+1)*scan_n)/n_tasks);
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid*Q)*eff_k;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid*Q);
        for (int qi = 0; qi < Q; ++qi) {
            FlatTopK h; h.init(tbuf + static_cast<size_t>(qi)*eff_k, eff_k);
            const uint8_t* qb = q_planes_u8 + static_cast<size_t>(qi)*4*n_bytes;
            const float qm = scale_c * q_delta[qi], qc = q_const[qi];
            const bool qnan = std::isnan(qc) || std::isnan(qm);
            if (allow_bitset == nullptr) {
                for (int di = s0; di < s1; ++di) {
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    float sc;
                    if (d_rn < 0.0f) {
                        sc = qnan ? std::nanf("") : 0.0f;
                    } else {
                        uint32_t h4[4];
                        gw1b_4bq_hamming4_1d_kernel(qb, qb+n_bytes, qb+2*n_bytes, qb+3*n_bytes, d_bits_u8 + static_cast<size_t>(di)*n_bytes, n_bytes, h4);
                        const int32_t acc = 15*D - 2*static_cast<int32_t>(h4[0] + (h4[1]<<1) + (h4[2]<<2) + (h4[3]<<3));
                        sc = qc + qm * static_cast<float>(acc) * d_rn - 0.5f * d_rn * d_rn;
                    }
                    if (!std::isnan(sc) && (h.size < h.cap || sc > h.thresh)) h.push(sc, di);
                }
            } else {
                for (int si = s0; si < s1; ++si) {
                    const int di = allowed_docs[si];
                    const float d_rn = fp16_bits_to_f32(d_norms_u16[di]);
                    float sc;
                    if (d_rn < 0.0f) {
                        sc = qnan ? std::nanf("") : 0.0f;
                    } else {
                        uint32_t h4[4];
                        gw1b_4bq_hamming4_1d_kernel(qb, qb+n_bytes, qb+2*n_bytes, qb+3*n_bytes, d_bits_u8 + static_cast<size_t>(di)*n_bytes, n_bytes, h4);
                        const int32_t acc = 15*D - 2*static_cast<int32_t>(h4[0] + (h4[1]<<1) + (h4[2]<<2) + (h4[3]<<3));
                        sc = qc + qm * static_cast<float>(acc) * d_rn - 0.5f * d_rn * d_rn;
                    }
                    if (!std::isnan(sc) && (h.size < h.cap || sc > h.thresh)) h.push(sc, di);
                }
            }
            tsz[qi] = h.size;
        }
    });

    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid*Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid*Q + qi)*eff_k;
            merged.append(src, static_cast<size_t>(sz));
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

FS_API void FS_EXPORT(gw1b_4bq_topk)(
    const uint8_t* __restrict__ q_planes_u8, const float* __restrict__ q_delta, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int top_k, int max_threads, int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(gw1b_4bq_topk_filtered)(q_planes_u8, q_delta, q_const, d_bits_u8, d_norms_u16, Q, N, D, top_k, max_threads, nullptr, 0, out_indices, out_scores);
}

FS_API void FS_EXPORT(gw1b_1bq_score_dense)(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    gw1b_1bq_score_dense_impl(q_bits_u8, q_norm, q_const, d_bits_u8, d_norms_u16, Q, N, D, max_threads, allow_bitset, bitset_words, out_scores);
}

FS_API void FS_EXPORT(gw1b_1bq_topk_filtered)(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    int Q, int N, int D, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    gw1b_1bq_topk_impl(q_bits_u8, q_norm, q_const, d_bits_u8, d_norms_u16, Q, N, D, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
}

FS_API void FS_EXPORT(gw1b_1bq_maxsim_scores_filtered)(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    gw1b_1bq_maxsim_scores_impl(
        q_bits_u8, q_norm, q_const, d_bits_u8, d_norms_u16, doc_offsets,
        Q_toks, N_docs, D, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores
    );
}

FS_API void FS_EXPORT(gw1b_1bq_maxsim_topk_filtered)(
    const uint8_t* __restrict__ q_bits_u8, const float* __restrict__ q_norm, const float* __restrict__ q_const,
    const uint8_t* __restrict__ d_bits_u8, const uint16_t* __restrict__ d_norms_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int top_k, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    gw1b_1bq_maxsim_topk_impl(
        q_bits_u8, q_norm, q_const, d_bits_u8, d_norms_u16, doc_offsets,
        Q_toks, N_docs, D, top_k, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(e8_2b_scores_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    e8_2b_scores_impl(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, max_threads, allow_bitset, bitset_words, out_scores);
}

FS_API void FS_EXPORT(e8_2b_scores)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int max_threads,
    float* __restrict__ out_scores
) {
    e8_2b_scores_impl(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, max_threads, nullptr, 0, out_scores);
}

FS_API void FS_EXPORT(e8_2b_topk_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    e8_2b_topk_impl(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
}

FS_API void FS_EXPORT(e8_2b_topk)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    e8_2b_topk_impl(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, top_k, max_threads, nullptr, 0, out_indices, out_scores);
}

FS_API void FS_EXPORT(e8_2b_maxsim_scores_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    e8_2b_maxsim_scores_impl(
        q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets,
        Q_toks, N_docs, D, symmetric, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores
    );
}

FS_API void FS_EXPORT(e8_2b_maxsim_topk_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int top_k, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    e8_2b_maxsim_topk_impl(
        q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets,
        Q_toks, N_docs, D, symmetric, top_k, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(l5_r4_scores_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int compand_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    float* __restrict__ out_scores
) {
    if (compand_mode == 1) {
        l5_r4_scores_impl<1>(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, max_threads, allow_bitset, bitset_words, out_scores);
    } else if (compand_mode == 2) {
        l5_r4_scores_impl<2>(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, max_threads, allow_bitset, bitset_words, out_scores);
    } else {
        l5_r4_scores_impl<0>(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, max_threads, allow_bitset, bitset_words, out_scores);
    }
}

FS_API void FS_EXPORT(l5_r4_scores)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int compand_mode, int max_threads,
    float* __restrict__ out_scores
) {
    FS_EXPORT(l5_r4_scores_filtered)(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, compand_mode, max_threads, nullptr, 0, out_scores);
}

FS_API void FS_EXPORT(l5_r4_topk_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int compand_mode, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (compand_mode == 1) {
        l5_r4_topk_impl<1>(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
    } else if (compand_mode == 2) {
        l5_r4_topk_impl<2>(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
    } else {
        l5_r4_topk_impl<0>(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
    }
}

FS_API void FS_EXPORT(l5_r4_topk)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    int Q, int N, int D, int symmetric, int compand_mode, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(l5_r4_topk_filtered)(q_c_rot, q_const, codes_u32, scale_bias_u16, Q, N, D, symmetric, compand_mode, top_k, max_threads, nullptr, 0, out_indices, out_scores);
}

FS_API void FS_EXPORT(l5_r4_maxsim_scores_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int compand_mode, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    float* __restrict__ out_doc_scores
) {
    if (compand_mode == 1) {
        l5_r4_maxsim_scores_impl<1>(q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, symmetric, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores);
    } else if (compand_mode == 2) {
        l5_r4_maxsim_scores_impl<2>(q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, symmetric, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores);
    } else {
        l5_r4_maxsim_scores_impl<0>(q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, symmetric, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_doc_scores);
    }
}

FS_API void FS_EXPORT(l5_r4_maxsim_topk_filtered)(
    const float* __restrict__ q_c_rot, const float* __restrict__ q_const,
    const uint32_t* __restrict__ codes_u32, const uint16_t* __restrict__ scale_bias_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q_toks, int N_docs, int D, int symmetric, int compand_mode, int top_k, int agg_mode, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    const int32_t* __restrict__ doc_ids, int n_selected_docs,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (compand_mode == 1) {
        l5_r4_maxsim_topk_impl<1>(q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, symmetric, top_k, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores);
    } else if (compand_mode == 2) {
        l5_r4_maxsim_topk_impl<2>(q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, symmetric, top_k, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores);
    } else {
        l5_r4_maxsim_topk_impl<0>(q_c_rot, q_const, codes_u32, scale_bias_u16, doc_offsets, Q_toks, N_docs, D, symmetric, top_k, agg_mode, max_threads, allow_bitset, bitset_words, doc_ids, n_selected_docs, out_indices, out_scores);
    }
}

FS_API void FS_EXPORT(nf4_quantize)(
    const float* __restrict__ vecs_f32, int N, int D, int use_rht, uint64_t rht_seed, int max_threads,
    uint8_t* __restrict__ out_codes, uint16_t* __restrict__ out_scales,
    uint8_t* __restrict__ out_bin_u8, int bin_bits
) {
    if (N <= 0 || D <= 0) return;
    const int n_bytes = (D + 1) / 2;
    const int blk = use_rht ? resolve_rht_block_size(D) : 1;
    FsVec<float> r1, r2;
    if (blk > 1) { r1.resize(static_cast<size_t>(D)); r2.resize(static_cast<size_t>(D)); make_rht_signs(D, rht_seed, r1.data(), r2.data()); }
    const int bin_bytes = (out_bin_u8 != nullptr && bin_bits > 0) ? ((bin_bits + 7) / 8) : 0;
    const int workers = detect_worker_threads(max_threads);
    const int n_tasks = (workers <= 1 || static_cast<uint64_t>(N)*D < (1ULL << 17)) ? 1 : fs_min(workers, fs_max(1, N / 256));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int r0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int r1_i = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        FsVec<float> tmp(static_cast<size_t>(D)), rot(static_cast<size_t>(D));
        FsVec<uint8_t> codes_row(static_cast<size_t>(D));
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

            nf4_quantize_row_codes(rot.data(), D, mul, codes_row.data());
            double dot_xv = 0.0, v_n2 = 0.0;
            for (int k = 0; k < D; ++k) {
                const double v = static_cast<double>(NF4_LUT_I8[codes_row[k]]);
                dot_xv += static_cast<double>(rot[k]) * v;
                v_n2 += v * v;
            }
            double s_opt = (v_n2 > 1e-12) ? (dot_xv / v_n2) : 0.0;
            s_opt = fs_max(0.0, fs_min(65504.0, s_opt));

            uint8_t* dst = out_codes + static_cast<size_t>(row) * n_bytes;
            int k = 0;
            for (; k + 1 < D; k += 2) dst[k >> 1] = static_cast<uint8_t>((codes_row[k] & 0x0Fu) | ((codes_row[k+1] & 0x0Fu) << 4));
            if (k < D) dst[k >> 1] = static_cast<uint8_t>(codes_row[k] & 0x0Fu);
            out_scales[row] = f32_to_fp16_bits(static_cast<float>(s_opt));

            if (bin_bytes > 0) {
                uint8_t* bdst = out_bin_u8 + static_cast<size_t>(row) * bin_bytes;
                std::memset(bdst, 0, static_cast<size_t>(bin_bytes));
                const int lim = fs_min(bin_bits, D);
                for (int bi = 0; bi < lim; ++bi) if (rot[bi] > 0.0f) bdst[bi >> 3] |= static_cast<uint8_t>(0x80u >> (bi & 7));
            }
        }
    });
}

FS_API void FS_EXPORT(nf4_scores)(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int D, int max_threads, float* __restrict__ out_scores
) {
    if (Q <= 0 || N <= 0 || D <= 0) return;
    const int n_bytes = (D + 1) / 2;
    FsVec<int8_t> q_eo(static_cast<size_t>(Q) * D);
    prepare_q_eo_i8(q_i8, Q, D, q_eo.data());
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_nf4_vnni_bias(q_eo.data() + static_cast<size_t>(qi) * D, D);
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(N) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (4ULL << 20)) ? 1 : fs_min(workers, fs_max(1, N / 1024));

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = static_cast<int>((static_cast<int64_t>(tid)*N)/n_tasks);
        const int d1 = static_cast<int>((static_cast<int64_t>(tid+1)*N)/n_tasks);
        constexpr int D_SLAB = 2048;
        for (int ds = d0; ds < d1; ds += D_SLAB) {
            const int de = fs_min(d1, ds + D_SLAB);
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
                const int32_t* qb8 = q_bias.data() + qi;
                for (int t = 0; t < 8; ++t) { qs[t] = q_sc[qi+t]; op[t] = out_scores + static_cast<size_t>(qi+t)*N; }
                int di = ds;
                for (; di + 2 <= de; di += 2) {
                    int32_t r0[8], r1[8];
                    dot_nf4_8q_2d_sdot(q0, q1, q2, q3, q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, d_nf4 + static_cast<size_t>(di+1)*n_bytes, D, qb8, r0, r1);
                    const float s0 = fp16_bits_to_f32(d_sc_u16[di]), s1 = fp16_bits_to_f32(d_sc_u16[di+1]);
                    for (int t = 0; t < 8; ++t) { op[t][di] = static_cast<float>(r0[t]) * (qs[t] * s0); op[t][di+1] = static_cast<float>(r1[t]) * (qs[t] * s1); }
                }
                for (; di < de; ++di) {
                    int32_t d4a[4], d4b[4];
                    dot_nf4_4q_1d(q0, q1, q2, q3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, qb8[0], qb8[1], qb8[2], qb8[3], d4a);
                    dot_nf4_4q_1d(q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, D, qb8[4], qb8[5], qb8[6], qb8[7], d4b);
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
                const int32_t qb0=q_bias[qi+0], qb1=q_bias[qi+1], qb2=q_bias[qi+2], qb3=q_bias[qi+3];
                float* o0=out_scores+static_cast<size_t>(qi+0)*N; float* o1=out_scores+static_cast<size_t>(qi+1)*N;
                float* o2=out_scores+static_cast<size_t>(qi+2)*N; float* o3=out_scores+static_cast<size_t>(qi+3)*N;
                int di = ds;
                for (; di + 2 <= de; di += 2) {
                    int32_t r0[4], r1[4];
                    dot_nf4_4q_2d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, d_nf4 + static_cast<size_t>(di+1)*n_bytes, D, qb0, qb1, qb2, qb3, r0, r1);
                    const float s0 = fp16_bits_to_f32(d_sc_u16[di]), s1 = fp16_bits_to_f32(d_sc_u16[di+1]);
                    o0[di]=static_cast<float>(r0[0])*(qs0*s0); o1[di]=static_cast<float>(r0[1])*(qs1*s0); o2[di]=static_cast<float>(r0[2])*(qs2*s0); o3[di]=static_cast<float>(r0[3])*(qs3*s0);
                    o0[di+1]=static_cast<float>(r1[0])*(qs0*s1); o1[di+1]=static_cast<float>(r1[1])*(qs1*s1); o2[di+1]=static_cast<float>(r1[2])*(qs2*s1); o3[di+1]=static_cast<float>(r1[3])*(qs3*s1);
                }
                for (; di < de; ++di) {
                    int32_t d4[4];
                    dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, qb0, qb1, qb2, qb3, d4);
                    const float dsc = fp16_bits_to_f32(d_sc_u16[di]);
                    o0[di]=static_cast<float>(d4[0])*(qs0*dsc); o1[di]=static_cast<float>(d4[1])*(qs1*dsc); o2[di]=static_cast<float>(d4[2])*(qs2*dsc); o3[di]=static_cast<float>(d4[3])*(qs3*dsc);
                }
            }
            for (; qi < Q; ++qi) {
                const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D;
                const float qs = q_sc[qi];
                const int32_t qb = q_bias[qi];
                float* o = out_scores + static_cast<size_t>(qi)*N;
                for (int di = ds; di < de; ++di) {
                    o[di] = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes, D, qb))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                }
            }
        }
    });
}

FS_API void FS_EXPORT(nf4_topk_filtered)(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int D, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
    };
    if (N <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    FsVec<int32_t> allowed_docs;
    int scan_n = N;
    if (allow_bitset != nullptr) {
        const int max_words = fs_min(bitset_words, (N + 63) >> 6);
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                allowed_docs.push_back(base + b);
            }
        }
        scan_n = static_cast<int>(allowed_docs.size());
        if (scan_n == 0) { fill_empty(); return; }
    }

    const int eff_k = fs_min(top_k, scan_n), n_bytes = (D + 1) / 2;
    FsVec<int8_t> q_eo(static_cast<size_t>(Q) * D);
    prepare_q_eo_i8(q_i8, Q, D, q_eo.data());
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_nf4_vnni_bias(q_eo.data() + static_cast<size_t>(qi) * D, D);
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(n_bytes);
    const int n_tasks = (workers <= 1 || work < (4ULL << 20)) ? 1 : fs_min(workers, fs_max(1, scan_n / 1024));

    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int s0 = static_cast<int>((static_cast<int64_t>(tid)*scan_n)/n_tasks);
        const int s1 = static_cast<int>((static_cast<int64_t>(tid+1)*scan_n)/n_tasks);
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid*Q)*eff_k;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid*Q);
        FsVec<FlatTopK> heaps(static_cast<size_t>(Q));
        for (int qi = 0; qi < Q; ++qi) heaps[qi].init(tbuf + static_cast<size_t>(qi)*eff_k, eff_k);

        auto doc_at = [&](int si) -> int { return (allow_bitset == nullptr) ? si : allowed_docs[si]; };

        constexpr int D_SLAB = 2048;
        for (int ds = s0; ds < s1; ds += D_SLAB) {
            const int de = fs_min(s1, ds + D_SLAB);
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
                const int32_t* qb8 = q_bias.data() + qi;
                float qs[8];
                for (int t = 0; t < 8; ++t) qs[t] = q_sc[qi+t];
                int si = ds;
                for (; si + 2 <= de; si += 2) {
                    const int di0 = doc_at(si), di1 = doc_at(si + 1);
                    int32_t r0[8], r1[8];
                    dot_nf4_8q_2d_sdot(q0, q1, q2, q3, q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di0)*n_bytes, d_nf4 + static_cast<size_t>(di1)*n_bytes, D, qb8, r0, r1);
                    const float sc_d0 = fp16_bits_to_f32(d_sc_u16[di0]), sc_d1 = fp16_bits_to_f32(d_sc_u16[di1]);
                    for (int t = 0; t < 8; ++t) {
                        auto& h = heaps[qi + t];
                        const float sc0 = static_cast<float>(r0[t]) * (qs[t] * sc_d0);
                        if (h.size < h.cap || sc0 > h.thresh) h.push(sc0, di0);
                        const float sc1 = static_cast<float>(r1[t]) * (qs[t] * sc_d1);
                        if (h.size < h.cap || sc1 > h.thresh) h.push(sc1, di1);
                    }
                }
                for (; si < de; ++si) {
                    const int di = doc_at(si);
                    int32_t d4a[4], d4b[4];
                    dot_nf4_4q_1d(q0, q1, q2, q3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, qb8[0], qb8[1], qb8[2], qb8[3], d4a);
                    dot_nf4_4q_1d(q4, q5, q6, q7, d_nf4 + static_cast<size_t>(di)*n_bytes, D, qb8[4], qb8[5], qb8[6], qb8[7], d4b);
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
                const int32_t qb0=q_bias[qi+0], qb1=q_bias[qi+1], qb2=q_bias[qi+2], qb3=q_bias[qi+3];
                auto& h0=heaps[qi+0]; auto& h1=heaps[qi+1]; auto& h2=heaps[qi+2]; auto& h3=heaps[qi+3];
                int si = ds;
                for (; si + 2 <= de; si += 2) {
                    const int di0 = doc_at(si), di1 = doc_at(si + 1);
                    int32_t r0[4], r1[4];
                    dot_nf4_4q_2d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di0)*n_bytes, d_nf4 + static_cast<size_t>(di1)*n_bytes, D, qb0, qb1, qb2, qb3, r0, r1);
                    const float dsc0 = fp16_bits_to_f32(d_sc_u16[di0]), dsc1 = fp16_bits_to_f32(d_sc_u16[di1]);
                    float v0=static_cast<float>(r0[0])*(qs0*dsc0), v1=static_cast<float>(r0[1])*(qs1*dsc0), v2=static_cast<float>(r0[2])*(qs2*dsc0), v3=static_cast<float>(r0[3])*(qs3*dsc0);
                    if (h0.size < h0.cap || v0 > h0.thresh) h0.push(v0, di0);
                    if (h1.size < h1.cap || v1 > h1.thresh) h1.push(v1, di0);
                    if (h2.size < h2.cap || v2 > h2.thresh) h2.push(v2, di0);
                    if (h3.size < h3.cap || v3 > h3.thresh) h3.push(v3, di0);
                    v0=static_cast<float>(r1[0])*(qs0*dsc1); v1=static_cast<float>(r1[1])*(qs1*dsc1); v2=static_cast<float>(r1[2])*(qs2*dsc1); v3=static_cast<float>(r1[3])*(qs3*dsc1);
                    if (h0.size < h0.cap || v0 > h0.thresh) h0.push(v0, di1);
                    if (h1.size < h1.cap || v1 > h1.thresh) h1.push(v1, di1);
                    if (h2.size < h2.cap || v2 > h2.thresh) h2.push(v2, di1);
                    if (h3.size < h3.cap || v3 > h3.thresh) h3.push(v3, di1);
                }
                for (; si < de; ++si) {
                    const int di = doc_at(si);
                    int32_t d4[4];
                    dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(di)*n_bytes, D, qb0, qb1, qb2, qb3, d4);
                    const float dsc = fp16_bits_to_f32(d_sc_u16[di]);
                    float v0=static_cast<float>(d4[0])*(qs0*dsc), v1=static_cast<float>(d4[1])*(qs1*dsc), v2=static_cast<float>(d4[2])*(qs2*dsc), v3=static_cast<float>(d4[3])*(qs3*dsc);
                    if (h0.size < h0.cap || v0 > h0.thresh) h0.push(v0, di);
                    if (h1.size < h1.cap || v1 > h1.thresh) h1.push(v1, di);
                    if (h2.size < h2.cap || v2 > h2.thresh) h2.push(v2, di);
                    if (h3.size < h3.cap || v3 > h3.thresh) h3.push(v3, di);
                }
            }
            for (; qi < Q; ++qi) {
                const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D;
                const float qs = q_sc[qi];
                const int32_t qb = q_bias[qi];
                auto& h = heaps[qi];
                for (int si = ds; si < de; ++si) {
                    const int di = doc_at(si);
                    const float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes, D, qb))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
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
    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid*Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid*Q + qi)*eff_k;
            merged.append(src, static_cast<size_t>(sz));
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

FS_API void FS_EXPORT(nf4_topk)(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int D, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(nf4_topk_filtered)(q_i8, q_sc_u16, d_nf4, d_sc_u16, Q, N, D, top_k, max_threads, nullptr, 0, out_indices, out_scores);
}

FS_API void FS_EXPORT(binary_topr_rerank_nf4_filtered)(
    const uint8_t* __restrict__ q_bits, const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits, const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int n_bytes_bin, int D_rerank, int top_r, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
    };
    if (N <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    FsVec<int32_t> allowed_docs;
    int scan_n = N;
    if (allow_bitset != nullptr) {
        const int max_words = fs_min(bitset_words, (N + 63) >> 6);
        for (int w = 0; w < max_words; ++w) {
            uint64_t bits = allow_bitset[w];
            const int base = w << 6;
            const int rem = N - base;
            if (rem < 64) bits &= ((1ULL << rem) - 1ULL);
            while (bits != 0ULL) {
                const int b = ctz64(bits);
                bits &= (bits - 1ULL);
                allowed_docs.push_back(base + b);
            }
        }
        scan_n = static_cast<int>(allowed_docs.size());
        if (scan_n == 0) { fill_empty(); return; }
    }

    const int eff_r = fs_min(fs_max(top_k, top_r), scan_n);
    const int eff_k = fs_min(top_k, eff_r);
    const int n_bytes_nf4 = (D_rerank + 1) / 2;
    const int hist_len = fs_max(1, n_bytes_bin * 8) + 1;

    if (eff_r >= scan_n) {
        FS_EXPORT(nf4_topk_filtered)(q_i8, q_sc_u16, d_nf4, d_sc_u16, Q, N, D_rerank, top_k, max_threads, allow_bitset, bitset_words, out_indices, out_scores);
        return;
    }

    FsVec<int8_t> q_eo(static_cast<size_t>(Q) * D_rerank);
    prepare_q_eo_i8(q_i8, Q, D_rerank, q_eo.data());
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_nf4_vnni_bias(q_eo.data() + static_cast<size_t>(qi) * D_rerank, D_rerank);
    }

    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_n) * static_cast<uint64_t>(fs_max(1, n_bytes_bin));
    auto doc_at = [&](int si) -> int { return (allow_bitset == nullptr) ? si : allowed_docs[si]; };

    if (workers > 1 && Q >= workers && work >= (1ULL << 20)) {
        const int n_tasks = fs_min(workers, Q);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int q0 = (tid * Q) / n_tasks, q1 = ((tid + 1) * Q) / n_tasks;
            FsVec<uint16_t> d4_buf(static_cast<size_t>(4) * scan_n);
            FsVec<int> hists(static_cast<size_t>(4) * hist_len);
            FsVec<ScoreId> cand_heap;
            cand_heap.reserve(static_cast<size_t>(eff_k));

            int qi = q0;
            for (; qi + 4 <= q1; qi += 4) {
                hists.fill(0);
                const uint8_t* qb0=q_bits+static_cast<size_t>(qi+0)*n_bytes_bin;
                const uint8_t* qb1=q_bits+static_cast<size_t>(qi+1)*n_bytes_bin;
                const uint8_t* qb2=q_bits+static_cast<size_t>(qi+2)*n_bytes_bin;
                const uint8_t* qb3=q_bits+static_cast<size_t>(qi+3)*n_bytes_bin;
                uint16_t* o0=d4_buf.data()+0*scan_n; uint16_t* o1=d4_buf.data()+1*scan_n;
                uint16_t* o2=d4_buf.data()+2*scan_n; uint16_t* o3=d4_buf.data()+3*scan_n;
                int* h0=hists.data()+0*hist_len; int* h1=hists.data()+1*hist_len;
                int* h2=hists.data()+2*hist_len; int* h3=hists.data()+3*hist_len;
                for (int si = 0; si < scan_n; ++si) {
                    const int di = doc_at(si);
                    uint16_t d4[4];
                    hamming_distance_4q_1d(qb0, qb1, qb2, qb3, d_bits + static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin, d4);
                    o0[si]=d4[0]; h0[d4[0]]+=1; o1[si]=d4[1]; h1[d4[1]]+=1;
                    o2[si]=d4[2]; h2[d4[2]]+=1; o3[si]=d4[3]; h3[d4[3]]+=1;
                }
                for (int t = 0; t < 4; ++t) {
                    int rem = 0;
                    const uint16_t cut = static_cast<uint16_t>(find_hist_cutoff(hists.data()+t*hist_len, hist_len, eff_r, rem));
                    const uint16_t* dst = d4_buf.data() + static_cast<size_t>(t)*scan_n;
                    const int8_t* qr = q_eo.data() + static_cast<size_t>(qi+t)*D_rerank;
                    const float qs = q_sc[qi+t];
                    const int32_t qbias = q_bias[qi+t];
                    cand_heap.clear();
                    for (int si = 0; si < scan_n; ++si) {
                        uint16_t d = dst[si];
                        if (d < cut || (d == cut && rem > 0)) {
                            if (d == cut) --rem;
                            const int di = doc_at(si);
                            float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes_nf4, D_rerank, qbias))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                            topk_push(cand_heap, eff_k, sc, di);
                        }
                    }
                    topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                                      out_indices+static_cast<size_t>(qi+t)*top_k, out_scores+static_cast<size_t>(qi+t)*top_k);
                }
            }
            for (; qi < q1; ++qi) {
                int* h0 = hists.data(); std::memset(h0, 0, static_cast<size_t>(hist_len) * sizeof(int));
                const uint8_t* qb = q_bits + static_cast<size_t>(qi)*n_bytes_bin;
                uint16_t* o0 = d4_buf.data();
                for (int si = 0; si < scan_n; ++si) {
                    const int di = doc_at(si);
                    uint16_t d = static_cast<uint16_t>(hamming_distance(qb, d_bits+static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin));
                    o0[si] = d; h0[d] += 1;
                }
                int rem = 0;
                const uint16_t cut = static_cast<uint16_t>(find_hist_cutoff(h0, hist_len, eff_r, rem));
                const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D_rerank;
                const float qs = q_sc[qi];
                const int32_t qbias = q_bias[qi];
                cand_heap.clear();
                for (int si = 0; si < scan_n; ++si) {
                    uint16_t d = o0[si];
                    if (d < cut || (d == cut && rem > 0)) {
                        if (d == cut) --rem;
                        const int di = doc_at(si);
                        float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes_nf4, D_rerank, qbias))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                        topk_push(cand_heap, eff_k, sc, di);
                    }
                }
                topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                                  out_indices+static_cast<size_t>(qi)*top_k, out_scores+static_cast<size_t>(qi)*top_k);
            }
        });
        return;
    }

    const int n_tasks = (workers <= 1 || work < (1ULL << 20)) ? 1 : fs_min(workers, fs_max(1, scan_n / 2048));
    FsVec<uint16_t> all_dists(static_cast<size_t>(Q) * scan_n);
    FsVec<int> shard_hists(static_cast<size_t>(n_tasks) * Q * hist_len, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int s0 = static_cast<int>((static_cast<int64_t>(tid)*scan_n)/n_tasks);
        const int s1 = static_cast<int>((static_cast<int64_t>(tid+1)*scan_n)/n_tasks);
        int qi = 0;
        for (; qi + 4 <= Q; qi += 4) {
            const uint8_t* qb0=q_bits+static_cast<size_t>(qi+0)*n_bytes_bin;
            const uint8_t* qb1=q_bits+static_cast<size_t>(qi+1)*n_bytes_bin;
            const uint8_t* qb2=q_bits+static_cast<size_t>(qi+2)*n_bytes_bin;
            const uint8_t* qb3=q_bits+static_cast<size_t>(qi+3)*n_bytes_bin;
            uint16_t* o0=all_dists.data()+static_cast<size_t>(qi+0)*scan_n; uint16_t* o1=all_dists.data()+static_cast<size_t>(qi+1)*scan_n;
            uint16_t* o2=all_dists.data()+static_cast<size_t>(qi+2)*scan_n; uint16_t* o3=all_dists.data()+static_cast<size_t>(qi+3)*scan_n;
            int* h0=shard_hists.data()+static_cast<size_t>((tid*Q+qi+0)*hist_len);
            int* h1=shard_hists.data()+static_cast<size_t>((tid*Q+qi+1)*hist_len);
            int* h2=shard_hists.data()+static_cast<size_t>((tid*Q+qi+2)*hist_len);
            int* h3=shard_hists.data()+static_cast<size_t>((tid*Q+qi+3)*hist_len);
            for (int si = s0; si < s1; ++si) {
                const int di = doc_at(si);
                uint16_t d4[4];
                hamming_distance_4q_1d(qb0, qb1, qb2, qb3, d_bits + static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin, d4);
                o0[si]=d4[0]; h0[d4[0]]+=1; o1[si]=d4[1]; h1[d4[1]]+=1;
                o2[si]=d4[2]; h2[d4[2]]+=1; o3[si]=d4[3]; h3[d4[3]]+=1;
            }
        }
        for (; qi < Q; ++qi) {
            const uint8_t* qb = q_bits + static_cast<size_t>(qi)*n_bytes_bin;
            uint16_t* o = all_dists.data() + static_cast<size_t>(qi)*scan_n;
            int* h = shard_hists.data() + static_cast<size_t>((tid*Q+qi)*hist_len);
            for (int si = s0; si < s1; ++si) {
                const int di = doc_at(si);
                uint16_t d = static_cast<uint16_t>(hamming_distance(qb, d_bits+static_cast<size_t>(di)*n_bytes_bin, n_bytes_bin));
                o[si] = d; h[d] += 1;
            }
        }
    });

    FsVec<int> cuts(static_cast<size_t>(Q)), rems(static_cast<size_t>(Q)), mh(static_cast<size_t>(hist_len));
    for (int qi = 0; qi < Q; ++qi) {
        for (int b = 0; b < hist_len; ++b) {
            int s = 0;
            for (int tid = 0; tid < n_tasks; ++tid) s += shard_hists[static_cast<size_t>((tid*Q+qi)*hist_len + b)];
            mh[b] = s;
        }
        cuts[qi] = find_hist_cutoff(mh.data(), hist_len, eff_r, rems[qi]);
    }

    FsVec<ScoreId> cand_heap;
    cand_heap.reserve(static_cast<size_t>(eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        const uint16_t* dst = all_dists.data() + static_cast<size_t>(qi)*scan_n;
        const uint16_t cut = static_cast<uint16_t>(cuts[qi]);
        int rem = rems[qi];
        const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D_rerank;
        const float qs = q_sc[qi];
        const int32_t qbias = q_bias[qi];
        cand_heap.clear();
        for (int si = 0; si < scan_n; ++si) {
            uint16_t d = dst[si];
            if (d < cut || (d == cut && rem > 0)) {
                if (d == cut) --rem;
                const int di = doc_at(si);
                float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(di)*n_bytes_nf4, D_rerank, qbias))*(qs*fp16_bits_to_f32(d_sc_u16[di]));
                topk_push(cand_heap, eff_k, sc, di);
            }
        }
        topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                          out_indices+static_cast<size_t>(qi)*top_k, out_scores+static_cast<size_t>(qi)*top_k);
    }
}

FS_API void FS_EXPORT(binary_topr_rerank_nf4)(
    const uint8_t* __restrict__ q_bits, const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits, const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    int Q, int N, int n_bytes_bin, int D_rerank, int top_r, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(binary_topr_rerank_nf4_filtered)(
        q_bits, q_i8, q_sc_u16, d_bits, d_nf4, d_sc_u16, Q, N, n_bytes_bin, D_rerank, top_r, top_k, max_threads,
        nullptr, 0, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(nf4_doc_topk_filtered)(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q, int num_docs, int D, int agg_mode, float hybrid_alpha, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
    };
    if (num_docs <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    const int eff_k = fs_min(top_k, num_docs), W = doc_offsets[num_docs], n_bytes = (D + 1) / 2;
    FsVec<int8_t> q_eo(static_cast<size_t>(Q) * D);
    prepare_q_eo_i8(q_i8, Q, D, q_eo.data());
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_nf4_vnni_bias(q_eo.data() + static_cast<size_t>(qi) * D, D);
    }

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) { int nw = doc_offsets[doc+1] - doc_offsets[doc]; if (nw > max_win_doc) max_win_doc = nw; }
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(fs_max(1, W)) * static_cast<uint64_t>(fs_max(1, n_bytes));
    const int n_tasks = (workers <= 1 || work < (4ULL << 20)) ? 1 : fs_min(workers, fs_max(1, num_docs / 128));

    FsVec<int> doc_splits(static_cast<size_t>(n_tasks + 1), 0);
    doc_splits[n_tasks] = num_docs;
    for (int t = 1; t < n_tasks; ++t) {
        const int target_w = static_cast<int>((static_cast<int64_t>(t)*W)/n_tasks);
        const int32_t* it = fs_lower_bound_i32(doc_offsets, doc_offsets + num_docs + 1, target_w);
        doc_splits[t] = fs_max(doc_splits[t-1], fs_min(static_cast<int>(it - doc_offsets), num_docs));
    }

    FsVec<ScoreId> flat_heaps(static_cast<size_t>(n_tasks) * Q * eff_k);
    FsVec<int> heap_sizes(static_cast<size_t>(n_tasks) * Q, 0);

    parallel_for_chunks(n_tasks, [&](int tid) {
        const int d0 = doc_splits[tid], d1 = doc_splits[tid + 1];
        if (d0 >= d1) return;
        ScoreId* tbuf = flat_heaps.data() + static_cast<size_t>(tid*Q)*eff_k;
        int* tsz = heap_sizes.data() + static_cast<size_t>(tid*Q);
        FsVec<float> win_buf(static_cast<size_t>(4) * max_win_doc);

        int qi = 0;
        for (; qi + 4 <= Q; qi += 4) {
            FlatTopK h0, h1, h2, h3;
            h0.init(tbuf+static_cast<size_t>(qi+0)*eff_k, eff_k); h1.init(tbuf+static_cast<size_t>(qi+1)*eff_k, eff_k);
            h2.init(tbuf+static_cast<size_t>(qi+2)*eff_k, eff_k); h3.init(tbuf+static_cast<size_t>(qi+3)*eff_k, eff_k);
            const int8_t* qr0=q_eo.data()+static_cast<size_t>(qi+0)*D; const int8_t* qr1=q_eo.data()+static_cast<size_t>(qi+1)*D;
            const int8_t* qr2=q_eo.data()+static_cast<size_t>(qi+2)*D; const int8_t* qr3=q_eo.data()+static_cast<size_t>(qi+3)*D;
            const float qs0=q_sc[qi+0], qs1=q_sc[qi+1], qs2=q_sc[qi+2], qs3=q_sc[qi+3];
            const int32_t qb0=q_bias[qi+0], qb1=q_bias[qi+1], qb2=q_bias[qi+2], qb3=q_bias[qi+3];
            float* wb0 = win_buf.data() + static_cast<size_t>(0) * max_win_doc;
            float* wb1 = win_buf.data() + static_cast<size_t>(1) * max_win_doc;
            float* wb2 = win_buf.data() + static_cast<size_t>(2) * max_win_doc;
            float* wb3 = win_buf.data() + static_cast<size_t>(3) * max_win_doc;
            for (int doc = d0; doc < d1; ++doc) {
                if (allow_bitset != nullptr && !bitset_allows_doc(allow_bitset, bitset_words, doc)) continue;
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc+1], nw = w1 - w0;
                if (nw <= 0) { h0.push(-1e30f,doc); h1.push(-1e30f,doc); h2.push(-1e30f,doc); h3.push(-1e30f,doc); continue; }
                if (agg_mode == 0) {
                    float m0=-1e30f, m1=-1e30f, m2=-1e30f, m3=-1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(wi)*n_bytes, D, qb0, qb1, qb2, qb3, d4);
                        const float ds = fp16_bits_to_f32(d_sc_u16[wi]);
                        m0=fs_max(m0,static_cast<float>(d4[0])*(qs0*ds)); m1=fs_max(m1,static_cast<float>(d4[1])*(qs1*ds));
                        m2=fs_max(m2,static_cast<float>(d4[2])*(qs2*ds)); m3=fs_max(m3,static_cast<float>(d4[3])*(qs3*ds));
                    }
                    h0.push(m0,doc); h1.push(m1,doc); h2.push(m2,doc); h3.push(m3,doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        int32_t d4[4];
                        dot_nf4_4q_1d(qr0, qr1, qr2, qr3, d_nf4 + static_cast<size_t>(wi)*n_bytes, D, qb0, qb1, qb2, qb3, d4);
                        const float ds = fp16_bits_to_f32(d_sc_u16[wi]);
                        const int loc = wi - w0;
                        wb0[loc]=static_cast<float>(d4[0])*(qs0*ds); wb1[loc]=static_cast<float>(d4[1])*(qs1*ds);
                        wb2[loc]=static_cast<float>(d4[2])*(qs2*ds); wb3[loc]=static_cast<float>(d4[3])*(qs3*ds);
                    }
                    h0.push(reduce_window_scores(wb0, nw, agg_mode, hybrid_alpha), doc);
                    h1.push(reduce_window_scores(wb1, nw, agg_mode, hybrid_alpha), doc);
                    h2.push(reduce_window_scores(wb2, nw, agg_mode, hybrid_alpha), doc);
                    h3.push(reduce_window_scores(wb3, nw, agg_mode, hybrid_alpha), doc);
                }
            }
            tsz[qi+0]=h0.size; tsz[qi+1]=h1.size; tsz[qi+2]=h2.size; tsz[qi+3]=h3.size;
        }
        for (; qi < Q; ++qi) {
            FlatTopK h; h.init(tbuf + static_cast<size_t>(qi)*eff_k, eff_k);
            const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D;
            const float qs = q_sc[qi];
            const int32_t qb = q_bias[qi];
            float* wb0 = win_buf.data();
            for (int doc = d0; doc < d1; ++doc) {
                if (allow_bitset != nullptr && !bitset_allows_doc(allow_bitset, bitset_words, doc)) continue;
                const int w0 = doc_offsets[doc], w1 = doc_offsets[doc+1], nw = w1 - w0;
                if (nw <= 0) { h.push(-1e30f, doc); continue; }
                if (agg_mode == 0) {
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes, D, qb))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                        if (sc > mx) mx = sc;
                    }
                    h.push(mx, doc);
                } else {
                    for (int wi = w0; wi < w1; ++wi) {
                        wb0[wi - w0] = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes, D, qb))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                    }
                    h.push(reduce_window_scores(wb0, nw, agg_mode, hybrid_alpha), doc);
                }
            }
            tsz[qi] = h.size;
        }
    });

    FsVec<ScoreId> merged;
    merged.reserve(static_cast<size_t>(n_tasks * eff_k));
    for (int qi = 0; qi < Q; ++qi) {
        merged.clear();
        for (int tid = 0; tid < n_tasks; ++tid) {
            const int sz = heap_sizes[static_cast<size_t>(tid*Q + qi)];
            const ScoreId* src = flat_heaps.data() + static_cast<size_t>(tid*Q + qi)*eff_k;
            merged.append(src, static_cast<size_t>(sz));
        }
        topk_finalize_buf(merged.data(), static_cast<int>(merged.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

FS_API void FS_EXPORT(nf4_doc_topk)(
    const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q, int num_docs, int D, int agg_mode, float hybrid_alpha, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(nf4_doc_topk_filtered)(
        q_i8, q_sc_u16, d_nf4, d_sc_u16, doc_offsets, Q, num_docs, D, agg_mode, hybrid_alpha, top_k, max_threads,
        nullptr, 0, out_indices, out_scores
    );
}

FS_API void FS_EXPORT(binary_doc_rerank_nf4_filtered)(
    const uint8_t* __restrict__ q_bits, const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits, const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets, const int32_t* __restrict__ window_to_doc,
    int Q, int num_docs, int num_windows, int n_bytes_bin, int D_rerank,
    int win_top_r, int agg_mode, float hybrid_alpha, int top_k, int max_threads,
    const uint64_t* __restrict__ allow_bitset, int bitset_words,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi)
            for (int k = 0; k < top_k; ++k) { out_indices[static_cast<size_t>(qi)*top_k+k] = -1; out_scores[static_cast<size_t>(qi)*top_k+k] = -1e30f; }
    };
    if (num_docs <= 0 || num_windows <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    FsVec<int32_t> active_wins;
    int scan_wins = num_windows;
    if (allow_bitset != nullptr) {
        active_wins.reserve(static_cast<size_t>(num_windows));
        for (int wi = 0; wi < num_windows; ++wi) {
            const int32_t doc = window_to_doc[wi];
            if (doc >= 0 && doc < num_docs && bitset_allows_doc(allow_bitset, bitset_words, doc)) {
                active_wins.push_back(wi);
            }
        }
        scan_wins = static_cast<int>(active_wins.size());
        if (scan_wins == 0) { fill_empty(); return; }
    }

    const int eff_wr = fs_min(fs_max(1, win_top_r), scan_wins), eff_k = fs_min(top_k, num_docs);
    const int n_bytes_nf4 = (D_rerank + 1) / 2, hist_len = fs_max(1, n_bytes_bin * 8) + 1;

    FsVec<int8_t> q_eo(static_cast<size_t>(Q) * D_rerank);
    prepare_q_eo_i8(q_i8, Q, D_rerank, q_eo.data());
    FsVec<float> q_sc(static_cast<size_t>(Q));
    FsVec<int32_t> q_bias(static_cast<size_t>(Q));
    convert_fp16_array_to_f32(q_sc_u16, Q, q_sc.data());
    for (int qi = 0; qi < Q; ++qi) {
        q_bias[qi] = compute_q_nf4_vnni_bias(q_eo.data() + static_cast<size_t>(qi) * D_rerank, D_rerank);
    }

    int max_win_doc = 1;
    for (int doc = 0; doc < num_docs; ++doc) { int nw = doc_offsets[doc+1] - doc_offsets[doc]; if (nw > max_win_doc) max_win_doc = nw; }
    const int workers = detect_worker_threads(max_threads);
    const uint64_t work = static_cast<uint64_t>(Q) * static_cast<uint64_t>(scan_wins) * static_cast<uint64_t>(fs_max(1, n_bytes_bin));
    const int n_tasks = (workers <= 1 || work < (1ULL << 20)) ? 1 : fs_min(workers, fs_max(1, scan_wins / 2048));

    FsVec<uint16_t> dists(static_cast<size_t>(scan_wins));
    FsVec<int> shard_hists(static_cast<size_t>(n_tasks * hist_len)), merged_hist(static_cast<size_t>(hist_len));
    FsVec<uint8_t> seen_doc(static_cast<size_t>(num_docs), 0u);
    FsVec<int32_t> cand_docs; cand_docs.reserve(static_cast<size_t>(eff_wr));
    FsVec<float> win_buf(static_cast<size_t>(max_win_doc));
    FsVec<ScoreId> cand_heap; cand_heap.reserve(static_cast<size_t>(eff_k));

    for (int qi = 0; qi < Q; ++qi) {
        const uint8_t* qb = q_bits + static_cast<size_t>(qi) * n_bytes_bin;
        shard_hists.fill(0);
        parallel_for_chunks(n_tasks, [&](int tid) {
            const int s0 = static_cast<int>((static_cast<int64_t>(tid)*scan_wins)/n_tasks);
            const int s1 = static_cast<int>((static_cast<int64_t>(tid+1)*scan_wins)/n_tasks);
            int* h = shard_hists.data() + static_cast<size_t>(tid)*hist_len;
            for (int si = s0; si < s1; ++si) {
                const int wi = (allow_bitset == nullptr) ? si : active_wins[si];
                uint16_t d = static_cast<uint16_t>(hamming_distance(qb, d_bits+static_cast<size_t>(wi)*n_bytes_bin, n_bytes_bin));
                dists[si] = d; h[d] += 1;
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
        for (int si = 0; si < scan_wins; ++si) {
            uint16_t d = dists[si];
            bool take = (d < cut_u) || (d == cut_u && rem_eq > 0);
            if (d == cut_u && take) --rem_eq;
            if (take) {
                const int wi = (allow_bitset == nullptr) ? si : active_wins[si];
                int32_t doc = window_to_doc[wi];
                if (doc >= 0 && doc < num_docs && !seen_doc[doc]) { seen_doc[doc] = 1u; cand_docs.push_back(doc); }
            }
        }
        const int8_t* qr = q_eo.data() + static_cast<size_t>(qi)*D_rerank;
        const float qs = q_sc[qi];
        const int32_t qbias = q_bias[qi];
        cand_heap.clear();
        for (size_t ci = 0; ci < cand_docs.size(); ++ci) {
            int32_t doc = cand_docs[ci];
            seen_doc[doc] = 0u;
            const int w0 = doc_offsets[doc], w1 = doc_offsets[doc+1], nw = w1 - w0;
            if (nw <= 0) { topk_push(cand_heap, eff_k, -1e30f, doc); continue; }
            if (agg_mode == 0) {
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes_nf4, D_rerank, qbias))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                    if (sc > mx) mx = sc;
                }
                topk_push(cand_heap, eff_k, mx, doc);
            } else {
                for (int wi = w0; wi < w1; ++wi) {
                    win_buf[wi-w0] = static_cast<float>(dot_nf4_1q_1d(qr, d_nf4+static_cast<size_t>(wi)*n_bytes_nf4, D_rerank, qbias))*(qs*fp16_bits_to_f32(d_sc_u16[wi]));
                }
                topk_push(cand_heap, eff_k, reduce_window_scores(win_buf.data(), nw, agg_mode, hybrid_alpha), doc);
            }
        }
        topk_finalize_buf(cand_heap.data(), static_cast<int>(cand_heap.size()), eff_k, top_k,
                          out_indices + static_cast<size_t>(qi)*top_k, out_scores + static_cast<size_t>(qi)*top_k);
    }
}

FS_API void FS_EXPORT(binary_doc_rerank_nf4)(
    const uint8_t* __restrict__ q_bits, const int8_t* __restrict__ q_i8, const uint16_t* __restrict__ q_sc_u16,
    const uint8_t* __restrict__ d_bits, const uint8_t* __restrict__ d_nf4, const uint16_t* __restrict__ d_sc_u16,
    const int32_t* __restrict__ doc_offsets, const int32_t* __restrict__ window_to_doc,
    int Q, int num_docs, int num_windows, int n_bytes_bin, int D_rerank,
    int win_top_r, int agg_mode, float hybrid_alpha, int top_k, int max_threads,
    int32_t* __restrict__ out_indices, float* __restrict__ out_scores
) {
    FS_EXPORT(binary_doc_rerank_nf4_filtered)(
        q_bits, q_i8, q_sc_u16, d_bits, d_nf4, d_sc_u16, doc_offsets, window_to_doc,
        Q, num_docs, num_windows, n_bytes_bin, D_rerank, win_top_r, agg_mode, hybrid_alpha, top_k, max_threads,
        nullptr, 0, out_indices, out_scores
    );
}

} // extern "C"
"""

_RETRIEVAL_CPP_SOURCE = _RETRIEVAL_CPP_HEAD + _COMMON_RUNTIME_CPP + _RETRIEVAL_CPP_BODY

_X86_MULTI_ISA_DISPATCH_HEAD = r"""
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

#define FS_EXPORT_PARALLEL_RUNTIME 1
"""

_X86_MULTI_ISA_DISPATCH_BODY = r"""
namespace {

enum FsX86Tier : int {
    FS_TIER_PORTABLE = 0,
    FS_TIER_SSE42 = 1,
    FS_TIER_AVX2 = 2,
    FS_TIER_AVX2_VNNI = 3,
    FS_TIER_AVX512_BW = 4,
    FS_TIER_AVX512_VNNI = 5,
    FS_TIER_AVX512 = 6,
    FS_TIER_COUNT = 7,
};

static const char* const FS_TIER_NAMES[FS_TIER_COUNT] = {
    "portable_cpp",
    "sse42",
    "avx2",
    "avx2_vnni",
    "avx512_bw",
    "avx512_vnni",
    "avx512",
};

struct FsX86Caps {
    uint32_t tier_mask = 1u;  // bit 0 = portable_cpp always supported
    uint32_t xcr0 = 0u;
    int32_t family = 0;
    int32_t model = 0;
    int32_t stepping = -1;
    int32_t downclock_risk = 0;
    int auto_tier = FS_TIER_PORTABLE;
};

#if defined(__x86_64__) || defined(_M_X64)
static inline void fs_cpuid_count(
    uint32_t leaf, uint32_t subleaf,
    uint32_t& eax, uint32_t& ebx, uint32_t& ecx, uint32_t& edx
) {
    __asm__ __volatile__(
        "cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(leaf), "c"(subleaf)
    );
}

static inline uint64_t fs_xgetbv0() {
    uint32_t lo = 0, hi = 0;
    // Raw xgetbv opcode so -mno-avx -mno-xsave builds cleanly under both GCC & Clang.
    // Caller MUST verify CPUID.1:ECX.OSXSAVE[bit 27] == 1 first.
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0u));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}
#endif

static FsX86Caps detect_x86_caps_once() {
    FsX86Caps caps;
    caps.tier_mask = (1u << FS_TIER_PORTABLE);
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t max_leaf = 0, v_ebx = 0, v_ecx = 0, v_edx = 0;
    fs_cpuid_count(0u, 0u, max_leaf, v_ebx, v_ecx, v_edx);
    const bool is_intel = (v_ebx == 0x756e6547u && v_edx == 0x49656e69u && v_ecx == 0x6c65746eu);

    bool has_ssse3 = false, has_sse42 = false, has_popcnt = false;
    bool has_fma = false, has_f16c = false, has_avx = false, has_osxsave = false;
    bool has_avx2 = false, has_avx_vnni = false;
    bool has_avx512f = false, has_avx512bw = false, has_avx512dq = false, has_avx512vl = false;
    bool has_avx512_vnni = false, has_avx512_vpopcntdq = false;
    uint64_t xcr0 = 0ULL;

    if (max_leaf >= 1u) {
        uint32_t a1 = 0, b1 = 0, c1 = 0, d1 = 0;
        fs_cpuid_count(1u, 0u, a1, b1, c1, d1);
        const uint32_t base_fam = (a1 >> 8) & 0xFu;
        const uint32_t ext_fam = (a1 >> 20) & 0xFFu;
        const uint32_t base_mod = (a1 >> 4) & 0xFu;
        const uint32_t ext_mod = (a1 >> 16) & 0xFu;
        caps.family = static_cast<int32_t>((base_fam == 0xFu) ? (base_fam + ext_fam) : base_fam);
        caps.model = static_cast<int32_t>((base_fam == 6u || base_fam == 0xFu) ? ((ext_mod << 4) | base_mod) : base_mod);
        caps.stepping = static_cast<int32_t>(a1 & 0xFu);

        has_ssse3 = ((c1 >> 9) & 1u) != 0u;
        has_fma = ((c1 >> 12) & 1u) != 0u;
        has_sse42 = ((c1 >> 20) & 1u) != 0u;
        has_popcnt = ((c1 >> 23) & 1u) != 0u;
        has_osxsave = ((c1 >> 27) & 1u) != 0u;
        has_avx = ((c1 >> 28) & 1u) != 0u;
        has_f16c = ((c1 >> 29) & 1u) != 0u;
    }

    if (has_osxsave) {
        xcr0 = fs_xgetbv0();
    }
    caps.xcr0 = static_cast<uint32_t>(xcr0 & 0xFFFFFFFFULL);
    const bool os_avx = has_osxsave && ((xcr0 & 0x6ULL) == 0x6ULL);
    const bool os_avx512 = has_osxsave && ((xcr0 & 0xE6ULL) == 0xE6ULL);

    if (max_leaf >= 7u) {
        uint32_t a7 = 0, b7 = 0, c7 = 0, d7 = 0;
        fs_cpuid_count(7u, 0u, a7, b7, c7, d7);
        has_avx2 = ((b7 >> 5) & 1u) != 0u;
        has_avx512f = ((b7 >> 16) & 1u) != 0u;
        has_avx512dq = ((b7 >> 17) & 1u) != 0u;
        has_avx512bw = ((b7 >> 30) & 1u) != 0u;
        has_avx512vl = ((b7 >> 31) & 1u) != 0u;
        has_avx512_vnni = ((c7 >> 11) & 1u) != 0u;
        has_avx512_vpopcntdq = ((c7 >> 14) & 1u) != 0u;
        if (a7 >= 1u) {
            uint32_t a71 = 0, b71 = 0, c71 = 0, d71 = 0;
            fs_cpuid_count(7u, 1u, a71, b71, c71, d71);
            has_avx_vnni = ((a71 >> 4) & 1u) != 0u;
        }
    }

    const bool ok_sse42 = has_ssse3 && has_sse42 && has_popcnt;
    const bool ok_avx2 = ok_sse42 && os_avx && has_avx && has_avx2 && has_fma && has_f16c;
    const bool ok_avx2_vnni = ok_avx2 && has_avx_vnni;
    const bool ok_avx512_bw = ok_avx2 && os_avx512 && has_avx512f && has_avx512bw && has_avx512dq && has_avx512vl;
    const bool ok_avx512_vnni = ok_avx512_bw && has_avx512_vnni;
    const bool ok_avx512 = ok_avx512_vnni && has_avx512_vpopcntdq;

    if (ok_sse42) caps.tier_mask |= (1u << FS_TIER_SSE42);
    if (ok_avx2) caps.tier_mask |= (1u << FS_TIER_AVX2);
    if (ok_avx2_vnni) caps.tier_mask |= (1u << FS_TIER_AVX2_VNNI);
    if (ok_avx512_bw) caps.tier_mask |= (1u << FS_TIER_AVX512_BW);
    if (ok_avx512_vnni) caps.tier_mask |= (1u << FS_TIER_AVX512_VNNI);
    if (ok_avx512) caps.tier_mask |= (1u << FS_TIER_AVX512);

    bool downclock = false;
    if (ok_avx512_bw && !ok_avx512 && is_intel) {
        if (caps.family == 6 && caps.model == 85) {
            downclock = (caps.stepping < 8 || caps.stepping < 0);
        } else {
            downclock = true;
        }
    }
    caps.downclock_risk = downclock ? 1 : 0;

    const char* avoid_env = std::getenv("FAST_SILICON_AVOID_SKYLAKE_AVX512");
    const bool avoid_skylake = (avoid_env != nullptr && std::strcmp(avoid_env, "1") == 0);

    if (ok_avx512) caps.auto_tier = FS_TIER_AVX512;
    else if (ok_avx512_vnni) caps.auto_tier = (avoid_skylake && downclock) ? (ok_avx2_vnni ? FS_TIER_AVX2_VNNI : FS_TIER_AVX2) : FS_TIER_AVX512_VNNI;
    else if (ok_avx512_bw) caps.auto_tier = (avoid_skylake && downclock) ? (ok_avx2_vnni ? FS_TIER_AVX2_VNNI : FS_TIER_AVX2) : FS_TIER_AVX512_BW;
    else if (ok_avx2_vnni) caps.auto_tier = FS_TIER_AVX2_VNNI;
    else if (ok_avx2) caps.auto_tier = FS_TIER_AVX2;
    else if (ok_sse42) caps.auto_tier = FS_TIER_SSE42;
    else caps.auto_tier = FS_TIER_PORTABLE;
#endif
    return caps;
}

static std::once_flag g_caps_once;
static FsX86Caps g_caps;
static std::atomic<int> g_active_tier{FS_TIER_PORTABLE};

static int parse_tier_name(const char* name) {
    if (name == nullptr || name[0] == '\0' || std::strcmp(name, "auto") == 0) return -1;
    for (int i = 0; i < FS_TIER_COUNT; ++i) {
        if (std::strcmp(name, FS_TIER_NAMES[i]) == 0) return i;
    }
    return -2;
}

static void init_dispatch_state() {
    std::call_once(g_caps_once, []() {
        g_caps = detect_x86_caps_once();
        int chosen = g_caps.auto_tier;
        const char* env_req = std::getenv("FAST_SILICON_CPU_BACKEND");
        if (env_req != nullptr && env_req[0] != '\0') {
            int req = parse_tier_name(env_req);
            if (req >= 0 && req < FS_TIER_COUNT && ((g_caps.tier_mask & (1u << req)) != 0u)) {
                chosen = req;
            }
        }
        g_active_tier.store(chosen, std::memory_order_release);
    });
}

static inline int active_tier_idx() {
    init_dispatch_state();
    return g_active_tier.load(std::memory_order_acquire);
}

} // namespace

#define FS_DECL_TIER_FNS(P) \
extern "C" { \
void P##int8_scores(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, float*); \
void P##int8_topk(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int32_t*, float*); \
void P##int8_topk_filtered(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##binary_topr_rerank_int8(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*); \
void P##binary_topr_rerank_int8_filtered(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##int8_doc_topk(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, int32_t*, float*); \
void P##int8_doc_topk_filtered(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*); \
void P##binary_doc_rerank_int8(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, int32_t*, float*); \
void P##binary_doc_rerank_int8_filtered(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*); \
void P##rht_transform(const float*, int, int, uint64_t, int, int, float*); \
void P##pq4d_c16_pack_blocks(const uint8_t*, int, int, int, uint8_t*); \
void P##pq4d_c16_scores(const float*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, float*); \
void P##pq4d_c16_topk(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*); \
void P##pq4d_c16_topk_filtered(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*); \
void P##pq4d_c16_maxsim_scores(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, float*); \
void P##pq4d_c16_maxsim_scores_filtered(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*); \
void P##pq4d_c16_maxsim_topk_filtered(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*); \
void P##gw1b_4bq_scores(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, float*); \
void P##gw1b_4bq_topk(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, int32_t*, float*); \
void P##gw1b_4bq_topk_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##gw1b_1bq_score_dense(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, const uint64_t*, int, float*); \
void P##gw1b_1bq_topk_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##gw1b_1bq_maxsim_scores_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*); \
void P##gw1b_1bq_maxsim_topk_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*); \
void P##e8_2b_scores(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, float*); \
void P##e8_2b_scores_filtered(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, float*); \
void P##e8_2b_topk(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, int32_t*, float*); \
void P##e8_2b_topk_filtered(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##e8_2b_maxsim_scores_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*); \
void P##e8_2b_maxsim_topk_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*); \
void P##l5_r4_scores(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, float*); \
void P##l5_r4_scores_filtered(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, const uint64_t*, int, float*); \
void P##l5_r4_topk(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*); \
void P##l5_r4_topk_filtered(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##l5_r4_maxsim_scores_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*); \
void P##l5_r4_maxsim_topk_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*); \
void P##nf4_quantize(const float*, int, int, int, uint64_t, int, uint8_t*, uint16_t*, uint8_t*, int); \
void P##nf4_scores(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, float*); \
void P##nf4_topk(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int32_t*, float*); \
void P##nf4_topk_filtered(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##binary_topr_rerank_nf4(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*); \
void P##binary_topr_rerank_nf4_filtered(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*); \
void P##nf4_doc_topk(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, int32_t*, float*); \
void P##nf4_doc_topk_filtered(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*); \
void P##binary_doc_rerank_nf4(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, int32_t*, float*); \
void P##binary_doc_rerank_nf4_filtered(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*); \
}

FS_DECL_TIER_FNS(fs_tier_portable_cpp_)
FS_DECL_TIER_FNS(fs_tier_sse42_)
FS_DECL_TIER_FNS(fs_tier_avx2_)
FS_DECL_TIER_FNS(fs_tier_avx2_vnni_)
FS_DECL_TIER_FNS(fs_tier_avx512_bw_)
FS_DECL_TIER_FNS(fs_tier_avx512_vnni_)
FS_DECL_TIER_FNS(fs_tier_avx512_)

#define FS_DISPATCH_TABLE(fn_name, FnType) \
    static FnType const tbl[FS_TIER_COUNT] = { \
        fs_tier_portable_cpp_##fn_name, \
        fs_tier_sse42_##fn_name, \
        fs_tier_avx2_##fn_name, \
        fs_tier_avx2_vnni_##fn_name, \
        fs_tier_avx512_bw_##fn_name, \
        fs_tier_avx512_vnni_##fn_name, \
        fs_tier_avx512_##fn_name, \
    }

#if defined(__GNUC__) || defined(__clang__)
#define FS_DISP_API __attribute__((visibility("default")))
#else
#define FS_DISP_API
#endif

extern "C" {

FS_DISP_API int fast_cpu_probe_x86_isa(
    uint32_t* out_tier_mask,
    uint32_t* out_xcr0,
    int32_t* out_family,
    int32_t* out_model,
    int32_t* out_stepping,
    int32_t* out_downclock_risk
) {
    init_dispatch_state();
    if (out_tier_mask) *out_tier_mask = g_caps.tier_mask;
    if (out_xcr0) *out_xcr0 = g_caps.xcr0;
    if (out_family) *out_family = g_caps.family;
    if (out_model) *out_model = g_caps.model;
    if (out_stepping) *out_stepping = g_caps.stepping;
    if (out_downclock_risk) *out_downclock_risk = g_caps.downclock_risk;
    return g_active_tier.load(std::memory_order_acquire);
}

FS_DISP_API const char* fast_cpu_active_isa_name(void) {
    return FS_TIER_NAMES[active_tier_idx()];
}

FS_DISP_API int fast_cpu_set_runtime_isa_override(const char* tier_name) {
    init_dispatch_state();
    int req = parse_tier_name(tier_name);
    if (req == -1) {
        g_active_tier.store(g_caps.auto_tier, std::memory_order_release);
        return 0;
    }
    if (req < 0 || req >= FS_TIER_COUNT) return -1;
    if ((g_caps.tier_mask & (1u << req)) == 0u) return -2;
    g_active_tier.store(req, std::memory_order_release);
    return 0;
}

FS_DISP_API void fast_cpu_int8_scores(const int8_t* a, const uint16_t* b, const int8_t* c, const uint16_t* d, int e, int f, int g, int h, float* i) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, float*);
    FS_DISPATCH_TABLE(int8_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i);
}

FS_DISP_API void fast_cpu_int8_topk(const int8_t* a, const uint16_t* b, const int8_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int32_t* j, float* k) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(int8_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k);
}

FS_DISP_API void fast_cpu_int8_topk_filtered(const int8_t* a, const uint16_t* b, const int8_t* c, const uint16_t* d, int e, int f, int g, int h, int i, const uint64_t* bs, int bw, int32_t* j, float* k) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(int8_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, bs, bw, j, k);
}

FS_DISP_API void fast_cpu_binary_topr_rerank_int8(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const int8_t* e, const uint16_t* f, int g, int h, int i, int j, int k, int l, int m, int32_t* n, float* o) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_topr_rerank_int8, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o);
}

FS_DISP_API void fast_cpu_binary_topr_rerank_int8_filtered(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const int8_t* e, const uint16_t* f, int g, int h, int i, int j, int k, int l, int m, const uint64_t* bs, int bw, int32_t* n, float* o) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_topr_rerank_int8_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, bs, bw, n, o);
}

FS_DISP_API void fast_cpu_int8_doc_topk(const int8_t* a, const uint16_t* b, const int8_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, float j, int k, int l, int32_t* m, float* n) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(int8_doc_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n);
}

FS_DISP_API void fast_cpu_int8_doc_topk_filtered(const int8_t* a, const uint16_t* b, const int8_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, float j, int k, int l, const uint64_t* bs, int bw, int32_t* m, float* n) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(int8_doc_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, bs, bw, m, n);
}

FS_DISP_API void fast_cpu_binary_doc_rerank_int8(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const int8_t* e, const uint16_t* f, const int32_t* g, const int32_t* h, int i, int j, int k, int l, int m, int n, int o, float p, int q, int r, int32_t* s, float* t) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_doc_rerank_int8, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t);
}

FS_DISP_API void fast_cpu_binary_doc_rerank_int8_filtered(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const int8_t* e, const uint16_t* f, const int32_t* g, const int32_t* h, int i, int j, int k, int l, int m, int n, int o, float p, int q, int r, const uint64_t* bs, int bw, int32_t* s, float* t) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_doc_rerank_int8_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, bs, bw, s, t);
}

FS_DISP_API void fast_cpu_rht_transform(const float* a, int b, int c, uint64_t d, int e, int f, float* g) {
    using Fn = void(*)(const float*, int, int, uint64_t, int, int, float*);
    FS_DISPATCH_TABLE(rht_transform, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g);
}

FS_DISP_API void fast_cpu_pq4d_c16_pack_blocks(const uint8_t* a, int b, int c, int d, uint8_t* e) {
    using Fn = void(*)(const uint8_t*, int, int, int, uint8_t*);
    FS_DISPATCH_TABLE(pq4d_c16_pack_blocks, Fn);
    tbl[active_tier_idx()](a, b, c, d, e);
}

FS_DISP_API void fast_cpu_pq4d_c16_scores(const float* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, int f, int g, int h, int i, int j, float* k) {
    using Fn = void(*)(const float*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, float*);
    FS_DISPATCH_TABLE(pq4d_c16_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k);
}

FS_DISP_API void fast_cpu_pq4d_c16_topk(const float* a, const float* b, const float* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, int g, int h, int i, int j, int k, int l, int m, int32_t* n, float* o) {
    using Fn = void(*)(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(pq4d_c16_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o);
}

FS_DISP_API void fast_cpu_pq4d_c16_topk_filtered(const float* a, const float* b, const float* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, int g, int h, int i, int j, int k, int l, int m, const uint64_t* bs, int bw, const int32_t* bi, int nb, int32_t* n, float* o) {
    using Fn = void(*)(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(pq4d_c16_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, bs, bw, bi, nb, n, o);
}

FS_DISP_API void fast_cpu_pq4d_c16_maxsim_scores(const float* a, const float* b, const float* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, const int32_t* g, int h, int i, int j, int k, int l, int m, float* n) {
    using Fn = void(*)(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, float*);
    FS_DISPATCH_TABLE(pq4d_c16_maxsim_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n);
}

FS_DISP_API void fast_cpu_pq4d_c16_maxsim_scores_filtered(const float* a, const float* b, const float* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, const int32_t* g, int h, int i, int j, int k, int l, int m, const uint64_t* bs, int bw, const int32_t* di, int nd, float* n) {
    using Fn = void(*)(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
    FS_DISPATCH_TABLE(pq4d_c16_maxsim_scores_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, bs, bw, di, nd, n);
}

FS_DISP_API void fast_cpu_pq4d_c16_maxsim_topk_filtered(const float* a, const float* b, const float* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, const int32_t* g, int h, int i, int j, int tk, int k, int l, int m, const uint64_t* bs, int bw, const int32_t* di, int nd, int32_t* oi, float* os) {
    using Fn = void(*)(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(pq4d_c16_maxsim_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, tk, k, l, m, bs, bw, di, nd, oi, os);
}

FS_DISP_API void fast_cpu_gw1b_4bq_scores(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, int f, int g, int h, int i, float* j) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, float*);
    FS_DISPATCH_TABLE(gw1b_4bq_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j);
}

FS_DISP_API void fast_cpu_gw1b_4bq_topk(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, int f, int g, int h, int i, int j, int32_t* k, float* l) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(gw1b_4bq_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l);
}

FS_DISP_API void fast_cpu_gw1b_4bq_topk_filtered(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, int f, int g, int h, int i, int j, const uint64_t* bs, int bw, int32_t* k, float* l) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(gw1b_4bq_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, bs, bw, k, l);
}

FS_DISP_API void fast_cpu_gw1b_1bq_score_dense(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, int f, int g, int h, int i, const uint64_t* bs, int bw, float* j) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, const uint64_t*, int, float*);
    FS_DISPATCH_TABLE(gw1b_1bq_score_dense, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, bs, bw, j);
}

FS_DISP_API void fast_cpu_gw1b_1bq_topk_filtered(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, int f, int g, int h, int i, int j, const uint64_t* bs, int bw, int32_t* k, float* l) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(gw1b_1bq_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, bs, bw, k, l);
}

FS_DISP_API void fast_cpu_gw1b_1bq_maxsim_scores_filtered(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, const int32_t* f, int g, int h, int i, int j, int k, const uint64_t* bs, int bw, const int32_t* di, int nd, float* o) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
    FS_DISPATCH_TABLE(gw1b_1bq_maxsim_scores_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, bs, bw, di, nd, o);
}

FS_DISP_API void fast_cpu_gw1b_1bq_maxsim_topk_filtered(const uint8_t* a, const float* b, const float* c, const uint8_t* d, const uint16_t* e, const int32_t* f, int g, int h, int i, int tk, int j, int k, const uint64_t* bs, int bw, const int32_t* di, int nd, int32_t* oi, float* os) {
    using Fn = void(*)(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(gw1b_1bq_maxsim_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, tk, j, k, bs, bw, di, nd, oi, os);
}

FS_DISP_API void fast_cpu_e8_2b_scores(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, float* j) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, float*);
    FS_DISPATCH_TABLE(e8_2b_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j);
}

FS_DISP_API void fast_cpu_e8_2b_scores_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, const uint64_t* bs, int bw, float* j) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, float*);
    FS_DISPATCH_TABLE(e8_2b_scores_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, bs, bw, j);
}

FS_DISP_API void fast_cpu_e8_2b_topk(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int j, int32_t* k, float* l) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(e8_2b_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l);
}

FS_DISP_API void fast_cpu_e8_2b_topk_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int j, const uint64_t* bs, int bw, int32_t* k, float* l) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(e8_2b_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, bs, bw, k, l);
}

FS_DISP_API void fast_cpu_e8_2b_maxsim_scores_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, int j, int k, const uint64_t* bs, int bw, const int32_t* di, int nd, float* o) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
    FS_DISPATCH_TABLE(e8_2b_maxsim_scores_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, bs, bw, di, nd, o);
}

FS_DISP_API void fast_cpu_e8_2b_maxsim_topk_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, int tk, int j, int k, const uint64_t* bs, int bw, const int32_t* di, int nd, int32_t* oi, float* os) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(e8_2b_maxsim_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, tk, j, k, bs, bw, di, nd, oi, os);
}

FS_DISP_API void fast_cpu_l5_r4_scores(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int j, float* k) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, float*);
    FS_DISPATCH_TABLE(l5_r4_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k);
}

FS_DISP_API void fast_cpu_l5_r4_scores_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int j, const uint64_t* bs, int bw, float* k) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, const uint64_t*, int, float*);
    FS_DISPATCH_TABLE(l5_r4_scores_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, bs, bw, k);
}

FS_DISP_API void fast_cpu_l5_r4_topk(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int j, int k, int32_t* l, float* m) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(l5_r4_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m);
}

FS_DISP_API void fast_cpu_l5_r4_topk_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int j, int k, const uint64_t* bs, int bw, int32_t* l, float* m) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(l5_r4_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, bs, bw, l, m);
}

FS_DISP_API void fast_cpu_l5_r4_maxsim_scores_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, int j, int k, int l, const uint64_t* bs, int bw, const int32_t* di, int nd, float* o) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
    FS_DISPATCH_TABLE(l5_r4_maxsim_scores_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, bs, bw, di, nd, o);
}

FS_DISP_API void fast_cpu_l5_r4_maxsim_topk_filtered(const float* a, const float* b, const uint32_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, int j, int tk, int k, int l, const uint64_t* bs, int bw, const int32_t* di, int nd, int32_t* oi, float* os) {
    using Fn = void(*)(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(l5_r4_maxsim_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, tk, k, l, bs, bw, di, nd, oi, os);
}

FS_DISP_API void fast_cpu_nf4_quantize(const float* a, int b, int c, int d, uint64_t e, int f, uint8_t* g, uint16_t* h, uint8_t* i, int j) {
    using Fn = void(*)(const float*, int, int, int, uint64_t, int, uint8_t*, uint16_t*, uint8_t*, int);
    FS_DISPATCH_TABLE(nf4_quantize, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j);
}

FS_DISP_API void fast_cpu_nf4_scores(const int8_t* a, const uint16_t* b, const uint8_t* c, const uint16_t* d, int e, int f, int g, int h, float* i) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, float*);
    FS_DISPATCH_TABLE(nf4_scores, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i);
}

FS_DISP_API void fast_cpu_nf4_topk(const int8_t* a, const uint16_t* b, const uint8_t* c, const uint16_t* d, int e, int f, int g, int h, int i, int32_t* j, float* k) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(nf4_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k);
}

FS_DISP_API void fast_cpu_nf4_topk_filtered(const int8_t* a, const uint16_t* b, const uint8_t* c, const uint16_t* d, int e, int f, int g, int h, int i, const uint64_t* bs, int bw, int32_t* j, float* k) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(nf4_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, bs, bw, j, k);
}

FS_DISP_API void fast_cpu_binary_topr_rerank_nf4(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, int g, int h, int i, int j, int k, int l, int m, int32_t* n, float* o) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_topr_rerank_nf4, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o);
}

FS_DISP_API void fast_cpu_binary_topr_rerank_nf4_filtered(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, int g, int h, int i, int j, int k, int l, int m, const uint64_t* bs, int bw, int32_t* n, float* o) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_topr_rerank_nf4_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, bs, bw, n, o);
}

FS_DISP_API void fast_cpu_nf4_doc_topk(const int8_t* a, const uint16_t* b, const uint8_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, float j, int k, int l, int32_t* m, float* n) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(nf4_doc_topk, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n);
}

FS_DISP_API void fast_cpu_nf4_doc_topk_filtered(const int8_t* a, const uint16_t* b, const uint8_t* c, const uint16_t* d, const int32_t* e, int f, int g, int h, int i, float j, int k, int l, const uint64_t* bs, int bw, int32_t* m, float* n) {
    using Fn = void(*)(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(nf4_doc_topk_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, bs, bw, m, n);
}

FS_DISP_API void fast_cpu_binary_doc_rerank_nf4(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, const int32_t* g, const int32_t* h, int i, int j, int k, int l, int m, int n, int o, float p, int q, int r, int32_t* s, float* t) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_doc_rerank_nf4, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t);
}

FS_DISP_API void fast_cpu_binary_doc_rerank_nf4_filtered(const uint8_t* a, const int8_t* b, const uint16_t* c, const uint8_t* d, const uint8_t* e, const uint16_t* f, const int32_t* g, const int32_t* h, int i, int j, int k, int l, int m, int n, int o, float p, int q, int r, const uint64_t* bs, int bw, int32_t* s, float* t) {
    using Fn = void(*)(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, const int32_t*, int, int, int, int, int, int, int, float, int, int, const uint64_t*, int, int32_t*, float*);
    FS_DISPATCH_TABLE(binary_doc_rerank_nf4_filtered, Fn);
    tbl[active_tier_idx()](a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, bs, bw, s, t);
}

} // extern "C"
"""

_X86_MULTI_ISA_DISPATCH_CPP = (
    _X86_MULTI_ISA_DISPATCH_HEAD + _COMMON_RUNTIME_CPP + _X86_MULTI_ISA_DISPATCH_BODY
)

_BM25_CPP_HEAD = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
"""

_BM25_CPP_BODY = r"""
namespace {

static inline bool bm25_bitset_allows_doc(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int doc_id
) {
    if (allow_bitset == nullptr) return true;
    const int w = doc_id >> 6;
    if (w < 0 || w >= bitset_words) return false;
    return ((allow_bitset[w] >> (doc_id & 63)) & 1ULL) != 0ULL;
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

void fast_cpu_bm25_topk_filtered(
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
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    (void)block_size;
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (num_docs <= 0 || num_windows <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    const int eff_k = std::min(top_k, num_docs);
    const bool has_blocks = (
        allow_bitset == nullptr
        && term_blk_offsets != nullptr
        && blk_max_doc != nullptr
        && blk_max_score != nullptr
        && term_max_score != nullptr
        && doc_offsets == nullptr
    );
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
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (!bm25_bitset_allows_doc(allow_bitset, bitset_words, d)) continue;
                        out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                        out_scores[static_cast<size_t>(qi) * top_k + filled] = 0.0f;
                        ++filled;
                    }
                } else {
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (!bm25_bitset_allows_doc(allow_bitset, bitset_words, d)) continue;
                        if (doc_offsets[d + 1] > doc_offsets[d]) {
                            out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                            out_scores[static_cast<size_t>(qi) * top_k + filled] = 0.0f;
                            ++filled;
                        }
                    }
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (!bm25_bitset_allows_doc(allow_bitset, bitset_words, d)) continue;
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
                if (allow_bitset != nullptr && doc_offsets == nullptr && !bm25_bitset_allows_doc(allow_bitset, bitset_words, wid)) continue;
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
                if (heap.empty()) {
                    for (int32_t doc : touched) topk_push(heap, eff_k, acc[doc], doc);
                }
                for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                    if (!seen[doc] && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc)) topk_push(heap, eff_k, 0.0f, doc);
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
            if (doc >= 0 && doc < num_docs && !doc_seen[doc] && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc)) {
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
                if (!doc_seen[doc] && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc) && (doc_offsets[doc + 1] > doc_offsets[doc])) topk_push(heap, eff_k, 0.0f, doc);
            }
            for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                if (!doc_seen[doc] && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc) && (doc_offsets[doc + 1] <= doc_offsets[doc])) topk_push(heap, eff_k, -1e30f, doc);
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
    fast_cpu_bm25_topk_filtered(
        term_offsets, posting_doc_ids, posting_scores, term_blk_offsets, blk_max_doc, blk_max_score, term_max_score,
        doc_offsets, window_to_doc, num_windows, num_docs, block_size, agg_mode, hybrid_alpha, positive_only,
        Q, q_offsets, q_tids, q_tfs, top_k, max_threads, nullptr, 0, out_indices, out_scores
    );
}

} // extern "C"
"""

_BM25_CPP_SOURCE = _BM25_CPP_HEAD + _COMMON_RUNTIME_CPP + _BM25_CPP_BODY

_LOOMKV_CPP_HEAD = r"""
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if (defined(__aarch64__) || defined(_M_ARM64)) && (!defined(FS_ENABLE_DOTPROD) || FS_ENABLE_DOTPROD)
#include <arm_neon.h>
#define FS_LOOMKV_NEON 1
#else
#define FS_LOOMKV_NEON 0
#endif
"""

_LOOMKV_CPP_BODY = r"""
namespace {

constexpr uint32_t kLoomContainerHeaderBytes = 16u;
constexpr uint32_t kLoomChunkHeaderBytes = 16u;
constexpr uint32_t kLoomBlockElems = 128u;
constexpr uint32_t kLoomBlockCodeBytes = 48u;  // 128 * 3 / 8
constexpr uint32_t kLoomDefaultChunkElems = 32768u;
constexpr uint64_t kLoomMaxElems = 0x7FFFFFFFULL;
constexpr uint64_t kLoomMaxChunks = (1ULL << 24);

struct LoomContainerHeader {
    uint8_t magic[4];
    uint8_t version;
    uint8_t mode;
    uint16_t flags;
    uint32_t total_elems;
    uint32_t chunk_elems;
};
static_assert(sizeof(LoomContainerHeader) == kLoomContainerHeaderBytes, "LoomContainerHeader must be 16 bytes");

struct LoomChunkHeader {
    uint32_t n_elems;
    uint32_t n_escapes;
    uint8_t mode;
    uint8_t lut[7];
};
static_assert(sizeof(LoomChunkHeader) == kLoomChunkHeaderBytes, "LoomChunkHeader must be 16 bytes");

static inline uint64_t loomkv_max_chunk_bytes_u64(uint32_t n_elems) {
    const uint64_t n_blocks = static_cast<uint64_t>(n_elems) / kLoomBlockElems;
    const uint64_t tail_elems = static_cast<uint64_t>(n_elems) % kLoomBlockElems;
    return static_cast<uint64_t>(kLoomChunkHeaderBytes)
         + n_blocks * (static_cast<uint64_t>(kLoomBlockElems) + kLoomBlockCodeBytes + kLoomBlockElems)
         + tail_elems * 2ULL;
}

static inline uint32_t loomkv_read_u32(const uint8_t* ptr) {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

static inline void loomkv_write_u32(uint8_t* ptr, uint32_t v) {
    std::memcpy(ptr, &v, sizeof(v));
}

static void loomkv_build_top7_lut(
    const uint16_t* src,
    uint32_t n_elems,
    uint8_t mode,
    uint32_t hist_stride,
    uint8_t lut_out[7]
) {
    uint32_t hist[256] = {0};
    // Stride-9 sampling (~1/9 elements, coprime to power-of-2 head_dim) for >= 4096 elems; exact scan below.
    uint32_t stride = hist_stride;
    if (stride == 0u) {
        stride = (n_elems >= 4096u) ? 9u : 1u;
    }
    if (mode == 0u) {
        for (uint32_t i = 0u; i < n_elems; i += stride) {
            hist[src[i] >> 8]++;
        }
    } else {
        for (uint32_t i = 0u; i < n_elems; i += stride) {
            hist[(src[i] >> 7) & 0xFFu]++;
        }
    }
    uint16_t order[256];
    for (uint16_t i = 0u; i < 256u; ++i) order[i] = i;
    std::partial_sort(order, order + 7, order + 256, [&](uint16_t a, uint16_t b) {
        if (hist[a] != hist[b]) return hist[a] > hist[b];
        return a < b;
    });
    for (int i = 0; i < 7; ++i) {
        lut_out[i] = static_cast<uint8_t>(order[i]);
    }
}

#if FS_LOOMKV_NEON

static inline void loomkv_split_u16x16_neon(
    const uint16_t* src,
    uint8_t mode,
    uint8x16_t& lo_out,
    uint8x16_t& hi_out
) {
    if (mode == 0u) {
        const uint8x16x2_t pair = vld2q_u8(reinterpret_cast<const uint8_t*>(src));
        lo_out = pair.val[0];
        hi_out = pair.val[1];
    } else {
        const uint16x8_t a = vld1q_u16(src);
        const uint16x8_t b = vld1q_u16(src + 8);
        const uint16x8_t ra = vorrq_u16(vshlq_n_u16(a, 1), vshrq_n_u16(a, 15));
        const uint16x8_t rb = vorrq_u16(vshlq_n_u16(b, 1), vshrq_n_u16(b, 15));
        const uint8x16_t ba = vreinterpretq_u8_u16(ra);
        const uint8x16_t bb = vreinterpretq_u8_u16(rb);
        lo_out = vuzp1q_u8(ba, bb);
        hi_out = vuzp2q_u8(ba, bb);
    }
}

static inline void loomkv_merge_u16x16_neon(
    uint16_t* dst,
    uint8_t mode,
    uint8x16_t lo_in,
    uint8x16_t hi_in
) {
    if (mode == 0u) {
        uint8x16x2_t pair;
        pair.val[0] = lo_in;
        pair.val[1] = hi_in;
        vst2q_u8(reinterpret_cast<uint8_t*>(dst), pair);
    } else {
        const uint8x16_t ba = vzip1q_u8(lo_in, hi_in);
        const uint8x16_t bb = vzip2q_u8(lo_in, hi_in);
        const uint16x8_t ra = vreinterpretq_u16_u8(ba);
        const uint16x8_t rb = vreinterpretq_u16_u8(bb);
        const uint16x8_t a = vorrq_u16(vshrq_n_u16(ra, 1), vshlq_n_u16(ra, 15));
        const uint16x8_t b = vorrq_u16(vshrq_n_u16(rb, 1), vshlq_n_u16(rb, 15));
        vst1q_u16(dst, a);
        vst1q_u16(dst + 8, b);
    }
}

static inline uint8x16_t loomkv_encode_hi16_neon(
    uint8x16_t hi,
    const uint8x16_t lut_v[7],
    const uint8x16_t code_v[7],
    uint8x16_t v7
) {
    uint8x16_t c = v7;
    c = vbslq_u8(vceqq_u8(hi, lut_v[0]), code_v[0], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[1]), code_v[1], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[2]), code_v[2], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[3]), code_v[3], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[4]), code_v[4], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[5]), code_v[5], c);
    c = vbslq_u8(vceqq_u8(hi, lut_v[6]), code_v[6], c);
    return c;
}

static inline uint16_t loomkv_movemask_u8_neon(uint8x16_t cmp) {
    static constexpr uint8_t kBitWeights[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    const uint8x16_t bits = vandq_u8(cmp, vld1q_u8(kBitWeights));
    const uint8_t lo = vaddv_u8(vget_low_u8(bits));
    const uint8_t hi = vaddv_u8(vget_high_u8(bits));
    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
}

static inline uint32_t loomkv_append_escapes_16_neon(
    uint8x16_t c,
    uint8x16_t hi,
    uint8x16_t v7,
    uint8_t* esc_out
) {
    if (__builtin_expect(vmaxvq_u8(c) < 7u, 1)) {
        return 0u;
    }
    const uint16_t mask = loomkv_movemask_u8_neon(vceqq_u8(c, v7));
    alignas(16) uint8_t h_arr[16];
    vst1q_u8(h_arr, hi);
    uint32_t m = mask;
    uint32_t cnt = 0u;
    while (m != 0u) {
        const int lane = __builtin_ctz(m);
        esc_out[cnt++] = h_arr[lane];
        m &= (m - 1u);
    }
    return cnt;
}

static inline uint8x16_t loomkv_patch_escapes_16_neon(
    uint8x16_t c,
    uint8x16_t hi,
    uint8x16_t v7,
    const uint8_t*& esc_ptr,
    const uint8_t* esc_end,
    bool& ok
) {
    if (__builtin_expect(vmaxvq_u8(c) < 7u, 1)) {
        return hi;
    }
    const uint16_t mask = loomkv_movemask_u8_neon(vceqq_u8(c, v7));
    const size_t cnt = static_cast<size_t>(__builtin_popcount(mask));
    if (__builtin_expect(static_cast<size_t>(esc_end - esc_ptr) < cnt, 0)) {
        ok = false;
        return hi;
    }
    alignas(16) uint8_t h_arr[16];
    vst1q_u8(h_arr, hi);
    uint32_t m = mask;
    while (m != 0u) {
        const int lane = __builtin_ctz(m);
        h_arr[lane] = *esc_ptr++;
        m &= (m - 1u);
    }
    return vld1q_u8(h_arr);
}

#else

static inline void loomkv_split_u16_scalar(uint16_t x, uint8_t mode, uint8_t& lo_out, uint8_t& hi_out) {
    if (mode == 0u) {
        lo_out = static_cast<uint8_t>(x & 0xFFu);
        hi_out = static_cast<uint8_t>(x >> 8);
    } else {
        const uint16_t r = static_cast<uint16_t>((x << 1) | (x >> 15));
        lo_out = static_cast<uint8_t>(r & 0xFFu);
        hi_out = static_cast<uint8_t>(r >> 8);
    }
}

static inline uint16_t loomkv_merge_u16_scalar(uint8_t lo_in, uint8_t hi_in, uint8_t mode) {
    const uint16_t r = static_cast<uint16_t>(lo_in) | (static_cast<uint16_t>(hi_in) << 8);
    if (mode == 0u) {
        return r;
    }
    return static_cast<uint16_t>((r >> 1) | (r << 15));
}

#endif

static uint32_t loomkv_encode_chunk_impl(
    const uint16_t* src,
    uint32_t n_elems,
    uint8_t mode,
    uint32_t hist_stride,
    uint8_t* dst,
    uint64_t dst_cap
) {
    if (mode > 1u) return 0u;
    const uint64_t max_needed = loomkv_max_chunk_bytes_u64(n_elems);
    if (dst_cap < max_needed) {
        return 0u;
    }
    const uint32_t n_blocks = n_elems / kLoomBlockElems;
    const uint32_t tail_elems = n_elems % kLoomBlockElems;
    const uint64_t lo_bytes = static_cast<uint64_t>(n_blocks) * kLoomBlockElems;
    const uint64_t code_bytes = static_cast<uint64_t>(n_blocks) * kLoomBlockCodeBytes;
    const uint64_t tail_bytes = static_cast<uint64_t>(tail_elems) * 2ULL;

    uint8_t lut[7];
    loomkv_build_top7_lut(src, n_elems, mode, hist_stride, lut);

    uint8_t* lo_ptr = dst + kLoomChunkHeaderBytes;
    uint8_t* code_ptr = lo_ptr + lo_bytes;
    uint8_t* esc_base = code_ptr + code_bytes;
    uint32_t n_escapes = 0u;

#if FS_LOOMKV_NEON
    uint8x16_t lut_v[7];
    uint8x16_t code_v[7];
    for (int i = 0; i < 7; ++i) {
        lut_v[i] = vdupq_n_u8(lut[i]);
        code_v[i] = vdupq_n_u8(static_cast<uint8_t>(i));
    }
    const uint8x16_t v7 = vdupq_n_u8(7u);
    const uint8x16_t mask1 = vdupq_n_u8(1u);
    const uint8x16_t mask3 = vdupq_n_u8(3u);

    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const uint16_t* bsrc = src + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;

        uint8x16_t lo[8], hi[8], c[8];
        for (int g = 0; g < 8; ++g) {
            loomkv_split_u16x16_neon(bsrc + g * 16, mode, lo[g], hi[g]);
            vst1q_u8(blo + g * 16, lo[g]);
            c[g] = loomkv_encode_hi16_neon(hi[g], lut_v, code_v, v7);
            n_escapes += loomkv_append_escapes_16_neon(c[g], hi[g], v7, esc_base + n_escapes);
        }

        const uint8x16_t p0 = vorrq_u8(
            vorrq_u8(c[0], vshlq_n_u8(c[1], 3)),
            vshlq_n_u8(vandq_u8(c[2], mask3), 6));
        const uint8x16_t p1 = vorrq_u8(
            vorrq_u8(vshrq_n_u8(c[2], 2), vshlq_n_u8(c[3], 1)),
            vorrq_u8(vshlq_n_u8(c[4], 4), vshlq_n_u8(vandq_u8(c[5], mask1), 7)));
        const uint8x16_t p2 = vorrq_u8(
            vorrq_u8(vshrq_n_u8(c[5], 1), vshlq_n_u8(c[6], 2)),
            vshlq_n_u8(c[7], 5));

        vst1q_u8(bcode + 0, p0);
        vst1q_u8(bcode + 16, p1);
        vst1q_u8(bcode + 32, p2);
    }
#else
    uint8_t inv_lut[256];
    std::memset(inv_lut, 7, sizeof(inv_lut));
    for (uint8_t i = 0u; i < 7u; ++i) {
        inv_lut[lut[i]] = i;
    }

    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const uint16_t* bsrc = src + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;

        uint8_t codes[8][16];
        for (int g = 0; g < 8; ++g) {
            for (int lane = 0; lane < 16; ++lane) {
                uint8_t lo_b = 0u, hi_b = 0u;
                loomkv_split_u16_scalar(bsrc[g * 16 + lane], mode, lo_b, hi_b);
                blo[g * 16 + lane] = lo_b;
                const uint8_t cd = inv_lut[hi_b];
                codes[g][lane] = cd;
                if (cd == 7u) {
                    esc_base[n_escapes++] = hi_b;
                }
            }
        }
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t c0 = codes[0][lane];
            const uint8_t c1 = codes[1][lane];
            const uint8_t c2 = codes[2][lane];
            const uint8_t c3 = codes[3][lane];
            const uint8_t c4 = codes[4][lane];
            const uint8_t c5 = codes[5][lane];
            const uint8_t c6 = codes[6][lane];
            const uint8_t c7 = codes[7][lane];
            bcode[0 + lane] = static_cast<uint8_t>(c0 | (c1 << 3) | ((c2 & 3u) << 6));
            bcode[16 + lane] = static_cast<uint8_t>((c2 >> 2) | (c3 << 1) | (c4 << 4) | ((c5 & 1u) << 7));
            bcode[32 + lane] = static_cast<uint8_t>((c5 >> 1) | (c6 << 2) | (c7 << 5));
        }
    }
#endif

    uint8_t* tail_dst = esc_base + n_escapes;
    if (tail_elems > 0u) {
        std::memcpy(tail_dst, src + static_cast<size_t>(n_blocks) * kLoomBlockElems, static_cast<size_t>(tail_bytes));
    }

    LoomChunkHeader hdr;
    hdr.n_elems = n_elems;
    hdr.n_escapes = n_escapes;
    hdr.mode = mode;
    std::memcpy(hdr.lut, lut, 7);
    std::memcpy(dst, &hdr, kLoomChunkHeaderBytes);

    const uint64_t total_out = static_cast<uint64_t>(kLoomChunkHeaderBytes) + lo_bytes + code_bytes + n_escapes + tail_bytes;
    return static_cast<uint32_t>(total_out);
}

static int loomkv_decode_chunk_impl(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst,
    uint32_t expected_elems,
    uint8_t expected_mode
) {
    if (src_bytes < kLoomChunkHeaderBytes) {
        return -1;
    }
    LoomChunkHeader hdr;
    std::memcpy(&hdr, src, kLoomChunkHeaderBytes);
    if (hdr.mode != expected_mode || hdr.mode > 1u) {
        return -5;
    }
    if (hdr.n_elems != expected_elems) {
        return -2;
    }
    const uint64_t n_blocks = static_cast<uint64_t>(hdr.n_elems) / kLoomBlockElems;
    const uint64_t tail_elems = static_cast<uint64_t>(hdr.n_elems) % kLoomBlockElems;
    const uint64_t lo_bytes = n_blocks * kLoomBlockElems;
    const uint64_t code_bytes = n_blocks * kLoomBlockCodeBytes;
    const uint64_t tail_bytes = tail_elems * 2ULL;
    if (static_cast<uint64_t>(hdr.n_escapes) > lo_bytes) {
        return -6;
    }
    const uint64_t total_expected =
        static_cast<uint64_t>(kLoomChunkHeaderBytes) + lo_bytes + code_bytes + static_cast<uint64_t>(hdr.n_escapes) + tail_bytes;
    if (src_bytes != total_expected) {
        return -3;
    }

    const uint8_t* lo_ptr = src + kLoomChunkHeaderBytes;
    const uint8_t* code_ptr = lo_ptr + lo_bytes;
    const uint8_t* esc_ptr = code_ptr + code_bytes;
    const uint8_t* esc_end = esc_ptr + hdr.n_escapes;
    const uint8_t mode = hdr.mode;

#if FS_LOOMKV_NEON
    alignas(16) uint8_t lut16[16] = {0};
    std::memcpy(lut16, hdr.lut, 7);
    const uint8x16_t lut_tbl = vld1q_u8(lut16);
    const uint8x16_t mask7 = vdupq_n_u8(7u);
    const uint8x16_t mask1 = vdupq_n_u8(1u);
    const uint8x16_t mask3 = vdupq_n_u8(3u);

    for (uint64_t blk = 0ULL; blk < n_blocks; ++blk) {
        const uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        const uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;
        uint16_t* bdst = dst + static_cast<size_t>(blk) * kLoomBlockElems;

        const uint8x16_t p0 = vld1q_u8(bcode + 0);
        const uint8x16_t p1 = vld1q_u8(bcode + 16);
        const uint8x16_t p2 = vld1q_u8(bcode + 32);

        const uint8x16_t c0 = vandq_u8(p0, mask7);
        const uint8x16_t c1 = vandq_u8(vshrq_n_u8(p0, 3), mask7);
        const uint8x16_t c2 = vorrq_u8(vshrq_n_u8(p0, 6), vshlq_n_u8(vandq_u8(p1, mask1), 2));
        const uint8x16_t c3 = vandq_u8(vshrq_n_u8(p1, 1), mask7);
        const uint8x16_t c4 = vandq_u8(vshrq_n_u8(p1, 4), mask7);
        const uint8x16_t c5 = vorrq_u8(vshrq_n_u8(p1, 7), vshlq_n_u8(vandq_u8(p2, mask3), 1));
        const uint8x16_t c6 = vandq_u8(vshrq_n_u8(p2, 2), mask7);
        const uint8x16_t c7 = vshrq_n_u8(p2, 5);

        uint8x16_t h0 = vqtbl1q_u8(lut_tbl, c0);
        uint8x16_t h1 = vqtbl1q_u8(lut_tbl, c1);
        uint8x16_t h2 = vqtbl1q_u8(lut_tbl, c2);
        uint8x16_t h3 = vqtbl1q_u8(lut_tbl, c3);
        uint8x16_t h4 = vqtbl1q_u8(lut_tbl, c4);
        uint8x16_t h5 = vqtbl1q_u8(lut_tbl, c5);
        uint8x16_t h6 = vqtbl1q_u8(lut_tbl, c6);
        uint8x16_t h7 = vqtbl1q_u8(lut_tbl, c7);

        const uint8x16_t mall = vmaxq_u8(
            vmaxq_u8(vmaxq_u8(c0, c1), vmaxq_u8(c2, c3)),
            vmaxq_u8(vmaxq_u8(c4, c5), vmaxq_u8(c6, c7)));
        if (__builtin_expect(vmaxvq_u8(mall) == 7u, 0)) {
            bool ok = true;
            h0 = loomkv_patch_escapes_16_neon(c0, h0, mask7, esc_ptr, esc_end, ok);
            h1 = loomkv_patch_escapes_16_neon(c1, h1, mask7, esc_ptr, esc_end, ok);
            h2 = loomkv_patch_escapes_16_neon(c2, h2, mask7, esc_ptr, esc_end, ok);
            h3 = loomkv_patch_escapes_16_neon(c3, h3, mask7, esc_ptr, esc_end, ok);
            h4 = loomkv_patch_escapes_16_neon(c4, h4, mask7, esc_ptr, esc_end, ok);
            h5 = loomkv_patch_escapes_16_neon(c5, h5, mask7, esc_ptr, esc_end, ok);
            h6 = loomkv_patch_escapes_16_neon(c6, h6, mask7, esc_ptr, esc_end, ok);
            h7 = loomkv_patch_escapes_16_neon(c7, h7, mask7, esc_ptr, esc_end, ok);
            if (__builtin_expect(!ok, 0)) {
                return -7;
            }
        }

        loomkv_merge_u16x16_neon(bdst + 0, mode, vld1q_u8(blo + 0), h0);
        loomkv_merge_u16x16_neon(bdst + 16, mode, vld1q_u8(blo + 16), h1);
        loomkv_merge_u16x16_neon(bdst + 32, mode, vld1q_u8(blo + 32), h2);
        loomkv_merge_u16x16_neon(bdst + 48, mode, vld1q_u8(blo + 48), h3);
        loomkv_merge_u16x16_neon(bdst + 64, mode, vld1q_u8(blo + 64), h4);
        loomkv_merge_u16x16_neon(bdst + 80, mode, vld1q_u8(blo + 80), h5);
        loomkv_merge_u16x16_neon(bdst + 96, mode, vld1q_u8(blo + 96), h6);
        loomkv_merge_u16x16_neon(bdst + 112, mode, vld1q_u8(blo + 112), h7);
    }
#else
    for (uint64_t blk = 0ULL; blk < n_blocks; ++blk) {
        const uint8_t* blo = lo_ptr + static_cast<size_t>(blk) * kLoomBlockElems;
        const uint8_t* bcode = code_ptr + static_cast<size_t>(blk) * kLoomBlockCodeBytes;
        uint16_t* bdst = dst + static_cast<size_t>(blk) * kLoomBlockElems;

        uint8_t codes[8][16];
        for (int lane = 0; lane < 16; ++lane) {
            const uint8_t p0 = bcode[0 + lane];
            const uint8_t p1 = bcode[16 + lane];
            const uint8_t p2 = bcode[32 + lane];
            codes[0][lane] = static_cast<uint8_t>(p0 & 7u);
            codes[1][lane] = static_cast<uint8_t>((p0 >> 3) & 7u);
            codes[2][lane] = static_cast<uint8_t>((p0 >> 6) | ((p1 & 1u) << 2));
            codes[3][lane] = static_cast<uint8_t>((p1 >> 1) & 7u);
            codes[4][lane] = static_cast<uint8_t>((p1 >> 4) & 7u);
            codes[5][lane] = static_cast<uint8_t>((p1 >> 7) | ((p2 & 3u) << 1));
            codes[6][lane] = static_cast<uint8_t>((p2 >> 2) & 7u);
            codes[7][lane] = static_cast<uint8_t>(p2 >> 5);
        }
        for (int g = 0; g < 8; ++g) {
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t cd = codes[g][lane];
                uint8_t hi_b;
                if (cd == 7u) {
                    if (__builtin_expect(esc_ptr >= esc_end, 0)) {
                        return -7;
                    }
                    hi_b = *esc_ptr++;
                } else {
                    hi_b = hdr.lut[cd];
                }
                const int idx = g * 16 + lane;
                bdst[idx] = loomkv_merge_u16_scalar(blo[idx], hi_b, mode);
            }
        }
    }
#endif

    if (esc_ptr != esc_end) {
        return -4;
    }
    if (tail_elems > 0ULL) {
        std::memcpy(dst + static_cast<size_t>(n_blocks) * kLoomBlockElems, esc_end, static_cast<size_t>(tail_bytes));
    }
    return 0;
}

} // namespace

extern "C" {

int fast_cpu_loomkv_isa_id(void) {
    return FS_LOOMKV_NEON;
}

uint64_t fast_cpu_loomkv_max_encoded_bytes(uint64_t total_elems, uint32_t chunk_elems) {
    if (total_elems == 0ULL) {
        return static_cast<uint64_t>(kLoomContainerHeaderBytes);
    }
    if (total_elems > kLoomMaxElems) {
        return 0ULL;
    }
    const uint32_t ce = (chunk_elems == 0u) ? kLoomDefaultChunkElems : chunk_elems;
    const uint64_t n_chunks = (total_elems - 1ULL) / static_cast<uint64_t>(ce) + 1ULL;
    if (n_chunks > kLoomMaxChunks) {
        return 0ULL;
    }
    const uint64_t full_chunks = total_elems / static_cast<uint64_t>(ce);
    const uint32_t rem_elems = static_cast<uint32_t>(total_elems % static_cast<uint64_t>(ce));
    uint64_t total = static_cast<uint64_t>(kLoomContainerHeaderBytes) + (n_chunks + 1ULL) * 4ULL;
    total += full_chunks * loomkv_max_chunk_bytes_u64(ce);
    if (rem_elems > 0u) {
        total += loomkv_max_chunk_bytes_u64(rem_elems);
    }
    return total;
}

int fast_cpu_loomkv_inspect_header(
    const uint8_t* src,
    uint64_t src_bytes,
    uint32_t* out_total_elems,
    uint8_t* out_mode,
    uint32_t* out_chunk_elems
) {
    if (src == nullptr || src_bytes < kLoomContainerHeaderBytes) {
        return -10;
    }
    LoomContainerHeader hdr;
    std::memcpy(&hdr, src, kLoomContainerHeaderBytes);
    if (hdr.magic[0] != 'L' || hdr.magic[1] != 'M' || hdr.magic[2] != 'K' || hdr.magic[3] != 'V') {
        return -11;
    }
    if (hdr.version != 1u || hdr.flags != 0u || hdr.mode > 1u) {
        return -12;
    }
    if (hdr.total_elems > 0u && hdr.chunk_elems == 0u) {
        return -13;
    }
    if (out_total_elems != nullptr) *out_total_elems = hdr.total_elems;
    if (out_mode != nullptr) *out_mode = hdr.mode;
    if (out_chunk_elems != nullptr) *out_chunk_elems = hdr.chunk_elems;
    return 0;
}

uint64_t fast_cpu_loomkv_encode_u16(
    const uint16_t* src,
    uint64_t total_elems,
    uint8_t mode,
    uint32_t chunk_elems,
    uint32_t hist_stride,
    int max_threads,
    uint8_t* dst,
    uint64_t dst_cap
) {
    if (mode > 1u || dst == nullptr || total_elems > kLoomMaxElems) {
        return 0ULL;
    }
    if (total_elems == 0ULL) {
        if (dst_cap < kLoomContainerHeaderBytes) return 0ULL;
        LoomContainerHeader hdr;
        hdr.magic[0] = 'L'; hdr.magic[1] = 'M'; hdr.magic[2] = 'K'; hdr.magic[3] = 'V';
        hdr.version = 1u;
        hdr.mode = mode;
        hdr.flags = 0u;
        hdr.total_elems = 0u;
        hdr.chunk_elems = 0u;
        std::memcpy(dst, &hdr, kLoomContainerHeaderBytes);
        return static_cast<uint64_t>(kLoomContainerHeaderBytes);
    }
    if (src == nullptr) {
        return 0ULL;
    }
    const uint32_t ce = (chunk_elems == 0u) ? kLoomDefaultChunkElems : chunk_elems;
    const uint64_t needed_cap = fast_cpu_loomkv_max_encoded_bytes(total_elems, ce);
    if (needed_cap == 0ULL || dst_cap < needed_cap) {
        return 0ULL;
    }

    const uint32_t n_chunks = static_cast<uint32_t>((total_elems - 1ULL) / static_cast<uint64_t>(ce) + 1ULL);
    const uint64_t payload_base = static_cast<uint64_t>(kLoomContainerHeaderBytes) + (static_cast<uint64_t>(n_chunks) + 1ULL) * 4ULL;

    int nt = 1;
    if (total_elems >= 65536ULL && n_chunks > 1u) {
        nt = (max_threads > 0) ? detect_worker_threads(max_threads) : detect_worker_threads(8);
        if (nt < 1) nt = 1;
        if (static_cast<uint32_t>(nt) > n_chunks) nt = static_cast<int>(n_chunks);
    }

    std::vector<uint32_t> chunk_lens(n_chunks, 0u);
    std::vector<uint32_t> w_start(static_cast<size_t>(nt), 0u);
    std::vector<uint32_t> w_end(static_cast<size_t>(nt), 0u);
    std::vector<uint64_t> w_slot(static_cast<size_t>(nt), 0ULL);
    std::vector<uint64_t> w_cap(static_cast<size_t>(nt), 0ULL);
    std::vector<uint64_t> w_written(static_cast<size_t>(nt), 0ULL);

    uint64_t slot_cursor = 0ULL;
    for (int t = 0; t < nt; ++t) {
        const uint32_t cs = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(t)) / static_cast<uint64_t>(nt));
        const uint32_t ce_idx = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(nt));
        w_start[static_cast<size_t>(t)] = cs;
        w_end[static_cast<size_t>(t)] = ce_idx;
        w_slot[static_cast<size_t>(t)] = slot_cursor;
        uint64_t cap = 0ULL;
        for (uint32_t c = cs; c < ce_idx; ++c) {
            const uint64_t elem_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(ce);
            const uint32_t c_elems = static_cast<uint32_t>(std::min<uint64_t>(ce, total_elems - elem_off));
            cap += loomkv_max_chunk_bytes_u64(c_elems);
        }
        w_cap[static_cast<size_t>(t)] = cap;
        slot_cursor += cap;
    }

    std::atomic<int> err_flag{0};
    parallel_for_chunks(nt, [&](int tid) {
        const uint32_t cs = w_start[static_cast<size_t>(tid)];
        const uint32_t ce_idx = w_end[static_cast<size_t>(tid)];
        uint8_t* out_cur = dst + payload_base + w_slot[static_cast<size_t>(tid)];
        uint64_t rem_cap = w_cap[static_cast<size_t>(tid)];
        uint64_t written = 0ULL;
        for (uint32_t c = cs; c < ce_idx; ++c) {
            const uint64_t elem_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(ce);
            const uint32_t c_elems = static_cast<uint32_t>(std::min<uint64_t>(ce, total_elems - elem_off));
            const uint32_t clen = loomkv_encode_chunk_impl(src + elem_off, c_elems, mode, hist_stride, out_cur, rem_cap);
            if (clen == 0u || static_cast<uint64_t>(clen) > rem_cap) {
                err_flag.store(1, std::memory_order_relaxed);
                return;
            }
            chunk_lens[c] = clen;
            out_cur += clen;
            rem_cap -= clen;
            written += clen;
        }
        w_written[static_cast<size_t>(tid)] = written;
    });

    if (err_flag.load(std::memory_order_relaxed) != 0) {
        return 0ULL;
    }

    uint64_t cur_off = w_written[0];
    for (int t = 1; t < nt; ++t) {
        const uint64_t ww = w_written[static_cast<size_t>(t)];
        if (ww > 0ULL) {
            const uint64_t src_off = w_slot[static_cast<size_t>(t)];
            if (cur_off != src_off) {
                std::memmove(dst + payload_base + cur_off, dst + payload_base + src_off, static_cast<size_t>(ww));
            }
            cur_off += ww;
        }
    }

    if (cur_off > 0xFFFFFFFFULL) {
        return 0ULL;
    }

    uint32_t running = 0u;
    uint8_t* dir_ptr = dst + kLoomContainerHeaderBytes;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        loomkv_write_u32(dir_ptr + static_cast<size_t>(c) * 4u, running);
        running += chunk_lens[c];
    }
    loomkv_write_u32(dir_ptr + static_cast<size_t>(n_chunks) * 4u, running);

    LoomContainerHeader hdr;
    hdr.magic[0] = 'L'; hdr.magic[1] = 'M'; hdr.magic[2] = 'K'; hdr.magic[3] = 'V';
    hdr.version = 1u;
    hdr.mode = mode;
    hdr.flags = 0u;
    hdr.total_elems = static_cast<uint32_t>(total_elems);
    hdr.chunk_elems = ce;
    std::memcpy(dst, &hdr, kLoomContainerHeaderBytes);

    return payload_base + cur_off;
}

int fast_cpu_loomkv_decode_u16(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst,
    uint64_t dst_elems,
    int max_threads
) {
    uint32_t total_elems = 0u;
    uint8_t mode = 0u;
    uint32_t ce = 0u;
    const int hrc = fast_cpu_loomkv_inspect_header(src, src_bytes, &total_elems, &mode, &ce);
    if (hrc != 0) {
        return hrc;
    }
    if (static_cast<uint64_t>(total_elems) != dst_elems) {
        return -2;
    }
    if (total_elems == 0u) {
        return (src_bytes == kLoomContainerHeaderBytes) ? 0 : -14;
    }
    if (dst == nullptr) {
        return -1;
    }
    const uint64_t n_chunks_u64 = (static_cast<uint64_t>(total_elems) - 1ULL) / static_cast<uint64_t>(ce) + 1ULL;
    if (n_chunks_u64 > kLoomMaxChunks) {
        return -13;
    }
    const uint32_t n_chunks = static_cast<uint32_t>(n_chunks_u64);
    const uint64_t payload_base = static_cast<uint64_t>(kLoomContainerHeaderBytes) + (n_chunks_u64 + 1ULL) * 4ULL;
    if (src_bytes < payload_base) {
        return -14;
    }
    const uint64_t payload_bytes = src_bytes - payload_base;
    const uint8_t* dir_ptr = src + kLoomContainerHeaderBytes;

    uint32_t prev_off = loomkv_read_u32(dir_ptr);
    if (prev_off != 0u) {
        return -15;
    }
    for (uint32_t c = 1u; c <= n_chunks; ++c) {
        const uint32_t cur_off = loomkv_read_u32(dir_ptr + static_cast<size_t>(c) * 4u);
        if (cur_off < prev_off) {
            return -15;
        }
        prev_off = cur_off;
    }
    if (static_cast<uint64_t>(prev_off) != payload_bytes) {
        return -16;
    }

    const uint8_t* payload_ptr = src + payload_base;
    int nt = 1;
    if (static_cast<uint64_t>(total_elems) >= 65536ULL && n_chunks > 1u) {
        nt = (max_threads > 0) ? detect_worker_threads(max_threads) : detect_worker_threads(8);
        if (nt < 1) nt = 1;
        if (static_cast<uint32_t>(nt) > n_chunks) nt = static_cast<int>(n_chunks);
    }

    std::atomic<int> first_err{0};
    parallel_for_chunks(nt, [&](int tid) {
        const uint32_t cs = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
        const uint32_t ce_idx = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
        for (uint32_t c = cs; c < ce_idx; ++c) {
            if (__builtin_expect(first_err.load(std::memory_order_relaxed) != 0, 0)) {
                return;
            }
            const uint32_t off0 = loomkv_read_u32(dir_ptr + static_cast<size_t>(c) * 4u);
            const uint32_t off1 = loomkv_read_u32(dir_ptr + static_cast<size_t>(c + 1u) * 4u);
            const uint64_t elem_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(ce);
            const uint32_t c_elems = static_cast<uint32_t>(std::min<uint64_t>(ce, static_cast<uint64_t>(total_elems) - elem_off));
            const int rc = loomkv_decode_chunk_impl(
                payload_ptr + off0,
                static_cast<uint64_t>(off1 - off0),
                dst + elem_off,
                c_elems,
                mode
            );
            if (__builtin_expect(rc != 0, 0)) {
                int expected = 0;
                first_err.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
                return;
            }
        }
    });
    return first_err.load(std::memory_order_relaxed);
}

} // extern "C"
"""

_LOOMKV_CPP_SOURCE = _LOOMKV_CPP_HEAD + _COMMON_RUNTIME_CPP + _LOOMKV_CPP_BODY


def _default_cache_dir(cache_dir: Path | str | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get("FAST_SILICON_CACHE_DIR") or (Path.home() / ".cache" / "fast_silicon"))


def _compile_shared_kernel(
    kind: str,
    source: str,
    mode: str,
    *,
    isa_info: Mapping[str, Any] | None = None,
    cxx: str | None = None,
    extra_flags: Sequence[str] | None = None,
    cache_dir: Path | str | None = None,
) -> ctypes.CDLL | None:
    cxx_path = cxx or _find_cxx_compiler()
    if not cxx_path:
        return None
    sys_name = platform.system()
    arch_name = platform.machine().lower()
    flags = cpu_compile_flags(
        mode,
        shared=True,
        system=sys_name,
        arch=arch_name,
        isa_info=isa_info,
    )
    if extra_flags:
        flags = [*flags, *list(extra_flags)]
    compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)
    digest = hashlib.sha256(
        f"{kind}|{mode}|{sys_name}|{arch_name}|{compiler_abi}|{' '.join(flags)}|{source}".encode("utf-8")
    ).hexdigest()[:12]
    resolved_cache = _default_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    sys_tag = sys_name.lower()
    lib_path = resolved_cache / f"libfast_{kind}_{mode}_{sys_tag}_{arch_name}_{compiler_tag}_{digest}{ext}"
    if not lib_path.is_file():
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cpp", dir=str(resolved_cache), delete=False, encoding="utf-8"
        ) as tf:
            tf.write(source)
            src_path = Path(tf.name)
        tmp_lib = resolved_cache / f".tmp_{kind}_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
        link_id_flags = (
            [f"-Wl,-install_name,{lib_path}"]
            if sys_name == "Darwin"
            else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
        )
        try:
            subprocess.run(
                [cxx_path, *flags, *link_id_flags, str(src_path), "-o", str(tmp_lib)],
                check=True,
                capture_output=True,
                timeout=60,
            )
            os.replace(tmp_lib, lib_path)
        finally:
            src_path.unlink(missing_ok=True)
            tmp_lib.unlink(missing_ok=True)
    return ctypes.CDLL(str(lib_path))


_MULTI_ISA_TIER_ISA_CAPS: Mapping[str, Any] = {
    "x86_fma": True,
    "x86_f16c": True,
}


def build_multi_isa_x86_shared_lib(
    *,
    cache_dir: Path | str | None = None,
    cxx: str | None = None,
    system: str | None = None,
    arch: str = "x86_64",
    tiers: Sequence[str] = X86_MULTI_ISA_TIERS,
    extra_flags: Sequence[str] | None = None,
    load: bool = True,
) -> tuple[Path, ctypes.CDLL | None]:
    """Build (cached) a single runtime-dispatched multi-ISA x86_64 shared library.

    Compiles one baseline ``-mno-avx`` CPUID+``xgetbv(0)`` dispatcher & shared
    persistent worker pool object (`fs_dispatch.o`) plus one isolated, hidden-visibility
    object per tier in `X86_MULTI_ISA_TIERS` (`portable_cpp`, `sse42`, `avx2`,
    `avx2_vnni`, `avx512_bw`, `avx512_vnni`, `avx512`), then links them into one
    NFS-cache-safe shared library.
    """
    tier_tuple = tuple(str(t).strip().lower() for t in tiers)
    if tier_tuple != X86_MULTI_ISA_TIERS:
        raise ValueError(f"tiers must equal {X86_MULTI_ISA_TIERS!r}, got {tier_tuple!r}")

    cxx_path = cxx or _find_cxx_compiler()
    if not cxx_path:
        raise RuntimeError("No C++ compiler found (checked FAST_SILICON_CXX, clang++, g++, c++)")

    sys_name = system or platform.system()
    arch_name = str(arch).lower()
    if arch_name not in ("x86_64", "amd64"):
        raise ValueError(f"build_multi_isa_x86_shared_lib requires x86_64/amd64 arch, got {arch!r}")

    extra_list = list(extra_flags) if extra_flags else []
    compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)

    disp_flags = [
        *cpu_compile_flags("portable_cpp", shared=False, system=sys_name, arch=arch_name),
        "-c",
        "-fPIC",
        "-fvisibility=hidden",
        *extra_list,
    ]
    tier_flag_map: dict[str, list[str]] = {}
    for tier in tier_tuple:
        tflags = [
            *cpu_compile_flags(
                tier,
                shared=False,
                system=sys_name,
                arch=arch_name,
                isa_info=_MULTI_ISA_TIER_ISA_CAPS,
            ),
            "-c",
            "-fPIC",
            "-fvisibility=hidden",
            f"-DFS_SYM_PREFIX=fs_tier_{tier}_",
            "-DFS_EXTERNAL_PARALLEL_RUNTIME=1",
            *extra_list,
        ]
        tier_flag_map[tier] = tflags

    link_flags: list[str] = ["-shared"] if sys_name != "Darwin" else ["-dynamiclib", "-arch", "x86_64"]
    if sys_name == "Linux":
        link_flags.append("-pthread")

    hasher = hashlib.sha256()
    hasher.update(f"multi_isa|{sys_name}|{arch_name}|{compiler_abi}|{' '.join(disp_flags)}|{' '.join(link_flags)}".encode("utf-8"))
    for tier in tier_tuple:
        hasher.update(f"|{tier}:{' '.join(tier_flag_map[tier])}".encode("utf-8"))
    hasher.update(_X86_MULTI_ISA_DISPATCH_CPP.encode("utf-8"))
    hasher.update(_RETRIEVAL_CPP_SOURCE.encode("utf-8"))
    digest = hasher.hexdigest()[:12]

    resolved_cache = _default_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    lib_path = resolved_cache / f"libfast_retrieval_multi_isa_{sys_name.lower()}_{arch_name}_{compiler_tag}_{digest}{ext}"

    if not lib_path.is_file():
        with tempfile.TemporaryDirectory(prefix=f".tmp_multi_isa_{os.getpid()}_", dir=str(resolved_cache)) as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            disp_src = tmp_dir / "fs_dispatch.cpp"
            tier_src = tmp_dir / "fs_tier_kernels.cpp"
            disp_src.write_text(_X86_MULTI_ISA_DISPATCH_CPP, encoding="utf-8")
            tier_src.write_text(_RETRIEVAL_CPP_SOURCE, encoding="utf-8")

            jobs: list[tuple[list[str], Path, Path]] = [
                (disp_flags, disp_src, tmp_dir / "fs_dispatch.o"),
                *[
                    (tier_flag_map[tier], tier_src, tmp_dir / f"fs_tier_{tier}.o")
                    for tier in tier_tuple
                ],
            ]

            def _compile_obj(job: tuple[list[str], Path, Path]) -> Path:
                cflags, src_p, obj_p = job
                subprocess.run(
                    [cxx_path, *cflags, str(src_p), "-o", str(obj_p)],
                    check=True,
                    capture_output=True,
                    timeout=90,
                )
                return obj_p

            max_workers = min(len(jobs), max(1, int(os.cpu_count() or 2)))
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                obj_paths = list(ex.map(_compile_obj, jobs))

            tmp_lib = resolved_cache / f".tmp_multi_isa_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
            link_id_flags = (
                [f"-Wl,-install_name,{lib_path}"]
                if sys_name == "Darwin"
                else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
            )
            try:
                subprocess.run(
                    [cxx_path, *link_flags, *link_id_flags, *[str(p) for p in obj_paths], "-o", str(tmp_lib)],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                os.replace(tmp_lib, lib_path)
            finally:
                tmp_lib.unlink(missing_ok=True)

    if not load:
        return lib_path, None
    return lib_path, _bind_retrieval_argtypes(ctypes.CDLL(str(lib_path)))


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
    lib.fast_cpu_int8_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_int8_topk_filtered.restype = None
    lib.fast_cpu_binary_topr_rerank_int8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_topr_rerank_int8.restype = None
    lib.fast_cpu_binary_topr_rerank_int8_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_topr_rerank_int8_filtered.restype = None
    lib.fast_cpu_int8_doc_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_int8_doc_topk.restype = None
    lib.fast_cpu_int8_doc_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_int8_doc_topk_filtered.restype = None
    lib.fast_cpu_binary_doc_rerank_int8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_doc_rerank_int8.restype = None
    lib.fast_cpu_binary_doc_rerank_int8_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_doc_rerank_int8_filtered.restype = None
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
    lib.fast_cpu_pq4d_c16_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_topk_filtered.restype = None
    lib.fast_cpu_pq4d_c16_maxsim_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_maxsim_scores.restype = None
    lib.fast_cpu_pq4d_c16_maxsim_scores_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_maxsim_scores_filtered.restype = None
    lib.fast_cpu_pq4d_c16_maxsim_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_pq4d_c16_maxsim_topk_filtered.restype = None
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
    lib.fast_cpu_gw1b_4bq_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_4bq_topk_filtered.restype = None
    lib.fast_cpu_gw1b_1bq_score_dense.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_1bq_score_dense.restype = None
    lib.fast_cpu_gw1b_1bq_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_1bq_topk_filtered.restype = None
    lib.fast_cpu_gw1b_1bq_maxsim_scores_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_1bq_maxsim_scores_filtered.restype = None
    lib.fast_cpu_gw1b_1bq_maxsim_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_gw1b_1bq_maxsim_topk_filtered.restype = None
    lib.fast_cpu_e8_2b_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_e8_2b_scores.restype = None
    lib.fast_cpu_e8_2b_scores_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_e8_2b_scores_filtered.restype = None
    lib.fast_cpu_e8_2b_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_e8_2b_topk.restype = None
    lib.fast_cpu_e8_2b_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_e8_2b_topk_filtered.restype = None
    lib.fast_cpu_e8_2b_maxsim_scores_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_e8_2b_maxsim_scores_filtered.restype = None
    lib.fast_cpu_e8_2b_maxsim_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_e8_2b_maxsim_topk_filtered.restype = None
    lib.fast_cpu_l5_r4_scores.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_l5_r4_scores.restype = None
    lib.fast_cpu_l5_r4_scores_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_l5_r4_scores_filtered.restype = None
    lib.fast_cpu_l5_r4_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_l5_r4_topk.restype = None
    lib.fast_cpu_l5_r4_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_l5_r4_topk_filtered.restype = None
    lib.fast_cpu_l5_r4_maxsim_scores_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_l5_r4_maxsim_scores_filtered.restype = None
    lib.fast_cpu_l5_r4_maxsim_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_l5_r4_maxsim_topk_filtered.restype = None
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
    lib.fast_cpu_nf4_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_nf4_topk_filtered.restype = None
    lib.fast_cpu_binary_topr_rerank_nf4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_topr_rerank_nf4.restype = None
    lib.fast_cpu_binary_topr_rerank_nf4_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_topr_rerank_nf4_filtered.restype = None
    lib.fast_cpu_nf4_doc_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_nf4_doc_topk.restype = None
    lib.fast_cpu_nf4_doc_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_nf4_doc_topk_filtered.restype = None
    lib.fast_cpu_binary_doc_rerank_nf4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_doc_rerank_nf4.restype = None
    lib.fast_cpu_binary_doc_rerank_nf4_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_binary_doc_rerank_nf4_filtered.restype = None

    if hasattr(lib, "fast_cpu_active_isa_name"):
        lib.fast_cpu_active_isa_name.argtypes = []
        lib.fast_cpu_active_isa_name.restype = ctypes.c_char_p
    if hasattr(lib, "fast_cpu_set_runtime_isa_override"):
        lib.fast_cpu_set_runtime_isa_override.argtypes = [ctypes.c_char_p]
        lib.fast_cpu_set_runtime_isa_override.restype = ctypes.c_int
    if hasattr(lib, "fast_cpu_probe_x86_isa"):
        lib.fast_cpu_probe_x86_isa.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.fast_cpu_probe_x86_isa.restype = ctypes.c_int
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
    lib.fast_cpu_bm25_topk_filtered.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_cpu_bm25_topk_filtered.restype = None
    return lib


def _bind_loomkv_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_loomkv_isa_id.argtypes = []
    lib.fast_cpu_loomkv_isa_id.restype = ctypes.c_int
    lib.fast_cpu_loomkv_max_encoded_bytes.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
    lib.fast_cpu_loomkv_max_encoded_bytes.restype = ctypes.c_uint64
    lib.fast_cpu_loomkv_inspect_header.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fast_cpu_loomkv_inspect_header.restype = ctypes.c_int
    lib.fast_cpu_loomkv_encode_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.fast_cpu_loomkv_encode_u16.restype = ctypes.c_uint64
    lib.fast_cpu_loomkv_decode_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.fast_cpu_loomkv_decode_u16.restype = ctypes.c_int
    return lib


def _get_kernel(
    kind: Literal["retrieval", "bm25", "loomkv"],
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    isa_info = detect_cpu_isa()
    resolved = resolve_cpu_backend(cpu_backend, use_neon=use_neon, isa_info=isa_info)
    if resolved == "numpy":
        return "numpy", None

    mach = str(isa_info.get("machine") or "").lower()
    if (
        kind == "retrieval"
        and mach in ("x86_64", "amd64")
        and str(cpu_backend).strip().lower() == "auto"
        and os.environ.get("FAST_SILICON_MULTI_ISA") == "1"
    ):
        mkey = ("retrieval", "multi_isa_x86")
        with _LIB_LOCK:
            cached = _LIB_CACHE.get(mkey)
        if cached is not None:
            active_name = cached.fast_cpu_active_isa_name().decode("ascii")
            return active_name, cached
        try:
            _, mlib = build_multi_isa_x86_shared_lib(arch=mach, load=True)
            if mlib is not None:
                with _LIB_LOCK:
                    _LIB_CACHE[mkey] = mlib
                active_name = mlib.fast_cpu_active_isa_name().decode("ascii")
                return active_name, mlib
        except Exception:
            pass

    candidates = [resolved] if resolved == "portable_cpp" else [resolved, "portable_cpp"]
    if kind == "retrieval":
        source = _RETRIEVAL_CPP_SOURCE
        binder = _bind_retrieval_argtypes
    elif kind == "bm25":
        source = _BM25_CPP_SOURCE
        binder = _bind_bm25_argtypes
    elif kind == "loomkv":
        source = _LOOMKV_CPP_SOURCE
        binder = _bind_loomkv_argtypes
    else:
        raise ValueError(f"Unknown cpu kernel kind: {kind!r}")
    for cand in candidates:
        key = (kind, cand)
        with _LIB_LOCK:
            if key in _LIB_CACHE:
                cached = _LIB_CACHE[key]
                if cached is not None:
                    return cand, cached
                continue
        try:
            lib = _compile_shared_kernel(kind, source, cand, isa_info=isa_info)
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


LOOMKV_MODE_HIBYTE: int = 0
LOOMKV_MODE_EXP8: int = 1
LOOMKV_DEFAULT_CHUNK_ELEMS: int = 32768
LOOMKV_DEFAULT_HIST_STRIDE: int = 0


def get_cpu_loomkv_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for LoomKV bit-exact BF16 SIMD codec."""
    return _get_kernel("loomkv", cpu_backend=cpu_backend, use_neon=use_neon)


def loomkv_available(
    *,
    cpu_backend: CpuBackendMode = "auto",
    use_neon: bool = True,
) -> bool:
    """Return True iff the native C++17 LoomKV BF16 codec library is available for `cpu_backend`."""
    _, lib = get_cpu_loomkv_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    return lib is not None


def loomkv_bf16_encode_u16(
    src_u16: "np.ndarray | memoryview | bytes | bytearray",
    *,
    mode: int = LOOMKV_MODE_EXP8,
    chunk_elems: int = LOOMKV_DEFAULT_CHUNK_ELEMS,
    hist_stride: int = LOOMKV_DEFAULT_HIST_STRIDE,
    max_threads: int = 0,
    cpu_backend: CpuBackendMode = "auto",
    use_neon: bool = True,
) -> "np.ndarray":
    """Encode BF16 elements (passed as uint16 array or even-byte buffer) into a bit-exact `0.0 ULP` LoomKV `uint8` container."""
    import numpy as np

    if int(mode) not in (LOOMKV_MODE_HIBYTE, LOOMKV_MODE_EXP8):
        raise ValueError(f"Unsupported LoomKV mode {mode!r}; expected 0 (hibyte) or 1 (exp8_rot1)")
    ce = int(chunk_elems)
    if ce < 0 or ce > 0xFFFFFFFF:
        raise ValueError(f"chunk_elems out of uint32 range: {chunk_elems}")
    hs = int(hist_stride)
    if hs < 0 or hs > 0xFFFFFFFF:
        raise ValueError(f"hist_stride out of uint32 range: {hist_stride}")

    if isinstance(src_u16, np.ndarray):
        if src_u16.dtype == np.uint16:
            arr_u16 = np.ascontiguousarray(src_u16.reshape(-1), dtype=np.uint16)
        elif src_u16.dtype == np.uint8:
            arr_u8 = np.ascontiguousarray(src_u16.reshape(-1), dtype=np.uint8)
            if (int(arr_u8.size) % 2) != 0:
                raise ValueError(f"BF16 byte buffer must have even length, got {arr_u8.size}")
            arr_u16 = arr_u8.view(np.uint16)
        else:
            raise ValueError(f"loomkv_bf16_encode_u16 expects uint16 or uint8 ndarray, got {src_u16.dtype}")
    else:
        raw_u8 = np.frombuffer(src_u16, dtype=np.uint8)
        if (int(raw_u8.size) % 2) != 0:
            raise ValueError(f"BF16 byte buffer must have even length, got {raw_u8.size}")
        arr_u16 = raw_u8.view(np.uint16)

    _, lib = get_cpu_loomkv_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is None:
        raise RuntimeError("Native C++17 LoomKV codec is unavailable for the requested cpu_backend")

    n_elems = int(arr_u16.size)
    max_cap = int(lib.fast_cpu_loomkv_max_encoded_bytes(n_elems, ce))
    if max_cap <= 0:
        raise ValueError(f"LoomKV container limit exceeded for n_elems={n_elems}, chunk_elems={ce}")

    dst = np.empty((max_cap,), dtype=np.uint8)
    src_ptr = int(arr_u16.ctypes.data) if n_elems > 0 else 0
    written = int(
        lib.fast_cpu_loomkv_encode_u16(
            src_ptr,
            n_elems,
            int(mode),
            ce,
            hs,
            int(max_threads),
            int(dst.ctypes.data),
            max_cap,
        )
    )
    if written <= 0 or written > max_cap:
        raise RuntimeError(f"LoomKV encode failed (written={written}, max_cap={max_cap})")
    return dst[:written].copy()


def loomkv_bf16_decode_u16(
    encoded_u8: "np.ndarray | memoryview | bytes | bytearray",
    *,
    expected_elems: int | None = None,
    out: "np.ndarray | None" = None,
    max_threads: int = 0,
    cpu_backend: CpuBackendMode = "auto",
    use_neon: bool = True,
) -> "np.ndarray":
    """Decode a bit-exact `0.0 ULP` LoomKV `uint8` container into a contiguous 1D `uint16` BF16 array."""
    import numpy as np

    if isinstance(encoded_u8, np.ndarray):
        src_u8 = np.ascontiguousarray(encoded_u8.reshape(-1), dtype=np.uint8)
    else:
        src_u8 = np.frombuffer(encoded_u8, dtype=np.uint8)

    _, lib = get_cpu_loomkv_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is None:
        raise RuntimeError("Native C++17 LoomKV codec is unavailable for the requested cpu_backend")

    src_bytes = int(src_u8.size)
    src_ptr = int(src_u8.ctypes.data) if src_bytes > 0 else 0

    if expected_elems is None:
        tot = ctypes.c_uint32(0)
        mod = ctypes.c_uint8(0)
        ce = ctypes.c_uint32(0)
        hrc = int(
            lib.fast_cpu_loomkv_inspect_header(
                src_ptr,
                src_bytes,
                ctypes.byref(tot),
                ctypes.byref(mod),
                ctypes.byref(ce),
            )
        )
        if hrc != 0:
            raise ValueError(f"Invalid LoomKV container header (rc={hrc})")
        n_elems = int(tot.value)
    else:
        n_elems = int(expected_elems)
        if n_elems < 0:
            raise ValueError(f"expected_elems must be non-negative, got {expected_elems}")

    if out is not None:
        if not isinstance(out, np.ndarray) or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("out must be a writeable C-contiguous numpy.ndarray")
        if out.dtype == np.uint16:
            if int(out.size) != n_elems:
                raise ValueError(f"out uint16 size {out.size} != expected {n_elems}")
            dst_u16 = out if out.ndim == 1 else out.reshape(-1)
        elif out.dtype == np.uint8:
            if int(out.size) != n_elems * 2:
                raise ValueError(f"out uint8 size {out.size} != expected {n_elems * 2}")
            dst_u16 = out.reshape(-1).view(np.uint16)
        else:
            raise ValueError(f"out must have dtype uint16 or uint8, got {out.dtype}")
    else:
        dst_u16 = np.empty((n_elems,), dtype=np.uint16)

    dst_ptr = int(dst_u16.ctypes.data) if n_elems > 0 else 0
    rc = int(
        lib.fast_cpu_loomkv_decode_u16(
            src_ptr,
            src_bytes,
            dst_ptr,
            n_elems,
            int(max_threads),
        )
    )
    if rc != 0:
        raise ValueError(f"LoomKV decode failed (rc={rc})")
    return dst_u16


def pack_allow_bitset(allowed: "np.ndarray | Sequence[int]", num_items: int) -> "np.ndarray":
    """Pack a boolean mask (`[N]`) or integer doc-ID list into a little-endian `uint64` bitset.

    Bit `i` is set iff `(bitset[i >> 6] >> (i & 63)) & 1 == 1`.
    """
    import numpy as np

    n = int(num_items)
    if n < 0:
        raise ValueError(f"num_items must be non-negative, got {num_items}")
    n_words = (n + 63) // 64
    if n == 0:
        return np.zeros((0,), dtype=np.uint64)
    arr = np.asarray(allowed)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or int(arr.size) != n:
            raise ValueError(f"boolean allow mask must have shape ({n},), got {arr.shape}")
        padded_bits = n_words * 64
        if n == padded_bits:
            packed_u8 = np.packbits(arr, bitorder="little")
        else:
            buf = np.zeros((padded_bits,), dtype=np.bool_)
            buf[:n] = arr
            packed_u8 = np.packbits(buf, bitorder="little")
        return np.ascontiguousarray(packed_u8.view(np.dtype("<u8")).astype(np.uint64, copy=False))
    if np.issubdtype(arr.dtype, np.integer):
        ids = arr.reshape(-1).astype(np.int64, copy=False)
        out = np.zeros((n_words,), dtype=np.uint64)
        valid_pos = np.flatnonzero((ids >= 0) & (ids < n))
        if valid_pos.size > 0:
            v_ids = ids[valid_pos]
            np.bitwise_or.at(out, v_ids >> 6, np.uint64(1) << (v_ids & 63).astype(np.uint64))
        return out
    raise ValueError(f"allowed must be bool mask or integer IDs, got dtype {arr.dtype}")


def _prepare_allow_bitset(
    allow_bitset: "np.ndarray | None", num_items: int
) -> tuple["np.ndarray | None", int, int]:
    """Validate/normalize `allow_bitset` -> `(backing_u64_or_none, ptr, n_words)`."""
    import numpy as np

    if allow_bitset is None:
        return None, 0, 0
    arr = np.asarray(allow_bitset)
    if arr.dtype == np.bool_:
        u64 = pack_allow_bitset(arr, num_items)
    elif arr.dtype == np.uint64:
        if arr.ndim != 1:
            raise ValueError(f"allow_bitset must be 1D uint64 array, got shape {arr.shape}")
        u64 = np.ascontiguousarray(arr, dtype=np.uint64)
    else:
        raise ValueError(f"allow_bitset must have dtype uint64 or bool, got {arr.dtype}")
    if u64.size == 0:
        # Preserve non-null sentinel pointer with 0 words so C++ treats empty bitset as 0-allowed, not unfiltered.
        sentinel = np.zeros((1,), dtype=np.uint64)
        return sentinel, int(sentinel.ctypes.data), 0
    return u64, int(u64.ctypes.data), int(u64.size)


def _unpack_allow_bitset_mask(allow_bitset: "np.ndarray | None", num_items: int) -> "np.ndarray | None":
    import numpy as np

    if allow_bitset is None:
        return None
    u64, _, n_words = _prepare_allow_bitset(allow_bitset, num_items)
    if n_words == 0 or num_items == 0:
        return np.zeros((num_items,), dtype=np.bool_)
    assert u64 is not None
    raw_u8 = np.ascontiguousarray(u64[:n_words], dtype=np.dtype("<u8")).view(np.uint8)
    bits = np.unpackbits(raw_u8, bitorder="little").astype(np.bool_, copy=False)
    if bits.size >= num_items:
        return np.ascontiguousarray(bits[:num_items], dtype=np.bool_)
    out = np.zeros((num_items,), dtype=np.bool_)
    out[: bits.size] = bits
    return out


def _prepare_subset_ids(ids: "np.ndarray | None", name: str) -> tuple["np.ndarray | None", int, int]:
    import numpy as np

    if ids is None:
        return None, 0, 0
    arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D int32 array, got shape {arr.shape}")
    if arr.size == 0:
        sentinel = np.zeros((1,), dtype=np.int32)
        return sentinel, int(sentinel.ctypes.data), 0
    return arr, int(arr.ctypes.data), int(arr.size)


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
        out = np.ascontiguousarray(qc + sb[:, 1][None, :] + dots * sb[:, 0][None, :], dtype=np.float32)
        zero_doc = sb[:, 1] > np.float32(0.0)
        if np.any(zero_doc):
            q_bad = (~np.all(np.isfinite(q_c_rot), axis=-1)) | np.isnan(qc[:, 0])
            out[:, zero_doc] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
        return out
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

    if lut_bits not in (6, 7, 8, 21):
        raise ValueError(f"lut_bits must be 6, 7, 8, or 21, got {lut_bits!r}")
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
    if lib is not None and not (lut_bits == 21 and dim > 8192):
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
    allow_bitset: "np.ndarray | None" = None,
    block_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused NEON/AVX-512/AVX2/SSE4.2 FastScan Top-K + exact FP32 polish for `.vpack v3` `pq4d_c16`."""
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

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_vecs)
    blk_arr, blk_ptr, blk_cnt = _prepare_subset_ids(block_ids, "block_ids")
    _keepalive = (bs_arr, blk_arr)
    del _keepalive

    if q_n == 0 or n_vecs == 0 or (allow_bitset is not None and bs_words == 0) or (block_ids is not None and blk_cnt == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None and block_ids is None:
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
        else:
            lib.fast_cpu_pq4d_c16_topk_filtered(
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
                bs_ptr,
                int(bs_words),
                blk_ptr,
                int(blk_cnt),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    codes_u8 = raw_u8 if raw_u8 is not None else _unpack_pq4d_fastscan_to_codes_u8_np(pb, n_vecs)
    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_vecs)
    if allowed_mask is None:
        allowed_mask = np.ones((n_vecs,), dtype=np.bool_)
    if blk_arr is not None:
        blk_mask = np.zeros((n_vecs,), dtype=np.bool_)
        n_blocks = int(pb.shape[0])
        for blk in blk_arr.tolist():
            if 0 <= blk < n_blocks:
                d0 = blk * 32
                d1 = min(n_vecs, d0 + 32)
                if d0 < d1:
                    blk_mask[d0:d1] = True
        allowed_mask = allowed_mask & blk_mask
    cand_ids = np.flatnonzero(allowed_mask).astype(np.int32)
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    sub_codes = np.ascontiguousarray(codes_u8[cand_ids], dtype=np.uint8)
    sub_sb = np.ascontiguousarray(sb[cand_ids], dtype=np.float16) if sb is not None else None
    sc = _pq4d_c16_score_dense_numpy_ref(qr, qc, cb, sub_codes, sub_sb)
    for qi in range(q_n):
        valid = np.flatnonzero(~np.isnan(sc[qi]))
        if valid.size == 0:
            continue
        v_ids = cand_ids[valid]
        v_sc = sc[qi, valid]
        take = min(int(k), int(v_ids.size))
        order = np.lexsort((v_ids, -v_sc))[:take]
        out_i[qi, :take] = v_ids[order]
        out_s[qi, :take] = v_sc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


pq4d_c16_search_topk_fastscan = pq4d_c16_topk_dense_fastscan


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
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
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

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    _keepalive = (bs_arr, doc_arr)
    del _keepalive

    if (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        return np.full((n_docs,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        out = np.empty((n_docs,), dtype=np.float32)
        if allow_bitset is None and doc_ids is None:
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
        else:
            lib.fast_cpu_pq4d_c16_maxsim_scores_filtered(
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
                bs_ptr,
                int(bs_words),
                doc_ptr,
                int(doc_cnt),
                out.ctypes.data,
            )
        return out

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    if allowed_mask is None:
        allowed_mask = np.ones((n_docs,), dtype=np.bool_)
    if doc_arr is not None:
        sel_mask = np.zeros((n_docs,), dtype=np.bool_)
        valid_pos = np.flatnonzero((doc_arr >= 0) & (doc_arr < n_docs))
        if valid_pos.size > 0:
            sel_mask[doc_arr[valid_pos]] = True
        allowed_mask = allowed_mask & sel_mask
    active_ids = np.flatnonzero(allowed_mask)

    out = np.full((n_docs,), -1e30, dtype=np.float32)
    if active_ids.size == 0:
        return out
    if q_toks == 0:
        for d in active_ids.tolist():
            if int(offs[d + 1]) > int(offs[d]):
                out[d] = 0.0
        return out
    if n_toks == 0:
        return out
    codes_u8 = raw_u8 if raw_u8 is not None else _unpack_pq4d_fastscan_to_codes_u8_np(pb, n_toks)
    tok_sc = _pq4d_c16_score_dense_numpy_ref(qr, qc, cb, codes_u8, sb)
    for d in active_ids.tolist():
        s0, s1 = int(offs[d]), int(offs[d + 1])
        if s1 > s0:
            out[d] = float(np.sum(np.max(tok_sc[:, s0:s1], axis=1)))
    return out


def pq4d_c16_maxsim_search_topk_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codebook_f32: "np.ndarray",
    packed_blocks: "np.ndarray",
    doc_offsets: "np.ndarray",
    scale_bias_f16: "np.ndarray | None" = None,
    *,
    k: int = 10,
    raw_codes: "np.ndarray | None" = None,
    lut_bits: int = 6,
    polish_top_r: int = 64,
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused MaxSim Top-K over FastScan-packed `.vpack v3` `pq4d_c16` with optional bitset & doc-ID filtering."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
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

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    _keepalive = (bs_arr, doc_arr)
    del _keepalive

    if n_docs == 0 or (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        return np.full((k,), -1, dtype=np.int32), np.full((k,), -1e30, dtype=np.float32)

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
        out_i = np.empty((k,), dtype=np.int32)
        out_s = np.empty((k,), dtype=np.float32)
        lib.fast_cpu_pq4d_c16_maxsim_topk_filtered(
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
            int(k),
            int(lut_bits),
            int(polish_top_r),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        return out_i, out_s

    scores = pq4d_c16_score_maxsim_fastscan(
        qr,
        qc,
        cb,
        pb,
        offs,
        sb,
        raw_codes=raw_u8,
        lut_bits=lut_bits,
        polish_top_r=polish_top_r,
        allow_bitset=allow_bitset,
        doc_ids=doc_ids,
        use_neon=False,
        cpu_backend="numpy",
        max_threads=max_threads,
    )
    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    if allowed_mask is None:
        allowed_mask = np.ones((n_docs,), dtype=np.bool_)
    if doc_arr is not None:
        sel_mask = np.zeros((n_docs,), dtype=np.bool_)
        valid_pos = np.flatnonzero((doc_arr >= 0) & (doc_arr < n_docs))
        if valid_pos.size > 0:
            sel_mask[doc_arr[valid_pos]] = True
        allowed_mask = allowed_mask & sel_mask
    cand_ids = np.flatnonzero(allowed_mask).astype(np.int32)
    out_i = np.full((k,), -1, dtype=np.int32)
    out_s = np.full((k,), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return out_i, out_s
    cand_sc = scores[cand_ids]
    valid = np.flatnonzero(~np.isnan(cand_sc))
    if valid.size == 0:
        return out_i, out_s
    v_ids = cand_ids[valid]
    v_sc = cand_sc[valid]
    take = min(int(k), int(v_ids.size))
    order = np.lexsort((v_ids, -v_sc))[:take]
    out_i[:take] = v_ids[order]
    out_s[:take] = v_sc[order]
    return out_i, out_s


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
    """Single-pass NEON `vcntq_u8` / AVX-512 / AVX2 / SSE4.2 4-bit RaBitQ asymmetric scorer over `.vpack v3` `gw1b_fwht` (`[Q, N]`)."""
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
        if np.any(d_rn < np.float32(0.0)):
            q_bad = bool(np.isnan(qc[qi]) or np.isnan(qd[qi]))
            out[qi, d_rn < np.float32(0.0)] = np.float32(np.nan) if q_bad else np.float32(0.0)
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
    allow_bitset: "np.ndarray | None" = None,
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

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        del bs_arr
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
        if allow_bitset is None:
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
        else:
            lib.fast_cpu_gw1b_4bq_topk_filtered(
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
                bs_ptr,
                int(bs_words),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_2d else (out_i, out_s)
    del bs_arr

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_2d else (out_i, out_s)
    sc = gw1b_4bq_score_dense_fast(
        qp, qd, qc, db[cand_ids], dn[cand_ids], dim, use_neon=False, cpu_backend="numpy", max_threads=max_threads
    )
    eff_k = min(int(k), int(cand_ids.size))
    for qi in range(q_n):
        order = np.lexsort((cand_ids, -sc[qi]))[:eff_k]
        out_i[qi, :eff_k] = cand_ids[order]
        out_s[qi, :eff_k] = sc[qi, order]
    return (out_i[0], out_s[0]) if was_2d else (out_i, out_s)


_MAXSIM_AGG_TO_INT: dict[str, int] = {"sum": 0, "mean": 1, "max": 2}


def _as_gw1b_bits_u8(bits: "np.ndarray", dim: int, *, allow_1d: bool = False) -> tuple["np.ndarray", bool]:
    import numpy as np

    arr = np.asarray(bits)
    was_1d = arr.ndim == 1
    if was_1d:
        if not allow_1d:
            raise ValueError(f"gw1b bits must be 2D, got shape {arr.shape}")
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"gw1b bits must be 2D, got shape {arr.shape}")
    if arr.dtype == np.uint32:
        exp_words = dim // 32
        if int(arr.shape[1]) != exp_words:
            raise ValueError(f"gw1b uint32 bits must have shape [N, {exp_words}], got {arr.shape}")
        c32 = np.ascontiguousarray(arr, dtype=np.uint32)
        u8 = c32.view(np.uint8).reshape(int(c32.shape[0]), exp_words * 4)
        return u8, was_1d
    if arr.dtype == np.uint8:
        exp_bytes = dim // 8
        if int(arr.shape[1]) != exp_bytes:
            raise ValueError(f"gw1b uint8 bits must have shape [N, {exp_bytes}], got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.uint8), was_1d
    raise ValueError(f"gw1b bits must have dtype uint32 or uint8, got {arr.dtype}")


def _resolve_maxsim_active_docs_np(
    n_docs: int,
    allow_bitset: "np.ndarray | None",
    doc_ids: "np.ndarray | None",
) -> "np.ndarray":
    import numpy as np

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    if doc_ids is not None:
        raw = np.asarray(doc_ids, dtype=np.int32).reshape(-1)
        seen = np.zeros((n_docs,), dtype=np.bool_)
        out_list: list[int] = []
        for d in raw.tolist():
            if 0 <= d < n_docs and not seen[d] and (allowed_mask is None or bool(allowed_mask[d])):
                seen[d] = True
                out_list.append(d)
        return np.asarray(out_list, dtype=np.int32)
    if allowed_mask is not None:
        return np.flatnonzero(allowed_mask).astype(np.int32)
    return np.arange(n_docs, dtype=np.int32)


def _gw1b_1bq_score_dense_numpy(
    q_bits_u8: "np.ndarray",
    q_norm: "np.ndarray",
    q_const: "np.ndarray",
    d_bits_u8: "np.ndarray",
    d_norms_f16: "np.ndarray",
    dim: int,
    allow_bitset: "np.ndarray | None" = None,
) -> "np.ndarray":
    import numpy as np

    q_n = int(q_bits_u8.shape[0])
    n_docs = int(d_bits_u8.shape[0])
    out = np.full((q_n, n_docs), -1e30, dtype=np.float32)
    if q_n == 0 or n_docs == 0:
        return out
    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    if allowed_mask is not None:
        active_ids = np.flatnonzero(allowed_mask)
        if active_ids.size == 0:
            return out
    else:
        active_ids = None

    cos_lut = np.cos(np.pi * np.arange(dim + 1, dtype=np.float64) / float(dim)).astype(np.float32)
    d_rn_all = np.asarray(d_norms_f16, dtype=np.float32)
    q_bad = np.isnan(q_const) | np.isnan(q_norm)
    bitwise_count = getattr(np, "bitwise_count", None)
    pop_lut = None if bitwise_count is not None else np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    chunk_docs = max(64, min(n_docs, (2 << 20) // max(q_n * (dim // 8), 1)))
    def _score_block(db_sub: "np.ndarray", drn_sub: "np.ndarray") -> "np.ndarray":
        half_rd2 = np.float32(0.5) * drn_sub * drn_sub
        if bitwise_count is not None:
            ham = np.sum(bitwise_count(np.bitwise_xor(q_bits_u8[:, None, :], db_sub[None, :, :])), axis=-1, dtype=np.int32)
        else:
            assert pop_lut is not None
            ham = np.sum(pop_lut[np.bitwise_xor(q_bits_u8[:, None, :], db_sub[None, :, :])], axis=-1, dtype=np.int32)
        sc = (q_const[:, None] - half_rd2[None, :]) + (q_norm[:, None] * drn_sub[None, :]) * cos_lut[ham]
        zero_m = drn_sub < np.float32(0.0)
        if np.any(zero_m):
            sc[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
        return sc.astype(np.float32, copy=False)

    if active_ids is None:
        for st in range(0, n_docs, chunk_docs):
            ed = min(st + chunk_docs, n_docs)
            out[:, st:ed] = _score_block(d_bits_u8[st:ed], d_rn_all[st:ed])
    else:
        n_act = int(active_ids.size)
        for st in range(0, n_act, chunk_docs):
            ids = active_ids[st : min(st + chunk_docs, n_act)]
            out[:, ids] = _score_block(d_bits_u8[ids], d_rn_all[ids])
    return out


def gw1b_1bq_score_dense(
    q_bits: "np.ndarray",
    q_norm: "np.ndarray",
    q_const: "np.ndarray",
    d_bits: "np.ndarray",
    d_norms_f16: "np.ndarray",
    dim: int,
    *,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Multi-ISA C++17 SIMD XOR+POPCNT 1-bit query (`1bQ`) dense scorer over `.vpack v3` `gw1b_fwht` (`[Q, N]`)."""
    import numpy as np

    if dim <= 0 or (dim % 32) != 0:
        raise ValueError(f"gw1b_1bq requires dim > 0 and divisible by 32, got {dim}")
    qb_u8, was_1d = _as_gw1b_bits_u8(q_bits, dim, allow_1d=True)
    db_u8, _ = _as_gw1b_bits_u8(d_bits, dim, allow_1d=False)
    qn = np.ascontiguousarray(np.atleast_1d(q_norm), dtype=np.float32)
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    dn = np.ascontiguousarray(d_norms_f16, dtype=np.float16)
    q_n, n_docs = int(qb_u8.shape[0]), int(db_u8.shape[0])
    if qn.size != q_n or qc.size != q_n:
        raise ValueError(f"q_norm/q_const size mismatch for Q={q_n}")
    if dn.ndim != 1 or int(dn.shape[0]) != n_docs:
        raise ValueError(f"d_norms_f16 must have shape ({n_docs},), got {dn.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty
    if allow_bitset is not None and bs_words == 0:
        out_e = np.full((q_n, n_docs), -1e30, dtype=np.float32)
        return out_e[0] if was_1d else out_e

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        dn_u16 = dn.view(np.uint16)
        out = np.empty((q_n, n_docs), dtype=np.float32)
        lib.fast_cpu_gw1b_1bq_score_dense(
            qb_u8.ctypes.data,
            qn.ctypes.data,
            qc.ctypes.data,
            db_u8.ctypes.data,
            dn_u16.ctypes.data,
            int(q_n),
            int(n_docs),
            int(dim),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            out.ctypes.data,
        )
        del bs_arr
        return out[0] if was_1d else out

    out = _gw1b_1bq_score_dense_numpy(qb_u8, qn, qc, db_u8, dn, dim, allow_bitset=allow_bitset)
    return out[0] if was_1d else out


gw1b_1bq_score_dense_fast = gw1b_1bq_score_dense


def gw1b_1bq_topk_dense(
    q_bits: "np.ndarray",
    q_norm: "np.ndarray",
    q_const: "np.ndarray",
    d_bits: "np.ndarray",
    d_norms_f16: "np.ndarray",
    dim: int,
    *,
    k: int = 10,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused Multi-ISA C++17 SIMD Top-K 1-bit query (`1bQ`) scorer over `.vpack v3` `gw1b_fwht`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if dim <= 0 or (dim % 32) != 0:
        raise ValueError(f"gw1b_1bq requires dim > 0 and divisible by 32, got {dim}")
    qb_u8, was_1d = _as_gw1b_bits_u8(q_bits, dim, allow_1d=True)
    db_u8, _ = _as_gw1b_bits_u8(d_bits, dim, allow_1d=False)
    qn = np.ascontiguousarray(np.atleast_1d(q_norm), dtype=np.float32)
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    dn = np.ascontiguousarray(d_norms_f16, dtype=np.float16)
    q_n, n_docs = int(qb_u8.shape[0]), int(db_u8.shape[0])
    if qn.size != q_n or qc.size != q_n:
        raise ValueError(f"q_norm/q_const size mismatch for Q={q_n}")
    if dn.ndim != 1 or int(dn.shape[0]) != n_docs:
        raise ValueError(f"d_norms_f16 must have shape ({n_docs},), got {dn.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        dn_u16 = dn.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        lib.fast_cpu_gw1b_1bq_topk_filtered(
            qb_u8.ctypes.data,
            qn.ctypes.data,
            qc.ctypes.data,
            db_u8.ctypes.data,
            dn_u16.ctypes.data,
            int(q_n),
            int(n_docs),
            int(dim),
            int(k),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    sc = _gw1b_1bq_score_dense_numpy(qb_u8, qn, qc, db_u8[cand_ids], dn[cand_ids], dim)
    for qi in range(q_n):
        valid_q = ~np.isnan(sc[qi])
        if not np.any(valid_q):
            continue
        c_ids = cand_ids[valid_q]
        c_sc = sc[qi, valid_q]
        take = min(int(k), int(c_ids.size))
        order = np.lexsort((c_ids, -c_sc))[:take]
        out_i[qi, :take] = c_ids[order]
        out_s[qi, :take] = c_sc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


gw1b_1bq_topk_dense_fast = gw1b_1bq_topk_dense


def gw1b_1bq_score_maxsim_fast(
    q_bits: "np.ndarray",
    q_norm: "np.ndarray",
    q_const: "np.ndarray",
    d_bits: "np.ndarray",
    d_norms_f16: "np.ndarray",
    doc_offsets: "np.ndarray",
    dim: int,
    *,
    agg: str = "sum",
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Zero-materialization Multi-ISA C++17 SIMD Fused MaxSim (`sum`/`mean`/`max`) for `gw1b_1bq`."""
    import numpy as np

    if agg not in _MAXSIM_AGG_TO_INT:
        raise ValueError(f"Unsupported agg {agg!r}; expected one of {sorted(_MAXSIM_AGG_TO_INT)}")
    agg_int = _MAXSIM_AGG_TO_INT[agg]
    if dim <= 0 or (dim % 32) != 0:
        raise ValueError(f"gw1b_1bq requires dim > 0 and divisible by 32, got {dim}")
    qb_u8, _ = _as_gw1b_bits_u8(q_bits, dim, allow_1d=False)
    db_u8, _ = _as_gw1b_bits_u8(d_bits, dim, allow_1d=False)
    q_toks = int(qb_u8.shape[0])
    qn = np.ascontiguousarray(q_norm, dtype=np.float32).reshape(-1)
    qc = np.ascontiguousarray(q_const, dtype=np.float32).reshape(-1)
    if qn.size != q_toks or qc.size != q_toks:
        raise ValueError(f"q_norm/q_const size mismatch for Q_toks={q_toks}")
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    if int(db_u8.shape[0]) < n_toks:
        raise ValueError(f"doc_offsets[-1]={n_toks} exceeds d_bits rows {int(db_u8.shape[0])}")
    dn = np.ascontiguousarray(d_norms_f16, dtype=np.float16)
    if dn.ndim != 1 or int(dn.shape[0]) < n_toks:
        raise ValueError(f"d_norms_f16 length {dn.shape} < doc_offsets[-1]={n_toks}")
    if n_docs == 0:
        return np.empty((0,), dtype=np.float32)

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    if (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        del bs_arr, doc_arr
        return np.full((n_docs,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        dn_u16 = dn.view(np.uint16)
        out = np.empty((n_docs,), dtype=np.float32)
        lib.fast_cpu_gw1b_1bq_maxsim_scores_filtered(
            qb_u8.ctypes.data,
            qn.ctypes.data,
            qc.ctypes.data,
            db_u8.ctypes.data,
            dn_u16.ctypes.data,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            int(agg_int),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out.ctypes.data,
        )
        del bs_arr, doc_arr
        return out

    del bs_arr, doc_arr
    out = np.full((n_docs,), -1e30, dtype=np.float32)
    active = _resolve_maxsim_active_docs_np(n_docs, allow_bitset, doc_ids)
    if active.size == 0:
        return out
    if q_toks == 0:
        lens = offs[active + 1] - offs[active]
        out[active[lens > 0]] = np.float32(0.0)
        return out
    for d in active.tolist():
        s0, s1 = int(offs[d]), int(offs[d + 1])
        if s1 <= s0:
            continue
        sc = _gw1b_1bq_score_dense_numpy(qb_u8, qn, qc, db_u8[s0:s1], dn[s0:s1], dim)
        q_mx = np.max(sc, axis=1)
        if agg == "max":
            out[d] = np.float32(np.max(q_mx))
        elif agg == "mean":
            out[d] = np.float32(np.sum(q_mx, dtype=np.float32) / np.float32(q_toks))
        else:
            out[d] = np.float32(np.sum(q_mx, dtype=np.float32))
    return out


gw1b_1bq_maxsim_scores_filtered = gw1b_1bq_score_maxsim_fast


def gw1b_1bq_maxsim_search_topk_fast(
    q_bits: "np.ndarray",
    q_norm: "np.ndarray",
    q_const: "np.ndarray",
    d_bits: "np.ndarray",
    d_norms_f16: "np.ndarray",
    doc_offsets: "np.ndarray",
    dim: int,
    *,
    k: int = 10,
    agg: str = "sum",
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Zero-materialization Fused MaxSim Top-K for `gw1b_1bq`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if agg not in _MAXSIM_AGG_TO_INT:
        raise ValueError(f"Unsupported agg {agg!r}; expected one of {sorted(_MAXSIM_AGG_TO_INT)}")
    agg_int = _MAXSIM_AGG_TO_INT[agg]
    if dim <= 0 or (dim % 32) != 0:
        raise ValueError(f"gw1b_1bq requires dim > 0 and divisible by 32, got {dim}")
    qb_u8, _ = _as_gw1b_bits_u8(q_bits, dim, allow_1d=False)
    db_u8, _ = _as_gw1b_bits_u8(d_bits, dim, allow_1d=False)
    q_toks = int(qb_u8.shape[0])
    qn = np.ascontiguousarray(q_norm, dtype=np.float32).reshape(-1)
    qc = np.ascontiguousarray(q_const, dtype=np.float32).reshape(-1)
    if qn.size != q_toks or qc.size != q_toks:
        raise ValueError(f"q_norm/q_const size mismatch for Q_toks={q_toks}")
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    if int(db_u8.shape[0]) < n_toks:
        raise ValueError(f"doc_offsets[-1]={n_toks} exceeds d_bits rows {int(db_u8.shape[0])}")
    dn = np.ascontiguousarray(d_norms_f16, dtype=np.float16)
    if dn.ndim != 1 or int(dn.shape[0]) < n_toks:
        raise ValueError(f"d_norms_f16 length {dn.shape} < doc_offsets[-1]={n_toks}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    if n_docs == 0 or (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        del bs_arr, doc_arr
        return np.full((k,), -1, dtype=np.int32), np.full((k,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        dn_u16 = dn.view(np.uint16)
        out_i = np.empty((k,), dtype=np.int32)
        out_s = np.empty((k,), dtype=np.float32)
        lib.fast_cpu_gw1b_1bq_maxsim_topk_filtered(
            qb_u8.ctypes.data,
            qn.ctypes.data,
            qc.ctypes.data,
            db_u8.ctypes.data,
            dn_u16.ctypes.data,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            int(k),
            int(agg_int),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        del bs_arr, doc_arr
        return out_i, out_s

    del bs_arr, doc_arr
    scores = gw1b_1bq_score_maxsim_fast(
        qb_u8, qn, qc, db_u8, dn, offs, dim,
        agg=agg, allow_bitset=allow_bitset, doc_ids=doc_ids,
        use_neon=False, cpu_backend="numpy", max_threads=max_threads,
    )
    cand_ids = _resolve_maxsim_active_docs_np(n_docs, allow_bitset, doc_ids)
    out_i = np.full((k,), -1, dtype=np.int32)
    out_s = np.full((k,), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return out_i, out_s
    cand_sc = scores[cand_ids]
    valid = ~np.isnan(cand_sc)
    if not np.any(valid):
        return out_i, out_s
    c_ids = cand_ids[valid]
    c_sc = cand_sc[valid]
    eff_k = min(int(k), int(c_ids.size))
    order = np.lexsort((c_ids, -c_sc))[:eff_k]
    out_i[:eff_k] = c_ids[order]
    out_s[:eff_k] = c_sc[order]
    return out_i, out_s


gw1b_1bq_maxsim_topk_filtered = gw1b_1bq_maxsim_search_topk_fast


_L5_COMPAND_TO_INT: dict[str, int] = {"none": 0, "dg_55_75": 1, "dg_65_75": 2}


def _e8_2b_score_dense_chunked_np(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    *,
    symmetric: bool = True,
    allow_bitset: "np.ndarray | None" = None,
) -> "np.ndarray":
    import numpy as np
    from .vpack_compressed import dequantize_e8_2b  # noqa: PLC0415

    q_n, dim = int(q_c_rot.shape[0]), int(q_c_rot.shape[1])
    n_docs = int(codes_u32.shape[0])
    out = np.full((q_n, n_docs), -1e30, dtype=np.float32)
    if q_n == 0 or n_docs == 0:
        return out
    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    if allowed_mask is not None:
        active_ids = np.flatnonzero(allowed_mask)
        if active_ids.size == 0:
            return out
    else:
        active_ids = None

    # Bound temporary dequant working memory to <= 4 MiB
    chunk_docs = max(64, min(n_docs, (4 << 20) // max(dim * 4, 1)))
    qc_col = q_const[:, None].astype(np.float32)
    q_bad = (~np.all(np.isfinite(q_c_rot), axis=-1)) | np.isnan(qc_col[:, 0])
    if active_ids is None:
        for st in range(0, n_docs, chunk_docs):
            ed = min(st + chunk_docs, n_docs)
            d_hat, biases = dequantize_e8_2b(codes_u32[st:ed], scale_bias_f16[st:ed], symmetric=symmetric)
            blk = qc_col + biases[None, :] + (q_c_rot @ d_hat.T)
            zero_m = biases > np.float32(0.0)
            if np.any(zero_m):
                blk[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
            out[:, st:ed] = blk
    else:
        n_act = int(active_ids.size)
        for st in range(0, n_act, chunk_docs):
            ids = active_ids[st : min(st + chunk_docs, n_act)]
            d_hat, biases = dequantize_e8_2b(codes_u32[ids], scale_bias_f16[ids], symmetric=symmetric)
            blk = qc_col + biases[None, :] + (q_c_rot @ d_hat.T)
            zero_m = biases > np.float32(0.0)
            if np.any(zero_m):
                blk[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
            out[:, ids] = blk
    return out


def _l5_r4_score_dense_chunked_np(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    *,
    symmetric: bool = True,
    compand_mode: str = "none",
    allow_bitset: "np.ndarray | None" = None,
) -> "np.ndarray":
    import numpy as np
    from .vpack_compressed import dequantize_l5_r4  # noqa: PLC0415

    q_n, dim = int(q_c_rot.shape[0]), int(q_c_rot.shape[1])
    n_docs = int(codes_u32.shape[0])
    out = np.full((q_n, n_docs), -1e30, dtype=np.float32)
    if q_n == 0 or n_docs == 0:
        return out
    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    if allowed_mask is not None:
        active_ids = np.flatnonzero(allowed_mask)
        if active_ids.size == 0:
            return out
    else:
        active_ids = None

    chunk_docs = max(64, min(n_docs, (4 << 20) // max(dim * 4, 1)))
    qc_col = q_const[:, None].astype(np.float32)
    q_bad = (~np.all(np.isfinite(q_c_rot), axis=-1)) | np.isnan(qc_col[:, 0])
    if active_ids is None:
        for st in range(0, n_docs, chunk_docs):
            ed = min(st + chunk_docs, n_docs)
            d_hat, biases = dequantize_l5_r4(
                codes_u32[st:ed], scale_bias_f16[st:ed], dim=dim, symmetric=symmetric, compand_mode=compand_mode  # type: ignore[arg-type]
            )
            blk = qc_col + biases[None, :] + (q_c_rot @ d_hat.T)
            zero_m = biases > np.float32(0.0)
            if np.any(zero_m):
                blk[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
            out[:, st:ed] = blk
    else:
        n_act = int(active_ids.size)
        for st in range(0, n_act, chunk_docs):
            ids = active_ids[st : min(st + chunk_docs, n_act)]
            d_hat, biases = dequantize_l5_r4(
                codes_u32[ids], scale_bias_f16[ids], dim=dim, symmetric=symmetric, compand_mode=compand_mode  # type: ignore[arg-type]
            )
            blk = qc_col + biases[None, :] + (q_c_rot @ d_hat.T)
            zero_m = biases > np.float32(0.0)
            if np.any(zero_m):
                blk[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
            out[:, ids] = blk
    return out


def e8_2b_score_dense_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    *,
    symmetric: bool = True,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Multi-ISA C++17 SIMD (`vqtbl1q_u8`/`vpshufb`) L1 nibble-LUT FastScan scorer for `.vpack v3` `e8_2b`."""
    import numpy as np

    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 64) != 0:
        raise ValueError(f"e8_2b FastScan requires dim > 0 and divisible by 64, got {dim}")
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != q_n:
        raise ValueError(f"q_const size {qc.size} != Q={q_n}")
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    n_docs = int(cd.shape[0])
    exp_words = dim // 16
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words:
        raise ValueError(f"e8_2b codes_u32 must have shape [N, {exp_words}], got {cd.shape}")
    if sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty
    if allow_bitset is not None and bs_words == 0:
        out_e = np.full((q_n, n_docs), -1e30, dtype=np.float32)
        return out_e[0] if was_1d else out_e

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out = np.empty((q_n, n_docs), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_e8_2b_scores(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(max_threads),
                out.ctypes.data,
            )
        else:
            lib.fast_cpu_e8_2b_scores_filtered(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out.ctypes.data,
            )
        del bs_arr
        return out[0] if was_1d else out

    out = _e8_2b_score_dense_chunked_np(qr, qc, cd, sb, symmetric=symmetric, allow_bitset=allow_bitset)
    return out[0] if was_1d else out


def e8_2b_topk_dense_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    *,
    k: int = 10,
    symmetric: bool = True,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused Multi-ISA C++17 SIMD FastScan Top-K + in-scan `allow_bitset` for `.vpack v3` `e8_2b`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 64) != 0:
        raise ValueError(f"e8_2b FastScan requires dim > 0 and divisible by 64, got {dim}")
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != q_n:
        raise ValueError(f"q_const size {qc.size} != Q={q_n}")
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    n_docs = int(cd.shape[0])
    exp_words = dim // 16
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words:
        raise ValueError(f"e8_2b codes_u32 must have shape [N, {exp_words}], got {cd.shape}")
    if sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_e8_2b_topk(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(k),
                int(max_threads),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        else:
            lib.fast_cpu_e8_2b_topk_filtered(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(k),
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    sc = _e8_2b_score_dense_chunked_np(qr, qc, cd[cand_ids], sb[cand_ids], symmetric=symmetric)
    for qi in range(q_n):
        if not np.all(np.isfinite(qr[qi])) or np.isnan(qc[qi]):
            continue
        valid_q = ~np.isnan(sc[qi])
        if not np.any(valid_q):
            continue
        c_ids = cand_ids[valid_q]
        c_sc = sc[qi, valid_q]
        take = min(int(k), int(c_ids.size))
        order = np.lexsort((c_ids, -c_sc))[:take]
        out_i[qi, :take] = c_ids[order]
        out_s[qi, :take] = c_sc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def e8_2b_score_maxsim_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    doc_offsets: "np.ndarray",
    *,
    symmetric: bool = True,
    agg: str = "sum",
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Zero-materialization Multi-ISA C++17 SIMD Fused int18 MaxSim (`sum`/`mean`/`max`) for `e8_2b`."""
    import numpy as np

    if agg not in _MAXSIM_AGG_TO_INT:
        raise ValueError(f"Unsupported agg {agg!r}; expected one of {sorted(_MAXSIM_AGG_TO_INT)}")
    agg_int = _MAXSIM_AGG_TO_INT[agg]
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 2D [Q_toks, D], got shape {qr.shape}")
    q_toks, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 64) != 0:
        raise ValueError(f"e8_2b FastScan requires dim > 0 and divisible by 64, got {dim}")
    qc = np.ascontiguousarray(q_const, dtype=np.float32).reshape(-1)
    if qc.size != q_toks:
        raise ValueError(f"q_const size {qc.size} != Q_toks={q_toks}")
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    exp_words = dim // 16
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words or int(cd.shape[0]) < n_toks:
        raise ValueError(f"e8_2b codes_u32 must have shape [>={n_toks}, {exp_words}], got {cd.shape}")
    if sb.ndim != 2 or int(sb.shape[1]) != 2 or int(sb.shape[0]) < n_toks:
        raise ValueError(f"scale_bias_f16 must have shape (>={n_toks}, 2), got {sb.shape}")
    if n_docs == 0:
        return np.empty((0,), dtype=np.float32)

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    if (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        del bs_arr, doc_arr
        return np.full((n_docs,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out = np.empty((n_docs,), dtype=np.float32)
        lib.fast_cpu_e8_2b_maxsim_scores_filtered(
            qr.ctypes.data,
            qc.ctypes.data,
            cd.ctypes.data,
            sb_u16.ctypes.data,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            1 if symmetric else 0,
            int(agg_int),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out.ctypes.data,
        )
        del bs_arr, doc_arr
        return out

    del bs_arr, doc_arr
    out = np.full((n_docs,), -1e30, dtype=np.float32)
    active = _resolve_maxsim_active_docs_np(n_docs, allow_bitset, doc_ids)
    if active.size == 0:
        return out
    if q_toks == 0:
        lens = offs[active + 1] - offs[active]
        out[active[lens > 0]] = np.float32(0.0)
        return out
    for d in active.tolist():
        s0, s1 = int(offs[d]), int(offs[d + 1])
        if s1 <= s0:
            continue
        sc = _e8_2b_score_dense_chunked_np(qr, qc, cd[s0:s1], sb[s0:s1], symmetric=symmetric)
        q_mx = np.max(sc, axis=1)
        if agg == "max":
            out[d] = np.float32(np.max(q_mx))
        elif agg == "mean":
            out[d] = np.float32(np.sum(q_mx, dtype=np.float32) / np.float32(q_toks))
        else:
            out[d] = np.float32(np.sum(q_mx, dtype=np.float32))
    return out


e8_2b_maxsim_scores_filtered = e8_2b_score_maxsim_fastscan


def e8_2b_maxsim_search_topk_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    doc_offsets: "np.ndarray",
    *,
    k: int = 10,
    symmetric: bool = True,
    agg: str = "sum",
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Zero-materialization Fused int18 MaxSim Top-K for `e8_2b`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if agg not in _MAXSIM_AGG_TO_INT:
        raise ValueError(f"Unsupported agg {agg!r}; expected one of {sorted(_MAXSIM_AGG_TO_INT)}")
    agg_int = _MAXSIM_AGG_TO_INT[agg]
    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 2D [Q_toks, D], got shape {qr.shape}")
    q_toks, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 64) != 0:
        raise ValueError(f"e8_2b FastScan requires dim > 0 and divisible by 64, got {dim}")
    qc = np.ascontiguousarray(q_const, dtype=np.float32).reshape(-1)
    if qc.size != q_toks:
        raise ValueError(f"q_const size {qc.size} != Q_toks={q_toks}")
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    exp_words = dim // 16
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words or int(cd.shape[0]) < n_toks:
        raise ValueError(f"e8_2b codes_u32 must have shape [>={n_toks}, {exp_words}], got {cd.shape}")
    if sb.ndim != 2 or int(sb.shape[1]) != 2 or int(sb.shape[0]) < n_toks:
        raise ValueError(f"scale_bias_f16 must have shape (>={n_toks}, 2), got {sb.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    if n_docs == 0 or (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        del bs_arr, doc_arr
        return np.full((k,), -1, dtype=np.int32), np.full((k,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out_i = np.empty((k,), dtype=np.int32)
        out_s = np.empty((k,), dtype=np.float32)
        lib.fast_cpu_e8_2b_maxsim_topk_filtered(
            qr.ctypes.data,
            qc.ctypes.data,
            cd.ctypes.data,
            sb_u16.ctypes.data,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            1 if symmetric else 0,
            int(k),
            int(agg_int),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        del bs_arr, doc_arr
        return out_i, out_s

    del bs_arr, doc_arr
    scores = e8_2b_score_maxsim_fastscan(
        qr, qc, cd, sb, offs,
        symmetric=symmetric, agg=agg, allow_bitset=allow_bitset, doc_ids=doc_ids,
        use_neon=False, cpu_backend="numpy", max_threads=max_threads,
    )
    cand_ids = _resolve_maxsim_active_docs_np(n_docs, allow_bitset, doc_ids)
    out_i = np.full((k,), -1, dtype=np.int32)
    out_s = np.full((k,), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return out_i, out_s
    cand_sc = scores[cand_ids]
    valid = ~np.isnan(cand_sc)
    if not np.any(valid):
        return out_i, out_s
    c_ids = cand_ids[valid]
    c_sc = cand_sc[valid]
    eff_k = min(int(k), int(c_ids.size))
    order = np.lexsort((c_ids, -c_sc))[:eff_k]
    out_i[:eff_k] = c_ids[order]
    out_s[:eff_k] = c_sc[order]
    return out_i, out_s


e8_2b_maxsim_topk_filtered = e8_2b_maxsim_search_topk_fastscan


def l5_r4_score_dense_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    *,
    symmetric: bool = True,
    compand_mode: str = "none",
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Multi-ISA C++17 SIMD (`vqtbl1q_u8`/`vpshufb`) L1 nibble-LUT FastScan scorer for `.vpack v3` `l5_r4`."""
    import numpy as np

    if compand_mode not in _L5_COMPAND_TO_INT:
        raise ValueError(
            f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(_L5_COMPAND_TO_INT)}"
        )
    cm_int = _L5_COMPAND_TO_INT[compand_mode]
    if cm_int != 0 and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={compand_mode!r} requires symmetric=True")

    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 128) != 0:
        raise ValueError(f"l5_r4 FastScan requires dim > 0 and divisible by 128, got {dim}")
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != q_n:
        raise ValueError(f"q_const size {qc.size} != Q={q_n}")
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    n_docs = int(cd.shape[0])
    exp_words = (dim // 128) * 11
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words:
        raise ValueError(f"l5_r4 codes_u32 must have shape [N, {exp_words}], got {cd.shape}")
    if sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty
    if allow_bitset is not None and bs_words == 0:
        out_e = np.full((q_n, n_docs), -1e30, dtype=np.float32)
        return out_e[0] if was_1d else out_e

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out = np.empty((q_n, n_docs), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_l5_r4_scores(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(cm_int),
                int(max_threads),
                out.ctypes.data,
            )
        else:
            lib.fast_cpu_l5_r4_scores_filtered(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(cm_int),
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out.ctypes.data,
            )
        del bs_arr
        return out[0] if was_1d else out

    out = _l5_r4_score_dense_chunked_np(
        qr, qc, cd, sb, symmetric=symmetric, compand_mode=compand_mode, allow_bitset=allow_bitset
    )
    return out[0] if was_1d else out


def l5_r4_topk_dense_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    *,
    k: int = 10,
    symmetric: bool = True,
    compand_mode: str = "none",
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Fused Multi-ISA C++17 SIMD FastScan Top-K + in-scan `allow_bitset` for `.vpack v3` `l5_r4`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if compand_mode not in _L5_COMPAND_TO_INT:
        raise ValueError(
            f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(_L5_COMPAND_TO_INT)}"
        )
    cm_int = _L5_COMPAND_TO_INT[compand_mode]
    if cm_int != 0 and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={compand_mode!r} requires symmetric=True")

    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 128) != 0:
        raise ValueError(f"l5_r4 FastScan requires dim > 0 and divisible by 128, got {dim}")
    qc = np.ascontiguousarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != q_n:
        raise ValueError(f"q_const size {qc.size} != Q={q_n}")
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    n_docs = int(cd.shape[0])
    exp_words = (dim // 128) * 11
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words:
        raise ValueError(f"l5_r4 codes_u32 must have shape [N, {exp_words}], got {cd.shape}")
    if sb.shape != (n_docs, 2):
        raise ValueError(f"scale_bias_f16 must have shape ({n_docs}, 2), got {sb.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_l5_r4_topk(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(cm_int),
                int(k),
                int(max_threads),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        else:
            lib.fast_cpu_l5_r4_topk_filtered(
                qr.ctypes.data,
                qc.ctypes.data,
                cd.ctypes.data,
                sb_u16.ctypes.data,
                int(q_n),
                int(n_docs),
                int(dim),
                1 if symmetric else 0,
                int(cm_int),
                int(k),
                int(max_threads),
                bs_ptr,
                int(bs_words),
                out_i.ctypes.data,
                out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    sc = _l5_r4_score_dense_chunked_np(
        qr, qc, cd[cand_ids], sb[cand_ids], symmetric=symmetric, compand_mode=compand_mode
    )
    for qi in range(q_n):
        if not np.all(np.isfinite(qr[qi])) or np.isnan(qc[qi]):
            continue
        valid_q = ~np.isnan(sc[qi])
        if not np.any(valid_q):
            continue
        c_ids = cand_ids[valid_q]
        c_sc = sc[qi, valid_q]
        take = min(int(k), int(c_ids.size))
        order = np.lexsort((c_ids, -c_sc))[:take]
        out_i[qi, :take] = c_ids[order]
        out_s[qi, :take] = c_sc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def l5_r4_score_maxsim_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    doc_offsets: "np.ndarray",
    *,
    symmetric: bool = True,
    compand_mode: str = "none",
    agg: str = "sum",
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> "np.ndarray":
    """Zero-materialization Multi-ISA C++17 SIMD Fused int18 MaxSim (`sum`/`mean`/`max`) for `l5_r4`."""
    import numpy as np

    if agg not in _MAXSIM_AGG_TO_INT:
        raise ValueError(f"Unsupported agg {agg!r}; expected one of {sorted(_MAXSIM_AGG_TO_INT)}")
    agg_int = _MAXSIM_AGG_TO_INT[agg]
    if compand_mode not in _L5_COMPAND_TO_INT:
        raise ValueError(
            f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(_L5_COMPAND_TO_INT)}"
        )
    cm_int = _L5_COMPAND_TO_INT[compand_mode]
    if cm_int != 0 and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={compand_mode!r} requires symmetric=True")

    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 2D [Q_toks, D], got shape {qr.shape}")
    q_toks, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 128) != 0:
        raise ValueError(f"l5_r4 FastScan requires dim > 0 and divisible by 128, got {dim}")
    qc = np.ascontiguousarray(q_const, dtype=np.float32).reshape(-1)
    if qc.size != q_toks:
        raise ValueError(f"q_const size {qc.size} != Q_toks={q_toks}")
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    exp_words = (dim // 128) * 11
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words or int(cd.shape[0]) < n_toks:
        raise ValueError(f"l5_r4 codes_u32 must have shape [>={n_toks}, {exp_words}], got {cd.shape}")
    if sb.ndim != 2 or int(sb.shape[1]) != 2 or int(sb.shape[0]) < n_toks:
        raise ValueError(f"scale_bias_f16 must have shape (>={n_toks}, 2), got {sb.shape}")
    if n_docs == 0:
        return np.empty((0,), dtype=np.float32)

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    if (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        del bs_arr, doc_arr
        return np.full((n_docs,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out = np.empty((n_docs,), dtype=np.float32)
        lib.fast_cpu_l5_r4_maxsim_scores_filtered(
            qr.ctypes.data,
            qc.ctypes.data,
            cd.ctypes.data,
            sb_u16.ctypes.data,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            1 if symmetric else 0,
            int(cm_int),
            int(agg_int),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out.ctypes.data,
        )
        del bs_arr, doc_arr
        return out

    del bs_arr, doc_arr
    out = np.full((n_docs,), -1e30, dtype=np.float32)
    active = _resolve_maxsim_active_docs_np(n_docs, allow_bitset, doc_ids)
    if active.size == 0:
        return out
    if q_toks == 0:
        lens = offs[active + 1] - offs[active]
        out[active[lens > 0]] = np.float32(0.0)
        return out
    for d in active.tolist():
        s0, s1 = int(offs[d]), int(offs[d + 1])
        if s1 <= s0:
            continue
        sc = _l5_r4_score_dense_chunked_np(
            qr, qc, cd[s0:s1], sb[s0:s1], symmetric=symmetric, compand_mode=compand_mode
        )
        q_mx = np.max(sc, axis=1)
        if agg == "max":
            out[d] = np.float32(np.max(q_mx))
        elif agg == "mean":
            out[d] = np.float32(np.sum(q_mx, dtype=np.float32) / np.float32(q_toks))
        else:
            out[d] = np.float32(np.sum(q_mx, dtype=np.float32))
    return out


l5_r4_maxsim_scores_filtered = l5_r4_score_maxsim_fastscan


def l5_r4_maxsim_search_topk_fastscan(
    q_c_rot: "np.ndarray",
    q_const: "np.ndarray",
    codes_u32: "np.ndarray",
    scale_bias_f16: "np.ndarray",
    doc_offsets: "np.ndarray",
    *,
    k: int = 10,
    symmetric: bool = True,
    compand_mode: str = "none",
    agg: str = "sum",
    allow_bitset: "np.ndarray | None" = None,
    doc_ids: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Zero-materialization Fused int18 MaxSim Top-K for `l5_r4`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if agg not in _MAXSIM_AGG_TO_INT:
        raise ValueError(f"Unsupported agg {agg!r}; expected one of {sorted(_MAXSIM_AGG_TO_INT)}")
    agg_int = _MAXSIM_AGG_TO_INT[agg]
    if compand_mode not in _L5_COMPAND_TO_INT:
        raise ValueError(
            f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(_L5_COMPAND_TO_INT)}"
        )
    cm_int = _L5_COMPAND_TO_INT[compand_mode]
    if cm_int != 0 and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={compand_mode!r} requires symmetric=True")

    qr = np.ascontiguousarray(q_c_rot, dtype=np.float32)
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 2D [Q_toks, D], got shape {qr.shape}")
    q_toks, dim = int(qr.shape[0]), int(qr.shape[1])
    if dim <= 0 or (dim % 128) != 0:
        raise ValueError(f"l5_r4 FastScan requires dim > 0 and divisible by 128, got {dim}")
    qc = np.ascontiguousarray(q_const, dtype=np.float32).reshape(-1)
    if qc.size != q_toks:
        raise ValueError(f"q_const size {qc.size} != Q_toks={q_toks}")
    offs = np.ascontiguousarray(doc_offsets, dtype=np.int32)
    if offs.ndim != 1 or offs.size < 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("doc_offsets must be 1D, non-decreasing, and start at 0")
    n_docs = int(offs.size) - 1
    n_toks = int(offs[-1])
    cd = np.ascontiguousarray(codes_u32, dtype=np.uint32)
    sb = np.ascontiguousarray(scale_bias_f16, dtype=np.float16)
    exp_words = (dim // 128) * 11
    if cd.ndim != 2 or int(cd.shape[1]) != exp_words or int(cd.shape[0]) < n_toks:
        raise ValueError(f"l5_r4 codes_u32 must have shape [>={n_toks}, {exp_words}], got {cd.shape}")
    if sb.ndim != 2 or int(sb.shape[1]) != 2 or int(sb.shape[0]) < n_toks:
        raise ValueError(f"scale_bias_f16 must have shape (>={n_toks}, 2), got {sb.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    doc_arr, doc_ptr, doc_cnt = _prepare_subset_ids(doc_ids, "doc_ids")
    if n_docs == 0 or (allow_bitset is not None and bs_words == 0) or (doc_ids is not None and doc_cnt == 0):
        del bs_arr, doc_arr
        return np.full((k,), -1, dtype=np.int32), np.full((k,), -1e30, dtype=np.float32)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        sb_u16 = sb.view(np.uint16)
        out_i = np.empty((k,), dtype=np.int32)
        out_s = np.empty((k,), dtype=np.float32)
        lib.fast_cpu_l5_r4_maxsim_topk_filtered(
            qr.ctypes.data,
            qc.ctypes.data,
            cd.ctypes.data,
            sb_u16.ctypes.data,
            offs.ctypes.data,
            int(q_toks),
            int(n_docs),
            int(dim),
            1 if symmetric else 0,
            int(cm_int),
            int(k),
            int(agg_int),
            int(max_threads),
            bs_ptr,
            int(bs_words),
            doc_ptr,
            int(doc_cnt),
            out_i.ctypes.data,
            out_s.ctypes.data,
        )
        del bs_arr, doc_arr
        return out_i, out_s

    del bs_arr, doc_arr
    scores = l5_r4_score_maxsim_fastscan(
        qr, qc, cd, sb, offs,
        symmetric=symmetric, compand_mode=compand_mode, agg=agg,
        allow_bitset=allow_bitset, doc_ids=doc_ids,
        use_neon=False, cpu_backend="numpy", max_threads=max_threads,
    )
    cand_ids = _resolve_maxsim_active_docs_np(n_docs, allow_bitset, doc_ids)
    out_i = np.full((k,), -1, dtype=np.int32)
    out_s = np.full((k,), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return out_i, out_s
    cand_sc = scores[cand_ids]
    valid = ~np.isnan(cand_sc)
    if not np.any(valid):
        return out_i, out_s
    c_ids = cand_ids[valid]
    c_sc = cand_sc[valid]
    eff_k = min(int(k), int(c_ids.size))
    order = np.lexsort((c_ids, -c_sc))[:eff_k]
    out_i[:eff_k] = c_ids[order]
    out_s[:eff_k] = c_sc[order]
    return out_i, out_s


l5_r4_maxsim_topk_filtered = l5_r4_maxsim_search_topk_fastscan


_NF4_LUT_I8_NP = (-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127)


def _hamming_u8_numpy(q_bits: "np.ndarray", d_bits: "np.ndarray") -> "np.ndarray":
    import numpy as np

    bitwise_count = getattr(np, "bitwise_count", None)
    if bitwise_count is not None:
        return np.sum(bitwise_count(np.bitwise_xor(q_bits[:, None, :], d_bits[None, :, :])), axis=-1, dtype=np.int32)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return np.sum(pop_lut[np.bitwise_xor(q_bits[:, None, :], d_bits[None, :, :])], axis=-1, dtype=np.int32)


def _unpack_nf4_to_i8_numpy(d_nf4: "np.ndarray", dim: int) -> "np.ndarray":
    import numpy as np

    n_docs = int(d_nf4.shape[0])
    lut = np.array(_NF4_LUT_I8_NP, dtype=np.int8)
    out = np.empty((n_docs, dim), dtype=np.int8)
    lo = lut[d_nf4 & np.uint8(0x0F)]
    hi = lut[d_nf4 >> np.uint8(4)]
    out[:, 0::2] = lo[:, : (dim + 1) // 2]
    if dim > 1:
        out[:, 1::2] = hi[:, : dim // 2]
    return out


def search_int8_topk(
    q_i8: "np.ndarray",
    q_sc_f16: "np.ndarray",
    d_i8: "np.ndarray",
    d_sc_f16: "np.ndarray",
    *,
    k: int = 10,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Top-K INT8 quantized cosine/dot search with optional C-level `allow_bitset` filtering."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    qi = np.ascontiguousarray(q_i8, dtype=np.int8)
    was_1d = qi.ndim == 1
    if was_1d:
        qi = qi[None, :]
    qsc = np.ascontiguousarray(np.atleast_1d(q_sc_f16), dtype=np.float16)
    di = np.ascontiguousarray(d_i8, dtype=np.int8)
    dsc = np.ascontiguousarray(d_sc_f16, dtype=np.float16)
    q_n, dim = int(qi.shape[0]), int(qi.shape[1])
    n_docs = int(di.shape[0])
    if di.ndim != 2 or int(di.shape[1]) != dim:
        raise ValueError(f"d_i8 must have shape [N, {dim}], got {di.shape}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qsc_u16 = qsc.view(np.uint16)
        dsc_u16 = dsc.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_int8_topk(
                qi.ctypes.data, qsc_u16.ctypes.data, di.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(dim), int(k), int(max_threads),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        else:
            lib.fast_cpu_int8_topk_filtered(
                qi.ctypes.data, qsc_u16.ctypes.data, di.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(dim), int(k), int(max_threads),
                bs_ptr, int(bs_words),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    dots = qi.astype(np.int32) @ di[cand_ids].astype(np.int32).T
    scores = dots.astype(np.float32) * (qsc.astype(np.float32)[:, None] * dsc[cand_ids].astype(np.float32)[None, :])
    eff_k = min(int(k), int(cand_ids.size))
    for q_idx in range(q_n):
        order = np.lexsort((cand_ids, -scores[q_idx]))[:eff_k]
        out_i[q_idx, :eff_k] = cand_ids[order]
        out_s[q_idx, :eff_k] = scores[q_idx, order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def search_binary_int8_topk(
    q_bits: "np.ndarray",
    q_i8: "np.ndarray",
    q_sc_f16: "np.ndarray",
    d_bits: "np.ndarray",
    d_i8: "np.ndarray",
    d_sc_f16: "np.ndarray",
    *,
    top_r: int = 64,
    k: int = 10,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Binary Hamming top-R shortlist + INT8 rerank Top-K with optional C-level `allow_bitset` filtering."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    qb = np.ascontiguousarray(q_bits, dtype=np.uint8)
    was_1d = qb.ndim == 1
    if was_1d:
        qb = qb[None, :]
    qi = np.ascontiguousarray(q_i8, dtype=np.int8)
    if qi.ndim == 1:
        qi = qi[None, :]
    qsc = np.ascontiguousarray(np.atleast_1d(q_sc_f16), dtype=np.float16)
    db = np.ascontiguousarray(d_bits, dtype=np.uint8)
    di = np.ascontiguousarray(d_i8, dtype=np.int8)
    dsc = np.ascontiguousarray(d_sc_f16, dtype=np.float16)
    q_n, n_bytes = int(qb.shape[0]), int(qb.shape[1])
    n_docs, dim = int(di.shape[0]), int(di.shape[1])

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qsc_u16 = qsc.view(np.uint16)
        dsc_u16 = dsc.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_binary_topr_rerank_int8(
                qb.ctypes.data, qi.ctypes.data, qsc_u16.ctypes.data,
                db.ctypes.data, di.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(n_bytes), int(dim), int(top_r), int(k), int(max_threads),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        else:
            lib.fast_cpu_binary_topr_rerank_int8_filtered(
                qb.ctypes.data, qi.ctypes.data, qsc_u16.ctypes.data,
                db.ctypes.data, di.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(n_bytes), int(dim), int(top_r), int(k), int(max_threads),
                bs_ptr, int(bs_words),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    eff_r = min(max(int(k), int(top_r)), int(cand_ids.size))
    eff_k = min(int(k), eff_r)
    dists = _hamming_u8_numpy(qb, db[cand_ids])
    q_f32 = qsc.astype(np.float32)
    d_f32 = dsc.astype(np.float32)
    for q_idx in range(q_n):
        short_ord = np.lexsort((cand_ids, dists[q_idx]))[:eff_r]
        short_ids = cand_ids[short_ord]
        dots = di[short_ids].astype(np.int32) @ qi[q_idx].astype(np.int32)
        sc = dots.astype(np.float32) * (q_f32[q_idx] * d_f32[short_ids])
        order = np.lexsort((short_ids, -sc))[:eff_k]
        out_i[q_idx, :eff_k] = short_ids[order]
        out_s[q_idx, :eff_k] = sc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def search_nf4_vqtbl_topk(
    q_i8: "np.ndarray",
    q_sc_f16: "np.ndarray",
    d_nf4: "np.ndarray",
    d_sc_f16: "np.ndarray",
    dim: int,
    *,
    k: int = 10,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Top-K NF4 lookup-table (NEON vqtbl / AVX-512 / AVX2 / SSE4.2) search with optional `allow_bitset`."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    qi = np.ascontiguousarray(q_i8, dtype=np.int8)
    was_1d = qi.ndim == 1
    if was_1d:
        qi = qi[None, :]
    qsc = np.ascontiguousarray(np.atleast_1d(q_sc_f16), dtype=np.float16)
    dn = np.ascontiguousarray(d_nf4, dtype=np.uint8)
    dsc = np.ascontiguousarray(d_sc_f16, dtype=np.float16)
    q_n = int(qi.shape[0])
    n_docs = int(dn.shape[0])
    if int(qi.shape[1]) != int(dim):
        raise ValueError(f"q_i8 dim={qi.shape[1]} != dim={dim}")

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qsc_u16 = qsc.view(np.uint16)
        dsc_u16 = dsc.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_nf4_topk(
                qi.ctypes.data, qsc_u16.ctypes.data, dn.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(dim), int(k), int(max_threads),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        else:
            lib.fast_cpu_nf4_topk_filtered(
                qi.ctypes.data, qsc_u16.ctypes.data, dn.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(dim), int(k), int(max_threads),
                bs_ptr, int(bs_words),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    d_unpacked = _unpack_nf4_to_i8_numpy(dn[cand_ids], int(dim))
    dots = qi.astype(np.int32) @ d_unpacked.astype(np.int32).T
    scores = dots.astype(np.float32) * (qsc.astype(np.float32)[:, None] * dsc[cand_ids].astype(np.float32)[None, :])
    eff_k = min(int(k), int(cand_ids.size))
    for q_idx in range(q_n):
        order = np.lexsort((cand_ids, -scores[q_idx]))[:eff_k]
        out_i[q_idx, :eff_k] = cand_ids[order]
        out_s[q_idx, :eff_k] = scores[q_idx, order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def search_binary_nf4_topk(
    q_bits: "np.ndarray",
    q_i8: "np.ndarray",
    q_sc_f16: "np.ndarray",
    d_bits: "np.ndarray",
    d_nf4: "np.ndarray",
    d_sc_f16: "np.ndarray",
    dim: int,
    *,
    top_r: int = 64,
    k: int = 10,
    allow_bitset: "np.ndarray | None" = None,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Binary Hamming top-R shortlist + NF4 rerank Top-K with optional C-level `allow_bitset` filtering."""
    import numpy as np

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    qb = np.ascontiguousarray(q_bits, dtype=np.uint8)
    was_1d = qb.ndim == 1
    if was_1d:
        qb = qb[None, :]
    qi = np.ascontiguousarray(q_i8, dtype=np.int8)
    if qi.ndim == 1:
        qi = qi[None, :]
    qsc = np.ascontiguousarray(np.atleast_1d(q_sc_f16), dtype=np.float16)
    db = np.ascontiguousarray(d_bits, dtype=np.uint8)
    dn = np.ascontiguousarray(d_nf4, dtype=np.uint8)
    dsc = np.ascontiguousarray(d_sc_f16, dtype=np.float16)
    q_n, n_bytes_bin = int(qb.shape[0]), int(qb.shape[1])
    n_docs = int(dn.shape[0])

    bs_arr, bs_ptr, bs_words = _prepare_allow_bitset(allow_bitset, n_docs)
    if q_n == 0 or n_docs == 0 or (allow_bitset is not None and bs_words == 0):
        ei = np.full((q_n, k), -1, dtype=np.int32)
        es = np.full((q_n, k), -1e30, dtype=np.float32)
        return (ei[0], es[0]) if was_1d else (ei, es)

    _, lib = get_cpu_retrieval_lib(cpu_backend=cpu_backend, use_neon=use_neon)
    if lib is not None:
        qsc_u16 = qsc.view(np.uint16)
        dsc_u16 = dsc.view(np.uint16)
        out_i = np.empty((q_n, k), dtype=np.int32)
        out_s = np.empty((q_n, k), dtype=np.float32)
        if allow_bitset is None:
            lib.fast_cpu_binary_topr_rerank_nf4(
                qb.ctypes.data, qi.ctypes.data, qsc_u16.ctypes.data,
                db.ctypes.data, dn.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(n_bytes_bin), int(dim), int(top_r), int(k), int(max_threads),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        else:
            lib.fast_cpu_binary_topr_rerank_nf4_filtered(
                qb.ctypes.data, qi.ctypes.data, qsc_u16.ctypes.data,
                db.ctypes.data, dn.ctypes.data, dsc_u16.ctypes.data,
                int(q_n), int(n_docs), int(n_bytes_bin), int(dim), int(top_r), int(k), int(max_threads),
                bs_ptr, int(bs_words),
                out_i.ctypes.data, out_s.ctypes.data,
            )
        del bs_arr
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)

    allowed_mask = _unpack_allow_bitset_mask(allow_bitset, n_docs)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allowed_mask is None
        else np.flatnonzero(allowed_mask).astype(np.int32)
    )
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    eff_r = min(max(int(k), int(top_r)), int(cand_ids.size))
    eff_k = min(int(k), eff_r)
    dists = _hamming_u8_numpy(qb, db[cand_ids])
    q_f32 = qsc.astype(np.float32)
    d_f32 = dsc.astype(np.float32)
    for q_idx in range(q_n):
        short_ord = np.lexsort((cand_ids, dists[q_idx]))[:eff_r]
        short_ids = cand_ids[short_ord]
        sub_i8 = _unpack_nf4_to_i8_numpy(dn[short_ids], int(dim))
        dots = sub_i8.astype(np.int32) @ qi[q_idx].astype(np.int32)
        sc = dots.astype(np.float32) * (q_f32[q_idx] * d_f32[short_ids])
        order = np.lexsort((short_ids, -sc))[:eff_k]
        out_i[q_idx, :eff_k] = short_ids[order]
        out_s[q_idx, :eff_k] = sc[order]
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


__all__ = [
    "CpuBackendMode",
    "LOOMKV_DEFAULT_CHUNK_ELEMS",
    "LOOMKV_DEFAULT_HIST_STRIDE",
    "LOOMKV_MODE_EXP8",
    "LOOMKV_MODE_HIBYTE",
    "NF4_DEFAULT_RHT_SEED",
    "VALID_CPU_BACKEND_MODES",
    "X86_MULTI_ISA_TIERS",
    "build_multi_isa_x86_shared_lib",
    "cpu_compile_flags",
    "detect_cgroup_cpu_limit",
    "detect_cpu_isa",
    "e8_2b_maxsim_scores_filtered",
    "e8_2b_maxsim_search_topk_fastscan",
    "e8_2b_maxsim_topk_filtered",
    "e8_2b_score_dense_fastscan",
    "e8_2b_score_maxsim_fastscan",
    "e8_2b_topk_dense_fastscan",
    "get_cpu_bm25_lib",
    "get_cpu_loomkv_lib",
    "get_cpu_retrieval_lib",
    "gw1b_1bq_maxsim_scores_filtered",
    "gw1b_1bq_maxsim_search_topk_fast",
    "gw1b_1bq_maxsim_topk_filtered",
    "gw1b_1bq_score_dense",
    "gw1b_1bq_score_dense_fast",
    "gw1b_1bq_score_maxsim_fast",
    "gw1b_1bq_topk_dense",
    "gw1b_1bq_topk_dense_fast",
    "gw1b_4bq_score_dense_fast",
    "gw1b_4bq_topk_dense_fast",
    "l5_r4_maxsim_scores_filtered",
    "l5_r4_maxsim_search_topk_fastscan",
    "l5_r4_maxsim_topk_filtered",
    "l5_r4_score_dense_fastscan",
    "l5_r4_score_maxsim_fastscan",
    "l5_r4_topk_dense_fastscan",
    "loomkv_available",
    "loomkv_bf16_decode_u16",
    "loomkv_bf16_encode_u16",
    "pack_allow_bitset",
    "pack_pq4d_c16_fastscan_blocks",
    "parse_linux_x86_cpuinfo",
    "pq4d_c16_maxsim_search_topk_fastscan",
    "pq4d_c16_score_dense_fastscan",
    "pq4d_c16_score_maxsim_fastscan",
    "pq4d_c16_search_topk_fastscan",
    "pq4d_c16_topk_dense_fastscan",
    "resolve_cpu_backend",
    "rht_transform_cpu",
    "search_binary_int8_topk",
    "search_binary_nf4_topk",
    "search_int8_topk",
    "search_nf4_vqtbl_topk",
]
