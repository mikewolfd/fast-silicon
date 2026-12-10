"""Zero-sudo Apple Silicon AGXAccelerator + libIOReport hardware telemetry & DVFS pre-warm.

Clean-room implementation combining:
  - ``libIOReport.dylib`` (loaded via ``ctypes`` from the macOS dyld shared cache; zero sudo,
    zero ``powermetrics``) delta sampling filtered strictly to AGX GPU channels (~11 channels,
    sub-millisecond steady-state overhead):
      * ``GPU Performance States`` (``GPUPH``) joined with ``sgx`` ``perf-states``
        (``[freq_Hz u32, V_mV u32]``) for true tick-weighted active average MHz.
      * ``CLTM-induced GPU Performance States`` (``GPU_CLTM``) clamped fraction.
      * ``GPU Throttler Counters`` (``HWPI``, ``DPE``, ``IVDM``, ``Misc``, ``Total``,
        ``IVDM: Max Throttle Percent``, ``IVDM: Min Active Throttle Percent``).
      * ``Spill Buffer Usage Histogram`` (total spill events delta + max spill KiB).
      * ``Energy Model / GPU Energy`` (AGX nJ) + ``ApplePMGR`` total-SoC package energy
        channels (``CPU Energy``, ``GPU``, ``GPU SRAM``, ``ANE``, ``DRAM``) for both
        ``gpu_j_per_tok`` and ``soc_j_per_tok`` (defeating the GPU-only J/tok inversion trap).
  - ``AGXAccelerator.PerformanceStatistics`` via zero-subprocess IOKit ``CFProperty`` lookup
    (with ``ioreg`` subprocess fallback): ``Device Utilization %``, ``Renderer Utilization %``,
    ``Tiler Utilization %``, ``Alloc system memory``, ``In use system memory``,
    ``recoveryCount``, and ``lastRecoveryTime``.
  - ``sgx`` ``perf-states`` and ``IODeviceTree`` ``gfx1-asc`` (dual-die Ultra detection).
  - ``pmset -g`` parser (``powermode``, ``lowpowermode``).
  - ``AgxTelemetryWindow`` start/stop & context-manager sampler (<= 5 ms overhead).
  - ``gpu_dvfs_prewarm`` sustained MLX GPU warmup to escape idle P3/OFF DVFS collapse.

Degrades gracefully to ``None`` on non-macOS hosts or whenever libraries/symbols are absent.
"""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
import platform
import plistlib
import re
import struct
import subprocess
import threading
import time
from typing import Any

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_K_CF_NUMBER_SINT64_TYPE = 4

_IOREP_FORMAT_SIMPLE = 1
_IOREP_FORMAT_STATE = 2
_IOREP_FORMAT_HISTOGRAM = 3

_WANT_GPU_SUBGROUPS: frozenset[str] = frozenset(
    {
        "GPU Performance States",
        "CLTM-induced GPU Performance States",
        "GPU Throttler Counters",
        "Spill Buffer Usage Histogram",
    }
)

_WANT_SOC_ENERGY_CHANNELS: frozenset[str] = frozenset(
    {
        "CPU Energy",
        "GPU",
        "GPU SRAM",
        "ANE",
        "ANE Energy",
        "DRAM",
        "DRAM Energy",
    }
)

_DEFAULT_SOC_SAMPLE_REUSE_S: float = 0.015

_PERF_STAT_KEYS: tuple[tuple[str, str], ...] = (
    ("Device Utilization %", "device_utilization_pct"),
    ("Renderer Utilization %", "renderer_utilization_pct"),
    ("Tiler Utilization %", "tiler_utilization_pct"),
    ("Alloc system memory", "alloc_system_memory_bytes"),
    ("In use system memory", "in_use_system_memory_bytes"),
    ("recoveryCount", "recovery_count"),
    ("lastRecoveryTime", "last_recovery_time"),
)

_POWERMODE_NAMES: dict[int, str] = {
    0: "automatic",
    1: "low_power",
    2: "high_power",
}

_ENERGY_UNIT_TO_JOULES: dict[str, float] = {
    "nj": 1e-9,
    "uj": 1e-6,
    "µj": 1e-6,
    "μj": 1e-6,
    "mj": 1e-3,
    "j": 1.0,
}

_PSTATE_RE = re.compile(r"^P(\d+)$", re.IGNORECASE)
_PMSET_POWERMODE_RE = re.compile(r"^\s*powermode\s+(-?\d+)\b", re.IGNORECASE | re.MULTILINE)
_PMSET_LOWPOWER_RE = re.compile(r"^\s*lowpowermode\s+(-?\d+)\b", re.IGNORECASE | re.MULTILINE)

_STATE_LOCK = threading.Lock()
_HANDLE_INIT_ATTEMPTED: bool = False
_NATIVE_HANDLE: _NativeAgxHandle | None = None
_SGX_CACHE_ATTEMPTED: bool = False
_SGX_CACHE: dict[str, Any] | None = None
_DUAL_GFX_CACHE_ATTEMPTED: bool = False
_DUAL_GFX_CACHE: bool | None = None


def _reset_caches() -> None:
    """Reset process-wide native/metadata caches (intended for unit tests)."""
    global _HANDLE_INIT_ATTEMPTED, _NATIVE_HANDLE
    global _SGX_CACHE_ATTEMPTED, _SGX_CACHE
    global _DUAL_GFX_CACHE_ATTEMPTED, _DUAL_GFX_CACHE
    with _STATE_LOCK:
        _HANDLE_INIT_ATTEMPTED = False
        _NATIVE_HANDLE = None
        _SGX_CACHE_ATTEMPTED = False
        _SGX_CACHE = None
        _DUAL_GFX_CACHE_ATTEMPTED = False
        _DUAL_GFX_CACHE = None


def _is_darwin() -> bool:
    return platform.system() == "Darwin"


# ---------------------------------------------------------------------------
# Pure parsers (100% testable off-macOS and with mocked payloads)
# ---------------------------------------------------------------------------


def parse_sgx_perf_states(
    raw_bytes: bytes | bytearray,
    *,
    perf_state_count: int | None = None,
    table_count: int | None = None,
) -> dict[str, Any] | None:
    """Parse ``sgx`` ``perf-states`` binary blob (packed ``<II`` ``[freq_Hz, V_mV]`` pairs)."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) < 8:
        return None
    n_pairs = len(raw_bytes) // 8
    if n_pairs <= 0:
        return None
    pairs = [struct.unpack_from("<II", raw_bytes, i * 8) for i in range(n_pairs)]

    eff_tables = 1
    if isinstance(table_count, int) and table_count > 1:
        eff_tables = table_count

    if isinstance(perf_state_count, int) and 0 < perf_state_count <= n_pairs:
        first_table = pairs[:perf_state_count]
    elif eff_tables > 1 and (n_pairs % eff_tables) == 0:
        first_table = pairs[: n_pairs // eff_tables]
    else:
        first_table = pairs

    if not first_table:
        return None

    starts_with_off = first_table[0][0] == 0
    pstates: list[dict[str, Any]] = []
    freq_mhz_by_state: dict[str, float] = {}
    for idx, (freq_hz, volt_mv) in enumerate(first_table):
        mhz = round(float(freq_hz) / 1e6, 2)
        if starts_with_off:
            name = "OFF" if idx == 0 else f"P{idx}"
        else:
            name = f"P{idx + 1}"
        pstates.append(
            {
                "index": idx,
                "name": name,
                "freq_hz": int(freq_hz),
                "freq_mhz": mhz,
                "voltage_mv": int(volt_mv),
            }
        )
        freq_mhz_by_state[name] = mhz
        if starts_with_off and idx == 0:
            freq_mhz_by_state["P0"] = 0.0
            freq_mhz_by_state["IDLE"] = 0.0

    active_freqs = [p["freq_mhz"] for p in pstates if p["freq_mhz"] > 0.0]
    peak_mhz = round(max(active_freqs), 2) if active_freqs else 0.0
    return {
        "pstates": pstates,
        "freq_mhz_by_state": freq_mhz_by_state,
        "pstate_count": len(pstates),
        "active_pstate_count": len(active_freqs),
        "peak_mhz": peak_mhz,
        "table_count": eff_tables,
    }


def parse_agx_performance_statistics(raw_stats: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize an ``AGXAccelerator.PerformanceStatistics`` mapping into snake_case metrics."""
    if not isinstance(raw_stats, Mapping) or not raw_stats:
        return None
    out: dict[str, Any] = {}
    found_any = False
    for raw_key, norm_key in _PERF_STAT_KEYS:
        val = raw_stats.get(raw_key)
        if val is None and norm_key in raw_stats:
            val = raw_stats.get(norm_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[norm_key] = int(val)
            found_any = True
        else:
            out[norm_key] = None
    return out if found_any else None


def parse_pmset_power_mode(text: str | None) -> dict[str, Any] | None:
    """Parse ``pmset -g`` output for ``powermode`` and ``lowpowermode``."""
    if not text or not isinstance(text, str):
        return None
    pm_match = _PMSET_POWERMODE_RE.search(text)
    lp_match = _PMSET_LOWPOWER_RE.search(text)
    powermode = int(pm_match.group(1)) if pm_match else None
    lowpowermode = int(lp_match.group(1)) if lp_match else None
    if powermode is None and lowpowermode is None:
        return None
    return {
        "powermode": powermode,
        "lowpowermode": lowpowermode,
        "powermode_name": _POWERMODE_NAMES.get(powermode) if powermode is not None else None,
    }


def compute_gpuph_metrics(
    gpuph_ticks: Mapping[str, int] | None,
    sgx_info: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compute tick-weighted active average MHz, active fraction, and % of peak from ``GPUPH``."""
    peak_mhz = float(sgx_info["peak_mhz"]) if (sgx_info and sgx_info.get("peak_mhz")) else None
    if not gpuph_ticks:
        return {
            "active_mhz": None,
            "peak_mhz": peak_mhz,
            "active_mhz_pct_of_peak": None,
            "active_frac": None,
        }

    total_ticks = 0
    active_ticks = 0
    weighted_mhz_ticks = 0.0
    matched_active_ticks = 0

    freq_map: Mapping[str, float] = (
        sgx_info.get("freq_mhz_by_state", {}) if isinstance(sgx_info, Mapping) else {}
    )
    pstates: list[Mapping[str, Any]] = (
        list(sgx_info.get("pstates", [])) if isinstance(sgx_info, Mapping) else []
    )

    for raw_name, raw_ticks in gpuph_ticks.items():
        ticks = int(raw_ticks)
        if ticks <= 0:
            continue
        name = str(raw_name).strip().upper()
        total_ticks += ticks
        if name in ("OFF", "IDLE", "P0", ""):
            continue
        active_ticks += ticks

        mhz = freq_map.get(name)
        if mhz is None and pstates:
            m = _PSTATE_RE.match(name)
            if m:
                pidx = int(m.group(1))
                starts_off = bool(pstates[0].get("freq_hz", 0) == 0)
                t_idx = pidx if starts_off else (pidx - 1)
                if 0 <= t_idx < len(pstates):
                    mhz = float(pstates[t_idx]["freq_mhz"])
        if mhz is not None and mhz > 0.0:
            weighted_mhz_ticks += float(mhz) * float(ticks)
            matched_active_ticks += ticks

    active_frac = round(active_ticks / total_ticks, 4) if total_ticks > 0 else 0.0
    active_mhz: float | None = (
        round(weighted_mhz_ticks / float(matched_active_ticks), 2)
        if matched_active_ticks > 0
        else None
    )

    pct_peak: float | None = None
    if active_mhz is not None and peak_mhz is not None and peak_mhz > 0.0:
        pct_peak = round((active_mhz / peak_mhz) * 100.0, 2)

    return {
        "active_mhz": active_mhz,
        "peak_mhz": peak_mhz,
        "active_mhz_pct_of_peak": pct_peak,
        "active_frac": active_frac,
    }


def compute_cltm_metrics(cltm_ticks: Mapping[str, int] | None) -> dict[str, Any]:
    """Compute ``GPU_CLTM`` clamped residency fraction (P1..P15 vs NO_CLTM, excluding OFF)."""
    if not cltm_ticks:
        return {"cltm_clamped_frac": None, "cltm_clamped": None}

    clamped_ticks = 0
    non_off_ticks = 0
    for raw_name, raw_ticks in cltm_ticks.items():
        ticks = int(raw_ticks)
        if ticks <= 0:
            continue
        name = str(raw_name).strip().upper()
        if name in ("OFF", "IDLE", ""):
            continue
        non_off_ticks += ticks
        if name != "NO_CLTM":
            clamped_ticks += ticks

    if non_off_ticks <= 0:
        return {"cltm_clamped_frac": 0.0, "cltm_clamped": False}
    frac = round(clamped_ticks / float(non_off_ticks), 4)
    return {"cltm_clamped_frac": frac, "cltm_clamped": bool(clamped_ticks > 0)}


def scale_energy_to_joules(raw_value: int | float | None, unit_label: str | None) -> float | None:
    """Convert an ``IOReport`` Energy Model channel value + unit label into Joules."""
    if raw_value is None or unit_label is None:
        return None
    scale = _ENERGY_UNIT_TO_JOULES.get(str(unit_label).strip().lower())
    if scale is None:
        return None
    val = float(raw_value)
    if val < 0.0:
        return 0.0
    return val * scale


def compute_soc_energy_metrics(
    *,
    gpu_energy_j: float | None = None,
    gpu_pmgr_energy_j: float | None = None,
    gpu_sram_energy_j: float | None = None,
    cpu_energy_j: float | None = None,
    ane_energy_j: float | None = None,
    dram_energy_j: float | None = None,
    elapsed_s: float = 0.0,
    tokens: int | None = None,
) -> dict[str, Any]:
    """Compute GPU + total-SoC package energy (J), average power (W), and J/tok without double-counting GPU.

    Total-SoC package energy (``soc_energy_j``) sums ``GPU + CPU + ANE + DRAM`` (+ ``GPU SRAM`` when
    present). To avoid both GPU double-counting and mJ-vs-nJ rounding inversion, the GPU contribution
    to SoC energy uses ``max(gpu_agx, gpu_pmgr) + gpu_sram``. If no non-GPU package rails
    (``cpu`` / ``ane`` / ``dram``) are available, ``soc_*`` fields degrade cleanly to ``None`` so
    GPU-only energy is never misreported as total-SoC package energy.
    """
    def _clean(val: float | None) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        f = float(val)
        return max(0.0, f) if (f == f and abs(f) != float("inf")) else None

    g_agx = _clean(gpu_energy_j)
    g_pmgr = _clean(gpu_pmgr_energy_j)
    g_sram = _clean(gpu_sram_energy_j)
    c_j = _clean(cpu_energy_j)
    a_j = _clean(ane_energy_j)
    d_j = _clean(dram_energy_j)

    eff_gpu_j = g_agx if g_agx is not None else g_pmgr
    has_non_gpu_soc = any(x is not None for x in (c_j, a_j, d_j))

    soc_j: float | None = None
    components: list[str] = []
    if has_non_gpu_soc:
        total = 0.0
        if c_j is not None:
            total += c_j
            components.append("cpu")
        if g_agx is not None or g_pmgr is not None:
            total += max(g_agx or 0.0, g_pmgr or 0.0)
            components.append("gpu")
        if g_sram is not None:
            total += g_sram
            components.append("gpu_sram")
        if a_j is not None:
            total += a_j
            components.append("ane")
        if d_j is not None:
            total += d_j
            components.append("dram")
        soc_j = total
        components.sort()

    eff_elapsed = float(elapsed_s) if elapsed_s is not None else 0.0
    eff_toks = int(tokens) if (isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0) else None

    gpu_power_w = round(eff_gpu_j / eff_elapsed, 3) if (eff_gpu_j is not None and eff_elapsed > 1e-6) else None
    soc_power_w = round(soc_j / eff_elapsed, 3) if (soc_j is not None and eff_elapsed > 1e-6) else None
    gpu_j_per_tok = round(eff_gpu_j / float(eff_toks), 6) if (eff_gpu_j is not None and eff_toks is not None) else None
    soc_j_per_tok = round(soc_j / float(eff_toks), 6) if (soc_j is not None and eff_toks is not None) else None

    return {
        "gpu_energy_j": round(eff_gpu_j, 6) if eff_gpu_j is not None else None,
        "gpu_power_w": gpu_power_w,
        "gpu_j_per_tok": gpu_j_per_tok,
        "gpu_sram_energy_j": round(g_sram, 6) if g_sram is not None else None,
        "cpu_energy_j": round(c_j, 6) if c_j is not None else None,
        "ane_energy_j": round(a_j, 6) if a_j is not None else None,
        "dram_energy_j": round(d_j, 6) if d_j is not None else None,
        "soc_energy_j": round(soc_j, 6) if soc_j is not None else None,
        "soc_power_w": soc_power_w,
        "soc_j_per_tok": soc_j_per_tok,
        "soc_energy_components": components,
    }


# ---------------------------------------------------------------------------
# Native macOS CoreFoundation / IOKit / libIOReport ctypes handle
# ---------------------------------------------------------------------------


class _NativeAgxHandle:
    """Cached zero-sudo CoreFoundation + IOKit + filtered libIOReport handle."""

    def __init__(self) -> None:
        self.cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self.iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        self.ior: Any | None = None
        self.agx_service: int = 0
        self.pmgr_service: int = 0
        self.sub: int | None = None
        self.sub_chans: int | None = None
        self.soc_sub: int | None = None
        self.soc_sub_chans: int | None = None
        self._last_soc_sample: int | None = None
        self._last_soc_ts: float = 0.0
        self._k_ior_channels: int = 0
        self._k_perf_stats: int = 0
        self._perf_cf_keys: list[tuple[int, str]] = []
        self._cf_number_type_id: int = 0
        self._cf_data_type_id: int = 0

        self._bind_cf()
        self._bind_iokit()
        self._cf_number_type_id = int(self.cf.CFNumberGetTypeID())
        self._cf_data_type_id = int(self.cf.CFDataGetTypeID())
        self._k_ior_channels = self.cfstr("IOReportChannels")
        self._k_perf_stats = self.cfstr("PerformanceStatistics")
        self._perf_cf_keys = [(self.cfstr(raw_k), norm_k) for raw_k, norm_k in _PERF_STAT_KEYS]

        matching = self.iokit.IOServiceMatching(b"AGXAccelerator")
        if matching:
            self.agx_service = int(self.iokit.IOServiceGetMatchingService(0, matching))
        pmgr_match = self.iokit.IOServiceMatching(b"ApplePMGR")
        if pmgr_match:
            self.pmgr_service = int(self.iokit.IOServiceGetMatchingService(0, pmgr_match))

        self._init_ioreport()

    def _bind_cf(self) -> None:
        cf = self.cf
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFRetain.argtypes = [ctypes.c_void_p]
        cf.CFRetain.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None
        cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
        cf.CFGetTypeID.restype = ctypes.c_ulong
        cf.CFNumberGetTypeID.argtypes = []
        cf.CFNumberGetTypeID.restype = ctypes.c_ulong
        cf.CFDataGetTypeID.argtypes = []
        cf.CFDataGetTypeID.restype = ctypes.c_ulong
        cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFDataGetLength.argtypes = [ctypes.c_void_p]
        cf.CFDataGetLength.restype = ctypes.c_long
        cf.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
        cf.CFDataGetBytePtr.restype = ctypes.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        cf.CFDictionarySetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionarySetValue.restype = None
        cf.CFDictionaryCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        cf.CFDictionaryCreateMutableCopy.restype = ctypes.c_void_p
        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        cf.CFArrayCreateMutable.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        cf.CFArrayCreateMutable.restype = ctypes.c_void_p
        cf.CFArrayAppendValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFArrayAppendValue.restype = None

    def _bind_iokit(self) -> None:
        io = self.iokit
        io.IOServiceMatching.argtypes = [ctypes.c_char_p]
        io.IOServiceMatching.restype = ctypes.c_void_p
        io.IOServiceNameMatching.argtypes = [ctypes.c_char_p]
        io.IOServiceNameMatching.restype = ctypes.c_void_p
        io.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        io.IOServiceGetMatchingService.restype = ctypes.c_uint32
        io.IORegistryEntryFromPath.argtypes = [ctypes.c_uint32, ctypes.c_char_p]
        io.IORegistryEntryFromPath.restype = ctypes.c_uint32
        io.IORegistryEntryCreateCFProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        io.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
        io.IOObjectRelease.argtypes = [ctypes.c_uint32]
        io.IOObjectRelease.restype = ctypes.c_int

    def _init_ioreport(self) -> None:
        try:
            ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
            ior.IOReportCopyChannelsInGroup.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
            ior.IOReportMergeChannels.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            ior.IOReportMergeChannels.restype = None
            ior.IOReportCreateSubscription.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSubscription.restype = ctypes.c_void_p
            ior.IOReportCreateSamples.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            ior.IOReportCreateSamples.restype = ctypes.c_void_p
            ior.IOReportCreateSamplesDelta.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
            ior.IOReportChannelGetGroup.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetGroup.restype = ctypes.c_void_p
            ior.IOReportChannelGetSubGroup.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetSubGroup.restype = ctypes.c_void_p
            ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p
            ior.IOReportChannelGetFormat.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetFormat.restype = ctypes.c_uint8
            ior.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p
            ior.IOReportSimpleGetIntegerValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64
            ior.IOReportStateGetCount.argtypes = [ctypes.c_void_p]
            ior.IOReportStateGetCount.restype = ctypes.c_int32
            ior.IOReportStateGetNameForIndex.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportStateGetNameForIndex.restype = ctypes.c_void_p
            ior.IOReportStateGetResidency.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportStateGetResidency.restype = ctypes.c_int64
            ior.IOReportHistogramGetBucketCount.argtypes = [ctypes.c_void_p]
            ior.IOReportHistogramGetBucketCount.restype = ctypes.c_int32
            ior.IOReportHistogramGetBucketHits.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportHistogramGetBucketHits.restype = ctypes.c_int64
            ior.IOReportHistogramGetBucketMaxValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportHistogramGetBucketMaxValue.restype = ctypes.c_int64
            ior.IOReportHistogramGetBucketBounds.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]
            ior.IOReportHistogramGetBucketBounds.restype = ctypes.c_int
            if hasattr(ior, "IOReportCopyChannelsForDriver"):
                ior.IOReportCopyChannelsForDriver.argtypes = [
                    ctypes.c_uint32,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                ]
                ior.IOReportCopyChannelsForDriver.restype = ctypes.c_void_p
            self.ior = ior
        except Exception:
            self.ior = None
            return

        try:
            self._build_filtered_subscription()
        except Exception:
            self.sub = None
            self.sub_chans = None
        try:
            self._build_soc_energy_subscription()
        except Exception:
            self.soc_sub = None
            self.soc_sub_chans = None

    def cfstr(self, s: str) -> int:
        return int(self.cf.CFStringCreateWithCString(None, s.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8))

    def py_str(self, ref: int | None) -> str:
        if not ref:
            return ""
        buf = ctypes.create_string_buffer(512)
        if self.cf.CFStringGetCString(ref, buf, 512, _K_CF_STRING_ENCODING_UTF8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def _build_filtered_subscription(self) -> None:
        if self.ior is None:
            return
        ior = self.ior
        cf = self.cf
        array_cbs = ctypes.c_void_p.in_dll(cf, "kCFTypeArrayCallBacks")
        kept = cf.CFArrayCreateMutable(None, 0, ctypes.byref(array_cbs))
        template_dict: int | None = None
        has_gpu_energy = False

        def _collect_from(ch_dict: int | None, *, energy_only: bool = False) -> None:
            nonlocal template_dict, has_gpu_energy
            if not ch_dict:
                return
            arr = cf.CFDictionaryGetValue(ch_dict, self._k_ior_channels)
            if not arr:
                return
            if template_dict is None:
                template_dict = ch_dict
            cnt = int(cf.CFArrayGetCount(arr))
            for i in range(cnt):
                c = cf.CFArrayGetValueAtIndex(arr, i)
                g = self.py_str(ior.IOReportChannelGetGroup(c))
                sg = self.py_str(ior.IOReportChannelGetSubGroup(c))
                nm = self.py_str(ior.IOReportChannelGetChannelName(c)).strip()
                if energy_only:
                    if g == "Energy Model" and nm == "GPU Energy":
                        cf.CFArrayAppendValue(kept, c)
                        has_gpu_energy = True
                else:
                    if g == "GPU Stats" and sg in _WANT_GPU_SUBGROUPS:
                        cf.CFArrayAppendValue(kept, c)
                    elif g == "Energy Model" and nm == "GPU Energy":
                        cf.CFArrayAppendValue(kept, c)
                        has_gpu_energy = True

        to_release: list[int] = []
        try:
            # Fast path: driver-scoped channels on AGXAccelerator (~2-8 ms vs ~900 ms global scan)
            if self.agx_service and hasattr(ior, "IOReportCopyChannelsForDriver"):
                drv_ch = ior.IOReportCopyChannelsForDriver(self.agx_service, 0, 0, 0, 0)
                if drv_ch:
                    to_release.append(int(drv_ch))
                    _collect_from(int(drv_ch), energy_only=False)

            # Fallback if GPU Stats channels are not attached directly to AGXAccelerator
            if int(cf.CFArrayGetCount(kept)) == 0:
                cg = self.cfstr("GPU Stats")
                try:
                    for sg in _WANT_GPU_SUBGROUPS:
                        csg = self.cfstr(sg)
                        ch = ior.IOReportCopyChannelsInGroup(cg, csg, 0, 0, 0)
                        cf.CFRelease(csg)
                        if ch:
                            to_release.append(int(ch))
                            _collect_from(int(ch), energy_only=False)
                finally:
                    cf.CFRelease(cg)

            # Cross-chip fallback: if GPU Energy is published by pmgr instead of AGXAccelerator
            if not has_gpu_energy:
                cg_e = self.cfstr("Energy Model")
                try:
                    ch_e = ior.IOReportCopyChannelsInGroup(cg_e, None, 0, 0, 0)
                    if ch_e:
                        to_release.append(int(ch_e))
                        _collect_from(int(ch_e), energy_only=True)
                finally:
                    cf.CFRelease(cg_e)

            if template_dict is None or int(cf.CFArrayGetCount(kept)) == 0:
                return

            fdict = cf.CFDictionaryCreateMutableCopy(None, 0, template_dict)
            if not fdict:
                return
            try:
                cf.CFDictionarySetValue(fdict, self._k_ior_channels, kept)
                sub_chans = ctypes.c_void_p()
                sub = ior.IOReportCreateSubscription(None, fdict, ctypes.byref(sub_chans), 0, None)
                if sub and sub_chans.value:
                    self.sub = int(sub)
                    self.sub_chans = int(sub_chans.value)
                elif sub_chans.value:
                    cf.CFRelease(sub_chans.value)
            finally:
                cf.CFRelease(fdict)
        finally:
            cf.CFRelease(kept)
            for ref in to_release:
                cf.CFRelease(ref)

    def _build_soc_energy_subscription(self) -> None:
        """Build a dedicated filtered ApplePMGR total-SoC Energy Model subscription (CPU+GPU+ANE+DRAM)."""
        if self.ior is None:
            return
        ior = self.ior
        cf = self.cf
        array_cbs = ctypes.c_void_p.in_dll(cf, "kCFTypeArrayCallBacks")
        kept = cf.CFArrayCreateMutable(None, 0, ctypes.byref(array_cbs))
        template_dict: int | None = None
        seen_names: set[str] = set()
        to_release: list[int] = []

        def _collect_soc(ch_dict: int | None) -> None:
            nonlocal template_dict
            if not ch_dict:
                return
            arr = cf.CFDictionaryGetValue(ch_dict, self._k_ior_channels)
            if not arr:
                return
            if template_dict is None:
                template_dict = ch_dict
            cnt = int(cf.CFArrayGetCount(arr))
            for i in range(cnt):
                c = cf.CFArrayGetValueAtIndex(arr, i)
                g = self.py_str(ior.IOReportChannelGetGroup(c))
                if g != "Energy Model":
                    continue
                nm = self.py_str(ior.IOReportChannelGetChannelName(c)).strip()
                if nm in _WANT_SOC_ENERGY_CHANNELS and nm not in seen_names:
                    cf.CFArrayAppendValue(kept, c)
                    seen_names.add(nm)

        try:
            # Fast driver-scoped path on ApplePMGR (~6 ms init vs ~85 ms global Energy Model scan)
            if self.pmgr_service and hasattr(ior, "IOReportCopyChannelsForDriver"):
                pch = ior.IOReportCopyChannelsForDriver(self.pmgr_service, 0, 0, 0, 0)
                if pch:
                    to_release.append(int(pch))
                    _collect_soc(int(pch))

            # Cross-chip fallback if ApplePMGR didn't expose Energy Model directly
            if int(cf.CFArrayGetCount(kept)) == 0:
                cg_e = self.cfstr("Energy Model")
                try:
                    ch_e = ior.IOReportCopyChannelsInGroup(cg_e, None, 0, 0, 0)
                    if ch_e:
                        to_release.append(int(ch_e))
                        _collect_soc(int(ch_e))
                finally:
                    cf.CFRelease(cg_e)

            if template_dict is None or int(cf.CFArrayGetCount(kept)) == 0:
                return

            fdict = cf.CFDictionaryCreateMutableCopy(None, 0, template_dict)
            if not fdict:
                return
            try:
                cf.CFDictionarySetValue(fdict, self._k_ior_channels, kept)
                sub_chans = ctypes.c_void_p()
                sub = ior.IOReportCreateSubscription(None, fdict, ctypes.byref(sub_chans), 0, None)
                if sub and sub_chans.value:
                    self.soc_sub = int(sub)
                    self.soc_sub_chans = int(sub_chans.value)
                elif sub_chans.value:
                    cf.CFRelease(sub_chans.value)
            finally:
                cf.CFRelease(fdict)
        finally:
            cf.CFRelease(kept)
            for ref in to_release:
                cf.CFRelease(ref)

    def read_agx_perf_stats(self) -> dict[str, Any] | None:
        if not self.agx_service:
            return None
        ps = self.iokit.IORegistryEntryCreateCFProperty(self.agx_service, self._k_perf_stats, None, 0)
        if not ps:
            return None
        try:
            out: dict[str, Any] = {}
            found_any = False
            val_i64 = ctypes.c_int64(0)
            for ck, norm_key in self._perf_cf_keys:
                vref = self.cf.CFDictionaryGetValue(ps, ck)
                if vref and int(self.cf.CFGetTypeID(vref)) == self._cf_number_type_id:
                    if self.cf.CFNumberGetValue(vref, _K_CF_NUMBER_SINT64_TYPE, ctypes.byref(val_i64)):
                        out[norm_key] = int(val_i64.value)
                        found_any = True
                        continue
                out[norm_key] = None
            return out if found_any else None
        finally:
            self.cf.CFRelease(ps)

    def read_sgx_raw(self) -> tuple[bytes | None, int | None, int | None]:
        matching = self.iokit.IOServiceNameMatching(b"sgx")
        if not matching:
            return None, None, None
        sgx = int(self.iokit.IOServiceGetMatchingService(0, matching))
        if not sgx:
            return None, None, None
        try:
            ps_bytes = self._read_entry_bytes(sgx, "perf-states")
            cnt_val = self._read_entry_u32(sgx, "perf-state-count")
            tbl_val = self._read_entry_u32(sgx, "perf-state-table-count")
            return ps_bytes, cnt_val, tbl_val
        finally:
            self.iokit.IOObjectRelease(sgx)

    def has_dual_gfx_asc(self) -> bool | None:
        e1 = int(self.iokit.IORegistryEntryFromPath(0, b"IODeviceTree:/arm-io/gfx1-asc"))
        if e1:
            self.iokit.IOObjectRelease(e1)
            return True
        m1 = self.iokit.IOServiceNameMatching(b"gfx1-asc")
        if m1:
            svc1 = int(self.iokit.IOServiceGetMatchingService(0, m1))
            if svc1:
                self.iokit.IOObjectRelease(svc1)
                return True
        e0 = int(self.iokit.IORegistryEntryFromPath(0, b"IODeviceTree:/arm-io/gfx-asc"))
        if e0:
            self.iokit.IOObjectRelease(e0)
            return False
        if self.agx_service:
            return False
        return None

    def _read_entry_bytes(self, entry: int, prop_name: str) -> bytes | None:
        k = self.cfstr(prop_name)
        ref = self.iokit.IORegistryEntryCreateCFProperty(entry, k, None, 0)
        self.cf.CFRelease(k)
        if not ref:
            return None
        try:
            if int(self.cf.CFGetTypeID(ref)) != self._cf_data_type_id:
                return None
            n = int(self.cf.CFDataGetLength(ref))
            ptr = self.cf.CFDataGetBytePtr(ref)
            return ctypes.string_at(ptr, n) if (n > 0 and ptr) else b""
        finally:
            self.cf.CFRelease(ref)

    def _read_entry_u32(self, entry: int, prop_name: str) -> int | None:
        k = self.cfstr(prop_name)
        ref = self.iokit.IORegistryEntryCreateCFProperty(entry, k, None, 0)
        self.cf.CFRelease(k)
        if not ref:
            return None
        try:
            tid = int(self.cf.CFGetTypeID(ref))
            if tid == self._cf_data_type_id:
                n = int(self.cf.CFDataGetLength(ref))
                ptr = self.cf.CFDataGetBytePtr(ref)
                if n >= 4 and ptr:
                    return int(struct.unpack_from("<I", ctypes.string_at(ptr, 4), 0)[0])
            elif tid == self._cf_number_type_id:
                out = ctypes.c_int64(0)
                if self.cf.CFNumberGetValue(ref, _K_CF_NUMBER_SINT64_TYPE, ctypes.byref(out)):
                    return int(out.value)
            return None
        finally:
            self.cf.CFRelease(ref)

    def create_sample(self) -> int | None:
        if self.ior is None or self.sub is None or self.sub_chans is None:
            return None
        s = self.ior.IOReportCreateSamples(self.sub, self.sub_chans, None)
        return int(s) if s else None

    def create_soc_sample(self, *, max_reuse_age_s: float = 0.0) -> int | None:
        if self.ior is None or self.soc_sub is None or self.soc_sub_chans is None:
            return None
        now = time.perf_counter()
        if (
            max_reuse_age_s > 0.0
            and self._last_soc_sample is not None
            and (now - self._last_soc_ts) <= max_reuse_age_s
        ):
            self.cf.CFRetain(self._last_soc_sample)
            return int(self._last_soc_sample)
        s = self.ior.IOReportCreateSamples(self.soc_sub, self.soc_sub_chans, None)
        if not s:
            return None
        s_int = int(s)
        # Retain a cached copy for immediate consecutive window handoff (keeps per-window overhead <= 5 ms)
        prev = self._last_soc_sample
        self.cf.CFRetain(s_int)
        self._last_soc_sample = s_int
        self._last_soc_ts = time.perf_counter()
        if prev is not None:
            self.cf.CFRelease(prev)
        return s_int

    def decode_soc_delta(self, s1: int, s2: int) -> dict[str, float | None] | None:
        if self.ior is None or not s1 or not s2:
            return None
        delta = self.ior.IOReportCreateSamplesDelta(s1, s2, None)
        if not delta:
            return None
        try:
            arr = self.cf.CFDictionaryGetValue(delta, self._k_ior_channels)
            if not arr:
                return None
            out: dict[str, float | None] = {
                "cpu_energy_j": None,
                "gpu_pmgr_energy_j": None,
                "gpu_sram_energy_j": None,
                "ane_energy_j": None,
                "dram_energy_j": None,
            }
            ior = self.ior
            cnt = int(self.cf.CFArrayGetCount(arr))
            for i in range(cnt):
                c = self.cf.CFArrayGetValueAtIndex(arr, i)
                fmt = int(ior.IOReportChannelGetFormat(c))
                if fmt != _IOREP_FORMAT_SIMPLE:
                    continue
                g = self.py_str(ior.IOReportChannelGetGroup(c))
                if g != "Energy Model":
                    continue
                nm = self.py_str(ior.IOReportChannelGetChannelName(c)).strip()
                raw_e = int(ior.IOReportSimpleGetIntegerValue(c, 0))
                unit = self.py_str(ior.IOReportChannelGetUnitLabel(c))
                joules = scale_energy_to_joules(raw_e, unit)
                if joules is None:
                    continue
                if nm == "CPU Energy":
                    out["cpu_energy_j"] = joules
                elif nm == "GPU":
                    out["gpu_pmgr_energy_j"] = joules
                elif nm == "GPU SRAM":
                    out["gpu_sram_energy_j"] = joules
                elif nm in ("ANE", "ANE Energy"):
                    out["ane_energy_j"] = joules
                elif nm in ("DRAM", "DRAM Energy"):
                    out["dram_energy_j"] = joules
            return out
        finally:
            self.cf.CFRelease(delta)

    def release_sample(self, sample_ref: int | None) -> None:
        if sample_ref:
            self.cf.CFRelease(sample_ref)

    def decode_delta(self, s1: int, s2: int) -> dict[str, Any] | None:
        if self.ior is None or not s1 or not s2:
            return None
        delta = self.ior.IOReportCreateSamplesDelta(s1, s2, None)
        if not delta:
            return None
        try:
            arr = self.cf.CFDictionaryGetValue(delta, self._k_ior_channels)
            if not arr:
                return None
            gpuph_ticks: dict[str, int] = {}
            cltm_ticks: dict[str, int] = {}
            throttlers: dict[str, int | None] = {
                "hwpi_throttles": None,
                "dpe_throttles": None,
                "ivdm_throttles": None,
                "misc_throttles": None,
                "total_throttles": None,
                "ivdm_max_throttle_pct": None,
                "ivdm_min_active_throttle_pct": None,
            }
            spill_events: int | None = None
            spill_max_kib: int | None = None
            gpu_energy_j: float | None = None

            ior = self.ior
            cnt = int(self.cf.CFArrayGetCount(arr))
            for i in range(cnt):
                c = self.cf.CFArrayGetValueAtIndex(arr, i)
                g = self.py_str(ior.IOReportChannelGetGroup(c))
                sg = self.py_str(ior.IOReportChannelGetSubGroup(c))
                nm = self.py_str(ior.IOReportChannelGetChannelName(c)).strip()
                fmt = int(ior.IOReportChannelGetFormat(c))

                if fmt == _IOREP_FORMAT_STATE and (sg == "GPU Performance States" or nm == "GPUPH"):
                    sc = int(ior.IOReportStateGetCount(c))
                    for j in range(sc):
                        sname = self.py_str(ior.IOReportStateGetNameForIndex(c, j)).strip()
                        res = int(ior.IOReportStateGetResidency(c, j))
                        if res > 0:
                            gpuph_ticks[sname] = gpuph_ticks.get(sname, 0) + res
                elif fmt == _IOREP_FORMAT_STATE and (
                    sg == "CLTM-induced GPU Performance States" or nm == "GPU_CLTM"
                ):
                    sc = int(ior.IOReportStateGetCount(c))
                    for j in range(sc):
                        sname = self.py_str(ior.IOReportStateGetNameForIndex(c, j)).strip()
                        res = int(ior.IOReportStateGetResidency(c, j))
                        if res > 0:
                            cltm_ticks[sname] = cltm_ticks.get(sname, 0) + res
                elif fmt == _IOREP_FORMAT_SIMPLE and sg == "GPU Throttler Counters":
                    val = int(ior.IOReportSimpleGetIntegerValue(c, 0))
                    low = nm.lower()
                    if "hwpi" in low:
                        throttlers["hwpi_throttles"] = max(0, val)
                    elif "dpe" in low:
                        throttlers["dpe_throttles"] = max(0, val)
                    elif "throttle counter ivdm" in low:
                        throttlers["ivdm_throttles"] = max(0, val)
                    elif "misc" in low:
                        throttlers["misc_throttles"] = max(0, val)
                    elif "throttle counter total" in low:
                        throttlers["total_throttles"] = max(0, val)
                    elif "max throttle percent" in low:
                        throttlers["ivdm_max_throttle_pct"] = max(0, val)
                    elif "min active throttle percent" in low:
                        throttlers["ivdm_min_active_throttle_pct"] = max(0, val)
                elif fmt == _IOREP_FORMAT_HISTOGRAM and (
                    sg == "Spill Buffer Usage Histogram" or nm == "Spill Buffer Usage"
                ):
                    bc = int(ior.IOReportHistogramGetBucketCount(c))
                    ev_sum = 0
                    max_kib = 0
                    lo = ctypes.c_int64(0)
                    hi = ctypes.c_int64(0)
                    for j in range(bc):
                        hits = int(ior.IOReportHistogramGetBucketHits(c, j))
                        if hits > 0:
                            ev_sum += hits
                            bmax = int(ior.IOReportHistogramGetBucketMaxValue(c, j))
                            if bmax >= 0:
                                max_kib = max(max_kib, bmax)
                            else:
                                rc = int(
                                    ior.IOReportHistogramGetBucketBounds(
                                        c, j, ctypes.byref(lo), ctypes.byref(hi)
                                    )
                                )
                                if rc == 0 and hi.value > 0:
                                    max_kib = max(max_kib, int(hi.value))
                    spill_events = ev_sum
                    spill_max_kib = max_kib
                elif fmt == _IOREP_FORMAT_SIMPLE and g == "Energy Model" and nm == "GPU Energy":
                    raw_e = int(ior.IOReportSimpleGetIntegerValue(c, 0))
                    unit = self.py_str(ior.IOReportChannelGetUnitLabel(c))
                    gpu_energy_j = scale_energy_to_joules(raw_e, unit)

            return {
                "gpuph_ticks": gpuph_ticks,
                "gpu_cltm_ticks": cltm_ticks,
                "throttlers": throttlers,
                "spill_events": spill_events,
                "spill_max_kib": spill_max_kib,
                "gpu_energy_j": gpu_energy_j,
            }
        finally:
            self.cf.CFRelease(delta)


def _get_native_handle() -> _NativeAgxHandle | None:
    global _HANDLE_INIT_ATTEMPTED, _NATIVE_HANDLE
    if not _is_darwin():
        return None
    if _HANDLE_INIT_ATTEMPTED:
        return _NATIVE_HANDLE
    with _STATE_LOCK:
        if _HANDLE_INIT_ATTEMPTED:
            return _NATIVE_HANDLE
        try:
            _NATIVE_HANDLE = _NativeAgxHandle()
        except Exception:
            _NATIVE_HANDLE = None
        _HANDLE_INIT_ATTEMPTED = True
        return _NATIVE_HANDLE


# ---------------------------------------------------------------------------
# Public zero-sudo readers (all degrade cleanly to None off-macOS / on failure)
# ---------------------------------------------------------------------------


def _ioreg_plist_first(argv: list[str]) -> dict[str, Any]:
    try:
        raw = subprocess.check_output(argv, stderr=subprocess.DEVNULL, timeout=2.0)
        items = plistlib.loads(raw)
        if isinstance(items, list) and items and isinstance(items[0], dict):
            return items[0]
    except Exception:
        pass
    return {}


def read_agx_performance_stats() -> dict[str, Any] | None:
    """Read live ``AGXAccelerator.PerformanceStatistics`` snapshot (zero-sudo; ``None`` if unavailable)."""
    if not _is_darwin():
        return None
    handle = _get_native_handle()
    if handle is not None:
        try:
            with _STATE_LOCK:
                stats = handle.read_agx_perf_stats()
            if stats is not None:
                return stats
        except Exception:
            pass
    agx = _ioreg_plist_first(["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator", "-a"])
    return parse_agx_performance_statistics(agx.get("PerformanceStatistics"))


def read_sgx_perf_states(*, use_cache: bool = True) -> dict[str, Any] | None:
    """Read and parse ``sgx`` ``perf-states`` frequency/voltage table (cached per process)."""
    global _SGX_CACHE_ATTEMPTED, _SGX_CACHE
    if not _is_darwin():
        return None
    if use_cache and _SGX_CACHE_ATTEMPTED:
        return _SGX_CACHE

    result: dict[str, Any] | None = None
    handle = _get_native_handle()
    if handle is not None:
        try:
            with _STATE_LOCK:
                ps_bytes, cnt_val, tbl_val = handle.read_sgx_raw()
            if ps_bytes:
                result = parse_sgx_perf_states(
                    ps_bytes, perf_state_count=cnt_val, table_count=tbl_val
                )
        except Exception:
            result = None

    if result is None:
        sgx = _ioreg_plist_first(["ioreg", "-r", "-d", "1", "-n", "sgx", "-a"])
        ps_raw = sgx.get("perf-states")
        if isinstance(ps_raw, (bytes, bytearray)):
            cnt_raw = sgx.get("perf-state-count")
            tbl_raw = sgx.get("perf-state-table-count")
            cnt_i = (
                int(struct.unpack_from("<I", cnt_raw, 0)[0])
                if isinstance(cnt_raw, (bytes, bytearray)) and len(cnt_raw) >= 4
                else (int(cnt_raw) if isinstance(cnt_raw, int) else None)
            )
            tbl_i = (
                int(struct.unpack_from("<I", tbl_raw, 0)[0])
                if isinstance(tbl_raw, (bytes, bytearray)) and len(tbl_raw) >= 4
                else (int(tbl_raw) if isinstance(tbl_raw, int) else None)
            )
            result = parse_sgx_perf_states(ps_raw, perf_state_count=cnt_i, table_count=tbl_i)

    if use_cache:
        with _STATE_LOCK:
            _SGX_CACHE = result
            _SGX_CACHE_ATTEMPTED = True
    return result


def has_dual_gfx_asc(*, use_cache: bool = True) -> bool | None:
    """Return ``True`` if dual-die ``IODeviceTree`` ``gfx1-asc`` exists, ``False`` if single-die, ``None`` if unknown."""
    global _DUAL_GFX_CACHE_ATTEMPTED, _DUAL_GFX_CACHE
    if not _is_darwin():
        return None
    if use_cache and _DUAL_GFX_CACHE_ATTEMPTED:
        return _DUAL_GFX_CACHE

    ans: bool | None = None
    handle = _get_native_handle()
    if handle is not None:
        try:
            with _STATE_LOCK:
                ans = handle.has_dual_gfx_asc()
        except Exception:
            ans = None

    if ans is None:
        try:
            out = subprocess.check_output(
                ["ioreg", "-p", "IODeviceTree", "-n", "gfx1-asc", "-r", "-d", "1"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            ans = "gfx1-asc" in out
        except Exception:
            ans = None

    if use_cache:
        with _STATE_LOCK:
            _DUAL_GFX_CACHE = ans
            _DUAL_GFX_CACHE_ATTEMPTED = True
    return ans


def read_pmset_power_mode() -> dict[str, Any] | None:
    """Read macOS ``pmset -g`` ``powermode`` / ``lowpowermode`` (``None`` off-macOS or if absent)."""
    if not _is_darwin():
        return None
    try:
        out = subprocess.check_output(
            ["pmset", "-g"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception:
        return None
    return parse_pmset_power_mode(out)


def warm_agx_telemetry() -> bool:
    """Pre-initialize cached IOKit/IOReport handle, PMGR SoC baseline, and ``sgx`` P-states so timed windows stay <= 5 ms."""
    if not _is_darwin():
        return False
    handle = _get_native_handle()
    _ = read_sgx_perf_states(use_cache=True)
    if handle is not None and handle.soc_sub is not None:
        try:
            with _STATE_LOCK:
                s0 = handle.create_soc_sample(max_reuse_age_s=0.0)
                if s0 is not None:
                    handle.release_sample(s0)
        except Exception:
            pass
    return handle is not None and (handle.sub is not None or handle.agx_service != 0)


def gpu_dvfs_prewarm(
    duration_ms: float = 15.0,
    *,
    mat_a: Any | None = None,
    mat_b: Any | None = None,
) -> bool:
    """Run continuous bubble-free MLX GPU matmuls for ``duration_ms`` (>= 15 ms) to lock peak DVFS P-state.

    Uses a pipelined ``mx.async_eval`` ring over FP16 ``(2048, 2048)`` GEMMs (~16 MiB total) so
    the Metal command queue never drains between iterations, pushing Apple Silicon AGX CLPC out
    of idle P1/P3 collapse (338-796 MHz) up to peak P-state before short timed windows.
    """
    dur_ms = float(duration_ms)
    if dur_ms <= 0.0:
        return False
    try:
        import mlx.core as mx
    except Exception:
        return False

    try:
        owns_mats = mat_a is None or mat_b is None
        a = mx.ones((2048, 2048), dtype=mx.float16) if mat_a is None else mat_a
        b = mx.ones((2048, 2048), dtype=mx.float16) if mat_b is None else mat_b
        if owns_mats:
            mx.eval(a, b)
            mx.synchronize()
        async_eval = getattr(mx, "async_eval", None)
        deadline = time.perf_counter() + (dur_ms / 1000.0)
        max_steps = max(4, int(dur_ms * 8.0))
        if callable(async_eval):
            in_flight: list[Any] = []
            for _ in range(4):
                c = mx.matmul(a, b)
                async_eval(c)
                in_flight.append(c)
            for _ in range(max_steps):
                if time.perf_counter() >= deadline:
                    break
                mx.eval(in_flight.pop(0))  # guard: allow-eval (paces 4-deep async_eval ring to deadline)
                c = mx.matmul(a, b)
                async_eval(c)
                in_flight.append(c)
            mx.eval(in_flight[-1])
        else:
            for _ in range(max_steps):
                outs = [mx.matmul(a, b) for _ in range(4)]
                mx.eval(*outs)  # guard: allow-eval (fallback when mx.async_eval unavailable)
                if time.perf_counter() >= deadline:
                    break
        mx.synchronize()
        return True
    except Exception:
        return False


class AgxTelemetryWindow:
    """Start/stop and context-manager delta sampler for AGX GPU hardware telemetry (<= 5 ms overhead).

    Usage::

        with AgxTelemetryWindow() as win:
            run_gpu_workload()
        metrics = win.result  # dict or None when unavailable
    """

    def __init__(
        self,
        *,
        include_perf_stats: bool = True,
        include_soc_energy: bool = True,
        tokens: int | None = None,
    ) -> None:
        self._include_perf_stats = bool(include_perf_stats)
        self._include_soc_energy = bool(include_soc_energy)
        self._tokens = int(tokens) if (isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0) else None
        self._handle: _NativeAgxHandle | None = None
        self._sgx: dict[str, Any] | None = None
        self._s1: int | None = None
        self._soc_s1: int | None = None
        self._ps1: dict[str, Any] | None = None
        self._t_start: float = 0.0
        self._start_overhead_ms: float = 0.0
        self._started: bool = False
        self._stopped: bool = False
        self.result: dict[str, Any] | None = None

    def start(self) -> AgxTelemetryWindow:
        if self._started:
            return self
        self._started = True
        if not _is_darwin():
            return self
        t_ov0 = time.perf_counter()
        handle = _get_native_handle()
        self._handle = handle
        self._sgx = read_sgx_perf_states(use_cache=True)
        if handle is not None:
            try:
                with _STATE_LOCK:
                    self._s1 = handle.create_sample()
                    if self._include_soc_energy:
                        self._soc_s1 = handle.create_soc_sample(max_reuse_age_s=_DEFAULT_SOC_SAMPLE_REUSE_S)
                    if self._include_perf_stats:
                        self._ps1 = handle.read_agx_perf_stats()
            except Exception:
                self._s1 = None
                self._soc_s1 = None
                self._ps1 = None
        elif self._include_perf_stats:
            self._ps1 = read_agx_performance_stats()
        self._start_overhead_ms = (time.perf_counter() - t_ov0) * 1000.0
        self._t_start = time.perf_counter()
        return self

    def stop(self, *, tokens: int | None = None) -> dict[str, Any] | None:
        if self._stopped:
            return self.result
        self._stopped = True
        if not self._started or not _is_darwin():
            self.result = None
            return None

        elapsed_s = max(0.0, time.perf_counter() - self._t_start)
        t_ov1 = time.perf_counter()
        handle = self._handle
        decoded: dict[str, Any] | None = None
        soc_decoded: dict[str, float | None] | None = None
        ps2: dict[str, Any] | None = None
        s2: int | None = None
        soc_s2: int | None = None

        try:
            if handle is not None:
                with _STATE_LOCK:
                    if self._s1 is not None:
                        s2 = handle.create_sample()
                        if s2 is not None:
                            decoded = handle.decode_delta(self._s1, s2)
                    if self._include_soc_energy and self._soc_s1 is not None:
                        soc_s2 = handle.create_soc_sample(max_reuse_age_s=0.0)
                        if soc_s2 is not None:
                            soc_decoded = handle.decode_soc_delta(self._soc_s1, soc_s2)
                    if self._include_perf_stats:
                        ps2 = handle.read_agx_perf_stats()
                    if s2 is not None:
                        handle.release_sample(s2)
                        s2 = None
                    if self._s1 is not None:
                        handle.release_sample(self._s1)
                        self._s1 = None
                    if soc_s2 is not None:
                        handle.release_sample(soc_s2)
                        soc_s2 = None
                    if self._soc_s1 is not None:
                        handle.release_sample(self._soc_s1)
                        self._soc_s1 = None
            elif self._include_perf_stats:
                ps2 = read_agx_performance_stats()
        except Exception:
            if handle is not None:
                try:
                    with _STATE_LOCK:
                        if s2 is not None:
                            handle.release_sample(s2)
                        if self._s1 is not None:
                            handle.release_sample(self._s1)
                            self._s1 = None
                        if soc_s2 is not None:
                            handle.release_sample(soc_s2)
                        if self._soc_s1 is not None:
                            handle.release_sample(self._soc_s1)
                            self._soc_s1 = None
                except Exception:
                    pass

        stop_overhead_ms = (time.perf_counter() - t_ov1) * 1000.0
        total_overhead_ms = round(self._start_overhead_ms + stop_overhead_ms, 3)

        if decoded is None and soc_decoded is None and ps2 is None and self._ps1 is None:
            self.result = None
            return None

        gpuph_ticks = decoded["gpuph_ticks"] if decoded else {}
        cltm_ticks = decoded["gpu_cltm_ticks"] if decoded else {}
        throttlers = decoded["throttlers"] if decoded else {}

        gpuph_m = compute_gpuph_metrics(gpuph_ticks, self._sgx)
        cltm_m = compute_cltm_metrics(cltm_ticks)

        eff_tokens = (
            int(tokens)
            if (isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0)
            else self._tokens
        )
        energy_m = compute_soc_energy_metrics(
            gpu_energy_j=decoded["gpu_energy_j"] if decoded else None,
            gpu_pmgr_energy_j=soc_decoded["gpu_pmgr_energy_j"] if soc_decoded else None,
            gpu_sram_energy_j=soc_decoded["gpu_sram_energy_j"] if soc_decoded else None,
            cpu_energy_j=soc_decoded["cpu_energy_j"] if soc_decoded else None,
            ane_energy_j=soc_decoded["ane_energy_j"] if soc_decoded else None,
            dram_energy_j=soc_decoded["dram_energy_j"] if soc_decoded else None,
            elapsed_s=elapsed_s,
            tokens=eff_tokens,
        )

        rec_start = self._ps1.get("recovery_count") if self._ps1 else None
        rec_end = ps2.get("recovery_count") if ps2 else None
        recovery_delta: int | None = None
        if isinstance(rec_start, int) and isinstance(rec_end, int):
            recovery_delta = max(0, rec_end - rec_start)

        self.result = {
            "available": True,
            "elapsed_s": round(elapsed_s, 6),
            "active_mhz": gpuph_m["active_mhz"],
            "peak_mhz": gpuph_m["peak_mhz"],
            "active_mhz_pct_of_peak": gpuph_m["active_mhz_pct_of_peak"],
            "active_frac": gpuph_m["active_frac"],
            "cltm_clamped_frac": cltm_m["cltm_clamped_frac"],
            "cltm_clamped": cltm_m["cltm_clamped"],
            "hwpi_throttles": throttlers.get("hwpi_throttles"),
            "dpe_throttles": throttlers.get("dpe_throttles"),
            "ivdm_throttles": throttlers.get("ivdm_throttles"),
            "misc_throttles": throttlers.get("misc_throttles"),
            "total_throttles": throttlers.get("total_throttles"),
            "ivdm_max_throttle_pct": throttlers.get("ivdm_max_throttle_pct"),
            "ivdm_min_active_throttle_pct": throttlers.get("ivdm_min_active_throttle_pct"),
            "spill_events": decoded["spill_events"] if decoded else None,
            "spill_max_kib": decoded["spill_max_kib"] if decoded else None,
            "gpu_energy_j": energy_m["gpu_energy_j"],
            "gpu_power_w": energy_m["gpu_power_w"],
            "gpu_j_per_tok": energy_m["gpu_j_per_tok"],
            "gpu_sram_energy_j": energy_m["gpu_sram_energy_j"],
            "cpu_energy_j": energy_m["cpu_energy_j"],
            "ane_energy_j": energy_m["ane_energy_j"],
            "dram_energy_j": energy_m["dram_energy_j"],
            "soc_energy_j": energy_m["soc_energy_j"],
            "soc_power_w": energy_m["soc_power_w"],
            "soc_j_per_tok": energy_m["soc_j_per_tok"],
            "soc_energy_components": energy_m["soc_energy_components"],
            "recovery_delta": recovery_delta,
            "recovery_count": rec_end,
            "last_recovery_time": ps2.get("last_recovery_time") if ps2 else None,
            "device_utilization_pct_start": (
                self._ps1.get("device_utilization_pct") if self._ps1 else None
            ),
            "device_utilization_pct_end": (
                ps2.get("device_utilization_pct") if ps2 else None
            ),
            "renderer_utilization_pct_end": (
                ps2.get("renderer_utilization_pct") if ps2 else None
            ),
            "tiler_utilization_pct_end": (
                ps2.get("tiler_utilization_pct") if ps2 else None
            ),
            "alloc_system_memory_bytes_end": (
                ps2.get("alloc_system_memory_bytes") if ps2 else None
            ),
            "in_use_system_memory_bytes_end": (
                ps2.get("in_use_system_memory_bytes") if ps2 else None
            ),
            "gpuph_ticks": gpuph_ticks,
            "gpu_cltm_ticks": cltm_ticks,
            "sampler_overhead_ms": total_overhead_ms,
        }
        return self.result

    def __enter__(self) -> AgxTelemetryWindow:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def __del__(self) -> None:
        if self._handle is not None and (self._s1 is not None or self._soc_s1 is not None):
            try:
                with _STATE_LOCK:
                    if self._s1 is not None:
                        self._handle.release_sample(self._s1)
                        self._s1 = None
                    if self._soc_s1 is not None:
                        self._handle.release_sample(self._soc_s1)
                        self._soc_s1 = None
            except Exception:
                pass


__all__ = [
    "AgxTelemetryWindow",
    "compute_cltm_metrics",
    "compute_gpuph_metrics",
    "compute_soc_energy_metrics",
    "gpu_dvfs_prewarm",
    "has_dual_gfx_asc",
    "parse_agx_performance_statistics",
    "parse_pmset_power_mode",
    "parse_sgx_perf_states",
    "read_agx_performance_stats",
    "read_pmset_power_mode",
    "read_sgx_perf_states",
    "scale_energy_to_joules",
    "warm_agx_telemetry",
]
