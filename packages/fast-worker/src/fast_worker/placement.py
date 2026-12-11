"""Cross-platform OS core-tier, CPU affinity, and live PGID placement helpers.

Pure Python 3.12+ stdlib implementation with zero external dependencies.

Empirically verified macOS (Darwin) ``taskpolicy`` invariants enforced here:
- ``taskpolicy -c default`` / ``user-initiated`` fail with exit code 64; omit
  ``-c`` for ``"perf"`` and ``"auto"`` P-core QoS.
- ``taskpolicy -c background`` targets E-cores ONLY when ``eff_cores > 0``; on
  E-coreless Apple Silicon chips (e.g. M5 Pro / M5 Max where ``eff_cores == 0``),
  fall back to ``taskpolicy -c utility`` plus ``nice +10`` and record a warning.
- ``taskpolicy -c utility`` avoids ``IOPOL_THROTTLE`` disk stalls on I/O-heavy
  background jobs unless ``io_class == "idle"`` explicitly requests throttling.
- ``taskpolicy -c ... -p <pid>`` is a silent no-op; never pass ``-c`` with ``-p``.
- Live demotion / promotion uses ``taskpolicy -b -p <pid>`` / ``-B -p <pid>``
  applied to EVERY PID in the job's process group (enumerated via Darwin
  ``libproc.proc_listpgrppids``), because ``-b -p <parent>`` does not demote
  already-spawned child processes.
- ``taskpolicy -m <MiB> -P kill`` only caps the direct child PID, not
  grandchildren; it is kept optional as a fast-path direct-child hint while the
  executor enforces hard PGID ``phys_footprint`` limits across all PGID PIDs.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

VALID_CORE_TIERS: tuple[str, ...] = ("auto", "perf", "utility", "eff", "bg")
VALID_IO_CLASSES: tuple[str, ...] = ("normal", "idle")
THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
TOKENIZERS_PARALLELISM_ENV = "TOKENIZERS_PARALLELISM"
DVFS_PREWARM_ENV = "FAST_WORKER_DVFS_PREWARM"
SAFE_WIRED_LIMIT_BYTES_ENV = "FAST_WORKER_SAFE_WIRED_LIMIT_BYTES"
DEFAULT_MAX_UMA_FRACTION = 0.78

_DARWIN_CANONICAL_TMPDIR = "/private/tmp"
_LOOPBACK_NO_PROXY_ENTRIES: tuple[str, ...] = ("127.0.0.1", "localhost")
_HOOK_MANAGED_ENV_KEYS: frozenset[str] = frozenset(
    {"TMPDIR", "NO_PROXY", "no_proxy", SAFE_WIRED_LIMIT_BYTES_ENV}
)

_RUSAGE_INFO_V4 = 4
_RUSAGE_INFO_V6 = 6
_MIB = 1024.0 * 1024.0
_GIB = 1024.0 * 1024.0 * 1024.0

_WIRED_SAFE_LOW_RAM_GB = 24.0
_WIRED_SAFE_HIGH_RAM_GB = 48.0
_WIRED_SAFE_LOW_FRAC = 0.72
_WIRED_SAFE_HIGH_FRAC = 0.75


class _RusageInfoV4(ctypes.Structure):
    """Exact ABI layout of Darwin ``struct rusage_info_v4`` (sys/resource.h)."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


class _RusageInfoV6(ctypes.Structure):
    """Exact ABI layout of Darwin ``struct rusage_info_v6`` (464 bytes, sys/resource.h)."""

    _fields_ = [
        *_RusageInfoV4._fields_,
        ("ri_flags", ctypes.c_uint64),
        ("ri_user_ptime", ctypes.c_uint64),
        ("ri_system_ptime", ctypes.c_uint64),
        ("ri_pinstructions", ctypes.c_uint64),
        ("ri_pcycles", ctypes.c_uint64),
        ("ri_energy_nj", ctypes.c_uint64),
        ("ri_penergy_nj", ctypes.c_uint64),
        ("ri_secure_time_in_system", ctypes.c_uint64),
        ("ri_secure_ptime_in_system", ctypes.c_uint64),
        ("ri_neural_footprint", ctypes.c_uint64),
        ("ri_lifetime_max_neural_footprint", ctypes.c_uint64),
        ("ri_interval_max_neural_footprint", ctypes.c_uint64),
        ("ri_conclave_footprint", ctypes.c_uint64),
        ("ri_page_wait_time_mach", ctypes.c_uint64),
        ("ri_page_cache_hits", ctypes.c_uint64),
        ("ri_reserved", ctypes.c_uint64 * 6),
    ]


_DARWIN_LIBS_LOCK = threading.Lock()
_LIBPROC_LOADED = False
_LIBPROC: ctypes.CDLL | None = None
_LIBSYSTEM_LOADED = False
_LIBSYSTEM: ctypes.CDLL | None = None


def _get_libproc() -> ctypes.CDLL | None:
    global _LIBPROC_LOADED, _LIBPROC
    if sys.platform != "darwin":
        return None
    if _LIBPROC_LOADED:
        return _LIBPROC
    with _DARWIN_LIBS_LOCK:
        if not _LIBPROC_LOADED:
            try:
                lib = ctypes.CDLL("/usr/lib/libproc.dylib")
                lib.proc_listpgrppids.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_int]
                lib.proc_listpgrppids.restype = ctypes.c_int
                if hasattr(lib, "proc_listchildpids"):
                    lib.proc_listchildpids.argtypes = [
                        ctypes.c_int32,
                        ctypes.c_void_p,
                        ctypes.c_int,
                    ]
                    lib.proc_listchildpids.restype = ctypes.c_int
                if hasattr(lib, "proc_pidinfo"):
                    lib.proc_pidinfo.argtypes = [
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_uint64,
                        ctypes.c_void_p,
                        ctypes.c_int,
                    ]
                    lib.proc_pidinfo.restype = ctypes.c_int
                lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                lib.proc_pid_rusage.restype = ctypes.c_int
                _LIBPROC = lib
            except OSError:
                _LIBPROC = None
            _LIBPROC_LOADED = True
    return _LIBPROC


def _get_libsystem() -> ctypes.CDLL | None:
    global _LIBSYSTEM_LOADED, _LIBSYSTEM
    if sys.platform != "darwin":
        return None
    if _LIBSYSTEM_LOADED:
        return _LIBSYSTEM
    with _DARWIN_LIBS_LOCK:
        if not _LIBSYSTEM_LOADED:
            try:
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                lib.sysctlbyname.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.sysctlbyname.restype = ctypes.c_int
                _LIBSYSTEM = lib
            except OSError:
                _LIBSYSTEM = None
            _LIBSYSTEM_LOADED = True
    return _LIBSYSTEM


def _darwin_sysctl_int(name: str) -> int | None:
    lib = _get_libsystem()
    if lib is None:
        return None
    val = ctypes.c_int64(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    rc = lib.sysctlbyname(name.encode("ascii"), ctypes.byref(val), ctypes.byref(size), None, 0)
    if rc == 0:
        if size.value == 4:
            return int(ctypes.c_int32(val.value & 0xFFFFFFFF).value)
        return int(val.value)
    return None


def _darwin_sysctl_str(name: str) -> str | None:
    lib = _get_libsystem()
    if lib is None:
        return None
    size = ctypes.c_size_t(0)
    encoded = name.encode("ascii")
    if lib.sysctlbyname(encoded, None, ctypes.byref(size), None, 0) != 0 or size.value <= 0:
        return None
    buf = ctypes.create_string_buffer(size.value)
    if lib.sysctlbyname(encoded, buf, ctypes.byref(size), None, 0) != 0:
        return None
    return buf.value.decode("utf-8", errors="replace").strip()


@dataclass(frozen=True)
class PlacementRequest:
    """Normalized placement and resource-hint request for a single job."""

    core_tier: str = "auto"
    cpu_cores: int = 1
    cpu_threads: int | None = None
    pin_cores: list[int] | None = None
    mem_limit_gb: float | None = None
    nice: int | None = None
    io_class: str = "normal"
    preserve_thread_env: bool = False
    prevent_sleep: bool = False
    dvfs_prewarm_hint: bool = False
    safe_wired_limit_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.core_tier not in VALID_CORE_TIERS:
            raise ValueError(
                f"Invalid core_tier {self.core_tier!r}; expected one of {VALID_CORE_TIERS}"
            )
        if self.io_class not in VALID_IO_CLASSES:
            raise ValueError(
                f"Invalid io_class {self.io_class!r}; expected one of {VALID_IO_CLASSES}"
            )
        if not isinstance(self.cpu_cores, int) or isinstance(self.cpu_cores, bool) or self.cpu_cores < 1:
            raise ValueError(f"cpu_cores must be an integer >= 1, got {self.cpu_cores!r}")
        if self.cpu_threads is not None:
            if (
                not isinstance(self.cpu_threads, int)
                or isinstance(self.cpu_threads, bool)
                or self.cpu_threads < 1
            ):
                raise ValueError(f"cpu_threads must be an integer >= 1, got {self.cpu_threads!r}")
        if self.pin_cores is not None:
            if not isinstance(self.pin_cores, list) or len(self.pin_cores) == 0:
                raise ValueError("pin_cores must be a non-empty list of non-negative integers")
            cleaned: list[int] = []
            seen: set[int] = set()
            for core in self.pin_cores:
                if not isinstance(core, int) or isinstance(core, bool) or core < 0:
                    raise ValueError(f"Invalid core id in pin_cores: {core!r}")
                if core not in seen:
                    seen.add(core)
                    cleaned.append(core)
            object.__setattr__(self, "pin_cores", cleaned)
        if self.mem_limit_gb is not None:
            if (
                isinstance(self.mem_limit_gb, bool)
                or not isinstance(self.mem_limit_gb, (int, float))
                or not math.isfinite(self.mem_limit_gb)
                or self.mem_limit_gb <= 0.0
            ):
                raise ValueError(f"mem_limit_gb must be a finite number > 0, got {self.mem_limit_gb!r}")
            object.__setattr__(self, "mem_limit_gb", float(self.mem_limit_gb))
        if self.nice is not None:
            if (
                not isinstance(self.nice, int)
                or isinstance(self.nice, bool)
                or self.nice < -20
                or self.nice > 20
            ):
                raise ValueError(f"nice must be an integer in [-20, 20], got {self.nice!r}")
        if self.safe_wired_limit_bytes is not None:
            if (
                not isinstance(self.safe_wired_limit_bytes, int)
                or isinstance(self.safe_wired_limit_bytes, bool)
                or self.safe_wired_limit_bytes <= 0
            ):
                raise ValueError(
                    "safe_wired_limit_bytes must be a positive integer, "
                    f"got {self.safe_wired_limit_bytes!r}"
                )

    def effective_threads(self) -> int:
        if self.cpu_threads is not None:
            return int(self.cpu_threads)
        return max(1, int(self.cpu_cores))

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_tier": self.core_tier,
            "cpu_cores": self.cpu_cores,
            "cpu_threads": self.cpu_threads,
            "pin_cores": list(self.pin_cores) if self.pin_cores is not None else None,
            "mem_limit_gb": self.mem_limit_gb,
            "nice": self.nice,
            "io_class": self.io_class,
            "preserve_thread_env": self.preserve_thread_env,
            "prevent_sleep": self.prevent_sleep,
            "dvfs_prewarm_hint": self.dvfs_prewarm_hint,
            "safe_wired_limit_bytes": self.safe_wired_limit_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlacementRequest:
        pin_raw = data.get("pin_cores")
        pin_cores = [int(c) for c in pin_raw] if pin_raw is not None else None
        mem_raw = data.get("mem_limit_gb")
        threads_raw = data.get("cpu_threads")
        nice_raw = data.get("nice")
        wired_raw = data.get("safe_wired_limit_bytes")
        return cls(
            core_tier=str(data.get("core_tier", "auto")),
            cpu_cores=int(data.get("cpu_cores", 1)),
            cpu_threads=(int(threads_raw) if threads_raw is not None else None),
            pin_cores=pin_cores,
            mem_limit_gb=(float(mem_raw) if mem_raw is not None else None),
            nice=(int(nice_raw) if nice_raw is not None else None),
            io_class=str(data.get("io_class", "normal")),
            preserve_thread_env=bool(data.get("preserve_thread_env", False)),
            prevent_sleep=bool(data.get("prevent_sleep", False)),
            dvfs_prewarm_hint=bool(data.get("dvfs_prewarm_hint", False)),
            safe_wired_limit_bytes=(int(wired_raw) if wired_raw is not None else None),
        )


@dataclass(frozen=True)
class HostPlacementCaps:
    """Detected OS CPU-cluster and placement-tool capabilities."""

    system: str
    cpu_cores: int
    perf_cores: int
    eff_cores: int
    has_taskpolicy: bool
    has_caffeinate: bool
    has_taskset: bool
    has_ionice: bool
    has_systemd_run: bool
    mem_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "cpu_cores": self.cpu_cores,
            "perf_cores": self.perf_cores,
            "eff_cores": self.eff_cores,
            "has_taskpolicy": self.has_taskpolicy,
            "has_caffeinate": self.has_caffeinate,
            "has_taskset": self.has_taskset,
            "has_ionice": self.has_ionice,
            "has_systemd_run": self.has_systemd_run,
            "mem_gb": self.mem_gb,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HostPlacementCaps:
        mem_raw = data.get("mem_gb")
        return cls(
            system=str(data["system"]),
            cpu_cores=int(data["cpu_cores"]),
            perf_cores=int(data["perf_cores"]),
            eff_cores=int(data["eff_cores"]),
            has_taskpolicy=bool(data["has_taskpolicy"]),
            has_caffeinate=bool(data["has_caffeinate"]),
            has_taskset=bool(data["has_taskset"]),
            has_ionice=bool(data["has_ionice"]),
            has_systemd_run=bool(data["has_systemd_run"]),
            mem_gb=(float(mem_raw) if mem_raw is not None else None),
        )


@dataclass(frozen=True)
class PlacementPlan:
    """Resolved OS-specific launch plan produced by a ``PlacementBackend``."""

    argv_prefix: list[str] = field(default_factory=list)
    env_overrides: dict[str, str] = field(default_factory=dict)
    preexec_affinity: list[int] | None = None
    preexec_nice: int | None = None
    effective_tier: str = "auto"
    warnings: list[str] = field(default_factory=list)
    prevent_sleep: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv_prefix": list(self.argv_prefix),
            "env_overrides": dict(self.env_overrides),
            "preexec_affinity": (
                list(self.preexec_affinity) if self.preexec_affinity is not None else None
            ),
            "preexec_nice": self.preexec_nice,
            "effective_tier": self.effective_tier,
            "warnings": list(self.warnings),
            "prevent_sleep": self.prevent_sleep,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlacementPlan:
        aff_raw = data.get("preexec_affinity")
        nice_raw = data.get("preexec_nice")
        return cls(
            argv_prefix=[str(x) for x in data.get("argv_prefix", [])],
            env_overrides={str(k): str(v) for k, v in dict(data.get("env_overrides", {})).items()},
            preexec_affinity=([int(c) for c in aff_raw] if aff_raw is not None else None),
            preexec_nice=(int(nice_raw) if nice_raw is not None else None),
            effective_tier=str(data.get("effective_tier", "auto")),
            warnings=[str(w) for w in data.get("warnings", [])],
            prevent_sleep=bool(data.get("prevent_sleep", False)),
        )


# Backwards-compatible alias referenced in design notes.
PlacementDecision = PlacementPlan


def detect_host_placement_caps() -> HostPlacementCaps:
    """Detect local host OS core topology and placement helper binaries."""
    system = platform.system()
    cpu_cores = max(1, os.cpu_count() or 1)
    perf_cores = cpu_cores
    eff_cores = 0
    mem_gb: float | None = None

    if system == "Darwin":
        n_levels = _darwin_sysctl_int("hw.nperflevels")
        if n_levels is not None and n_levels >= 1:
            p_total = 0
            e_total = 0
            for idx in range(n_levels):
                count = _darwin_sysctl_int(f"hw.perflevel{idx}.physicalcpu")
                if count is None or count <= 0:
                    continue
                name = (_darwin_sysctl_str(f"hw.perflevel{idx}.name") or "").lower()
                if "efficiency" in name or (not name and idx >= 1):
                    e_total += count
                else:
                    p_total += count
            if p_total + e_total > 0:
                perf_cores = p_total
                eff_cores = e_total
        else:
            p0 = _darwin_sysctl_int("hw.perflevel0.physicalcpu")
            p1 = _darwin_sysctl_int("hw.perflevel1.physicalcpu")
            if p0 is not None and p0 > 0:
                perf_cores = p0
                eff_cores = max(0, p1 or 0)
        mem_bytes = _darwin_sysctl_int("hw.memsize")
        if mem_bytes is not None and mem_bytes > 0:
            mem_gb = float(mem_bytes) / _GIB

    if mem_gb is None and hasattr(os, "sysconf"):
        try:
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            if phys_pages > 0 and page_size > 0:
                mem_gb = float(phys_pages * page_size) / _GIB
        except (OSError, ValueError):
            mem_gb = None

    return HostPlacementCaps(
        system=system,
        cpu_cores=cpu_cores,
        perf_cores=perf_cores,
        eff_cores=eff_cores,
        has_taskpolicy=shutil.which("taskpolicy") is not None,
        has_caffeinate=shutil.which("caffeinate") is not None,
        has_taskset=shutil.which("taskset") is not None,
        has_ionice=shutil.which("ionice") is not None,
        has_systemd_run=shutil.which("systemd-run") is not None,
        mem_gb=mem_gb,
    )


def _is_darwin_platform(system: str | None = None) -> bool:
    if system is not None:
        return system.strip().lower() == "darwin"
    return sys.platform == "darwin"


def _needs_darwin_tmpdir_normalization(raw_tmpdir: str | None) -> bool:
    if raw_tmpdir is None:
        return True
    stripped = raw_tmpdir.strip()
    if not stripped:
        return True
    return stripped.rstrip("/") == "/tmp"


def _merge_no_proxy(existing: str | None) -> str:
    entries: list[str] = []
    seen: set[str] = set()
    if existing:
        for raw in existing.split(","):
            item = raw.strip()
            if not item:
                continue
            key = item.lower()
            if key not in seen:
                seen.add(key)
                entries.append(item)
    for host in _LOOPBACK_NO_PROXY_ENTRIES:
        key = host.lower()
        if key not in seen:
            seen.add(key)
            entries.append(host)
    return ",".join(entries)


def _recommended_safe_wired_fraction(host_ram_gb: float) -> float:
    """Piecewise safe wired-memory ceiling matching Row-93 / ``runtime_lessons`` curve.

    - ``<= 24 GiB`` host RAM: ``0.72`` (avoids 24 GB M5 swap cliff at 18.72 GiB)
    - ``>= 48 GiB`` host RAM: ``0.75``
    - ``(24, 48)`` GiB: linear interpolation (e.g. ``36 GiB`` -> ``0.735``).
    """
    if host_ram_gb <= _WIRED_SAFE_LOW_RAM_GB:
        return _WIRED_SAFE_LOW_FRAC
    if host_ram_gb >= _WIRED_SAFE_HIGH_RAM_GB:
        return _WIRED_SAFE_HIGH_FRAC
    t = (host_ram_gb - _WIRED_SAFE_LOW_RAM_GB) / (
        _WIRED_SAFE_HIGH_RAM_GB - _WIRED_SAFE_LOW_RAM_GB
    )
    return _WIRED_SAFE_LOW_FRAC + (_WIRED_SAFE_HIGH_FRAC - _WIRED_SAFE_LOW_FRAC) * t


def compute_safe_wired_limit_bytes(
    host_ram_gb: float | None,
    *,
    max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
) -> int | None:
    """Compute a unified-memory-safe wired limit in bytes (piecewise ``0.72..0.75``, respecting tighter caps)."""
    if (
        host_ram_gb is None
        or isinstance(host_ram_gb, bool)
        or not isinstance(host_ram_gb, (int, float))
        or not math.isfinite(float(host_ram_gb))
        or float(host_ram_gb) <= 0.0
    ):
        return None
    ram_gb = float(host_ram_gb)
    curve_frac = _recommended_safe_wired_fraction(ram_gb)
    if (
        isinstance(max_uma_fraction, bool)
        or not isinstance(max_uma_fraction, (int, float))
        or not math.isfinite(float(max_uma_fraction))
        or float(max_uma_fraction) <= 0.0
    ):
        eff_frac = curve_frac
    else:
        eff_frac = min(float(max_uma_fraction), curve_frac)
    limit = int(ram_gb * eff_frac * float(1 << 30))
    return limit if limit > 0 else None


def _validate_optional_wired_limit(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"safe_wired_limit_bytes must be a positive integer, got {value!r}")
    return value


def _parse_positive_int_env(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        val = int(raw.strip())
    except ValueError:
        return None
    return val if val > 0 else None


def build_placement_env(
    req: PlacementRequest,
    *,
    base_env: Mapping[str, str] | None = None,
    system: str | None = None,
    host_ram_gb: float | None = None,
    max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
    safe_wired_limit_bytes: int | None = None,
) -> dict[str, str]:
    """Build deterministic thread-cap, prewarm, and runtime safety env overrides."""
    explicit_wired = _validate_optional_wired_limit(safe_wired_limit_bytes)
    env: dict[str, str] = {}
    if not req.preserve_thread_env:
        threads = req.effective_threads()
        t_str = str(threads)
        for key in THREAD_ENV_KEYS:
            env[key] = t_str
        if threads == 1:
            env[TOKENIZERS_PARALLELISM_ENV] = "false"
    if req.dvfs_prewarm_hint:
        env[DVFS_PREWARM_ENV] = "1"

    existing = base_env if base_env is not None else {}

    if _is_darwin_platform(system) and _needs_darwin_tmpdir_normalization(existing.get("TMPDIR")):
        env["TMPDIR"] = _DARWIN_CANONICAL_TMPDIR

    existing_no_proxy = existing.get("NO_PROXY") or existing.get("no_proxy")
    env["NO_PROXY"] = _merge_no_proxy(existing_no_proxy)

    if not (existing.get(SAFE_WIRED_LIMIT_BYTES_ENV) or "").strip():
        resolved_limit = (
            explicit_wired
            if explicit_wired is not None
            else (
                req.safe_wired_limit_bytes
                if req.safe_wired_limit_bytes is not None
                else compute_safe_wired_limit_bytes(
                    host_ram_gb,
                    max_uma_fraction=max_uma_fraction,
                )
            )
        )
        if resolved_limit is not None and resolved_limit > 0:
            env[SAFE_WIRED_LIMIT_BYTES_ENV] = str(resolved_limit)

    return env


def build_child_env(
    req: PlacementRequest | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    plan_env: Mapping[str, str] | None = None,
    spec_env: Mapping[str, str] | None = None,
    lock_env: Mapping[str, str] | None = None,
    system: str | None = None,
    host_ram_gb: float | None = None,
    max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
    safe_wired_limit_bytes: int | None = None,
    clear_m4_lock_env_key: str | None = None,
) -> dict[str, str]:
    """Assemble final child process environment with placement, TMPDIR, NO_PROXY, and wired limits."""
    explicit_wired = _validate_optional_wired_limit(safe_wired_limit_bytes)
    child_env: dict[str, str] = dict(base_env) if base_env is not None else {}

    if plan_env is not None:
        placement_overrides = dict(plan_env)
    elif req is not None:
        placement_overrides = build_placement_env(
            req,
            base_env=child_env,
            system=system,
            host_ram_gb=host_ram_gb,
            max_uma_fraction=max_uma_fraction,
            safe_wired_limit_bytes=explicit_wired,
        )
    else:
        placement_overrides = {}

    plan_wired = _parse_positive_int_env(placement_overrides.get(SAFE_WIRED_LIMIT_BYTES_ENV))
    for key, value in placement_overrides.items():
        if key in _HOOK_MANAGED_ENV_KEYS:
            continue
        child_env[key] = value

    if clear_m4_lock_env_key and (lock_env is None or clear_m4_lock_env_key not in lock_env):
        child_env.pop(clear_m4_lock_env_key, None)

    if spec_env:
        child_env.update(spec_env)
    if lock_env:
        child_env.update(lock_env)

    # 1. Darwin TMPDIR normalization (preserve custom non-/tmp overrides).
    if _is_darwin_platform(system) and _needs_darwin_tmpdir_normalization(child_env.get("TMPDIR")):
        child_env["TMPDIR"] = _DARWIN_CANONICAL_TMPDIR

    # 2. Loopback NO_PROXY entries (preserve existing entries; never touch HTTP_PROXY).
    existing_no_proxy = child_env.get("NO_PROXY") or child_env.get("no_proxy")
    child_env["NO_PROXY"] = _merge_no_proxy(existing_no_proxy)
    if "no_proxy" in child_env:
        child_env["no_proxy"] = _merge_no_proxy(child_env.get("no_proxy"))

    # 3. Safe wired memory limit (preserve explicit caller/spec overrides).
    # Precedence: spec_env/base_env > explicit safe_wired_limit_bytes kwarg >
    # plan_wired (from PlacementBackend.plan()) > req.safe_wired_limit_bytes >
    # fallback compute_safe_wired_limit_bytes(host_ram_gb, max_uma_fraction).
    if not (child_env.get(SAFE_WIRED_LIMIT_BYTES_ENV) or "").strip():
        resolved_limit = (
            explicit_wired
            if explicit_wired is not None
            else (
                plan_wired
                if plan_wired is not None
                else (
                    req.safe_wired_limit_bytes
                    if (req is not None and req.safe_wired_limit_bytes is not None)
                    else compute_safe_wired_limit_bytes(
                        host_ram_gb,
                        max_uma_fraction=max_uma_fraction,
                    )
                )
            )
        )
        if resolved_limit is not None and resolved_limit > 0:
            child_env[SAFE_WIRED_LIMIT_BYTES_ENV] = str(resolved_limit)

    return child_env


class CoreSetAllocator:
    """Thread-safe logical CPU core-set allocator for concurrent Linux CPU jobs.

    Assigns disjoint unused logical CPUs first; honors explicit ``pin_cores``
    when provided and falls back gracefully to least-used cores if oversubscribed.
    """

    def __init__(self, available_cores: Sequence[int] | None = None) -> None:
        if available_cores is not None:
            cores = sorted({int(c) for c in available_cores if int(c) >= 0})
        elif hasattr(os, "sched_getaffinity"):
            try:
                cores = sorted(os.sched_getaffinity(0))
            except OSError:
                cores = list(range(max(1, os.cpu_count() or 1)))
        else:
            cores = list(range(max(1, os.cpu_count() or 1)))
        if not cores:
            cores = [0]
        self._cores: list[int] = cores
        self._core_set: set[int] = set(cores)
        self._usage: dict[int, int] = {c: 0 for c in cores}
        self._lock = threading.Lock()

    @property
    def available_cores(self) -> list[int]:
        return list(self._cores)

    def in_use_counts(self) -> dict[int, int]:
        with self._lock:
            return dict(self._usage)

    def allocate(
        self,
        count: int,
        *,
        pin_cores: Sequence[int] | None = None,
    ) -> tuple[list[int], list[str]]:
        """Allocate ``count`` logical CPUs (or explicit ``pin_cores``)."""
        warnings: list[str] = []
        with self._lock:
            if pin_cores is not None:
                requested = [int(c) for c in pin_cores]
                valid = [c for c in requested if c in self._core_set]
                invalid = [c for c in requested if c not in self._core_set]
                if invalid:
                    warnings.append(
                        f"Ignoring unavailable pin_cores {invalid}; available cores are {self._cores}"
                    )
                if valid:
                    chosen = sorted(set(valid))
                    if any(self._usage[c] > 0 for c in chosen):
                        warnings.append(
                            f"Explicit pin_cores {chosen} overlap already-assigned cores"
                        )
                    for c in chosen:
                        self._usage[c] += 1
                    return chosen, warnings
                warnings.append(
                    "No requested pin_cores are available on this host; falling back to least-used cores"
                )

            req_count = max(1, int(count))
            if req_count > len(self._cores):
                warnings.append(
                    f"Requested cpu_cores={req_count} exceeds available cores ({len(self._cores)}); capping"
                )
                req_count = len(self._cores)

            ordered = sorted(self._cores, key=lambda c: (self._usage[c], c))
            chosen = sorted(ordered[:req_count])
            if any(self._usage[c] > 0 for c in chosen):
                warnings.append(
                    f"CPU core pool oversubscribed; sharing least-used cores {chosen}"
                )
            for c in chosen:
                self._usage[c] += 1
            return chosen, warnings

    def release(self, cores: Sequence[int] | None) -> None:
        """Release previously allocated cores back to the pool."""
        if not cores:
            return
        with self._lock:
            for c in cores:
                cid = int(c)
                if cid in self._usage and self._usage[cid] > 0:
                    self._usage[cid] -= 1


def list_pgid_pids(pgid: int) -> list[int]:
    """Return sorted live PIDs currently belonging to process group ``pgid``."""
    if pgid <= 0:
        return []

    if sys.platform == "darwin":
        libproc = _get_libproc()
        if libproc is not None:
            cap = 256
            while cap <= 16384:
                buf = (ctypes.c_int32 * cap)()
                count = libproc.proc_listpgrppids(
                    ctypes.c_int32(pgid),
                    buf,
                    ctypes.sizeof(buf),
                )
                if count < 0:
                    break
                if count < cap or cap == 16384:
                    pids = sorted({int(buf[i]) for i in range(min(count, cap)) if buf[i] > 0})
                    return pids
                cap *= 2

    if sys.platform.startswith("linux"):
        return _list_pgid_pids_procfs(pgid)

    # Generic POSIX fallback when neither libproc nor /proc is present.
    try:
        os.kill(pgid, 0)
        return [pgid]
    except PermissionError:
        return [pgid]
    except OSError:
        return []


def _list_pgid_pids_procfs(pgid: int, proc_root: str | Path = "/proc") -> list[int]:
    """Scan Linux ``/proc/<pid>/stat`` to find all PIDs with process group ``pgid``."""
    root = Path(proc_root)
    if not root.is_dir():
        return []
    found: list[int] = []
    try:
        entries = os.listdir(root)
    except OSError:
        return []
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        stat_path = root / name / "stat"
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # Process comm name is enclosed in (...) and may itself contain spaces or ')'.
        rparen = raw.rfind(")")
        if rparen < 0:
            continue
        rest = raw[rparen + 2 :].split()
        # Fields after comm: 0=state, 1=ppid, 2=pgrp
        if len(rest) >= 3:
            try:
                if int(rest[2]) == pgid:
                    found.append(pid)
            except ValueError:
                continue
    return sorted(set(found))


def _list_darwin_child_pids(pid: int) -> list[int]:
    """Return sorted direct child PIDs of ``pid`` on Darwin via ``libproc.proc_listchildpids``."""
    if pid <= 0 or sys.platform != "darwin":
        return []
    libproc = _get_libproc()
    if libproc is None or not hasattr(libproc, "proc_listchildpids"):
        return []
    cap = 64
    while cap <= 16384:
        buf = (ctypes.c_int32 * cap)()
        count = libproc.proc_listchildpids(
            ctypes.c_int32(pid),
            buf,
            ctypes.sizeof(buf),
        )
        if count < 0:
            break
        if count < cap or cap == 16384:
            return sorted({int(buf[i]) for i in range(min(count, cap)) if buf[i] > 1})
        cap *= 2
    return []


def _snapshot_procfs_pid_tree(
    proc_root: str | Path = "/proc",
) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, int]]:
    """Scan Linux ``/proc/<pid>/stat`` once into ``(children_by_ppid, pids_by_pgid, pgid_by_pid)``."""
    children_by_ppid: dict[int, list[int]] = {}
    pids_by_pgid: dict[int, list[int]] = {}
    pgid_by_pid: dict[int, int] = {}
    root = Path(proc_root)
    if not root.is_dir():
        return children_by_ppid, pids_by_pgid, pgid_by_pid
    try:
        entries = os.listdir(root)
    except OSError:
        return children_by_ppid, pids_by_pgid, pgid_by_pid
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid <= 1:
            continue
        try:
            raw = (root / name / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rparen = raw.rfind(")")
        if rparen < 0:
            continue
        rest = raw[rparen + 2 :].split()
        if len(rest) >= 3:
            try:
                ppid = int(rest[1])
                pgrp = int(rest[2])
            except ValueError:
                continue
            children_by_ppid.setdefault(ppid, []).append(pid)
            if pgrp > 1:
                pids_by_pgid.setdefault(pgrp, []).append(pid)
                pgid_by_pid[pid] = pgrp
    return children_by_ppid, pids_by_pgid, pgid_by_pid


def list_descendant_tree(
    root_pid: int,
    root_pgid: int,
    *,
    proc_root: str | Path = "/proc",
) -> tuple[list[int], list[int]]:
    """Return ``(sorted_pids, sorted_pgids)`` for a job's full process tree.

    Walks both ``root_pgid`` members AND recursive ``ppid -> child`` descendants
    across ``start_new_session=True`` / ``setsid()`` boundaries so detached
    grandchildren cannot survive parent teardown.

    Never returns PID ``<= 1``, ``os.getpid()``, PGID ``<= 1``, or ``os.getpgrp()``.
    """
    self_pid = os.getpid()
    try:
        self_pgid = os.getpgrp()
    except OSError:
        self_pgid = 0

    found_pids: set[int] = set()
    found_pgids: set[int] = set()
    queue: list[int] = []
    expanded_pgids: set[int] = set()

    def _enqueue_pid(p: int) -> None:
        if p <= 1 or p == self_pid or p in found_pids:
            return
        found_pids.add(p)
        queue.append(p)

    def _record_pgid(pg: int) -> None:
        if pg <= 1 or pg == self_pgid:
            return
        found_pgids.add(pg)

    if root_pgid > 1 and root_pgid != self_pgid:
        _record_pgid(root_pgid)

    if sys.platform == "darwin":
        if root_pgid > 1 and root_pgid != self_pgid:
            expanded_pgids.add(root_pgid)
            for p in list_pgid_pids(root_pgid):
                _enqueue_pid(p)
        if root_pid > 1 and root_pid != self_pid:
            _enqueue_pid(root_pid)

        idx = 0
        while idx < len(queue):
            cur = queue[idx]
            idx += 1
            try:
                pg = os.getpgid(cur)
            except OSError:
                pg = 0
            if pg > 1 and pg != self_pgid:
                _record_pgid(pg)
                if pg not in expanded_pgids:
                    expanded_pgids.add(pg)
                    for peer in list_pgid_pids(pg):
                        _enqueue_pid(peer)
            for child in _list_darwin_child_pids(cur):
                _enqueue_pid(child)

        # Remove root_pid if it was only added as a seed and is already gone.
        if root_pid in found_pids:
            try:
                os.kill(root_pid, 0)
            except ProcessLookupError:
                found_pids.discard(root_pid)
            except OSError:
                pass
        return sorted(found_pids), sorted(found_pgids)

    if sys.platform.startswith("linux"):
        children_by_ppid, pids_by_pgid, pgid_by_pid = _snapshot_procfs_pid_tree(proc_root)
        if root_pgid > 1 and root_pgid != self_pgid:
            expanded_pgids.add(root_pgid)
            for p in pids_by_pgid.get(root_pgid, ()):
                _enqueue_pid(p)
        if root_pid > 1 and root_pid != self_pid:
            if root_pid in pgid_by_pid or root_pid in children_by_ppid:
                _enqueue_pid(root_pid)

        idx = 0
        while idx < len(queue):
            cur = queue[idx]
            idx += 1
            pg = pgid_by_pid.get(cur, 0)
            if pg > 1 and pg != self_pgid:
                _record_pgid(pg)
                if pg not in expanded_pgids:
                    expanded_pgids.add(pg)
                    for peer in pids_by_pgid.get(pg, ()):
                        _enqueue_pid(peer)
            for child in children_by_ppid.get(cur, ()):
                _enqueue_pid(child)

        if root_pid in found_pids and root_pid not in pgid_by_pid:
            found_pids.discard(root_pid)
        return sorted(found_pids), sorted(found_pgids)

    for p in list_pgid_pids(root_pgid):
        _enqueue_pid(p)
    return sorted(found_pids), sorted(found_pgids)


def _read_linux_proc_status_kb(pid: int, field_name: str, proc_root: str | Path = "/proc") -> float | None:
    status_path = Path(proc_root) / str(pid) / "status"
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    prefix = f"{field_name}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            parts = line[len(prefix) :].strip().split()
            if parts:
                try:
                    return float(parts[0]) / 1024.0
                except ValueError:
                    return None
    return None


def read_darwin_pid_rusage(
    pid: int,
    *,
    libproc: Any | None = None,
) -> dict[str, int] | None:
    """Read Darwin ``RUSAGE_INFO_V6`` (physical + ANE neural footprint) with V4 fallback."""
    if pid <= 0:
        return None
    lp = libproc
    if lp is None:
        if sys.platform != "darwin":
            return None
        lp = _get_libproc()
    if lp is None:
        return None
    try:
        info_v6 = _RusageInfoV6()
        rc6 = int(lp.proc_pid_rusage(ctypes.c_int(pid), _RUSAGE_INFO_V6, ctypes.byref(info_v6)))
        if rc6 == 0:
            return {
                "rusage_version": 6,
                "resident_bytes": int(info_v6.ri_resident_size),
                "phys_footprint_bytes": int(info_v6.ri_phys_footprint),
                "lifetime_max_phys_footprint_bytes": int(info_v6.ri_lifetime_max_phys_footprint),
                "neural_footprint_bytes": int(info_v6.ri_neural_footprint),
                "lifetime_max_neural_footprint_bytes": int(
                    info_v6.ri_lifetime_max_neural_footprint
                ),
            }
        info_v4 = _RusageInfoV4()
        rc4 = int(lp.proc_pid_rusage(ctypes.c_int(pid), _RUSAGE_INFO_V4, ctypes.byref(info_v4)))
        if rc4 == 0:
            return {
                "rusage_version": 4,
                "resident_bytes": int(info_v4.ri_resident_size),
                "phys_footprint_bytes": int(info_v4.ri_phys_footprint),
                "lifetime_max_phys_footprint_bytes": int(info_v4.ri_lifetime_max_phys_footprint),
                "neural_footprint_bytes": 0,
                "lifetime_max_neural_footprint_bytes": 0,
            }
    except Exception:
        return None
    return None


def read_pid_footprint_mib(pid: int, *, proc_root: str | Path = "/proc") -> float | None:
    """Read current memory footprint in MiB for a single PID.

    Uses Darwin ``libproc.proc_pid_rusage(RUSAGE_INFO_V6)``
    (``ri_phys_footprint + ri_neural_footprint``, falling back to ``V4``) on
    macOS and ``/proc/<pid>/status`` ``VmRSS`` on Linux.
    """
    if pid <= 0:
        return None
    if sys.platform == "darwin":
        info = read_darwin_pid_rusage(pid)
        if info is None:
            return None
        total_bytes = info["phys_footprint_bytes"] + info["neural_footprint_bytes"]
        if total_bytes > 0:
            return float(total_bytes) / _MIB
        return float(info["resident_bytes"]) / _MIB
    if sys.platform.startswith("linux"):
        return _read_linux_proc_status_kb(pid, "VmRSS", proc_root=proc_root)
    return None


def read_pid_lifetime_max_footprint_mib(
    pid: int, *, proc_root: str | Path = "/proc"
) -> float | None:
    """Read lifetime peak memory footprint in MiB for a single PID (works on zombies pre-reap)."""
    if pid <= 0:
        return None
    if sys.platform == "darwin":
        info = read_darwin_pid_rusage(pid)
        if info is None:
            return None
        peak_bytes = (
            info["lifetime_max_phys_footprint_bytes"]
            + info["lifetime_max_neural_footprint_bytes"]
        )
        return float(peak_bytes) / _MIB
    if sys.platform.startswith("linux"):
        return _read_linux_proc_status_kb(pid, "VmHWM", proc_root=proc_root)
    return None


def read_pgid_footprint_mib(pgid: int) -> float:
    """Sum current physical memory footprint (MiB) across all live PIDs in ``pgid``."""
    pids = list_pgid_pids(pgid)
    if not pids:
        return 0.0
    total = 0.0
    for pid in pids:
        fp = read_pid_footprint_mib(pid)
        if fp is not None and fp > 0.0:
            total += fp
    return total


def demote_process_group(pgid: int, *, nice_level: int = 15) -> list[int]:
    """Live-demote EVERY live PID in process group ``pgid``.

    On Darwin: runs ``taskpolicy -b -p <pid>`` on every PID returned by
    ``list_pgid_pids(pgid)`` (never ``-c ... -p`` which is a silent no-op).
    Re-scans once to cover processes forked during the first pass.
    On Linux / POSIX: sets ``os.setpriority(os.PRIO_PROCESS, pid, nice_level)``.
    """
    if pgid <= 0:
        return []
    demoted: set[int] = set()
    if sys.platform == "darwin":
        tp = shutil.which("taskpolicy")
        if not tp:
            return []
        for _pass in range(2):
            pids = [p for p in list_pgid_pids(pgid) if p not in demoted]
            if not pids:
                break
            for pid in pids:
                try:
                    res = subprocess.run(
                        [tp, "-b", "-p", str(pid)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        timeout=5.0,
                    )
                    if res.returncode == 0:
                        demoted.add(pid)
                except (OSError, subprocess.SubprocessError):
                    continue
        return sorted(demoted)

    target_nice = max(-20, min(19, int(nice_level)))
    for pid in list_pgid_pids(pgid):
        try:
            os.setpriority(os.PRIO_PROCESS, pid, target_nice)
            demoted.add(pid)
        except OSError:
            continue
    return sorted(demoted)


def promote_process_group(pgid: int, *, nice_level: int = 0) -> list[int]:
    """Live-promote EVERY live PID in process group ``pgid`` back out of background mode.

    On Darwin: runs ``taskpolicy -B -p <pid>`` on every PID in ``pgid``.
    On Linux / POSIX: attempts ``os.setpriority(os.PRIO_PROCESS, pid, nice_level)``.
    """
    if pgid <= 0:
        return []
    promoted: set[int] = set()
    if sys.platform == "darwin":
        tp = shutil.which("taskpolicy")
        if not tp:
            return []
        for _pass in range(2):
            pids = [p for p in list_pgid_pids(pgid) if p not in promoted]
            if not pids:
                break
            for pid in pids:
                try:
                    res = subprocess.run(
                        [tp, "-B", "-p", str(pid)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        timeout=5.0,
                    )
                    if res.returncode == 0:
                        promoted.add(pid)
                except (OSError, subprocess.SubprocessError):
                    continue
        return sorted(promoted)

    target_nice = max(-20, min(19, int(nice_level)))
    for pid in list_pgid_pids(pgid):
        try:
            os.setpriority(os.PRIO_PROCESS, pid, target_nice)
            promoted.add(pid)
        except OSError:
            continue
    return sorted(promoted)


def pause_process_group(pgid: int) -> bool:
    """Pause process group ``pgid`` via ``SIGSTOP``.

    Callers MUST only invoke this for explicitly ``pausable=True`` CPU jobs
    (never GPU, ANE, or lock-holding workloads).
    """
    if pgid <= 0:
        raise ValueError(f"pgid must be > 0, got {pgid}")
    try:
        os.killpg(pgid, signal.SIGSTOP)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def resume_process_group(pgid: int) -> bool:
    """Resume process group ``pgid`` via ``SIGCONT``."""
    if pgid <= 0:
        raise ValueError(f"pgid must be > 0, got {pgid}")
    try:
        os.killpg(pgid, signal.SIGCONT)
        return True
    except (ProcessLookupError, PermissionError):
        return False


@runtime_checkable
class PlacementBackend(Protocol):
    """OS placement backend protocol."""

    @property
    def caps(self) -> HostPlacementCaps: ...

    def plan(self, req: PlacementRequest) -> PlacementPlan: ...

    def release_plan(self, plan: PlacementPlan) -> None: ...

    def demote_pgid(self, pgid: int) -> list[int]: ...

    def promote_pgid(self, pgid: int) -> list[int]: ...

    def pause_pgid(self, pgid: int) -> bool: ...

    def resume_pgid(self, pgid: int) -> bool: ...


class DarwinTaskpolicyPlacement:
    """Apple Silicon / macOS placement backend powered by ``taskpolicy`` and ``caffeinate``."""

    def __init__(
        self,
        caps: HostPlacementCaps | None = None,
        *,
        enable_mem_limit_hint: bool = True,
        max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
        safe_wired_limit_bytes: int | None = None,
    ) -> None:
        self._caps = caps if caps is not None else detect_host_placement_caps()
        self._enable_mem_limit_hint = bool(enable_mem_limit_hint)
        self._max_uma_fraction = float(max_uma_fraction)
        self._safe_wired_limit_bytes = _validate_optional_wired_limit(safe_wired_limit_bytes)

    @property
    def caps(self) -> HostPlacementCaps:
        return self._caps

    def plan(self, req: PlacementRequest) -> PlacementPlan:
        env_overrides = build_placement_env(
            req,
            system=self._caps.system,
            host_ram_gb=self._caps.mem_gb,
            max_uma_fraction=self._max_uma_fraction,
            safe_wired_limit_bytes=self._safe_wired_limit_bytes,
        )
        warnings: list[str] = []
        tp_flags: list[str] = []
        preexec_nice: int | None = req.nice
        effective_tier = req.core_tier

        if req.pin_cores is not None:
            warnings.append(
                "Darwin/Apple Silicon does not support hard CPU core affinity; ignoring pin_cores"
            )

        if req.core_tier in ("auto", "perf"):
            # Never emit `-c default` or `-c user-initiated` (both fail rc=64 on macOS).
            effective_tier = req.core_tier
        elif req.core_tier == "utility":
            effective_tier = "utility"
            if self._caps.has_taskpolicy:
                tp_flags.extend(["-c", "utility"])
            else:
                warnings.append("taskpolicy unavailable; falling back to nice=5 for utility tier")
                preexec_nice = 5 if preexec_nice is None else max(preexec_nice, 5)
        elif req.core_tier == "eff":
            if self._caps.eff_cores > 0:
                effective_tier = "eff"
                if self._caps.has_taskpolicy:
                    tp_flags.extend(["-c", "background"])
                else:
                    warnings.append("taskpolicy unavailable; falling back to nice=10 for eff tier")
                    preexec_nice = 10 if preexec_nice is None else max(preexec_nice, 10)
            else:
                # E-coreless chips (e.g., M5 Pro / M5 Max with eff_cores == 0):
                # avoid `-c background` and fall back cleanly to `-c utility` + nice +10.
                effective_tier = "utility"
                warnings.append(
                    "Host reports eff_cores=0 (no efficiency cores); falling back from "
                    "core_tier='eff' to 'utility' + nice=10"
                )
                if self._caps.has_taskpolicy:
                    tp_flags.extend(["-c", "utility"])
                preexec_nice = 10 if preexec_nice is None else max(preexec_nice, 10)
        elif req.core_tier == "bg":
            effective_tier = "bg"
            if self._caps.has_taskpolicy:
                tp_flags.append("-b")
            else:
                warnings.append("taskpolicy unavailable; falling back to nice=15 for bg tier")
                preexec_nice = 15 if preexec_nice is None else max(preexec_nice, 15)

        if req.io_class == "idle":
            if self._caps.has_taskpolicy:
                tp_flags.extend(["-d", "throttle"])
            else:
                warnings.append("taskpolicy unavailable; cannot apply io_class='idle' disk throttling")

        if req.mem_limit_gb is not None and self._enable_mem_limit_hint and self._caps.has_taskpolicy:
            limit_mib = max(1, int(math.ceil(req.mem_limit_gb * 1024.0)))
            tp_flags.extend(["-m", str(limit_mib), "-P", "kill"])

        argv_prefix = ["taskpolicy", *tp_flags, "--"] if tp_flags else []

        prevent_sleep = False
        if req.prevent_sleep:
            if self._caps.has_caffeinate:
                prevent_sleep = True
            else:
                warnings.append("prevent_sleep requested but caffeinate is unavailable")

        if preexec_nice is not None and preexec_nice < 0 and hasattr(os, "geteuid") and os.geteuid() != 0:
            warnings.append(
                f"Negative nice={preexec_nice} requested without root privileges; OS may reject lowering niceness"
            )

        return PlacementPlan(
            argv_prefix=argv_prefix,
            env_overrides=env_overrides,
            preexec_affinity=None,
            preexec_nice=preexec_nice,
            effective_tier=effective_tier,
            warnings=warnings,
            prevent_sleep=prevent_sleep,
        )

    def release_plan(self, plan: PlacementPlan) -> None:
        return None

    def demote_pgid(self, pgid: int) -> list[int]:
        return demote_process_group(pgid)

    def promote_pgid(self, pgid: int) -> list[int]:
        return promote_process_group(pgid)

    def pause_pgid(self, pgid: int) -> bool:
        return pause_process_group(pgid)

    def resume_pgid(self, pgid: int) -> bool:
        return resume_process_group(pgid)


class LinuxAffinityPlacement:
    """Linux placement backend with disjoint ``CoreSetAllocator``, ``nice``, and ``ionice``."""

    _TIER_DEFAULT_NICE: dict[str, int | None] = {
        "auto": None,
        "perf": None,
        "utility": 5,
        "eff": 10,
        "bg": 15,
    }

    def __init__(
        self,
        caps: HostPlacementCaps | None = None,
        *,
        allocator: CoreSetAllocator | None = None,
        available_cores: Sequence[int] | None = None,
        use_systemd_run_mem: bool = False,
        max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
        safe_wired_limit_bytes: int | None = None,
    ) -> None:
        self._caps = caps if caps is not None else detect_host_placement_caps()
        if allocator is not None:
            self._allocator = allocator
        elif available_cores is not None:
            self._allocator = CoreSetAllocator(available_cores)
        elif caps is None and hasattr(os, "sched_getaffinity"):
            self._allocator = CoreSetAllocator()
        else:
            self._allocator = CoreSetAllocator(list(range(max(1, self._caps.cpu_cores))))
        self._use_systemd_run_mem = bool(use_systemd_run_mem)
        self._max_uma_fraction = float(max_uma_fraction)
        self._safe_wired_limit_bytes = _validate_optional_wired_limit(safe_wired_limit_bytes)

    @property
    def caps(self) -> HostPlacementCaps:
        return self._caps

    @property
    def allocator(self) -> CoreSetAllocator:
        return self._allocator

    def plan(self, req: PlacementRequest) -> PlacementPlan:
        env_overrides = build_placement_env(
            req,
            system=self._caps.system,
            host_ram_gb=self._caps.mem_gb,
            max_uma_fraction=self._max_uma_fraction,
            safe_wired_limit_bytes=self._safe_wired_limit_bytes,
        )
        warnings: list[str] = []
        argv_prefix: list[str] = []

        assigned_cores, alloc_warnings = self._allocator.allocate(
            req.cpu_cores,
            pin_cores=req.pin_cores,
        )
        warnings.extend(alloc_warnings)

        if req.nice is not None:
            preexec_nice: int | None = max(-20, min(19, req.nice))
        else:
            preexec_nice = self._TIER_DEFAULT_NICE[req.core_tier]

        if req.mem_limit_gb is not None and self._use_systemd_run_mem:
            if self._caps.has_systemd_run:
                mem_bytes = max(1024 * 1024, int(round(req.mem_limit_gb * 1024 * 1024 * 1024)))
                argv_prefix.extend(
                    ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryHigh={mem_bytes}", "--"]
                )
            else:
                warnings.append("systemd-run unavailable; relying on PGID RSS watchdog for mem_limit_gb")

        if req.io_class == "idle":
            if self._caps.has_ionice:
                argv_prefix.extend(["ionice", "-c", "3"])
            else:
                warnings.append("ionice unavailable; cannot apply io_class='idle'")

        if req.prevent_sleep:
            warnings.append("prevent_sleep is only supported on macOS via caffeinate; ignoring on Linux")

        if preexec_nice is not None and preexec_nice < 0 and hasattr(os, "geteuid") and os.geteuid() != 0:
            warnings.append(
                f"Negative nice={preexec_nice} requested without root privileges; OS may reject lowering niceness"
            )

        return PlacementPlan(
            argv_prefix=argv_prefix,
            env_overrides=env_overrides,
            preexec_affinity=assigned_cores,
            preexec_nice=preexec_nice,
            effective_tier=req.core_tier,
            warnings=warnings,
            prevent_sleep=False,
        )

    def release_plan(self, plan: PlacementPlan) -> None:
        self._allocator.release(plan.preexec_affinity)

    def demote_pgid(self, pgid: int) -> list[int]:
        return demote_process_group(pgid, nice_level=15)

    def promote_pgid(self, pgid: int) -> list[int]:
        return promote_process_group(pgid, nice_level=0)

    def pause_pgid(self, pgid: int) -> bool:
        return pause_process_group(pgid)

    def resume_pgid(self, pgid: int) -> bool:
        return resume_process_group(pgid)


class NoopPlacement:
    """Fallback placement backend injecting thread env vars without OS-specific wrappers."""

    def __init__(
        self,
        caps: HostPlacementCaps | None = None,
        *,
        max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
        safe_wired_limit_bytes: int | None = None,
    ) -> None:
        self._caps = caps if caps is not None else detect_host_placement_caps()
        self._max_uma_fraction = float(max_uma_fraction)
        self._safe_wired_limit_bytes = _validate_optional_wired_limit(safe_wired_limit_bytes)

    @property
    def caps(self) -> HostPlacementCaps:
        return self._caps

    def plan(self, req: PlacementRequest) -> PlacementPlan:
        warnings: list[str] = []
        if req.prevent_sleep:
            warnings.append("prevent_sleep is not supported by NoopPlacement")
        return PlacementPlan(
            argv_prefix=[],
            env_overrides=build_placement_env(
                req,
                system=self._caps.system,
                host_ram_gb=self._caps.mem_gb,
                max_uma_fraction=self._max_uma_fraction,
                safe_wired_limit_bytes=self._safe_wired_limit_bytes,
            ),
            preexec_affinity=None,
            preexec_nice=req.nice,
            effective_tier=req.core_tier,
            warnings=warnings,
            prevent_sleep=False,
        )

    def release_plan(self, plan: PlacementPlan) -> None:
        return None

    def demote_pgid(self, pgid: int) -> list[int]:
        return demote_process_group(pgid)

    def promote_pgid(self, pgid: int) -> list[int]:
        return promote_process_group(pgid)

    def pause_pgid(self, pgid: int) -> bool:
        return pause_process_group(pgid)

    def resume_pgid(self, pgid: int) -> bool:
        return resume_process_group(pgid)


def create_placement_backend(
    caps: HostPlacementCaps | None = None,
    *,
    enable_mem_limit_hint: bool = True,
    allocator: CoreSetAllocator | None = None,
    available_cores: Sequence[int] | None = None,
    use_systemd_run_mem: bool = False,
    max_uma_fraction: float = DEFAULT_MAX_UMA_FRACTION,
    safe_wired_limit_bytes: int | None = None,
) -> PlacementBackend:
    """Instantiate the appropriate ``PlacementBackend`` for ``caps`` (or current host)."""
    resolved = caps if caps is not None else detect_host_placement_caps()
    if resolved.system == "Darwin":
        return DarwinTaskpolicyPlacement(
            resolved,
            enable_mem_limit_hint=enable_mem_limit_hint,
            max_uma_fraction=max_uma_fraction,
            safe_wired_limit_bytes=safe_wired_limit_bytes,
        )
    if resolved.system == "Linux":
        if (
            caps is None
            and allocator is None
            and available_cores is None
            and hasattr(os, "sched_getaffinity")
        ):
            allocator = CoreSetAllocator()
        return LinuxAffinityPlacement(
            resolved,
            allocator=allocator,
            available_cores=available_cores,
            use_systemd_run_mem=use_systemd_run_mem,
            max_uma_fraction=max_uma_fraction,
            safe_wired_limit_bytes=safe_wired_limit_bytes,
        )
    return NoopPlacement(
        resolved,
        max_uma_fraction=max_uma_fraction,
        safe_wired_limit_bytes=safe_wired_limit_bytes,
    )


__all__ = [
    "CoreSetAllocator",
    "DEFAULT_MAX_UMA_FRACTION",
    "DVFS_PREWARM_ENV",
    "DarwinTaskpolicyPlacement",
    "HostPlacementCaps",
    "LinuxAffinityPlacement",
    "NoopPlacement",
    "PlacementBackend",
    "PlacementDecision",
    "PlacementPlan",
    "PlacementRequest",
    "SAFE_WIRED_LIMIT_BYTES_ENV",
    "THREAD_ENV_KEYS",
    "TOKENIZERS_PARALLELISM_ENV",
    "VALID_CORE_TIERS",
    "VALID_IO_CLASSES",
    "build_child_env",
    "build_placement_env",
    "compute_safe_wired_limit_bytes",
    "create_placement_backend",
    "demote_process_group",
    "detect_host_placement_caps",
    "list_pgid_pids",
    "pause_process_group",
    "promote_process_group",
    "read_darwin_pid_rusage",
    "read_pgid_footprint_mib",
    "read_pid_footprint_mib",
    "read_pid_lifetime_max_footprint_mib",
    "resume_process_group",
]
