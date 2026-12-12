"""Apple Silicon benchmark hygiene, contention checks, wired limits, ABBA harness, and MLX dtype guards."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import ctypes
from dataclasses import dataclass
import gc
import json
import math
import numbers
import os
from pathlib import Path
import platform
import re
import resource
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import warnings

import numpy as np

from . import worker_hooks as _worker_hooks
from .paths import artifact_completeness_score, resolve_git_worktree_primary_root
from .agx_telemetry import (
    AgxTelemetryWindow,
    gpu_dvfs_prewarm,
    read_agx_performance_stats,
    read_pmset_power_mode,
    warm_agx_telemetry,
)
from .hw_check import (
    SUPPORTED_APPLE_SILICON_PROFILES,
    host_phys_memory_bytes,
    probe_host_hardware,
    supports_apple10_nax,
    supports_metal4_bf16,
)

_RUSAGE_INFO_V4 = 4
_RUSAGE_INFO_V4_SIZE = 296
_RUSAGE_INFO_V6 = 6
_RUSAGE_INFO_V6_SIZE = 464
_RESIDENT_SIZE_OFFSET = 64
_PHYS_FOOTPRINT_OFFSET = 72
_LIFETIME_MAX_FOOTPRINT_OFFSET = 240
_NEURAL_FOOTPRINT_V6_OFFSET = 368
_LIFETIME_MAX_NEURAL_FOOTPRINT_V6_OFFSET = 376

# Public macOS Mach / POSIX VM constants (verified against arm64 Darwin SDK headers; zero private SPIs).
_TASK_VM_INFO = 22
_TASK_VM_INFO_COUNT = 93
_TVMI_INTERNAL_OFFSET = 48
_TVMI_EXTERNAL_OFFSET = 64
_TVMI_COMPRESSED_OFFSET = 120
_TVMI_PHYS_FOOTPRINT_OFFSET = 144
_TVMI_NEURAL_FOOTPRINT_OFFSET = 304
_TVMI_NEURAL_NOFOOTPRINT_OFFSET = 320
_TVMI_NEURAL_NOFOOTPRINT_TOTAL_OFFSET = 356

_VM_REGION_SUBMAP_INFO_COUNT_64 = 21
_VRS_PAGES_RESIDENT_OFFSET = 24
_VRS_EXTERNAL_PAGER_OFFSET = 46
_VRS_SHARE_MODE_OFFSET = 47
_VRS_IS_SUBMAP_OFFSET = 48
_VRS_OBJECT_ID_FULL_OFFSET = 68
_SM_SHARED = 4
_SM_TRUESHARED = 5
_SM_SHARED_ALIASED = 7
_SHARED_REGION_BASE_ARM64 = 0x180000000
_SHARED_REGION_SIZE_ARM64 = 0xE40000000
_SHARED_REGION_BASE_X86_64 = 0x7FF800000000
_SHARED_REGION_SIZE_X86_64 = 0x80000000
_MS_SYNC = 0x0010
_MS_INVALIDATE = 0x0002
_PROC_PIDPATHINFO_MAXSIZE = 4096

ANE_DAEMON_PROCESS_NAMES: frozenset[str] = frozenset(
    {"aned", "ANECompilerService", "ANELargeModelCompilerService"}
)
DEFAULT_METAL_TRIP_FRACTION: float = 0.98
DEFAULT_PAST_ARM_MARGIN: float = 0.02
DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER: float = 1.05
SUSPECT_DCE_OR_CACHE_HIT_CODE: str = "SUSPECT_DCE_OR_CACHE_HIT"

# Conservative per-chip L2/SLC cache thresholds (bytes) for out-of-cache DRAM BW sanity checks.
# Working sets strictly larger than these bounds cannot stay fully cache-resident on Apple Silicon.
_CHIP_L2_SLC_BYTES: dict[str, int] = {
    "M4": 16 * 1024 * 1024,
    "M4 Pro": 24 * 1024 * 1024,
    "M4 Max": 48 * 1024 * 1024,
    "M5": 16 * 1024 * 1024,
    "M5 Pro": 24 * 1024 * 1024,
    "M5 Max": 48 * 1024 * 1024,
}
_LOW_BIN_MAX_ROOFLINE: dict[str, tuple[float, int]] = {
    "M4 Max": (410.0, 36 * 1024 * 1024),
    "M5 Max": (460.0, 36 * 1024 * 1024),
}
_DEFAULT_FALLBACK_L2_SLC_BYTES: int = 24 * 1024 * 1024
_ROOFLINE_BW_METRIC_KEYS: tuple[str, ...] = (
    "gb_s",
    "gbps",
    "effective_gb_s",
    "effective_gbps",
    "dram_gb_s",
    "dram_gbps",
    "bw_gb_s",
    "bw_gbps",
    "read_gb_s",
    "read_gbps",
    "base_gb_s",
    "base_gbps",
    "cand_gb_s",
    "cand_gbps",
)
_HOST_DRAM_ROOFLINE_CACHE: tuple[float | None, int | None] | None = None
_APPLE_SILICON_MATCH_ORDER: tuple[str, ...] = (
    "Apple M5 Max",
    "Apple M5 Pro",
    "Apple M5",
    "Apple M4 Max",
    "Apple M4 Pro",
    "Apple M4",
)
_APPLE_SILICON_BRAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        name,
        re.compile(
            rf"(?<![a-z0-9]){re.escape(name.lower())}(?![a-z0-9])(?!\s+(?:pro|max|ultra|extreme)\b)",
            re.IGNORECASE,
        ),
    )
    for name in _APPLE_SILICON_MATCH_ORDER
)

_LIBPROC_CACHE: Any = None
_LIBSYSTEM_CACHE: Any = None
_MACH_TASK_SELF_CACHE: int | None = None


def _load_libproc() -> Any:
    global _LIBPROC_CACHE
    if _LIBPROC_CACHE is None:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.proc_listallpids.restype = ctypes.c_int
        lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        lib.proc_pidpath.restype = ctypes.c_int
        lib.proc_regionfilename.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint32]
        lib.proc_regionfilename.restype = ctypes.c_int
        _LIBPROC_CACHE = lib
    return _LIBPROC_CACHE


def _load_libsystem() -> tuple[Any, int]:
    global _LIBSYSTEM_CACHE, _MACH_TASK_SELF_CACHE
    if _LIBSYSTEM_CACHE is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.task_info.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.task_info.restype = ctypes.c_int
        lib.mach_vm_region_recurse.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.mach_vm_region_recurse.restype = ctypes.c_int
        lib.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.msync.restype = ctypes.c_int
        _MACH_TASK_SELF_CACHE = int(ctypes.c_uint32.in_dll(lib, "mach_task_self_").value)
        _LIBSYSTEM_CACHE = lib
    assert _MACH_TASK_SELF_CACHE is not None
    return _LIBSYSTEM_CACHE, _MACH_TASK_SELF_CACHE


def get_unified_memory_footprint(pid: int | None = None) -> dict[str, float | int]:
    """Read current & lifetime-peak OS physical footprint (dirty/anonymous CPU + Metal/IOSurface) on macOS.

    Uses ``proc_pid_rusage(..., RUSAGE_INFO_V4)`` from ``/usr/lib/libproc.dylib``.
    Note: ``ri_phys_footprint`` reflects dirty/anonymous CPU, Metal, and IOSurface allocations
    but **excludes** clean file-backed ``mmap`` pages (e.g. ``MappedEmbedding`` weights),
    ``task_vm_info.ledger_tag_neural_nofootprint``, and out-of-process ANE daemons
    (``aned`` / ``ANECompilerService`` / ``ANELargeModelCompilerService``). Use
    ``probe_four_bucket_memory()`` or ``FourBucketMemoryProbe`` when full 4-bucket accounting
    is needed. Falls back cleanly to ``ru_maxrss`` on non-Darwin platforms.
    """
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    is_darwin = platform.system() == "Darwin"
    rss_bytes = int(ru_self.ru_maxrss) if is_darwin else int(ru_self.ru_maxrss) * 1024
    if not is_darwin:
        return {
            "phys_footprint_bytes": rss_bytes,
            "lifetime_max_phys_footprint_bytes": rss_bytes,
            "rss_bytes": rss_bytes,
            "phys_footprint_gb": rss_bytes / 1e9,
            "peak_footprint_gb": rss_bytes / 1e9,
        }

    buf = ctypes.create_string_buffer(512)
    target_pid = os.getpid() if pid is None else int(pid)
    rc = _load_libproc().proc_pid_rusage(target_pid, _RUSAGE_INFO_V4, ctypes.byref(buf))
    if rc != 0:
        raise OSError(f"proc_pid_rusage failed for pid={target_pid} (rc={rc})")

    phys_now = int.from_bytes(buf.raw[_PHYS_FOOTPRINT_OFFSET : _PHYS_FOOTPRINT_OFFSET + 8], "little")
    phys_peak = int.from_bytes(
        buf.raw[_LIFETIME_MAX_FOOTPRINT_OFFSET : _LIFETIME_MAX_FOOTPRINT_OFFSET + 8], "little"
    )
    return {
        "phys_footprint_bytes": phys_now,
        "lifetime_max_phys_footprint_bytes": phys_peak,
        "rss_bytes": rss_bytes,
        "phys_footprint_gb": phys_now / 1e9,
        "peak_footprint_gb": phys_peak / 1e9,
    }


def peak_footprint_gb(pid: int | None = None) -> float:
    """Return process lifetime-max unified-memory physical footprint in decimal GB."""
    return float(get_unified_memory_footprint(pid=pid)["peak_footprint_gb"])


def _normalize_model_prefixes(model_directories: Sequence[str | Path] | None) -> tuple[str, ...]:
    if not model_directories:
        return ()
    out: list[str] = []
    for raw in model_directories:
        rp = os.path.realpath(os.fspath(raw))
        if os.path.isfile(rp):
            out.append(rp)
        else:
            out.append(rp.rstrip("/") + "/")
    return tuple(dict.fromkeys(out))


def _path_matches_prefixes(path: str, prefixes: Sequence[str]) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in prefixes)


def probe_task_vm_info() -> dict[str, int | bool]:
    """Read current task VM ledger stats via public Mach ``task_info(..., TASK_VM_INFO)``.

    Exposes ``phys_footprint_bytes``, clean file-backed ``external_bytes``, and
    ``ledger_tag_neural_nofootprint_bytes`` without using any private SPIs.
    """
    if platform.system() != "Darwin":
        return {
            "available": False,
            "phys_footprint_bytes": 0,
            "internal_bytes": 0,
            "external_bytes": 0,
            "compressed_bytes": 0,
            "ledger_tag_neural_footprint_bytes": 0,
            "ledger_tag_neural_nofootprint_bytes": 0,
            "ledger_tag_neural_nofootprint_total_bytes": 0,
        }

    lib, task_self = _load_libsystem()
    buf = ctypes.create_string_buffer(512)
    cnt = ctypes.c_uint32(_TASK_VM_INFO_COUNT)
    kr = int(lib.task_info(task_self, _TASK_VM_INFO, ctypes.byref(buf), ctypes.byref(cnt)))
    if kr != 0:
        raise OSError(f"task_info(TASK_VM_INFO) failed (kr={kr})")

    filled_bytes = int(cnt.value) * 4

    def _u64(off: int) -> int:
        if filled_bytes < off + 8:
            return 0
        return int.from_bytes(buf.raw[off : off + 8], "little", signed=False)

    def _i64(off: int) -> int:
        if filled_bytes < off + 8:
            return 0
        return int.from_bytes(buf.raw[off : off + 8], "little", signed=True)

    return {
        "available": True,
        "phys_footprint_bytes": _u64(_TVMI_PHYS_FOOTPRINT_OFFSET),
        "internal_bytes": _u64(_TVMI_INTERNAL_OFFSET),
        "external_bytes": _u64(_TVMI_EXTERNAL_OFFSET),
        "compressed_bytes": _u64(_TVMI_COMPRESSED_OFFSET),
        "ledger_tag_neural_footprint_bytes": _i64(_TVMI_NEURAL_FOOTPRINT_OFFSET),
        "ledger_tag_neural_nofootprint_bytes": _i64(_TVMI_NEURAL_NOFOOTPRINT_OFFSET),
        "ledger_tag_neural_nofootprint_total_bytes": _i64(_TVMI_NEURAL_NOFOOTPRINT_TOTAL_OFFSET),
    }


def _iter_darwin_vm_regions() -> Iterator[tuple[int, int, int, int, int, int]]:
    """Yield `(address, size, pages_resident, external_pager, share_mode, object_id_full)` for non-submap VM regions."""
    lib, task_self = _load_libsystem()
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    shared_base = _SHARED_REGION_BASE_ARM64 if is_arm64 else _SHARED_REGION_BASE_X86_64
    shared_end = shared_base + (_SHARED_REGION_SIZE_ARM64 if is_arm64 else _SHARED_REGION_SIZE_X86_64)

    addr = ctypes.c_uint64(0)
    size = ctypes.c_uint64(0)
    depth = ctypes.c_uint32(0)
    rbuf = ctypes.create_string_buffer(128)
    while True:
        rcnt = ctypes.c_uint32(_VM_REGION_SUBMAP_INFO_COUNT_64)
        kr = int(
            lib.mach_vm_region_recurse(
                task_self,
                ctypes.byref(addr),
                ctypes.byref(size),
                ctypes.byref(depth),
                ctypes.byref(rbuf),
                ctypes.byref(rcnt),
            )
        )
        if kr != 0:
            break
        cur_addr = int(addr.value)
        cur_size = int(size.value)
        if cur_size <= 0 or (cur_addr + cur_size) <= cur_addr:
            break
        addr.value = cur_addr + cur_size

        is_submap = int.from_bytes(rbuf.raw[_VRS_IS_SUBMAP_OFFSET : _VRS_IS_SUBMAP_OFFSET + 4], "little")
        if is_submap != 0 or (shared_base <= cur_addr < shared_end):
            continue

        pages_resident = int.from_bytes(
            rbuf.raw[_VRS_PAGES_RESIDENT_OFFSET : _VRS_PAGES_RESIDENT_OFFSET + 4], "little"
        )
        external_pager = int(rbuf.raw[_VRS_EXTERNAL_PAGER_OFFSET])
        share_mode = int(rbuf.raw[_VRS_SHARE_MODE_OFFSET])
        object_id_full = int.from_bytes(
            rbuf.raw[_VRS_OBJECT_ID_FULL_OFFSET : _VRS_OBJECT_ID_FULL_OFFSET + 8], "little"
        )
        yield (cur_addr, cur_size, pages_resident, external_pager, share_mode, object_id_full)


def probe_mapped_files(model_directories: Sequence[str | Path] | None = None) -> dict[str, Any]:
    """Walk this process's VM regions to measure resident clean file-backed ``mmap`` pages.

    Skips submaps and the dyld shared cache region, deduplicates shared mappings by
    ``object_id_full``, and optionally partitions resident bytes into ``model_bytes``
    (under ``model_directories``) vs ``shared_bytes`` (framework/code).
    """
    prefixes = _normalize_model_prefixes(model_directories)
    if platform.system() != "Darwin":
        return {
            "available": False,
            "total_bytes": 0,
            "model_bytes": 0,
            "shared_bytes": 0,
            "resident_by_path": {},
            "model_directories": list(prefixes),
        }

    libproc = _load_libproc()
    pid = os.getpid()
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    path_buf = ctypes.create_string_buffer(_PROC_PIDPATHINFO_MAXSIZE)
    seen_shared_objects: set[int] = set()
    resident_by_path: dict[str, int] = {}

    for cur_addr, _cur_size, pages_resident, external_pager, share_mode, object_id_full in _iter_darwin_vm_regions():
        if share_mode in (_SM_SHARED, _SM_TRUESHARED, _SM_SHARED_ALIASED):
            if object_id_full in seen_shared_objects:
                continue
            seen_shared_objects.add(object_id_full)
        if external_pager == 0 or pages_resident <= 0:
            continue
        resident_bytes = pages_resident * page_size
        nlen = int(libproc.proc_regionfilename(pid, cur_addr, path_buf, _PROC_PIDPATHINFO_MAXSIZE))
        path_str = path_buf.value.decode("utf-8", errors="ignore") if nlen > 0 else "(unnamed file)"
        resident_by_path[path_str] = resident_by_path.get(path_str, 0) + resident_bytes

    total_bytes = sum(resident_by_path.values())
    if prefixes:
        model_bytes = sum(v for k, v in resident_by_path.items() if _path_matches_prefixes(k, prefixes))
        shared_bytes = total_bytes - model_bytes
    else:
        model_bytes = 0
        shared_bytes = total_bytes

    return {
        "available": True,
        "total_bytes": total_bytes,
        "model_bytes": model_bytes,
        "shared_bytes": shared_bytes,
        "resident_by_path": resident_by_path,
        "model_directories": list(prefixes),
    }


def evict_mapped_files(model_directories: Sequence[str | Path]) -> dict[str, int | bool]:
    """Drop clean resident page-cache pages for mapped files under ``model_directories`` via ``msync``.

    Uses POSIX ``msync(addr, size, MS_SYNC | MS_INVALIDATE)`` so dirty pages are written back
    before clean pages are invalidated (pages wired by Metal/GPU drivers stay resident).
    """
    prefixes = _normalize_model_prefixes(model_directories)
    if platform.system() != "Darwin" or not prefixes:
        return {
            "available": platform.system() == "Darwin",
            "regions_evicted": 0,
            "bytes_requested": 0,
            "failed_regions": 0,
        }

    libsys, _ = _load_libsystem()
    libproc = _load_libproc()
    pid = os.getpid()
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    path_buf = ctypes.create_string_buffer(_PROC_PIDPATHINFO_MAXSIZE)
    regions_evicted = 0
    bytes_requested = 0
    failed_regions = 0

    for cur_addr, cur_size, pages_resident, external_pager, _share_mode, _obj_id in _iter_darwin_vm_regions():
        if external_pager == 0 or pages_resident <= 0:
            continue
        nlen = int(libproc.proc_regionfilename(pid, cur_addr, path_buf, _PROC_PIDPATHINFO_MAXSIZE))
        if nlen <= 0:
            continue
        path_str = path_buf.value.decode("utf-8", errors="ignore")
        if not _path_matches_prefixes(path_str, prefixes):
            continue
        rc = int(libsys.msync(ctypes.c_void_p(cur_addr), ctypes.c_size_t(cur_size), _MS_SYNC | _MS_INVALIDATE))
        if rc == 0:
            regions_evicted += 1
            bytes_requested += pages_resident * page_size
        else:
            failed_regions += 1

    return {
        "available": True,
        "regions_evicted": regions_evicted,
        "bytes_requested": bytes_requested,
        "failed_regions": failed_regions,
    }


def read_process_rusage_v6(pid: int) -> dict[str, int] | None:
    """Read ``RUSAGE_INFO_V6`` RSS, physical footprint, and neural footprint for ``pid``, or ``None`` if unreadable."""
    if platform.system() != "Darwin":
        return None
    buf = ctypes.create_string_buffer(512)
    rc = int(_load_libproc().proc_pid_rusage(int(pid), _RUSAGE_INFO_V6, ctypes.byref(buf)))
    if rc != 0:
        return None
    return {
        "pid": int(pid),
        "rss_bytes": int.from_bytes(buf.raw[_RESIDENT_SIZE_OFFSET : _RESIDENT_SIZE_OFFSET + 8], "little"),
        "phys_footprint_bytes": int.from_bytes(buf.raw[_PHYS_FOOTPRINT_OFFSET : _PHYS_FOOTPRINT_OFFSET + 8], "little"),
        "lifetime_max_phys_footprint_bytes": int.from_bytes(
            buf.raw[_LIFETIME_MAX_FOOTPRINT_OFFSET : _LIFETIME_MAX_FOOTPRINT_OFFSET + 8], "little"
        ),
        "neural_footprint_bytes": int.from_bytes(
            buf.raw[_NEURAL_FOOTPRINT_V6_OFFSET : _NEURAL_FOOTPRINT_V6_OFFSET + 8], "little"
        ),
        "lifetime_max_neural_footprint_bytes": int.from_bytes(
            buf.raw[_LIFETIME_MAX_NEURAL_FOOTPRINT_V6_OFFSET : _LIFETIME_MAX_NEURAL_FOOTPRINT_V6_OFFSET + 8],
            "little",
        ),
    }


def _scan_processes_rusage_v6(
    names: frozenset[str],
    *,
    excluded_pids: frozenset[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan matching executable basenames via ``libproc``; return ``(readable_readings, inaccessible_pids)``."""
    if platform.system() != "Darwin":
        return [], []
    libproc = _load_libproc()
    excluded = excluded_pids if excluded_pids is not None else frozenset({os.getpid()})
    cap = max(64, int(libproc.proc_listallpids(None, 0)) + 64)
    pid_arr = (ctypes.c_int * cap)()
    cnt = int(libproc.proc_listallpids(pid_arr, ctypes.sizeof(pid_arr)))
    path_buf = ctypes.create_string_buffer(_PROC_PIDPATHINFO_MAXSIZE)

    readable: list[dict[str, Any]] = []
    inaccessible: list[dict[str, Any]] = []
    for idx in range(max(0, min(cnt, cap))):
        pid = int(pid_arr[idx])
        if pid <= 0 or pid in excluded:
            continue
        if int(libproc.proc_pidpath(pid, path_buf, _PROC_PIDPATHINFO_MAXSIZE)) <= 0:
            continue
        proc_name = os.path.basename(path_buf.value.decode("utf-8", errors="ignore"))
        if proc_name not in names:
            continue
        ru = read_process_rusage_v6(pid)
        if ru is None:
            inaccessible.append({"pid": pid, "name": proc_name})
        else:
            readable.append(
                {
                    "pid": pid,
                    "name": proc_name,
                    "footprint_bytes": int(ru["phys_footprint_bytes"]),
                    "rss_bytes": int(ru["rss_bytes"]),
                    "neural_footprint_bytes": int(ru["neural_footprint_bytes"]),
                }
            )
    return readable, inaccessible


class AneDaemonMemoryProbe:
    """Track ``RUSAGE_INFO_V6`` RSS & footprint deltas for out-of-process ANE daemons.

    Watches ``aned``, ``ANECompilerService``, and ``ANELargeModelCompilerService`` by default.
    Without root privileges, macOS returns ``EPERM`` for root-owned services; those PIDs are
    reported explicitly under ``inaccessible_pids`` with ``permission_limited=True``.
    """

    def __init__(
        self,
        names: Sequence[str] = tuple(sorted(ANE_DAEMON_PROCESS_NAMES)),
        *,
        reader: Callable[[frozenset[str]], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.names: frozenset[str] = frozenset(str(n) for n in names)
        self._reader = reader or (lambda ns: _scan_processes_rusage_v6(ns))
        init_readings, init_inacc = self._reader(self.names)
        self._baseline_footprint: dict[int, int] = {int(r["pid"]): int(r["footprint_bytes"]) for r in init_readings}
        self._baseline_rss: dict[int, int] = {int(r["pid"]): int(r["rss_bytes"]) for r in init_readings}
        self._initial_inaccessible = list(init_inacc)

    def poll(self) -> dict[str, Any]:
        """Sample watched daemons and return current totals plus positive growth above baseline."""
        readings, inaccessible = self._reader(self.names)
        procs: list[dict[str, Any]] = []
        tot_fp = 0
        tot_rss = 0
        tot_fp_delta = 0
        tot_rss_delta = 0
        for r in readings:
            pid = int(r["pid"])
            fp = int(r["footprint_bytes"])
            rss = int(r["rss_bytes"])
            fp_base = self._baseline_footprint.get(pid, 0)
            rss_base = self._baseline_rss.get(pid, 0)
            fp_delta = max(0, fp - fp_base)
            rss_delta = max(0, rss - rss_base)
            tot_fp += fp
            tot_rss += rss
            tot_fp_delta += fp_delta
            tot_rss_delta += rss_delta
            procs.append(
                {
                    "pid": pid,
                    "name": str(r["name"]),
                    "footprint_bytes": fp,
                    "rss_bytes": rss,
                    "footprint_delta_bytes": fp_delta,
                    "rss_delta_bytes": rss_delta,
                }
            )
        return {
            "processes": procs,
            "total_footprint_bytes": tot_fp,
            "total_rss_bytes": tot_rss,
            "total_footprint_delta_bytes": tot_fp_delta,
            "total_rss_delta_bytes": tot_rss_delta,
            "inaccessible_pids": inaccessible,
            "permission_limited": bool(inaccessible),
        }


class FourBucketMemoryProbe:
    """Opt-in, zero-private-SPI 4-bucket macOS unified-memory probe.

    Captures:
      1. ``phys_footprint``: process dirty/anonymous CPU + Metal/IOSurface (``RUSAGE_INFO_V4``).
      2. ``neural_nofootprint``: ``task_vm_info.ledger_tag_neural_nofootprint`` (plus ``external``).
      3. ``mapped_files``: clean file-backed ``mmap`` resident pages (optional ``MS_SYNC|MS_INVALIDATE`` eviction).
      4. ``ane_daemons``: ``RUSAGE_INFO_V6`` RSS & footprint deltas for ``aned`` / ``ANECompilerService`` / ``ANELargeModelCompilerService``.
    """

    def __init__(
        self,
        *,
        model_directories: Sequence[str | Path] | None = None,
        daemon_names: Sequence[str] = tuple(sorted(ANE_DAEMON_PROCESS_NAMES)),
        daemon_reader: Callable[[frozenset[str]], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
        evict_baseline: bool = False,
    ) -> None:
        self.model_directories = _normalize_model_prefixes(model_directories)
        self._daemon_probe = AneDaemonMemoryProbe(names=daemon_names, reader=daemon_reader)
        if evict_baseline and self.model_directories:
            evict_mapped_files(self.model_directories)
        self.baseline = self.snapshot(evict_mapped=False)

    def snapshot(self, *, evict_mapped: bool = False) -> dict[str, Any]:
        """Capture all 4 memory buckets (optionally evicting clean model page-cache pages first)."""
        evict_stats: dict[str, int | bool] | None = None
        if evict_mapped and self.model_directories:
            evict_stats = evict_mapped_files(self.model_directories)

        fp = get_unified_memory_footprint()
        vm = probe_task_vm_info()
        mapped = probe_mapped_files(self.model_directories or None)
        daemons = self._daemon_probe.poll()
        rusage_v6 = read_process_rusage_v6(os.getpid())

        phys_b = int(fp["phys_footprint_bytes"])
        neural_nf_b = max(0, int(vm["ledger_tag_neural_nofootprint_bytes"]))
        model_map_b = int(mapped["model_bytes"])
        all_map_b = int(mapped["total_bytes"])
        daemon_delta_b = int(daemons["total_footprint_delta_bytes"])

        peak_phys_b = max(
            int(fp.get("lifetime_max_phys_footprint_bytes", phys_b)),
            int(rusage_v6["lifetime_max_phys_footprint_bytes"]) if rusage_v6 is not None else 0,
        )
        peak_neural_b = max(
            neural_nf_b,
            int(rusage_v6["lifetime_max_neural_footprint_bytes"]) if rusage_v6 is not None else 0,
        )

        combined_model_b = phys_b + neural_nf_b + model_map_b + daemon_delta_b
        combined_all_b = phys_b + neural_nf_b + all_map_b + daemon_delta_b
        # Lifetime-max phys_footprint already captures mapped pages when they were resident at peak,
        # so do not double-count current clean mapped_files onto lifetime_max_phys_footprint_bytes.
        peak_combined_model_b = max(combined_model_b, peak_phys_b + peak_neural_b)

        return {
            "phys_footprint": fp,
            "task_vm_info": vm,
            "mapped_files": {
                "available": mapped["available"],
                "total_bytes": all_map_b,
                "model_bytes": model_map_b,
                "shared_bytes": int(mapped["shared_bytes"]),
                "file_count": len(mapped["resident_by_path"]),
                "model_directories": mapped["model_directories"],
                "eviction": evict_stats,
            },
            "ane_daemons": daemons,
            "peak_footprint_gb": round(peak_phys_b / 1e9, 4),
            "combined_with_model_mapped_bytes": combined_model_b,
            "combined_with_all_mapped_bytes": combined_all_b,
            "combined_with_model_mapped_gb": round(combined_model_b / 1e9, 4),
            "combined_with_all_mapped_gb": round(combined_all_b / 1e9, 4),
            "peak_combined_with_model_mapped_bytes": peak_combined_model_b,
            "peak_combined_with_model_mapped_gb": round(peak_combined_model_b / 1e9, 4),
        }

    def delta(self, *, evict_mapped: bool = False) -> dict[str, Any]:
        """Take a current 4-bucket snapshot and report deltas against baseline."""
        cur = self.snapshot(evict_mapped=evict_mapped)
        base = self.baseline
        phys_delta = int(cur["phys_footprint"]["phys_footprint_bytes"]) - int(
            base["phys_footprint"]["phys_footprint_bytes"]
        )
        neural_delta = int(cur["task_vm_info"]["ledger_tag_neural_nofootprint_bytes"]) - int(
            base["task_vm_info"]["ledger_tag_neural_nofootprint_bytes"]
        )
        model_map_delta = int(cur["mapped_files"]["model_bytes"]) - int(base["mapped_files"]["model_bytes"])
        all_map_delta = int(cur["mapped_files"]["total_bytes"]) - int(base["mapped_files"]["total_bytes"])
        daemon_fp_delta = int(cur["ane_daemons"]["total_footprint_delta_bytes"])
        daemon_rss_delta = int(cur["ane_daemons"]["total_rss_delta_bytes"])
        return {
            "current": cur,
            "deltas": {
                "phys_footprint_delta_bytes": phys_delta,
                "neural_nofootprint_delta_bytes": neural_delta,
                "model_mapped_delta_bytes": model_map_delta,
                "all_mapped_delta_bytes": all_map_delta,
                "ane_daemon_footprint_delta_bytes": daemon_fp_delta,
                "ane_daemon_rss_delta_bytes": daemon_rss_delta,
            },
        }


def probe_four_bucket_memory(
    *,
    model_directories: Sequence[str | Path] | None = None,
    evict_mapped: bool = False,
) -> dict[str, Any]:
    """One-shot opt-in 4-bucket memory snapshot (``phys_footprint``, ``task_vm_info``, ``mapped_files``, ``ane_daemons``)."""
    probe = FourBucketMemoryProbe(model_directories=model_directories, evict_baseline=False)
    return probe.snapshot(evict_mapped=evict_mapped)


@dataclass(frozen=True)
class DeviceMemorySnapshot:
    """Point-in-time Metal working-set and process resident memory snapshot."""

    allocated_bytes: int
    recommended_bytes: int
    footprint_bytes: int
    mapped_bytes: int = 0

    @property
    def resident_bytes(self) -> int:
        return int(self.footprint_bytes) + int(self.mapped_bytes)

    @property
    def allocated_fraction(self) -> float:
        return (float(self.allocated_bytes) / float(self.recommended_bytes)) if self.recommended_bytes > 0 else 0.0

    @property
    def resident_fraction(self) -> float:
        return (float(self.resident_bytes) / float(self.recommended_bytes)) if self.recommended_bytes > 0 else 0.0

    def format_summary(self) -> str:
        gib = 1024.0**3
        return (
            f"Metal {self.allocated_bytes / gib:.2f} GiB allocated of "
            f"{self.recommended_bytes / gib:.2f} GiB recommended "
            f"({self.allocated_fraction * 100.0:.1f}%), "
            f"footprint {self.footprint_bytes / gib:.2f} GiB + "
            f"mapped files {self.mapped_bytes / gib:.2f} GiB "
            f"(resident {self.resident_bytes / gib:.2f} GiB)"
        )


def measure_device_memory_snapshot() -> DeviceMemorySnapshot:
    """Measure Metal allocated/recommended working-set bytes plus process footprint & mapped external bytes."""
    allocated = 0
    recommended = 0
    try:
        import mlx.core as mx

        get_active = getattr(mx, "get_active_memory", None)
        get_cache = getattr(mx, "get_cache_memory", None)
        if callable(get_active):
            allocated = int(get_active()) + (int(get_cache()) if callable(get_cache) else 0)
        dev_info_fn = getattr(mx, "device_info", None)
        if callable(dev_info_fn):
            dev = dev_info_fn()
            if isinstance(dev, dict):
                recommended = int(dev.get("max_recommended_working_set_size", 0))
    except Exception:
        pass

    vm = probe_task_vm_info()
    if vm.get("available"):
        footprint = int(vm["phys_footprint_bytes"])
        mapped = int(vm["external_bytes"])
    else:
        fp = get_unified_memory_footprint()
        footprint = int(fp["phys_footprint_bytes"])
        mapped = 0
    return DeviceMemorySnapshot(
        allocated_bytes=allocated,
        recommended_bytes=recommended,
        footprint_bytes=footprint,
        mapped_bytes=mapped,
    )


class DeviceMemoryGuard:
    """``DeviceMemoryGuard``-style Metal working-set guard (``0.98 * recommended``, ``past_arm_margin=0.02``).

    Watches two thresholds once ``arm()`` is called after model load:
      - Metal allocated bytes against ``trip_fraction * recommendedMaxWorkingSetSize`` (default ``0.98``).
      - Process resident bytes (``phys_footprint + mapped_external``) against ``recommendedMaxWorkingSetSize``.

    If a figure is already above its baseline threshold at ``arm()``, its refusal line is placed
    ``past_arm_margin * recommended`` (default ``0.02``) above its armed level so already-loaded
    servers can still run while tripping on further growth. Refusal clears automatically once
    memory falls back under both lines.
    """

    def __init__(
        self,
        *,
        trip_fraction: float = DEFAULT_METAL_TRIP_FRACTION,
        past_arm_margin: float = DEFAULT_PAST_ARM_MARGIN,
        measure: Callable[[], DeviceMemorySnapshot] | None = None,
    ) -> None:
        if not (0.0 < float(trip_fraction) <= 1.0):
            raise ValueError(f"trip_fraction must be in (0, 1], got {trip_fraction}")
        if float(past_arm_margin) < 0.0:
            raise ValueError(f"past_arm_margin must be >= 0, got {past_arm_margin}")
        self.trip_fraction = float(trip_fraction)
        self.past_arm_margin = float(past_arm_margin)
        self._measure = measure or measure_device_memory_snapshot
        self._lock = threading.Lock()
        self._allocated_line: int | None = None
        self._resident_line: int | None = None
        self._refusing: bool = False

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._allocated_line is not None and self._resident_line is not None

    @property
    def lines(self) -> tuple[int, int] | None:
        with self._lock:
            if self._allocated_line is None or self._resident_line is None:
                return None
            return (self._allocated_line, self._resident_line)

    def snapshot(self) -> DeviceMemorySnapshot:
        return self._measure()

    def arm(self) -> DeviceMemorySnapshot:
        """Latch refusal thresholds against current memory; no-op if device reports no recommendation."""
        start = self._measure()
        if start.recommended_bytes <= 0:
            return start
        margin = int(float(start.recommended_bytes) * self.past_arm_margin)
        metal_line = int(float(start.recommended_bytes) * self.trip_fraction)
        alloc_line = metal_line if start.allocated_bytes < metal_line else (start.allocated_bytes + margin)
        res_line = (
            start.recommended_bytes if start.resident_bytes < start.recommended_bytes else (start.resident_bytes + margin)
        )
        with self._lock:
            self._allocated_line = alloc_line
            self._resident_line = res_line
            self._refusing = False
        return start

    def check(self) -> tuple[DeviceMemorySnapshot, str | None]:
        """Measure once and return ``(snapshot, refusal_reason_or_None)``."""
        now = self._measure()
        with self._lock:
            if self._allocated_line is None or self._resident_line is None:
                return now, None
            refusal: str | None = None
            if now.allocated_bytes >= self._allocated_line:
                refusal = (
                    f"Metal allocated memory exceeded guard line "
                    f"({now.allocated_bytes / (1024**3):.2f} >= {self._allocated_line / (1024**3):.2f} GiB; "
                    f"{now.format_summary()})"
                )
            elif now.resident_bytes >= self._resident_line:
                refusal = (
                    f"Process resident memory (footprint + mapped) exceeded guard line "
                    f"({now.resident_bytes / (1024**3):.2f} >= {self._resident_line / (1024**3):.2f} GiB; "
                    f"{now.format_summary()})"
                )
            self._refusing = refusal is not None
            return now, refusal


def check_metal_working_set_headroom(
    *,
    trip_fraction: float = DEFAULT_METAL_TRIP_FRACTION,
    measure: Callable[[], DeviceMemorySnapshot] | None = None,
) -> dict[str, Any]:
    """One-shot preflight check against ``trip_fraction * recommendedMaxWorkingSetSize`` (default ``0.98``)."""
    snap = (measure or measure_device_memory_snapshot)()
    warning: str | None = None
    if snap.recommended_bytes > 0:
        metal_line = int(float(snap.recommended_bytes) * float(trip_fraction))
        if snap.allocated_bytes >= metal_line:
            warning = (
                f"Metal allocated {snap.allocated_bytes / (1024**3):.2f} GiB >= "
                f"{trip_fraction * 100.0:.0f}% of recommended {snap.recommended_bytes / (1024**3):.2f} GiB"
            )
        elif snap.resident_bytes >= snap.recommended_bytes:
            warning = (
                f"Process resident {snap.resident_bytes / (1024**3):.2f} GiB >= "
                f"recommended {snap.recommended_bytes / (1024**3):.2f} GiB ({snap.format_summary()})"
            )
    return {
        "ok": warning is None,
        "warning": warning,
        "allocated_fraction": round(snap.allocated_fraction, 4),
        "resident_fraction": round(snap.resident_fraction, 4),
        "snapshot": {
            "allocated_bytes": snap.allocated_bytes,
            "recommended_bytes": snap.recommended_bytes,
            "footprint_bytes": snap.footprint_bytes,
            "mapped_bytes": snap.mapped_bytes,
            "resident_bytes": snap.resident_bytes,
        },
    }


FAST_WORKER_DVFS_PREWARM_ENV: str = _worker_hooks.DVFS_PREWARM_ENV
FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV: str = _worker_hooks.SAFE_WIRED_LIMIT_BYTES_ENV


def _is_env_dvfs_prewarm_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``FAST_WORKER_DVFS_PREWARM`` is set to a truthy flag (1/true/yes/on)."""
    return _worker_hooks.is_dvfs_prewarm_env_enabled(env)


def _parse_safe_wired_limit_env(env: Mapping[str, str] | None = None) -> int | None:
    """Parse a positive integer byte cap from ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES``, or ``None``."""
    return _worker_hooks.safe_wired_limit_bytes_from_env(env)


def maybe_auto_dvfs_prewarm_from_env(
    *,
    duration_ms: float = 15.0,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Auto-run ``gpu_dvfs_prewarm`` ONLY when ``FAST_WORKER_DVFS_PREWARM`` is truthy.

    Fast no-op returning ``None`` (with zero MLX import) whenever the env flag is unset
    or falsy, preserving zero pre-warm overhead outside ``fast-worker --profile bench``.
    """
    if not _worker_hooks.is_dvfs_prewarm_env_enabled(env):
        return None

    res = _worker_hooks.maybe_dvfs_prewarm_from_env(
        duration_ms=duration_ms,
        env=env,
        prewarm_fn=gpu_dvfs_prewarm,
    )
    try:
        req_dur = float(duration_ms)
        req_dur_out = round(req_dur, 2) if math.isfinite(req_dur) and req_dur > 0.0 else 0.0
    except (TypeError, ValueError):
        req_dur_out = 0.0
    return {
        "triggered": True,
        "ran": bool(res.get("ran", False)),
        "requested_duration_ms": req_dur_out,
        "elapsed_ms": float(res.get("duration_ms", 0.0)),
        "source": FAST_WORKER_DVFS_PREWARM_ENV,
        "error": res.get("error"),
    }


def _resolve_mlx_wired_ops(mx_mod: Any | None = None) -> tuple[Any | None, Any | None, Any | None]:
    """Return ``(mx, set_wired_fn, dev_info_fn)`` when MLX Metal wired-limit APIs are available."""
    mx = mx_mod
    if mx is None:
        try:
            import mlx.core as _mx

            mx = _mx
        except Exception:
            return None, None, None

    metal_mod = getattr(mx, "metal", None)
    is_available = getattr(metal_mod, "is_available", None) if metal_mod is not None else None
    if callable(is_available):
        try:
            if not is_available():
                return None, None, None
        except Exception:
            return None, None, None

    set_wired = getattr(mx, "set_wired_limit", None)
    if not callable(set_wired) and metal_mod is not None:
        set_wired = getattr(metal_mod, "set_wired_limit", None)
    if not callable(set_wired):
        return None, None, None

    dev_info_fn = getattr(mx, "device_info", None)
    if not callable(dev_info_fn) and metal_mod is not None:
        dev_info_fn = getattr(metal_mod, "device_info", None)
    return mx, set_wired, dev_info_fn if callable(dev_info_fn) else None


def apply_safe_wired_limit(
    limit_bytes: int | None = None,
    *,
    env: Mapping[str, str] | None = None,
    host_bytes: int | None = None,
    rec_max_bytes: int | None = None,
    respect_env: bool | None = None,
    mx_mod: Any | None = None,
) -> tuple[int | None, int | None]:
    """Apply the unified safe Metal wired limit and return ``(applied_bytes, prev_bytes)``.

    When ``limit_bytes`` is ``None``, resolves ``min(recommended_safe_wired_limit_bytes,
    FAST_WORKER_SAFE_WIRED_LIMIT_BYTES)`` via ``resolve_safe_wired_limit_bytes``.
    Explicit ``limit_bytes`` overrides ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`` unless
    ``respect_env=True`` is passed. Returns ``(None, None)`` gracefully when MLX or
    Metal is unavailable.
    """
    mx, set_wired, dev_info_fn = _resolve_mlx_wired_ops(mx_mod)
    if mx is None or set_wired is None:
        return None, None

    eff_respect_env = (limit_bytes is None) if respect_env is None else bool(respect_env)

    from .runtime_lessons import resolve_safe_wired_limit_bytes

    if limit_bytes is not None:
        target = resolve_safe_wired_limit_bytes(
            env=env,
            respect_env=eff_respect_env,
            explicit_limit_bytes=int(limit_bytes),
        )
    else:
        eff_rec = int(rec_max_bytes) if rec_max_bytes is not None else 0
        dev_mem_bytes = 0
        if (rec_max_bytes is None or host_bytes is None) and dev_info_fn is not None:
            probed_rec, probed_mem = _worker_hooks._probe_mlx_device_memory_info(mx)
            if rec_max_bytes is None:
                eff_rec = probed_rec
            dev_mem_bytes = probed_mem

        if host_bytes is not None:
            eff_host = int(host_bytes)
        elif dev_mem_bytes > 0:
            eff_host = dev_mem_bytes
        else:
            eff_host = int(host_phys_memory_bytes(default=0))

        target = resolve_safe_wired_limit_bytes(
            host_bytes=eff_host,
            rec_max_bytes=eff_rec,
            env=env,
            respect_env=eff_respect_env,
        )

    if target is None or target <= 0:
        return None, None

    try:
        raw_prev = set_wired(int(target))
    except Exception:
        return None, None

    prev: int | None = None
    if raw_prev is not None and not isinstance(raw_prev, bool):
        if not (isinstance(raw_prev, float) and not math.isfinite(raw_prev)):
            try:
                prev = int(raw_prev)
            except (TypeError, ValueError, OverflowError):
                prev = None
    return int(target), prev


def restore_wired_limit(prev: int | None, *, mx_mod: Any | None = None) -> None:
    """Restore a previously saved Metal wired limit cleanly (no-op if ``prev`` is ``None``)."""
    if prev is None:
        return
    _mx, set_wired, _dev_info = _resolve_mlx_wired_ops(mx_mod)
    if set_wired is None:
        return
    try:
        set_wired(int(prev))
    except Exception:
        pass


@contextmanager
def wired_limit(limit_bytes: int | None = None) -> Iterator[int | None]:
    """Context manager applying `mx.set_wired_limit(...)` and restoring the previous limit on exit.

    When `limit_bytes` is `None`:
      - Always resolves the cap via `resolve_safe_wired_limit_bytes(...)`:
        `min(recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes),
        FAST_WORKER_SAFE_WIRED_LIMIT_BYTES)` (strictly `<= rec_max_bytes` when reported),
        and `recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes)` when env is unset.
    Explicit `limit_bytes` overrides `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`.
    Yields the applied limit in bytes, or `None` if MLX / `set_wired_limit` is unavailable.
    """
    applied, prev = apply_safe_wired_limit(limit_bytes)
    if applied is None:
        yield None
        return
    try:
        yield applied
    finally:
        restore_wired_limit(prev)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, numbers.Real) and not isinstance(val, (bool, np.bool_))


def _match_apple_silicon_profile(hw: Mapping[str, Any]) -> dict[str, Any] | None:
    brand = str(hw.get("brand") or "").strip()
    if brand:
        if brand in SUPPORTED_APPLE_SILICON_PROFILES:
            return SUPPORTED_APPLE_SILICON_PROFILES[brand]
        for name, pat in _APPLE_SILICON_BRAND_PATTERNS:
            if pat.search(brand):
                return SUPPORTED_APPLE_SILICON_PROFILES[name]
        return None
    chip_family = str(hw.get("chip_family") or "").strip().lower()
    if chip_family:
        for profile in SUPPORTED_APPLE_SILICON_PROFILES.values():
            if str(profile.get("chip_family") or "").lower() == chip_family:
                return profile
    return None


def resolve_host_dram_roofline(hw: Mapping[str, Any] | None = None) -> tuple[float | None, int | None]:
    """Return `(host_peak_dram_gb_s, l2_slc_bytes)` for the detected M4/M5 host, or `(None, None)` if unknown.

    Caches the local probe when `hw is None` so repeated calls in benchmark harnesses have zero subprocess overhead.
    """
    global _HOST_DRAM_ROOFLINE_CACHE
    if hw is None:
        if _HOST_DRAM_ROOFLINE_CACHE is None:
            try:
                _HOST_DRAM_ROOFLINE_CACHE = resolve_host_dram_roofline(probe_host_hardware())
            except Exception:
                _HOST_DRAM_ROOFLINE_CACHE = (None, None)
        return _HOST_DRAM_ROOFLINE_CACHE

    explicit_peak: float | None = None
    raw_peak = hw.get("host_peak_dram_gb_s")
    if _is_real_number(raw_peak):
        pf = float(raw_peak)
        if math.isfinite(pf) and pf > 0.0:
            explicit_peak = pf

    explicit_slc: int | None = None
    raw_slc = hw.get("l2_slc_bytes")
    if _is_real_number(raw_slc):
        sf = float(raw_slc)
        if math.isfinite(sf) and sf >= 0.0:
            explicit_slc = int(sf)

    prof_peak: float | None = None
    prof_slc: int | None = None
    profile = _match_apple_silicon_profile(hw)
    if profile is not None:
        fam = str(profile["chip_family"])
        gpu_cores = hw.get("gpu_cores")
        if fam in _LOW_BIN_MAX_ROOFLINE and _is_real_number(gpu_cores) and int(gpu_cores) == 32:
            prof_peak, prof_slc = _LOW_BIN_MAX_ROOFLINE[fam]
        else:
            prof_peak = float(profile["nominal_bw_gbs"])
            prof_slc = _CHIP_L2_SLC_BYTES.get(fam, _DEFAULT_FALLBACK_L2_SLC_BYTES)
        p_l2 = hw.get("perflevel0_l2_bytes")
        if isinstance(p_l2, numbers.Integral) and not isinstance(p_l2, (bool, np.bool_)) and int(p_l2) > 0:
            prof_slc = max(prof_slc, int(p_l2))

    return (
        explicit_peak if explicit_peak is not None else prof_peak,
        explicit_slc if explicit_slc is not None else prof_slc,
    )


def check_roofline_bw_sanity(
    gb_s: float,
    working_set_bytes: int | float,
    *,
    host_peak_dram_gb_s: float | None = None,
    l2_slc_bytes: int | None = None,
    max_ratio: float = DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER,
    label: str = "",
    hw: Mapping[str, Any] | None = None,
    warn: bool = False,
) -> dict[str, Any]:
    """Flag physically impossible DRAM BW (`gb_s > max_ratio * host_peak_dram_gb_s`) on out-of-cache working sets.

    Designed to catch silent MLX lazy-evaluation DCE (`MLX_BENCH_UNCHAINED_LOOP_DCE`) or warm-cache
    confounds in benchmark receipts with zero overhead when `host_peak_dram_gb_s` and `l2_slc_bytes`
    are supplied (or cached via `resolve_host_dram_roofline`). In-cache working sets
    (`working_set_bytes <= l2_slc_bytes`) and realistic DRAM readings (`<= 1.05x` nominal peak)
    stay silent.
    """
    if not _is_real_number(gb_s):
        raise ValueError(f"gb_s must be a finite non-negative number, got {gb_s!r}")
    measured_gb_s = float(gb_s)
    if not math.isfinite(measured_gb_s) or measured_gb_s < 0.0:
        raise ValueError(f"gb_s must be finite and >= 0.0, got {gb_s!r}")

    if not _is_real_number(working_set_bytes):
        raise ValueError(f"working_set_bytes must be a finite non-negative number, got {working_set_bytes!r}")
    ws_f = float(working_set_bytes)
    if not math.isfinite(ws_f) or ws_f < 0.0:
        raise ValueError(f"working_set_bytes must be finite and >= 0, got {working_set_bytes!r}")
    ws_bytes = int(ws_f)

    if not _is_real_number(max_ratio):
        raise ValueError(f"max_ratio must be finite and > 0.0, got {max_ratio!r}")
    ratio_limit = float(max_ratio)
    if not math.isfinite(ratio_limit) or ratio_limit <= 0.0:
        raise ValueError(f"max_ratio must be finite and > 0.0, got {max_ratio!r}")

    peak_gb_s: float | None = None
    if host_peak_dram_gb_s is not None:
        if not _is_real_number(host_peak_dram_gb_s):
            raise ValueError(f"host_peak_dram_gb_s must be finite and > 0.0, got {host_peak_dram_gb_s!r}")
        peak_gb_s = float(host_peak_dram_gb_s)
        if not math.isfinite(peak_gb_s) or peak_gb_s <= 0.0:
            raise ValueError(f"host_peak_dram_gb_s must be finite and > 0.0, got {host_peak_dram_gb_s!r}")

    cache_bytes: int | None = None
    if l2_slc_bytes is not None:
        if not _is_real_number(l2_slc_bytes):
            raise ValueError(f"l2_slc_bytes must be finite and >= 0, got {l2_slc_bytes!r}")
        slc_f = float(l2_slc_bytes)
        if not math.isfinite(slc_f) or slc_f < 0.0:
            raise ValueError(f"l2_slc_bytes must be finite and >= 0, got {l2_slc_bytes!r}")
        cache_bytes = int(slc_f)

    if peak_gb_s is None or cache_bytes is None:
        det_peak, det_slc = resolve_host_dram_roofline(hw)
        if peak_gb_s is None:
            peak_gb_s = det_peak
        if cache_bytes is None:
            cache_bytes = det_slc if det_slc is not None else (
                _DEFAULT_FALLBACK_L2_SLC_BYTES if peak_gb_s is not None else None
            )

    out_of_cache = bool(cache_bytes is not None and ws_bytes > cache_bytes)
    threshold_gb_s: float | None = None
    bw_ratio: float | None = None
    suspect = False
    warning_msg: str | None = None

    if peak_gb_s is not None and cache_bytes is not None:
        threshold_gb_s = peak_gb_s * ratio_limit
        bw_ratio = measured_gb_s / peak_gb_s
        if out_of_cache and measured_gb_s > threshold_gb_s:
            suspect = True
            mib = 1024.0 * 1024.0
            tag = f"[{label}] " if str(label).strip() else ""
            warning_msg = (
                f"{SUSPECT_DCE_OR_CACHE_HIT_CODE}: {tag}measured effective BW {measured_gb_s:.2f} GB/s "
                f"exceeds {ratio_limit:.2f}x host peak DRAM {peak_gb_s:.2f} GB/s "
                f"({bw_ratio:.2f}x, threshold {threshold_gb_s:.2f} GB/s) on out-of-cache working set "
                f"{ws_bytes / mib:.2f} MiB > {cache_bytes / mib:.2f} MiB L2/SLC; "
                f"likely MLX lazy-eval DCE or warm-cache confound."
            )
            if warn:
                warnings.warn(warning_msg, RuntimeWarning, stacklevel=2)

    return {
        "ok": not suspect,
        "suspect": suspect,
        "code": SUSPECT_DCE_OR_CACHE_HIT_CODE if suspect else None,
        "warning": warning_msg,
        "measured_gb_s": round(measured_gb_s, 3),
        "host_peak_dram_gb_s": round(peak_gb_s, 3) if peak_gb_s is not None else None,
        "max_ratio": round(ratio_limit, 4),
        "threshold_gb_s": round(threshold_gb_s, 3) if threshold_gb_s is not None else None,
        "bw_ratio": round(bw_ratio, 4) if bw_ratio is not None else None,
        "working_set_bytes": ws_bytes,
        "l2_slc_bytes": cache_bytes,
        "out_of_cache": out_of_cache,
        "label": str(label),
    }


def collect_env_telemetry() -> dict[str, Any]:
    """Collect host silicon, OS/build, Xcode SDK, MLX version, NAX, TF32, pmset, thermal, and AGX telemetry."""
    hw = probe_host_hardware()
    host_peak_dram_gb_s, l2_slc_bytes = resolve_host_dram_roofline(hw)
    pmset = read_pmset_power_mode()
    thermal_level: str | None = None
    thermal_raw: int | None = None
    thermal_source: str | None = None
    try:
        from .runtime_lessons import poll_macos_thermal_state

        therm = poll_macos_thermal_state()
        thermal_level = str(therm.level)
        thermal_raw = int(therm.raw_state)
        thermal_source = str(therm.source)
    except Exception:
        pass
    return {
        "brand": hw.get("brand"),
        "chip_family": hw.get("chip_family"),
        "hw_model": hw.get("hw_model"),
        "macos_version": hw.get("macos_version"),
        "macos_build": hw.get("macos_build"),
        "xcode_sdk_version": hw.get("xcode_sdk_version"),
        "python_version": platform.python_version(),
        "mlx_version": hw.get("mlx_version"),
        "mlx_architecture": hw.get("mlx_architecture"),
        "gpu_family": hw.get("gpu_family"),
        "gpu_cores": hw.get("gpu_cores"),
        "ane_cores": hw.get("ane_cores"),
        "cpu_cores": hw.get("cpu_cores"),
        "cpu_topology": hw.get("cpu_topology"),
        "mem_gb": hw.get("mem_gb"),
        "thunderbolt": hw.get("thunderbolt"),
        "host_peak_dram_gb_s": host_peak_dram_gb_s,
        "l2_slc_bytes": l2_slc_bytes,
        "supports_apple10_nax": supports_apple10_nax(hw),
        "supports_metal4_bf16": supports_metal4_bf16(hw),
        "supports_placement_sparse": hw.get("supports_placement_sparse"),
        "mlx_enable_tf32": hw.get("mlx_enable_tf32"),
        "mlx_enable_tf32_env": hw.get("mlx_enable_tf32_env"),
        "mlx_metal_no_nax": hw.get("mlx_metal_no_nax"),
        "pmset_powermode": pmset.get("powermode") if isinstance(pmset, Mapping) else None,
        "pmset_lowpowermode": pmset.get("lowpowermode") if isinstance(pmset, Mapping) else None,
        "pmset_powermode_name": pmset.get("powermode_name") if isinstance(pmset, Mapping) else None,
        "thermal_state": thermal_level,
        "thermal_state_raw": thermal_raw,
        "thermal_state_source": thermal_source,
        "agx_io_class": hw.get("agx_io_class"),
        "agx_trace_code_version": hw.get("agx_trace_code_version"),
        "dual_gfx_asc": hw.get("dual_gfx_asc"),
        "gpu_peak_mhz": hw.get("gpu_peak_mhz"),
        "gpu_pstate_count": hw.get("gpu_pstate_count"),
    }


_HEAVY_PYTHON_ML_RSS_KB: int = 1_048_576  # 1 GiB
_HEAVY_PYTHON_ML_TOKENS: tuple[str, ...] = (
    "lora-venv",
    "mlx",
    "vlm",
    "extract_",
    "bench_",
    "eval_",
    "train_",
    "benchmark_",
)

_ELECTRON_IDE_BINS: frozenset[str] = frozenset(
    {
        "code",
        "cursor",
        "windsurf",
        "claude",
        "electron",
    }
)


def _extract_cmd_base(command: str) -> str:
    """Extract lowercase executable basename, preserving spaces inside macOS `.app/Contents/MacOS/`."""
    stripped = (command or "").strip()
    if not stripped:
        return ""
    tokens = stripped.split()
    first = tokens[0]
    norm = " ".join(tokens)
    low_cmd = norm.lower()
    marker = ".app/contents/macos/"
    arg_cut = len(norm)
    for sep in (" -", " /", " ./", " ../", " ~"):
        pos = norm.find(sep)
        if pos != -1 and pos < arg_cut:
            arg_cut = pos
    idx = low_cmd.find(marker, 0, arg_cut)
    if idx != -1:
        prefix = norm[:idx]
        if norm.startswith(("/", "./", "../")) or " " not in prefix:
            tail = norm[idx + len(marker) :]
            end = len(tail)
            for sep in (" /", " -", "/"):
                pos = tail.find(sep)
                if pos != -1 and pos < end:
                    end = pos
            exe = tail[:end].strip()
            if exe:
                return exe.lower()
    return os.path.basename(first).lower()


def _is_ide_helper_process(cmd_low: str, cmd_base: str) -> bool:
    """Return True for Electron/IDE UI helper processes (never compute/compiler workers)."""
    has_electron_type = (
        "--type=gpu-process" in cmd_low
        or "--type=renderer" in cmd_low
        or "--type=utility" in cmd_low
    )
    is_helper_bin = (
        " helper" in cmd_base
        or cmd_base.endswith("helper")
        or "electron" in cmd_base
        or cmd_base in _ELECTRON_IDE_BINS
    )
    is_macos_framework_helper = ".app/contents/frameworks/" in cmd_low and " helper" in cmd_base
    return (has_electron_type and is_helper_bin) or is_macos_framework_helper


def _classify_quiescence_line(
    line: str,
    *,
    ignore_pids: frozenset[int] | set[int] = frozenset(),
    window_server_cpu_threshold: float = 15.0,
    browser_cpu_threshold: float | None = None,
    ide_helper_cpu_threshold: float | None = None,
) -> str | None:
    """Return a formatted warning if a `ps aux` line indicates active GPU/CPU contention."""
    parts = line.split(None, 10)
    if len(parts) < 11:
        return None
    if ignore_pids:
        try:
            if int(parts[1]) in ignore_pids:
                return None
        except ValueError:
            pass
    try:
        cpu = float(parts[2])
    except ValueError:
        cpu = 0.0
    try:
        rss_kb = int(parts[5])
    except ValueError:
        rss_kb = 0
    cmd = parts[10]
    if "ab_bench_harness.py" in cmd or "fast-bench-check" in cmd:
        return None
    low = line.lower()
    cmd_low = cmd.lower()
    cmd_base = _extract_cmd_base(cmd)

    is_chromium_proc = (
        "chrome" in low
        or "chromium" in low
        or "microsoft edge" in low
        or "msedge" in low
        or "/arc.app/" in low
        or cmd_base == "arc"
        or "brave" in low
    )
    if browser_cpu_threshold is None:
        min_browser_cpu = 0.5
        min_other_browser_cpu = 15.0
    else:
        raw_browser_thresh = float(browser_cpu_threshold)
        eff_browser_thresh = raw_browser_thresh if math.isfinite(raw_browser_thresh) else 0.5
        min_browser_cpu = max(0.5, eff_browser_thresh)
        min_other_browser_cpu = max(15.0, eff_browser_thresh)
    is_gpu_browser = (
        is_chromium_proc
        and ("gpu" in low or "helper" in low or cpu >= 10.0)
        and cpu >= min_browser_cpu
    )
    is_other_browser = ("firefox" in low or "safari" in low) and cpu >= min_other_browser_cpu
    is_python_proc = (
        cmd_base in ("python", "python3")
        or (cmd_base.startswith("python3.") and cmd_base[len("python3.") :].isdigit())
    )
    is_heavy_python_ml = (
        is_python_proc
        and "language_server" not in cmd_low
        and "language-server" not in cmd_low
        and rss_kb >= _HEAVY_PYTHON_ML_RSS_KB
        and cpu >= 0.5
        and any(tok in cmd_low for tok in _HEAVY_PYTHON_ML_TOKENS)
    )
    is_ml_runner = (
        (("mlx" in low or "pytest" in low or "llama" in low or "coreml" in low) and cpu >= 10.0)
        or is_heavy_python_ml
    )
    is_spotlight = (
        (
            cmd_base
            in (
                "mds",
                "mds_stores",
                "mdworker",
                "mdworker_shared",
                "mediaanalysisd",
                "photoanalysisd",
                "photolibraryd",
                "corespotlightd",
                "spotlightknowledged",
            )
            or "/mediaanalysis.framework/" in low
            or "/photoanalysis.framework/" in low
        )
        and cpu >= 5.0
    )
    raw_ws_thresh = float(window_server_cpu_threshold)
    eff_ws_thresh = raw_ws_thresh if math.isfinite(raw_ws_thresh) else 15.0
    is_window_server_proc = cmd_base == "windowserver"
    is_window_server = is_window_server_proc and cpu >= eff_ws_thresh
    is_backup = cmd_base == "backupd" and cpu >= 5.0
    is_build_tool = (
        cmd_base
        in (
            "xcodebuild",
            "clang",
            "clang++",
            "swift-frontend",
            "swiftc",
            "metal",
            "metallib",
            "anecompilerservice",
            "ld",
            "rustc",
            "cc1",
            "cc1plus",
        )
        and cpu >= 10.0
    )
    is_ide_helper_proc = (
        not is_chromium_proc
        and not is_other_browser
        and not is_ml_runner
        and not is_spotlight
        and not is_window_server_proc
        and not is_backup
        and not is_build_tool
        and _is_ide_helper_process(cmd_low, cmd_base)
    )
    ide_helper_exempt_from_generic = False
    is_ide_helper_blocking = False
    if is_ide_helper_proc and ide_helper_cpu_threshold is not None:
        raw_ide_thresh = float(ide_helper_cpu_threshold)
        if not math.isfinite(raw_ide_thresh) or raw_ide_thresh <= 0.0:
            # Strict fail-closed mode matching fast-worker: block IDE helpers at >= 10.0% CPU.
            is_ide_helper_blocking = cpu >= 10.0
        else:
            # Advisory up to raw_ide_thresh (matching fast-worker's `<= ide_helper_block_cpu_pct`),
            # requiring cpu >= 10.0 to trigger ide_helper classification.
            ide_helper_exempt_from_generic = True
            is_ide_helper_blocking = cpu >= 10.0 and cpu > raw_ide_thresh
    is_high_cpu_other = (
        not is_window_server_proc
        and not ide_helper_exempt_from_generic
        and cpu >= 40.0
    )

    if (
        is_gpu_browser
        or is_other_browser
        or is_ml_runner
        or is_spotlight
        or is_window_server
        or is_backup
        or is_build_tool
        or is_ide_helper_blocking
        or is_high_cpu_other
    ):
        return f"PID={parts[1]} CPU={cpu:.1f}% RSS_KB={parts[5]} :: {cmd[:120]}"
    return None


_ORIG_SUBPROCESS_CHECK_OUTPUT = subprocess.check_output
_ORIG_READ_AGX_PERFORMANCE_STATS = read_agx_performance_stats


def _classify_agx_gpu_quiescence(
    stats: Mapping[str, Any] | None,
    *,
    gpu_util_threshold_pct: float = 5.0,
) -> str | None:
    """Return a PII-free contention warning if AGX GPU Device Utilization % >= threshold."""
    if not isinstance(stats, Mapping):
        return None
    dev_util = stats.get("device_utilization_pct")
    if dev_util is None:
        dev_util = stats.get("Device Utilization %")
    if not isinstance(dev_util, (int, float)) or isinstance(dev_util, bool):
        return None
    if float(dev_util) < float(gpu_util_threshold_pct):
        return None
    parts = [f"Device Utilization={float(dev_util):.0f}% (>= {float(gpu_util_threshold_pct):.0f}% threshold)"]
    rend = stats.get("renderer_utilization_pct")
    if rend is None:
        rend = stats.get("Renderer Utilization %")
    if isinstance(rend, (int, float)) and not isinstance(rend, bool):
        parts.append(f"Renderer={float(rend):.0f}%")
    tiler = stats.get("tiler_utilization_pct")
    if tiler is None:
        tiler = stats.get("Tiler Utilization %")
    if isinstance(tiler, (int, float)) and not isinstance(tiler, bool):
        parts.append(f"Tiler={float(tiler):.0f}%")
    in_use = stats.get("in_use_system_memory_bytes")
    if in_use is None:
        in_use = stats.get("In use system memory")
    if isinstance(in_use, (int, float)) and not isinstance(in_use, bool) and float(in_use) > 0.0:
        parts.append(f"InUseMem={float(in_use) / (1024.0**3):.2f}GiB")
    return "GPU_CONTENTION AGXAccelerator :: " + ", ".join(parts)


def check_system_quiescence(
    *,
    check_gpu: bool = True,
    gpu_util_threshold_pct: float = 5.0,
    agx_stats_reader: Callable[[], Mapping[str, Any] | None] | None = None,
    window_server_block_cpu_pct: float = 80.0,
    browser_block_cpu_pct: float = 15.0,
    ide_helper_block_cpu_pct: float = 60.0,
    agx_settle_sec: float | None = None,
    agx_settle_interval_sec: float = 0.5,
) -> list[str]:
    """Return active GPU/CPU contention warning lines from `ps aux` and AGXAccelerator GPU utilization.

    Aligns routine desktop WindowServer (`< 80%`), idle browser helpers (`< 15%`),
    and idle Electron/IDE UI helpers (`<= 60%`) with `fast-worker` Row-61 quiescence
    while keeping sustained AGX GPU utilization (`>= 5%`) and real compute/indexing/
    compiler contenders fail-closed. When using live IORegistry AGX readings, polls up
    to `agx_settle_sec` (default `5.0s`) for brief post-job/compositor decay.
    """
    out = subprocess.check_output(["ps", "aux"], text=True, stderr=subprocess.DEVNULL)
    self_pids = frozenset({os.getpid(), os.getppid()})
    warnings: list[str] = []
    for line in out.splitlines()[1:]:
        warn = _classify_quiescence_line(
            line,
            ignore_pids=self_pids,
            window_server_cpu_threshold=window_server_block_cpu_pct,
            browser_cpu_threshold=browser_block_cpu_pct,
            ide_helper_cpu_threshold=ide_helper_block_cpu_pct,
        )
        if warn is not None:
            warnings.append(warn)
    if check_gpu:
        # Honor legacy unit tests that monkeypatch only `bench.subprocess.check_output`
        # without injecting/mocking an AGX stats reader (avoiding live GPU leakage).
        ps_mocked_only = (
            subprocess.check_output is not _ORIG_SUBPROCESS_CHECK_OUTPUT
            and agx_stats_reader is None
            and read_agx_performance_stats is _ORIG_READ_AGX_PERFORMANCE_STATS
        )
        if not ps_mocked_only:
            try:
                using_live_agx = (
                    agx_stats_reader is None
                    and read_agx_performance_stats is _ORIG_READ_AGX_PERFORMANCE_STATS
                )
                eff_settle_sec = (
                    (5.0 if using_live_agx else 0.0)
                    if agx_settle_sec is None
                    else (max(0.0, float(agx_settle_sec)) if math.isfinite(float(agx_settle_sec)) else 0.0)
                )
                reader = agx_stats_reader if agx_stats_reader is not None else read_agx_performance_stats
                gpu_warn = _classify_agx_gpu_quiescence(
                    reader(),
                    gpu_util_threshold_pct=gpu_util_threshold_pct,
                )
                if gpu_warn is not None and not warnings and eff_settle_sec > 0.0:
                    # Live macOS AGXAccelerator.PerformanceStatistics has a kernel reset-on-read
                    # window (< 100ms back-to-back reads can falsely return 0% on a busy GPU).
                    min_poll_gap = 0.15 if using_live_agx else 0.05
                    deadline = time.monotonic() + eff_settle_sec
                    raw_interval = float(agx_settle_interval_sec)
                    interval = max(min_poll_gap, raw_interval) if math.isfinite(raw_interval) else max(min_poll_gap, 0.5)
                    while gpu_warn is not None:
                        remaining = deadline - time.monotonic()
                        if remaining < min_poll_gap:
                            break
                        time.sleep(min(interval, remaining))
                        try:
                            retry_stats = reader()
                        except Exception:
                            # Retain confirmed gpu_warn on transient IOKit/ioreg retry error.
                            break
                        if not isinstance(retry_stats, Mapping):
                            # Transient None/unreadable sample cannot clear a confirmed warning.
                            continue
                        retry_util = retry_stats.get("device_utilization_pct")
                        if retry_util is None:
                            retry_util = retry_stats.get("Device Utilization %")
                        if not isinstance(retry_util, (int, float)) or isinstance(retry_util, bool):
                            continue
                        gpu_warn = _classify_agx_gpu_quiescence(
                            retry_stats,
                            gpu_util_threshold_pct=gpu_util_threshold_pct,
                        )
                if gpu_warn is not None:
                    warnings.append(gpu_warn)
            except Exception:
                pass
    return warnings


def clear_mlx_arena(threshold_mib: int = 256) -> None:
    """Release cached MLX wave allocations once `mx.get_cache_memory()` exceeds `threshold_mib`.

    Never lazily imports `mlx.core` in pure-CPU / parent gateway processes that have not
    already initialized MLX.
    """
    if "mlx.core" not in sys.modules:
        if threshold_mib <= 0:
            gc.collect()
        return
    try:
        import mlx.core as mx
    except ImportError:
        if threshold_mib <= 0:
            gc.collect()
        return

    get_cache = getattr(mx, "get_cache_memory", None)
    clear_cache = getattr(mx, "clear_cache", None)
    if threshold_mib <= 0:
        gc.collect()
        if callable(clear_cache):
            clear_cache()
        return
    if callable(get_cache) and get_cache() > (threshold_mib << 20):
        gc.collect()
        if callable(clear_cache):
            clear_cache()


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute float64 cosine similarity between two tensors."""
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12)
    return float(np.dot(af, bf) / denom)


def check_tensor_dtypes(
    named_arrays: Sequence[tuple[str, Any]],
    *,
    allow_fp32_substrings: Sequence[str] = ("sink", "rope", "inv_freq", "norm"),
    expected_dtype: str | None = None,
    check_masks: bool = True,
) -> list[str]:
    """Flag unexpected FP32 tensors, int/bool attention masks, and fp16/bf16 mismatches."""
    flags: list[str] = []
    low_float_seen: dict[str, list[str]] = {"float16": [], "bfloat16": []}

    for name, arr in named_arrays:
        dt_str = str(getattr(arr, "dtype", ""))
        dt_low = dt_str.lower()
        name_low = name.lower()
        shape = getattr(arr, "shape", None)

        if "float32" in dt_low and not any(tok in name_low for tok in allow_fp32_substrings):
            flags.append(f"{name}: {dt_str} shape={shape}")
            continue

        if check_masks and "mask" in name_low:
            if "bool" in dt_low or any(tok in dt_low for tok in ("int8", "int16", "int32", "int64", "uint")):
                flags.append(f"{name}: mask uses {dt_str} (prefer native fp16/bf16 additive mask) shape={shape}")
                continue

        if "bfloat16" in dt_low:
            low_float_seen["bfloat16"].append(name)
            if expected_dtype == "float16":
                flags.append(f"{name}: {dt_str} mismatches expected float16 shape={shape}")
        elif "float16" in dt_low:
            low_float_seen["float16"].append(name)
            if expected_dtype == "bfloat16":
                flags.append(f"{name}: {dt_str} mismatches expected bfloat16 shape={shape}")

    if expected_dtype is None and low_float_seen["float16"] and low_float_seen["bfloat16"]:
        flags.append(
            f"mixed fp16/bf16 tensors: float16={low_float_seen['float16']} vs bfloat16={low_float_seen['bfloat16']}"
        )
    return flags


_ABBA_AGX_PER_ARM_KEYS: tuple[str, ...] = (
    "active_mhz",
    "peak_mhz",
    "active_mhz_pct_of_peak",
    "active_frac",
    "cltm_clamped_frac",
    "cltm_clamped",
    "hwpi_throttles",
    "dpe_throttles",
    "ivdm_throttles",
    "ivdm_max_throttle_pct",
    "recovery_delta",
    "spill_events",
    "spill_max_kib",
    "gpu_energy_j",
    "gpu_power_w",
    "sampler_overhead_ms",
)


def _compact_agx_delta(delta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(delta, Mapping) or not delta.get("available"):
        return None
    return {k: delta.get(k) for k in _ABBA_AGX_PER_ARM_KEYS}


def _summarize_abba_agx_telemetry(
    a_runs: Sequence[Mapping[str, Any]],
    b_runs: Sequence[Mapping[str, Any]],
    *,
    dvfs_prewarm_ms: float = 0.0,
    dvfs_prewarm_auto_from_env: bool = False,
) -> dict[str, Any]:
    """Aggregate per-arm AGX telemetry deltas and flag GPU recoveries or >10% DVFS MHz mismatches."""

    def _agg_arm(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        tels = [r["agx_telemetry"] for r in runs if isinstance(r.get("agx_telemetry"), Mapping)]
        if not tels:
            return {}

        def _med(key: str) -> float | None:
            vals = [float(t[key]) for t in tels if isinstance(t.get(key), (int, float)) and not isinstance(t.get(key), bool)]
            return round(float(np.median(vals)), 4) if vals else None

        def _sum_int(key: str) -> int:
            return sum(
                int(t[key])
                for t in tels
                if isinstance(t.get(key), (int, float)) and not isinstance(t.get(key), bool)
            )

        return {
            "active_mhz": _med("active_mhz"),
            "active_mhz_pct_of_peak": _med("active_mhz_pct_of_peak"),
            "cltm_clamped_frac": _med("cltm_clamped_frac"),
            "gpu_energy_j": _med("gpu_energy_j"),
            "gpu_power_w": _med("gpu_power_w"),
            "sampler_overhead_ms": _med("sampler_overhead_ms"),
            "ivdm_throttles_total": _sum_int("ivdm_throttles"),
            "recovery_delta_total": _sum_int("recovery_delta"),
            "spill_events_total": _sum_int("spill_events"),
        }

    a_med = _agg_arm(a_runs)
    b_med = _agg_arm(b_runs)
    all_tels = [
        r["agx_telemetry"]
        for r in (*a_runs, *b_runs)
        if isinstance(r.get("agx_telemetry"), Mapping)
    ]
    available = len(all_tels) > 0

    total_rec = int(a_med.get("recovery_delta_total", 0)) + int(b_med.get("recovery_delta_total", 0))
    total_spills = int(a_med.get("spill_events_total", 0)) + int(b_med.get("spill_events_total", 0))
    total_ivdm = int(a_med.get("ivdm_throttles_total", 0)) + int(b_med.get("ivdm_throttles_total", 0))

    cltm_vals = [
        float(t["cltm_clamped_frac"])
        for t in all_tels
        if isinstance(t.get("cltm_clamped_frac"), (int, float)) and not isinstance(t.get("cltm_clamped_frac"), bool)
    ]
    max_cltm = round(max(cltm_vals), 4) if cltm_vals else None

    a_mhz = a_med.get("active_mhz")
    b_mhz = b_med.get("active_mhz")
    mhz_ratio: float | None = None
    mhz_mismatch_pct: float | None = None
    if (
        isinstance(a_mhz, (int, float))
        and isinstance(b_mhz, (int, float))
        and a_mhz > 0.0
        and b_mhz > 0.0
    ):
        mhz_ratio = round(float(b_mhz) / float(a_mhz), 4)
        mhz_mismatch_pct = round(abs(float(a_mhz) - float(b_mhz)) / max(float(a_mhz), float(b_mhz)) * 100.0, 2)

    flags: list[str] = []
    if total_rec > 0:
        flags.append(f"gpu_recovery_detected: recovery_delta={total_rec}")
    if mhz_mismatch_pct is not None and mhz_mismatch_pct > 10.0:
        flags.append(
            f"dvfs_mhz_mismatch_gt_10pct: A={float(a_mhz):.1f}MHz vs B={float(b_mhz):.1f}MHz ({mhz_mismatch_pct:.1f}%)"
        )

    return {
        "available": available,
        "dvfs_prewarm_ms": round(float(dvfs_prewarm_ms), 2),
        "dvfs_prewarm_auto_from_env": bool(dvfs_prewarm_auto_from_env),
        "A_median": a_med,
        "B_median": b_med,
        "mhz_ratio_b_over_a": mhz_ratio,
        "mhz_mismatch_pct": mhz_mismatch_pct,
        "total_recovery_delta": total_rec,
        "total_spill_events": total_spills,
        "total_ivdm_throttles": total_ivdm,
        "max_cltm_clamped_frac": max_cltm,
        "flags": flags,
        "valid": len(flags) == 0,
    }


def interleaved_abba(
    fn_a: Callable[[], dict[str, Any]],
    fn_b: Callable[[], dict[str, Any]],
    *,
    warmup: bool = True,
    rounds: int = 2,
    cooldown_sec: float = 0.0,
    use_wired_limit: bool = False,
    wired_limit_bytes: int | None = None,
    include_telemetry: bool = True,
    working_set_bytes: int | None = None,
    host_peak_dram_gb_s: float | None = None,
    l2_slc_bytes: int | None = None,
    bw_sanity_max_ratio: float = DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER,
    warn_roofline_bw: bool = True,
    collect_agx_telemetry: bool = True,
    dvfs_prewarm_ms: float | None = None,
) -> dict[str, Any]:
    """Run `fn_a` and `fn_b` in interleaved `A-B-B-A` order to cancel linear thermal drift.

    Records per-arm zero-sudo AGX telemetry deltas (`active_mhz`, `cltm_clamped_frac`,
    `ivdm_throttles`, `recovery_delta`, `spill_events`, `gpu_energy_j`), flags GPU recoveries
    (`recovery_delta > 0`) or `> 10%` inter-arm DVFS MHz mismatches, and supports sustained
    `dvfs_prewarm_ms` (`>= 15.0 ms` explicit or auto-enabled for short GPU arms) to avoid
    MiniMesh 6-7 ms idle DVFS collapse.
    """
    import mlx.core as mx

    if collect_agx_telemetry:
        warm_agx_telemetry()

    auto_prewarm_from_env = dvfs_prewarm_ms is None and _is_env_dvfs_prewarm_enabled()
    if dvfs_prewarm_ms is not None:
        eff_prewarm_ms: float = max(0.0, float(dvfs_prewarm_ms))
    elif auto_prewarm_from_env:
        eff_prewarm_ms = 15.0
    else:
        eff_prewarm_ms = 0.0
    pw_a: Any = None
    pw_b: Any = None

    ctx = wired_limit(wired_limit_bytes) if use_wired_limit else _nullcontext()
    with ctx:
        if warmup:
            mx.reset_peak_memory()
            mx.synchronize()
            t_wa0 = time.perf_counter()
            _ = fn_a()
            mx.synchronize()
            warm_a_ms = (time.perf_counter() - t_wa0) * 1000.0
            peak_a = int(mx.get_peak_memory())

            mx.reset_peak_memory()
            mx.synchronize()
            t_wb0 = time.perf_counter()
            _ = fn_b()
            mx.synchronize()
            warm_b_ms = (time.perf_counter() - t_wb0) * 1000.0
            peak_b = int(mx.get_peak_memory())
            clear_mlx_arena(0)

            # Auto-enable >= 15 ms GPU DVFS pre-warm for short GPU arms (or cooldown gaps >= 5 ms)
            if dvfs_prewarm_ms is None and (peak_a > 0 or peak_b > 0):
                if min(warm_a_ms, warm_b_ms) < 50.0 or cooldown_sec >= 0.005:
                    eff_prewarm_ms = 15.0

        if eff_prewarm_ms > 0.0:
            pw_a = mx.ones((2048, 2048), dtype=mx.float16)
            pw_b = mx.ones((2048, 2048), dtype=mx.float16)
            mx.eval(pw_a, pw_b, mx.matmul(pw_a, pw_b))
            mx.synchronize()

        a_runs: list[dict[str, Any]] = []
        b_runs: list[dict[str, Any]] = []
        order = ["A", "B", "B", "A"] * max(1, rounds // 2)
        if rounds % 2 == 1:
            order.extend(["A", "B"])

        try:
            for idx, tag in enumerate(order):
                if idx > 0 and cooldown_sec > 0.0:
                    time.sleep(cooldown_sec)
                if eff_prewarm_ms > 0.0:
                    gpu_dvfs_prewarm(eff_prewarm_ms, mat_a=pw_a, mat_b=pw_b)
                mx.reset_peak_memory()
                mx.synchronize()
                agx_win = AgxTelemetryWindow().start() if collect_agx_telemetry else None
                t0 = time.perf_counter()
                res = dict(fn_a() if tag == "A" else fn_b())
                mx.synchronize()
                wall = round(time.perf_counter() - t0, 4)
                agx_delta = _compact_agx_delta(agx_win.stop()) if agx_win is not None else None
                res.setdefault("wall_sec", wall)
                res.setdefault("peak_gb", round(mx.get_peak_memory() / (1024**3), 2))
                if collect_agx_telemetry:
                    res["agx_telemetry"] = agx_delta
                clear_mlx_arena(256)
                (a_runs if tag == "A" else b_runs).append(res)
        finally:
            if pw_a is not None or pw_b is not None:
                del pw_a, pw_b

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        keys = [k for k, v in runs[0].items() if _is_real_number(v)]
        return {k: round(float(np.median([r[k] for r in runs])), 4) for k in keys}

    def _drift(runs: list[dict[str, Any]]) -> dict[str, float | None]:
        if len(runs) < 2:
            return {"ratio": None, "delta_pct": None}
        first = float(runs[0].get("wall_sec", 0.0))
        last = float(runs[-1].get("wall_sec", 0.0))
        if first <= 0.0:
            return {"ratio": None, "delta_pct": None}
        ratio = last / first
        return {"ratio": round(ratio, 4), "delta_pct": round((ratio - 1.0) * 100.0, 2)}

    a_drift = _drift(a_runs)
    b_drift = _drift(b_runs)

    out: dict[str, Any] = {
        "order": order,
        "A_runs": a_runs,
        "B_runs": b_runs,
        "A_median": _agg(a_runs),
        "B_median": _agg(b_runs),
        "drift": {
            "A_last_over_first": a_drift["ratio"],
            "A_drift_pct": a_drift["delta_pct"],
            "B_last_over_first": b_drift["ratio"],
            "B_drift_pct": b_drift["delta_pct"],
        },
        "peak_footprint_gb": round(peak_footprint_gb(), 3),
    }
    if collect_agx_telemetry:
        out["agx_telemetry"] = _summarize_abba_agx_telemetry(
            a_runs,
            b_runs,
            dvfs_prewarm_ms=eff_prewarm_ms,
            dvfs_prewarm_auto_from_env=auto_prewarm_from_env,
        )
    if include_telemetry:
        out["env_telemetry"] = collect_env_telemetry()

    bw_warnings: list[dict[str, Any]] = []
    hw_ctx = out.get("env_telemetry")
    for arm, med in (("A", out["A_median"]), ("B", out["B_median"])):
        arm_ws: Any = working_set_bytes if working_set_bytes is not None else med.get("working_set_bytes", med.get("weight_bytes"))
        if arm_ws is None or not _is_real_number(arm_ws):
            continue
        arm_ws_f = float(arm_ws)
        if not math.isfinite(arm_ws_f) or arm_ws_f < 0.0:
            continue
        for bw_key in _ROOFLINE_BW_METRIC_KEYS:
            if bw_key not in med:
                continue
            bw_val = med[bw_key]
            if not _is_real_number(bw_val):
                continue
            bw_f = float(bw_val)
            if not math.isfinite(bw_f) or bw_f < 0.0:
                continue
            check = check_roofline_bw_sanity(
                bw_f,
                int(arm_ws_f),
                host_peak_dram_gb_s=host_peak_dram_gb_s,
                l2_slc_bytes=l2_slc_bytes,
                max_ratio=bw_sanity_max_ratio,
                label=f"{arm}.{bw_key}",
                hw=hw_ctx,
                warn=False,
            )
            if check["suspect"]:
                bw_warnings.append(check)
    out["roofline_bw_warnings"] = bw_warnings
    if bw_warnings and warn_roofline_bw:
        for item in bw_warnings:
            if item.get("warning"):
                warnings.warn(str(item["warning"]), RuntimeWarning, stacklevel=2)
    return out


@contextmanager
def _nullcontext() -> Iterator[None]:
    yield None


def collect_daemon_four_bucket_metrics(
    probe: FourBucketMemoryProbe | None = None,
    *,
    model_directories: Sequence[str | Path] | None = None,
    pid: int | None = None,
    evict_mapped: bool = False,
) -> dict[str, Any]:
    """Collect subprocess/daemon 4-bucket unified-memory and ``RUSAGE_INFO_V6`` metrics.

    Intended for isolated Core ML / Core AI worker subprocesses (``pid is None`` or ``os.getpid()``)
    or parent observers inspecting a running child ``pid`` before shutdown.
    """
    target_pid = os.getpid() if pid is None else int(pid)
    in_process = target_pid == os.getpid()
    rusage = read_process_rusage_v6(target_pid)

    four_bucket_cur: dict[str, Any] | None = None
    four_bucket_deltas: dict[str, Any] | None = None
    if probe is not None:
        d = probe.delta(evict_mapped=evict_mapped)
        four_bucket_cur = d["current"]
        four_bucket_deltas = d["deltas"]
    elif in_process:
        four_bucket_cur = probe_four_bucket_memory(
            model_directories=model_directories,
            evict_mapped=evict_mapped,
        )

    mib = 1024.0 * 1024.0
    rss_bytes = int(rusage["rss_bytes"]) if rusage is not None else 0
    phys_bytes = int(rusage["phys_footprint_bytes"]) if rusage is not None else 0
    max_phys_bytes = int(rusage["lifetime_max_phys_footprint_bytes"]) if rusage is not None else 0
    neural_rusage_bytes = int(rusage["neural_footprint_bytes"]) if rusage is not None else 0
    max_neural_rusage_bytes = int(rusage["lifetime_max_neural_footprint_bytes"]) if rusage is not None else 0

    vm_info = four_bucket_cur.get("task_vm_info", {}) if (four_bucket_cur and in_process) else {}
    mapped_info = four_bucket_cur.get("mapped_files", {}) if (four_bucket_cur and in_process) else {}
    daemon_info = four_bucket_cur.get("ane_daemons", {}) if four_bucket_cur else {}

    if not in_process:
        neural_nf_bytes = 0
        mapped_model_bytes = 0
        mapped_all_bytes = 0
    else:
        neural_nf_bytes = max(0, int(vm_info.get("ledger_tag_neural_nofootprint_bytes", 0)))
        mapped_model_bytes = int(mapped_info.get("model_bytes", 0))
        mapped_all_bytes = int(mapped_info.get("total_bytes", 0))

    daemon_fp_delta_bytes = int(daemon_info.get("total_footprint_delta_bytes", 0))
    daemon_rss_delta_bytes = int(daemon_info.get("total_rss_delta_bytes", 0))
    combined_model_bytes = phys_bytes + neural_nf_bytes + mapped_model_bytes + daemon_fp_delta_bytes
    peak_neural_bytes = max(neural_nf_bytes, max_neural_rusage_bytes)
    peak_combined_model_bytes = max(combined_model_bytes, max_phys_bytes + peak_neural_bytes)

    return {
        "pid": target_pid,
        "in_process": in_process,
        "rusage_version": 6 if rusage is not None else None,
        "phys_footprint_mb": round(phys_bytes / mib, 2),
        "lifetime_max_phys_footprint_mb": round(max_phys_bytes / mib, 2),
        "resident_size_mb": round(rss_bytes / mib, 2),
        "neural_footprint_mb": round(neural_rusage_bytes / mib, 2),
        "lifetime_max_neural_footprint_mb": round(max_neural_rusage_bytes / mib, 2),
        "neural_nofootprint_mb": round(neural_nf_bytes / mib, 2),
        "mapped_model_mb": round(mapped_model_bytes / mib, 2),
        "mapped_all_mb": round(mapped_all_bytes / mib, 2),
        "ane_daemon_footprint_delta_mb": round(daemon_fp_delta_bytes / mib, 2),
        "ane_daemon_rss_delta_mb": round(daemon_rss_delta_bytes / mib, 2),
        "ane_daemon_permission_limited": bool(daemon_info.get("permission_limited", False)),
        "combined_with_model_mapped_mb": round(combined_model_bytes / mib, 2),
        "combined_with_model_mapped_gb": round(combined_model_bytes / 1e9, 4),
        "peak_combined_with_model_mapped_bytes": peak_combined_model_bytes,
        "peak_combined_with_model_mapped_mb": round(peak_combined_model_bytes / mib, 2),
        "peak_combined_with_model_mapped_gb": round(peak_combined_model_bytes / 1e9, 4),
        "four_bucket_deltas": four_bucket_deltas,
        "ane_daemons": daemon_info if daemon_info else None,
    }


EXIT_SKIP: int = 3


def _coerce_subprocess_text(val: bytes | str | None) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


def _tail_lines(text: str | None, max_lines: int = 20) -> list[str]:
    if not text or max_lines <= 0:
        return []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-max_lines:]


def write_worker_json(
    payload: Any,
    *,
    worker_out_file: str | Path | None = None,
    marker: str | None = None,
) -> None:
    """Atomically write worker JSON to ``worker_out_file`` when given, or emit ``marker`` to stdout."""
    serialized = json.dumps(payload, ensure_ascii=False)
    if worker_out_file is not None and str(worker_out_file).strip():
        dest = Path(worker_out_file)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fp:
                fp.write(serialized)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, dest)
            return
        finally:
            tmp_path.unlink(missing_ok=True)
    line = f"{marker}{serialized}" if marker else serialized
    print(line, flush=True)


def _extract_marked_json(text: str, markers: Sequence[str]) -> Any | None:
    if not text:
        return None
    for line in reversed(text.splitlines()):
        for marker in markers:
            if not marker:
                continue
            idx = line.find(marker)
            if idx < 0:
                continue
            candidate = line[idx + len(marker) :].strip()
            if not candidate:
                continue
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                decoder = json.JSONDecoder()
                for offset, ch in enumerate(candidate):
                    if ch in "{[":
                        try:
                            obj, _ = decoder.raw_decode(candidate, offset)
                            return obj
                        except json.JSONDecodeError:
                            continue
    return None


def _orphan_candidates() -> set[int]:
    # Limit ownership checks to newly reparented workers, including sessions
    # created and orphaned between two observations of the coordinator.
    if sys.platform == "darwin":
        from fast_worker.placement import _list_darwin_child_pids

        return set(_list_darwin_child_pids(1))
    if sys.platform.startswith("linux"):
        from fast_worker.placement import _snapshot_procfs_pid_tree

        children, _, _ = _snapshot_procfs_pid_tree()
        return set(children.get(1, ()))
    return set()


def _owned_group(pid: int, tag: bytes) -> int | None:
    """A tagged member can outlive its group leader. Check its actual group twice."""
    try:
        if pid <= 1 or pid == os.getpid():
            return None
        pgid = os.getpgid(pid)
        if pgid <= 1 or pgid == os.getpgrp():
            return None
        if sys.platform == "darwin":
            # CTL_KERN, KERN_PROCARGS2. Only test for our own marker, never
            # decode, log or persist any process arguments or environment.
            mib = (ctypes.c_int * 3)(1, 49, pid)
            size = ctypes.c_size_t(os.sysconf("SC_ARG_MAX"))
            buf = ctypes.create_string_buffer(size.value)
            if ctypes.CDLL(None).sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
                return None
            tagged = tag in buf.raw[:size.value]
        elif sys.platform.startswith("linux"):
            tagged = tag in b"\0" + Path(f"/proc/{pid}/environ").read_bytes()
        else:
            return None
        return pgid if tagged and os.getpgid(pid) == pgid else None
    except OSError:
        return None


@contextmanager
def _defer_worker_cancellation() -> Iterator[list[int]]:
    """Do not die between Popen and registration, or interrupt synchronous cleanup."""
    pending: list[int] = []
    saved = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            saved[sig] = signal.signal(sig, lambda number, frame: pending.append(number))
    try:
        yield pending
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)
        if pending:
            if pending[0] == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(128 + pending[0])


def run_supervised_process(
    cmd: Sequence[str], *, timeout: float, cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None, input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Own a fresh process group through lock release, even across nested setsid()."""
    try:
        from fast_worker.executor import _force_kill_and_reap_pgid
        from fast_worker.placement import list_descendant_tree, list_pgid_pids
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker":
            raise
        # A standalone fast-shared installation has no scheduler dependency.
        _force_kill_and_reap_pgid = None

    token = "FAST_BENCH_OWNER_" + os.urandom(16).hex()
    tag = f"\0{token}=1\0".encode()
    child_env = {**(env if env is not None else os.environ), token: "1"}
    previous = _orphan_candidates() if _force_kill_and_reap_pgid else set()
    with _defer_worker_cancellation() as cancelled:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=child_env, text=True, start_new_session=True,
            stdin=subprocess.PIPE if input_text is not None else None,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        groups: set[int] = set()
        deadline = time.monotonic() + timeout
        timed_out = None
        stdout = stderr = ""
        try:
            while not cancelled:
                try:
                    remaining = max(0, deadline - time.monotonic())
                    kwargs = {"input": input_text} if input_text is not None else {}
                    stdout, stderr = proc.communicate(timeout=min(remaining, 0.25), **kwargs)
                    break
                except subprocess.TimeoutExpired as exc:
                    input_text = None  # communicate resumes the original input after timeout
                    if time.monotonic() >= deadline or proc.poll() is not None:
                        exc.timeout = timeout
                        timed_out = exc
                        raise
                    if _force_kill_and_reap_pgid:
                        _, current = list_descendant_tree(proc.pid, proc.pid)
                        groups.update(g for g in current if g != proc.pid)
        finally:
            try:
                if proc.returncode is not None:
                    # communicate() reaped the leader. Never signal a recycled
                    # group ID, even when a stale snapshot still names it.
                    try:
                        os.getpgid(proc.pid)
                    except ProcessLookupError:
                        pass
                    else:
                        raise RuntimeError("benchmark coordinator PID was reused")
                if _force_kill_and_reap_pgid:
                    candidates = _orphan_candidates() - previous
                    for group in groups:
                        candidates.update(list_pgid_pids(group))
                    owned: set[int] = set()
                    for pid in candidates:
                        group = _owned_group(pid, tag)
                        if group is None or group in owned:
                            continue
                        # The original coordinator may already be gone. Follow
                        # the orphan's own tree before killing any of its peers.
                        owned.add(group)
                        members, _ = list_descendant_tree(pid, group)
                        for member in members:
                            if member != pid and (child_group := _owned_group(member, tag)) is not None:
                                owned.add(child_group)
                    if proc.returncode is None or owned or list_pgid_pids(proc.pid):
                        _force_kill_and_reap_pgid(proc, proc.pid, extra_pgids=owned, wait_sec=3)
                        if proc.poll() is None or any(list_pgid_pids(g) for g in {*owned, proc.pid}):
                            raise RuntimeError("benchmark worker teardown could not be verified")
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=3)
                if timed_out is not None:
                    # A deadline can interrupt communicate before it reads the
                    # final diagnostics. A retry returns the full buffers, so
                    # replace the partial capture instead of appending to it.
                    try:
                        timed_out.output, timed_out.stderr = proc.communicate(timeout=0.25)
                    except (subprocess.TimeoutExpired, OSError, ValueError):
                        pass  # Preserve the original capture and timeout.
            finally:
                if timed_out is not None:
                    timed_out.returncode = proc.returncode
                for stream in (getattr(proc, name, None) for name in ("stdin", "stdout", "stderr")):
                    if stream is not None:
                        stream.close()
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def run_isolated_json_worker(
    cmd: Sequence[str],
    *,
    worker_out_arg: str | None = "--worker-out-file",
    worker_out_file: str | Path | None = None,
    marker: str | None = None,
    markers: Sequence[str] | None = None,
    timeout_sec: float = 300.0,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    skip_exit_codes: Sequence[int] = (EXIT_SKIP,),
    stderr_tail_lines: int = 20,
) -> dict[str, Any]:
    """Run an isolated worker subprocess and extract its structured JSON result.

    Launches in a fresh session (``start_new_session=True``), supervises
    nested workers through exit or cancellation, and supports atomic
    ``--worker-out-file`` output with substring marker fallback, handles
    ``EXIT_SKIP == 3`` cleanly, and returns a 20-line stderr tail on exit.
    """
    eff_markers: tuple[str, ...] = tuple(
        m for m in ([marker] if marker else []) + list(markers or ()) if m
    )
    eff_env = dict(os.environ)
    if env:
        eff_env.update({str(k): str(v) for k, v in env.items()})

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    out_path: Path | None = Path(worker_out_file) if worker_out_file is not None else None
    worker_cmd = list(cmd)
    if worker_out_arg:
        if worker_out_arg in worker_cmd:
            idx = worker_cmd.index(worker_out_arg)
            if out_path is None and idx + 1 < len(worker_cmd):
                out_path = Path(worker_cmd[idx + 1])
        else:
            if out_path is None:
                tmp_ctx = tempfile.TemporaryDirectory(prefix="fs_worker_")
                out_path = Path(tmp_ctx.name) / "worker_out.json"
            worker_cmd.extend([worker_out_arg, str(out_path)])

    try:
        try:
            proc = run_supervised_process(worker_cmd, cwd=cwd, env=eff_env, timeout=float(timeout_sec))
            out_s, err_s = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            full_out = _coerce_subprocess_text(exc.stdout)
            full_err = _coerce_subprocess_text(exc.stderr)
            return {
                "status": "timeout",
                "returncode": getattr(exc, "returncode", None),
                "payload": None,
                "source": None,
                "timed_out": True,
                "stderr_tail": _tail_lines(full_err, stderr_tail_lines),
                "stdout": full_out,
                "stderr": full_err,
            }

        out_s = _coerce_subprocess_text(out_s)
        err_s = _coerce_subprocess_text(err_s)
        rc = int(proc.returncode or 0)

        payload: Any | None = None
        source: str | None = None
        parse_error: str | None = None
        if out_path is not None and out_path.is_file():
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                source = "out_file"
            except Exception as exc:
                parse_error = f"invalid worker_out_file JSON: {exc}"
        if payload is None and eff_markers:
            for stream_text in (out_s, err_s):
                payload = _extract_marked_json(stream_text, eff_markers)
                if payload is not None:
                    source = "marker"
                    break

        stderr_tail = _tail_lines(err_s, stderr_tail_lines)
        if rc in set(skip_exit_codes):
            status = "skipped"
        elif rc == 0 and payload is not None:
            status = "ok"
        else:
            status = "failed"
        res: dict[str, Any] = {
            "status": status,
            "returncode": rc,
            "payload": payload,
            "source": source,
            "timed_out": False,
            "stderr_tail": stderr_tail,
            "stdout": out_s,
            "stderr": err_s,
        }
        if parse_error is not None and status == "failed":
            res["parse_error"] = parse_error
        return res
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def summarize_cold_warm_latencies(
    *,
    cold_load_ms: float | None = None,
    cold_first_infer_ms: float | None = None,
    warm_latencies_ms: Sequence[float] = (),
) -> dict[str, Any]:
    """Summarize separate cold model-load/specialization cost vs. warm steady-state latencies."""
    warm = [float(x) for x in warm_latencies_ms if float(x) >= 0.0]
    cold_load = round(float(cold_load_ms), 3) if cold_load_ms is not None else None
    cold_first = round(float(cold_first_infer_ms), 3) if cold_first_infer_ms is not None else None
    cold_total: float | None = None
    if cold_load is not None or cold_first is not None:
        cold_total = round((cold_load or 0.0) + (cold_first or 0.0), 3)

    if warm:
        arr = np.asarray(warm, dtype=np.float64)
        warm_med = round(float(np.median(arr)), 3)
        warm_p95 = round(float(np.percentile(arr, 95)), 3)
        warm_min = round(float(np.min(arr)), 3)
        warm_max = round(float(np.max(arr)), 3)
    else:
        warm_med = None
        warm_p95 = None
        warm_min = None
        warm_max = None

    cold_to_warm_ratio: float | None = None
    if warm_med is not None and warm_med > 0.0:
        cold_ref = cold_first if cold_first is not None else cold_total
        if cold_ref is not None:
            cold_to_warm_ratio = round(cold_ref / warm_med, 3)

    return {
        "cold_load_ms": cold_load,
        "cold_first_infer_ms": cold_first,
        "cold_total_ms": cold_total,
        "warm_count": len(warm),
        "warm_median_ms": warm_med,
        "warm_p95_ms": warm_p95,
        "warm_min_ms": warm_min,
        "warm_max_ms": warm_max,
        "cold_to_warm_ratio": cold_to_warm_ratio,
    }


def sample_host_swap_used_mib() -> float | None:
    """Return current macOS swap usage in MiB, preserving missing measurements."""
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)", out, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    scale = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}.get(unit, 1.0)
    return round(val * scale, 2)


def read_host_swap_used_mib() -> float:
    """Retain the legacy zero fallback for callers outside strict qualification."""
    return sample_host_swap_used_mib() or 0.0


class InsufficientUmaHeadroomError(RuntimeError):
    """Raised when post-lock host available unified memory is below `min_free_mem_gib` (`fs-1u5t`)."""

    def __init__(
        self,
        message: str,
        *,
        available_gib: float,
        required_gib: float,
        label: str = "",
        lock_path: str = "",
    ) -> None:
        super().__init__(message)
        self.available_gib = float(available_gib)
        self.required_gib = float(required_gib)
        self.label = str(label)
        self.lock_path = str(lock_path)


def read_host_free_mem_gib() -> float | None:
    """Return current host available unified memory in GiB (`1024**3`), or `None` if unavailable.

    On macOS, delegates to `fast_shared.runtime_lessons.sample_host_memory()` (zero-subprocess
    Mach `host_statistics64(HOST_VM_INFO64)`). On Linux, reads `MemAvailable` from `/proc/meminfo`.
    """
    if platform.system() == "Darwin":
        from .runtime_lessons import sample_host_memory

        snap = sample_host_memory()
        if snap.host_mem_bytes <= 0 and snap.source == "fallback":
            return None
        return round(float(snap.available_gb), 3)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / (1024.0 * 1024.0), 3)
        except OSError:
            return None
    return None


def _validate_min_free_mem_gib(min_free_mem_gib: float | None) -> float | None:
    if min_free_mem_gib is None:
        return None
    if isinstance(min_free_mem_gib, (bool, np.bool_)):
        raise ValueError(f"min_free_mem_gib must be finite and >= 0.0, got {min_free_mem_gib!r}")
    req = float(min_free_mem_gib)
    if not math.isfinite(req) or req < 0.0:
        raise ValueError(f"min_free_mem_gib must be finite and >= 0.0, got {min_free_mem_gib!r}")
    return req


def check_uma_headroom(
    min_free_mem_gib: float,
    *,
    label: str = "workload",
    lock_path: str | Path = "",
    reader: Callable[[], float | None] | None = None,
) -> float | None:
    """Verify host available unified memory meets `min_free_mem_gib` before multi-GB loads (`fs-1u5t`).

    Returns measured available GiB (or `None` when `min_free_mem_gib == 0.0` or the OS probe is
    unavailable). Raises `InsufficientUmaHeadroomError` with actionable remediation details when
    available host memory is strictly below `min_free_mem_gib`.
    """
    req = _validate_min_free_mem_gib(min_free_mem_gib)
    assert req is not None
    if req <= 0.0:
        return None
    avail = (reader if reader is not None else read_host_free_mem_gib)()
    if avail is None:
        return None
    avail_f = float(avail)
    if not math.isfinite(avail_f):
        return None
    if avail_f < req:
        lp_str = str(lock_path) if lock_path else "none"
        raise InsufficientUmaHeadroomError(
            f"Insufficient UMA headroom for {label!r} (lock={lp_str}): "
            f"available={avail_f:.2f} GiB < required min_free_mem_gib={req:.2f} GiB. "
            f"Wait for or stop competing multi-GB processes outside the lock "
            f"(check `fast-bench-check --check-ps`), or lower `--min-free-mem-gib` "
            f"if the workload fits safely in remaining RAM.",
            available_gib=avail_f,
            required_gib=req,
            label=str(label),
            lock_path=lp_str,
        )
    return round(avail_f, 3)


_SWAP_WINDOW_LIVE_KEYS: frozenset[str] = frozenset({"hold_s", "swap_end_mib", "swap_delta_mib"})
_SWAP_KEYS_PASS_WINDOW_S: float = 0.005
GPU_LOCK_HELD_PATH_ENV: str = "FAST_SILICON_GPU_LOCK_HELD_PATH"
DEFAULT_M4_GPU_LOCK_PATH: str = "/tmp/m4_gpu_validation.lock"
DEFAULT_M5_GPU_LOCK_PATH: str = "/tmp/m5_gpu_validation.lock"
_DEFAULT_M4_LOCK_PATH: str = DEFAULT_M4_GPU_LOCK_PATH
_M5_BRAND_RE = re.compile(r"\bm5\b", re.IGNORECASE)


def _probe_host_cpu_brand_stdlib() -> str:
    """Best-effort pure-stdlib macOS chip brand probe (zero MLX import)."""
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
    except Exception:
        return ""


def resolve_default_gpu_lock_path(
    hw: Mapping[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Canonical chip-aware default GPU validation lock path (zero MLX import).

    Priority:
      1. Inherited ``FAST_SILICON_GPU_LOCK_HELD_PATH`` environment variable (if non-empty).
      2. M5-family chip (``M5``, ``M5 Pro``, ``M5 Max``, ``M5 Ultra``) -> ``/tmp/m5_gpu_validation.lock``.
      3. All other hosts (M1-M4 / Linux / fallback) -> ``/tmp/m4_gpu_validation.lock``.
    """
    source = os.environ if env is None else env
    held_path = str(source.get(GPU_LOCK_HELD_PATH_ENV, "") or "").strip()
    if held_path:
        return Path(held_path)

    chip_family = ""
    brand = ""
    if hw is not None:
        chip_family = str(hw.get("chip_family") or hw.get("chip") or "").strip()
        brand = str(hw.get("brand") or "").strip()
    if not chip_family and not brand:
        brand = _probe_host_cpu_brand_stdlib()

    if chip_family.lower().startswith("m5") or bool(_M5_BRAND_RE.search(brand)):
        return Path(DEFAULT_M5_GPU_LOCK_PATH)
    return Path(DEFAULT_M4_GPU_LOCK_PATH)


def _effective_default_gpu_lock_path() -> str:
    """Return active default GPU lock path, honoring test monkeypatches on ``DEFAULT_GPU_LOCK_PATH``."""
    if DEFAULT_GPU_LOCK_PATH != _INITIAL_DEFAULT_GPU_LOCK_PATH:
        return DEFAULT_GPU_LOCK_PATH
    return str(resolve_default_gpu_lock_path())


def is_gpu_lock_inherited(lock_path: str | Path | None = None) -> bool:
    """Return True if an ancestor process already holds the exclusive GPU lock on ``lock_path``."""
    eff_default = _effective_default_gpu_lock_path()
    eff_target = str(lock_path).strip() if lock_path is not None and str(lock_path).strip() else eff_default
    resolved = os.path.realpath(eff_target)
    held_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV, "").strip()
    if held_path and os.path.realpath(held_path) == resolved:
        return True
    raw_held_paths = os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "")
    if resolved in {p for p in raw_held_paths.split(os.pathsep) if p}:
        return True
    m4_real = os.path.realpath(DEFAULT_M4_GPU_LOCK_PATH)
    m5_real = os.path.realpath(DEFAULT_M5_GPU_LOCK_PATH)
    def_real = os.path.realpath(eff_default)
    if os.environ.get("M4_GPU_LOCK_HELD") == "1" and resolved != m5_real and resolved in {m4_real, def_real}:
        return True
    if (
        os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        and not held_path
        and resolved in {m4_real, m5_real, def_real}
    ):
        return True
    return False


class SwapWindowInfo(dict[str, Any]):
    """Live telemetry mapping returned by `locked_swap_window` (`fs-mdwd`, `fs-1u5t`).

    Serializing (`json.dumps(info)`, `dict(info)`, `{**info}`, `info.copy()`, `info.items()`,
    `info.snapshot()`) or reading live fields (`hold_s`, `swap_end_mib`, `swap_delta_mib`)
    inside the `with` block automatically refreshes from the live system so receipts serialized
    before `__exit__` never silently record stale `hold_s=0.0, swap_delta_mib=0.0`.
    """

    def __init__(
        self,
        *,
        label: str,
        lock_path: str,
        t_acq: float,
        wait_s: float,
        swap_start_mib: float,
        min_free_mem_gib: float | None = None,
        free_mem_gib_start: float | None = None,
        inherited: bool = False,
        dvfs_prewarm: dict[str, Any] | None = None,
    ) -> None:
        init_data: dict[str, Any] = {
            "label": label,
            "lock_path": lock_path,
            "wait_s": round(wait_s, 4),
            "hold_s": 0.0,
            "swap_start_mib": swap_start_mib,
            "swap_end_mib": swap_start_mib,
            "swap_delta_mib": 0.0,
            "finalized": False,
        }
        if inherited:
            init_data["inherited"] = True
        if min_free_mem_gib is not None:
            init_data["min_free_mem_gib"] = round(float(min_free_mem_gib), 3)
            init_data["free_mem_gib_start"] = (
                round(float(free_mem_gib_start), 3) if free_mem_gib_start is not None else None
            )
        if dvfs_prewarm is not None:
            init_data["dvfs_prewarm"] = dvfs_prewarm
        super().__init__(init_data)
        self._t_acq = float(t_acq)
        self._finalized = False
        self._keys_pending: set[str] = set()
        self._keys_refresh_t: float = 0.0

    def _refresh_live(self) -> None:
        if self._finalized:
            return
        swap_now = read_host_swap_used_mib()
        swap_start = float(dict.__getitem__(self, "swap_start_mib"))
        dict.__setitem__(self, "hold_s", round(time.perf_counter() - self._t_acq, 4))
        dict.__setitem__(self, "swap_end_mib", swap_now)
        dict.__setitem__(self, "swap_delta_mib", round(swap_now - swap_start, 2))

    def _arm_keys_pass(self) -> None:
        self._refresh_live()
        if not self._finalized:
            self._keys_pending = set(_SWAP_WINDOW_LIVE_KEYS)
            self._keys_refresh_t = time.perf_counter()

    def _maybe_refresh_for_key(self, key: Any) -> None:
        if self._finalized or key not in _SWAP_WINDOW_LIVE_KEYS:
            return
        if key in self._keys_pending and (time.perf_counter() - self._keys_refresh_t) < _SWAP_KEYS_PASS_WINDOW_S:
            self._keys_pending.discard(key)
            return
        self._keys_pending.clear()
        self._refresh_live()

    def snapshot(self) -> dict[str, Any]:
        """Refresh `hold_s`, `swap_end_mib`, and `swap_delta_mib` in place and return a plain dict copy."""
        self._refresh_live()
        return dict(super().items())

    def finalize(self) -> dict[str, Any]:
        """Idempotently capture final post-work swap/hold telemetry and freeze values."""
        if not self._finalized:
            self._refresh_live()
            self._finalized = True
            self._keys_pending.clear()
            dict.__setitem__(self, "finalized", True)
        return dict(super().items())

    def keys(self) -> Any:
        self._arm_keys_pass()
        return super().keys()

    def items(self) -> Any:
        self._refresh_live()
        return super().items()

    def values(self) -> Any:
        self._refresh_live()
        return super().values()

    def copy(self) -> dict[str, Any]:
        return self.snapshot()

    def __copy__(self) -> dict[str, Any]:
        return self.snapshot()

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return copy.deepcopy(self.snapshot(), memo)

    def __iter__(self) -> Iterator[str]:
        self._arm_keys_pass()
        return super().__iter__()

    def __getitem__(self, key: str) -> Any:
        self._maybe_refresh_for_key(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._maybe_refresh_for_key(key)
        return super().get(key, default)

    def __repr__(self) -> str:
        self._refresh_live()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._refresh_live()
        return super().__eq__(other)

    def __or__(self, other: Any) -> Any:
        if not isinstance(other, Mapping):
            return NotImplemented
        return self.snapshot() | dict(other)

    def __ror__(self, other: Any) -> Any:
        if not isinstance(other, Mapping):
            return NotImplemented
        return dict(other) | self.snapshot()


@contextmanager
def locked_swap_window(
    lock_path: str | Path | None = None,
    *,
    label: str = "gpu_window",
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> Iterator[SwapWindowInfo]:
    """Acquire exclusive `flock` FIRST (or honor inherited ancestor lock), enforce optional `min_free_mem_gib` UMA headroom, then sample post-lock `swap_start_mib` (`fs-wvqg`, `fs-mdwd`, `fs-1u5t`)."""
    import fcntl

    req_min_free = _validate_min_free_mem_gib(min_free_mem_gib)
    explicit_path = str(lock_path).strip() if lock_path is not None else ""
    lp = Path(explicit_path).expanduser() if explicit_path else Path(_effective_default_gpu_lock_path())
    inherited = is_gpu_lock_inherited(lp)
    t_req = time.perf_counter()
    fd: int | None = None
    locked = False
    info: SwapWindowInfo | None = None
    try:
        if not inherited:
            lp.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        t_acq = time.perf_counter()
        free_mem_start: float | None = None
        if req_min_free is not None and req_min_free > 0.0:
            free_mem_start = check_uma_headroom(
                req_min_free,
                label=str(label),
                lock_path=str(lp),
                reader=free_mem_reader,
            )
        swap_start = read_host_swap_used_mib()
        dvfs_prewarm_info: dict[str, Any] | None = None
        if _is_env_dvfs_prewarm_enabled():
            try:
                dvfs_prewarm_info = maybe_auto_dvfs_prewarm_from_env()
            except Exception as exc:
                dvfs_prewarm_info = {
                    "triggered": True,
                    "ran": False,
                    "requested_duration_ms": 15.0,
                    "elapsed_ms": 0.0,
                    "source": FAST_WORKER_DVFS_PREWARM_ENV,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        info = SwapWindowInfo(
            label=str(label),
            lock_path=str(lp),
            t_acq=t_acq,
            wait_s=t_acq - t_req,
            swap_start_mib=swap_start,
            min_free_mem_gib=req_min_free,
            free_mem_gib_start=free_mem_start,
            inherited=inherited,
            dvfs_prewarm=dvfs_prewarm_info,
        )
        yield info
    finally:
        if info is not None:
            info.finalize()
        if locked and fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        if fd is not None:
            os.close(fd)


@contextmanager
def optional_locked_swap_window(
    lock_path: str | Path | None = None,
    *,
    label: str = "gpu_window",
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> Iterator[SwapWindowInfo | None]:
    """Wrap a workload in `locked_swap_window` when `lock_path` is provided, else enforce optional UMA headroom with zero lock overhead (`fs-1u5t`)."""
    req_min_free = _validate_min_free_mem_gib(min_free_mem_gib)
    if lock_path is None or not str(lock_path).strip():
        if req_min_free is not None and req_min_free > 0.0:
            check_uma_headroom(
                req_min_free,
                label=str(label),
                lock_path="none",
                reader=free_mem_reader,
            )
        yield None
        return
    with locked_swap_window(
        lock_path,
        label=label,
        min_free_mem_gib=req_min_free,
        free_mem_reader=free_mem_reader,
    ) as info:
        yield info


_INITIAL_DEFAULT_GPU_LOCK_PATH: str = str(resolve_default_gpu_lock_path(env={}))
DEFAULT_GPU_LOCK_PATH: str = _INITIAL_DEFAULT_GPU_LOCK_PATH

_CANONICAL_HOME_PKG_MAP: dict[str, str] = {
    "public-bge-small": "fast-bge-small",
    "coreml-bge-small": "fast-bge-small",
    "public-embeddinggemma-2": "fast-embeddinggemma-2",
    "coreai-embeddinggemma-2": "fast-embeddinggemma-2",
    "coreml-embeddinggemma-2-fp16": "fast-embeddinggemma-2",
    "coreml-embeddinggemma-2-int8": "fast-embeddinggemma-2",
    "public-pplx": "fast-pplx",
    "public-laya": "fast-decision-models",
    "coreai-laya": "fast-decision-models",
    "coreml-laya": "fast-decision-models",
    "public-kev-0.8b": "fast-decision-models",
    "coreml-kev-0.8b": "fast-decision-models",
    "public-gemma4": "fast-gemma4",
    "public-qwen3.5": "fast-qwen3",
    "public-qwen4": "fast-qwen4",
    "public-gpt-oss": "fast-gpt-oss",
    "coreai-qwen3.5-4b": "fast-qwen3",
    "coreai-gemma4": "fast-gemma4",
    "fast-gemma4-vision": "fast-gemma4",
    "fast-embeddinggemma-2-vision": "fast-embeddinggemma-2",
    "fast-pplx-vision": "fast-pplx",
    "public-ovis-mlx-vlm": "fast-ocr",
    "public-apple-vision": "fast-ocr",
    "public-pypdfium2": "fast-ocr",
    "public-glm-ocr-mlx-vlm": "fast-ocr",
    "public-lightonocr2-mlx-vlm": "fast-ocr",
    "public-nuextract3-mlx-vlm": "fast-ocr",
    "public-deepseek-ocr2-mlx-vlm": "fast-ocr",
    "public-paddleocr-vl-mlx-vlm": "fast-ocr",
    "public-nemotron-parse-mlx-vlm": "fast-ocr",
    "public-rapidocr": "fast-ocr",
    "public-tesseract": "fast-ocr",
    "public-docling": "fast-ocr",
    "public-marker": "fast-ocr",
}
_DEFAULT_HOME_ENV_VARS: dict[str, str] = {
    "fast-bge-small": "FAST_BGE_SMALL_HOME",
    "fast-embeddinggemma-2": "FAST_EMBEDDINGGEMMA2_HOME",
    "fast-pplx": "FAST_PPLX_HOME",
    "fast-decision-models": "FAST_DECISION_MODELS_HOME",
    "fast-gemma4": "FAST_GEMMA4_HOME",
    "fast-qwen3": "FAST_QWEN3_HOME",
    "fast-qwen4": "FAST_QWEN4_HOME",
    "fast-gpt-oss": "FAST_GPT_OSS_HOME",
    "fast-ocr": "FAST_OCR_HOME",
}


def _find_monorepo_root(explicit_root: str | Path | None = None) -> Path:
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "packages").is_dir():
            return parent
    cwd = Path.cwd().resolve()
    for cand in (cwd, *cwd.parents):
        if (cand / "packages").is_dir():
            return cand
    return here.parents[4] if len(here.parents) > 4 else cwd


def resolve_package_home(
    pkg_name: str,
    *,
    env_var: str | None = None,
    repo_root: str | Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve effective home directory for ``pkg_name``, preferring explicit env or most-complete artifacts.

    Resolution order (pure filesystem, zero subprocesses):
      1. Explicit ``env_var`` (or canonical ``FAST_*_HOME``) wins unconditionally.
      2. Explicit ``FAST_ARTIFACTS_ROOT`` short-circuits sibling/worktree/cache discovery
         (comparing only ``mono_home`` vs ``art_target``, with higher completeness winning
         and ties favoring ``mono_home`` when staged).
      3. Score candidate homes by ``artifact_completeness_score`` (``weights + ane_models``
         strictly beats ``weights``-only partial caches; ties preserve precedence):
         ``<repo_root>/packages/<base_pkg>``, direct sibling ``<repo_root>.parent/<base_pkg>``,
         linked git worktree primary-repo package & sibling, and ``$HOME/.cache/<base_pkg>``
         (when ``base_env is None`` or a concrete non-tilde ``"HOME"`` is in ``base_env``).
      4. Otherwise returns ``<repo_root>/packages/<base_pkg>``.
    """
    env = os.environ if base_env is None else base_env
    base_pkg = _CANONICAL_HOME_PKG_MAP.get(pkg_name, pkg_name)
    eff_env_var = env_var or _DEFAULT_HOME_ENV_VARS.get(base_pkg) or f"{base_pkg.upper().replace('-', '_')}_HOME"
    explicit = (env.get(eff_env_var) or "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()

    root = _find_monorepo_root(repo_root)
    mono_home = root / "packages" / base_pkg

    art_root_env = (env.get("FAST_ARTIFACTS_ROOT") or "").strip()
    if art_root_env:
        art_root = Path(art_root_env).expanduser().resolve()
        pkg_art = art_root / base_pkg
        try:
            pkg_has_art = (pkg_art / "artifacts").exists()
        except OSError:
            pkg_has_art = False
        try:
            root_has_art = (art_root / "artifacts").exists()
        except OSError:
            root_has_art = False
        art_target = pkg_art if (pkg_has_art or not root_has_art) else art_root
        mono_score = artifact_completeness_score(mono_home)
        if mono_score >= (2, 0, 0) and mono_score >= artifact_completeness_score(art_target):
            return mono_home
        return art_target

    candidates: list[Path] = [mono_home, root.parent / base_pkg]

    primary_root = resolve_git_worktree_primary_root(root)
    if primary_root is not None:
        candidates.append(primary_root / "packages" / base_pkg)
        candidates.append(primary_root.parent / base_pkg)

    if base_env is None:
        try:
            candidates.append(Path.home() / ".cache" / base_pkg)
        except (OSError, RuntimeError):
            pass
    else:
        home_env = (env.get("HOME") or "").strip()
        if home_env and not home_env.startswith("~"):
            candidates.append(Path(home_env) / ".cache" / base_pkg)

    seen: set[Path] = set()
    best_path: Path | None = None
    best_score: tuple[int, int, int] = (1, 0, 0)  # Require real artifact content (tier >= 2)
    for raw in candidates:
        try:
            cand = raw.expanduser().resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if cand in seen:
            continue
        seen.add(cand)
        score = artifact_completeness_score(cand)
        if score > best_score:
            best_score = score
            best_path = cand

    return best_path if best_path is not None else mono_home


def resolve_hf_snapshot(
    repo_id: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Resolve a locally cached HuggingFace Hub snapshot directory without network access."""
    slug = f"models--{repo_id.replace('/', '--')}"
    candidate_hubs: list[Path] = []
    if cache_dir is not None:
        base = Path(cache_dir).expanduser()
        candidate_hubs.append(base / "hub")
        candidate_hubs.append(base)
    else:
        hub_env = (os.environ.get("HF_HUB_CACHE") or "").strip()
        if hub_env:
            candidate_hubs.append(Path(hub_env).expanduser())
        hf_home_raw = (os.environ.get("HF_HOME") or "").strip()
        hf_home = Path(hf_home_raw).expanduser() if hf_home_raw else (Path.home() / ".cache" / "huggingface")
        candidate_hubs.append(hf_home / "hub")

    for hub in candidate_hubs:
        repo_dir = hub / slug
        if not repo_dir.is_dir():
            continue
        refs_main = repo_dir / "refs" / "main"
        if refs_main.is_file():
            rev = refs_main.read_text(encoding="utf-8").strip()
            if rev:
                cand = repo_dir / "snapshots" / rev
                if cand.is_dir():
                    return cand
        snaps_dir = repo_dir / "snapshots"
        if snaps_dir.is_dir():
            snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
            if snaps:
                return snaps[-1]
    return None


@contextmanager
def gpu_validation_lock(
    lock_path: str | Path | None = None,
    *,
    label: str = "fast-silicon",
    min_free_mem_gib: float | None = None,
    use_queue: bool = False,
    est_sec: float = 60.0,
    priority: int = 0,
    queue_root: str | Path | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
    poll_sec: float = 0.25,
    verbose: bool = False,
) -> Iterator[SwapWindowInfo | None]:
    """Re-entrant exclusive GPU validation lock with post-lock swap telemetry and optional SJF queueing.

    - Tracks held canonical lock paths via ``FAST_SILICON_GPU_LOCK_PATH`` (``os.pathsep``-delimited)
      so nested re-entry on ANY lock path (default or custom) yields ``None`` without self-deadlock,
      while holding a custom lock never bypasses another lock path or the default lock.
    - With no recorded paths, ``FAST_SILICON_GPU_LOCK_HELD="1"`` covers the default lock.
      The legacy ``M4_GPU_LOCK_HELD="1"`` flag excludes the M5 lock.
    - Otherwise acquires the exclusive lock via EITHER ``fast_shared.gpu_queue.gpu_queue_lock``
      (when ``use_queue=True``, default ``priority=0`` normal) OR direct ``fcntl.flock(fd, LOCK_EX)``
      (when ``use_queue=False``) — never nested, avoiding BSD ``flock(2)`` self-deadlock.
    - Inside that single lock acquisition, enforces optional UMA headroom, creates a live
      ``SwapWindowInfo``, updates lock env vars (restoring prior values on exit), and finalizes
      swap telemetry on exit.
    """
    req_min_free = _validate_min_free_mem_gib(min_free_mem_gib)
    default_lock = _effective_default_gpu_lock_path()
    explicit_path = str(lock_path).strip() if lock_path is not None else ""
    eff_lock = str(Path(explicit_path).expanduser()) if explicit_path else default_lock
    eff_real = os.path.realpath(eff_lock)
    default_real = os.path.realpath(default_lock)
    same_default_lock = (not explicit_path) or (eff_real == default_real)
    is_m5_lock = eff_real == os.path.realpath(DEFAULT_M5_GPU_LOCK_PATH)

    raw_held_paths = os.environ.get("FAST_SILICON_GPU_LOCK_PATH", "")
    held_paths = [p for p in raw_held_paths.split(os.pathsep) if p]
    env_held = (
        (not is_m5_lock and os.environ.get("M4_GPU_LOCK_HELD") == "1")
        or os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
    )
    if (eff_real in held_paths) or (not held_paths and env_held and same_default_lock):
        if req_min_free is not None and req_min_free > 0.0:
            check_uma_headroom(
                req_min_free,
                label=str(label),
                lock_path=eff_lock,
                reader=free_mem_reader,
            )
        yield None
        return

    # Ancestor process (e.g. `fast-gpu-queue run` on M4/M5) passed exact held lock path via
    # GPU_LOCK_HELD_PATH_ENV: inherit without re-flocking and emit a finalized inherited SwapWindowInfo.
    ancestor_held_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV, "").strip()
    if ancestor_held_path and os.path.realpath(ancestor_held_path) == eff_real:
        t_acq = time.perf_counter()
        free_mem_start: float | None = None
        if req_min_free is not None and req_min_free > 0.0:
            free_mem_start = check_uma_headroom(
                req_min_free,
                label=str(label),
                lock_path=eff_lock,
                reader=free_mem_reader,
            )
        swap_start = read_host_swap_used_mib()
        info = SwapWindowInfo(
            label=str(label),
            lock_path=eff_lock,
            t_acq=t_acq,
            wait_s=0.0,
            swap_start_mib=swap_start,
            min_free_mem_gib=req_min_free,
            free_mem_gib_start=free_mem_start,
            inherited=True,
        )
        try:
            yield info
        finally:
            info.finalize()
        return

    @contextmanager
    def _single_exclusive_lock() -> Iterator[float]:
        t_req = time.perf_counter()
        if use_queue:
            from .gpu_queue import DEFAULT_QUEUE_ROOT, gpu_queue_lock

            eff_qroot = DEFAULT_QUEUE_ROOT if queue_root is None else queue_root
            with gpu_queue_lock(
                est_sec=float(est_sec),
                label=str(label),
                priority=int(priority),
                lock_path=eff_lock,
                queue_root=eff_qroot,
                poll_sec=float(poll_sec),
                verbose=bool(verbose),
            ):
                yield t_req
            return

        import fcntl

        lp = Path(eff_lock)
        lp.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o666)
        locked = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            yield t_req
        finally:
            if locked:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)

    with _single_exclusive_lock() as t_req:
        t_acq = time.perf_counter()
        free_mem_start: float | None = None
        if req_min_free is not None and req_min_free > 0.0:
            free_mem_start = check_uma_headroom(
                req_min_free,
                label=str(label),
                lock_path=eff_lock,
                reader=free_mem_reader,
            )
        swap_start = read_host_swap_used_mib()
        info = SwapWindowInfo(
            label=str(label),
            lock_path=eff_lock,
            t_acq=t_acq,
            wait_s=t_acq - t_req,
            swap_start_mib=swap_start,
            min_free_mem_gib=req_min_free,
            free_mem_gib_start=free_mem_start,
        )
        prev_lock_path = os.environ.get("FAST_SILICON_GPU_LOCK_PATH")
        prev_held_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV)
        prev_m4 = os.environ.get("M4_GPU_LOCK_HELD")
        prev_fs = os.environ.get("FAST_SILICON_GPU_LOCK_HELD")
        os.environ["FAST_SILICON_GPU_LOCK_PATH"] = os.pathsep.join([*held_paths, eff_real])
        os.environ[GPU_LOCK_HELD_PATH_ENV] = eff_real
        if same_default_lock:
            if not is_m5_lock:
                os.environ["M4_GPU_LOCK_HELD"] = "1"
            os.environ["FAST_SILICON_GPU_LOCK_HELD"] = "1"
        try:
            yield info
        finally:
            if prev_lock_path is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_PATH", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_PATH"] = prev_lock_path
            if prev_held_path is None:
                os.environ.pop(GPU_LOCK_HELD_PATH_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_PATH_ENV] = prev_held_path
            if same_default_lock:
                if not is_m5_lock:
                    if prev_m4 is None:
                        os.environ.pop("M4_GPU_LOCK_HELD", None)
                    else:
                        os.environ["M4_GPU_LOCK_HELD"] = prev_m4
                if prev_fs is None:
                    os.environ.pop("FAST_SILICON_GPU_LOCK_HELD", None)
                else:
                    os.environ["FAST_SILICON_GPU_LOCK_HELD"] = prev_fs
            info.finalize()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `fast-bench-check` / `ab_bench_harness.py`."""
    p = argparse.ArgumentParser(description="Benchmark quiescence check & ABBA harness utilities.")
    p.add_argument("--check-ps", action="store_true", help="Inspect running processes for GPU/CPU contention")
    p.add_argument("--telemetry", action="store_true", help="Print host/OS/SDK/MLX benchmark telemetry JSON")
    args = p.parse_args(argv)

    if args.telemetry:
        import json

        print(json.dumps(collect_env_telemetry(), indent=2))

    if args.check_ps or not args.telemetry:
        warns = check_system_quiescence()
        if not warns:
            print("QUIESCENT: no heavy GPU/CPU contenders detected.")
        else:
            print(f"CONTENTION WARNING ({len(warns)} process(es)):")
            for w in warns:
                print(f"  {w}")


__all__ = [
    "ANE_DAEMON_PROCESS_NAMES",
    "AneDaemonMemoryProbe",
    "DEFAULT_GPU_LOCK_PATH",
    "DEFAULT_M4_GPU_LOCK_PATH",
    "DEFAULT_M5_GPU_LOCK_PATH",
    "DEFAULT_METAL_TRIP_FRACTION",
    "DEFAULT_PAST_ARM_MARGIN",
    "DEFAULT_ROOFLINE_BW_SANITY_MULTIPLIER",
    "DeviceMemoryGuard",
    "DeviceMemorySnapshot",
    "EXIT_SKIP",
    "FAST_WORKER_DVFS_PREWARM_ENV",
    "FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV",
    "FourBucketMemoryProbe",
    "GPU_LOCK_HELD_PATH_ENV",
    "InsufficientUmaHeadroomError",
    "SUSPECT_DCE_OR_CACHE_HIT_CODE",
    "SwapWindowInfo",
    "apply_safe_wired_limit",
    "check_metal_working_set_headroom",
    "check_roofline_bw_sanity",
    "check_system_quiescence",
    "check_tensor_dtypes",
    "check_uma_headroom",
    "clear_mlx_arena",
    "collect_daemon_four_bucket_metrics",
    "collect_env_telemetry",
    "cos_sim",
    "evict_mapped_files",
    "get_unified_memory_footprint",
    "gpu_validation_lock",
    "interleaved_abba",
    "is_gpu_lock_inherited",
    "locked_swap_window",
    "main",
    "maybe_auto_dvfs_prewarm_from_env",
    "measure_device_memory_snapshot",
    "optional_locked_swap_window",
    "peak_footprint_gb",
    "probe_four_bucket_memory",
    "probe_mapped_files",
    "probe_task_vm_info",
    "read_host_free_mem_gib",
    "read_host_swap_used_mib",
    "read_process_rusage_v6",
    "resolve_default_gpu_lock_path",
    "resolve_hf_snapshot",
    "resolve_host_dram_roofline",
    "resolve_package_home",
    "restore_wired_limit",
    "run_isolated_json_worker",
    "run_supervised_process",
    "summarize_cold_warm_latencies",
    "wired_limit",
    "write_worker_json",
]


if __name__ == "__main__":
    main()
