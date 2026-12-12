"""Pull-based Worker Agent daemon and OS service unit generators for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).

Implements:
- Boot hardware probing and deterministic sanitized ``node_id`` derivation.
- Periodic host burden & Row-61 quiescence heartbeat loop separating managed
  process-group trees from external contenders, plus PGID fork-straggler guard.
- Pull claim loop with the verified two-step ``reserving_strict`` reservation
  state machine (pausing only explicitly ``pausable=True`` CPU jobs, draining
  non-pausable jobs to zero, evicting configured inference servers until
  ``lifecycle.state == "UNLOADED"``, and gating on strict Row-61 quiescence).
- PGID-wide soft demotion and refcounted re-promotion across overlapping
  soft/GPU jobs.
- Non-blocking ``LegacyLockBusyError`` handling with 5s cooldown, immediate
  ``CONTENDED_EXTERNAL`` heartbeat, and zero-retry-burn ``release_job``.
- Per-job lease heartbeat handling ``FencingAbortError (409)`` and
  ``cancel_requested=True``, plus live byte-offset log shipping and full
  ``JobReceipt`` assembly.
- Graceful ``SIGTERM``/``SIGINT`` drain and ``launchd`` (``ProcessType=Interactive``)
  / rootless ``systemd --user`` service unit generators.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field
import hashlib
import inspect
import logging
import math
import os
from pathlib import Path
import platform
import plistlib
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Literal

from . import legacy_lock
from .eviction import (
    EvictionResult,
    IdleEvictHttpHook,
    discover_registered_evict_urls,
    merge_evict_urls,
)
from .executor import (
    ExecutionReceipt,
    ExecutionSpec,
    JobExecutor,
    RunningProcessHandle,
    _force_kill_and_reap_pgid,
)
from .legacy_lock import (
    DEFAULT_M4_LOCK_PATH,
    DEFAULT_M5_LOCK_PATH,
    GENERIC_GPU_LOCK_HELD_ENV,
    GPU_LOCK_HELD_PATH_ENV,
    M4_LOCK_HELD_ENV,
    LegacyLockBusyError,
    canonical_lock_path,
    is_lock_busy,
)
from .models import (
    ANE_WORKLOAD_CLASSES,
    CPU_WORKLOAD_CLASSES,
    GPU_WORKLOAD_CLASSES,
    MEM_WORKLOAD_CLASSES,
    PREEMPT_REQUEUE_EXIT_CODE,
    RECEIPT_SCHEMA_VERSION,
    BurdenState,
    JobReceipt,
    JobRecord,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    QuiesceMode,
    WorkloadClass,
    compute_code_fingerprint,
    compute_valid_row61,
    effective_wall_timeout_sec,
    sanitize_log_line,
)
from .placement import (
    PlacementBackend,
    PlacementRequest,
    build_child_env,
    compute_safe_wired_limit_bytes,
    create_placement_backend,
)
from .protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_LEASE_TTL_SEC,
    AuthError,
    ClaimResult,
    CoordinatorClient,
    FencingAbortError,
    NotFoundError,
    ValidationError,
)
from .quiescence import (
    BurdenAssessment,
    BurdenThresholds,
    QuiescenceReport,
    assess_host_burden,
    format_contender_summary,
    scan_quiescence,
)
from .telemetry import (
    HostBurdenSample,
    HostHardwareProfile,
    TelemetryProbe,
    create_telemetry_probe,
    sanitize_node_id,
)

logger = logging.getLogger(__name__)

_VALID_SERVICE_ROLES: frozenset[str] = frozenset({"up", "serve", "agent"})
_VALID_SERVICE_PLATFORMS: frozenset[str] = frozenset({"launchd", "systemd"})
_EXTERNAL_FLOCK_COOLDOWN_SEC = 5.0
_STRICT_CONTENDED_COOLDOWN_SEC = 5.0
_LOG_SHIP_CHUNK_BYTES = 256 * 1024
_FREE_UMA_RECLAIM_WAIT_SEC = 3.0
_MAX_NODE_ID_LEN = 128
_DEFAULT_LAUNCHD_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_PREFLIGHT_MAX_TIMEOUT_SEC = 30.0
_PREFLIGHT_POLL_SLICE_SEC = 0.05
_PREFLIGHT_MAX_OUTPUT_BYTES = 256 * 1024
_PREFLIGHT_SNIPPET_MAX_CHARS = 400
_CACHED_WEIGHT_EXTENSIONS: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".npz",
    ".mlmodelc",
    ".aimodel",
    ".gguf",
    ".mlx",
)
_MAX_DISCOVERED_WEIGHTS = 256
_MAX_WEIGHT_SCAN_ENTRIES_PER_DIR = 2000
_WEIGHT_SCAN_DEADLINE_SEC = 2.0


# ---------------------------------------------------------------------------
# Node Identity, Weight Cache Discovery & Config
# ---------------------------------------------------------------------------


def _format_chip_slug(chip: str | None) -> str:
    if not isinstance(chip, str):
        return ""
    raw = chip.strip().lower()
    if not raw:
        return ""
    if raw.startswith("apple "):
        raw = raw[len("apple ") :].strip()
    compact = "".join(raw.split())
    if not compact:
        return ""
    cleaned = sanitize_node_id(compact)
    if cleaned == "node" and compact != "node":
        return ""
    return cleaned


def _format_ram_slug(ram_gb: float | None) -> str:
    if ram_gb is None or isinstance(ram_gb, bool):
        return ""
    try:
        val = float(ram_gb)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(val) or val <= 0.0:
        return ""
    return f"{max(1, int(round(val)))}g"


def _lazy_probe_chip_and_ram() -> tuple[str | None, float | None]:
    try:
        from . import telemetry as _telemetry_mod

        probe_fn = getattr(_telemetry_mod, "probe_host_capabilities", None)
        info: Any = None
        if callable(probe_fn):
            info = probe_fn()
        else:
            probe = create_telemetry_probe(enable_ioreport=False)
            try:
                info = probe.probe_hardware()
            finally:
                close_fn = getattr(probe, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

        if isinstance(info, Mapping):
            raw_chip = info.get("chip_family") or info.get("chip") or info.get("arch")
            raw_ram = (
                info.get("mem_gb")
                if info.get("mem_gb") is not None
                else info.get("ram_gb")
            )
        elif info is not None:
            raw_chip = (
                getattr(info, "chip_family", None)
                or getattr(info, "chip", None)
                or getattr(info, "arch", None)
            )
            raw_ram = getattr(info, "mem_gb", None)
            if raw_ram is None:
                raw_ram = getattr(info, "ram_gb", None)
        else:
            raw_chip, raw_ram = None, None

        chip_str = str(raw_chip).strip() if raw_chip else None
        ram_val: float | None = None
        if raw_ram is not None and not isinstance(raw_ram, bool):
            try:
                parsed_ram = float(raw_ram)
                if math.isfinite(parsed_ram) and parsed_ram > 0.0:
                    ram_val = parsed_ram
            except (TypeError, ValueError):
                ram_val = None
        if chip_str:
            return chip_str, ram_val
        mach = platform.machine().strip()
        return (mach or None), ram_val
    except Exception:
        mach = platform.machine().strip()
        return (mach or None), None


def derive_node_id(
    explicit: str | None = None,
    *,
    hostname: str | None = None,
    chip: str | None = None,
    ram_gb: float | None = None,
) -> str:
    """Derive a deterministic, coordinator-safe, leak-safe short node identifier.

    If ``explicit`` is non-empty, sanitizes and returns it directly.
    Otherwise derives an opaque hardware slug ``<chip_slug>-<ram>g-<6-hex-hash>``
    (e.g. ``m4pro-48g-a1b2c3`` or ``arm64-24g-a1b2c3`` / ``node-<6-hex-hash>``)
    so raw machine hostnames never appear in coordinator state or logs.
    """
    if explicit is not None:
        if not isinstance(explicit, str):
            raise ValidationError("node_id must be a string or None")
        raw = explicit.strip()
        if raw:
            cleaned = sanitize_node_id(raw)
            if len(cleaned) > _MAX_NODE_ID_LEN:
                cleaned = cleaned[:_MAX_NODE_ID_LEN].strip("-._") or "node"
            if not cleaned:
                raise ValidationError("derived node_id must be non-empty")
            return cleaned

    seed_host = (
        hostname.strip()
        if isinstance(hostname, str) and hostname.strip()
        else (socket.gethostname().strip() or "localhost")
    )
    short_hash = hashlib.sha256(seed_host.encode("utf-8")).hexdigest()[:6]

    eff_chip = chip
    eff_ram = ram_gb
    if eff_chip is None and eff_ram is None:
        eff_chip, eff_ram = _lazy_probe_chip_and_ram()

    chip_slug = _format_chip_slug(eff_chip)
    ram_slug = _format_ram_slug(eff_ram)

    parts: list[str] = [chip_slug or "node"]
    if ram_slug:
        parts.append(ram_slug)
    parts.append(short_hash)

    cleaned = sanitize_node_id("-".join(parts))
    if len(cleaned) > _MAX_NODE_ID_LEN:
        cleaned = cleaned[:_MAX_NODE_ID_LEN].strip("-._") or f"node-{short_hash}"
    if not cleaned:
        raise ValidationError("derived node_id must be non-empty")
    return cleaned


def _dir_has_weight_files(
    root: Path,
    *,
    max_depth: int = 2,
    max_entries_per_dir: int = _MAX_WEIGHT_SCAN_ENTRIES_PER_DIR,
    deadline_mono: float | None = None,
) -> bool:
    """Return True iff ``root`` contains at least one real weight file or ``.mlmodelc`` bundle."""
    per_dir_cap = max(1, int(max_entries_per_dir))
    try:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return False
        if not root.is_dir():
            return False
        stack: list[tuple[str, int]] = [(os.fspath(root), 0)]
        while stack:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                return False
            cur, depth = stack.pop()
            scanned = 0
            try:
                with os.scandir(cur) as it:
                    for child in it:
                        if deadline_mono is not None and time.monotonic() >= deadline_mono:
                            return False
                        scanned += 1
                        if scanned > per_dir_cap:
                            break
                        name = child.name
                        if name.startswith("."):
                            continue
                        low = name.lower()
                        try:
                            if low.endswith(".mlmodelc"):
                                if child.is_dir(follow_symlinks=True) or child.is_file(
                                    follow_symlinks=True
                                ):
                                    return True
                                continue
                            if low.endswith(_CACHED_WEIGHT_EXTENSIONS):
                                if child.is_file(follow_symlinks=True):
                                    return True
                                continue
                            if depth < max_depth and child.is_dir(follow_symlinks=False):
                                stack.append((child.path, depth + 1))
                        except OSError:
                            continue
            except OSError:
                continue
    except OSError:
        return False
    return False


def _hf_model_dir_has_weights(
    model_dir: Path,
    *,
    max_entries_per_dir: int = _MAX_WEIGHT_SCAN_ENTRIES_PER_DIR,
    deadline_mono: float | None = None,
) -> bool:
    """Return True iff a Hugging Face ``models--*`` cache dir has a snapshot with real weights."""
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        return False
    snapshots_dir = model_dir / "snapshots"
    per_dir_cap = max(1, int(max_entries_per_dir))
    try:
        if not snapshots_dir.is_dir():
            return False
        scanned = 0
        with os.scandir(snapshots_dir) as it:
            for snap in it:
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    return False
                scanned += 1
                if scanned > per_dir_cap:
                    break
                if snap.name.startswith("."):
                    continue
                try:
                    if not snap.is_dir(follow_symlinks=True):
                        continue
                except OSError:
                    continue
                if _dir_has_weight_files(
                    Path(snap.path),
                    max_depth=2,
                    max_entries_per_dir=per_dir_cap,
                    deadline_mono=deadline_mono,
                ):
                    return True
    except OSError:
        return False
    return False


def _hf_model_slugs(dirname: str) -> tuple[str, ...]:
    remainder = dirname[len("models--") :].strip("-")
    if not remainder:
        return ()
    parts = [p for p in remainder.split("--") if p]
    if not parts:
        return ()
    if len(parts) >= 2:
        full_slug = "/".join(parts)
        short_slug = parts[-1]
        return (full_slug, short_slug) if short_slug != full_slug else (full_slug,)
    return (parts[0],)


def discover_cached_weights(
    weights_dirs: Sequence[str | Path] = (),
    *,
    hf_home: str | Path | None = None,
    explicit: Sequence[str] = (),
    max_entries: int = _MAX_DISCOVERED_WEIGHTS,
    max_entries_per_dir: int = _MAX_WEIGHT_SCAN_ENTRIES_PER_DIR,
    deadline_sec: float | None = _WEIGHT_SCAN_DEADLINE_SEC,
) -> tuple[str, ...]:
    """Scan ``$HF_HOME/hub`` and ``weights_dirs`` for complete cached model weights.

    Explicitly ignores README-only / metadata-only incomplete snapshots lacking weight
    files (``.safetensors``, ``.bin``, ``.npz``, ``.mlmodelc``, ``.aimodel``, ``.gguf``,
    ``.mlx``). Normalizes ``models--<org>--<repo>`` into both ``"org/repo"`` and short
    ``"repo"`` slugs, preserves ``explicit`` entries first, deduplicates, sorts discovered
    entries, bounds per-directory entry scans, stops early once ``max_entries`` is reached,
    and enforces a wall-clock scan deadline (default 2.0s) so huge/slow directories never
    stall daemon startup.
    """
    limit = max(0, int(max_entries))
    if limit == 0:
        return ()

    merged: list[str] = []
    seen: set[str] = set()
    for raw_item in explicit:
        item = str(raw_item).strip()
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
            if len(merged) >= limit:
                return tuple(merged)

    needed = limit - len(merged)
    per_dir_cap = max(1, int(max_entries_per_dir))
    deadline_mono: float | None = (
        time.monotonic() + max(0.0, float(deadline_sec))
        if deadline_sec is not None
        else None
    )

    discovered: set[str] = set()

    def _cap_reached() -> bool:
        return len(discovered) >= needed

    def _timed_out() -> bool:
        return deadline_mono is not None and time.monotonic() >= deadline_mono

    def _record_slugs(slugs: Sequence[str]) -> None:
        for slug in slugs:
            if slug and slug not in seen:
                discovered.add(slug)

    hf_hub: Path | None = None
    if not _timed_out():
        if hf_home is not None:
            hf_base = Path(hf_home)
            if (hf_base / "hub").is_dir():
                hf_hub = hf_base / "hub"
            elif hf_base.name == "hub" and hf_base.is_dir():
                hf_hub = hf_base
        else:
            env_hf = os.environ.get("HF_HOME", "").strip()
            hf_base = Path(env_hf) if env_hf else (Path.home() / ".cache" / "huggingface")
            cand_hub = hf_base / "hub"
            if cand_hub.is_dir():
                hf_hub = cand_hub

    if hf_hub is not None and not _cap_reached() and not _timed_out():
        try:
            scanned = 0
            with os.scandir(hf_hub) as it:
                for entry in it:
                    if _cap_reached() or _timed_out():
                        break
                    scanned += 1
                    if scanned > per_dir_cap:
                        break
                    if not entry.name.startswith("models--"):
                        continue
                    try:
                        if not entry.is_dir(follow_symlinks=True):
                            continue
                    except OSError:
                        continue
                    if _hf_model_dir_has_weights(
                        Path(entry.path),
                        max_entries_per_dir=per_dir_cap,
                        deadline_mono=deadline_mono,
                    ):
                        _record_slugs(_hf_model_slugs(entry.name))
        except OSError:
            pass

    for raw_dir in weights_dirs:
        if _cap_reached() or _timed_out():
            break
        base = Path(raw_dir)
        try:
            if not base.is_dir():
                continue
            scanned = 0
            with os.scandir(base) as it:
                for entry in it:
                    if _cap_reached() or _timed_out():
                        break
                    scanned += 1
                    if scanned > per_dir_cap:
                        break
                    name = entry.name
                    if name.startswith("."):
                        continue
                    low = name.lower()
                    try:
                        is_dir = entry.is_dir(follow_symlinks=True)
                    except OSError:
                        continue
                    if not is_dir:
                        try:
                            if low.endswith((".gguf", ".mlx")) and entry.is_file(
                                follow_symlinks=True
                            ):
                                _record_slugs((name,))
                        except OSError:
                            pass
                        continue
                    if name.startswith("models--"):
                        if _hf_model_dir_has_weights(
                            Path(entry.path),
                            max_entries_per_dir=per_dir_cap,
                            deadline_mono=deadline_mono,
                        ):
                            _record_slugs(_hf_model_slugs(name))
                        continue
                    if low.endswith(".mlmodelc") or _dir_has_weight_files(
                        Path(entry.path),
                        max_depth=2,
                        max_entries_per_dir=per_dir_cap,
                        deadline_mono=deadline_mono,
                    ):
                        _record_slugs((name,))
        except OSError:
            continue

    for item in sorted(discovered):
        if item not in seen:
            seen.add(item)
            merged.append(item)
            if len(merged) >= limit:
                break

    return tuple(merged)


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number > 0, got {value!r}")
    res = float(value)
    if not math.isfinite(res) or res <= 0.0:
        raise ValidationError(f"{name} must be a finite number > 0, got {value!r}")
    return res


def _validate_nonneg_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number >= 0, got {value!r}")
    res = float(value)
    if not math.isfinite(res) or res < 0.0:
        raise ValidationError(f"{name} must be a finite number >= 0, got {value!r}")
    return res


def _validate_optional_slot(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{name} must be an integer >= 0 or None, got {value!r}")
    return value


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for a pull-based ``WorkerAgent`` instance."""

    state_dir: Path
    node_id: str | None = None
    gpu_slots: int | None = None
    cpu_slots: int | None = None
    ane_slots: int | None = None
    legacy_gpu_lock_path: str | None = "auto"
    legacy_queue_root: str | Path = legacy_lock.DEFAULT_LEGACY_QUEUE_ROOT
    evict_server_urls: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    has_weights: tuple[str, ...] = ()
    weights_dirs: tuple[str, ...] = ()
    auto_scan_weights: bool = True
    hf_home: str | None = None
    base_repo_dir: Path | None = None
    max_uma_fraction: float = 0.78
    burden_interval_sec: float = 2.0
    claim_poll_sec: float = 0.25
    lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC
    lease_heartbeat_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC
    strict_drain_timeout_sec: float = 300.0
    strict_quiesce_wait_sec: float = 30.0
    drain_grace_sec: float = 30.0
    log_flush_interval_sec: float = 0.25
    max_log_bytes: int = 50 * 1024 * 1024

    def __post_init__(self) -> None:
        if not isinstance(self.state_dir, Path):
            object.__setattr__(self, "state_dir", Path(self.state_dir))
        object.__setattr__(
            self,
            "evict_server_urls",
            tuple(str(u) for u in self.evict_server_urls),
        )
        object.__setattr__(self, "tags", tuple(str(t) for t in self.tags))
        object.__setattr__(self, "has_weights", tuple(str(w) for w in self.has_weights))
        object.__setattr__(self, "weights_dirs", tuple(str(d) for d in self.weights_dirs))
        if not isinstance(self.auto_scan_weights, bool):
            raise ValidationError(
                f"auto_scan_weights must be a boolean, got {self.auto_scan_weights!r}"
            )
        if self.hf_home is not None:
            object.__setattr__(self, "hf_home", os.fspath(self.hf_home))
        if self.base_repo_dir is not None and not isinstance(self.base_repo_dir, Path):
            object.__setattr__(self, "base_repo_dir", Path(self.base_repo_dir))

        _validate_optional_slot(self.gpu_slots, "gpu_slots")
        _validate_optional_slot(self.cpu_slots, "cpu_slots")
        _validate_optional_slot(self.ane_slots, "ane_slots")

        uma = _validate_positive_finite(self.max_uma_fraction, "max_uma_fraction")
        if uma > 1.0:
            raise ValidationError(
                f"max_uma_fraction must be in (0.0, 1.0], got {self.max_uma_fraction!r}"
            )
        object.__setattr__(self, "max_uma_fraction", uma)
        object.__setattr__(
            self,
            "burden_interval_sec",
            _validate_positive_finite(self.burden_interval_sec, "burden_interval_sec"),
        )
        object.__setattr__(
            self,
            "claim_poll_sec",
            _validate_positive_finite(self.claim_poll_sec, "claim_poll_sec"),
        )
        object.__setattr__(
            self,
            "lease_ttl_sec",
            _validate_positive_finite(self.lease_ttl_sec, "lease_ttl_sec"),
        )
        object.__setattr__(
            self,
            "lease_heartbeat_sec",
            _validate_positive_finite(self.lease_heartbeat_sec, "lease_heartbeat_sec"),
        )
        object.__setattr__(
            self,
            "strict_drain_timeout_sec",
            _validate_nonneg_finite(self.strict_drain_timeout_sec, "strict_drain_timeout_sec"),
        )
        object.__setattr__(
            self,
            "strict_quiesce_wait_sec",
            _validate_nonneg_finite(self.strict_quiesce_wait_sec, "strict_quiesce_wait_sec"),
        )
        object.__setattr__(
            self,
            "drain_grace_sec",
            _validate_nonneg_finite(self.drain_grace_sec, "drain_grace_sec"),
        )
        object.__setattr__(
            self,
            "log_flush_interval_sec",
            _validate_positive_finite(self.log_flush_interval_sec, "log_flush_interval_sec"),
        )
        if (
            isinstance(self.max_log_bytes, bool)
            or not isinstance(self.max_log_bytes, int)
            or self.max_log_bytes < 0
        ):
            raise ValidationError(
                f"max_log_bytes must be an integer >= 0, got {self.max_log_bytes!r}"
            )


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _normalize_vm_pressure(raw: str | None) -> str:
    val = (raw or "unknown").strip().lower()
    if val == "warning":
        return "warn"
    return val or "unknown"


def _normalize_thermal_state(raw: str | None) -> str:
    val = (raw or "unknown").strip().lower()
    return val or "unknown"


def _is_strict_job(job: JobRecord) -> bool:
    return (
        job.quiesce == QuiesceMode.STRICT
        or job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
    )


def _job_requires_soft_demotion(job: JobRecord) -> bool:
    return (
        job.quiesce == QuiesceMode.SOFT
        or job.workload_class in GPU_WORKLOAD_CLASSES
    )


def _resolve_legacy_lock_path(
    configured: str | None,
    hw: HostHardwareProfile,
    gpu_cores: int,
) -> str | None:
    if configured is None:
        return None
    raw = configured.strip()
    if not raw:
        return None
    if raw.lower() == "auto":
        if hw.os.lower() != "darwin" or gpu_cores <= 0:
            return None
        chip = (hw.chip_family or "").strip().upper()
        if chip.startswith("M5"):
            return DEFAULT_M5_LOCK_PATH
        return DEFAULT_M4_LOCK_PATH
    return canonical_lock_path(raw)


def _probe_git_state(
    cwd: str | Path | None,
    *,
    timeout_sec: float = 0.5,
) -> tuple[str | None, bool | None]:
    """Capture short 12-char git HEAD and tracked-file dirty flag fail-softly."""
    if cwd is None:
        return None, None
    target = Path(cwd)
    if not target.is_dir():
        return None, None
    eff_timeout = max(0.05, float(timeout_sec))
    try:
        head_res = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(target),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if head_res.returncode != 0:
        return None, None
    git_head = head_res.stdout.strip()
    if not git_head:
        return None, None

    try:
        status_res = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(target),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return git_head, None
    if status_res.returncode != 0:
        return git_head, None
    git_dirty = bool(status_res.stdout.strip())
    return git_head, git_dirty


def _truncate_preflight_snippet(
    text: str,
    *,
    max_chars: int = _PREFLIGHT_SNIPPET_MAX_CHARS,
) -> str:
    cleaned = sanitize_log_line(text, max_len=max_chars) or ""
    if len(text.strip()) > max_chars and len(cleaned) >= max_chars:
        return cleaned[: max(1, max_chars - 3)].rstrip() + "..."
    return cleaned


def _drain_pipe_bounded(pipe: Any, chunks: list[bytes], max_bytes: int) -> None:
    if pipe is None:
        return
    captured = 0
    try:
        while True:
            data = pipe.read(8192)
            if not data:
                break
            if captured < max_bytes:
                keep = data[: max_bytes - captured]
                chunks.append(keep)
                captured += len(keep)
    except (OSError, ValueError):
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def _run_preflight_cmd(
    preflight_cmd: str,
    *,
    cwd: str | Path | None,
    env: dict[str, str],
    timeout_sec: float,
    abort_event: threading.Event | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[bool, int | None, str | None, str]:
    """Run ``preflight_cmd`` via ``/bin/sh -c`` in its own session with abort/timeout PGID reap.

    Polls in short slices (``<= 0.05s``) while draining stdout/stderr on helper threads so
    ``abort_event`` / ``stop_event`` interrupt hanging preflights promptly and
    ``_force_kill_and_reap_pgid`` guarantees stubborn grandchildren are reaped.
    Returns ``(ok, exit_code, error_message, log_text)``.
    """
    eff_timeout = max(0.05, float(timeout_sec))
    if (abort_event is not None and abort_event.is_set()) or (
        stop_event is not None and stop_event.is_set()
    ):
        return False, None, "preflight_aborted", "[fast-worker] preflight aborted\n"

    try:
        proc = subprocess.Popen(
            ["/bin/sh", "-c", preflight_cmd],
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        err = f"preflight_launch_error: {exc}"
        return False, None, err, f"[fast-worker] preflight failed: {err}\n"

    pgid = int(proc.pid)
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_thr = threading.Thread(
        target=_drain_pipe_bounded,
        args=(proc.stdout, out_chunks, _PREFLIGHT_MAX_OUTPUT_BYTES),
        name=f"fw-pf-out-{pgid}",
        daemon=True,
    )
    err_thr = threading.Thread(
        target=_drain_pipe_bounded,
        args=(proc.stderr, err_chunks, _PREFLIGHT_MAX_OUTPUT_BYTES),
        name=f"fw-pf-err-{pgid}",
        daemon=True,
    )
    out_thr.start()
    err_thr.start()

    deadline = time.monotonic() + eff_timeout
    aborted = False
    timed_out = False

    while True:
        if proc.poll() is not None:
            break
        if (abort_event is not None and abort_event.is_set()) or (
            stop_event is not None and stop_event.is_set()
        ):
            aborted = True
            break
        now = time.monotonic()
        remaining = deadline - now
        if remaining <= 0.0:
            timed_out = True
            break
        slice_sec = min(_PREFLIGHT_POLL_SLICE_SEC, max(0.005, remaining))
        if abort_event is not None:
            abort_event.wait(timeout=slice_sec)
        elif stop_event is not None:
            stop_event.wait(timeout=slice_sec)
        else:
            time.sleep(slice_sec)

    if aborted or timed_out:
        # Attempt gentle SIGCONT+SIGTERM first, then guaranteed full-PGID SIGKILL & reap.
        for sig in (signal.SIGCONT, signal.SIGTERM):
            try:
                os.killpg(pgid, sig)
            except OSError:
                break
        term_deadline = time.monotonic() + 0.08
        while proc.poll() is None and time.monotonic() < term_deadline:
            time.sleep(0.01)
        _force_kill_and_reap_pgid(proc, pgid, wait_sec=2.0)

    out_thr.join(timeout=0.5)
    err_thr.join(timeout=0.5)
    stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
    combined_raw = "\n".join(p for p in (stderr.strip(), stdout.strip()) if p)

    if aborted:
        log_text = "[fast-worker] preflight aborted\n"
        if combined_raw:
            log_text += f"{combined_raw}\n"
        return False, None, "preflight_aborted", log_text

    if timed_out:
        snippet = _truncate_preflight_snippet(combined_raw) if combined_raw else ""
        err_msg = (
            f"preflight_timeout: timed out after {eff_timeout:.1f}s"
            + (f": {snippet}" if snippet else "")
        )
        log_text = f"[fast-worker] preflight timed out after {eff_timeout:.1f}s\n"
        if combined_raw:
            log_text += f"{combined_raw}\n"
        return False, None, err_msg, log_text

    rc = proc.returncode
    if rc == 0:
        return True, 0, None, combined_raw
    snippet = _truncate_preflight_snippet(combined_raw) if combined_raw else "non-zero exit"
    err_msg = f"preflight_failed (exit={rc}): {snippet}"
    log_text = f"[fast-worker] preflight failed (exit={rc}): {snippet}\n"
    if combined_raw:
        log_text += f"{combined_raw}\n"
    return False, rc, err_msg, log_text


def _build_node_capabilities(
    hw: HostHardwareProfile,
    config: AgentConfig,
    *,
    code_fingerprint: str = "",
) -> NodeCapabilities:
    gpu_cores = 0 if config.gpu_slots == 0 else int(hw.gpu_cores or 0)
    if config.gpu_slots is not None and config.gpu_slots > 0 and gpu_cores == 0:
        gpu_cores = int(config.gpu_slots)
    has_nax = False if config.gpu_slots == 0 else bool(hw.has_nax)

    ane_cores = 0 if config.ane_slots == 0 else int(hw.ane_cores or 0)
    if config.ane_slots is not None and config.ane_slots > 0 and ane_cores == 0:
        ane_cores = int(config.ane_slots)

    cpu_cores = int(hw.cpu_cores)
    perf_cores = int(hw.perf_cores)
    eff_cores = int(hw.eff_cores)
    has_eff_cores = bool(hw.has_eff_cores)
    if config.cpu_slots is not None:
        cpu_cores = max(0, int(config.cpu_slots))
        perf_cores = min(max(0, perf_cores), cpu_cores)
        eff_cores = min(max(0, eff_cores), max(0, cpu_cores - perf_cores))
        has_eff_cores = eff_cores > 0

    if config.auto_scan_weights:
        merged_weights = list(
            discover_cached_weights(
                config.weights_dirs,
                hf_home=config.hf_home,
                explicit=(*config.has_weights, *hw.has_weights),
            )
        )
    else:
        seen_w: set[str] = set()
        merged_weights = []
        for raw_w in (*config.has_weights, *sorted(hw.has_weights)):
            cleaned_w = str(raw_w).strip()
            if cleaned_w and cleaned_w not in seen_w:
                seen_w.add(cleaned_w)
                merged_weights.append(cleaned_w)

    return NodeCapabilities(
        os=hw.os,
        arch=hw.arch,
        chip_family=hw.chip_family or "",
        hw_model=hw.hw_model,
        mem_gb=hw.mem_gb,
        cpu_cores=cpu_cores,
        perf_cores=perf_cores,
        eff_cores=eff_cores,
        has_eff_cores=has_eff_cores,
        gpu_cores=gpu_cores,
        has_nax=has_nax,
        ane_cores=ane_cores,
        tags=list(config.tags),
        has_weights=merged_weights,
        code_fingerprint=code_fingerprint,
    )


@dataclass
class _ActiveJob:
    job: JobRecord
    fencing_token: int
    handle: RunningProcessHandle | None = None
    phase: str = "starting"  # starting | running | finishing
    uses_legacy_lock: bool = False
    acquiring_legacy_lock: bool = False
    paused_handles: list[RunningProcessHandle] = field(default_factory=list)
    evicted_servers: list[str] = field(default_factory=list)
    abort_event: threading.Event = field(default_factory=threading.Event)
    fencing_aborted: bool = False
    cancel_requested: bool = False
    preempt_requested: bool = False
    preempted_by: str | None = None
    thread: threading.Thread | None = None
    last_output_at: float | None = None
    last_log_line: str | None = None
    git_head: str | None = None
    git_dirty: bool | None = None
    quiesce_degraded: bool = False
    quiesce_degraded_wait_sec: float | None = None
    contender_samples: list[dict[str, Any]] = field(default_factory=list)
    contenders_seen: set[str] = field(default_factory=set)
    run_started_mono: float | None = None
    during_total_ticks: int = 0
    during_contended_ticks: int = 0
    during_consec_contended: int = 0
    during_max_consec_contended: int = 0
    midrun_contender_categories: set[str] = field(default_factory=set)
    contended_midrun: bool = False

    def child_env(self, node_id: str) -> dict[str, str]:
        """The current claim supplies worker identity even if the caller sets these keys."""
        return {
            **self.job.env,
            "FAST_WORKER_JOB_ID": self.job.job_id,
            "FAST_WORKER_NODE_ID": node_id,
            "FAST_WORKER_FENCING_TOKEN": str(self.fencing_token),
            # A release before launch restores attempts and advances the fence.
            # A requeue after launch also retains the preemption record.
            "FAST_WORKER_FIRST_ATTEMPT": "1" if self.job.attempts == 1 and not self.job.preempted_by else "0",
        }


class _LocalLogShipper:
    """Tails a local job log file and ships byte chunks to the coordinator."""

    def __init__(
        self,
        *,
        log_path: Path,
        entry: _ActiveJob,
        node_id: str,
        client: CoordinatorClient,
        interval_sec: float,
        on_fencing_abort: Any,
        on_output_liveness: Callable[[_ActiveJob, float, str | None], None] | None = None,
    ) -> None:
        self._log_path = log_path
        self._entry = entry
        self._node_id = node_id
        self._client = client
        self._interval_sec = max(0.02, float(interval_sec))
        self._on_fencing_abort = on_fencing_abort
        self._on_output_liveness = on_output_liveness
        self._offset = 0
        self._line_tail = ""
        self._flush_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        thread = threading.Thread(
            target=self._run,
            name=f"fw-logship-{self._entry.job.job_id}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(timeout=self._interval_sec):
            if self._entry.fencing_aborted:
                break
            self.flush_once()

    def _extract_liveness_line(self, chunk: bytes) -> str | None:
        text = chunk.decode("utf-8", errors="replace")
        combined = (self._line_tail + text)[-4096:]
        last_non_empty: str | None = None
        for raw_line in reversed(combined.splitlines()):
            cleaned = sanitize_log_line(raw_line)
            if cleaned:
                last_non_empty = cleaned
                break
        if combined.endswith(("\n", "\r")):
            self._line_tail = ""
        else:
            last_nl = max(combined.rfind("\n"), combined.rfind("\r"))
            self._line_tail = combined[last_nl + 1 :] if last_nl >= 0 else combined
        return last_non_empty

    def flush_once(self) -> None:
        if self._entry.fencing_aborted:
            return
        with self._flush_lock:
            if self._entry.fencing_aborted or not self._log_path.exists():
                return
            try:
                with open(self._log_path, "rb") as fh:
                    fh.seek(self._offset)
                    while not self._entry.fencing_aborted:
                        chunk = fh.read(_LOG_SHIP_CHUNK_BYTES)
                        if not chunk:
                            break
                        try:
                            self._client.append_job_logs(
                                self._entry.job.job_id,
                                self._node_id,
                                self._entry.fencing_token,
                                chunk,
                            )
                        except FencingAbortError:
                            self._on_fencing_abort(self._entry, fencing=True)
                            return
                        except Exception:
                            # Keep offset, _line_tail, and liveness unchanged so retries
                            # never fabricate fresh liveness on a stalled job.
                            return
                        self._offset += len(chunk)
                        if self._on_output_liveness is not None:
                            last_line = self._extract_liveness_line(chunk)
                            self._on_output_liveness(self._entry, time.time(), last_line)
            except OSError:
                return

    def _has_trailing_bytes(self) -> bool:
        try:
            return self._log_path.exists() and self._log_path.stat().st_size > self._offset
        except OSError:
            return False

    def stop_and_final_flush(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        backoffs = (0.1, 0.2)
        for attempt in range(3):
            if self._entry.fencing_aborted:
                return
            self.flush_once()
            if self._entry.fencing_aborted or not self._has_trailing_bytes():
                return
            if attempt < len(backoffs):
                time.sleep(backoffs[attempt])


# ---------------------------------------------------------------------------
# WorkerAgent Daemon
# ---------------------------------------------------------------------------


class WorkerAgent:
    """Pull-based multi-machine worker agent daemon."""

    def __init__(
        self,
        client: CoordinatorClient,
        config: AgentConfig,
        *,
        probe: TelemetryProbe | None = None,
        placement: PlacementBackend | None = None,
        executor: JobExecutor | None = None,
        syncer: Any | None = None,
        evictor: Any | None = None,
        quiescence_checker: Any | None = None,
    ) -> None:
        self._client: CoordinatorClient = client
        self._config: AgentConfig = config
        self._state_dir: Path = Path(os.path.realpath(os.fspath(config.state_dir)))
        self._work_root: Path = self._state_dir / "work"
        self._agent_logs_dir: Path = self._state_dir / "agent_logs"

        self._owns_probe = probe is None
        self._probe: TelemetryProbe = (
            probe
            if probe is not None
            else create_telemetry_probe(
                weights_dirs=None if config.auto_scan_weights else (config.weights_dirs or None)
            )
        )

        if executor is not None:
            self._executor: JobExecutor = executor
            self._placement: PlacementBackend = (
                placement
                if placement is not None
                else getattr(executor, "placement_backend", create_placement_backend())
            )
        else:
            self._placement = (
                placement if placement is not None else create_placement_backend()
            )
            self._executor = JobExecutor(placement_backend=self._placement)

        self._syncer: Any | None = syncer
        self._evictor: Any = evictor if evictor is not None else IdleEvictHttpHook()
        self._quiescence_checker: Any | None = quiescence_checker

        self._hw: HostHardwareProfile = self._probe.probe_hardware()
        self._node_id: str = derive_node_id(
            config.node_id,
            hostname=self._hw.hostname or self._hw.node_id or None,
            chip=self._hw.chip_family or self._hw.arch or None,
            ram_gb=self._hw.mem_gb if (self._hw.mem_gb and self._hw.mem_gb > 0.0) else None,
        )
        self._code_fingerprint: str = compute_code_fingerprint()
        self._caps: NodeCapabilities = _build_node_capabilities(
            self._hw,
            config,
            code_fingerprint=self._code_fingerprint,
        )
        resolved_lock = _resolve_legacy_lock_path(
            config.legacy_gpu_lock_path,
            self._hw,
            self._caps.gpu_cores,
        )
        self._node_config: NodeConfig = NodeConfig(
            max_uma_fraction=config.max_uma_fraction,
            legacy_gpu_lock_path=resolved_lock,
            evict_server_urls=list(config.evict_server_urls),
            max_log_mib=max(1, config.max_log_bytes // (1024 * 1024)),
            tags=list(config.tags),
        )

        self._state_lock = threading.RLock()
        self._state_cv = threading.Condition(self._state_lock)
        self._demotion_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._heartbeat_send_lock = threading.Lock()
        self._heartbeat_epoch: int = 0

        self._active_jobs: dict[str, _ActiveJob] = {}
        self._job_threads: set[threading.Thread] = set()
        self._reserving_strict_job_id: str | None = None
        self._coordinator_reserved_strict_job_id: str | None = None
        self._reservation_confirmed_by_coordinator: bool = False
        self._draining: bool = False
        self._shutdown_requested: bool = False
        self._external_flock_until: float = 0.0
        self._strict_contended_until: float = 0.0
        self._legacy_ticket_bridge = legacy_lock.LegacyQueueTicketBridge(
            node_id=self._node_id,
            queue_root=config.legacy_queue_root,
        )
        self._legacy_ticket_handoff_until: float = 0.0

        self._cached_quiescence: QuiescenceReport | None = None
        self._cached_quiescence_mono: float = 0.0
        self._cached_flock_holder: str | None = None
        self._cached_flock_holder_info: legacy_lock.ExternalFlockHolderInfo | None = None
        self._cached_flock_holder_path: str | None = None
        self._cached_flock_holder_mono: float = 0.0
        self._flock_holder_refreshing: bool = False
        self._flock_holder_first_seen_wall: float | None = None
        self._flock_holder_first_seen_mono: float | None = None
        self._flock_holder_tracked_path: str | None = None
        self._flock_holder_tracked_pid: int | None = None
        self._latest_assessment: BurdenAssessment | None = None
        self._latest_telemetry: NodeTelemetry | None = None

        self._started: bool = False
        self._stopped: bool = False
        self._stop_event = threading.Event()
        self._drain_event = threading.Event()
        self._run_wakeup_event = threading.Event()
        self._force_cancel_event = threading.Event()

        self._burden_thread: threading.Thread | None = None
        self._claim_thread: threading.Thread | None = None

    @property
    def node_id(self) -> str:
        return self._node_id

    # -----------------------------------------------------------------------
    # Lifecycle API
    # -----------------------------------------------------------------------

    def start(self) -> None:
        """Register node with coordinator and launch burden & claim worker loops."""
        with self._state_lock:
            if self._started:
                return
            self._stopped = False
            self._stop_event.clear()

        self._state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._state_dir, 0o700)
        except OSError:
            pass
        self._work_root.mkdir(parents=True, exist_ok=True)
        self._agent_logs_dir.mkdir(parents=True, exist_ok=True)

        self._register_with_backoff()

        with self._state_lock:
            if (
                self._stop_event.is_set()
                or self._shutdown_requested
                or self._drain_event.is_set()
            ):
                return
            self._burden_thread = threading.Thread(
                target=self._burden_loop,
                name=f"fw-agent-burden-{self._node_id}",
                daemon=True,
            )
            self._claim_thread = threading.Thread(
                target=self._claim_loop,
                name=f"fw-agent-claim-{self._node_id}",
                daemon=True,
            )
            self._started = True
            self._burden_thread.start()
            self._claim_thread.start()

    def run_forever(self) -> None:
        """Start the agent, handle SIGTERM/SIGINT cleanly, and block until shutdown."""
        installed_signals = False
        prev_sigterm: Any = None
        prev_sigint: Any = None

        if threading.current_thread() is threading.main_thread():
            def _handle_signal(_signum: int, _frame: Any) -> None:
                if not self._drain_event.is_set():
                    self._shutdown_requested = True
                    self._draining = True
                    self._drain_event.set()
                    self._run_wakeup_event.set()
                else:
                    self._force_cancel_event.set()
                    self._run_wakeup_event.set()

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _handle_signal)
            signal.signal(signal.SIGINT, _handle_signal)
            installed_signals = True

        try:
            self.start()
            while not self._stop_event.is_set() and not self._drain_event.is_set():
                self._run_wakeup_event.wait(timeout=0.25)
                if self._drain_event.is_set():
                    break
        finally:
            try:
                self.shutdown()
            finally:
                if installed_signals:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                    signal.signal(signal.SIGINT, prev_sigint)

    def request_drain(self) -> None:
        """Signal the agent to stop claiming new jobs and drain active jobs."""
        self._shutdown_requested = True
        self._draining = True
        self._drain_event.set()
        self._run_wakeup_event.set()
        if self._state_lock.acquire(blocking=False):
            try:
                self._state_cv.notify_all()
            finally:
                self._state_lock.release()

    def _cancel_and_join_job_threads(self) -> None:
        with self._state_lock:
            remaining_entries = list(self._active_jobs.values())
            for entry in remaining_entries:
                entry.cancel_requested = True
                entry.abort_event.set()

        # Cancel any remaining stragglers outside _state_lock (preserving K1 reap-before-unlock).
        max_kill_grace = 0.0
        for entry in remaining_entries:
            max_kill_grace = max(max_kill_grace, float(entry.job.kill_grace_sec))
            handle = entry.handle
            if handle is not None and handle.is_running:
                try:
                    handle.cancel(reason="agent_shutdown")
                except Exception:
                    pass

        # Wait for all active job threads (and their handles) to finish cleanup.
        teardown_deadline = time.monotonic() + max(10.0, max_kill_grace + 10.0)
        while True:
            with self._state_lock:
                threads = [
                    t for t in self._job_threads if t is not threading.current_thread()
                ]
            if not threads:
                break
            rem = teardown_deadline - time.monotonic()
            if rem <= 0.0:
                break
            for thr in threads:
                thr.join(timeout=min(0.25, max(0.01, teardown_deadline - time.monotonic())))

    def shutdown(self, *, grace_sec: float | None = None) -> None:
        """Gracefully drain active jobs up to ``grace_sec``, cancel stragglers, and stop."""
        eff_grace = (
            self._config.drain_grace_sec
            if grace_sec is None
            else max(0.0, float(grace_sec))
        )

        # Wake all waiting loops immediately before serializing teardown on _shutdown_lock.
        with self._state_lock:
            self._shutdown_requested = True
            self._draining = True
            self._drain_event.set()
            self._run_wakeup_event.set()
            self._state_cv.notify_all()
        self._legacy_ticket_bridge.clear()

        with self._shutdown_lock:
            with self._state_lock:
                if self._stopped:
                    return
                was_started = self._started

            # Best-effort immediate draining heartbeat so coordinator stops routing new work.
            if was_started:
                self._push_status_heartbeat(override_state=BurdenState.DRAINING)

            # Wait up to eff_grace for active jobs to finish naturally.
            deadline = time.monotonic() + eff_grace
            with self._state_lock:
                while self._active_jobs and not self._force_cancel_event.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._state_cv.wait(timeout=min(remaining, 0.1))

            # First cancel + join pass for active jobs past grace.
            self._cancel_and_join_job_threads()

            # Join _claim_thread before final job-thread drain & burden/probe teardown.
            with self._state_lock:
                claim_thr = self._claim_thread
                self._claim_thread = None
                self._state_cv.notify_all()

            if claim_thr is not None and claim_thr is not threading.current_thread():
                claim_thr.join(timeout=5.0)

            # Second cancel + join pass in case _claim_thread spawned a job right before exit.
            self._cancel_and_join_job_threads()

            # Stop and join _burden_thread strictly before closing the telemetry probe.
            with self._state_lock:
                self._stop_event.set()
                self._state_cv.notify_all()
                burden_thr = self._burden_thread
                self._burden_thread = None
                self._started = False
                self._stopped = True

            if burden_thr is not None and burden_thr is not threading.current_thread():
                burden_thr.join(timeout=5.0)

            # Close owned probe STRICTLY LAST after every worker thread has exited.
            if self._owns_probe:
                close_fn = getattr(self._probe, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    # -----------------------------------------------------------------------
    # Registration & Burden Assessment
    # -----------------------------------------------------------------------

    def _register_once(self, *, telemetry: NodeTelemetry | None = None) -> NodeRecord:
        if telemetry is None:
            _, telemetry = self._sample_and_assess_burden(force_quiescence_scan=True)
        with self._state_lock:
            cfg = self._node_config
        rec = self._client.register_node(
            self._node_id,
            self._caps,
            config=cfg,
            telemetry=telemetry,
        )
        self._apply_node_record(rec)
        return rec

    def _register_with_backoff(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            try:
                self._register_once()
                return
            except (AuthError, ValidationError):
                raise
            except Exception as exc:
                if self._stop_event.is_set() or self._drain_event.is_set():
                    return
                logger.warning(
                    "WorkerAgent(%s) register failed (%s); retrying in %.2fs",
                    self._node_id,
                    exc,
                    backoff,
                )
                self._stop_event.wait(timeout=backoff)
                backoff = min(5.0, backoff * 2.0)

    def _apply_node_record(self, rec: NodeRecord) -> None:
        with self._state_lock:
            prev_drain = self._draining
            prev_coord_res = self._coordinator_reserved_strict_job_id
            self._node_config = rec.config
            self._draining = self._shutdown_requested or bool(rec.config.drain)
            self._coordinator_reserved_strict_job_id = rec.reserved_strict_job_id
            if (
                self._reserving_strict_job_id is not None
                and rec.reserved_strict_job_id == self._reserving_strict_job_id
            ):
                self._reservation_confirmed_by_coordinator = True
            if (
                prev_drain != self._draining
                or prev_coord_res != rec.reserved_strict_job_id
            ):
                self._state_cv.notify_all()

    def _build_thresholds(self, *, min_free_mem_gb: float | None = None) -> BurdenThresholds:
        with self._state_lock:
            cfg = self._node_config
        if min_free_mem_gb is None:
            if self._hw.mem_gb > 0.0:
                floor = min(2.0, max(0.0, self._hw.mem_gb * (1.0 - cfg.max_uma_fraction)))
            else:
                floor = 2.0
        else:
            floor = max(0.0, float(min_free_mem_gb))
        return BurdenThresholds(
            max_uma_fraction=cfg.max_uma_fraction,
            min_free_mem_gb=floor,
            min_free_swap_mb=cfg.min_free_swap_mb,
            swap_delta_halt_mib=cfg.swap_delta_halt_mib,
            thermal_backpressure_level=cfg.thermal_backpressure_level,
            cltm_clamp_threshold=cfg.cltm_clamp_threshold,
            window_server_block_cpu_pct=cfg.window_server_block_cpu_pct,
            browser_block_cpu_pct=cfg.browser_block_cpu_pct,
            ide_helper_block_cpu_pct=cfg.ide_helper_block_cpu_pct,
        )

    def _snapshot_managed_state(
        self,
        *,
        exclude_job_id: str | None = None,
        exclude_paused_from_counts: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            entry_snaps = [
                (e, e.handle, e.uses_legacy_lock, e.acquiring_legacy_lock)
                for jid, e in self._active_jobs.items()
                if jid != exclude_job_id
            ]
            lock_path = self._node_config.legacy_gpu_lock_path
            draining = self._draining or self._shutdown_requested or self._drain_event.is_set()
            reserving_strict = self._reserving_strict_job_id is not None
            flock_cooldown = time.monotonic() < self._external_flock_until

        managed_pgids: set[int] = set()
        managed_pids: set[int] = set()
        self_holds_lock = False
        active_gpu = 0
        active_cpu = 0
        active_ane = 0
        active_mem = 0
        active_mem_gb = 0.0
        active_cpu_cores = 0
        counted_jobs = 0

        for entry, handle, uses_legacy_lock, acquiring_legacy_lock in entry_snaps:
            if uses_legacy_lock and acquiring_legacy_lock:
                self_holds_lock = True
            if handle is not None and handle.is_running:
                managed_pgids.add(handle.pgid)
                managed_pids.add(handle.pid)
                if uses_legacy_lock:
                    self_holds_lock = True
            if exclude_paused_from_counts and handle is not None and handle.is_paused:
                continue
            counted_jobs += 1
            active_mem_gb += float(entry.job.mem_gb)
            active_cpu_cores += int(entry.job.cpu_cores)
            wc = entry.job.workload_class
            if wc in GPU_WORKLOAD_CLASSES:
                active_gpu += 1
            elif wc in ANE_WORKLOAD_CLASSES:
                active_ane += 1
            elif wc in CPU_WORKLOAD_CLASSES:
                active_cpu += 1
            elif wc in MEM_WORKLOAD_CLASSES:
                active_mem += 1

        return {
            "managed_pgids": managed_pgids,
            "managed_pids": managed_pids,
            "self_holds_lock": self_holds_lock,
            "lock_path": lock_path,
            "draining": draining,
            "reserving_strict": reserving_strict,
            "flock_cooldown": flock_cooldown,
            "active_jobs": counted_jobs,
            "active_gpu": active_gpu,
            "active_cpu": active_cpu,
            "active_ane": active_ane,
            "active_mem": active_mem,
            "active_mem_gb": round(active_mem_gb, 3),
            "active_cpu_cores": active_cpu_cores,
        }

    def _probe_external_flock(
        self,
        *,
        lock_path: str | None,
        self_holds_lock: bool,
        flock_cooldown: bool,
    ) -> bool:
        if self_holds_lock:
            return False
        if flock_cooldown:
            return True
        if not lock_path:
            return False
        try:
            return bool(is_lock_busy(lock_path))
        except OSError:
            return False

    def _run_quiescence_scan(
        self,
        *,
        sample: HostBurdenSample,
        managed_pgids: set[int],
        managed_pids: set[int],
        active_gpu_jobs: int,
        lock_path: str | None,
        self_holds_lock: bool,
        external_flock: bool,
    ) -> QuiescenceReport:
        with self._state_lock:
            ws_block_cpu = float(self._node_config.window_server_block_cpu_pct)
            browser_block_cpu = float(self._node_config.browser_block_cpu_pct)
            ide_helper_block_cpu = float(self._node_config.ide_helper_block_cpu_pct)
        scan_kwargs: dict[str, Any] = {
            "probe": self._probe,
            "managed_pgids": managed_pgids,
            "managed_pids": managed_pids,
            "agx_device_util_pct": sample.agx_device_util_pct,
            "active_gpu_jobs": active_gpu_jobs,
            "window_server_block_cpu_pct": ws_block_cpu,
            "browser_block_cpu_pct": browser_block_cpu,
            "ide_helper_block_cpu_pct": ide_helper_block_cpu,
            "legacy_lock_path": lock_path,
            "legacy_lock_held_by_self": self_holds_lock,
            "external_flock_held": external_flock,
        }

        checker = self._quiescence_checker
        if checker is None:
            return scan_quiescence(**scan_kwargs)

        fn = (
            checker
            if callable(checker)
            else getattr(checker, "scan", None) or getattr(checker, "check", None)
        )
        if not callable(fn):
            return scan_quiescence(**scan_kwargs)

        all_kwargs = {**scan_kwargs, "sample": sample}
        try:
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_var_kw:
                result = fn(**all_kwargs)
            else:
                accepted = {k: v for k, v in all_kwargs.items() if k in sig.parameters}
                result = fn(**accepted)
        except (TypeError, ValueError):
            result = fn()

        if isinstance(result, QuiescenceReport):
            return result
        is_q = bool(result)
        return QuiescenceReport(
            quiescent=is_q and not external_flock,
            contender_count=0 if is_q else 1,
            categories=[] if is_q else ["external_contender"],
            contenders=[],
            agx_util_pct=sample.agx_device_util_pct,
            external_flock_held=external_flock,
            reason="quiescent" if (is_q and not external_flock) else "external_contention",
        )

    def _probe_flock_holder_value(self, lock_path_str: str) -> str | None:
        inspect_fn = getattr(legacy_lock, "inspect_external_flock_holder", None)
        if not callable(inspect_fn):
            return None
        try:
            raw_holder = inspect_fn(lock_path_str)
            if isinstance(raw_holder, str) and raw_holder.strip():
                return raw_holder.strip()
        except Exception:
            return None
        return None

    def _probe_flock_holder_info(
        self,
        lock_path_str: str,
    ) -> legacy_lock.ExternalFlockHolderInfo | None:
        details_fn = getattr(legacy_lock, "inspect_external_flock_holder_details", None)
        if callable(details_fn):
            try:
                info = details_fn(lock_path_str)
                if isinstance(info, legacy_lock.ExternalFlockHolderInfo) and info.summary.strip():
                    return info
            except Exception:
                pass
        raw = self._probe_flock_holder_value(lock_path_str)
        if not raw:
            return None
        pid, cmd = legacy_lock.extract_primary_holder_pid_cmd(raw)
        return legacy_lock.ExternalFlockHolderInfo(summary=raw, pid=pid, cmd=cmd)

    def _refresh_flock_holder_sync(
        self, lock_path_str: str
    ) -> legacy_lock.ExternalFlockHolderInfo | None:
        with self._state_lock:
            if self._flock_holder_refreshing:
                return (
                    self._cached_flock_holder_info
                    if self._cached_flock_holder_path == lock_path_str
                    else None
                )
            self._flock_holder_refreshing = True
        info: legacy_lock.ExternalFlockHolderInfo | None = None
        try:
            info = self._probe_flock_holder_info(lock_path_str)
            return info
        finally:
            now_done = time.monotonic()
            with self._state_lock:
                self._cached_flock_holder_info = info
                self._cached_flock_holder = info.summary if info is not None else None
                self._cached_flock_holder_path = lock_path_str
                self._cached_flock_holder_mono = now_done
                self._flock_holder_refreshing = False

    def _schedule_flock_holder_refresh_async(self, lock_path_str: str) -> None:
        with self._state_lock:
            if self._flock_holder_refreshing or self._stop_event.is_set():
                return
            self._flock_holder_refreshing = True

        def _worker() -> None:
            info: legacy_lock.ExternalFlockHolderInfo | None = None
            try:
                info = self._probe_flock_holder_info(lock_path_str)
            finally:
                now_done = time.monotonic()
                with self._state_lock:
                    self._cached_flock_holder_info = info
                    self._cached_flock_holder = info.summary if info is not None else None
                    self._cached_flock_holder_path = lock_path_str
                    self._cached_flock_holder_mono = now_done
                    self._flock_holder_refreshing = False

        thr = threading.Thread(
            target=_worker,
            name=f"fw-flock-inspect-{self._node_id}",
            daemon=True,
        )
        thr.start()

    def _build_node_telemetry(
        self,
        *,
        sample: HostBurdenSample,
        assessment: BurdenAssessment,
        snap: dict[str, Any],
        external_flock: bool,
        override_state: BurdenState | None = None,
        allow_flock_holder_probe: bool = False,
    ) -> NodeTelemetry:
        if override_state is not None:
            state_val = override_state
        else:
            with self._state_lock:
                strict_contended = time.monotonic() < self._strict_contended_until
            if strict_contended and assessment.burden_state not in (
                "draining",
                "pressured",
                "reserving_strict",
            ):
                state_val = BurdenState.CONTENDED_EXTERNAL
            else:
                state_val = BurdenState(assessment.burden_state)
        ext_flock_held = bool(external_flock or assessment.quiescence.external_flock_held)
        ext_flock_holder: str | None = None
        ext_flock_holder_info: legacy_lock.ExternalFlockHolderInfo | None = None
        ext_flock_first_seen: float | None = None
        ext_flock_age_sec: float | None = None
        ext_flock_cwd: str | None = None
        ext_flock_ownership: str | None = None
        lock_path_str = snap.get("lock_path")
        if ext_flock_held and lock_path_str:
            now_mono = time.monotonic()
            now_wall = float(sample.timestamp) if sample.timestamp > 0.0 else time.time()
            with self._state_lock:
                same_path = self._cached_flock_holder_path == lock_path_str
                cache_valid = same_path and (now_mono - self._cached_flock_holder_mono) < 10.0
                cached_info = self._cached_flock_holder_info if same_path else None
            if cache_valid:
                ext_flock_holder_info = cached_info
            elif allow_flock_holder_probe:
                ext_flock_holder_info = self._refresh_flock_holder_sync(lock_path_str)
            else:
                ext_flock_holder_info = cached_info
                self._schedule_flock_holder_refresh_async(lock_path_str)
            if ext_flock_holder_info is not None:
                ext_flock_holder = ext_flock_holder_info.summary
                ext_flock_cwd = ext_flock_holder_info.cwd_basename
                ext_flock_ownership = ext_flock_holder_info.ownership
                holder_pid = ext_flock_holder_info.pid
            else:
                holder_pid = None
            with self._state_lock:
                path_changed = self._flock_holder_tracked_path != lock_path_str
                pid_changed = (
                    self._flock_holder_tracked_pid is not None
                    and holder_pid is not None
                    and self._flock_holder_tracked_pid != holder_pid
                )
                if (
                    self._flock_holder_first_seen_mono is None
                    or path_changed
                    or pid_changed
                ):
                    self._flock_holder_first_seen_mono = now_mono
                    self._flock_holder_first_seen_wall = now_wall
                    self._flock_holder_tracked_path = lock_path_str
                    self._flock_holder_tracked_pid = holder_pid
                elif self._flock_holder_tracked_pid is None and holder_pid is not None:
                    self._flock_holder_tracked_pid = holder_pid
                ext_flock_first_seen = self._flock_holder_first_seen_wall
                ext_flock_age_sec = round(
                    max(0.0, now_mono - self._flock_holder_first_seen_mono),
                    1,
                )
        else:
            with self._state_lock:
                self._cached_flock_holder = None
                self._cached_flock_holder_info = None
                self._cached_flock_holder_path = None
                self._cached_flock_holder_mono = 0.0
                self._flock_holder_first_seen_wall = None
                self._flock_holder_first_seen_mono = None
                self._flock_holder_tracked_path = None
                self._flock_holder_tracked_pid = None

        raw_swap_free = getattr(sample, "swap_free_mib", None)
        swap_free_mib: float | None = None
        if raw_swap_free is not None and not isinstance(raw_swap_free, bool):
            try:
                parsed_swap_free = float(raw_swap_free)
                if math.isfinite(parsed_swap_free):
                    swap_free_mib = parsed_swap_free
            except (TypeError, ValueError):
                swap_free_mib = None

        ext_contender_summary = format_contender_summary(assessment.quiescence.contenders)

        idle_cpu_cores = None
        if sample.cpu_util_pct is not None and 0.0 <= sample.cpu_util_pct <= 100.0:
            idle_cpu_cores = self._hw.cpu_cores * (100.0 - sample.cpu_util_pct) / 100.0
            if self._hw.cgroup_cpu_limit is not None:
                quota_left = max(0.0, self._hw.cgroup_cpu_limit - snap["active_cpu_cores"])
                idle_cpu_cores = min(idle_cpu_cores, quota_left)

        return NodeTelemetry(
            burden_state=state_val,
            idle_cpu_cores=idle_cpu_cores,
            free_uma_gb=sample.free_uma_gb,
            swap_used_mib=float(sample.swap_used_mib) if sample.swap_used_mib is not None else 0.0,
            swap_free_mib=swap_free_mib,
            swap_delta_10s_mib=(
                float(sample.swap_delta_10s_mib) if sample.swap_delta_10s_mib is not None else 0.0
            ),
            vm_pressure=_normalize_vm_pressure(sample.vm_pressure),
            thermal_state=_normalize_thermal_state(sample.thermal_state),
            agx_util_pct=(
                float(sample.agx_device_util_pct) if sample.agx_device_util_pct is not None else 0.0
            ),
            gpu_cltm_frac=(
                float(sample.gpu_cltm_clamped_frac)
                if sample.gpu_cltm_clamped_frac is not None
                else 0.0
            ),
            external_contenders=int(assessment.quiescence.contender_count),
            external_contender_summary=ext_contender_summary,
            external_flock_held=ext_flock_held,
            external_flock_holder=ext_flock_holder,
            external_flock_holder_first_seen_at=ext_flock_first_seen,
            external_flock_holder_age_sec=ext_flock_age_sec,
            external_flock_holder_cwd=ext_flock_cwd,
            external_flock_holder_ownership=ext_flock_ownership,
            active_jobs=int(snap["active_jobs"]),
            active_mem_gb=float(snap["active_mem_gb"]),
            active_cpu_cores=int(snap["active_cpu_cores"]),
            active_gpu_slots=int(snap["active_gpu"]),
            active_ane_slots=int(snap["active_ane"]),
            sampled_at=float(sample.timestamp) if sample.timestamp > 0.0 else time.time(),
        )

    def _sample_and_assess_burden(
        self,
        *,
        force_quiescence_scan: bool = False,
        min_free_mem_gb: float | None = None,
        exclude_job_id: str | None = None,
        exclude_paused_from_counts: bool = False,
        reserving_strict_override: bool | None = None,
        allow_flock_holder_probe: bool | None = None,
    ) -> tuple[BurdenAssessment, NodeTelemetry]:
        snap = self._snapshot_managed_state(
            exclude_job_id=exclude_job_id,
            exclude_paused_from_counts=exclude_paused_from_counts,
        )
        sample = self._probe.sample_burden()
        external_flock = self._probe_external_flock(
            lock_path=snap["lock_path"],
            self_holds_lock=snap["self_holds_lock"],
            flock_cooldown=snap["flock_cooldown"],
        )

        now_mono = time.monotonic()
        cache_ttl = min(self._config.burden_interval_sec, 1.0)
        with self._state_lock:
            cached_q = self._cached_quiescence
            cached_age = now_mono - self._cached_quiescence_mono

        if force_quiescence_scan or cached_q is None or cached_age >= cache_ttl:
            q_report = self._run_quiescence_scan(
                sample=sample,
                managed_pgids=snap["managed_pgids"],
                managed_pids=snap["managed_pids"],
                active_gpu_jobs=snap["active_gpu"],
                lock_path=snap["lock_path"],
                self_holds_lock=snap["self_holds_lock"],
                external_flock=external_flock,
            )
            with self._state_lock:
                self._cached_quiescence = q_report
                self._cached_quiescence_mono = now_mono
        else:
            q_report = cached_q

        reserving = (
            snap["reserving_strict"]
            if reserving_strict_override is None
            else reserving_strict_override
        )
        thresholds = self._build_thresholds(min_free_mem_gb=min_free_mem_gb)
        assessment = assess_host_burden(
            sample,
            quiescence=q_report,
            thresholds=thresholds,
            active_gpu_jobs=snap["active_gpu"],
            active_cpu_jobs=snap["active_cpu"] + snap["active_mem"],
            active_ane_jobs=snap["active_ane"],
            draining=snap["draining"],
            reserving_strict=reserving,
            external_flock_held=external_flock,
        )
        eff_allow_flock_probe = (
            bool(force_quiescence_scan)
            if allow_flock_holder_probe is None
            else bool(allow_flock_holder_probe)
        )
        telemetry = self._build_node_telemetry(
            sample=sample,
            assessment=assessment,
            snap=snap,
            external_flock=external_flock,
            allow_flock_holder_probe=eff_allow_flock_probe,
        )
        with self._state_lock:
            prev_state = (
                self._latest_assessment.burden_state
                if self._latest_assessment is not None
                else None
            )
            self._latest_assessment = assessment
            self._latest_telemetry = telemetry
            if prev_state != assessment.burden_state:
                self._state_cv.notify_all()
        return assessment, telemetry

    def _push_status_heartbeat(
        self,
        *,
        override_state: BurdenState | None = None,
        external_flock_override: bool | None = None,
        exclude_job_id: str | None = None,
    ) -> None:
        try:
            with self._state_lock:
                self._heartbeat_epoch += 1
            snap = self._snapshot_managed_state(exclude_job_id=exclude_job_id)
            sample = self._probe.sample_burden()
            ext_flock = (
                bool(external_flock_override)
                if external_flock_override is not None
                else self._probe_external_flock(
                    lock_path=snap["lock_path"],
                    self_holds_lock=snap["self_holds_lock"],
                    flock_cooldown=snap["flock_cooldown"],
                )
            )
            q_report = self._run_quiescence_scan(
                sample=sample,
                managed_pgids=snap["managed_pgids"],
                managed_pids=snap["managed_pids"],
                active_gpu_jobs=snap["active_gpu"],
                lock_path=snap["lock_path"],
                self_holds_lock=snap["self_holds_lock"],
                external_flock=ext_flock,
            )
            assessment = assess_host_burden(
                sample,
                quiescence=q_report,
                thresholds=self._build_thresholds(),
                active_gpu_jobs=snap["active_gpu"],
                active_cpu_jobs=snap["active_cpu"] + snap["active_mem"],
                active_ane_jobs=snap["active_ane"],
                draining=snap["draining"],
                reserving_strict=snap["reserving_strict"],
                external_flock_held=ext_flock,
            )
            telemetry = self._build_node_telemetry(
                sample=sample,
                assessment=assessment,
                snap=snap,
                external_flock=ext_flock,
                override_state=override_state,
                allow_flock_holder_probe=False,
            )
            rec: NodeRecord | None = None
            with self._heartbeat_send_lock:
                try:
                    rec = self._client.heartbeat_node(self._node_id, telemetry)
                except NotFoundError:
                    if not self._shutdown_requested and not self._stop_event.is_set():
                        self._register_once(telemetry=telemetry)
            if rec is not None:
                self._apply_node_record(rec)
        except Exception:
            logger.debug("WorkerAgent(%s) status heartbeat failed", self._node_id, exc_info=True)

    # -----------------------------------------------------------------------
    # Soft Demotion & Refcounted Re-Promotion
    # -----------------------------------------------------------------------

    def _needs_soft_demotion_locked(self) -> bool:
        return any(
            entry.phase != "finishing" and _job_requires_soft_demotion(entry.job)
            for entry in self._active_jobs.values()
        )

    def _sync_soft_demotion(self, *, reapply_for_stragglers: bool = False) -> None:
        """Apply PGID soft demotion while any soft/GPU job is active; promote when count hits 0."""
        with self._demotion_lock:
            with self._state_lock:
                needs_demotion = self._needs_soft_demotion_locked()
                entries = list(self._active_jobs.values())

            if needs_demotion:
                for entry in entries:
                    handle = entry.handle
                    if (
                        handle is None
                        or not entry.job.demotable
                        or _job_requires_soft_demotion(entry.job)
                        or not handle.is_running
                        or handle.is_paused
                    ):
                        continue
                    if not handle.is_demoted or reapply_for_stragglers:
                        try:
                            handle.demote()
                        except (RuntimeError, OSError):
                            pass
            else:
                for entry in entries:
                    handle = entry.handle
                    if handle is None or not handle.is_running or not handle.is_demoted:
                        continue
                    try:
                        handle.promote()
                    except (RuntimeError, OSError):
                        pass

    # -----------------------------------------------------------------------
    # 2s Burden Heartbeat Loop
    # -----------------------------------------------------------------------

    def _sync_legacy_queue_ticket(
        self,
        *,
        assessment: BurdenAssessment,
        snap: dict[str, Any],
        external_flock: bool,
    ) -> None:
        """Cooperate with legacy ``fast_shared.gpu_queue`` SJF ticket handoff (fs-5fq9)."""
        lock_path = snap.get("lock_path")
        if (
            not lock_path
            or snap.get("self_holds_lock")
            or snap.get("draining")
            or self._shutdown_requested
            or assessment.burden_state in ("draining", "pressured")
        ):
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        now_mono = time.monotonic()
        if not external_flock:
            # Keep bridge ticket briefly (<= 2.0s) after flock release so legacy SJF waiters
            # stay yielded while _claim_loop acquires the lock; auto-clear after grace to prevent
            # any mutual livelock if fast-worker cannot claim.
            if self._legacy_ticket_bridge.active and now_mono < self._legacy_ticket_handoff_until:
                with self._state_lock:
                    self._state_cv.notify_all()
                return
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        if not legacy_lock.has_legacy_queue_tickets(
            lock_path,
            queue_root=self._config.legacy_queue_root,
            ignore_ticket_id=self._legacy_ticket_bridge.ticket_id,
        ):
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        status_fn = getattr(self._client, "status", None)
        if not callable(status_fn):
            return
        try:
            st = status_fn(
                include_why=False,
                include_terminal=False,
                queue="gpu",
                limit=50,
            )
        except Exception:
            return

        now_ts = time.time()
        candidates: list[tuple[tuple[int, int, float, float, str], JobRecord]] = []
        for job in getattr(st, "jobs", ()) or ():
            if getattr(job, "state", None) != JobState.QUEUED:
                continue
            req = getattr(job, "require", None) or {}
            req_nid = req.get("node_id") or req.get("node")
            if isinstance(req_nid, str) and req_nid != self._node_id:
                continue
            if isinstance(req_nid, (list, tuple, set)) and self._node_id not in req_nid:
                continue
            waited = max(0.0, now_ts - float(job.enqueued_at))
            max_wait = float(getattr(job, "max_wait_sec", 1800.0) or 1800.0)
            promoted = max_wait > 0.0 and waited >= max_wait
            eff_prio = 0 if (int(job.priority) >= 1 and promoted) else int(job.priority)
            est = max(1.0, float(getattr(job, "est_sec", 60.0) or 60.0))
            aged_est = est / (1.0 + waited / 600.0)
            sort_key = (
                eff_prio,
                0 if promoted else 1,
                float(job.enqueued_at) if promoted else aged_est,
                float(job.enqueued_at),
                str(job.job_id),
            )
            candidates.append((sort_key, job))

        if not candidates:
            self._legacy_ticket_handoff_until = 0.0
            self._legacy_ticket_bridge.clear()
            return

        candidates.sort(key=lambda item: item[0])
        top = candidates[0][1]
        self._legacy_ticket_bridge.upsert(
            lock_path,
            est_sec=float(top.est_sec),
            enqueued_at=float(top.enqueued_at),
            priority=int(top.priority),
            label=f"fast-worker:{top.label or top.job_id}",
        )
        self._legacy_ticket_handoff_until = now_mono + 2.0

    def _burden_loop(self) -> None:
        consecutive_failures = 0
        last_warn_mono: float | None = None
        warn_interval_sec = 60.0
        while not self._stop_event.wait(timeout=self._config.burden_interval_sec):
            if self._stop_event.is_set():
                break
            try:
                with self._state_lock:
                    hb_epoch = self._heartbeat_epoch
                assessment, telemetry = self._sample_and_assess_burden(
                    force_quiescence_scan=True,
                    allow_flock_holder_probe=True,
                )
                with self._state_lock:
                    strict_running = [
                        e
                        for e in self._active_jobs.values()
                        if e.phase == "running" and (_is_strict_job(e.job) or e.quiesce_degraded)
                    ]
                newly_contended_entries: list[_ActiveJob] = []
                for s_entry in strict_running:
                    is_gpu_job = s_entry.job.workload_class in GPU_WORKLOAD_CLASSES
                    # fs-k8ad: Never fire mid-run contender sampling on total device AGX util
                    # driven by a managed GPU job itself; only trigger on external process
                    # contenders (contender_count > 0) or external AGX util when zero managed
                    # GPU jobs are active (e.g. a timed strict CPU benchmark).
                    external_agx_during = (
                        not is_gpu_job
                        and int(telemetry.active_gpu_slots) == 0
                        and assessment.telemetry.agx_device_util_pct is not None
                        and float(assessment.telemetry.agx_device_util_pct) >= 5.0
                    )
                    is_contended_tick = (
                        int(assessment.quiescence.contender_count) > 0
                        or external_agx_during
                    )
                    became_contended = False
                    tick_idx = 0
                    with self._state_lock:
                        s_entry.during_total_ticks += 1
                        tick_idx = s_entry.during_total_ticks
                        if is_contended_tick:
                            s_entry.during_contended_ticks += 1
                            s_entry.during_consec_contended += 1
                            if s_entry.during_consec_contended > s_entry.during_max_consec_contended:
                                s_entry.during_max_consec_contended = s_entry.during_consec_contended
                            if assessment.quiescence.contenders:
                                for c in assessment.quiescence.contenders:
                                    cat = getattr(c, "category", None)
                                    if isinstance(cat, str) and cat.strip():
                                        s_entry.midrun_contender_categories.add(cat.strip())
                            if external_agx_during:
                                s_entry.midrun_contender_categories.add("external_agx")
                            if not s_entry.contended_midrun and (
                                s_entry.during_max_consec_contended >= 2
                                or (
                                    s_entry.during_contended_ticks >= 2
                                    and s_entry.during_total_ticks > 0
                                    and (s_entry.during_contended_ticks / s_entry.during_total_ticks) >= 0.05
                                )
                            ):
                                s_entry.contended_midrun = True
                                became_contended = True
                        else:
                            s_entry.during_consec_contended = 0
                    if is_contended_tick:
                        self._record_contender_sample(
                            s_entry,
                            sample=assessment.telemetry,
                            q_report=assessment.quiescence,
                            phase_label="during",
                            tick_index=tick_idx,
                            external_agx=external_agx_during,
                        )
                    if became_contended and not s_entry.fencing_aborted:
                        newly_contended_entries.append(s_entry)
                for c_entry in newly_contended_entries:
                    try:
                        liveness_kw = self._heartbeat_liveness_kwargs(c_entry)
                        if liveness_kw.get("contended_midrun"):
                            self._client.heartbeat_job(
                                c_entry.job.job_id,
                                self._node_id,
                                c_entry.fencing_token,
                                lease_ttl_sec=self._config.lease_ttl_sec,
                                **liveness_kw,
                            )
                    except (FencingAbortError, NotFoundError):
                        self._trigger_job_abort(c_entry, fencing=True)
                    except Exception:
                        pass
                self._sync_legacy_queue_ticket(
                    assessment=assessment,
                    snap=self._snapshot_managed_state(),
                    external_flock=bool(telemetry.external_flock_held),
                )
                # PGID fork-straggler guard: re-apply demotion to newly forked grandchildren.
                self._sync_soft_demotion(reapply_for_stragglers=True)
                rec: NodeRecord | None = None
                stale_tick = False
                with self._heartbeat_send_lock:
                    with self._state_lock:
                        stale_tick = self._heartbeat_epoch != hb_epoch
                    if not stale_tick:
                        try:
                            rec = self._client.heartbeat_node(self._node_id, telemetry)
                        except NotFoundError:
                            if not self._shutdown_requested and not self._stop_event.is_set():
                                self._register_once(telemetry=telemetry)
                if rec is not None:
                    self._apply_node_record(rec)
                if stale_tick:
                    continue
                if consecutive_failures >= 3:
                    msg = (
                        f"[fast-worker] node {self._node_id}: coordinator heartbeat recovered "
                        f"after {consecutive_failures} consecutive failure(s)\n"
                    )
                    logger.warning(msg.strip())
                    try:
                        sys.stderr.write(msg)
                        sys.stderr.flush()
                    except OSError:
                        pass
                consecutive_failures = 0
                last_warn_mono = None
            except Exception as exc:
                consecutive_failures += 1
                logger.debug("WorkerAgent(%s) burden heartbeat tick failed", self._node_id, exc_info=True)
                now_mono = time.monotonic()
                should_warn = consecutive_failures == 3 or (
                    consecutive_failures > 3
                    and last_warn_mono is not None
                    and (now_mono - last_warn_mono) >= warn_interval_sec
                )
                if should_warn and not self._stop_event.is_set():
                    last_warn_mono = now_mono
                    err_text = str(exc)
                    hint = ""
                    low_err = err_text.lower()
                    is_ehostunreach = (
                        getattr(exc, "errno", None) == 65
                        or "errno 65" in low_err
                        or "no route to host" in low_err
                    )
                    if sys.platform == "darwin" and is_ehostunreach:
                        hint = (
                            " (macOS Local Network Privacy blocks user LaunchAgents/orphaned "
                            "Python on LAN; use Tailscale or run inside Terminal/tmux)"
                        )
                    msg = (
                        f"[fast-worker] WARNING: node {self._node_id} heartbeat failed "
                        f"({consecutive_failures}x): {type(exc).__name__}: {err_text}{hint}\n"
                    )
                    logger.warning(msg.strip())
                    try:
                        sys.stderr.write(msg)
                        sys.stderr.flush()
                    except OSError:
                        pass

    # -----------------------------------------------------------------------
    # Pull Claim Loop & Strict Reservation State Machine
    # -----------------------------------------------------------------------

    def _release_unspawned_job(self, job: JobRecord, *, reason: str) -> None:
        try:
            self._client.release_job(
                job.job_id,
                self._node_id,
                int(job.fencing_token),
                reason=reason,
            )
        except Exception:
            logger.debug(
                "WorkerAgent(%s) release_job(%s, reason=%s) failed",
                self._node_id,
                job.job_id,
                reason,
                exc_info=True,
            )

    def _claim_loop(self) -> None:
        transient_backoff = self._config.claim_poll_sec
        while not self._stop_event.is_set() and not self._shutdown_requested:
            with self._state_lock:
                if self._stop_event.is_set() or self._shutdown_requested:
                    break
                if (
                    self._draining
                    or self._drain_event.is_set()
                    or self._reserving_strict_job_id is not None
                ):
                    self._state_cv.wait(timeout=min(self._config.claim_poll_sec, 0.25))
                    continue

            try:
                assessment, telemetry = self._sample_and_assess_burden(
                    force_quiescence_scan=False,
                    allow_flock_holder_probe=False,
                )
            except Exception:
                self._wait_poll(self._config.claim_poll_sec)
                continue

            # Hard stop on DRAINING or CRITICAL pressure (running jobs remain untouched).
            # Under soft PRESSURED, defer to coordinator scheduler.py as the single policy
            # authority (which blocks priority>=0, CPU, and strict jobs while still allowing
            # urgent priority<0 non-strict GPU/ANE overrides consistent with `status --why`).
            is_critical_pressure = (
                (telemetry.vm_pressure or "").lower() == "critical"
                or (telemetry.thermal_state or "").lower() == "critical"
            )
            if assessment.burden_state == "draining" or (
                assessment.burden_state == "pressured" and is_critical_pressure
            ):
                self._wait_poll(self._config.claim_poll_sec)
                continue

            if (
                self._stop_event.is_set()
                or self._shutdown_requested
                or self._drain_event.is_set()
                or self._draining
            ):
                continue

            try:
                claim: ClaimResult = self._client.claim_job(
                    self._node_id,
                    lease_ttl_sec=self._config.lease_ttl_sec,
                    telemetry=telemetry,
                )
                transient_backoff = self._config.claim_poll_sec
            except NotFoundError:
                if not self._shutdown_requested and not self._stop_event.is_set():
                    try:
                        self._register_once(telemetry=telemetry)
                    except Exception:
                        pass
                self._wait_poll(self._config.claim_poll_sec)
                continue
            except Exception:
                logger.debug("WorkerAgent(%s) claim_job failed", self._node_id, exc_info=True)
                self._wait_poll(transient_backoff)
                transient_backoff = min(2.0, max(self._config.claim_poll_sec, transient_backoff * 1.5))
                continue

            if claim.needs_strict_drain and claim.reserved_job_id:
                if (
                    self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                ):
                    break
                self._execute_strict_reservation(claim.reserved_job_id)
                continue

            if claim.job is not None:
                if (
                    self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                ):
                    self._release_unspawned_job(claim.job, reason="agent_shutdown")
                    break
                try:
                    self._spawn_job(claim.job, skip_strict_precheck=False)
                except Exception:
                    logger.debug(
                        "WorkerAgent(%s) spawn_job(%s) failed",
                        self._node_id,
                        claim.job.job_id,
                        exc_info=True,
                    )
                    self._release_unspawned_job(claim.job, reason="spawn_error")
                    self._wait_poll(transient_backoff)
                continue

            sleep_sec = min(self._config.claim_poll_sec, max(0.02, float(claim.retry_after_sec)))
            self._wait_poll(sleep_sec)

    def _wait_poll(self, timeout_sec: float) -> None:
        with self._state_lock:
            if not self._stop_event.is_set() and not self._shutdown_requested:
                self._state_cv.wait(timeout=max(0.01, float(timeout_sec)))

    def _fetch_job_min_free_mem_gb(self, job_id: str) -> float | None:
        try:
            rec = self._client.get_job(job_id)
            return float(rec.min_free_mem_gb)
        except Exception:
            return None

    def _run_eviction(
        self,
        urls: Sequence[str],
        *,
        timeout_sec: float,
        abort_event: threading.Event | None = None,
    ) -> tuple[bool, list[str]]:
        if not urls:
            return True, []
        evictor = self._evictor
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        evicted_servers: list[str] = []
        terminal_reasons = frozenset(
            {
                "http_error",
                "invalid_url",
                "invalid_response",
                "server_unreachable",
                "timeout",
            }
        )

        def _is_aborted() -> bool:
            return (
                self._stop_event.is_set()
                or self._drain_event.is_set()
                or self._shutdown_requested
                or (abort_event is not None and abort_event.is_set())
            )

        def _classify_item(item: Any, fallback_url: str) -> tuple[str, str]:
            """Return (status, url) where status is 'unloaded' | 'not_running' | 'retry' | 'fail'."""
            if isinstance(item, EvictionResult):
                state_upper = (item.state or "").strip().upper()
                url_str = item.url or fallback_url
                if item.ok and state_upper == "UNLOADED":
                    return "unloaded", url_str
                if item.ok and state_upper == "UNREACHABLE" and item.reason == "server_not_running":
                    return "not_running", url_str
                if item.reason in terminal_reasons:
                    return "fail", url_str
                if (
                    item.active_requests > 0
                    or item.reason in ("server_busy", "eviction_incomplete")
                    or (state_upper not in ("UNLOADED", "UNREACHABLE", "UNKNOWN"))
                ):
                    return "retry", url_str
                return "fail", url_str
            if isinstance(item, dict):
                lc = item.get("lifecycle") if isinstance(item.get("lifecycle"), dict) else item
                state_upper = str(lc.get("state", "")).strip().upper()
                url_str = str(item.get("url") or fallback_url)
                if state_upper == "UNLOADED":
                    return "unloaded", url_str
                active_reqs = int(lc.get("active_requests", 0) or 0)
                if active_reqs > 0 or state_upper in ("LOADED", "LOADING", "BUSY", "EVICTING"):
                    return "retry", url_str
                return "fail", url_str
            return "fail", fallback_url

        # Prefer per-URL evict() so busy retries honor the shared deadline & wake quickly on abort.
        if hasattr(evictor, "evict") and callable(evictor.evict):
            for url in urls:
                backoff = 0.05
                while True:
                    if _is_aborted():
                        return False, evicted_servers
                    remaining = max(0.05, deadline - time.monotonic())
                    slice_timeout = min(remaining, 1.0)
                    try:
                        item = evictor.evict(url, timeout_sec=slice_timeout)
                    except TypeError:
                        item = evictor.evict(url)
                    except Exception:
                        logger.debug("WorkerAgent(%s) evictor raised", self._node_id, exc_info=True)
                        return False, evicted_servers

                    status, resolved_url = _classify_item(item, str(url))
                    if status == "unloaded":
                        evicted_servers.append(resolved_url)
                        break
                    if status == "not_running":
                        break
                    if status == "fail":
                        return False, evicted_servers
                    if _is_aborted():
                        return False, evicted_servers
                    rem_after = deadline - time.monotonic()
                    if rem_after <= 0.0:
                        return False, evicted_servers
                    wait_for = min(backoff, rem_after)
                    if abort_event is not None:
                        if abort_event.wait(timeout=min(wait_for, 0.1)):
                            return False, evicted_servers
                    else:
                        self._wait_poll(wait_for)
                    backoff = min(0.5, backoff * 1.5)
            return True, evicted_servers

        if _is_aborted():
            return False, []

        try:
            if hasattr(evictor, "evict_all") and callable(evictor.evict_all):
                raw_results = list(
                    evictor.evict_all(urls, timeout_sec=max(0.05, float(timeout_sec)))
                )
            elif callable(evictor):
                res = evictor(urls)
                raw_results = list(res) if isinstance(res, (list, tuple)) else [res]
            else:
                return False, []
        except Exception:
            logger.debug("WorkerAgent(%s) evictor raised", self._node_id, exc_info=True)
            return False, []

        for idx, item in enumerate(raw_results):
            fallback_url = str(urls[idx]) if idx < len(urls) else ""
            status, resolved_url = _classify_item(item, fallback_url)
            if status == "unloaded":
                evicted_servers.append(resolved_url)
            elif status == "not_running":
                continue
            else:
                return False, evicted_servers
        return True, evicted_servers

    def _is_pure_cltm_cooldown(
        self,
        assessment: BurdenAssessment | None,
        telemetry: NodeTelemetry | None,
    ) -> bool:
        """True when strict quiescence is waiting solely on non-critical GPU CLTM cooldown."""
        if assessment is None or telemetry is None:
            return False
        if assessment.burden_state != "pressured":
            return False
        non_res = [r for r in assessment.reasons if r != "reserving_strict"]
        if len(non_res) != 1 or not non_res[0].startswith("gpu_cltm_clamped:"):
            return False
        if not assessment.quiescence.quiescent:
            return False
        if bool(telemetry.external_flock_held) or int(telemetry.external_contenders) > 0:
            return False
        thresh = self._build_thresholds()
        if float(telemetry.agx_util_pct) >= float(thresh.agx_external_util_threshold_pct):
            return False
        if float(telemetry.swap_delta_10s_mib) > float(thresh.strict_max_swap_delta_mib):
            return False
        return True

    def _record_contender_sample(
        self,
        entry: _ActiveJob,
        *,
        sample: HostBurdenSample | None,
        q_report: QuiescenceReport | None,
        phase_label: str,
        tick_index: int | None = None,
        external_agx: bool = False,
    ) -> None:
        """Append a bounded, leak-free contender telemetry sample for strict receipt auditing (fs-y6o7/fs-k8ad)."""
        contenders_list: list[str] = []
        categories: set[str] = set()
        if q_report is not None and q_report.contenders:
            for c in q_report.contenders:
                cat = getattr(c, "category", None)
                if isinstance(cat, str) and cat.strip():
                    categories.add(cat.strip())
                summary_piece = format_contender_summary([c])
                if summary_piece:
                    contenders_list.append(summary_piece)
        if external_agx:
            categories.add("external_agx")
        agx_pct = (
            round(float(sample.agx_device_util_pct), 2)
            if (sample is not None and sample.agx_device_util_pct is not None)
            else None
        )
        now_mono = time.monotonic()
        with self._state_lock:
            for label in contenders_list:
                entry.contenders_seen.add(label)
            if len(entry.contender_samples) < 64:
                t_sec = (
                    round(max(0.0, now_mono - entry.run_started_mono), 2)
                    if entry.run_started_mono is not None
                    else 0.0
                )
                sample_dict: dict[str, Any] = {
                    "t_sec": t_sec,
                    "phase": phase_label,
                    "agx_util_pct": agx_pct,
                    "contender_count": int(q_report.contender_count) if q_report is not None else 0,
                    "contenders": contenders_list,
                    "categories": sorted(categories),
                }
                if tick_index is not None:
                    sample_dict["tick_index"] = int(tick_index)
                if external_agx:
                    sample_dict["external_agx"] = True
                entry.contender_samples.append(sample_dict)

    def _effective_max_strict_wait_sec(self, job: JobRecord | None) -> float | None:
        if job is not None and job.max_strict_wait_sec is not None:
            return float(job.max_strict_wait_sec)
        with self._state_lock:
            node_val = self._node_config.max_strict_wait_sec
        return float(node_val) if node_val is not None else None

    def _can_admit_strict_degraded(
        self,
        *,
        assessment: BurdenAssessment,
        telemetry: NodeTelemetry,
        min_free_mem_gb: float | None,
        job: JobRecord | None,
    ) -> tuple[bool, float]:
        """True if ``job`` exceeded ``max_strict_wait_sec`` and hard host safety gates remain green."""
        del assessment
        eff_max_strict = self._effective_max_strict_wait_sec(job)
        if eff_max_strict is None or job is None:
            return False, 0.0
        waited = max(0.0, time.time() - float(job.enqueued_at))
        if waited < eff_max_strict:
            return False, waited
        if bool(telemetry.external_flock_held):
            return False, waited
        if (telemetry.vm_pressure or "").lower() == "critical":
            return False, waited
        if (telemetry.thermal_state or "").lower() == "critical":
            return False, waited
        if (
            min_free_mem_gb is not None
            and min_free_mem_gb > 0.0
            and telemetry.free_uma_gb is not None
            and float(telemetry.free_uma_gb) < float(min_free_mem_gb)
        ):
            return False, waited
        thresh = self._build_thresholds(min_free_mem_gb=min_free_mem_gb)
        if float(telemetry.swap_delta_10s_mib) > float(thresh.swap_delta_halt_mib):
            return False, waited
        if int(telemetry.active_jobs) > 0:
            return False, waited
        return True, waited

    def _wait_for_strict_quiescence(
        self,
        *,
        min_free_mem_gb: float | None,
        abort_event: threading.Event | None = None,
        should_abort: Callable[[], bool] | None = None,
        exclude_job_id: str | None = None,
        job: JobRecord | None = None,
        entry: _ActiveJob | None = None,
    ) -> tuple[bool, NodeTelemetry | None]:
        deadline = time.monotonic() + self._config.strict_quiesce_wait_sec
        poll_sec = (
            0.5
            if self._config.strict_quiesce_wait_sec >= 2.0
            else min(0.5, max(0.02, self._config.strict_quiesce_wait_sec / 10.0))
        )
        self._last_strict_quiesce_assessment: BurdenAssessment | None = None
        self._last_strict_quiesce_degraded: bool = False
        self._last_strict_quiesce_degraded_wait_sec: float | None = None
        self._last_strict_quiesce_unreserved: bool = False
        agx_min_interval = max(
            0.0, float(getattr(self._probe, "agx_perf_min_interval_sec", 0.0) or 0.0)
        )
        confirmed_zero_agx = False

        while True:
            if (
                self._stop_event.is_set()
                or self._drain_event.is_set()
                or self._shutdown_requested
                or self._draining
                or (abort_event is not None and abort_event.is_set())
            ):
                return False, None
            if should_abort is not None and should_abort():
                self._last_strict_quiesce_unreserved = True
                return False, None

            assessment, telemetry = self._sample_and_assess_burden(
                force_quiescence_scan=True,
                min_free_mem_gb=min_free_mem_gb,
                exclude_job_id=exclude_job_id,
                exclude_paused_from_counts=True,
                reserving_strict_override=True,
                allow_flock_holder_probe=False,
            )
            self._last_strict_quiesce_assessment = assessment
            if assessment.allow_strict_bench:
                # fs-pw8p: If an external process just read macOS AGX PerformanceStatistics
                # moments ago, the first 0.0% read can be a reset-on-read artifact. Wait one
                # full kernel refresh interval and re-confirm before admitting a strict bench.
                if (
                    agx_min_interval > 0.0
                    and not confirmed_zero_agx
                    and assessment.telemetry.agx_device_util_pct is not None
                    and float(assessment.telemetry.agx_device_util_pct) == 0.0
                ):
                    confirm_wait = agx_min_interval + 0.02
                    remaining_confirm = deadline - time.monotonic()
                    if remaining_confirm < confirm_wait:
                        return False, telemetry
                    confirmed_zero_agx = True
                    if abort_event is not None:
                        if abort_event.wait(timeout=confirm_wait):
                            return False, telemetry
                    else:
                        self._wait_poll(confirm_wait)
                    continue
                return True, telemetry
            confirmed_zero_agx = False

            degraded_ok, waited_sec = self._can_admit_strict_degraded(
                assessment=assessment,
                telemetry=telemetry,
                min_free_mem_gb=min_free_mem_gb,
                job=job,
            )
            if degraded_ok:
                self._last_strict_quiesce_degraded = True
                self._last_strict_quiesce_degraded_wait_sec = round(waited_sec, 2)
                if entry is not None:
                    with self._state_lock:
                        entry.quiesce_degraded = True
                        entry.quiesce_degraded_wait_sec = round(waited_sec, 2)
                    self._record_contender_sample(
                        entry,
                        sample=assessment.telemetry,
                        q_report=assessment.quiescence,
                        phase_label="admit_degraded",
                    )
                return True, telemetry

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False, telemetry

            wait_for = min(poll_sec, remaining)
            if abort_event is not None:
                if abort_event.wait(timeout=wait_for):
                    return False, telemetry
            else:
                self._wait_poll(wait_for)

    def _push_job_liveness_heartbeat(self, entry: _ActiveJob) -> None:
        """Best-effort immediate heartbeat push for live phase transitions (e.g. paused/running)."""
        if entry.abort_event.is_set() or entry.fencing_aborted:
            return
        liveness_kw = self._heartbeat_liveness_kwargs(entry)
        if not liveness_kw:
            return
        try:
            self._client.heartbeat_job(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                lease_ttl_sec=self._config.lease_ttl_sec,
                **liveness_kw,
            )
        except (FencingAbortError, NotFoundError):
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            pass

    def _resume_handles(self, handles: Sequence[RunningProcessHandle]) -> None:
        resumed_job_ids: list[str] = []
        for handle in handles:
            if handle.is_running and handle.is_paused:
                try:
                    handle.resume()
                    resumed_job_ids.append(handle.job_id)
                except Exception:
                    pass
        if resumed_job_ids:
            with self._state_lock:
                entries = [
                    self._active_jobs[jid]
                    for jid in resumed_job_ids
                    if jid in self._active_jobs
                ]
            for entry in entries:
                self._push_job_liveness_heartbeat(entry)

    def _pause_eligible_cpu_jobs(
        self,
        paused_handles: list[RunningProcessHandle],
    ) -> list[_ActiveJob]:
        """Pause explicitly pausable=True CPU jobs (NEVER GPU/ANE/lock jobs) and return remaining non-paused jobs."""
        with self._state_lock:
            entries = list(self._active_jobs.values())

        to_pause: list[tuple[_ActiveJob, RunningProcessHandle]] = []
        for entry in entries:
            handle = entry.handle
            if (
                handle is not None
                and handle.is_running
                and not handle.is_paused
                and entry.job.pausable
                and entry.job.workload_class in CPU_WORKLOAD_CLASSES
                and not entry.uses_legacy_lock
            ):
                to_pause.append((entry, handle))

        newly_paused_entries: list[_ActiveJob] = []
        for entry, handle in to_pause:
            try:
                if handle.pause():
                    if handle not in paused_handles:
                        paused_handles.append(handle)
                    newly_paused_entries.append(entry)
            except (RuntimeError, OSError):
                pass

        for entry in newly_paused_entries:
            self._push_job_liveness_heartbeat(entry)

        # Prune handles that exited concurrently.
        paused_handles[:] = [h for h in paused_handles if h.is_running]

        with self._state_lock:
            return [
                e
                for e in self._active_jobs.values()
                if not (e.handle is not None and e.handle.is_paused)
            ]

    def _is_reserved_strict_job_invalid(self, job: JobRecord | None) -> bool:
        """True if a coordinator JobRecord is no longer an active strict reservation target."""
        if job is None:
            return True
        if job.state in (
            JobState.CANCELLED,
            JobState.SUCCEEDED,
            JobState.FAILED,
            JobState.TIMED_OUT,
        ):
            return True
        if (
            job.state == JobState.RUNNING
            and job.node_id is not None
            and job.node_id != self._node_id
        ):
            return True
        if not _is_strict_job(job):
            return True
        return False

    def _is_strict_reservation_still_valid(
        self,
        reserved_job_id: str,
        *,
        job_known_on_coord: bool,
        last_job_check_mono: float,
        check_interval_sec: float = 0.5,
    ) -> tuple[bool, float]:
        """Return ``(still_valid, updated_last_check_mono)`` for an active strict reservation (fs-jkc4)."""
        with self._state_lock:
            if self._reserving_strict_job_id != reserved_job_id:
                return False, last_job_check_mono
            if (
                self._reservation_confirmed_by_coordinator
                and self._coordinator_reserved_strict_job_id != reserved_job_id
            ):
                return False, last_job_check_mono
        now_mono = time.monotonic()
        if job_known_on_coord and (now_mono - last_job_check_mono) >= max(0.05, float(check_interval_sec)):
            try:
                cur_job = self._client.get_job(reserved_job_id)
            except NotFoundError:
                return False, now_mono
            except Exception:
                return True, now_mono
            if self._is_reserved_strict_job_invalid(cur_job):
                return False, now_mono
            return True, now_mono
        return True, last_job_check_mono

    def _abort_strict_reservation(
        self,
        paused_handles: list[RunningProcessHandle],
        *,
        push_contended_heartbeat: bool,
        push_clear_heartbeat: bool = False,
    ) -> None:
        self._resume_handles(paused_handles)
        should_mark_contended = False
        should_push_clear = False
        with self._state_lock:
            self._reserving_strict_job_id = None
            self._reservation_confirmed_by_coordinator = False
            stopping = (
                self._draining
                or self._shutdown_requested
                or self._drain_event.is_set()
                or self._stop_event.is_set()
            )
            if push_contended_heartbeat and not stopping:
                self._strict_contended_until = (
                    time.monotonic() + _STRICT_CONTENDED_COOLDOWN_SEC
                )
                self._heartbeat_epoch += 1
                should_mark_contended = True
            elif push_clear_heartbeat and not stopping:
                self._heartbeat_epoch += 1
                should_push_clear = True
            self._state_cv.notify_all()
        if should_mark_contended:
            self._push_status_heartbeat(override_state=BurdenState.CONTENDED_EXTERNAL)
        elif should_push_clear:
            self._push_status_heartbeat()

    def _collect_evict_urls(self) -> list[str]:
        """Return static configured eviction URLs merged with local auto-discovered loopback servers."""
        with self._state_lock:
            static_urls = list(self._node_config.evict_server_urls)
        discovered_urls = discover_registered_evict_urls(self._config.state_dir)
        return merge_evict_urls(static_urls, discovered_urls)

    def _execute_strict_reservation(self, reserved_job_id: str) -> None:
        """Execute two-step reserving_strict protocol: pause/drain -> evict -> quiesce -> re-claim."""
        paused_handles: list[RunningProcessHandle] = []
        with self._state_lock:
            self._reserving_strict_job_id = reserved_job_id
            self._reservation_confirmed_by_coordinator = (
                self._coordinator_reserved_strict_job_id == reserved_job_id
            )
            self._state_cv.notify_all()
        evict_urls = self._collect_evict_urls()

        # Notify coordinator immediately that we entered reserving_strict.
        self._push_status_heartbeat(override_state=BurdenState.RESERVING_STRICT)
        reserved_job: JobRecord | None = None
        try:
            reserved_job = self._client.get_job(reserved_job_id)
        except Exception:
            reserved_job = None
        job_known_on_coord = reserved_job is not None
        last_job_check = [time.monotonic()]
        if reserved_job is not None and self._is_reserved_strict_job_invalid(reserved_job):
            self._abort_strict_reservation(
                paused_handles,
                push_contended_heartbeat=False,
                push_clear_heartbeat=True,
            )
            return

        def _reservation_invalidated() -> bool:
            check_interval = min(0.5, max(0.05, float(self._config.burden_interval_sec)))
            ok, updated = self._is_strict_reservation_still_valid(
                reserved_job_id,
                job_known_on_coord=job_known_on_coord,
                last_job_check_mono=last_job_check[0],
                check_interval_sec=check_interval,
            )
            last_job_check[0] = updated
            return not ok

        min_free_mem_gb = (
            float(reserved_job.min_free_mem_gb)
            if reserved_job is not None
            else self._fetch_job_min_free_mem_gb(reserved_job_id)
        )

        try:
            # 1-3. Pause pausable=True CPU jobs and drain remaining non-paused jobs to 0.
            drain_deadline = time.monotonic() + self._config.strict_drain_timeout_sec
            while True:
                if (
                    self._stop_event.is_set()
                    or self._drain_event.is_set()
                    or self._shutdown_requested
                    or self._draining
                ):
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return
                if _reservation_invalidated():
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=False,
                        push_clear_heartbeat=True,
                    )
                    return

                remaining_active = self._pause_eligible_cpu_jobs(paused_handles)
                if not remaining_active:
                    break

                rem = drain_deadline - time.monotonic()
                if rem <= 0.0:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=True)
                    return
                self._wait_poll(min(rem, 0.2))

            if _reservation_invalidated():
                self._abort_strict_reservation(
                    paused_handles,
                    push_contended_heartbeat=False,
                    push_clear_heartbeat=True,
                )
                return

            # 4. Evict configured and auto-discovered inference servers and verify lifecycle.state == "UNLOADED".
            evict_urls = self._collect_evict_urls()
            evict_timeout = min(15.0, max(0.2, self._config.strict_quiesce_wait_sec))
            evict_ok, evicted_servers = self._run_eviction(evict_urls, timeout_sec=evict_timeout)
            if not evict_ok:
                self._abort_strict_reservation(paused_handles, push_contended_heartbeat=True)
                return

            # 5. Wait for Row-61 strict quiescence (including GPU CLTM cooldown).
            quiesce_ok, quiet_telemetry = self._wait_for_strict_quiescence(
                min_free_mem_gb=min_free_mem_gb,
                should_abort=_reservation_invalidated,
                job=reserved_job,
            )
            if not quiesce_ok:
                if getattr(self, "_last_strict_quiesce_unreserved", False):
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=False,
                        push_clear_heartbeat=True,
                    )
                    return
                pure_cltm = self._is_pure_cltm_cooldown(
                    getattr(self, "_last_strict_quiesce_assessment", None),
                    quiet_telemetry,
                )
                # fs-zk8k: If quiescence wait expired solely because GPU CLTM is still
                # cooling down (zero external contenders/flock), do NOT push a bogus
                # CONTENDED_EXTERNAL heartbeat that clears reserved_strict_job_id and lets
                # gpu_decode cut ahead and re-heat the GPU.
                self._abort_strict_reservation(
                    paused_handles,
                    push_contended_heartbeat=not pure_cltm,
                )
                if pure_cltm:
                    self._push_status_heartbeat()
                    self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                return

            # 6. Re-call claim_job now that node is drained, evicted, and quiescent.
            try:
                claim2 = self._client.claim_job(
                    self._node_id,
                    lease_ttl_sec=self._config.lease_ttl_sec,
                    telemetry=quiet_telemetry,
                )
            except Exception:
                self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                return

            if (
                self._shutdown_requested
                or self._drain_event.is_set()
                or self._stop_event.is_set()
            ):
                if claim2.job is not None:
                    self._release_unspawned_job(claim2.job, reason="agent_shutdown")
                self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                return

            # P0-1 defense: if coordinator still reports needs_strict_drain while paused
            # pausable=True CPU jobs are active, NEVER bounce back to _claim_loop and
            # re-pause in a tight SIGSTOP/SIGCONT loop. Resume them once, wait for them
            # to finish naturally within drain_deadline, then re-run quiescence + claim2.
            if claim2.job is None and claim2.needs_strict_drain and paused_handles:
                previously_paused_ids = {h.job_id for h in paused_handles}
                self._resume_handles(paused_handles)
                paused_handles.clear()

                aborted_wait = False
                unreserved_wait = False
                timed_out_wait = False
                while True:
                    if _reservation_invalidated():
                        unreserved_wait = True
                        break
                    with self._state_lock:
                        if (
                            self._stop_event.is_set()
                            or self._drain_event.is_set()
                            or self._shutdown_requested
                            or self._draining
                        ):
                            aborted_wait = True
                            break
                        if not any(jid in self._active_jobs for jid in previously_paused_ids):
                            break
                        rem = drain_deadline - time.monotonic()
                        if rem <= 0.0:
                            timed_out_wait = True
                            break
                        self._state_cv.wait(timeout=min(rem, 0.2))

                if unreserved_wait:
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=False,
                        push_clear_heartbeat=True,
                    )
                    return
                if aborted_wait:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return
                if timed_out_wait:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=True)
                    return

                quiesce_ok, quiet_telemetry = self._wait_for_strict_quiescence(
                    min_free_mem_gb=min_free_mem_gb,
                    should_abort=_reservation_invalidated,
                    job=reserved_job,
                )
                if not quiesce_ok:
                    if getattr(self, "_last_strict_quiesce_unreserved", False):
                        self._abort_strict_reservation(
                            paused_handles,
                            push_contended_heartbeat=False,
                            push_clear_heartbeat=True,
                        )
                        return
                    pure_cltm = self._is_pure_cltm_cooldown(
                        getattr(self, "_last_strict_quiesce_assessment", None),
                        quiet_telemetry,
                    )
                    self._abort_strict_reservation(
                        paused_handles,
                        push_contended_heartbeat=not pure_cltm,
                    )
                    if pure_cltm:
                        self._push_status_heartbeat()
                        self._wait_poll(min(self._config.claim_poll_sec, 0.25))
                    return

                try:
                    claim2 = self._client.claim_job(
                        self._node_id,
                        lease_ttl_sec=self._config.lease_ttl_sec,
                        telemetry=quiet_telemetry,
                    )
                except Exception:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return

                if (
                    self._shutdown_requested
                    or self._drain_event.is_set()
                    or self._stop_event.is_set()
                ):
                    if claim2.job is not None:
                        self._release_unspawned_job(claim2.job, reason="agent_shutdown")
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
                    return

            if claim2.job is None:
                # Reserved job was canceled, claimed elsewhere, or could not be admitted yet.
                self._abort_strict_reservation(
                    paused_handles,
                    push_contended_heartbeat=False,
                    push_clear_heartbeat=True,
                )
                if claim2.retry_after_sec > 0.0:
                    self._wait_poll(min(self._config.claim_poll_sec, claim2.retry_after_sec))
                return

            # Hand ownership of paused_handles & evicted_servers to the claimed job thread,
            # clearing paused_handles ONLY AFTER _spawn_job succeeds.
            if _is_strict_job(claim2.job):
                was_degraded = bool(getattr(self, "_last_strict_quiesce_degraded", False))
                degraded_wait = getattr(self, "_last_strict_quiesce_degraded_wait_sec", None)
                last_assess = getattr(self, "_last_strict_quiesce_assessment", None)
                entry = self._spawn_job(
                    claim2.job,
                    paused_handles=list(paused_handles),
                    evicted_servers=evicted_servers,
                    skip_strict_precheck=True,
                    quiesce_degraded=was_degraded,
                    quiesce_degraded_wait_sec=degraded_wait if was_degraded else None,
                    initial_degraded_assessment=last_assess if was_degraded else None,
                )
                if entry is not None:
                    paused_handles.clear()
                else:
                    self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)
            else:
                self._resume_handles(paused_handles)
                paused_handles.clear()
                with self._state_lock:
                    self._reserving_strict_job_id = None
                    self._state_cv.notify_all()
                self._spawn_job(claim2.job, skip_strict_precheck=False)
        except Exception:
            logger.debug(
                "WorkerAgent(%s) strict reservation error for %s",
                self._node_id,
                reserved_job_id,
                exc_info=True,
            )
            self._abort_strict_reservation(paused_handles, push_contended_heartbeat=False)

    # -----------------------------------------------------------------------
    # Per-Job Execution State Machine
    # -----------------------------------------------------------------------

    def _resolve_syncer(self, job: JobRecord) -> Any | None:
        if self._syncer is not None:
            return self._syncer
        if job.sync_mode == "bundle" or bool(job.artifacts):
            from .sync import syncer_for_mode

            return syncer_for_mode(job.sync_mode, base_repo_dir=self._config.base_repo_dir)
        return None

    def _materialize_workdir(self, job: JobRecord) -> tuple[Any | None, Path | None]:
        syncer = self._resolve_syncer(job)
        if job.sync_mode == "bundle":
            assert syncer is not None
            return syncer, syncer.materialize_for_job(job, self._client, self._work_root)
        if syncer is not None and self._syncer is not None:
            return syncer, syncer.materialize_for_job(job, self._client, self._work_root)
        if job.cwd:
            workdir = Path(os.path.realpath(job.cwd))
            if not workdir.is_dir():
                raise FileNotFoundError(f"Working directory does not exist: {workdir}")
            return syncer, workdir
        return syncer, None

    def _ship_agent_error_log(self, entry: _ActiveJob, message: str) -> None:
        """Best-effort ship an agent-generated ``[fast-worker]`` diagnostic line to job logs."""
        text = str(message or "").strip()
        if not text:
            return
        if not text.startswith("[fast-worker]"):
            text = f"[fast-worker] {text}"
        first_line = text.splitlines()[0]
        self._record_output_liveness(entry, time.time(), first_line)
        if entry.fencing_aborted:
            return
        payload = (text + "\n").encode("utf-8", errors="replace")
        try:
            self._client.append_job_logs(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                payload,
            )
        except FencingAbortError:
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            pass

    def _record_output_liveness(
        self,
        entry: _ActiveJob,
        output_at: float | None,
        log_line: str | None,
    ) -> None:
        cleaned = sanitize_log_line(log_line) if isinstance(log_line, str) else None
        parsed_ts: float | None = None
        if output_at is not None and not isinstance(output_at, bool):
            try:
                val = float(output_at)
                if math.isfinite(val):
                    parsed_ts = val
            except (TypeError, ValueError):
                parsed_ts = None
        with self._state_lock:
            if parsed_ts is not None and (
                entry.last_output_at is None or parsed_ts >= entry.last_output_at
            ):
                entry.last_output_at = parsed_ts
            if cleaned:
                entry.last_log_line = cleaned

    def _heartbeat_liveness_kwargs(self, entry: _ActiveJob) -> dict[str, Any]:
        fn = getattr(self._client, "heartbeat_job", None)
        if not callable(fn):
            return {}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return {}
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        supports_out = has_var_kw or "last_output_at" in params
        supports_line = has_var_kw or "last_log_line" in params
        supports_phase = has_var_kw or "phase" in params
        supports_contended = has_var_kw or "contended_midrun" in params
        supports_paused_since = has_var_kw or "paused_since" in params
        supports_paused_sec = has_var_kw or "paused_sec" in params
        supports_paused_count = has_var_kw or "paused_count" in params
        if (
            not supports_out
            and not supports_line
            and not supports_phase
            and not supports_contended
            and not supports_paused_since
            and not supports_paused_sec
            and not supports_paused_count
        ):
            return {}

        with self._state_lock:
            handle = entry.handle
            last_out = entry.last_output_at
            last_line = entry.last_log_line
            phase_val = entry.phase
            contended_val = bool(entry.contended_midrun)

        is_handle_paused = False
        paused_since_val: float | None = None
        paused_sec_val: float | None = None
        paused_count_val: int | None = None
        if handle is not None:
            handle_newer_or_equal = True
            h_out = getattr(handle, "last_output_at", None)
            if h_out is not None and not isinstance(h_out, bool):
                try:
                    h_val = float(h_out)
                    if math.isfinite(h_val):
                        if last_out is None or h_val >= last_out:
                            last_out = h_val
                            handle_newer_or_equal = True
                        else:
                            handle_newer_or_equal = False
                except (TypeError, ValueError):
                    pass
            h_line = getattr(handle, "last_log_line", None)
            if isinstance(h_line, str) and h_line.strip() and (handle_newer_or_equal or not last_line):
                cleaned = sanitize_log_line(h_line)
                if cleaned:
                    last_line = cleaned
            if bool(getattr(handle, "is_running", False)) and bool(getattr(handle, "is_paused", False)):
                is_handle_paused = True
                raw_ps = getattr(handle, "paused_since", None)
                if raw_ps is not None and not isinstance(raw_ps, bool):
                    try:
                        val_ps = float(raw_ps)
                        if math.isfinite(val_ps):
                            paused_since_val = val_ps
                    except (TypeError, ValueError):
                        pass
            raw_psec = getattr(handle, "paused_sec", None)
            if raw_psec is not None and not isinstance(raw_psec, bool):
                try:
                    val_psec = float(raw_psec)
                    if math.isfinite(val_psec) and val_psec >= 0.0:
                        paused_sec_val = val_psec
                except (TypeError, ValueError):
                    pass
            raw_pcnt = getattr(handle, "paused_count", None)
            if raw_pcnt is not None and not isinstance(raw_pcnt, bool):
                try:
                    val_pcnt = int(raw_pcnt)
                    if val_pcnt >= 0:
                        paused_count_val = val_pcnt
                except (TypeError, ValueError):
                    pass

        effective_phase = "paused" if is_handle_paused else phase_val
        extra_kw: dict[str, Any] = {}
        if supports_out and last_out is not None:
            extra_kw["last_output_at"] = last_out
        if supports_line and last_line is not None:
            extra_kw["last_log_line"] = last_line
        if supports_phase and effective_phase in ("quiescing", "running", "paused"):
            extra_kw["phase"] = effective_phase
        if supports_contended and contended_val:
            extra_kw["contended_midrun"] = True
        if supports_paused_since and is_handle_paused and paused_since_val is not None:
            extra_kw["paused_since"] = paused_since_val
        if supports_paused_sec and paused_sec_val is not None and (is_handle_paused or paused_sec_val > 0.0):
            extra_kw["paused_sec"] = paused_sec_val
        if supports_paused_count and paused_count_val is not None and (is_handle_paused or paused_count_val > 0):
            extra_kw["paused_count"] = paused_count_val
        return extra_kw

    def _trigger_job_abort(self, entry: _ActiveJob, *, fencing: bool) -> None:
        with self._state_lock:
            if fencing:
                entry.fencing_aborted = True
            else:
                entry.cancel_requested = True
            entry.abort_event.set()
            handle = entry.handle
        if handle is not None and handle.is_running:
            reason = "fencing_abort" if fencing else "cancelled"
            try:
                handle.cancel(reason=reason)
            except Exception:
                pass

    def _trigger_job_preempt(self, entry: _ActiveJob, *, preempted_by: str | None = None) -> None:
        with self._state_lock:
            entry.preempt_requested = True
            if preempted_by and not entry.preempted_by:
                entry.preempted_by = str(preempted_by)
            entry.abort_event.set()
            handle = entry.handle
        if handle is not None and handle.is_running:
            who = entry.preempted_by or "preempted"
            reason = who if who.startswith("preempted_by:") else f"preempted_by:{who}"
            try:
                handle.cancel(reason=reason)
            except Exception:
                pass

    def _job_lease_heartbeat_loop(
        self,
        entry: _ActiveJob,
        stop_event: threading.Event,
    ) -> None:
        interval = max(
            0.02,
            min(self._config.lease_heartbeat_sec, self._config.lease_ttl_sec / 3.0),
        )
        while not stop_event.wait(timeout=interval):
            if entry.fencing_aborted:
                break
            try:
                liveness_kw = self._heartbeat_liveness_kwargs(entry)
                res = self._client.heartbeat_job(
                    entry.job.job_id,
                    self._node_id,
                    entry.fencing_token,
                    lease_ttl_sec=self._config.lease_ttl_sec,
                    **liveness_kw,
                )
            except (FencingAbortError, NotFoundError):
                self._trigger_job_abort(entry, fencing=True)
                break
            except Exception:
                continue

            if res.abort:
                self._trigger_job_abort(entry, fencing=True)
                break
            if res.cancel_requested and not entry.cancel_requested:
                self._trigger_job_abort(entry, fencing=False)
            elif getattr(res, "preempt_requested", False) and not entry.preempt_requested:
                self._trigger_job_preempt(
                    entry,
                    preempted_by=getattr(res, "preempted_by", None),
                )

    def _spawn_job(
        self,
        job: JobRecord,
        *,
        paused_handles: list[RunningProcessHandle] | None = None,
        evicted_servers: list[str] | None = None,
        skip_strict_precheck: bool = False,
        quiesce_degraded: bool = False,
        quiesce_degraded_wait_sec: float | None = None,
        initial_degraded_assessment: BurdenAssessment | None = None,
    ) -> _ActiveJob | None:
        entry = _ActiveJob(
            job=job,
            fencing_token=int(job.fencing_token),
            paused_handles=list(paused_handles or ()),
            evicted_servers=list(evicted_servers or ()),
            quiesce_degraded=bool(quiesce_degraded),
            quiesce_degraded_wait_sec=quiesce_degraded_wait_sec,
        )
        if quiesce_degraded and initial_degraded_assessment is not None:
            self._record_contender_sample(
                entry,
                sample=initial_degraded_assessment.telemetry,
                q_report=initial_degraded_assessment.quiescence,
                phase_label="admit_degraded",
            )
        thread = threading.Thread(
            target=self._run_job,
            args=(entry,),
            kwargs={"skip_strict_precheck": skip_strict_precheck},
            name=f"fw-job-{job.job_id}",
            daemon=True,
        )
        entry.thread = thread
        aborted_before_start = False
        with self._state_lock:
            if (
                self._shutdown_requested
                or self._drain_event.is_set()
                or self._stop_event.is_set()
            ):
                aborted_before_start = True
            else:
                prev_reserving = self._reserving_strict_job_id
                self._active_jobs[job.job_id] = entry
                if _is_strict_job(job):
                    self._reserving_strict_job_id = job.job_id
                self._job_threads.add(thread)
                try:
                    thread.start()
                except Exception:
                    self._active_jobs.pop(job.job_id, None)
                    self._job_threads.discard(thread)
                    self._reserving_strict_job_id = prev_reserving
                    self._state_cv.notify_all()
                    raise
                self._state_cv.notify_all()
        if aborted_before_start:
            self._release_unspawned_job(job, reason="agent_shutdown")
            return None
        return entry

    def _safe_release_job(self, entry: _ActiveJob, *, reason: str) -> None:
        if entry.fencing_aborted:
            return
        try:
            self._client.release_job(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                reason=reason,
            )
        except FencingAbortError:
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            logger.debug(
                "WorkerAgent(%s) release_job(%s, reason=%s) failed",
                self._node_id,
                entry.job.job_id,
                reason,
                exc_info=True,
            )

    def _safe_complete_job(
        self,
        entry: _ActiveJob,
        *,
        state: JobState | str,
        exit_code: int | None,
        failure_reason: str | None,
        receipt: JobReceipt,
        artifact_ids: list[str],
    ) -> None:
        if entry.fencing_aborted:
            return
        try:
            self._client.complete_job(
                entry.job.job_id,
                self._node_id,
                entry.fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt.to_dict(),
                artifact_ids=artifact_ids,
            )
        except FencingAbortError:
            self._trigger_job_abort(entry, fencing=True)
        except Exception:
            logger.debug(
                "WorkerAgent(%s) complete_job(%s) failed",
                self._node_id,
                entry.job.job_id,
                exc_info=True,
            )

    def _assemble_receipt(
        self,
        *,
        entry: _ActiveJob,
        exec_receipt: ExecutionReceipt | None,
        state: str,
        exit_code: int | None,
        failure_reason: str | None,
        pre_sample: HostBurdenSample | None,
        post_sample: HostBurdenSample | None,
        pre_contenders: int,
        artifact_names: list[str],
        pinned_cores: list[int] | None,
        extra: dict[str, Any] | None = None,
    ) -> JobReceipt:
        job = entry.job
        swap_start = pre_sample.swap_used_mib if pre_sample is not None else None
        swap_end = post_sample.swap_used_mib if post_sample is not None else None
        swap_delta = (
            round(swap_end - swap_start, 3)
            if (swap_start is not None and swap_end is not None)
            else None
        )
        started_at = exec_receipt.started_at if exec_receipt is not None else time.time()
        finished_at = exec_receipt.finished_at if exec_receipt is not None else started_at
        duration_sec = exec_receipt.duration_s if exec_receipt is not None else 0.0
        queue_wait_sec = (
            round(max(0.0, started_at - float(job.enqueued_at)), 3)
            if job.enqueued_at and float(job.enqueued_at) > 0.0
            else None
        )
        peak_fp = exec_receipt.peak_pgrp_footprint_mib if exec_receipt is not None else None
        peak_rss = (
            peak_fp
            if (peak_fp is not None and self._hw.os.lower() == "linux")
            else None
        )
        pre_cltm = pre_sample.gpu_cltm_clamped_frac if pre_sample is not None else None
        post_cltm = post_sample.gpu_cltm_clamped_frac if post_sample is not None else None
        if pre_cltm is not None and post_cltm is not None:
            cltm: float | None = max(float(pre_cltm), float(post_cltm))
        elif post_cltm is not None:
            cltm = float(post_cltm)
        elif pre_cltm is not None:
            cltm = float(pre_cltm)
        else:
            cltm = None

        paused_sec = (
            round(min(duration_sec, max(0.0, float(exec_receipt.paused_s))), 3)
            if exec_receipt is not None
            else 0.0
        )
        paused_count = int(exec_receipt.paused_count) if exec_receipt is not None else 0
        exec_duration_sec = (
            round(max(0.0, float(exec_receipt.exec_duration_s)), 3)
            if (exec_receipt is not None and exec_receipt.exec_duration_s is not None)
            else round(max(0.0, duration_sec - paused_sec), 3)
        )
        timed_out_while_paused = bool(
            state == str(JobState.TIMED_OUT)
            and exec_receipt is not None
            and bool(exec_receipt.paused_at_exit)
        )

        merged_extra: dict[str, Any] = {}
        if exec_receipt is not None:
            merged_extra.update(
                {
                    "end_pgrp_footprint_mib": exec_receipt.end_pgrp_footprint_mib,
                    "log_bytes_written": exec_receipt.log_bytes_written,
                    "log_truncated": exec_receipt.log_truncated,
                    "paused_count": paused_count,
                    "paused_sec": paused_sec,
                    "exec_duration_sec": exec_duration_sec,
                    "paused_at_exit": bool(exec_receipt.paused_at_exit),
                    "placement_warnings": list(exec_receipt.placement_warnings),
                }
            )
            if timed_out_while_paused:
                merged_extra["timed_out_while_paused"] = True
        if (
            pre_sample is not None
            and post_sample is not None
            and pre_sample.agx_recovery_count is not None
            and post_sample.agx_recovery_count is not None
        ):
            merged_extra["agx_recovery_count_delta"] = int(post_sample.agx_recovery_count) - int(
                pre_sample.agx_recovery_count
            )
        if job.quiesce == QuiesceMode.HEADROOM and pre_sample is not None:
            merged_extra["cpu_util_start_pct"] = pre_sample.cpu_util_pct
            merged_extra["requested_cpu_cores"] = job.cpu_cores
        if entry.git_dirty is True:
            merged_extra["git_dirty_note"] = "working tree had uncommitted tracked changes at launch"
        if extra:
            merged_extra.update(extra)

        with self._state_lock:
            cltm_threshold = float(self._node_config.cltm_clamp_threshold)

        receipt = JobReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            job_id=job.job_id,
            node_id=self._node_id,
            attempt=max(1, int(job.attempts)),
            fencing_token=entry.fencing_token,
            queue=job.queue,
            workload_class=str(job.workload_class),
            state=state,
            exit_code=exit_code,
            failure_reason=failure_reason,
            started_at=started_at,
            finished_at=finished_at,
            duration_sec=duration_sec,
            exec_duration_sec=exec_duration_sec,
            paused_sec=paused_sec,
            paused_count=paused_count,
            timed_out_while_paused=timed_out_while_paused,
            queue_wait_sec=queue_wait_sec,
            swap_start_mib=swap_start,
            swap_end_mib=swap_end,
            swap_delta_mib=swap_delta,
            free_uma_start_gb=pre_sample.free_uma_gb if pre_sample is not None else None,
            free_uma_end_gb=post_sample.free_uma_gb if post_sample is not None else None,
            peak_rss_mib=peak_rss,
            peak_phys_footprint_mib=peak_fp,
            agx_util_start_pct=pre_sample.agx_device_util_pct if pre_sample is not None else None,
            agx_util_end_pct=post_sample.agx_device_util_pct if post_sample is not None else None,
            gpu_cltm_frac=cltm,
            thermal_state_start=pre_sample.thermal_state if pre_sample is not None else None,
            thermal_state_end=post_sample.thermal_state if post_sample is not None else None,
            quiesce_mode=str(job.quiesce),
            quiescence_contenders_start=int(pre_contenders),
            evicted_servers=list(entry.evicted_servers),
            placement_backend=type(self._placement).__name__,
            core_tier_applied=(
                exec_receipt.placement_tier if exec_receipt is not None else str(job.core_tier)
            ),
            pinned_cores=list(pinned_cores) if pinned_cores is not None else None,
            demotions_count=exec_receipt.demoted_count if exec_receipt is not None else 0,
            legacy_lock_path=exec_receipt.legacy_lock_path if exec_receipt is not None else None,
            artifact_names=list(artifact_names),
            git_head=entry.git_head,
            git_dirty=entry.git_dirty,
            extra=merged_extra,
        )
        receipt.valid_row61 = compute_valid_row61(
            receipt,
            cltm_clamp_threshold=cltm_threshold,
        )
        return receipt

    def _handle_strict_precheck_failure(self, entry: _ActiveJob) -> None:
        if entry.fencing_aborted:
            return
        if (
            self._shutdown_requested
            or self._drain_event.is_set()
            or self._stop_event.is_set()
        ):
            self._safe_release_job(entry, reason="agent_shutdown")
            return
        if entry.cancel_requested:
            with self._state_lock:
                if self._reserving_strict_job_id == entry.job.job_id:
                    self._reserving_strict_job_id = None
            receipt = self._assemble_receipt(
                entry=entry,
                exec_receipt=None,
                state=str(JobState.CANCELLED),
                exit_code=None,
                failure_reason="cancelled",
                pre_sample=None,
                post_sample=None,
                pre_contenders=0,
                artifact_names=[],
                pinned_cores=None,
            )
            self._safe_complete_job(
                entry,
                state=JobState.CANCELLED,
                exit_code=None,
                failure_reason="cancelled",
                receipt=receipt,
                artifact_ids=[],
            )
            return
        with self._state_lock:
            if self._reserving_strict_job_id == entry.job.job_id:
                self._reserving_strict_job_id = None
            self._strict_contended_until = (
                time.monotonic() + _STRICT_CONTENDED_COOLDOWN_SEC
            )
            self._heartbeat_epoch += 1
        self._push_status_heartbeat(
            override_state=BurdenState.CONTENDED_EXTERNAL,
            exclude_job_id=entry.job.job_id,
        )
        self._safe_release_job(entry, reason="strict_quiescence_contended")

    def _run_job(self, entry: _ActiveJob, *, skip_strict_precheck: bool = False) -> None:
        job = entry.job
        hb_stop = threading.Event()
        hb_thread = threading.Thread(
            target=self._job_lease_heartbeat_loop,
            args=(entry, hb_stop),
            name=f"fw-lease-{job.job_id}",
            daemon=True,
        )
        hb_thread.start()

        syncer: Any | None = None
        workdir: Path | None = None
        materialized = False
        retain_workdir_for_rsync = False
        local_log = self._agent_logs_dir / f"{job.job_id}_{entry.fencing_token}.log"
        log_shipper: _LocalLogShipper | None = None
        pre_sample: HostBurdenSample | None = None
        pre_contenders = 0

        try:
            # -1. Zero-lock --preflight check BEFORE eviction, strict quiescence, demotion, or flock.
            preflight_cmd = (job.preflight_cmd or "").strip()
            if preflight_cmd:
                try:
                    syncer, workdir = self._materialize_workdir(job)
                    materialized = True
                except FencingAbortError:
                    self._trigger_job_abort(entry, fencing=True)
                    return
                except Exception as exc:
                    failure_reason = f"sync_error:{type(exc).__name__}:{exc}"
                    self._ship_agent_error_log(
                        entry,
                        f"[fast-worker] preflight sync failed on {self._node_id}: {failure_reason}",
                    )
                    hb_stop.set()
                    hb_thread.join(timeout=5.0)
                    if entry.fencing_aborted:
                        return
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.FAILED),
                        exit_code=None,
                        failure_reason=failure_reason,
                        pre_sample=None,
                        post_sample=None,
                        pre_contenders=0,
                        artifact_names=[],
                        pinned_cores=None,
                    )
                    self._safe_complete_job(
                        entry,
                        state=JobState.FAILED,
                        exit_code=None,
                        failure_reason=receipt.failure_reason,
                        receipt=receipt,
                        artifact_ids=[],
                    )
                    return

                entry.git_head, entry.git_dirty = _probe_git_state(workdir)
                if entry.fencing_aborted:
                    return

                wall_cap = effective_wall_timeout_sec(job)
                preflight_timeout = min(
                    _PREFLIGHT_MAX_TIMEOUT_SEC,
                    wall_cap if wall_cap is not None else _PREFLIGHT_MAX_TIMEOUT_SEC,
                )
                with self._state_lock:
                    pf_uma_frac = self._node_config.max_uma_fraction
                pf_safe_wired = compute_safe_wired_limit_bytes(
                    self._hw.mem_gb if self._hw.mem_gb > 0.0 else None,
                    max_uma_fraction=pf_uma_frac,
                )
                pf_base_env = dict(os.environ)
                for _stale_lock_key in (
                    M4_LOCK_HELD_ENV,
                    GENERIC_GPU_LOCK_HELD_ENV,
                    GPU_LOCK_HELD_PATH_ENV,
                ):
                    pf_base_env.pop(_stale_lock_key, None)
                pf_spec_env = entry.child_env(self._node_id)
                if job.sync_mode == "bundle" and job.python_mode != "none" and workdir is not None:
                    from .sync import resolve_bundle_execution

                    pf_base_repo = getattr(syncer, "base_repo_dir", None) or self._config.base_repo_dir
                    _, pf_spec_env = resolve_bundle_execution(
                        ["sh", "-c", preflight_cmd],
                        pf_spec_env,
                        workdir=workdir,
                        sync_mode=job.sync_mode,
                        python_mode=job.python_mode,
                        base_repo_dir=pf_base_repo,
                        base_env=pf_base_env,
                    )
                preflight_env = build_child_env(
                    base_env=pf_base_env,
                    spec_env=pf_spec_env,
                    host_ram_gb=self._hw.mem_gb if self._hw.mem_gb > 0.0 else None,
                    max_uma_fraction=pf_uma_frac,
                    safe_wired_limit_bytes=pf_safe_wired,
                    clear_m4_lock_env_key=M4_LOCK_HELD_ENV,
                )
                for _stale_lock_key in (
                    M4_LOCK_HELD_ENV,
                    GENERIC_GPU_LOCK_HELD_ENV,
                    GPU_LOCK_HELD_PATH_ENV,
                ):
                    preflight_env.pop(_stale_lock_key, None)
                pf_ok, pf_rc, pf_err, pf_log = _run_preflight_cmd(
                    preflight_cmd,
                    cwd=workdir,
                    env=preflight_env,
                    timeout_sec=preflight_timeout,
                    abort_event=entry.abort_event,
                    stop_event=self._stop_event,
                )
                if entry.fencing_aborted:
                    return
                if not pf_ok:
                    if self._shutdown_requested or self._drain_event.is_set() or self._stop_event.is_set():
                        hb_stop.set()
                        hb_thread.join(timeout=5.0)
                        if not entry.fencing_aborted:
                            self._safe_release_job(entry, reason="agent_shutdown")
                        return
                    if entry.cancel_requested:
                        receipt = self._assemble_receipt(
                            entry=entry,
                            exec_receipt=None,
                            state=str(JobState.CANCELLED),
                            exit_code=None,
                            failure_reason="cancelled",
                            pre_sample=None,
                            post_sample=None,
                            pre_contenders=0,
                            artifact_names=[],
                            pinned_cores=None,
                            extra={"preflight_aborted": True},
                        )
                        hb_stop.set()
                        hb_thread.join(timeout=5.0)
                        if not entry.fencing_aborted:
                            self._safe_complete_job(
                                entry,
                                state=JobState.CANCELLED,
                                exit_code=None,
                                failure_reason="cancelled",
                                receipt=receipt,
                                artifact_ids=[],
                            )
                        return
                    if pf_log:
                        try:
                            local_log.write_text(pf_log, encoding="utf-8")
                        except OSError:
                            pass
                        try:
                            self._client.append_job_logs(
                                job.job_id,
                                self._node_id,
                                entry.fencing_token,
                                pf_log.encode("utf-8"),
                            )
                        except FencingAbortError:
                            self._trigger_job_abort(entry, fencing=True)
                            return
                        except Exception:
                            pass
                    elif pf_err:
                        self._ship_agent_error_log(
                            entry,
                            f"[fast-worker] preflight failed on {self._node_id}: {pf_err}",
                        )
                        if entry.fencing_aborted:
                            hb_stop.set()
                            hb_thread.join(timeout=5.0)
                            return
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.FAILED),
                        exit_code=pf_rc,
                        failure_reason=pf_err,
                        pre_sample=None,
                        post_sample=None,
                        pre_contenders=0,
                        artifact_names=[],
                        pinned_cores=None,
                        extra={"preflight_failed": True, "preflight_error": pf_err},
                    )
                    hb_stop.set()
                    hb_thread.join(timeout=5.0)
                    if not entry.fencing_aborted:
                        self._safe_complete_job(
                            entry,
                            state=JobState.FAILED,
                            exit_code=pf_rc,
                            failure_reason=pf_err,
                            receipt=receipt,
                            artifact_ids=[],
                        )
                    return

            # 0. Strict eviction + Row-61 quiescence when claimed directly on an idle node.
            if _is_strict_job(job) and not skip_strict_precheck:
                with self._state_lock:
                    entry.phase = "quiescing"
                    self._reserving_strict_job_id = job.job_id
                evict_urls = self._collect_evict_urls()
                evict_timeout = min(15.0, max(0.2, self._config.strict_quiesce_wait_sec))
                evict_ok, evicted_servers = self._run_eviction(
                    evict_urls,
                    timeout_sec=evict_timeout,
                    abort_event=entry.abort_event,
                )
                entry.evicted_servers = evicted_servers
                if not evict_ok:
                    self._handle_strict_precheck_failure(entry)
                    return
                quiesce_ok, _ = self._wait_for_strict_quiescence(
                    min_free_mem_gb=job.min_free_mem_gb,
                    abort_event=entry.abort_event,
                    exclude_job_id=job.job_id,
                    job=job,
                    entry=entry,
                )
                if not quiesce_ok:
                    self._handle_strict_precheck_failure(entry)
                    return

            if entry.fencing_aborted:
                return

            # 1. Soft PGID demotion for concurrent demotable CPU jobs.
            if _job_requires_soft_demotion(job):
                self._sync_soft_demotion()

            if entry.fencing_aborted:
                return

            # 2. Workspace materialization (lazy syncer for bundle; inline fast path for none).
            if not materialized:
                try:
                    syncer, workdir = self._materialize_workdir(job)
                    materialized = True
                except FencingAbortError:
                    self._trigger_job_abort(entry, fencing=True)
                    return
                except Exception as exc:
                    failure_reason = f"sync_error:{type(exc).__name__}:{exc}"
                    self._ship_agent_error_log(
                        entry,
                        f"[fast-worker] workspace sync failed on {self._node_id}: {failure_reason}",
                    )
                    if entry.fencing_aborted:
                        return
                    receipt = self._assemble_receipt(
                        entry=entry,
                        exec_receipt=None,
                        state=str(JobState.FAILED),
                        exit_code=None,
                        failure_reason=failure_reason,
                        pre_sample=None,
                        post_sample=None,
                        pre_contenders=0,
                        artifact_names=[],
                        pinned_cores=None,
                    )
                    self._safe_complete_job(
                        entry,
                        state=JobState.FAILED,
                        exit_code=None,
                        failure_reason=receipt.failure_reason,
                        receipt=receipt,
                        artifact_ids=[],
                    )
                    return

                entry.git_head, entry.git_dirty = _probe_git_state(workdir)

            # 3. Pre-launch telemetry & free-UMA floor check.
            pre_sample = self._probe.sample_burden()
            if (
                job.min_free_mem_gb > 0.0
                and pre_sample.free_uma_gb is not None
                and pre_sample.free_uma_gb < job.min_free_mem_gb
            ):
                reclaim_wait = min(
                    _FREE_UMA_RECLAIM_WAIT_SEC,
                    max(0.05, self._config.strict_quiesce_wait_sec),
                )
                reclaim_deadline = time.monotonic() + reclaim_wait
                while (
                    pre_sample.free_uma_gb is not None
                    and pre_sample.free_uma_gb < job.min_free_mem_gb
                    and time.monotonic() < reclaim_deadline
                ):
                    if (
                        entry.abort_event.is_set()
                        or self._stop_event.is_set()
                        or self._shutdown_requested
                        or self._drain_event.is_set()
                    ):
                        break
                    entry.abort_event.wait(
                        timeout=min(0.25, max(0.01, reclaim_deadline - time.monotonic()))
                    )
                    pre_sample = self._probe.sample_burden()

                if (
                    pre_sample.free_uma_gb is not None
                    and pre_sample.free_uma_gb < job.min_free_mem_gb
                    and not entry.fencing_aborted
                    and not entry.cancel_requested
                    and not self._shutdown_requested
                    and not self._drain_event.is_set()
                ):
                    with self._state_lock:
                        if self._reserving_strict_job_id == job.job_id:
                            self._reserving_strict_job_id = None
                        self._heartbeat_epoch += 1
                    self._push_status_heartbeat(
                        override_state=BurdenState.PRESSURED,
                        exclude_job_id=job.job_id,
                    )
                    self._safe_release_job(entry, reason="low_free_uma")
                    return

            # Capture pre-launch external contender count for receipt.
            pre_quiescence_error = False
            snap_pre = self._snapshot_managed_state(exclude_job_id=job.job_id)
            try:
                pre_q = self._run_quiescence_scan(
                    sample=pre_sample,
                    managed_pgids=snap_pre["managed_pgids"],
                    managed_pids=snap_pre["managed_pids"],
                    active_gpu_jobs=snap_pre["active_gpu"],
                    lock_path=snap_pre["lock_path"],
                    self_holds_lock=snap_pre["self_holds_lock"],
                    external_flock=False,
                )
                pre_contenders = int(pre_q.contender_count)
                if _is_strict_job(job) or entry.quiesce_degraded or pre_contenders > 0:
                    self._record_contender_sample(
                        entry,
                        sample=pre_sample,
                        q_report=pre_q,
                        phase_label="start",
                    )
            except Exception:
                pre_contenders = 0
                pre_quiescence_error = True

            # Pre-launch shutdown / abort gate.
            if entry.fencing_aborted:
                return
            if self._shutdown_requested or self._drain_event.is_set():
                self._safe_release_job(entry, reason="agent_shutdown")
                return
            if entry.cancel_requested:
                receipt = self._assemble_receipt(
                    entry=entry,
                    exec_receipt=None,
                    state=str(JobState.CANCELLED),
                    exit_code=None,
                    failure_reason="cancelled",
                    pre_sample=pre_sample,
                    post_sample=pre_sample,
                    pre_contenders=pre_contenders,
                    artifact_names=[],
                    pinned_cores=None,
                    extra={"quiescence_passed": False} if pre_quiescence_error else None,
                )
                self._safe_complete_job(
                    entry,
                    state=JobState.CANCELLED,
                    exit_code=None,
                    failure_reason="cancelled",
                    receipt=receipt,
                    artifact_ids=[],
                )
                return

            # 4. Build ExecutionSpec and launch via Wave 1C JobExecutor.
            with self._state_lock:
                legacy_lock_path = (
                    self._node_config.legacy_gpu_lock_path
                    if job.workload_class in GPU_WORKLOAD_CLASSES
                    else None
                )
                entry.uses_legacy_lock = bool(legacy_lock_path)

            cpu_threads_req = (
                int(job.cpu_threads)
                if (job.cpu_threads is not None and int(job.cpu_threads) >= 1)
                else None
            )
            pin_cores_req = list(job.pin_cores) if job.pin_cores else None
            with self._state_lock:
                node_uma_frac = self._node_config.max_uma_fraction
            safe_wired_bytes = compute_safe_wired_limit_bytes(
                self._hw.mem_gb if self._hw.mem_gb > 0.0 else None,
                max_uma_fraction=node_uma_frac,
            )
            placement_req = PlacementRequest(
                core_tier=str(job.core_tier),
                cpu_cores=max(1, int(job.cpu_cores)),
                cpu_threads=cpu_threads_req,
                pin_cores=pin_cores_req,
                mem_limit_gb=job.mem_limit_gb,
                prevent_sleep=(job.workload_class in GPU_WORKLOAD_CLASSES),
                dvfs_prewarm_hint=bool(job.dvfs_prewarm_hint),
                safe_wired_limit_bytes=safe_wired_bytes,
            )
            exec_env = entry.child_env(self._node_id)
            exec_env["FAST_WORKER_PREEMPT_EXIT_CODE"] = str(PREEMPT_REQUEUE_EXIT_CODE)
            if job.preemptible:
                exec_env["FAST_WORKER_PREEMPTIBLE"] = "1"
            if job.owner:
                exec_env["FAST_WORKER_OWNER"] = job.owner
            def _on_exec_liveness(*args: Any, **kwargs: Any) -> None:
                ts = kwargs.get(
                    "last_output_at",
                    kwargs.get("output_at", args[0] if len(args) >= 1 else None),
                )
                line = kwargs.get(
                    "last_log_line",
                    kwargs.get("log_line", args[1] if len(args) >= 2 else None),
                )
                self._record_output_liveness(entry, ts, line)

            eff_base_repo = getattr(syncer, "base_repo_dir", None) or self._config.base_repo_dir
            exec_spec_fields = {f.name for f in dataclasses.fields(ExecutionSpec)}
            exec_spec_kwargs: dict[str, Any] = {
                "job_id": job.job_id,
                "cmd": list(job.cmd),
                "cwd": str(workdir) if workdir is not None else None,
                "env": exec_env,
                "placement": placement_req,
                "timeout_sec": effective_wall_timeout_sec(job),
                "kill_grace_sec": job.kill_grace_sec,
                "mem_limit_gb": job.mem_limit_gb,
                "legacy_lock_path": legacy_lock_path,
                "log_path": str(local_log),
                "max_log_bytes": self._config.max_log_bytes,
                "pausable": bool(job.pausable),
                "demotable": bool(job.demotable),
            }
            if "sync_mode" in exec_spec_fields:
                exec_spec_kwargs["sync_mode"] = job.sync_mode
            if "python_mode" in exec_spec_fields:
                exec_spec_kwargs["python_mode"] = job.python_mode
            if "base_repo_dir" in exec_spec_fields and eff_base_repo is not None:
                exec_spec_kwargs["base_repo_dir"] = str(eff_base_repo)
            if "stall_timeout_sec" in exec_spec_fields:
                exec_spec_kwargs["stall_timeout_sec"] = job.stall_timeout_sec
            if "on_output_liveness" in exec_spec_fields:
                exec_spec_kwargs["on_output_liveness"] = _on_exec_liveness
            exec_spec = ExecutionSpec(**exec_spec_kwargs)

            with self._state_lock:
                entry.acquiring_legacy_lock = bool(legacy_lock_path)

            try:
                handle = self._executor.launch(exec_spec)
            except LegacyLockBusyError:
                with self._state_lock:
                    entry.acquiring_legacy_lock = False
                    if self._reserving_strict_job_id == job.job_id:
                        self._reserving_strict_job_id = None
                    self._external_flock_until = time.monotonic() + _EXTERNAL_FLOCK_COOLDOWN_SEC
                    self._heartbeat_epoch += 1
                self._push_status_heartbeat(
                    override_state=BurdenState.CONTENDED_EXTERNAL,
                    external_flock_override=True,
                    exclude_job_id=job.job_id,
                )
                self._safe_release_job(entry, reason="external_flock_busy")
                return
            except Exception as exc:
                with self._state_lock:
                    entry.acquiring_legacy_lock = False
                failure_reason = f"launch_error:{type(exc).__name__}:{exc}"
                self._ship_agent_error_log(
                    entry,
                    f"[fast-worker] launch failed on {self._node_id}: {failure_reason}",
                )
                if entry.fencing_aborted:
                    return
                post_sample = self._probe.sample_burden()
                receipt = self._assemble_receipt(
                    entry=entry,
                    exec_receipt=None,
                    state=str(JobState.FAILED),
                    exit_code=None,
                    failure_reason=failure_reason,
                    pre_sample=pre_sample,
                    post_sample=post_sample,
                    pre_contenders=pre_contenders,
                    artifact_names=[],
                    pinned_cores=None,
                    extra={"quiescence_passed": False} if pre_quiescence_error else None,
                )
                self._safe_complete_job(
                    entry,
                    state=JobState.FAILED,
                    exit_code=None,
                    failure_reason=receipt.failure_reason,
                    receipt=receipt,
                    artifact_ids=[],
                )
                return

            with self._state_lock:
                entry.handle = handle
                entry.acquiring_legacy_lock = False
                entry.phase = "running"
                entry.run_started_mono = time.monotonic()
                aborted_now = entry.abort_event.is_set()
                fencing_now = entry.fencing_aborted
                self._state_cv.notify_all()

            # Notify coordinator promptly when a strict job transitions quiescing -> running.
            if _is_strict_job(job) and not aborted_now:
                try:
                    liveness_kw = self._heartbeat_liveness_kwargs(entry)
                    if "phase" in liveness_kw:
                        self._client.heartbeat_job(
                            entry.job.job_id,
                            self._node_id,
                            entry.fencing_token,
                            lease_ttl_sec=self._config.lease_ttl_sec,
                            **liveness_kw,
                        )
                except (FencingAbortError, NotFoundError):
                    self._trigger_job_abort(entry, fencing=True)
                    aborted_now = True
                    fencing_now = True
                except Exception:
                    pass

            # Immediately demote if a soft/GPU job is already active.
            self._sync_soft_demotion()

            if aborted_now:
                try:
                    if entry.preempt_requested and not fencing_now and not entry.cancel_requested:
                        who = entry.preempted_by or "preempted"
                        p_reason = who if who.startswith("preempted_by:") else f"preempted_by:{who}"
                        handle.cancel(reason=p_reason)
                    else:
                        handle.cancel(reason="fencing_abort" if fencing_now else "cancelled")
                except Exception:
                    pass

            # 5. Start live local log shipping and await process-group completion.
            log_shipper = _LocalLogShipper(
                log_path=local_log,
                entry=entry,
                node_id=self._node_id,
                client=self._client,
                interval_sec=self._config.log_flush_interval_sec,
                on_fencing_abort=self._trigger_job_abort,
                on_output_liveness=self._record_output_liveness,
            )
            log_shipper.start()

            exec_receipt = handle.wait()

            # Final log flush BEFORE complete_job (skipped if fencing_aborted).
            log_shipper.stop_and_final_flush()
            log_shipper = None

            # 6. Post-run telemetry, artifacts, receipt assembly, and complete_job.
            post_sample = self._probe.sample_burden()
            if _is_strict_job(job) or entry.quiesce_degraded:
                try:
                    snap_post = self._snapshot_managed_state(exclude_job_id=job.job_id)
                    post_q = self._run_quiescence_scan(
                        sample=post_sample,
                        managed_pgids=snap_post["managed_pgids"],
                        managed_pids=snap_post["managed_pids"],
                        active_gpu_jobs=snap_post["active_gpu"],
                        lock_path=snap_post["lock_path"],
                        self_holds_lock=snap_post["self_holds_lock"],
                        external_flock=False,
                    )
                    if post_q.contender_count > 0 or entry.quiesce_degraded:
                        self._record_contender_sample(
                            entry,
                            sample=post_sample,
                            q_report=post_q,
                            phase_label="end",
                        )
                except Exception:
                    pass

            artifact_names: list[str] = []
            artifact_error: str | None = None
            extra_receipt: dict[str, Any] = {}
            if pre_quiescence_error:
                extra_receipt["quiescence_passed"] = False
            with self._state_lock:
                rec_degraded = bool(entry.quiesce_degraded)
                rec_degraded_wait = entry.quiesce_degraded_wait_sec
                rec_contenders_seen = sorted(entry.contenders_seen)
                rec_contender_samples = list(entry.contender_samples)
                rec_during_total = int(entry.during_total_ticks)
                rec_during_contended = int(entry.during_contended_ticks)
                rec_during_max_consec = int(entry.during_max_consec_contended)
                rec_midrun_cats = sorted(entry.midrun_contender_categories)
            if _is_strict_job(job) or rec_degraded or rec_contender_samples:
                extra_receipt["quiesce_degraded"] = rec_degraded
                if rec_degraded_wait is not None:
                    extra_receipt["quiesce_degraded_wait_sec"] = rec_degraded_wait
                extra_receipt["contenders_seen"] = rec_contenders_seen
                extra_receipt["contender_samples"] = rec_contender_samples
                extra_receipt["burden_interval_sec"] = float(self._config.burden_interval_sec)
                if rec_during_total > 0 or rec_during_contended > 0:
                    extra_receipt["during_total_ticks"] = rec_during_total
                    extra_receipt["during_contended_ticks"] = rec_during_contended
                    extra_receipt["during_max_consec_contended"] = rec_during_max_consec
                if rec_midrun_cats:
                    extra_receipt["midrun_contender_categories"] = rec_midrun_cats
            if job.artifacts and not entry.fencing_aborted:
                try:
                    art_root = (
                        workdir
                        if workdir is not None
                        else Path(os.path.realpath(os.getcwd()))
                    )
                    if job.artifact_sync_mode == "rsync":
                        from .sync import build_artifact_sha256_manifest

                        manifest = build_artifact_sha256_manifest(art_root, job.artifacts)
                        artifact_names = sorted(manifest.keys())
                        extra_receipt["artifact_sync_mode"] = "rsync"
                        extra_receipt["artifact_root"] = str(art_root)
                        extra_receipt["artifact_sha256"] = manifest
                        if artifact_names:
                            retain_workdir_for_rsync = True
                            extra_receipt["workdir_retained_for_rsync"] = True
                    else:
                        art_syncer = syncer or self._resolve_syncer(job)
                        if art_syncer is not None:
                            artifact_names = list(
                                art_syncer.collect_artifacts(
                                    job,
                                    art_root,
                                    self._client,
                                    node_id=self._node_id,
                                    fencing_token=entry.fencing_token,
                                )
                            )
                except FencingAbortError:
                    self._trigger_job_abort(entry, fencing=True)
                except Exception as exc:
                    artifact_error = f"artifact_error:{type(exc).__name__}:{exc}"
                    self._ship_agent_error_log(
                        entry,
                        f"[fast-worker] artifact sync failed on {self._node_id}: {artifact_error}",
                    )

            final_state = exec_receipt.state
            final_reason = exec_receipt.failure_reason
            if artifact_error is not None:
                extra_receipt["artifact_error"] = artifact_error
                if final_state == str(JobState.SUCCEEDED):
                    final_state = str(JobState.FAILED)
                    final_reason = artifact_error

            pinned_cores = (
                list(handle.plan.preexec_affinity)
                if handle.plan.preexec_affinity is not None
                else None
            )
            job_receipt = self._assemble_receipt(
                entry=entry,
                exec_receipt=exec_receipt,
                state=final_state,
                exit_code=exec_receipt.exit_code,
                failure_reason=final_reason,
                pre_sample=pre_sample,
                post_sample=post_sample,
                pre_contenders=pre_contenders,
                artifact_names=artifact_names,
                pinned_cores=pinned_cores,
                extra=extra_receipt,
            )

            # Stop lease heartbeat thread before final completion or preemption requeue.
            hb_stop.set()
            hb_thread.join(timeout=5.0)

            with self._state_lock:
                was_preempted = bool(entry.preempt_requested)
                preempted_by_who = entry.preempted_by
                was_cancelled = bool(entry.cancel_requested)
            cooperative_requeue = (
                bool(job.preemptible)
                and exec_receipt.exit_code == PREEMPT_REQUEUE_EXIT_CODE
                and not was_cancelled
            )
            if (was_preempted or cooperative_requeue) and not entry.fencing_aborted and not was_cancelled:
                # handle.wait() has already reaped the full PGID and released the legacy GPU flock.
                if preempted_by_who:
                    p_reason = (
                        preempted_by_who
                        if preempted_by_who.startswith("preempted_by:")
                        else f"preempted_by:{preempted_by_who}"
                    )
                else:
                    p_reason = "preempted_by:cooperative_checkpoint"
                self._safe_release_job(entry, reason=p_reason)
            elif not entry.fencing_aborted:
                self._safe_complete_job(
                    entry,
                    state=final_state,
                    exit_code=exec_receipt.exit_code,
                    failure_reason=final_reason,
                    receipt=job_receipt,
                    artifact_ids=artifact_names,
                )
        finally:
            hb_stop.set()
            if log_shipper is not None:
                try:
                    log_shipper._stop_event.set()
                    if log_shipper._thread is not None:
                        log_shipper._thread.join(timeout=2.0)
                except Exception:
                    pass
            if hb_thread.is_alive():
                hb_thread.join(timeout=5.0)

            try:
                local_log.unlink(missing_ok=True)
            except OSError:
                pass
            if syncer is not None and workdir is not None and not retain_workdir_for_rsync:
                try:
                    syncer.cleanup_workdir(job, workdir)
                except Exception:
                    pass

            with self._state_lock:
                entry.acquiring_legacy_lock = False
                entry.phase = "finishing"
                paused_to_resume = list(entry.paused_handles)
                entry.paused_handles.clear()

            # Resume paused CPU jobs BEFORE clearing strict reservation & waking _claim_loop.
            self._resume_handles(paused_to_resume)

            with self._state_lock:
                self._active_jobs.pop(job.job_id, None)
                if self._reserving_strict_job_id == job.job_id:
                    self._reserving_strict_job_id = None
                if entry.thread is not None:
                    self._job_threads.discard(entry.thread)
                self._state_cv.notify_all()

            self._sync_soft_demotion()


# ---------------------------------------------------------------------------
# OS Service Unit Generators (launchd & Rootless systemd --user)
# ---------------------------------------------------------------------------


def _validate_service_args(
    *,
    role: str,
    program_args: Sequence[str],
) -> list[str]:
    if role not in _VALID_SERVICE_ROLES:
        valid = ", ".join(sorted(_VALID_SERVICE_ROLES))
        raise ValidationError(f"invalid service role {role!r}; expected one of: {valid}")
    if not isinstance(program_args, Sequence) or isinstance(program_args, (str, bytes)):
        raise ValidationError("program_args must be a non-empty sequence of strings")
    args = [str(a) for a in program_args]
    if not args or any(not a for a in args):
        raise ValidationError("program_args must contain non-empty strings")
    for arg in args:
        if any(ch in arg for ch in ("\r", "\n", "\x00")):
            raise ValidationError(f"program_args contains forbidden control characters: {arg!r}")
        if arg == "--token" or arg.startswith("--token="):
            raise ValidationError(
                "service unit program_args must not pass '--token' on argv; "
                "use '--token-file' or environment variables instead"
            )
    return args


def _systemd_escape_arg(arg: str, *, escape_dollar: bool = True) -> str:
    escaped = arg.replace("%", "%%")
    special_chars = ('"', "'", "\\", "$", ";") if escape_dollar else ('"', "'", "\\", ";")
    needs_quotes = (
        not escaped
        or any(ch.isspace() for ch in escaped)
        or any(ch in escaped for ch in special_chars)
    )
    if not needs_quotes:
        return escaped
    quoted = escaped.replace("\\", "\\\\").replace('"', '\\"')
    if escape_dollar:
        quoted = quoted.replace("$", "$$")
    return f'"{quoted}"'


def render_launchd_plist(
    *,
    role: Literal["up", "serve", "agent"],
    program_args: Sequence[str],
    state_dir: Path,
    label: str | None = None,
    env_path: str | None = None,
) -> str:
    """Render a macOS ``launchd`` plist XML with ``ProcessType=Interactive`` (K10)."""
    args = _validate_service_args(role=role, program_args=program_args)
    resolved_state = Path(os.path.realpath(os.fspath(state_dir)))
    resolved_label = (
        label.strip()
        if isinstance(label, str) and label.strip()
        else f"com.fast-silicon.fast-worker.{role}"
    )
    resolved_path = (
        env_path
        if env_path is not None
        else (os.environ.get("PATH") or _DEFAULT_LAUNCHD_PATH)
    )

    plist_dict: dict[str, Any] = {
        "EnvironmentVariables": {
            "FAST_WORKER_STATE_DIR": str(resolved_state),
            "PATH": resolved_path,
        },
        "KeepAlive": {"SuccessfulExit": False},
        "Label": resolved_label,
        "ProcessType": "Interactive",
        "ProgramArguments": args,
        "RunAtLoad": True,
        "StandardErrorPath": str(resolved_state / f"launchd-{role}.stderr.log"),
        "StandardOutPath": str(resolved_state / f"launchd-{role}.stdout.log"),
        "ThrottleInterval": 5,
        "WorkingDirectory": str(resolved_state),
    }
    return plistlib.dumps(plist_dict, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def render_systemd_unit(
    *,
    role: Literal["up", "serve", "agent"],
    program_args: Sequence[str],
    state_dir: Path,
    description: str | None = None,
) -> str:
    """Render a rootless ``systemd --user`` service unit (no negative OOMScoreAdjust)."""
    args = _validate_service_args(role=role, program_args=program_args)
    raw_state = os.fspath(state_dir)
    if isinstance(raw_state, bytes):
        raw_state = os.fsdecode(raw_state)
    if any(ch in raw_state for ch in ("\r", "\n", "\x00")):
        raise ValidationError("state_dir contains forbidden control characters")
    resolved_state = Path(os.path.realpath(raw_state))
    resolved_state_str = str(resolved_state)
    if any(ch in resolved_state_str for ch in ("\r", "\n", "\x00")):
        raise ValidationError("state_dir contains forbidden control characters")
    resolved_desc = (
        description.strip()
        if isinstance(description, str) and description.strip()
        else f"fast-worker ({role})"
    )
    if any(ch in resolved_desc for ch in ("\r", "\n", "\x00")):
        raise ValidationError("description contains forbidden control characters")

    exec_start = " ".join(_systemd_escape_arg(a) for a in args)
    working_dir = resolved_state_str.replace("%", "%%")
    env_state_escaped = _systemd_escape_arg(
        f"FAST_WORKER_STATE_DIR={resolved_state_str}",
        escape_dollar=False,
    )
    lines = [
        "[Unit]",
        f"Description={resolved_desc}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={working_dir}",
        f"Environment={env_state_escaped}",
        f"ExecStart={exec_start}",
        "Restart=on-failure",
        "RestartSec=5",
        "TimeoutStopSec=45",
        "KillMode=mixed",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ]
    return "\n".join(lines)


def default_service_path(
    *,
    role: Literal["up", "serve", "agent"],
    platform_kind: Literal["launchd", "systemd"],
) -> Path:
    """Return the default user-level service definition path for ``launchd`` or ``systemd``."""
    if role not in _VALID_SERVICE_ROLES:
        valid = ", ".join(sorted(_VALID_SERVICE_ROLES))
        raise ValidationError(f"invalid service role {role!r}; expected one of: {valid}")
    if platform_kind not in _VALID_SERVICE_PLATFORMS:
        valid = ", ".join(sorted(_VALID_SERVICE_PLATFORMS))
        raise ValidationError(
            f"invalid platform_kind {platform_kind!r}; expected one of: {valid}"
        )
    if platform_kind == "launchd":
        return (
            Path.home()
            / "Library"
            / "LaunchAgents"
            / f"com.fast-silicon.fast-worker.{role}.plist"
        )
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    config_root = Path(xdg_config) if xdg_config else (Path.home() / ".config")
    return config_root / "systemd" / "user" / f"fast-worker-{role}.service"


__all__ = [
    "AgentConfig",
    "WorkerAgent",
    "default_service_path",
    "derive_node_id",
    "discover_cached_weights",
    "render_launchd_plist",
    "render_systemd_unit",
]
