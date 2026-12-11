"""Active host quiescence scanning and 6-state machine burden classification.

Aligns with Row-61 contender thresholds while separating ``fast-worker``-managed
process-group trees from external contenders, catching silent low-CPU external
Metal jobs via AGX utilization, and probing external legacy ``flock`` locks
non-blockingly.

Pure Python 3.12+ standard library only (zero third-party or ``fast_shared``
dependencies).
"""

from __future__ import annotations

import dataclasses
import errno
import os
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

from .telemetry import HostBurdenSample, ProcessInfo, TelemetryProbe, create_telemetry_probe

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONTENDER_CATEGORIES: tuple[str, ...] = (
    "browser",
    "compute_worker",
    "os_indexing_or_backup",
    "window_server",
    "compiler_toolchain",
    "ide_helper",
    "high_cpu_process",
)

BURDEN_STATES: tuple[str, ...] = (
    "idle",
    "busy_managed",
    "reserving_strict",
    "contended_external",
    "pressured",
    "draining",
)

_THERMAL_SEVERITY: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}

_OS_INDEXING_OR_BACKUP_BINS = frozenset(
    {
        "mds",
        "mds_stores",
        "mdworker",
        "mdworker_shared",
        "backupd",
        "mediaanalysisd",
        "photoanalysisd",
        "photolibraryd",
        "corespotlightd",
        "spotlightknowledged",
        "bird",
        "contactsd",
        "knowledgeconstructiond",
        "xprotectremediator",
        "xprotectservice",
        "xprotect",
    }
)

_COMPILER_TOOLCHAIN_BINS = frozenset(
    {
        "xcodebuild",
        "clang",
        "clang++",
        "swift-frontend",
        "swiftc",
        "metal",
        "metallib",
        "mtlcompilerservice",
        "anecompilerservice",
        "ld",
        "rustc",
        "cc1",
        "cc1plus",
    }
)

_METAL_XPC_COMPILER_BINS = frozenset({"mtlcompilerservice"})

_HEAVY_PYTHON_ML_RSS_MIB: float = 1024.0  # 1 GiB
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


def _is_metal_xpc_compiler_process(low: str, cmd_base: str) -> bool:
    """Return True for macOS Metal XPC shader compiler daemons (ppid=1, outside job PGID)."""
    return (
        cmd_base in _METAL_XPC_COMPILER_BINS
        or "/mtlcompilerservice.xpc/" in low
        or cmd_base.startswith("mtlcompilerservice")
    )


_ELECTRON_IDE_BINS = frozenset(
    {
        "code",
        "cursor",
        "windsurf",
        "claude",
        "electron",
    }
)


def _is_ide_helper_process(low: str, cmd_base: str) -> bool:
    """Return True for Electron/IDE UI helper processes (never compute/compiler workers)."""
    has_electron_type = (
        "--type=gpu-process" in low
        or "--type=renderer" in low
        or "--type=utility" in low
    )
    is_helper_bin = (
        " helper" in cmd_base
        or cmd_base.endswith("helper")
        or "electron" in cmd_base
        or cmd_base in _ELECTRON_IDE_BINS
    )
    is_macos_framework_helper = ".app/contents/frameworks/" in low and " helper" in cmd_base
    return (has_electron_type and is_helper_bin) or is_macos_framework_helper


# ---------------------------------------------------------------------------
# Self-Contained Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContenderProcess:
    """External non-managed process contending for host CPU/GPU resources."""

    pid: int
    ppid: int
    pgid: int
    cpu_pct: float
    category: str
    command: str
    basename: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContenderProcess:
        raw_base = data.get("basename")
        return cls(
            pid=int(data["pid"]),
            ppid=int(data.get("ppid", 0)),
            pgid=int(data.get("pgid", 0)),
            cpu_pct=float(data.get("cpu_pct", 0.0)),
            category=str(data.get("category", "high_cpu_process")),
            command=str(data.get("command", "")),
            basename=None if raw_base is None else str(raw_base),
        )


@dataclass(frozen=True)
class QuiescenceReport:
    """Host Row-61 quiescence evaluation excluding managed worker trees."""

    quiescent: bool
    contender_count: int
    categories: list[str]
    contenders: list[ContenderProcess]
    agx_util_pct: float | None
    external_flock_held: bool
    reason: str
    advisory_contenders: list[ContenderProcess] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "quiescent": self.quiescent,
            "contender_count": self.contender_count,
            "categories": list(self.categories),
            "contenders": [c.to_dict() for c in self.contenders],
            "advisory_contenders": [c.to_dict() for c in self.advisory_contenders],
            "agx_util_pct": self.agx_util_pct,
            "external_flock_held": self.external_flock_held,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuiescenceReport:
        agx_raw = data.get("agx_util_pct")
        contenders_raw = data.get("contenders") or []
        advisory_raw = data.get("advisory_contenders") or []
        return cls(
            quiescent=bool(data.get("quiescent", False)),
            contender_count=int(data.get("contender_count", len(contenders_raw))),
            categories=[str(cat) for cat in (data.get("categories") or [])],
            contenders=[
                c if isinstance(c, ContenderProcess) else ContenderProcess.from_dict(c)
                for c in contenders_raw
            ],
            advisory_contenders=[
                c if isinstance(c, ContenderProcess) else ContenderProcess.from_dict(c)
                for c in advisory_raw
            ],
            agx_util_pct=None if agx_raw is None else float(agx_raw),
            external_flock_held=bool(data.get("external_flock_held", False)),
            reason=str(data.get("reason", "")),
        )


@dataclass(frozen=True)
class BurdenThresholds:
    """Configurable admission and backpressure thresholds for ``assess_host_burden``."""

    max_uma_fraction: float = 0.78
    min_free_mem_gb: float = 4.0
    swap_delta_halt_mib: float = 64.0
    min_free_swap_mb: float = 1024.0
    thermal_backpressure_level: str = "serious"
    cltm_clamp_threshold: float = 0.15
    agx_external_util_threshold_pct: float = 5.0
    strict_max_swap_delta_mib: float = 0.0
    window_server_block_cpu_pct: float = 80.0
    browser_block_cpu_pct: float = 15.0
    ide_helper_block_cpu_pct: float = 60.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BurdenThresholds:
        return cls(
            max_uma_fraction=float(data.get("max_uma_fraction", 0.78)),
            min_free_mem_gb=float(data.get("min_free_mem_gb", 4.0)),
            swap_delta_halt_mib=float(data.get("swap_delta_halt_mib", 64.0)),
            min_free_swap_mb=float(data.get("min_free_swap_mb", 1024.0)),
            thermal_backpressure_level=str(data.get("thermal_backpressure_level", "serious")),
            cltm_clamp_threshold=float(data.get("cltm_clamp_threshold", 0.15)),
            agx_external_util_threshold_pct=float(
                data.get("agx_external_util_threshold_pct", 5.0)
            ),
            strict_max_swap_delta_mib=float(data.get("strict_max_swap_delta_mib", 0.0)),
            window_server_block_cpu_pct=float(
                data.get("window_server_block_cpu_pct", 80.0)
            ),
            browser_block_cpu_pct=float(data.get("browser_block_cpu_pct", 15.0)),
            ide_helper_block_cpu_pct=float(data.get("ide_helper_block_cpu_pct", 60.0)),
        )


@dataclass(frozen=True)
class BurdenAssessment:
    """Full host burden classification and per-class admission permissions."""

    burden_state: str
    allow_gpu: bool
    allow_cpu: bool
    allow_ane: bool
    allow_strict_bench: bool
    reasons: list[str] = field(default_factory=list)
    telemetry: HostBurdenSample = field(default_factory=lambda: HostBurdenSample(timestamp=0.0))
    quiescence: QuiescenceReport = field(
        default_factory=lambda: QuiescenceReport(
            quiescent=True,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=None,
            external_flock_held=False,
            reason="quiescent",
        )
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "burden_state": self.burden_state,
            "allow_gpu": self.allow_gpu,
            "allow_cpu": self.allow_cpu,
            "allow_ane": self.allow_ane,
            "allow_strict_bench": self.allow_strict_bench,
            "reasons": list(self.reasons),
            "telemetry": self.telemetry.to_dict(),
            "quiescence": self.quiescence.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BurdenAssessment:
        tel_raw = data.get("telemetry")
        qui_raw = data.get("quiescence")
        telemetry = (
            tel_raw
            if isinstance(tel_raw, HostBurdenSample)
            else HostBurdenSample.from_dict(tel_raw or {})
        )
        quiescence = (
            qui_raw
            if isinstance(qui_raw, QuiescenceReport)
            else QuiescenceReport.from_dict(qui_raw or {})
        )
        return cls(
            burden_state=str(data.get("burden_state", "idle")),
            allow_gpu=bool(data.get("allow_gpu", False)),
            allow_cpu=bool(data.get("allow_cpu", False)),
            allow_ane=bool(data.get("allow_ane", False)),
            allow_strict_bench=bool(data.get("allow_strict_bench", False)),
            reasons=[str(r) for r in (data.get("reasons") or [])],
            telemetry=telemetry,
            quiescence=quiescence,
        )


# ---------------------------------------------------------------------------
# Non-Blocking External Legacy Flock Probe
# ---------------------------------------------------------------------------


def check_external_flock(
    lock_path: str | os.PathLike[str] | None,
    *,
    held_by_self: bool = False,
) -> bool:
    """Probe whether an external process currently holds an exclusive ``flock`` on ``lock_path``.

    Returns ``False`` when ``held_by_self`` is ``True``, ``lock_path`` does not
    exist, or ``fcntl`` is unavailable. Never blocks and never creates the file.
    """
    if held_by_self or not lock_path or _fcntl is None:
        return False
    canonical = os.path.realpath(os.fspath(lock_path))
    if not os.path.exists(canonical):
        return False
    fd = -1
    acquired = False
    try:
        fd = os.open(canonical, os.O_RDONLY)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            acquired = True
            return False
        except BlockingIOError:
            return True
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return True
            return False
    except OSError:
        return False
    finally:
        if acquired and fd >= 0:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            except OSError:
                pass
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Row-61 Contender Classifier & PGID-Aware Scanner
# ---------------------------------------------------------------------------


def _extract_cmd_base(command: str) -> str:
    stripped = (command or "").strip()
    if not stripped:
        return ""
    tokens = stripped.split()
    first = tokens[0]
    norm = " ".join(tokens)
    low_cmd = norm.lower()
    # Handle macOS .app bundle executable paths that contain spaces (e.g. "Google Chrome"),
    # matching only within the executable path prefix (before argument boundaries).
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


_CONTENDER_BASE_UNSAFE_RE = re.compile(r"[^a-z0-9._+-]+")


def sanitize_contender_basename(command: str) -> str | None:
    """Return a PII-free, path-free sanitized executable basename for operator telemetry."""
    raw = _extract_cmd_base(command)
    if not raw:
        return None
    leaf = raw.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip().lower()
    cleaned = _CONTENDER_BASE_UNSAFE_RE.sub("_", leaf).strip("_.-+")
    if not cleaned or cleaned in (".", ".."):
        return None
    return cleaned[:32].rstrip("_.-+") or None


def format_contender_summary(
    contenders: Sequence[ContenderProcess],
    *,
    max_items: int = 4,
) -> str | None:
    """Format a compact PII-free contender summary including sanitized process basenames."""
    if not contenders:
        return None
    parts: list[str] = []
    limit = max(1, int(max_items))
    for contender in contenders[:limit]:
        base = contender.basename or sanitize_contender_basename(contender.command)
        if base and base not in (contender.category, contender.category.replace("_", "")):
            label = f"{contender.category}:{base}"
        else:
            label = contender.category
        parts.append(f"{label}(pid={contender.pid},{contender.cpu_pct:.0f}%)")
    if len(contenders) > limit:
        parts.append(f"+{len(contenders) - limit}")
    return ",".join(parts)


def classify_contender_process(proc: ProcessInfo) -> str | None:
    """Classify a single ``ProcessInfo`` under Row-61 thresholds into a PII-free category.

    Returns one of the 6 categories in ``CONTENDER_CATEGORIES`` or ``None`` if
    the process does not cross any contention threshold.
    """
    cmd = (proc.command or "").strip()
    if not cmd:
        return "high_cpu_process" if proc.cpu_pct >= 40.0 else None

    if "ab_bench_harness.py" in cmd or "fast-bench-check" in cmd:
        return None

    low = cmd.lower()
    cmd_base = _extract_cmd_base(cmd)
    cpu = float(proc.cpu_pct)

    # 1. Browsers (Chromium GPU/Helper >= 0.5% or active main >= 10.0%, Firefox/Safari >= 15.0%)
    is_chromium = (
        "chrome" in low
        or "chromium" in low
        or "microsoft edge" in low
        or "msedge" in low
        or "/arc.app/" in low
        or cmd_base == "arc"
        or "brave" in low
    )
    if is_chromium and ("gpu" in low or "helper" in low or cpu >= 10.0) and cpu >= 0.5:
        return "browser"
    if ("firefox" in low or "safari" in low) and cpu >= 15.0:
        return "browser"

    # 2. WindowServer (>= 15.0%)
    if cmd_base == "windowserver" and cpu >= 15.0:
        return "window_server"

    # 3. OS indexing / backup / media analysis / XProtect / iCloud sync (>= 5.0%)
    is_os_indexing = (
        cmd_base in _OS_INDEXING_OR_BACKUP_BINS
        or cmd_base.startswith("xprotect")
        or "/mediaanalysis.framework/" in low
        or "/photoanalysis.framework/" in low
    )
    if is_os_indexing and cpu >= 5.0:
        return "os_indexing_or_backup"

    # 4. Compiler / shader toolchain (>= 10.0%)
    if (
        cmd_base in _COMPILER_TOOLCHAIN_BINS
        or _is_metal_xpc_compiler_process(low, cmd_base)
    ) and cpu >= 10.0:
        return "compiler_toolchain"

    # 5. Compute / ML / test runners (>= 10.0%, or >= 1 GiB ML Python workers >= 0.5%)
    # Exempt IDE language_server / language-server LSP backends from compute_worker
    # (they remain governed by the >= 40% high_cpu_process rule below).
    is_language_server = "language_server" in low or "language-server" in low
    is_python_bin = (
        cmd_base in ("python", "python3")
        or cmd_base.startswith("python3.")
        or cmd_base.startswith("python2")
    )
    mem_mib = max(
        float(proc.rss_mib or 0.0),
        float(proc.phys_footprint_mib or 0.0),
    )
    is_heavy_python_ml = (
        is_python_bin
        and not is_language_server
        and mem_mib >= _HEAVY_PYTHON_ML_RSS_MIB
        and cpu >= 0.5
        and any(tok in low for tok in _HEAVY_PYTHON_ML_TOKENS)
    )
    is_compute_runner = not is_language_server and (
        "mlx" in low
        or "pytest" in low
        or "llama" in low
        or "coreml" in low
        or is_python_bin
    )
    if (is_compute_runner and cpu >= 10.0) or is_heavy_python_ml:
        return "compute_worker"

    # 6. Electron / IDE UI helpers (>= 10.0%; advisory when <= ide_helper_block_cpu_pct and AGX idle)
    if _is_ide_helper_process(low, cmd_base) and cpu >= 10.0:
        return "ide_helper"

    # 7. Any other high-CPU process (>= 40.0%)
    if cpu >= 40.0:
        return "high_cpu_process"

    return None


def _is_descendant_of_managed(
    pid: int,
    ppid_by_pid: dict[int, int],
    pgid_by_pid: dict[int, int],
    managed_pids: set[int],
    managed_pgids: set[int],
) -> bool:
    """Return True if ``pid`` or any ancestor belongs to a managed PID or PGID."""
    cur = pid
    visited: set[int] = set()
    while cur > 1 and cur not in visited:
        visited.add(cur)
        if cur in managed_pids:
            return True
        pg = pgid_by_pid.get(cur, 0)
        if pg > 0 and pg in managed_pgids:
            return True
        nxt = ppid_by_pid.get(cur, 0)
        if nxt <= 1 or nxt == cur:
            break
        cur = nxt
    return False


def _collect_self_ancestors(self_pid: int, ppid_by_pid: dict[int, int]) -> set[int]:
    """Return ``self_pid`` and its direct upward ancestor chain (never siblings)."""
    ancestors: set[int] = {self_pid}
    cur = self_pid
    visited: set[int] = set()
    while cur > 1 and cur not in visited:
        visited.add(cur)
        parent = ppid_by_pid.get(cur, 0)
        if parent <= 1 or parent == cur:
            break
        ancestors.add(parent)
        cur = parent
    return ancestors


def scan_quiescence(
    *,
    processes: Sequence[ProcessInfo] | None = None,
    probe: TelemetryProbe | None = None,
    managed_pgids: Collection[int] = (),
    managed_pids: Collection[int] = (),
    ignore_pids: Collection[int] = (),
    exclude_self: bool = True,
    self_pid: int | None = None,
    agx_device_util_pct: float | None = None,
    active_gpu_jobs: int = 0,
    agx_external_util_threshold_pct: float = 5.0,
    window_server_block_cpu_pct: float = 80.0,
    browser_block_cpu_pct: float = 15.0,
    ide_helper_block_cpu_pct: float = 60.0,
    legacy_lock_path: str | os.PathLike[str] | None = None,
    legacy_lock_held_by_self: bool = False,
    external_flock_held: bool | None = None,
) -> QuiescenceReport:
    """Evaluate host quiescence while excluding ``fast-worker``-managed PGID/PID trees."""
    if processes is None:
        owned_probe = probe is None
        active_probe = (
            probe if probe is not None else create_telemetry_probe(enable_ioreport=False)
        )
        try:
            list_fn = getattr(active_probe, "list_processes", None)
            proc_list: Sequence[ProcessInfo] = list_fn() if callable(list_fn) else ()
        finally:
            if owned_probe:
                close_fn = getattr(active_probe, "close", None)
                if callable(close_fn):
                    close_fn()
    else:
        proc_list = processes

    m_pids = {int(p) for p in managed_pids if int(p) > 0}
    m_pgids = {int(g) for g in managed_pgids if int(g) > 0}
    direct_ignore = {int(p) for p in ignore_pids if int(p) > 0}

    ppid_by_pid: dict[int, int] = {}
    pgid_by_pid: dict[int, int] = {}
    for proc in proc_list:
        ppid_by_pid[proc.pid] = proc.ppid
        pgid_by_pid[proc.pid] = proc.pgid

    if exclude_self:
        spid = os.getpid() if self_pid is None else int(self_pid)
        direct_ignore.update(_collect_self_ancestors(spid, ppid_by_pid))
        if self_pid is None:
            ppid = os.getppid()
            if ppid > 1:
                direct_ignore.add(ppid)

    contenders: list[ContenderProcess] = []
    advisory_contenders: list[ContenderProcess] = []
    for proc in proc_list:
        if proc.pid in direct_ignore:
            continue
        if proc.pid in m_pids or (proc.pgid > 0 and proc.pgid in m_pgids):
            continue
        if (m_pids or m_pgids) and _is_descendant_of_managed(
            proc.pid, ppid_by_pid, pgid_by_pid, m_pids, m_pgids
        ):
            continue
        category = classify_contender_process(proc)
        if category is not None:
            entry = ContenderProcess(
                pid=proc.pid,
                ppid=proc.ppid,
                pgid=proc.pgid,
                cpu_pct=round(float(proc.cpu_pct), 2),
                category=category,
                command=proc.command[:120],
                basename=sanitize_contender_basename(proc.command),
            )
            low_cmd = (proc.command or "").strip().lower()
            cmd_base = _extract_cmd_base(proc.command or "")
            # Routine desktop WindowServer (< window_server_block_cpu_pct), idle background
            # browser helpers (< browser_block_cpu_pct), idle Electron/IDE UI helpers
            # (<= ide_helper_block_cpu_pct) while AGX GPU util stays < 5%, and macOS
            # MTLCompilerService XPC shader compilers triggered by an active managed GPU
            # job (active_gpu_jobs > 0, ppid=1 outside job PGID; fs-65t4) are recorded as
            # advisory rather than falsely blocking or invalidating strict GPU benchmarks.
            # When active_gpu_jobs == 0, MTLCompilerService remains a blocking contender.
            if (
                (
                    category == "window_server"
                    and float(proc.cpu_pct) < float(window_server_block_cpu_pct)
                )
                or (
                    category == "browser"
                    and float(proc.cpu_pct) < float(browser_block_cpu_pct)
                )
                or (
                    category == "ide_helper"
                    and float(ide_helper_block_cpu_pct) > 0.0
                    and float(proc.cpu_pct) <= float(ide_helper_block_cpu_pct)
                )
                or (
                    int(active_gpu_jobs) > 0
                    and _is_metal_xpc_compiler_process(low_cmd, cmd_base)
                )
            ):
                advisory_contenders.append(entry)
            else:
                contenders.append(entry)

    ext_flock = (
        bool(external_flock_held)
        if external_flock_held is not None
        else check_external_flock(legacy_lock_path, held_by_self=legacy_lock_held_by_self)
    )

    external_agx_busy = (
        active_gpu_jobs == 0
        and agx_device_util_pct is not None
        and float(agx_device_util_pct) >= float(agx_external_util_threshold_pct)
    )

    categories = sorted({c.category for c in contenders})
    reasons: list[str] = []
    if ext_flock:
        reasons.append("external_flock_held")
    if external_agx_busy and agx_device_util_pct is not None:
        reasons.append(f"external_agx_util:{agx_device_util_pct:.1f}%")
    if contenders:
        reasons.append(f"external_contenders:{','.join(categories)}")

    quiescent = not reasons
    reason = "quiescent" if quiescent else "; ".join(reasons)
    return QuiescenceReport(
        quiescent=quiescent,
        contender_count=len(contenders),
        categories=categories,
        contenders=contenders,
        agx_util_pct=agx_device_util_pct,
        external_flock_held=ext_flock,
        reason=reason,
        advisory_contenders=advisory_contenders,
    )


# ---------------------------------------------------------------------------
# 6-State Machine Burden Classifier
# ---------------------------------------------------------------------------


def _evaluate_pressure_reasons(
    telemetry: HostBurdenSample,
    thresholds: BurdenThresholds,
) -> list[str]:
    reasons: list[str] = []

    vm_pressure = (telemetry.vm_pressure or "unknown").strip().lower()
    if vm_pressure not in ("normal", "unknown"):
        reasons.append(f"vm_pressure:{vm_pressure}")

    if (
        telemetry.free_uma_gb is not None
        and telemetry.free_uma_gb < thresholds.min_free_mem_gb
    ):
        reasons.append(
            f"low_free_uma:{telemetry.free_uma_gb:.2f}GB<{thresholds.min_free_mem_gb:.2f}GB"
        )

    if (
        telemetry.total_mem_gb is not None
        and telemetry.total_mem_gb > 0.0
        and telemetry.free_uma_gb is not None
    ):
        used_frac = max(
            0.0, (telemetry.total_mem_gb - telemetry.free_uma_gb) / telemetry.total_mem_gb
        )
        if used_frac > thresholds.max_uma_fraction:
            reasons.append(
                f"uma_fraction:{used_frac:.2f}>{thresholds.max_uma_fraction:.2f}"
            )

    zero_swap_pool = (
        telemetry.swap_total_mib is not None
        and telemetry.swap_total_mib <= 0.0
        and (telemetry.swap_free_mib or 0.0) <= 0.0
    )
    if (
        telemetry.swap_free_mib is not None
        and not zero_swap_pool
        and thresholds.min_free_swap_mb > 0.0
        and telemetry.swap_free_mib < thresholds.min_free_swap_mb
    ):
        reasons.append(
            f"low_free_swap:{telemetry.swap_free_mib:.1f}MiB<{thresholds.min_free_swap_mb:.1f}MiB"
        )

    thermal_state = (telemetry.thermal_state or "unknown").strip().lower()
    therm_sev = _THERMAL_SEVERITY.get(thermal_state)
    thresh_sev = _THERMAL_SEVERITY.get(
        (thresholds.thermal_backpressure_level or "serious").strip().lower(), 2
    )
    if therm_sev is not None and therm_sev >= thresh_sev:
        reasons.append(f"thermal_state:{thermal_state}")

    if (
        telemetry.gpu_cltm_clamped_frac is not None
        and telemetry.gpu_cltm_clamped_frac > thresholds.cltm_clamp_threshold
    ):
        reasons.append(
            f"gpu_cltm_clamped:{telemetry.gpu_cltm_clamped_frac:.2f}>{thresholds.cltm_clamp_threshold:.2f}"
        )

    return reasons


def _collect_external_contention_reasons(
    quiescence: QuiescenceReport,
    *,
    ext_flock: bool,
    external_agx_busy: bool,
    effective_agx_util: float | None,
) -> list[str]:
    """Build exact external contention reasons without ever emitting ``"quiescent"``."""
    reasons: list[str] = []
    if ext_flock:
        reasons.append("external_flock_held")
    if external_agx_busy and effective_agx_util is not None:
        reasons.append(f"external_agx_util:{float(effective_agx_util):.1f}%")
    if quiescence.categories:
        reasons.append(f"external_contenders:{','.join(quiescence.categories)}")
    elif quiescence.contenders:
        cats = sorted({c.category for c in quiescence.contenders})
        reasons.append(f"external_contenders:{','.join(cats)}")
    if not reasons and not quiescence.quiescent:
        raw_reason = (quiescence.reason or "").strip()
        if raw_reason and raw_reason.lower() != "quiescent":
            reasons.append(raw_reason)
        else:
            reasons.append("external_contention")
    return reasons


def assess_host_burden(
    telemetry: HostBurdenSample,
    *,
    quiescence: QuiescenceReport | None = None,
    thresholds: BurdenThresholds | None = None,
    active_gpu_jobs: int = 0,
    active_cpu_jobs: int = 0,
    active_ane_jobs: int = 0,
    draining: bool = False,
    reserving_strict: bool = False,
    external_flock_held: bool = False,
) -> BurdenAssessment:
    """Classify host burden into the 6-state machine and compute admission permissions.

    States (in priority order):
    - ``draining``: operator drain requested; claim nothing new.
    - ``pressured``: VM/UMA/swap/thermal/CLTM backpressure triggered; blocks new
      admissions until pressure clears (also records ``"reserving_strict"`` in
      ``reasons`` when a strict reservation is active).
    - ``reserving_strict``: node reserved for an ``exclusive_bench``; blocks new
      GPU/CPU/ANE jobs and sets ``allow_strict_bench=True`` only once managed
      jobs reach 0, quiescence holds, pressure is clear, and ``swap_delta <= 0``.
    - ``contended_external``: external flock, external AGX utilization >= 5%, or
      external Row-61 contenders detected; always blocks ``strict_bench``, and
      blocks ``gpu`` when external flock or external AGX is active.
    - ``busy_managed``: only ``fast-worker`` jobs running; allows compatible
      co-executing classes (``gpu`` when no GPU job active, ``cpu``, ``ane``)
      and blocks ``strict_bench`` until drained.
    - ``idle``: 0 managed jobs, quiescent, healthy; allows all workloads
      (``strict_bench`` also gated on ``swap_delta_10s <= strict_max_swap_delta_mib``).
    """
    cfg = thresholds if thresholds is not None else BurdenThresholds()

    if quiescence is None:
        ext_agx = (
            active_gpu_jobs == 0
            and telemetry.agx_device_util_pct is not None
            and telemetry.agx_device_util_pct >= cfg.agx_external_util_threshold_pct
        )
        q_reasons: list[str] = []
        if external_flock_held:
            q_reasons.append("external_flock_held")
        if ext_agx and telemetry.agx_device_util_pct is not None:
            q_reasons.append(f"external_agx_util:{telemetry.agx_device_util_pct:.1f}%")
        quiescence = QuiescenceReport(
            quiescent=not q_reasons,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=telemetry.agx_device_util_pct,
            external_flock_held=external_flock_held,
            reason="quiescent" if not q_reasons else "; ".join(q_reasons),
        )

    active_managed = int(active_gpu_jobs) + int(active_cpu_jobs) + int(active_ane_jobs)
    pressure_reasons = _evaluate_pressure_reasons(telemetry, cfg)
    swap_delta_spike = (
        telemetry.swap_delta_10s_mib is not None
        and telemetry.swap_delta_10s_mib > cfg.swap_delta_halt_mib
    )
    swap_spike_reason = (
        f"swap_delta_spike:{telemetry.swap_delta_10s_mib:.1f}MiB>{cfg.swap_delta_halt_mib:.1f}MiB"
        if swap_delta_spike and telemetry.swap_delta_10s_mib is not None
        else None
    )
    swap_growing_for_strict = (
        telemetry.swap_delta_10s_mib is not None
        and telemetry.swap_delta_10s_mib > cfg.strict_max_swap_delta_mib
    )
    effective_agx_util = (
        telemetry.agx_device_util_pct
        if telemetry.agx_device_util_pct is not None
        else quiescence.agx_util_pct
    )
    external_agx_busy = (
        active_gpu_jobs == 0
        and effective_agx_util is not None
        and float(effective_agx_util) >= cfg.agx_external_util_threshold_pct
    )
    ext_flock = quiescence.external_flock_held or bool(external_flock_held)
    external_gpu_busy = ext_flock or external_agx_busy
    external_contended = (not quiescence.quiescent) or external_gpu_busy
    ext_reasons = (
        _collect_external_contention_reasons(
            quiescence,
            ext_flock=ext_flock,
            external_agx_busy=external_agx_busy,
            effective_agx_util=effective_agx_util,
        )
        if external_contended
        else []
    )

    # 1. Draining
    if draining:
        return BurdenAssessment(
            burden_state="draining",
            allow_gpu=False,
            allow_cpu=False,
            allow_ane=False,
            allow_strict_bench=False,
            reasons=["node_draining"],
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 2. Pressured (UMA / VM pressure / low free swap / thermal / CLTM clamping)
    if pressure_reasons:
        p_reasons = list(pressure_reasons)
        if swap_spike_reason is not None:
            p_reasons.append(swap_spike_reason)
        if reserving_strict:
            p_reasons.append("reserving_strict")
        return BurdenAssessment(
            burden_state="pressured",
            allow_gpu=False,
            allow_cpu=False,
            allow_ane=False,
            allow_strict_bench=False,
            reasons=p_reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 3. Reserving for strict exclusive benchmark
    if reserving_strict:
        reasons = ["reserving_strict"]
        if active_managed > 0:
            reasons.append(f"draining_managed_jobs:{active_managed}")
        if ext_reasons:
            reasons.extend(ext_reasons)
        if swap_spike_reason is not None:
            reasons.append(swap_spike_reason)
        elif swap_growing_for_strict and telemetry.swap_delta_10s_mib is not None:
            reasons.append(
                f"swap_delta_positive:{telemetry.swap_delta_10s_mib:.1f}MiB>{cfg.strict_max_swap_delta_mib:.1f}MiB"
            )
        strict_ready = (
            active_managed == 0
            and not external_contended
            and not swap_growing_for_strict
            and not swap_delta_spike
        )
        return BurdenAssessment(
            burden_state="reserving_strict",
            allow_gpu=False,
            allow_cpu=False,
            allow_ane=False,
            allow_strict_bench=strict_ready,
            reasons=reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 4. External contention (raw flock, external AGX util >= 5%, or Row-61 contenders)
    if external_contended:
        c_reasons = list(ext_reasons)
        if swap_spike_reason is not None:
            c_reasons.append(swap_spike_reason)
        return BurdenAssessment(
            burden_state="contended_external",
            allow_gpu=(not external_gpu_busy) and (active_gpu_jobs == 0),
            allow_cpu=not swap_delta_spike,
            allow_ane=True,
            allow_strict_bench=False,
            reasons=c_reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 5. Busy with managed fast-worker jobs only
    if active_managed > 0:
        b_reasons = [
            f"managed_jobs:gpu={active_gpu_jobs},cpu={active_cpu_jobs},ane={active_ane_jobs}"
        ]
        if swap_spike_reason is not None:
            b_reasons.append(swap_spike_reason)
        return BurdenAssessment(
            burden_state="busy_managed",
            allow_gpu=(active_gpu_jobs == 0),
            allow_cpu=not swap_delta_spike,
            allow_ane=True,
            allow_strict_bench=False,
            reasons=b_reasons,
            telemetry=telemetry,
            quiescence=quiescence,
        )

    # 6. Idle & quiescent (a pure transient swap_delta spike pauses CPU & strict bench,
    #    while allowing normal non-strict GPU jobs when UMA/swap_free/VM/thermal are healthy)
    idle_reasons = ["idle_quiescent"]
    if swap_spike_reason is not None:
        idle_reasons.append(swap_spike_reason)
    elif swap_growing_for_strict and telemetry.swap_delta_10s_mib is not None:
        idle_reasons.append(
            f"swap_delta_positive:{telemetry.swap_delta_10s_mib:.1f}MiB>{cfg.strict_max_swap_delta_mib:.1f}MiB"
        )
    return BurdenAssessment(
        burden_state="idle",
        allow_gpu=True,
        allow_cpu=not swap_delta_spike,
        allow_ane=True,
        allow_strict_bench=(not swap_growing_for_strict) and (not swap_delta_spike),
        reasons=idle_reasons,
        telemetry=telemetry,
        quiescence=quiescence,
    )
