"""Process-group job executor with live PGID controls, memory watchdog, and receipts.

Pure Python 3.12+ stdlib implementation with zero external dependencies.

Lifecycle guarantees:
1. Acquire ``LegacyFlockGuard.acquire_nonblocking()`` BEFORE planning/spawning
   when ``legacy_lock_path`` is set, injecting the three lock-inheritance env
   vars into the child environment.
2. Spawn the subprocess with ``start_new_session=True`` so it owns a dedicated
   process group (``pgid == proc.pid``), capturing merged stdout+stderr via a
   non-blocking size-capped log writer (``max_log_bytes``).
3. Monitor wall-clock ``timeout_sec``, external cancellation, and a periodic
   process-group physical-memory watchdog summing ``phys_footprint`` (Darwin
   ``libproc.proc_pid_rusage(RUSAGE_INFO_V4)``) or ``VmRSS`` (Linux ``/proc``)
   across every live PID in ``pgid``.
4. Teardown invariant (BUG-1 / P1-2): on cancel, timeout, or
   ``mem_limit_exceeded``, ALWAYS send ``SIGCONT`` first (waking any
   ``SIGSTOP``'d children) followed by ``SIGTERM`` to ``-pgid``, wait up to
   ``kill_grace_sec`` for BOTH leader reap and zero remaining PGID PIDs,
   escalate to ``SIGKILL`` across the full PGID until every process in ``pgid``
   is dead, stop ``caffeinate`` if active, flush logs, release placement
   allocations, and ONLY THEN release ``LegacyFlockGuard``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO, Callable, Mapping

from fast_worker.legacy_lock import LegacyFlockGuard, M4_LOCK_HELD_ENV, canonical_lock_path
from fast_worker.placement import (
    PlacementBackend,
    PlacementPlan,
    PlacementRequest,
    create_placement_backend,
    list_pgid_pids,
    read_pgid_footprint_mib,
    read_pid_lifetime_max_footprint_mib,
)

RECEIPT_SCHEMA_VERSION = "fast-worker.receipt.v1"
VALID_RECEIPT_STATES: tuple[str, ...] = (
    "succeeded",
    "failed",
    "timed_out",
    "cancelled",
    "mem_limit_exceeded",
)
DEFAULT_MAX_LOG_BYTES = 50 * 1024 * 1024
DEFAULT_WATCHDOG_INTERVAL_SEC = 2.0
_POLL_SLICE_SEC = 0.05
_TEARDOWN_POLL_SEC = 0.02
_SIGKILL_WAIT_SEC = 5.0


@dataclass(frozen=True)
class ExecutionSpec:
    """Complete execution specification for a single local job run."""

    job_id: str
    cmd: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    placement: PlacementRequest = field(default_factory=PlacementRequest)
    timeout_sec: float | None = None
    kill_grace_sec: float = 15.0
    mem_limit_gb: float | None = None
    legacy_lock_path: str | None = None
    log_path: str = ""
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES
    pausable: bool = False
    demotable: bool = True
    watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC
    legacy_lock_retry_sec: float = 0.2
    inherit_env: bool = True

    def __post_init__(self) -> None:
        if not self.job_id or not isinstance(self.job_id, str):
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(self.cmd, list) or len(self.cmd) == 0 or not all(isinstance(x, str) for x in self.cmd):
            raise ValueError("cmd must be a non-empty list of strings")
        if self.timeout_sec is not None:
            if (
                isinstance(self.timeout_sec, bool)
                or not isinstance(self.timeout_sec, (int, float))
                or not math.isfinite(self.timeout_sec)
                or self.timeout_sec <= 0.0
            ):
                raise ValueError(f"timeout_sec must be finite > 0, got {self.timeout_sec!r}")
            object.__setattr__(self, "timeout_sec", float(self.timeout_sec))
        if (
            isinstance(self.kill_grace_sec, bool)
            or not isinstance(self.kill_grace_sec, (int, float))
            or not math.isfinite(self.kill_grace_sec)
            or self.kill_grace_sec < 0.0
        ):
            raise ValueError(f"kill_grace_sec must be finite >= 0, got {self.kill_grace_sec!r}")
        object.__setattr__(self, "kill_grace_sec", float(self.kill_grace_sec))
        if self.mem_limit_gb is not None:
            if (
                isinstance(self.mem_limit_gb, bool)
                or not isinstance(self.mem_limit_gb, (int, float))
                or not math.isfinite(self.mem_limit_gb)
                or self.mem_limit_gb <= 0.0
            ):
                raise ValueError(f"mem_limit_gb must be finite > 0, got {self.mem_limit_gb!r}")
            object.__setattr__(self, "mem_limit_gb", float(self.mem_limit_gb))
        if not isinstance(self.max_log_bytes, int) or isinstance(self.max_log_bytes, bool) or self.max_log_bytes < 0:
            raise ValueError(f"max_log_bytes must be an integer >= 0, got {self.max_log_bytes!r}")
        if (
            isinstance(self.watchdog_interval_sec, bool)
            or not isinstance(self.watchdog_interval_sec, (int, float))
            or not math.isfinite(self.watchdog_interval_sec)
            or self.watchdog_interval_sec <= 0.0
        ):
            raise ValueError(
                f"watchdog_interval_sec must be finite > 0, got {self.watchdog_interval_sec!r}"
            )
        object.__setattr__(self, "watchdog_interval_sec", float(self.watchdog_interval_sec))
        if (
            isinstance(self.legacy_lock_retry_sec, bool)
            or not isinstance(self.legacy_lock_retry_sec, (int, float))
            or not math.isfinite(self.legacy_lock_retry_sec)
            or self.legacy_lock_retry_sec < 0.0
        ):
            raise ValueError(
                f"legacy_lock_retry_sec must be finite >= 0, got {self.legacy_lock_retry_sec!r}"
            )
        object.__setattr__(self, "legacy_lock_retry_sec", float(self.legacy_lock_retry_sec))

    def effective_mem_limit_gb(self) -> float | None:
        if self.mem_limit_gb is not None:
            return self.mem_limit_gb
        return self.placement.mem_limit_gb

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "cmd": list(self.cmd),
            "cwd": self.cwd,
            "env": dict(self.env),
            "placement": self.placement.to_dict(),
            "timeout_sec": self.timeout_sec,
            "kill_grace_sec": self.kill_grace_sec,
            "mem_limit_gb": self.mem_limit_gb,
            "legacy_lock_path": self.legacy_lock_path,
            "log_path": self.log_path,
            "max_log_bytes": self.max_log_bytes,
            "pausable": self.pausable,
            "demotable": self.demotable,
            "watchdog_interval_sec": self.watchdog_interval_sec,
            "legacy_lock_retry_sec": self.legacy_lock_retry_sec,
            "inherit_env": self.inherit_env,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionSpec:
        placement_raw = data.get("placement")
        placement = (
            placement_raw
            if isinstance(placement_raw, PlacementRequest)
            else PlacementRequest.from_dict(placement_raw or {})
        )
        timeout_raw = data.get("timeout_sec")
        mem_raw = data.get("mem_limit_gb")
        return cls(
            job_id=str(data["job_id"]),
            cmd=[str(x) for x in data["cmd"]],
            cwd=(str(data["cwd"]) if data.get("cwd") is not None else None),
            env={str(k): str(v) for k, v in dict(data.get("env", {})).items()},
            placement=placement,
            timeout_sec=(float(timeout_raw) if timeout_raw is not None else None),
            kill_grace_sec=float(data.get("kill_grace_sec", 15.0)),
            mem_limit_gb=(float(mem_raw) if mem_raw is not None else None),
            legacy_lock_path=(
                str(data["legacy_lock_path"]) if data.get("legacy_lock_path") is not None else None
            ),
            log_path=str(data.get("log_path", "")),
            max_log_bytes=int(data.get("max_log_bytes", DEFAULT_MAX_LOG_BYTES)),
            pausable=bool(data.get("pausable", False)),
            demotable=bool(data.get("demotable", True)),
            watchdog_interval_sec=float(data.get("watchdog_interval_sec", DEFAULT_WATCHDOG_INTERVAL_SEC)),
            legacy_lock_retry_sec=float(data.get("legacy_lock_retry_sec", 0.2)),
            inherit_env=bool(data.get("inherit_env", True)),
        )


@dataclass(frozen=True)
class ExecutionReceipt:
    """Structured final receipt emitted after job teardown completes."""

    schema_version: str = RECEIPT_SCHEMA_VERSION
    job_id: str = ""
    state: str = "failed"
    exit_code: int | None = None
    failure_reason: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    duration_s: float = 0.0
    peak_pgrp_footprint_mib: float = 0.0
    end_pgrp_footprint_mib: float = 0.0
    placement_tier: str = "auto"
    placement_warnings: list[str] = field(default_factory=list)
    legacy_lock_path: str | None = None
    log_bytes_written: int = 0
    log_truncated: bool = False
    demoted_count: int = 0
    paused_count: int = 0

    def __post_init__(self) -> None:
        if self.state not in VALID_RECEIPT_STATES:
            raise ValueError(
                f"Invalid receipt state {self.state!r}; expected one of {VALID_RECEIPT_STATES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "state": self.state,
            "exit_code": self.exit_code,
            "failure_reason": self.failure_reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "peak_pgrp_footprint_mib": self.peak_pgrp_footprint_mib,
            "end_pgrp_footprint_mib": self.end_pgrp_footprint_mib,
            "placement_tier": self.placement_tier,
            "placement_warnings": list(self.placement_warnings),
            "legacy_lock_path": self.legacy_lock_path,
            "log_bytes_written": self.log_bytes_written,
            "log_truncated": self.log_truncated,
            "demoted_count": self.demoted_count,
            "paused_count": self.paused_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionReceipt:
        exit_raw = data.get("exit_code")
        return cls(
            schema_version=str(data.get("schema_version", RECEIPT_SCHEMA_VERSION)),
            job_id=str(data.get("job_id", "")),
            state=str(data.get("state", "failed")),
            exit_code=(int(exit_raw) if exit_raw is not None else None),
            failure_reason=(
                str(data["failure_reason"]) if data.get("failure_reason") is not None else None
            ),
            started_at=float(data.get("started_at", 0.0)),
            finished_at=float(data.get("finished_at", 0.0)),
            duration_s=float(data.get("duration_s", 0.0)),
            peak_pgrp_footprint_mib=float(data.get("peak_pgrp_footprint_mib", 0.0)),
            end_pgrp_footprint_mib=float(data.get("end_pgrp_footprint_mib", 0.0)),
            placement_tier=str(data.get("placement_tier", "auto")),
            placement_warnings=[str(w) for w in data.get("placement_warnings", [])],
            legacy_lock_path=(
                str(data["legacy_lock_path"]) if data.get("legacy_lock_path") is not None else None
            ),
            log_bytes_written=int(data.get("log_bytes_written", 0)),
            log_truncated=bool(data.get("log_truncated", False)),
            demoted_count=int(data.get("demoted_count", 0)),
            paused_count=int(data.get("paused_count", 0)),
        )


class CappedLogWriter:
    """Append-only size-capped pipe drainer keeping runaway job logs bounded.

    Continues reading from the subprocess pipe until EOF even after
    ``max_log_bytes`` is reached so noisy children never stall on a full pipe.
    Appends a single truncation notice once the cap is exceeded and flushes
    every chunk immediately for byte-offset live tailing.
    """

    def __init__(
        self,
        log_path: str | Path,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
        *,
        file_obj: BinaryIO | None = None,
    ) -> None:
        self._log_path = Path(log_path)
        self._max_log_bytes = max(0, int(max_log_bytes))
        self._file_obj: BinaryIO | None = file_obj
        self._bytes_written = 0
        self._job_bytes_written = 0
        self._truncated = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pipe: Any = None

    @property
    def bytes_written(self) -> int:
        with self._lock:
            return self._bytes_written

    @property
    def truncated(self) -> bool:
        with self._lock:
            return self._truncated

    def close(self) -> None:
        """Close any pre-opened file handle if the drain thread was never started."""
        if self._thread is None and self._file_obj is not None:
            out = self._file_obj
            self._file_obj = None
            try:
                out.close()
            except Exception:
                pass

    def start(self, pipe: Any) -> None:
        self._pipe = pipe
        if self._file_obj is None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file_obj = open(self._log_path, "wb")
        thread = threading.Thread(
            target=self._drain,
            name=f"fw-log-{self._log_path.name}",
            daemon=True,
        )
        try:
            thread.start()
        except BaseException:
            self.close()
            raise
        self._thread = thread

    def _drain(self) -> None:
        pipe = self._pipe
        out = self._file_obj
        self._file_obj = None
        try:
            if pipe is None or out is None:
                return
            try:
                fd = pipe.fileno()
            except Exception:
                fd = -1

            notice = f"\n[fast-worker] log truncated at {self._max_log_bytes} bytes\n".encode("utf-8")
            with out:
                while True:
                    try:
                        if fd >= 0:
                            chunk = os.read(fd, 16384)
                        else:
                            chunk = pipe.read(16384)
                    except InterruptedError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break

                    with self._lock:
                        if self._truncated:
                            continue
                        remaining = self._max_log_bytes - self._job_bytes_written
                        if len(chunk) <= remaining:
                            out.write(chunk)
                            out.flush()
                            self._job_bytes_written += len(chunk)
                            self._bytes_written += len(chunk)
                        else:
                            if remaining > 0:
                                part = chunk[:remaining]
                                out.write(part)
                                self._job_bytes_written += len(part)
                                self._bytes_written += len(part)
                            out.write(notice)
                            out.flush()
                            self._bytes_written += len(notice)
                            self._truncated = True
        finally:
            if out is not None:
                try:
                    out.close()
                except Exception:
                    pass
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)


def _apply_preexec(
    preexec_affinity: list[int] | None,
    preexec_nice: int | None,
) -> None:
    """Apply Linux CPU affinity and/or POSIX nice value in the child process."""
    if preexec_affinity is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(preexec_affinity))
    if preexec_nice is not None:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, int(preexec_nice))
        except PermissionError:
            pass


def _make_preexec_fn(plan: PlacementPlan) -> Callable[[], None] | None:
    if plan.preexec_affinity is None and plan.preexec_nice is None:
        return None
    affinity = list(plan.preexec_affinity) if plan.preexec_affinity is not None else None
    nice = plan.preexec_nice

    def _preexec() -> None:
        _apply_preexec(affinity, nice)

    return _preexec


def _safe_killpg(pgid: int, sig: int) -> bool:
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False


def _safe_kill_pid(pid: int, sig: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False


def _force_kill_and_reap_pgid(
    proc: subprocess.Popen[bytes],
    pgid: int,
    *,
    wait_sec: float = _SIGKILL_WAIT_SEC,
) -> None:
    """Escalate to SIGKILL across ``pgid`` until leader is reaped and PGID is empty."""
    kill_deadline = time.monotonic() + max(0.0, wait_sec)
    last_kill_mono: float | None = None
    while True:
        now = time.monotonic()
        if last_kill_mono is None or (now - last_kill_mono) >= 0.25:
            _safe_killpg(pgid, signal.SIGCONT)
            _safe_killpg(pgid, signal.SIGKILL)
            for pid in list_pgid_pids(pgid):
                _safe_kill_pid(pid, signal.SIGCONT)
                _safe_kill_pid(pid, signal.SIGKILL)
            last_kill_mono = now

        leader_done = proc.poll() is not None
        remaining_pids = list_pgid_pids(pgid)
        if leader_done and not remaining_pids:
            return
        if now >= kill_deadline:
            break
        time.sleep(_TEARDOWN_POLL_SEC)

    if proc.poll() is None:
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


_EXITED_CLD_CODES: frozenset[int] = frozenset(
    code
    for name in ("CLD_EXITED", "CLD_KILLED", "CLD_DUMPED")
    if (code := getattr(os, name, None)) is not None
)

_DARWIN_P_PID = 1
_DARWIN_WNOHANG = 0x01
_DARWIN_WEXITED = 0x04
_DARWIN_WNOWAIT = 0x20
_DARWIN_EXITED_CLD_CODES: frozenset[int] = frozenset((1, 2, 3))


class _DarwinSigInfo(ctypes.Structure):
    """Exact ABI layout of Darwin ``siginfo_t`` (104 bytes, <sys/signal.h>)."""

    _fields_ = [
        ("si_signo", ctypes.c_int32),   # offset 0
        ("si_errno", ctypes.c_int32),   # offset 4
        ("si_code", ctypes.c_int32),    # offset 8
        ("si_pid", ctypes.c_int32),     # offset 12
        ("si_uid", ctypes.c_uint32),    # offset 16
        ("si_status", ctypes.c_int32),  # offset 20
        ("_pad", ctypes.c_uint8 * 80),  # offsets 24..103 (total 104 bytes)
    ]


_DARWIN_LIBSYSTEM_LOCK = threading.Lock()
_DARWIN_LIBSYSTEM_LOADED = False
_DARWIN_LIBSYSTEM: ctypes.CDLL | None = None


def _get_darwin_libsystem() -> ctypes.CDLL | None:
    global _DARWIN_LIBSYSTEM_LOADED, _DARWIN_LIBSYSTEM
    if sys.platform != "darwin":
        return None
    if _DARWIN_LIBSYSTEM_LOADED:
        return _DARWIN_LIBSYSTEM
    with _DARWIN_LIBSYSTEM_LOCK:
        if not _DARWIN_LIBSYSTEM_LOADED:
            try:
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                lib.waitid.argtypes = [
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_int,
                ]
                lib.waitid.restype = ctypes.c_int
                _DARWIN_LIBSYSTEM = lib
            except (OSError, AttributeError):
                _DARWIN_LIBSYSTEM = None
            _DARWIN_LIBSYSTEM_LOADED = True
    return _DARWIN_LIBSYSTEM


def _peek_child_exited(proc: subprocess.Popen[bytes]) -> bool:
    """Return ``True`` if ``proc`` has exited, without reaping the zombie when possible.

    Explicitly filters ``si_code`` to ``{CLD_EXITED, CLD_KILLED, CLD_DUMPED}``
    because macOS XNU ``waitid(WEXITED | WNOHANG | WNOWAIT)`` can report
    ``CLD_STOPPED`` when a process group is paused with ``SIGSTOP``.
    """
    if proc.returncode is not None:
        return True
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT") and _EXITED_CLD_CODES:
        try:
            res = os.waitid(
                os.P_PID,
                proc.pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            )
            return (
                res is not None
                and res.si_pid == proc.pid
                and res.si_code in _EXITED_CLD_CODES
            )
        except ChildProcessError:
            return proc.poll() is not None
        except OSError:
            pass
    elif sys.platform == "darwin" and proc.pid > 0:
        lib = _get_darwin_libsystem()
        if lib is not None:
            si = _DarwinSigInfo()
            rc = lib.waitid(
                _DARWIN_P_PID,
                proc.pid,
                ctypes.byref(si),
                _DARWIN_WEXITED | _DARWIN_WNOHANG | _DARWIN_WNOWAIT,
            )
            if rc == 0:
                return si.si_pid == proc.pid and si.si_code in _DARWIN_EXITED_CLD_CODES
    return proc.poll() is not None


class RunningProcessHandle:
    """Thread-safe controller for an active process-group job."""

    def __init__(
        self,
        *,
        spec: ExecutionSpec,
        plan: PlacementPlan,
        proc: subprocess.Popen[bytes],
        placement_backend: PlacementBackend,
        lock_guard: LegacyFlockGuard | None,
        log_writer: CappedLogWriter,
        caffeinate_proc: subprocess.Popen[bytes] | None,
        started_at: float,
        started_mono: float,
        effective_mem_limit_gb: float | None,
    ) -> None:
        self._spec = spec
        self._plan = plan
        self._proc = proc
        self._pid = int(proc.pid)
        self._pgid = int(proc.pid)  # start_new_session=True guarantees pgid == pid
        self._placement = placement_backend
        self._lock_guard = lock_guard
        self._log_writer = log_writer
        self._caffeinate_proc = caffeinate_proc
        self._started_at = started_at
        self._started_mono = started_mono
        self._effective_mem_limit_gb = effective_mem_limit_gb

        self._state_lock = threading.Lock()
        self._policy_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._done_event = threading.Event()
        self._cancel_reason: str | None = None
        self._terminating = False
        self._done = False
        self._paused = False
        self._demoted = False
        self._demoted_count = 0
        self._paused_count = 0
        self._receipt: ExecutionReceipt | None = None

        self._monitor_thread = threading.Thread(
            target=self._monitor_and_teardown,
            name=f"fw-exec-{spec.job_id}",
            daemon=True,
        )
        self._monitor_thread.start()

    @property
    def job_id(self) -> str:
        return self._spec.job_id

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def pgid(self) -> int:
        return self._pgid

    @property
    def plan(self) -> PlacementPlan:
        return self._plan

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return not self._done

    @property
    def is_paused(self) -> bool:
        with self._state_lock:
            return self._paused

    @property
    def is_demoted(self) -> bool:
        with self._state_lock:
            return self._demoted

    def demote(self) -> list[int]:
        if not self._spec.demotable:
            raise RuntimeError(f"Job {self._spec.job_id!r} is not demotable")
        with self._policy_lock:
            with self._state_lock:
                if self._done or self._terminating:
                    return []
            pids = self._placement.demote_pgid(self._pgid)
            with self._state_lock:
                if pids and not self._done and not self._terminating:
                    self._demoted = True
                    self._demoted_count += 1
            return pids

    def promote(self) -> list[int]:
        with self._policy_lock:
            with self._state_lock:
                if self._done or self._terminating:
                    return []
            pids = self._placement.promote_pgid(self._pgid)
            with self._state_lock:
                if not self._done and (pids or self._demoted):
                    self._demoted = False
            return pids

    def pause(self) -> bool:
        if not self._spec.pausable:
            raise RuntimeError(
                f"Job {self._spec.job_id!r} is not pausable (SIGSTOP is only allowed for pausable=True CPU jobs)"
            )
        with self._state_lock:
            if self._done or self._terminating:
                return False
            sent = self._placement.pause_pgid(self._pgid)
            if sent:
                self._paused = True
                self._paused_count += 1
            return sent

    def resume(self) -> bool:
        with self._state_lock:
            if self._done or self._terminating:
                return False
            sent = self._placement.resume_pgid(self._pgid)
            self._paused = False
            return sent

    def cancel(self, reason: str = "cancelled") -> None:
        with self._state_lock:
            if self._done:
                return
            if self._cancel_reason is None:
                self._cancel_reason = str(reason) if reason else "cancelled"
        self._cancel_event.set()

    def wait(self, timeout: float | None = None) -> ExecutionReceipt:
        finished = self._done_event.wait(timeout=timeout)
        if not finished:
            raise TimeoutError(f"Timed out waiting for job {self._spec.job_id!r}")
        assert self._receipt is not None
        return self._receipt

    def _terminate_pgid_completely(self, grace_sec: float) -> None:
        """Send SIGCONT+SIGTERM -> grace -> SIGKILL until leader reaped and PGID is empty."""
        _safe_killpg(self._pgid, signal.SIGCONT)
        _safe_killpg(self._pgid, signal.SIGTERM)

        grace_deadline = time.monotonic() + max(0.0, grace_sec)
        while True:
            leader_done = self._proc.poll() is not None
            remaining_pids = list_pgid_pids(self._pgid)
            if leader_done and not remaining_pids:
                return
            if time.monotonic() >= grace_deadline:
                break
            time.sleep(_TEARDOWN_POLL_SEC)

        _force_kill_and_reap_pgid(self._proc, self._pgid, wait_sec=_SIGKILL_WAIT_SEC)

    def _stop_caffeinate(self) -> None:
        caff = self._caffeinate_proc
        if caff is None:
            return
        try:
            if caff.poll() is None:
                caff.terminate()
                try:
                    caff.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    caff.kill()
                    try:
                        caff.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass

    def _monitor_and_teardown(self) -> None:
        mem_limit_mib = (
            self._effective_mem_limit_gb * 1024.0
            if self._effective_mem_limit_gb is not None
            else None
        )
        timeout_deadline = (
            self._started_mono + self._spec.timeout_sec
            if self._spec.timeout_sec is not None
            else None
        )
        next_watchdog_mono = self._started_mono + min(0.05, self._spec.watchdog_interval_sec)

        peak_mib = 0.0
        end_mib = 0.0
        termination_trigger: str | None = None
        failure_reason: str | None = None
        exit_code: int | None = None

        try:
            # 1. Monitor loop: child exit, cancellation, wall timeout, and PGID memory watchdog.
            while True:
                if _peek_child_exited(self._proc):
                    # Capture pre-reap lifetime max footprint on Darwin zombie before poll() reaps it.
                    z_max = read_pid_lifetime_max_footprint_mib(self._pid)
                    if z_max is not None and z_max > peak_mib:
                        peak_mib = z_max
                    fp_mib = read_pgid_footprint_mib(self._pgid)
                    end_mib = fp_mib
                    if fp_mib > peak_mib:
                        peak_mib = fp_mib
                    with self._state_lock:
                        self._terminating = True
                    polled = self._proc.poll()
                    if polled is not None:
                        exit_code = polled
                        break
                    with self._state_lock:
                        self._terminating = False

                if self._cancel_event.is_set():
                    with self._state_lock:
                        self._terminating = True
                        failure_reason = self._cancel_reason or "cancelled"
                    termination_trigger = "cancelled"
                    break

                now_mono = time.monotonic()
                if timeout_deadline is not None and now_mono >= timeout_deadline:
                    with self._state_lock:
                        self._terminating = True
                    termination_trigger = "timed_out"
                    failure_reason = "timed_out"
                    break

                if now_mono >= next_watchdog_mono:
                    fp_mib = read_pgid_footprint_mib(self._pgid)
                    end_mib = fp_mib
                    if fp_mib > peak_mib:
                        peak_mib = fp_mib
                    next_watchdog_mono = now_mono + self._spec.watchdog_interval_sec
                    if mem_limit_mib is not None and fp_mib > mem_limit_mib:
                        with self._state_lock:
                            self._terminating = True
                        termination_trigger = "mem_limit_exceeded"
                        failure_reason = "mem_limit_exceeded"
                        break

                sleep_s = min(_POLL_SLICE_SEC, max(0.005, next_watchdog_mono - time.monotonic()))
                if timeout_deadline is not None:
                    sleep_s = min(sleep_s, max(0.0, timeout_deadline - time.monotonic()))
                self._cancel_event.wait(timeout=sleep_s)

            # Lock out concurrent pause/resume/demote/promote before teardown or lock release.
            with self._state_lock:
                self._terminating = True

            # 2. Teardown: kill full PGID before stopping caffeinate, flushing logs, or releasing locks.
            if termination_trigger is not None:
                fp_before_kill = read_pgid_footprint_mib(self._pgid)
                if fp_before_kill > peak_mib:
                    peak_mib = fp_before_kill
                if fp_before_kill > 0.0:
                    end_mib = fp_before_kill
                self._terminate_pgid_completely(self._spec.kill_grace_sec)
                exit_code = self._proc.poll()
            else:
                # Leader exited on its own. Detect direct-child OS jetsam kill (-m -P kill) if applicable.
                if (
                    exit_code == -signal.SIGKILL
                    and mem_limit_mib is not None
                    and peak_mib >= mem_limit_mib * 0.95
                ):
                    termination_trigger = "mem_limit_exceeded"
                    failure_reason = "mem_limit_exceeded"

                # Guarantee zero orphan grandchildren survive leader exit before lock release (K1).
                if list_pgid_pids(self._pgid):
                    orphan_grace = (
                        self._spec.kill_grace_sec
                        if termination_trigger == "mem_limit_exceeded"
                        else min(self._spec.kill_grace_sec, 2.0)
                    )
                    self._terminate_pgid_completely(orphan_grace)
                    if exit_code is None:
                        exit_code = self._proc.poll()
        except Exception as exc:
            if failure_reason is None:
                failure_reason = f"monitor_error: {type(exc).__name__}: {exc}"
        finally:
            # 3. Guarantee PGID is completely dead/reaped even on unexpected exception,
            # then stop caffeinate, flush log reader, release placement & legacy lock LAST.
            with self._state_lock:
                self._terminating = True
            if self._proc.poll() is None or list_pgid_pids(self._pgid):
                try:
                    self._terminate_pgid_completely(0.0)
                except Exception:
                    pass
                if exit_code is None:
                    exit_code = self._proc.poll()
            self._stop_caffeinate()
            self._log_writer.join(timeout=5.0)
            try:
                self._placement.release_plan(self._plan)
            except Exception:
                pass
            if self._lock_guard is not None:
                self._lock_guard.release()

            finished_at = time.time()
            duration_s = max(0.0, time.monotonic() - self._started_mono)

            if termination_trigger == "cancelled":
                state = "cancelled"
                final_reason = failure_reason or "cancelled"
            elif termination_trigger == "timed_out":
                state = "timed_out"
                final_reason = "timed_out"
            elif termination_trigger == "mem_limit_exceeded":
                state = "mem_limit_exceeded"
                final_reason = "mem_limit_exceeded"
            elif exit_code == 0 and failure_reason is None:
                state = "succeeded"
                final_reason = None
            else:
                state = "failed"
                if failure_reason is not None:
                    final_reason = failure_reason
                elif exit_code is not None and exit_code < 0:
                    final_reason = f"signal_{-exit_code}"
                elif exit_code is not None:
                    final_reason = f"exit_code_{exit_code}"
                else:
                    final_reason = "unknown_failure"

            with self._state_lock:
                self._paused = False
                self._demoted = False
                demoted_count = self._demoted_count
                paused_count = self._paused_count
                self._receipt = ExecutionReceipt(
                    schema_version=RECEIPT_SCHEMA_VERSION,
                    job_id=self._spec.job_id,
                    state=state,
                    exit_code=exit_code,
                    failure_reason=final_reason,
                    started_at=self._started_at,
                    finished_at=finished_at,
                    duration_s=duration_s,
                    peak_pgrp_footprint_mib=round(peak_mib, 3),
                    end_pgrp_footprint_mib=round(end_mib, 3),
                    placement_tier=self._plan.effective_tier,
                    placement_warnings=list(self._plan.warnings),
                    legacy_lock_path=(
                        self._lock_guard.lock_path
                        if self._lock_guard is not None
                        else (
                            canonical_lock_path(self._spec.legacy_lock_path)
                            if self._spec.legacy_lock_path
                            else None
                        )
                    ),
                    log_bytes_written=self._log_writer.bytes_written,
                    log_truncated=self._log_writer.truncated,
                    demoted_count=demoted_count,
                    paused_count=paused_count,
                )
                self._done = True
            self._done_event.set()


class JobExecutor:
    """Process-group job executor coordinating placement, legacy locks, and lifecycle."""

    def __init__(self, placement_backend: PlacementBackend | None = None) -> None:
        self._placement: PlacementBackend = (
            placement_backend if placement_backend is not None else create_placement_backend()
        )

    @property
    def placement_backend(self) -> PlacementBackend:
        return self._placement

    def launch(self, spec: ExecutionSpec) -> RunningProcessHandle:
        """Acquire optional legacy flock, plan placement, and start the job subprocess."""
        if not spec.log_path:
            raise ValueError("ExecutionSpec.log_path must be a non-empty file path")

        effective_mem_limit_gb = spec.effective_mem_limit_gb()
        placement_req = spec.placement
        if effective_mem_limit_gb is not None and placement_req.mem_limit_gb != effective_mem_limit_gb:
            placement_req = replace(placement_req, mem_limit_gb=effective_mem_limit_gb)

        # 1. Acquire legacy flock FIRST (non-blocking). Raises LegacyLockBusyError immediately if busy.
        lock_guard: LegacyFlockGuard | None = None
        if spec.legacy_lock_path:
            lock_guard = LegacyFlockGuard(spec.legacy_lock_path)
            lock_guard.acquire_nonblocking(retry_sec=spec.legacy_lock_retry_sec)

        plan: PlacementPlan | None = None
        proc: subprocess.Popen[bytes] | None = None
        log_file: BinaryIO | None = None
        log_writer: CappedLogWriter | None = None
        log_started = False
        caffeinate_proc: subprocess.Popen[bytes] | None = None
        try:
            # 2. Plan OS placement (core tier / Linux disjoint core set / thread env vars).
            plan = self._placement.plan(placement_req)

            child_env: dict[str, str] = dict(os.environ) if spec.inherit_env else {}
            child_env.update(plan.env_overrides)
            if lock_guard is not None:
                lock_env = lock_guard.child_env_vars()
                # Clear ambient M4_GPU_LOCK_HELD when holding a non-M4 lock so child
                # processes never falsely assume the M4 default lock is held.
                if M4_LOCK_HELD_ENV not in lock_env:
                    child_env.pop(M4_LOCK_HELD_ENV, None)
                child_env.update(spec.env)
                child_env.update(lock_env)
            else:
                child_env.update(spec.env)

            full_cmd = [*plan.argv_prefix, *spec.cmd]
            preexec_fn = _make_preexec_fn(plan)

            # Open/validate log file BEFORE spawning so bad log_path never spawns an orphan child.
            log_file_path = Path(spec.log_path)
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(log_file_path, "wb")
            log_writer = CappedLogWriter(
                log_file_path,
                max_log_bytes=spec.max_log_bytes,
                file_obj=log_file,
            )

            started_at = time.time()
            started_mono = time.monotonic()
            proc = subprocess.Popen(
                full_cmd,
                cwd=spec.cwd,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=preexec_fn,
                close_fds=True,
            )
            log_writer.start(proc.stdout)
            log_started = True

            if plan.prevent_sleep and sys.platform == "darwin":
                caff_bin = shutil.which("caffeinate")
                if caff_bin:
                    try:
                        caffeinate_proc = subprocess.Popen(
                            [caff_bin, "-i", "-w", str(proc.pid)],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            close_fds=True,
                        )
                    except OSError:
                        caffeinate_proc = None

            return RunningProcessHandle(
                spec=spec,
                plan=plan,
                proc=proc,
                placement_backend=self._placement,
                lock_guard=lock_guard,
                log_writer=log_writer,
                caffeinate_proc=caffeinate_proc,
                started_at=started_at,
                started_mono=started_mono,
                effective_mem_limit_gb=effective_mem_limit_gb,
            )
        except BaseException:
            if proc is not None:
                try:
                    _force_kill_and_reap_pgid(proc, int(proc.pid), wait_sec=_SIGKILL_WAIT_SEC)
                except Exception:
                    pass
            if caffeinate_proc is not None:
                try:
                    caffeinate_proc.kill()
                    caffeinate_proc.wait(timeout=1.0)
                except Exception:
                    pass
            if log_started and log_writer is not None:
                try:
                    log_writer.join(timeout=5.0)
                except Exception:
                    pass
            else:
                if proc is not None and proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if log_writer is not None:
                    try:
                        log_writer.close()
                    except Exception:
                        pass
                elif log_file is not None:
                    try:
                        log_file.close()
                    except Exception:
                        pass
            if plan is not None:
                try:
                    self._placement.release_plan(plan)
                except Exception:
                    pass
            if lock_guard is not None:
                try:
                    lock_guard.release()
                except Exception:
                    pass
            raise

    def run(self, spec: ExecutionSpec) -> ExecutionReceipt:
        """Launch ``spec`` and wait synchronously for its finalized ``ExecutionReceipt``."""
        handle = self.launch(spec)
        return handle.wait()


def launch_job(
    spec: ExecutionSpec,
    *,
    placement_backend: PlacementBackend | None = None,
) -> RunningProcessHandle:
    """Convenience wrapper launching a job via a ``JobExecutor``."""
    return JobExecutor(placement_backend=placement_backend).launch(spec)


def execute_job(
    spec: ExecutionSpec,
    *,
    placement_backend: PlacementBackend | None = None,
) -> ExecutionReceipt:
    """Convenience wrapper running a job synchronously and returning its ``ExecutionReceipt``."""
    return JobExecutor(placement_backend=placement_backend).run(spec)


__all__ = [
    "CappedLogWriter",
    "DEFAULT_MAX_LOG_BYTES",
    "DEFAULT_WATCHDOG_INTERVAL_SEC",
    "ExecutionReceipt",
    "ExecutionSpec",
    "JobExecutor",
    "RECEIPT_SCHEMA_VERSION",
    "RunningProcessHandle",
    "VALID_RECEIPT_STATES",
    "execute_job",
    "launch_job",
    "read_pgid_footprint_mib",
]
