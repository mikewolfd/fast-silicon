"""Non-blocking bidirectional legacy ``fcntl.flock`` GPU-lock interop.

Provides zero-dependency compatibility with existing scripts and tests that
serialize directly on ``/tmp/m4_gpu_validation.lock`` or
``/tmp/m5_gpu_validation.lock`` via raw ``fcntl.flock(LOCK_EX)``.

Key guarantees:
- Canonicalizes lock paths with ``os.path.realpath`` so macOS ``/tmp`` vs
  ``/private/tmp`` symlinks always resolve identically.
- Non-blocking acquisition (``LOCK_EX | LOCK_NB`` with brief bounded retry)
  raises ``LegacyLockBusyError`` immediately when an external script holds the
  lock, letting a pull worker release the lease cleanly without stalling.
- Exports all three lock-inheritance environment variables to child processes:
  ``FAST_SILICON_GPU_LOCK_HELD_PATH``, ``FAST_SILICON_GPU_LOCK_HELD="1"`` (fixing
  latent M5 self-deadlock), and ``M4_GPU_LOCK_HELD="1"`` strictly scoped to the
  canonical M4 default lock path.
- Opens the lock descriptor with ``O_CLOEXEC`` so child processes never inherit
  the open file description; ownership remains strictly with the parent guard.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

from .models import sanitize_log_line

DEFAULT_M4_LOCK_PATH = "/tmp/m4_gpu_validation.lock"
DEFAULT_M5_LOCK_PATH = "/tmp/m5_gpu_validation.lock"
DEFAULT_LEGACY_QUEUE_ROOT = "/tmp/fast_lab_gpu_queue"
GPU_LOCK_HELD_PATH_ENV = "FAST_SILICON_GPU_LOCK_HELD_PATH"
M4_LOCK_HELD_ENV = "M4_GPU_LOCK_HELD"
GENERIC_GPU_LOCK_HELD_ENV = "FAST_SILICON_GPU_LOCK_HELD"
_SAFE_TICKET_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


class LegacyLockBusyError(RuntimeError):
    """Raised when a legacy ``fcntl.flock`` file is already held by another owner."""

    def __init__(self, message: str, *, lock_path: str) -> None:
        super().__init__(message)
        self.lock_path = lock_path


def canonical_lock_path(lock_path: str | Path) -> str:
    """Resolve symlinks and relative segments (handling macOS ``/tmp`` -> ``/private/tmp``)."""
    return os.path.realpath(os.path.abspath(os.fspath(lock_path)))


class LegacyFlockGuard:
    """Thread-safe, idempotent non-blocking guard around a legacy ``flock`` file."""

    def __init__(self, lock_path: str | Path) -> None:
        self._raw_path = os.fspath(lock_path)
        self._canonical_path = canonical_lock_path(lock_path)
        self._fd: int | None = None
        self._lock = threading.Lock()

    @property
    def lock_path(self) -> str:
        """Canonicalized lock file path (``os.path.realpath``)."""
        return self._canonical_path

    @property
    def raw_lock_path(self) -> str:
        return self._raw_path

    @property
    def held(self) -> bool:
        with self._lock:
            return self._fd is not None

    def acquire_nonblocking(
        self,
        retry_sec: float = 0.2,
        poll_sec: float = 0.02,
    ) -> LegacyFlockGuard:
        """Acquire ``LOCK_EX | LOCK_NB`` with brief bounded retry, or raise ``LegacyLockBusyError``."""
        with self._lock:
            if self._fd is not None:
                return self

            parent = Path(self._canonical_path).parent
            parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(self._canonical_path, flags, 0o666)
            deadline = time.monotonic() + max(0.0, float(retry_sec))
            sleep_step = max(0.001, float(poll_sec))

            try:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self._fd = fd
                        return self
                    except OSError as exc:
                        if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise LegacyLockBusyError(
                                f"Legacy flock is currently held by another process: {self._canonical_path}",
                                lock_path=self._canonical_path,
                            ) from exc
                        time.sleep(min(sleep_step, remaining))
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise

    def child_env_vars(self) -> dict[str, str]:
        """Return child environment variables preventing parent-child flock self-deadlock."""
        env: dict[str, str] = {
            GPU_LOCK_HELD_PATH_ENV: self._canonical_path,
            GENERIC_GPU_LOCK_HELD_ENV: "1",
        }
        if self._canonical_path == canonical_lock_path(DEFAULT_M4_LOCK_PATH):
            env[M4_LOCK_HELD_ENV] = "1"
        return env

    def release(self) -> None:
        """Idempotently unlock and close the lock file descriptor."""
        with self._lock:
            fd = self._fd
            if fd is None:
                return
            self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> LegacyFlockGuard:
        return self.acquire_nonblocking()

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def is_lock_busy(lock_path: str | Path) -> bool:
    """Non-blocking probe returning ``True`` iff another open fd holds ``LOCK_EX`` on ``lock_path``.

    Does not create the lock file if it does not already exist.
    """
    canonical = canonical_lock_path(lock_path)
    if not os.path.exists(canonical):
        return False

    cloexec = getattr(os, "O_CLOEXEC", 0)
    fd: int | None = None
    try:
        try:
            fd = os.open(canonical, os.O_RDONLY | cloexec)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return False
            fd = os.open(canonical, os.O_RDWR | cloexec)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                return True
            if exc.errno in (errno.EBADF, errno.EINVAL):
                old_fd = fd
                fd = None
                os.close(old_fd)
                fd = os.open(canonical, os.O_RDWR | cloexec)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc2:
                    if exc2.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                        return True
                    raise
            else:
                raise
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return False
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            return False
        raise
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _parse_lsof_flock_output(stdout: str, *, self_pid: int) -> str | None:
    """Parse ``lsof -n -P -F pc`` output into a concise sanitized external holder summary."""
    if not stdout:
        return None

    holders: list[tuple[int, str]] = []
    seen_pids: set[int] = set()
    cur_pid: int | None = None
    cur_cmd = ""

    def _flush() -> None:
        nonlocal cur_pid, cur_cmd
        if cur_pid is None or cur_pid <= 0 or cur_pid == self_pid or cur_pid in seen_pids:
            cur_pid = None
            cur_cmd = ""
            return
        seen_pids.add(cur_pid)
        raw_cmd = cur_cmd.replace("\\x20", " ").strip()
        if "/" in raw_cmd:
            raw_cmd = os.path.basename(raw_cmd)
        clean_cmd = sanitize_log_line(raw_cmd, max_len=80) or "unknown"
        holders.append((cur_pid, clean_cmd))
        cur_pid = None
        cur_cmd = ""

    for raw_line in stdout.splitlines():
        if not raw_line:
            continue
        tag = raw_line[0]
        val = raw_line[1:]
        if tag == "p":
            _flush()
            try:
                cur_pid = int(val.strip())
            except ValueError:
                cur_pid = None
        elif tag == "c" and cur_pid is not None:
            cur_cmd = val
    _flush()

    if not holders:
        return None

    first_pid, first_cmd = holders[0]
    summary = f"pid={first_pid} cmd={first_cmd}"
    if len(holders) > 1:
        summary = f"{summary} (+{len(holders) - 1})"
    cleaned = sanitize_log_line(summary, max_len=120)
    return cleaned or None


def inspect_external_flock_holder(
    lock_path: str | Path,
    *,
    timeout_sec: float = 2.0,
) -> str | None:
    """Best-effort, strictly non-blocking inspection of external holder(s) of ``lock_path``.

    Canonicalizes ``lock_path`` via ``os.path.realpath`` and runs
    ``lsof -n -P -w [-a -u <uid>] -F pc -- <real_path>`` bounded by ``timeout_sec``
    when ``lsof`` is available. Skips ``os.getpid()`` and formats a concise sanitized
    string such as ``"pid=12345 cmd=python3"`` (or ``"pid=12345 cmd=python3 (+2)"``).
    Never raises and never hangs past ``timeout_sec``.
    """
    try:
        if not lock_path:
            return None
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
            return None
        eff_timeout = float(timeout_sec)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            return None
        real_path = canonical_lock_path(lock_path)
        if not os.path.exists(real_path):
            return None
        lsof_bin = shutil.which("lsof")
        if not lsof_bin:
            return None
        cmd = [lsof_bin, "-n", "-P", "-w"]
        if hasattr(os, "getuid"):
            uid = os.getuid()
            if uid != 0:
                cmd.extend(["-a", "-u", str(uid)])
        cmd.extend(["-F", "pc", "--", real_path])
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=eff_timeout,
        )
        if not res.stdout:
            return None
        return _parse_lsof_flock_output(res.stdout, self_pid=os.getpid())
    except Exception:
        return None


def legacy_queue_dir_for_lock(
    lock_path: str | Path,
    queue_root: str | Path = DEFAULT_LEGACY_QUEUE_ROOT,
) -> Path:
    """Return the legacy ``fast_shared.gpu_queue`` ticket directory paired with ``lock_path``.

    Matches ``fast_shared.gpu_queue.queue_dir_for_lock`` without importing ``fast_shared``.
    """
    resolved = canonical_lock_path(lock_path)
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
    stem = Path(resolved).name.replace(".", "_")
    return Path(queue_root) / f"{stem}_{digest}"


def has_legacy_queue_tickets(
    lock_path: str | Path,
    *,
    queue_root: str | Path = DEFAULT_LEGACY_QUEUE_ROOT,
    ignore_ticket_id: str | None = None,
) -> bool:
    """Return True iff the legacy ticket directory exists and holds any other ``.json`` ticket."""
    try:
        qdir = legacy_queue_dir_for_lock(lock_path, queue_root=queue_root)
        if not qdir.is_dir():
            return False
        ignore_name = f"{ignore_ticket_id}.json" if ignore_ticket_id else None
        for entry in os.scandir(qdir):
            if not entry.name.endswith(".json"):
                continue
            if ignore_name and entry.name == ignore_name:
                continue
            return True
        return False
    except OSError:
        return False


class LegacyQueueTicketBridge:
    """Pure-stdlib SJF ticket bridge cooperating with legacy ``fast_shared.gpu_queue`` waiters.

    Writes an atomic JSON ticket in ``legacy_queue_dir_for_lock(lock_path)`` only while that
    directory already exists and external legacy processes hold the flock, letting legacy
    SJF waiters yield to an aged or higher-urgency ``fast-worker`` job at lock release.
    """

    def __init__(
        self,
        *,
        node_id: str = "node",
        queue_root: str | Path = DEFAULT_LEGACY_QUEUE_ROOT,
        pid: int | None = None,
    ) -> None:
        safe_node = _SAFE_TICKET_SLUG_RE.sub("_", str(node_id or "node")).strip("_") or "node"
        self._pid = int(os.getpid() if pid is None else pid)
        self._ticket_id = f"fw_{safe_node[:32]}_{self._pid}"
        self._queue_root = Path(queue_root)
        self._lock = threading.Lock()
        self._active_path: Path | None = None
        self._last_key: tuple[str, float, float, int, str] | None = None

    @property
    def ticket_id(self) -> str:
        return self._ticket_id

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active_path is not None

    @property
    def active_path(self) -> Path | None:
        with self._lock:
            return self._active_path

    def upsert(
        self,
        lock_path: str | Path,
        *,
        est_sec: float,
        enqueued_at: float,
        priority: int = 0,
        label: str = "",
    ) -> Path | None:
        """Write or update our bridge ticket iff the legacy queue dir already exists."""
        qdir = legacy_queue_dir_for_lock(lock_path, queue_root=self._queue_root)
        if not qdir.is_dir():
            self.clear()
            return None

        clean_est = max(1.0, float(est_sec)) if math.isfinite(float(est_sec)) else 60.0
        clean_enq = float(enqueued_at) if math.isfinite(float(enqueued_at)) else time.time()
        clean_prio = int(priority)
        clean_label = sanitize_log_line(str(label or "fast-worker"), max_len=80) or "fast-worker"
        target_path = qdir / f"{self._ticket_id}.json"
        key = (str(target_path), round(clean_est, 3), round(clean_enq, 3), clean_prio, clean_label)

        with self._lock:
            if self._active_path is not None and self._active_path != target_path:
                try:
                    self._active_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._active_path = None
                self._last_key = None

            if self._last_key == key and target_path.exists():
                return target_path

            payload = {
                "ticket_id": self._ticket_id,
                "pid": self._pid,
                "est_sec": clean_est,
                "enqueued_at": clean_enq,
                "priority": clean_prio,
                "label": clean_label,
                "cmd": "fast-worker-bridge",
                "state": "queued",
                "started_at": None,
            }
            tmp_path = qdir / f".{self._ticket_id}.{self._pid}.tmp"
            try:
                tmp_path.write_text(
                    json.dumps(payload, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp_path, target_path)
                self._active_path = target_path
                self._last_key = key
                return target_path
            except OSError:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return None

    def clear(self) -> None:
        """Idempotently remove any active bridge ticket file."""
        with self._lock:
            path = self._active_path
            self._active_path = None
            self._last_key = None
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.clear()
        except Exception:
            pass


__all__ = [
    "DEFAULT_LEGACY_QUEUE_ROOT",
    "DEFAULT_M4_LOCK_PATH",
    "DEFAULT_M5_LOCK_PATH",
    "GENERIC_GPU_LOCK_HELD_ENV",
    "GPU_LOCK_HELD_PATH_ENV",
    "LegacyFlockGuard",
    "LegacyLockBusyError",
    "LegacyQueueTicketBridge",
    "M4_LOCK_HELD_ENV",
    "_parse_lsof_flock_output",
    "canonical_lock_path",
    "has_legacy_queue_tickets",
    "inspect_external_flock_holder",
    "is_lock_busy",
    "legacy_queue_dir_for_lock",
]
