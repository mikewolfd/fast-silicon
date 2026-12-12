"""Shortest-Job-First (SJF) priority GPU lock queue with aging and legacy-flock safety.

Serializes Apple Silicon Metal GPU / ANE jobs across processes while automatically
ordering queued waiters by estimated runtime (`est_sec`) so 2-minute Stage-0 screens
and quick benchmarks never stall behind multi-hour sweeps.

Key guarantees:
- 100% mutually exclusive with legacy scripts calling raw ``fcntl.flock(LOCK_EX)``
  directly on ``/tmp/m4_gpu_validation.lock`` or ``/tmp/m5_gpu_validation.lock``.
- Strict SJF ordering within each priority band using non-clamping hyperbolic
  Aged-SJF (``aged_est = max(1.0, est_sec) / (1.0 + waited / half_life_sec)``)
  plus bounded cross-priority anti-starvation (``max_wait_sec`` promotes starved
  ``priority >= 1`` waiters into the ``priority == 0`` FIFO lane ahead of fresh
  arrivals while preserving urgent ``priority < 0`` preemption).
- CLI ``fast-gpu-queue`` delegates to ``fast-worker`` by default when installed
  (opt out via ``FAST_WORKER_DELEGATE=0|false|no|off``), while failing soft to
  standalone execution when nested inside an already-held GPU lock or when
  ``fast_worker`` is unavailable.
- Automatic reaping of crashed/dead tickets via ``os.kill(pid, 0)`` and per-ticket
  lock probes so stale PIDs can never wedge the queue.
- Zero external dependencies (pure Python stdlib, zero MLX/torch/transformers import).

CLI usage:
    fast-gpu-queue run --est-sec 120 --label "medium-2m" -- .venv/bin/python ...
    fast-gpu-queue status [--lock-path /tmp/m4_gpu_validation.lock]
    fast-gpu-queue reap [--lock-path /tmp/m4_gpu_validation.lock]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence

DEFAULT_M4_LOCK_PATH = "/tmp/m4_gpu_validation.lock"
DEFAULT_M5_LOCK_PATH = "/tmp/m5_gpu_validation.lock"
_M5_BRAND_RE = re.compile(r"\bm5\b", re.IGNORECASE)


def _probe_host_cpu_brand_stdlib() -> str:
    """Pure-stdlib macOS chip brand probe (zero MLX or third-party imports)."""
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


def _resolve_host_default_lock_path() -> str:
    """Resolve chip-aware default GPU lock path for the current host (M5 vs M4/fallback)."""
    if _M5_BRAND_RE.search(_probe_host_cpu_brand_stdlib()):
        return DEFAULT_M5_LOCK_PATH
    return DEFAULT_M4_LOCK_PATH


_INITIAL_DEFAULT_LOCK_PATH = _resolve_host_default_lock_path()
DEFAULT_LOCK_PATH = _INITIAL_DEFAULT_LOCK_PATH
DEFAULT_QUEUE_ROOT = "/tmp/fast_lab_gpu_queue"
DEFAULT_AGING_RATE = 0.5
DEFAULT_HALF_LIFE_SEC = 600.0
DEFAULT_MAX_WAIT_SEC = 1800.0
DEFAULT_POLL_SEC = 0.25
GPU_LOCK_HELD_PATH_ENV = "FAST_SILICON_GPU_LOCK_HELD_PATH"
GPU_LOCK_HELD_ENV = "FAST_SILICON_GPU_LOCK_HELD"
FAST_WORKER_DELEGATE_ENV = "FAST_WORKER_DELEGATE"
_DELEGATE_OPT_OUT_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})
_DELEGATE_FORCE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_M4_LOCK_HELD_ENV = "M4_GPU_LOCK_HELD"
_SIGNAL_WAIT_TIMEOUT_SEC = 15.0
_SIGNAL_KILL_TIMEOUT_SEC = 5.0


def _is_lock_inherited(
    lock_path: str | Path,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when an ancestor process already holds ``lock_path``."""
    source = os.environ if env is None else env
    resolved = os.path.realpath(str(lock_path))
    held_path = source.get(GPU_LOCK_HELD_PATH_ENV, "").strip()
    if held_path and os.path.realpath(held_path) == resolved:
        return True
    if (
        (source.get(_M4_LOCK_HELD_ENV) == "1" or source.get(GPU_LOCK_HELD_ENV) == "1")
        and resolved == os.path.realpath(DEFAULT_LOCK_PATH)
    ):
        return True
    return False


def _resolve_half_life_sec(
    aging_rate: float = DEFAULT_AGING_RATE,
    half_life_sec: float | None = None,
) -> float | None:
    """Resolve effective hyperbolic aging half-life in seconds (``None`` disables decay)."""
    if half_life_sec is not None:
        hl = float(half_life_sec)
        if math.isinf(hl) and hl > 0.0:
            return None
        if not math.isfinite(hl):
            return DEFAULT_HALF_LIFE_SEC
        return max(1.0, hl)
    rate = float(aging_rate)
    if not math.isfinite(rate) or rate <= 0.0:
        return None
    return max(1.0, DEFAULT_HALF_LIFE_SEC * (DEFAULT_AGING_RATE / rate))


def _pid_alive(pid: int) -> bool:
    """Return True if ``pid`` is currently alive on the local host."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno == errno.EPERM


def _lock_slug(lock_path: str | Path) -> str:
    resolved = os.path.realpath(str(lock_path))
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
    stem = Path(resolved).name.replace(".", "_")
    return f"{stem}_{digest}"


def queue_dir_for_lock(
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    queue_root: str | Path = DEFAULT_QUEUE_ROOT,
) -> Path:
    """Return the dedicated ticket directory paired with ``lock_path``."""
    return Path(queue_root) / _lock_slug(lock_path)


@dataclass(frozen=True)
class QueueTicket:
    ticket_id: str
    pid: int
    est_sec: float
    enqueued_at: float
    priority: int
    label: str
    cmd: str
    state: str
    started_at: float | None = None
    path: Path | None = None

    def aged_est(
        self,
        now: float,
        aging_rate: float = DEFAULT_AGING_RATE,
        *,
        half_life_sec: float | None = None,
    ) -> float:
        """Non-clamping hyperbolic Aged-SJF estimate (strictly > 0.0 for all finite waits)."""
        waited = max(0.0, float(now) - float(self.enqueued_at))
        est_floor = max(1.0, float(self.est_sec))
        hl = _resolve_half_life_sec(aging_rate=aging_rate, half_life_sec=half_life_sec)
        if hl is None:
            return est_floor
        return est_floor / (1.0 + waited / hl)

    def is_starvation_promoted(
        self,
        now: float,
        *,
        max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    ) -> bool:
        """Return True once wait time reaches the bounded anti-starvation threshold."""
        if max_wait_sec is None:
            return False
        threshold = float(max_wait_sec)
        if not math.isfinite(threshold) or threshold <= 0.0:
            return False
        waited = max(0.0, float(now) - float(self.enqueued_at))
        return waited >= threshold

    def effective_priority(
        self,
        now: float,
        *,
        max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    ) -> int:
        """Return effective priority band; promotes starved ``priority >= 1`` jobs to ``0``."""
        prio = int(self.priority)
        if prio >= 1 and self.is_starvation_promoted(now, max_wait_sec=max_wait_sec):
            return 0
        return prio

    def effective_score(
        self,
        now: float,
        aging_rate: float = DEFAULT_AGING_RATE,
        *,
        half_life_sec: float | None = None,
        max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    ) -> float:
        """Hyperbolic Aged-SJF scalar score with bounded cross-priority promotion."""
        eff_prio = self.effective_priority(now, max_wait_sec=max_wait_sec)
        aged = self.aged_est(now, aging_rate=aging_rate, half_life_sec=half_life_sec)
        return float(eff_prio) * 1_000_000.0 + aged

    def sort_key(
        self,
        now: float,
        aging_rate: float = DEFAULT_AGING_RATE,
        *,
        half_life_sec: float | None = None,
        max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    ) -> tuple[int, int, float, float, int, str]:
        """Total-order key: effective priority band, promoted FIFO tier, then hyperbolic SJF."""
        eff_prio = self.effective_priority(now, max_wait_sec=max_wait_sec)
        if self.is_starvation_promoted(now, max_wait_sec=max_wait_sec):
            return (eff_prio, 0, float(self.enqueued_at), 0.0, self.pid, self.ticket_id)
        aged = self.aged_est(now, aging_rate=aging_rate, half_life_sec=half_life_sec)
        return (eff_prio, 1, aged, float(self.enqueued_at), self.pid, self.ticket_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "pid": self.pid,
            "est_sec": self.est_sec,
            "enqueued_at": self.enqueued_at,
            "priority": self.priority,
            "label": self.label,
            "cmd": self.cmd,
            "state": self.state,
            "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: Path | None = None) -> "QueueTicket":
        return cls(
            ticket_id=str(data["ticket_id"]),
            pid=int(data["pid"]),
            est_sec=float(data["est_sec"]),
            enqueued_at=float(data["enqueued_at"]),
            priority=int(data.get("priority", 0)),
            label=str(data.get("label", "")),
            cmd=str(data.get("cmd", "")),
            state=str(data.get("state", "queued")),
            started_at=(float(data["started_at"]) if data.get("started_at") is not None else None),
            path=path,
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, sort_keys=True)
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def _is_ticket_live(ticket: QueueTicket) -> bool:
    """Verify both PID liveness and (when present) the ticket's liveness lock."""
    if not _pid_alive(ticket.pid):
        return False
    if ticket.path is None:
        return True
    lck = ticket.path.with_suffix(".lck")
    if not lck.exists():
        # Ticket may be mid-setup or from a simpler writer; fall back to PID liveness.
        return True
    try:
        return is_legacy_lock_busy(lck) or ticket.pid == os.getpid()
    except OSError:
        return False


def acquire_exclusive_fd(fd: int) -> None:
    """Take a nonblocking exclusive lock until the caller closes the descriptor."""
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def is_legacy_lock_busy(path: str | Path) -> bool:
    """Probe an existing lock without creating or changing the file."""
    with open(path, "rb") as lock:
        try:
            acquire_exclusive_fd(lock.fileno())
        except BlockingIOError:
            return True
        return False  # Closing the descriptor releases the probe lock.


def _unlink_ticket_files(ticket_path: Path) -> None:
    for p in (ticket_path, ticket_path.with_suffix(".lck")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass


def reap_stale_tickets(
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    *,
    queue_root: str | Path = DEFAULT_QUEUE_ROOT,
) -> list[str]:
    """Remove tickets belonging to dead processes and return their IDs."""
    qdir = queue_dir_for_lock(lock_path, queue_root)
    if not qdir.exists():
        return []
    reaped: list[str] = []
    for p in sorted(qdir.glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            t = QueueTicket.from_dict(raw, path=p)
        except Exception:
            # Corrupt or half-deleted ticket older than 5s -> clean up
            try:
                if time.time() - p.stat().st_mtime > 5.0:
                    _unlink_ticket_files(p)
                    reaped.append(p.stem)
            except OSError:
                pass
            continue
        if not _is_ticket_live(t):
            _unlink_ticket_files(p)
            reaped.append(t.ticket_id)
    return reaped


def list_tickets(
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    *,
    queue_root: str | Path = DEFAULT_QUEUE_ROOT,
    aging_rate: float = DEFAULT_AGING_RATE,
    half_life_sec: float | None = None,
    max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    reap: bool = True,
    now: float | None = None,
) -> tuple[list[QueueTicket], list[QueueTicket]]:
    """Return ``(running_tickets, queued_tickets_sorted_sjf)``."""
    qdir = queue_dir_for_lock(lock_path, queue_root)
    if not qdir.exists():
        return [], []
    if reap:
        reap_stale_tickets(lock_path, queue_root=queue_root)
    ts = time.time() if now is None else now
    running: list[QueueTicket] = []
    queued: list[QueueTicket] = []
    for p in sorted(qdir.glob("*.json")):
        try:
            t = QueueTicket.from_dict(json.loads(p.read_text(encoding="utf-8")), path=p)
        except Exception:
            continue
        if not _is_ticket_live(t):
            continue
        if t.state == "running":
            running.append(t)
        else:
            queued.append(t)
    queued.sort(
        key=lambda t: t.sort_key(
            ts,
            aging_rate=aging_rate,
            half_life_sec=half_life_sec,
            max_wait_sec=max_wait_sec,
        )
    )
    running.sort(key=lambda t: (t.started_at or t.enqueued_at, t.pid))
    return running, queued


def _detect_lock_pids(lock_path: str | Path) -> list[int]:
    """Best-effort detection of all local PIDs holding open descriptors on ``lock_path``."""
    p = Path(lock_path)
    if not p.exists():
        return []
    try:
        proc = subprocess.run(
            ["lsof", "-t", str(p)],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if proc.returncode != 0:
            return []
        pids: list[int] = []
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s.isdigit():
                pids.append(int(s))
        return sorted(set(pids))
    except Exception:
        return []


def _host_swap_summary() -> str:
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=2.0)
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            pass
    return ""


@contextmanager
def gpu_queue_lock(
    *,
    est_sec: float,
    label: str = "",
    cmd: str = "",
    priority: int = 0,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    queue_root: str | Path = DEFAULT_QUEUE_ROOT,
    aging_rate: float = DEFAULT_AGING_RATE,
    half_life_sec: float | None = None,
    max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    poll_sec: float = DEFAULT_POLL_SEC,
    verbose: bool = False,
) -> Iterator[QueueTicket]:
    """Acquire ``lock_path`` in Shortest-Job-First order with anti-starvation aging.

    Maintains strict mutual exclusion with legacy processes calling raw ``fcntl.flock``
    on ``lock_path``. Only the rank-0 live ticket attempts ``flock(LOCK_EX | LOCK_NB)``.
    """
    est = max(0.0, float(est_sec))
    resolved_lock = os.path.realpath(str(lock_path))
    is_m4_default = resolved_lock == os.path.realpath(DEFAULT_LOCK_PATH)
    if _is_lock_inherited(lock_path):
        now = time.time()
        pid = os.getpid()
        inherited_ticket = QueueTicket(
            ticket_id=f"inherited_{pid}",
            pid=pid,
            est_sec=est,
            enqueued_at=now,
            priority=int(priority),
            label=label or f"pid-{pid}",
            cmd=cmd,
            state="inherited",
            started_at=now,
            path=None,
        )
        if verbose:
            print(
                f"[gpu-queue] inherited {lock_path} label={inherited_ticket.label!r} (already held by ancestor)",
                file=sys.stderr,
                flush=True,
            )
        prev_held_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV)
        prev_held = os.environ.get(GPU_LOCK_HELD_ENV)
        prev_m4_held = os.environ.get(_M4_LOCK_HELD_ENV)
        existing_held_path = prev_held_path.strip() if prev_held_path else ""
        if not existing_held_path:
            os.environ[GPU_LOCK_HELD_PATH_ENV] = resolved_lock
        os.environ[GPU_LOCK_HELD_ENV] = "1"
        if is_m4_default and (
            not existing_held_path or os.path.realpath(existing_held_path) == resolved_lock
        ):
            os.environ[_M4_LOCK_HELD_ENV] = "1"
        try:
            yield inherited_ticket
        finally:
            if prev_held_path is None:
                os.environ.pop(GPU_LOCK_HELD_PATH_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_PATH_ENV] = prev_held_path
            if prev_held is None:
                os.environ.pop(GPU_LOCK_HELD_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_ENV] = prev_held
            if prev_m4_held is None:
                os.environ.pop(_M4_LOCK_HELD_ENV, None)
            else:
                os.environ[_M4_LOCK_HELD_ENV] = prev_m4_held
        return

    qdir = queue_dir_for_lock(lock_path, queue_root)
    qdir.mkdir(parents=True, exist_ok=True)
    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)

    pid = os.getpid()
    enq_at = time.time()
    tid = f"{int(enq_at * 1_000_000)}_{pid}_{os.urandom(3).hex()}"
    ticket_path = qdir / f"{tid}.json"
    ticket_lck_path = ticket_path.with_suffix(".lck")
    coord_path = qdir / ".coord.lock"

    # Hold a dedicated per-ticket lock so liveness survives PID recycling and crashes.
    tlck_fd = os.open(str(ticket_lck_path), os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(tlck_fd, fcntl.LOCK_EX)

    ticket = QueueTicket(
        ticket_id=tid,
        pid=pid,
        est_sec=est,
        enqueued_at=enq_at,
        priority=int(priority),
        label=label or f"pid-{pid}",
        cmd=cmd,
        state="queued",
        started_at=None,
        path=ticket_path,
    )
    _atomic_write_json(ticket_path, ticket.to_dict())

    gpu_fd: int | None = None
    try:
        logged_wait = False
        while True:
            coord_fd = os.open(str(coord_path), os.O_CREAT | os.O_RDWR, 0o666)
            acquired = False
            rank = 0
            n_queued = 0
            try:
                fcntl.flock(coord_fd, fcntl.LOCK_EX)
                now = time.time()
                running, queued = list_tickets(
                    lock_path,
                    queue_root=queue_root,
                    aging_rate=aging_rate,
                    half_life_sec=half_life_sec,
                    max_wait_sec=max_wait_sec,
                    reap=True,
                    now=now,
                )
                n_queued = len(queued)
                for idx, qt in enumerate(queued):
                    if qt.ticket_id == tid:
                        rank = idx
                        break
                if rank == 0 and not running:
                    cand_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
                    try:
                        acquire_exclusive_fd(cand_fd)
                        gpu_fd = cand_fd
                        acquired = True
                        ticket = QueueTicket(
                            ticket_id=tid,
                            pid=pid,
                            est_sec=est,
                            enqueued_at=enq_at,
                            priority=int(priority),
                            label=ticket.label,
                            cmd=cmd,
                            state="running",
                            started_at=time.time(),
                            path=ticket_path,
                        )
                        _atomic_write_json(ticket_path, ticket.to_dict())
                    except BlockingIOError:
                        os.close(cand_fd)
            finally:
                fcntl.flock(coord_fd, fcntl.LOCK_UN)
                os.close(coord_fd)

            if acquired:
                if verbose:
                    waited = time.time() - enq_at
                    print(
                        f"[gpu-queue] acquired {lock_path} label={ticket.label!r} est={est:.0f}s waited={waited:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                break

            if verbose and not logged_wait:
                print(
                    f"[gpu-queue] waiting on {lock_path} label={ticket.label!r} est={est:.0f}s rank={rank + 1}/{max(1, n_queued)}",
                    file=sys.stderr,
                    flush=True,
                )
                logged_wait = True
            time.sleep(max(0.02, float(poll_sec)))

        prev_held_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV)
        prev_held = os.environ.get(GPU_LOCK_HELD_ENV)
        prev_m4_held = os.environ.get(_M4_LOCK_HELD_ENV)
        existing_held_path = prev_held_path.strip() if prev_held_path else ""
        if not (prev_held == "1" and existing_held_path):
            os.environ[GPU_LOCK_HELD_PATH_ENV] = resolved_lock
        os.environ[GPU_LOCK_HELD_ENV] = "1"
        if is_m4_default and (
            not (prev_held == "1" and existing_held_path)
            or os.path.realpath(existing_held_path) == resolved_lock
        ):
            os.environ[_M4_LOCK_HELD_ENV] = "1"
        try:
            yield ticket
        finally:
            if prev_held_path is None:
                os.environ.pop(GPU_LOCK_HELD_PATH_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_PATH_ENV] = prev_held_path
            if prev_held is None:
                os.environ.pop(GPU_LOCK_HELD_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_ENV] = prev_held
            if prev_m4_held is None:
                os.environ.pop(_M4_LOCK_HELD_ENV, None)
            else:
                os.environ[_M4_LOCK_HELD_ENV] = prev_m4_held
    finally:
        # Remove our ticket BEFORE releasing gpu_fd so the next shortest waiter
        # immediately sees running==[] when waking up.
        _unlink_ticket_files(ticket_path)
        try:
            fcntl.flock(tlck_fd, fcntl.LOCK_UN)
        finally:
            os.close(tlck_fd)
        if gpu_fd is not None:
            try:
                fcntl.flock(gpu_fd, fcntl.LOCK_UN)
            finally:
                os.close(gpu_fd)


def format_status(
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    *,
    queue_root: str | Path = DEFAULT_QUEUE_ROOT,
    aging_rate: float = DEFAULT_AGING_RATE,
    half_life_sec: float | None = None,
    max_wait_sec: float | None = DEFAULT_MAX_WAIT_SEC,
    as_json: bool = False,
) -> str:
    """Format live queue state, SJF order, and approximate ETA predictions."""
    now = time.time()
    resolved_half_life = _resolve_half_life_sec(
        aging_rate=aging_rate,
        half_life_sec=half_life_sec,
    )
    running, queued = list_tickets(
        lock_path,
        queue_root=queue_root,
        aging_rate=aging_rate,
        half_life_sec=half_life_sec,
        max_wait_sec=max_wait_sec,
        reap=True,
        now=now,
    )
    known_pids = {t.pid for t in running} | {t.pid for t in queued}
    legacy_pids = [p for p in _detect_lock_pids(lock_path) if p not in known_pids]
    swap = _host_swap_summary()

    # Estimate cumulative ETA through the ticketed queue
    cum_eta = 0.0
    running_rows: list[dict[str, Any]] = []
    for t in running:
        elapsed = max(0.0, now - (t.started_at or t.enqueued_at))
        rem = max(0.0, t.est_sec - elapsed)
        cum_eta += rem
        running_rows.append(
            {
                "pid": t.pid,
                "label": t.label,
                "est_sec": round(t.est_sec, 1),
                "elapsed_sec": round(elapsed, 1),
                "eta_rem_sec": round(rem, 1),
                "cmd": t.cmd,
            }
        )

    queued_rows: list[dict[str, Any]] = []
    for idx, t in enumerate(queued, start=1):
        waited = max(0.0, now - t.enqueued_at)
        eff = t.effective_score(
            now,
            aging_rate=aging_rate,
            half_life_sec=half_life_sec,
            max_wait_sec=max_wait_sec,
        )
        eff_prio = t.effective_priority(now, max_wait_sec=max_wait_sec)
        promoted = t.is_starvation_promoted(now, max_wait_sec=max_wait_sec)
        start_eta = cum_eta
        done_eta = cum_eta + t.est_sec
        cum_eta = done_eta
        queued_rows.append(
            {
                "rank": idx,
                "pid": t.pid,
                "label": t.label,
                "est_sec": round(t.est_sec, 1),
                "waited_sec": round(waited, 1),
                "sjf_score": round(eff, 1),
                "priority": t.priority,
                "effective_priority": eff_prio,
                "starvation_promoted": promoted,
                "est_start_in_sec": round(start_eta, 1),
                "est_done_in_sec": round(done_eta, 1),
                "cmd": t.cmd,
            }
        )

    payload = {
        "lock_path": str(lock_path),
        "queue_dir": str(queue_dir_for_lock(lock_path, queue_root)),
        "aging_rate": aging_rate,
        "half_life_sec": resolved_half_life,
        "max_wait_sec": max_wait_sec,
        "swap": swap,
        "running": running_rows,
        "queued_sjf": queued_rows,
        "legacy_unticketed_pids": legacy_pids,
        "total_ticketed_eta_sec": round(cum_eta, 1),
    }
    if as_json:
        return json.dumps(payload, indent=2)

    lines = [f"GPU Queue ({lock_path}) | active={len(running_rows)} queued_sjf={len(queued_rows)} legacy_flock={len(legacy_pids)}"]
    if swap:
        lines.append(f"  Swap: {swap}")
    if running_rows:
        for r in running_rows:
            lines.append(
                f"  [ACTIVE] pid={r['pid']} label={r['label']} elapsed={r['elapsed_sec']:.0f}s "
                f"est={r['est_sec']:.0f}s rem~={r['eta_rem_sec']:.0f}s"
            )
    if queued_rows:
        lines.append("  SJF Queue Order:")
        for q in queued_rows:
            lines.append(
                f"    #{q['rank']} pid={q['pid']} label={q['label']} est={q['est_sec']:.0f}s "
                f"waited={q['waited_sec']:.0f}s score={q['sjf_score']:.1f} "
                f"start~+{q['est_start_in_sec']:.0f}s done~+{q['est_done_in_sec']:.0f}s"
            )
    if legacy_pids:
        lines.append(f"  Legacy raw-flock PIDs (not SJF-sorted): {legacy_pids}")
    return "\n".join(lines)


class _TerminationSignal(BaseException):
    """Internal control-flow exception raised by signal handlers so ``Popen.wait`` releases ``_waitpid_lock``."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = int(signum)


def _run_subcommand(args: argparse.Namespace) -> int:
    cmd: list[str] = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: missing command after '--'", file=sys.stderr)
        return 2
    cmd_str = shlex.join(cmd)
    label = args.label or Path(cmd[0]).name

    def _on_sig(signum: int, _frame: Any) -> None:
        raise _TerminationSignal(signum)

    prev_int = signal.signal(signal.SIGINT, _on_sig)
    prev_term = signal.signal(signal.SIGTERM, _on_sig)
    resolved_lock = os.path.realpath(str(args.lock_path))
    is_m4_default = resolved_lock == os.path.realpath(DEFAULT_LOCK_PATH)
    raw_max_wait = getattr(args, "max_wait_sec", None)
    effective_max_wait = DEFAULT_MAX_WAIT_SEC if raw_max_wait is None else raw_max_wait
    try:
        with gpu_queue_lock(
            est_sec=args.est_sec,
            label=label,
            cmd=cmd_str,
            priority=args.priority,
            lock_path=args.lock_path,
            queue_root=args.queue_root,
            aging_rate=args.aging_rate,
            half_life_sec=getattr(args, "half_life_sec", None),
            max_wait_sec=effective_max_wait,
            poll_sec=args.poll_sec,
            verbose=not args.quiet,
        ):
            child: subprocess.Popen[bytes] | None = None
            try:
                child_env = dict(os.environ)
                child_env[GPU_LOCK_HELD_ENV] = "1"
                existing_held_path = child_env.get(GPU_LOCK_HELD_PATH_ENV, "").strip()
                if not existing_held_path:
                    child_env[GPU_LOCK_HELD_PATH_ENV] = resolved_lock
                if is_m4_default and (
                    not existing_held_path
                    or os.path.realpath(existing_held_path) == resolved_lock
                ):
                    child_env[_M4_LOCK_HELD_ENV] = "1"
                child = subprocess.Popen(cmd, env=child_env)
                return int(child.wait())
            except _TerminationSignal as sig:
                if child is not None and child.poll() is None:
                    try:
                        child.send_signal(sig.signum)
                    except OSError:
                        pass
                    try:
                        child.wait(timeout=_SIGNAL_WAIT_TIMEOUT_SEC)
                    except (subprocess.TimeoutExpired, _TerminationSignal):
                        try:
                            child.kill()
                        except OSError:
                            pass
                        signal.signal(signal.SIGINT, signal.SIG_IGN)
                        signal.signal(signal.SIGTERM, signal.SIG_IGN)
                        try:
                            child.wait(timeout=_SIGNAL_KILL_TIMEOUT_SEC)
                        except (subprocess.TimeoutExpired, OSError):
                            pass
                    except OSError:
                        pass
                raise SystemExit(128 + sig.signum)
    except _TerminationSignal as sig:
        raise SystemExit(128 + sig.signum)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


def _delegate_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True unless ``FAST_WORKER_DELEGATE`` is explicitly opted out."""
    source = os.environ if env is None else env
    raw = source.get(FAST_WORKER_DELEGATE_ENV)
    if raw is None:
        return True
    val = raw.strip().lower()
    if not val:
        return True
    return val not in _DELEGATE_OPT_OUT_VALUES


def _delegate_explicitly_forced(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``FAST_WORKER_DELEGATE`` was explicitly forced on."""
    source = os.environ if env is None else env
    raw = source.get(FAST_WORKER_DELEGATE_ENV)
    if not isinstance(raw, str):
        return False
    return raw.strip().lower() in _DELEGATE_FORCE_VALUES


def _should_delegate_to_fast_worker(
    ns: argparse.Namespace,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str | None]:
    """Evaluate CLI delegation policy and return ``(should_delegate, optional_notice)``."""
    source = os.environ if env is None else env
    if not _delegate_enabled(source):
        return False, None
    if ns.subcommand not in ("run", "status"):
        return False, None

    # Guard 1: If an ancestor (including fast-worker itself on M4 or M5!) already holds a GPU lock,
    # execute via the local inherited fast path to avoid self-deadlock / re-submission loops.
    if ns.subcommand == "run" and (
        _is_lock_inherited(ns.lock_path, env=source)
        or source.get(GPU_LOCK_HELD_ENV) == "1"
    ):
        return False, None

    # Guard 2: Do not silently hijack an explicit non-default --lock-path (e.g. isolated test lock)
    # unless the caller explicitly targeted a fast-worker coordinator/state dir.
    # Accept both DEFAULT_LOCK_PATH and the host's chip-aware default (e.g. M5 lock on M5 hosts).
    resolved_lock = os.path.realpath(str(ns.lock_path))
    allowed_defaults = {os.path.realpath(DEFAULT_LOCK_PATH)}
    if DEFAULT_LOCK_PATH == _INITIAL_DEFAULT_LOCK_PATH:
        allowed_defaults.add(os.path.realpath(_resolve_host_default_lock_path()))
    explicit_fw_target = bool(
        source.get("FAST_WORKER_URL", "").strip()
        or source.get("FAST_WORKER_STATE_DIR", "").strip()
    )
    if resolved_lock not in allowed_defaults and not explicit_fw_target:
        return (
            False,
            f"[gpu-queue] fast-worker delegation skipped for custom --lock-path={ns.lock_path}; "
            "set FAST_WORKER_URL or FAST_WORKER_STATE_DIR to delegate custom locks.",
        )

    return True, None


def _maybe_delegate_to_fast_worker(ns: argparse.Namespace) -> int | None:
    """Default-on CLI bridge to ``fast-worker`` (opt out with ``FAST_WORKER_DELEGATE=0``).

    Returns an integer exit code when delegated, or ``None`` to fall through to
    standalone ``fast_shared.gpu_queue`` execution.
    """
    should_delegate, skip_notice = _should_delegate_to_fast_worker(ns)
    if not should_delegate:
        if skip_notice and not getattr(ns, "quiet", False):
            print(skip_notice, file=sys.stderr, flush=True)
        return None

    try:
        from fast_worker.cli import main as fw_main
    except ImportError:
        if not getattr(ns, "quiet", False):
            print(
                "[gpu-queue] fast-worker delegation active but fast_worker is not installed; "
                "falling back to standalone fast-gpu-queue.",
                file=sys.stderr,
                flush=True,
            )
        return None

    if ns.subcommand == "status":
        if not _delegate_explicitly_forced():
            try:
                from fast_worker.client import connect_or_autostart
                from fast_worker.protocol import FastWorkerError
            except ImportError:
                return None
            try:
                client = connect_or_autostart(auto_start=False)
                if client is None:
                    return None
                health_fn = getattr(client, "health", None)
                if callable(health_fn):
                    health_fn()
            except (FastWorkerError, OSError):
                return None
        fw_argv = ["status"]
        if getattr(ns, "json", False):
            fw_argv.append("--json")
        return int(fw_main(fw_argv))

    cmd: list[str] = list(ns.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: missing command after '--'", file=sys.stderr)
        return 2

    explicit_url = os.environ.get("FAST_WORKER_URL", "").strip()
    if not explicit_url:
        try:
            from fast_worker.client import connect_or_autostart
            from fast_worker.protocol import FastWorkerError
        except ImportError:
            if not getattr(ns, "quiet", False):
                print(
                    "[gpu-queue] fast-worker delegation active but fast_worker.client is unavailable; "
                    "falling back to standalone fast-gpu-queue.",
                    file=sys.stderr,
                    flush=True,
                )
            return None
        try:
            client = connect_or_autostart(auto_start=True)
            if client is None:
                raise OSError("local fast-worker coordinator did not start")
        except (FastWorkerError, OSError) as exc:
            if not getattr(ns, "quiet", False):
                print(
                    f"[gpu-queue] fast-worker coordinator unavailable ({exc}); "
                    "falling back to standalone fast-gpu-queue.",
                    file=sys.stderr,
                    flush=True,
                )
            return None

    fw_argv = [
        "run",
        "--profile",
        "gpu",
        "--est-sec",
        str(ns.est_sec),
        "--priority",
        str(ns.priority),
        "--env",
        f"{FAST_WORKER_DELEGATE_ENV}=0",
    ]
    if getattr(ns, "max_wait_sec", None) is not None:
        fw_argv.extend(["--max-wait-sec", str(ns.max_wait_sec)])
    if ns.label:
        fw_argv.append(f"--label={ns.label}")
    if ns.quiet:
        fw_argv.append("--quiet")
    fw_argv.append("--")
    fw_argv.extend(cmd)
    return int(fw_main(fw_argv))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fast-gpu-queue",
        description="Shortest-Job-First (SJF) priority GPU lock queue with anti-starvation aging.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Enqueue and execute a command in SJF order on the GPU lock.")
    p_run.add_argument("--est-sec", type=float, required=True, help="Estimated wall runtime in seconds (lower runs sooner).")
    p_run.add_argument("--label", type=str, default="", help="Human-readable job label.")
    p_run.add_argument("--priority", type=int, default=0, help="Coarse priority tier (0=normal, -1=urgent, 1=background).")
    p_run.add_argument("--lock-path", type=str, default=None)
    p_run.add_argument("--queue-root", type=str, default=DEFAULT_QUEUE_ROOT)
    p_run.add_argument("--aging-rate", type=float, default=DEFAULT_AGING_RATE)
    p_run.add_argument("--half-life-sec", type=float, default=None)
    p_run.add_argument("--max-wait-sec", type=float, default=None)
    p_run.add_argument("--poll-sec", type=float, default=DEFAULT_POLL_SEC)
    p_run.add_argument("--quiet", action="store_true", default=False)
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to run (prefix with --).")

    p_stat = sub.add_parser("status", help="Show active holder, SJF queue order, and ETAs.")
    p_stat.add_argument("--lock-path", type=str, default=None)
    p_stat.add_argument("--queue-root", type=str, default=DEFAULT_QUEUE_ROOT)
    p_stat.add_argument("--aging-rate", type=float, default=DEFAULT_AGING_RATE)
    p_stat.add_argument("--half-life-sec", type=float, default=None)
    p_stat.add_argument("--max-wait-sec", type=float, default=DEFAULT_MAX_WAIT_SEC)
    p_stat.add_argument("--json", action="store_true", default=False)

    p_reap = sub.add_parser("reap", help="Reap stale tickets from dead processes.")
    p_reap.add_argument("--lock-path", type=str, default=None)
    p_reap.add_argument("--queue-root", type=str, default=DEFAULT_QUEUE_ROOT)

    ns = parser.parse_args(argv)
    if ns.lock_path is None:
        ns.lock_path = (
            DEFAULT_LOCK_PATH
            if DEFAULT_LOCK_PATH != _INITIAL_DEFAULT_LOCK_PATH
            else _resolve_host_default_lock_path()
        )
    delegated_rc = _maybe_delegate_to_fast_worker(ns)
    if delegated_rc is not None:
        return delegated_rc
    if ns.subcommand == "run":
        return _run_subcommand(ns)
    if ns.subcommand == "status":
        print(
            format_status(
                ns.lock_path,
                queue_root=ns.queue_root,
                aging_rate=ns.aging_rate,
                half_life_sec=ns.half_life_sec,
                max_wait_sec=ns.max_wait_sec,
                as_json=ns.json,
            )
        )
        return 0
    if ns.subcommand == "reap":
        reaped = reap_stale_tickets(ns.lock_path, queue_root=ns.queue_root)
        print(f"Reaped {len(reaped)} stale ticket(s): {reaped}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
