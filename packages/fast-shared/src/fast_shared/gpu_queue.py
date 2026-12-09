"""Shortest-Job-First (SJF) priority GPU lock queue with aging and legacy-flock safety.

Serializes Apple Silicon Metal GPU / ANE jobs across processes while automatically
ordering queued waiters by estimated runtime (`est_sec`) so 2-minute Stage-0 screens
and quick benchmarks never stall behind multi-hour sweeps.

Key guarantees:
- 100% mutually exclusive with legacy scripts calling raw ``fcntl.flock(LOCK_EX)``
  directly on ``/tmp/m4_gpu_validation.lock`` or ``/tmp/m5_gpu_validation.lock``.
- Strict SJF ordering among all ticketed waiters with linear anti-starvation aging:
  ``effective_score = max(0.0, est_sec - aging_rate * waited_sec) + priority * 1e6``.
- Automatic reaping of crashed/dead tickets via ``os.kill(pid, 0)`` and per-ticket
  lock probes so stale PIDs can never wedge the queue.
- Zero external dependencies (pure Python stdlib, zero MLX import).

CLI usage:
    fast-gpu-queue run --est-sec 120 --label "medium-2m" -- .venv/bin/python ...
    fast-gpu-queue status [--lock-path /tmp/m4_gpu_validation.lock]
    fast-gpu-queue reap [--lock-path /tmp/m4_gpu_validation.lock]
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence

DEFAULT_LOCK_PATH = "/tmp/m4_gpu_validation.lock"
DEFAULT_QUEUE_ROOT = "/tmp/fast_lab_gpu_queue"
DEFAULT_AGING_RATE = 0.5
DEFAULT_POLL_SEC = 0.25
GPU_LOCK_HELD_PATH_ENV = "FAST_SILICON_GPU_LOCK_HELD_PATH"
FAST_WORKER_DELEGATE_ENV = "FAST_WORKER_DELEGATE"
_M4_LOCK_HELD_ENV = "M4_GPU_LOCK_HELD"
_SIGNAL_WAIT_TIMEOUT_SEC = 15.0
_SIGNAL_KILL_TIMEOUT_SEC = 5.0


def _is_lock_inherited(lock_path: str | Path) -> bool:
    """Return True when an ancestor process already holds ``lock_path``."""
    resolved = os.path.realpath(str(lock_path))
    held_path = os.environ.get(GPU_LOCK_HELD_PATH_ENV, "").strip()
    if held_path and os.path.realpath(held_path) == resolved:
        return True
    if (
        os.environ.get(_M4_LOCK_HELD_ENV) == "1"
        and resolved == os.path.realpath(DEFAULT_LOCK_PATH)
    ):
        return True
    return False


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

    def effective_score(self, now: float, aging_rate: float = DEFAULT_AGING_RATE) -> float:
        waited = max(0.0, now - self.enqueued_at)
        aged_est = max(0.0, self.est_sec - max(0.0, aging_rate) * waited)
        return float(self.priority) * 1_000_000.0 + aged_est

    def sort_key(self, now: float, aging_rate: float = DEFAULT_AGING_RATE) -> tuple[float, float, int, str]:
        return (self.effective_score(now, aging_rate), self.enqueued_at, self.pid, self.ticket_id)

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
        fd = os.open(str(lck), os.O_RDWR)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Another live process holds the per-ticket lock -> definitely alive.
            return True
        # Acquired the lock immediately -> owner process died and released it.
        fcntl.flock(fd, fcntl.LOCK_UN)
        return ticket.pid == os.getpid()
    finally:
        os.close(fd)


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
    queued.sort(key=lambda t: t.sort_key(ts, aging_rate))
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
        prev_m4_held = os.environ.get(_M4_LOCK_HELD_ENV)
        os.environ[GPU_LOCK_HELD_PATH_ENV] = resolved_lock
        if is_m4_default:
            os.environ[_M4_LOCK_HELD_ENV] = "1"
        try:
            yield inherited_ticket
        finally:
            if prev_held_path is None:
                os.environ.pop(GPU_LOCK_HELD_PATH_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_PATH_ENV] = prev_held_path
            if is_m4_default:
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
                        fcntl.flock(cand_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        prev_m4_held = os.environ.get(_M4_LOCK_HELD_ENV)
        os.environ[GPU_LOCK_HELD_PATH_ENV] = resolved_lock
        if is_m4_default:
            os.environ[_M4_LOCK_HELD_ENV] = "1"
        try:
            yield ticket
        finally:
            if prev_held_path is None:
                os.environ.pop(GPU_LOCK_HELD_PATH_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_PATH_ENV] = prev_held_path
            if is_m4_default:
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
    as_json: bool = False,
) -> str:
    """Format live queue state, SJF order, and approximate ETA predictions."""
    now = time.time()
    running, queued = list_tickets(
        lock_path,
        queue_root=queue_root,
        aging_rate=aging_rate,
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
        eff = t.effective_score(now, aging_rate)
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
                "est_start_in_sec": round(start_eta, 1),
                "est_done_in_sec": round(done_eta, 1),
                "cmd": t.cmd,
            }
        )

    payload = {
        "lock_path": str(lock_path),
        "queue_dir": str(queue_dir_for_lock(lock_path, queue_root)),
        "aging_rate": aging_rate,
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
    try:
        with gpu_queue_lock(
            est_sec=args.est_sec,
            label=label,
            cmd=cmd_str,
            priority=args.priority,
            lock_path=args.lock_path,
            queue_root=args.queue_root,
            aging_rate=args.aging_rate,
            poll_sec=args.poll_sec,
            verbose=not args.quiet,
        ):
            child: subprocess.Popen[bytes] | None = None
            try:
                child_env = dict(os.environ)
                child_env[GPU_LOCK_HELD_PATH_ENV] = resolved_lock
                if is_m4_default:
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


def _delegate_enabled() -> bool:
    val = os.environ.get(FAST_WORKER_DELEGATE_ENV, "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _maybe_delegate_to_fast_worker(ns: argparse.Namespace) -> int | None:
    """Opt-in CLI bridge to ``fast-worker`` when ``FAST_WORKER_DELEGATE=1``.

    Returns an integer exit code when delegated, or ``None`` to fall through to
    standalone ``fast_shared.gpu_queue`` execution.
    """
    if not _delegate_enabled():
        return None
    if ns.subcommand not in ("run", "status"):
        return None

    # Guard 1: If an ancestor (including fast-worker itself on M4 or M5!) already holds a GPU lock,
    # execute via the local inherited fast path to avoid self-deadlock / re-submission loops.
    if ns.subcommand == "run" and (
        _is_lock_inherited(ns.lock_path)
        or os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
    ):
        return None

    # Guard 2: Do not silently hijack an explicit non-default --lock-path (e.g. isolated test lock
    # or M5 lock) unless the caller explicitly targeted a fast-worker coordinator/state dir.
    resolved_lock = os.path.realpath(str(ns.lock_path))
    default_lock = os.path.realpath(DEFAULT_LOCK_PATH)
    explicit_fw_target = bool(
        os.environ.get("FAST_WORKER_URL", "").strip()
        or os.environ.get("FAST_WORKER_STATE_DIR", "").strip()
    )
    if resolved_lock != default_lock and not explicit_fw_target:
        if not getattr(ns, "quiet", False):
            print(
                f"[gpu-queue] FAST_WORKER_DELEGATE=1 skipped for custom --lock-path={ns.lock_path}; "
                "set FAST_WORKER_URL or FAST_WORKER_STATE_DIR to delegate custom locks.",
                file=sys.stderr,
                flush=True,
            )
        return None

    try:
        from fast_worker.cli import main as fw_main
    except ImportError:
        if not getattr(ns, "quiet", False):
            print(
                "[gpu-queue] FAST_WORKER_DELEGATE=1 requested but fast_worker is not installed; "
                "falling back to legacy fast-gpu-queue.",
                file=sys.stderr,
                flush=True,
            )
        return None

    if ns.subcommand == "status":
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

    fw_argv = [
        "run",
        "--profile",
        "gpu",
        "--est-sec",
        str(ns.est_sec),
        "--priority",
        str(ns.priority),
    ]
    if ns.label:
        fw_argv.extend(["--label", str(ns.label)])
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
    p_run.add_argument("--lock-path", type=str, default=DEFAULT_LOCK_PATH)
    p_run.add_argument("--queue-root", type=str, default=DEFAULT_QUEUE_ROOT)
    p_run.add_argument("--aging-rate", type=float, default=DEFAULT_AGING_RATE)
    p_run.add_argument("--poll-sec", type=float, default=DEFAULT_POLL_SEC)
    p_run.add_argument("--quiet", action="store_true", default=False)
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to run (prefix with --).")

    p_stat = sub.add_parser("status", help="Show active holder, SJF queue order, and ETAs.")
    p_stat.add_argument("--lock-path", type=str, default=DEFAULT_LOCK_PATH)
    p_stat.add_argument("--queue-root", type=str, default=DEFAULT_QUEUE_ROOT)
    p_stat.add_argument("--aging-rate", type=float, default=DEFAULT_AGING_RATE)
    p_stat.add_argument("--json", action="store_true", default=False)

    p_reap = sub.add_parser("reap", help="Reap stale tickets from dead processes.")
    p_reap.add_argument("--lock-path", type=str, default=DEFAULT_LOCK_PATH)
    p_reap.add_argument("--queue-root", type=str, default=DEFAULT_QUEUE_ROOT)

    ns = parser.parse_args(argv)
    delegated_rc = _maybe_delegate_to_fast_worker(ns)
    if delegated_rc is not None:
        return delegated_rc
    if ns.subcommand == "run":
        return _run_subcommand(ns)
    if ns.subcommand == "status":
        print(format_status(ns.lock_path, queue_root=ns.queue_root, aging_rate=ns.aging_rate, as_json=ns.json))
        return 0
    if ns.subcommand == "reap":
        reaped = reap_stale_tickets(ns.lock_path, queue_root=ns.queue_root)
        print(f"Reaped {len(reaped)} stale ticket(s): {reaped}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
