"""Pure-CPU tests for Shortest-Job-First (SJF) priority GPU lock queue."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from fast_shared.gpu_queue import (
    QueueTicket,
    format_status,
    gpu_queue_lock,
    list_tickets,
    queue_dir_for_lock,
    reap_stale_tickets,
)


def test_zero_mlx_import_cpu() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import fast_shared.gpu_queue as gq; assert 'mlx' not in sys.modules; print('OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout


def test_sjf_orders_waiters_by_estimated_runtime_and_respects_legacy_flock_cpu(tmp_path: Path) -> None:
    lock_path = tmp_path / "gpu.lock"
    qroot = tmp_path / "queue"
    order_file = tmp_path / "order.jsonl"

    # Legacy holder grabs raw fcntl.flock first — proves full backwards compatibility.
    legacy_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(legacy_fd, fcntl.LOCK_EX)

    worker_code = """
import json, sys, time
from pathlib import Path
from fast_shared.gpu_queue import gpu_queue_lock

lock_path, qroot, order_file, label, est = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
with gpu_queue_lock(est_sec=est, label=label, lock_path=lock_path, queue_root=qroot, poll_sec=0.03):
    with open(order_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "est": est, "ts": time.time()}) + "\\n")
    time.sleep(0.08)
"""

    # Spawn 3 waiters in REVERSE runtime order while legacy lock is held: 600s, 120s, 30s.
    procs: list[subprocess.Popen[str]] = []
    for label, est in (("long_600s", 600.0), ("med_120s", 120.0), ("short_30s", 30.0)):
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", worker_code, str(lock_path), str(qroot), str(order_file), label, str(est)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    # Wait until all 3 tickets are registered and sorted in SJF order.
    deadline = time.time() + 10.0
    while time.time() < deadline:
        running, queued = list_tickets(lock_path, queue_root=qroot, reap=False)
        if len(queued) == 3:
            assert running == []
            assert [t.label for t in queued] == ["short_30s", "med_120s", "long_600s"]
            break
        time.sleep(0.05)
    else:
        fcntl.flock(legacy_fd, fcntl.LOCK_UN)
        os.close(legacy_fd)
        raise AssertionError("Timed out waiting for 3 tickets to register")

    # Verify status JSON output includes sorted order + cumulative ETA predictions.
    status = json.loads(format_status(lock_path, queue_root=qroot, as_json=True))
    assert [r["label"] for r in status["queued_sjf"]] == ["short_30s", "med_120s", "long_600s"]
    assert status["queued_sjf"][0]["est_done_in_sec"] == 30.0
    assert status["queued_sjf"][1]["est_start_in_sec"] == 30.0
    assert status["queued_sjf"][2]["est_done_in_sec"] == 750.0

    # No waiter may have entered while legacy raw-flock is held.
    assert not order_file.exists()

    # Release legacy raw-flock and verify strict SJF execution order!
    fcntl.flock(legacy_fd, fcntl.LOCK_UN)
    os.close(legacy_fd)

    for p in procs:
        out, err = p.communicate(timeout=15)
        assert p.returncode == 0, f"worker failed: {out} {err}"

    records = [json.loads(line) for line in order_file.read_text(encoding="utf-8").splitlines()]
    assert [r["label"] for r in records] == ["short_30s", "med_120s", "long_600s"]

    # Queue must be cleanly empty after completion.
    running, queued = list_tickets(lock_path, queue_root=qroot)
    assert running == [] and queued == []


def test_aging_prevents_starvation_cpu() -> None:
    now = 10_000.0
    old_long = QueueTicket(
        ticket_id="old",
        pid=101,
        est_sec=600.0,
        enqueued_at=now - 1100.0,  # waited 1100s * 0.5 = 550s -> effective 50s
        priority=0,
        label="old_long",
        cmd="",
        state="queued",
    )
    fresh_med = QueueTicket(
        ticket_id="fresh",
        pid=102,
        est_sec=120.0,
        enqueued_at=now - 5.0,  # effective 117.5s
        priority=0,
        label="fresh_med",
        cmd="",
        state="queued",
    )
    ordered = sorted([fresh_med, old_long], key=lambda t: t.sort_key(now, aging_rate=0.5))
    assert [t.label for t in ordered] == ["old_long", "fresh_med"]


def test_stale_dead_pid_ticket_auto_reaped_cpu(tmp_path: Path) -> None:
    lock_path = tmp_path / "gpu.lock"
    qroot = tmp_path / "queue"
    qdir = queue_dir_for_lock(lock_path, qroot)
    qdir.mkdir(parents=True, exist_ok=True)

    # Plant a fake crashed ticket with an impossible dead PID and unlocked .lck
    stale_ticket = qdir / "stale_dead.json"
    stale_ticket.write_text(
        json.dumps(
            {
                "ticket_id": "stale_dead",
                "pid": 999_999_999,
                "est_sec": 1.0,
                "enqueued_at": 1.0,
                "priority": -1,
                "label": "crashed_urgent",
                "cmd": "",
                "state": "running",
                "started_at": 1.0,
            }
        ),
        encoding="utf-8",
    )
    stale_ticket.with_suffix(".lck").write_text("", encoding="utf-8")

    # Live job must auto-reap the dead ticket and acquire immediately without blocking!
    t0 = time.monotonic()
    with gpu_queue_lock(est_sec=60.0, label="live_job", lock_path=lock_path, queue_root=qroot, poll_sec=0.02) as tk:
        assert tk.state == "running"
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert not stale_ticket.exists()
    assert reap_stale_tickets(lock_path, queue_root=qroot) == []


def test_cli_run_and_status_cpu(tmp_path: Path) -> None:
    lock_path = tmp_path / "cli.lock"
    qroot = tmp_path / "cli_queue"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "fast_shared.gpu_queue",
            "run",
            "--est-sec",
            "5",
            "--label",
            "cli_smoke",
            "--lock-path",
            str(lock_path),
            "--queue-root",
            str(qroot),
            "--quiet",
            "--",
            sys.executable,
            "-c",
            "print('CLI_SJF_OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLI_SJF_OK" in proc.stdout

    stat = subprocess.run(
        [
            sys.executable,
            "-m",
            "fast_shared.gpu_queue",
            "status",
            "--lock-path",
            str(lock_path),
            "--queue-root",
            str(qroot),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(stat.stdout)
    assert parsed["running"] == []
    assert parsed["queued_sjf"] == []
