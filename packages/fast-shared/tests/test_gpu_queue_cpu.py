"""Pure-CPU tests for Shortest-Job-First (SJF) priority GPU lock queue."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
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
            (
                "import sys\n"
                "import fast_shared.gpu_queue as gq\n"
                "for mod in ('mlx', 'torch', 'transformers'):\n"
                "    assert mod not in sys.modules, f'{mod} was imported'\n"
                "print('OK')\n"
            ),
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
        enqueued_at=now - 2500.0,  # hyperbolic aged_est = 600 / (1 + 2500/600) ~= 116.1s
        priority=0,
        label="old_long",
        cmd="",
        state="queued",
    )
    fresh_med = QueueTicket(
        ticket_id="fresh",
        pid=102,
        est_sec=120.0,
        enqueued_at=now - 5.0,  # hyperbolic aged_est = 120 / (1 + 5/600) ~= 119.0s
        priority=0,
        label="fresh_med",
        cmd="",
        state="queued",
    )
    # Pure hyperbolic decay overtakes fresh_med even with max_wait_sec disabled, never clamping to 0.
    ordered = sorted(
        [fresh_med, old_long],
        key=lambda t: t.sort_key(now, aging_rate=0.5, max_wait_sec=None),
    )
    assert [t.label for t in ordered] == ["old_long", "fresh_med"]
    assert old_long.aged_est(now, aging_rate=0.5) > 0.0
    assert old_long.aged_est(now, aging_rate=0.5) < fresh_med.aged_est(now, aging_rate=0.5)


def test_hyperbolic_aged_sjf_preserves_order_past_2x_est_without_clamping_cpu() -> None:
    """fs-5ffm: Two priority=0 jobs keep strict SJF ordering well past 2*est_sec without clamping to 0."""
    long_job = QueueTicket(
        ticket_id="long",
        pid=201,
        est_sec=300.0,
        enqueued_at=0.0,  # arrived earlier than short_job
        priority=0,
        label="long_300s",
        cmd="",
        state="queued",
    )
    short_job = QueueTicket(
        ticket_id="short",
        pid=202,
        est_sec=60.0,
        enqueued_at=10.0,  # arrived later; old clamped-linear collapsed both to 0.0 by t=600s
        priority=0,
        label="short_60s",
        cmd="",
        state="queued",
    )
    # At now=1200s (4x long_job est_sec, 20x short_job est_sec, below default max_wait_sec=1800s):
    now = 1200.0
    short_score = short_job.effective_score(now)
    long_score = long_job.effective_score(now)
    assert short_score > 0.0
    assert long_score > 0.0
    assert short_score < long_score

    ordered = sorted([long_job, short_job], key=lambda t: t.sort_key(now))
    assert [t.label for t in ordered] == ["short_60s", "long_300s"]

    # Even at extreme wait times (100,000s), hyperbolic aged_est never clamps to 0.0.
    far_future = 100_000.0
    assert short_job.aged_est(far_future) > 0.0
    assert long_job.aged_est(far_future) > short_job.aged_est(far_future)

    # aging_rate compatibility: 0.0 disables decay; higher rate decays faster; explicit half_life_sec wins.
    assert long_job.aged_est(now, aging_rate=0.0) == 300.0
    assert long_job.aged_est(now, aging_rate=1.0) < long_job.aged_est(now, aging_rate=0.5)
    assert long_job.aged_est(now, aging_rate=0.0, half_life_sec=600.0) == 100.0


def test_cross_priority_promotion_prevents_background_starvation_cpu() -> None:
    """fs-5ffm: priority=1 background jobs promote to effective priority 0 after max_wait_sec."""
    bg_older = QueueTicket(
        ticket_id="bg_older",
        pid=301,
        est_sec=3600.0,
        enqueued_at=100.0,
        priority=1,
        label="bg_older",
        cmd="",
        state="queued",
    )
    bg_newer = QueueTicket(
        ticket_id="bg_newer",
        pid=302,
        est_sec=60.0,
        enqueued_at=150.0,
        priority=1,
        label="bg_newer",
        cmd="",
        state="queued",
    )
    # Before max_wait_sec (waited 1799s < 1800s): fresh priority=0 still runs ahead of priority=1.
    t_before = 1899.0
    fresh_before = QueueTicket(
        ticket_id="fresh_before",
        pid=303,
        est_sec=30.0,
        enqueued_at=t_before - 2.0,
        priority=0,
        label="fresh_p0",
        cmd="",
        state="queued",
    )
    assert bg_older.effective_priority(t_before) == 1
    assert not bg_older.is_starvation_promoted(t_before)
    ordered_before = sorted([bg_older, fresh_before], key=lambda t: t.sort_key(t_before))
    assert [t.label for t in ordered_before] == ["fresh_p0", "bg_older"]

    # At/after max_wait_sec (1800s): bg_older and bg_newer promote ahead of continuous fresh p0 arrivals
    # and rank among promoted waiters by FIFO enqueued_at (zero permanent starvation).
    t_after = 2000.0  # bg_older waited 1900s, bg_newer waited 1850s
    fresh_stream = [
        QueueTicket(
            ticket_id=f"fresh_{i}",
            pid=400 + i,
            est_sec=10.0,
            enqueued_at=t_after - float(i),
            priority=0,
            label=f"fresh_p0_{i}",
            cmd="",
            state="queued",
        )
        for i in range(3)
    ]
    assert bg_older.effective_priority(t_after) == 0
    assert bg_older.is_starvation_promoted(t_after)
    assert bg_newer.effective_priority(t_after) == 0
    assert bg_newer.is_starvation_promoted(t_after)

    ordered_after = sorted(
        [*fresh_stream, bg_newer, bg_older],
        key=lambda t: t.sort_key(t_after),
    )
    assert [t.label for t in ordered_after[:2]] == ["bg_older", "bg_newer"]
    assert all(t.label.startswith("fresh_p0_") for t in ordered_after[2:])

    # An older promoted priority=0 waiter still precedes a newer promoted priority=1 waiter (no inversion).
    p0_starved = QueueTicket(
        ticket_id="p0_starved",
        pid=304,
        est_sec=7200.0,
        enqueued_at=50.0,
        priority=0,
        label="p0_starved",
        cmd="",
        state="queued",
    )
    ordered_fifo = sorted([bg_older, p0_starved, fresh_stream[0]], key=lambda t: t.sort_key(t_after))
    assert [t.label for t in ordered_fifo] == ["p0_starved", "bg_older", "fresh_p0_0"]


def test_urgent_priority_preempts_normal_and_promoted_background_cpu() -> None:
    """fs-5ffm: priority=-1 urgent jobs always preempt priority=0, including promoted priority=1."""
    now = 10_000.0
    promoted_bg = QueueTicket(
        ticket_id="promoted_bg",
        pid=501,
        est_sec=30.0,
        enqueued_at=now - 5000.0,  # promoted past max_wait_sec
        priority=1,
        label="promoted_bg",
        cmd="",
        state="queued",
    )
    promoted_p0 = QueueTicket(
        ticket_id="promoted_p0",
        pid=502,
        est_sec=30.0,
        enqueued_at=now - 6000.0,
        priority=0,
        label="promoted_p0",
        cmd="",
        state="queued",
    )
    fresh_p0 = QueueTicket(
        ticket_id="fresh_p0",
        pid=503,
        est_sec=5.0,
        enqueued_at=now - 1.0,
        priority=0,
        label="fresh_p0",
        cmd="",
        state="queued",
    )
    fresh_urgent = QueueTicket(
        ticket_id="fresh_urgent",
        pid=504,
        est_sec=3600.0,
        enqueued_at=now - 1.0,
        priority=-1,
        label="fresh_urgent",
        cmd="",
        state="queued",
    )
    ordered = sorted(
        [fresh_p0, promoted_bg, promoted_p0, fresh_urgent],
        key=lambda t: t.sort_key(now),
    )
    assert [t.label for t in ordered] == [
        "fresh_urgent",
        "promoted_p0",
        "promoted_bg",
        "fresh_p0",
    ]
    assert fresh_urgent.effective_priority(now) == -1
    assert fresh_urgent.effective_score(now) < promoted_bg.effective_score(now)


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
    standalone_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("FAST_SILICON_GPU_LOCK_HELD_PATH", "M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD")
    }
    standalone_env["FAST_WORKER_DELEGATE"] = "0"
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
        env=standalone_env,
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
        env=standalone_env,
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(stat.stdout)
    assert parsed["running"] == []
    assert parsed["queued_sjf"] == []


def test_nested_gpu_queue_run_to_locked_swap_window_m4_and_m5_with_telemetry_and_exclusion_cpu(
    tmp_path: Path,
) -> None:
    """BUG-1: fast-gpu-queue run -> nested locked_swap_window never self-deadlocks on M4 or M5 locks,
    preserves live swap_delta_mib + UMA headroom checks, and still rejects concurrent non-inheriting processes."""
    import fast_shared.bench as bench_mod
    import fast_shared.gpu_queue as gq_mod

    m4_lock = tmp_path / "m4_gpu_validation.lock"
    m5_lock = tmp_path / "m5_gpu_validation.lock"
    qroot = tmp_path / "nested_queue"

    child_code = """
import fcntl, json, os, sys, time
from pathlib import Path
import fast_shared.bench as bench_mod
from fast_shared.gpu_queue import gpu_queue_lock

lock_path = sys.argv[1]
m4_default_path = sys.argv[2]
ready_file = Path(sys.argv[3])
go_file = Path(sys.argv[4])
out_file = Path(sys.argv[5])

bench_mod._DEFAULT_M4_LOCK_PATH = m4_default_path

# Deterministic swap delta inside nested locked_swap_window (+37.5 MiB live, +52.25 MiB final)
swap_seq = [1000.0, 1037.5, 1052.25]
bench_mod.read_host_swap_used_mib = lambda: swap_seq.pop(0) if swap_seq else 1052.25

# Verify UMA headroom guard STILL executes when lock is inherited!
headroom_rejected = False
try:
    with bench_mod.locked_swap_window(
        lock_path,
        label="headroom_fail",
        min_free_mem_gib=16.0,
        free_mem_reader=lambda: 4.5,
    ):
        pass
except bench_mod.InsufficientUmaHeadroomError:
    headroom_rejected = True

# Verify nested re-entrant gpu_queue_lock succeeds without blocking!
with gpu_queue_lock(est_sec=5.0, label="reentrant", lock_path=lock_path) as inner_tk:
    reentrant_state = inner_tk.state

with bench_mod.locked_swap_window(
    lock_path,
    label="nested_child",
    min_free_mem_gib=4.0,
    free_mem_reader=lambda: 12.25,
) as info:
    time.sleep(0.02)
    live_snap = info.snapshot()
    ready_file.write_text("READY", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not go_file.exists() and time.monotonic() < deadline:
        time.sleep(0.01)

# After inner locked_swap_window exits, parent's lock must STILL be held until fast-gpu-queue run exits!
out_file.write_text(
    json.dumps(
        {
            "held_env": os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH"),
            "m4_env": os.environ.get("M4_GPU_LOCK_HELD"),
            "headroom_rejected": headroom_rejected,
            "reentrant_state": reentrant_state,
            "live_snap": live_snap,
            "final_info": dict(info),
        }
    ),
    encoding="utf-8",
)
"""

    wrapper_code = """
import sys
import fast_shared.gpu_queue as gq
gq.DEFAULT_LOCK_PATH = sys.argv[1]
raise SystemExit(gq.main(sys.argv[2:]))
"""

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("FAST_SILICON_GPU_LOCK_HELD_PATH", "M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD")
    }
    base_env["FAST_WORKER_DELEGATE"] = "0"

    for tag, lock_path, expect_m4_env in (
        ("m4", m4_lock, "1"),
        ("m5", m5_lock, None),
    ):
        ready_f = tmp_path / f"{tag}.ready"
        go_f = tmp_path / f"{tag}.go"
        out_f = tmp_path / f"{tag}.out.json"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                wrapper_code,
                str(m4_lock),
                "run",
                "--est-sec",
                "10",
                "--label",
                f"nested_{tag}",
                "--lock-path",
                str(lock_path),
                "--queue-root",
                str(qroot),
                "--quiet",
                "--",
                sys.executable,
                "-c",
                child_code,
                str(lock_path),
                str(m4_lock),
                str(ready_f),
                str(go_f),
                str(out_f),
            ],
            env=base_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 10.0
            while not ready_f.exists() and time.monotonic() < deadline:
                assert proc.poll() is None, f"fast-gpu-queue exited early: {proc.communicate()}"
                time.sleep(0.01)
            assert ready_f.exists(), f"{tag}: child never entered nested locked_swap_window (self-deadlock?)"

            # Concurrent non-inheriting process MUST be rejected while lock is held!
            probe_fd = os.open(str(lock_path), os.O_RDWR)
            try:
                try:
                    fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe_fd, fcntl.LOCK_UN)
                    raise AssertionError(f"{tag}: concurrent flock succeeded while fast-gpu-queue held lock!")
                except BlockingIOError:
                    pass
            finally:
                os.close(probe_fd)

            go_f.write_text("GO", encoding="utf-8")
            out_s, err_s = proc.communicate(timeout=10)
            assert proc.returncode == 0, f"{tag} failed: rc={proc.returncode} out={out_s} err={err_s}"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

        res = json.loads(out_f.read_text(encoding="utf-8"))
        assert res["held_env"] == os.path.realpath(str(lock_path))
        assert res["m4_env"] == expect_m4_env
        assert res["headroom_rejected"] is True
        assert res["reentrant_state"] == "inherited"
        assert res["live_snap"]["inherited"] is True
        assert res["live_snap"]["swap_delta_mib"] == 37.5
        assert res["live_snap"]["hold_s"] >= 0.01
        assert res["final_info"]["inherited"] is True
        assert res["final_info"]["finalized"] is True
        assert res["final_info"]["swap_delta_mib"] == 52.25
        assert res["final_info"]["min_free_mem_gib"] == 4.0
        assert res["final_info"]["free_mem_gib_start"] == 12.25

        # Lock is released after fast-gpu-queue run exits
        probe_fd = os.open(str(lock_path), os.O_RDWR)
        try:
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe_fd, fcntl.LOCK_UN)
        finally:
            os.close(probe_fd)

    # Also verify cross-lock isolation: holding M4 env MUST NOT bypass M5 lock!
    other_lock = tmp_path / "other_m5.lock"
    saved_held = os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH")
    saved_m4 = os.environ.get("M4_GPU_LOCK_HELD")
    saved_default = bench_mod._DEFAULT_M4_LOCK_PATH
    try:
        bench_mod._DEFAULT_M4_LOCK_PATH = str(m4_lock)
        os.environ["FAST_SILICON_GPU_LOCK_HELD_PATH"] = os.path.realpath(str(m4_lock))
        os.environ["M4_GPU_LOCK_HELD"] = "1"
        assert bench_mod.is_gpu_lock_inherited(m4_lock) is True
        assert bench_mod.is_gpu_lock_inherited(other_lock) is False
        assert gq_mod._is_lock_inherited(other_lock) is False
    finally:
        bench_mod._DEFAULT_M4_LOCK_PATH = saved_default
        if saved_held is None:
            os.environ.pop("FAST_SILICON_GPU_LOCK_HELD_PATH", None)
        else:
            os.environ["FAST_SILICON_GPU_LOCK_HELD_PATH"] = saved_held
        if saved_m4 is None:
            os.environ.pop("M4_GPU_LOCK_HELD", None)
        else:
            os.environ["M4_GPU_LOCK_HELD"] = saved_m4


def test_sigterm_waits_for_child_exit_before_releasing_gpu_lock_cpu(tmp_path: Path) -> None:
    """BUG-1: SIGTERM forwarded by fast-gpu-queue run must keep gpu_fd locked until child exits."""
    import signal

    lock_path = tmp_path / "sigterm.lock"
    qroot = tmp_path / "sigterm_queue"
    ready_file = tmp_path / "child.ready"
    done_file = tmp_path / "child.done"

    graceful_child = """
import os, signal, sys, time
from pathlib import Path

ready_f, done_f = Path(sys.argv[1]), Path(sys.argv[2])

def _on_term(_signum, _frame):
    time.sleep(0.35)  # Simulate Metal buffer teardown before exiting
    done_f.write_text(str(os.getpid()), encoding="utf-8")
    raise SystemExit(0)

signal.signal(signal.SIGTERM, _on_term)
ready_f.write_text(str(os.getpid()), encoding="utf-8")
while True:
    time.sleep(0.05)
"""

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("FAST_SILICON_GPU_LOCK_HELD_PATH", "M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD")
    }
    base_env["FAST_WORKER_DELEGATE"] = "0"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fast_shared.gpu_queue",
            "run",
            "--est-sec",
            "30",
            "--label",
            "sigterm_graceful",
            "--lock-path",
            str(lock_path),
            "--queue-root",
            str(qroot),
            "--quiet",
            "--",
            sys.executable,
            "-c",
            graceful_child,
            str(ready_file),
            str(done_file),
        ],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, f"fast-gpu-queue exited prematurely: {proc.communicate()}"
            time.sleep(0.01)
        assert ready_file.exists()
        child_pid = int(ready_file.read_text(encoding="utf-8").strip())

        t_sig = time.monotonic()
        proc.send_signal(signal.SIGTERM)

        # Poll non-blocking flock until acquired; lock MUST stay held until child completes cleanup!
        saw_busy_after_sig = False
        probe_fd = os.open(str(lock_path), os.O_RDWR)
        try:
            acq_deadline = time.monotonic() + 10.0
            while time.monotonic() < acq_deadline:
                try:
                    fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    t_acq = time.monotonic()
                    fcntl.flock(probe_fd, fcntl.LOCK_UN)
                    break
                except BlockingIOError:
                    saw_busy_after_sig = True
                    time.sleep(0.02)
            else:
                raise AssertionError("Timed out waiting for lock release after SIGTERM")
        finally:
            os.close(probe_fd)

        assert saw_busy_after_sig, "Expected lock to remain held while child tore down after SIGTERM"
        assert done_file.exists(), "GPU lock was released BEFORE child finished SIGTERM teardown!"
        assert (t_acq - t_sig) >= 0.25, f"Lock released too early ({t_acq - t_sig:.3f}s < 0.25s)"

        proc.wait(timeout=10.0)
        assert proc.returncode == 128 + int(signal.SIGTERM)
        # Child process must already be reaped / dead
        try:
            os.kill(child_pid, 0)
            raise AssertionError(f"Child pid={child_pid} still alive after lock release")
        except ProcessLookupError:
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    running, queued = list_tickets(lock_path, queue_root=qroot)
    assert running == [] and queued == []


def test_sigterm_escalates_to_sigkill_for_stubborn_child_before_lock_release_cpu(tmp_path: Path) -> None:
    """BUG-1: If child ignores SIGTERM past grace timeout, fast-gpu-queue kills and reaps it before unlocking."""
    import signal

    lock_path = tmp_path / "sigkill.lock"
    qroot = tmp_path / "sigkill_queue"
    ready_file = tmp_path / "stubborn.ready"

    stubborn_child = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(30.0)
"""

    short_grace_runner = """
import sys
import fast_shared.gpu_queue as gq
gq._SIGNAL_WAIT_TIMEOUT_SEC = 0.25
gq._SIGNAL_KILL_TIMEOUT_SEC = 5.0
raise SystemExit(gq.main(sys.argv[1:]))
"""

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("FAST_SILICON_GPU_LOCK_HELD_PATH", "M4_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_HELD")
    }
    base_env["FAST_WORKER_DELEGATE"] = "0"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            short_grace_runner,
            "run",
            "--est-sec",
            "30",
            "--label",
            "sigterm_stubborn",
            "--lock-path",
            str(lock_path),
            "--queue-root",
            str(qroot),
            "--quiet",
            "--",
            sys.executable,
            "-c",
            stubborn_child,
            str(ready_file),
        ],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, f"runner exited early: {proc.communicate()}"
            time.sleep(0.01)
        assert ready_file.exists()
        child_pid = int(ready_file.read_text(encoding="utf-8").strip())

        t_sig = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10.0)
        elapsed = time.monotonic() - t_sig
        assert proc.returncode == 128 + int(signal.SIGTERM)
        assert elapsed >= 0.20, f"Exited before grace period ({elapsed:.3f}s)"

        # Stubborn child MUST have been SIGKILL'd and reaped before exit/unlock
        try:
            os.kill(child_pid, 0)
            raise AssertionError(f"Stubborn child pid={child_pid} survived SIGKILL escalation")
        except ProcessLookupError:
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    running, queued = list_tickets(lock_path, queue_root=qroot)
    assert running == [] and queued == []


def test_fast_worker_delegate_opt_out_never_imports_fast_worker_cpu(tmp_path: Path) -> None:
    lock_path = tmp_path / "no_delegate.lock"
    qroot = tmp_path / "no_delegate_queue"
    for opt_out_val in ("0", "false", "FALSE", "no", "off"):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (
                "FAST_WORKER_DELEGATE",
                "FAST_SILICON_GPU_LOCK_HELD_PATH",
                "FAST_SILICON_GPU_LOCK_HELD",
                "M4_GPU_LOCK_HELD",
            )
        }
        env["FAST_WORKER_DELEGATE"] = opt_out_val
        code = (
            "import sys; "
            "import fast_shared.gpu_queue as gq; "
            f"gq.DEFAULT_LOCK_PATH = {str(lock_path)!r}; "
            f"rc = gq.main(['status', '--lock-path', {str(lock_path)!r}, '--queue-root', {str(qroot)!r}, '--json']); "
            "assert rc == 0; "
            "assert 'fast_worker' not in sys.modules, 'fast_worker must not be imported when opted out'; "
            "print('OPT_OUT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "OPT_OUT_OK" in proc.stdout


def test_fast_worker_delegate_enabled_by_default_when_unset_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    """fs-l2nv: FAST_WORKER_DELEGATE defaults to ON when unset and not nested."""
    import types
    import fast_shared.gpu_queue as gq_mod

    recorded: list[list[str]] = []

    def _fake_fw_main(argv: list[str] | None = None) -> int:
        recorded.append(list(argv or ()))
        return 11 if (argv and argv[0] == "run") else 5

    try:
        import fast_worker.cli as fw_cli_mod
        import fast_worker.client as fw_client_mod

        monkeypatch.setattr(fw_cli_mod, "main", _fake_fw_main)
        monkeypatch.setattr(
            fw_client_mod,
            "connect_or_autostart",
            lambda **kwargs: types.SimpleNamespace(health=lambda: {"status": "ok"}),
        )
    except ImportError:
        fake_pkg = types.ModuleType("fast_worker")
        fake_cli = types.ModuleType("fast_worker.cli")
        fake_client = types.ModuleType("fast_worker.client")
        fake_proto = types.ModuleType("fast_worker.protocol")
        fake_cli.main = _fake_fw_main  # type: ignore[attr-defined]
        fake_client.connect_or_autostart = lambda **kwargs: types.SimpleNamespace(  # type: ignore[attr-defined]
            health=lambda: {"status": "ok"}
        )
        fake_proto.FastWorkerError = Exception  # type: ignore[attr-defined]
        fake_pkg.cli = fake_cli  # type: ignore[attr-defined]
        fake_pkg.client = fake_client  # type: ignore[attr-defined]
        fake_pkg.protocol = fake_proto  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fast_worker", fake_pkg)
        monkeypatch.setitem(sys.modules, "fast_worker.cli", fake_cli)
        monkeypatch.setitem(sys.modules, "fast_worker.client", fake_client)
        monkeypatch.setitem(sys.modules, "fast_worker.protocol", fake_proto)

    default_lock = tmp_path / "default_m4.lock"
    monkeypatch.setattr(gq_mod, "DEFAULT_LOCK_PATH", str(default_lock))
    monkeypatch.delenv("FAST_WORKER_DELEGATE", raising=False)
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_STATE_DIR", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)

    rc_run = gq_mod.main(
        [
            "run",
            "--est-sec",
            "30",
            "--label",
            "default_on",
            "--lock-path",
            str(default_lock),
            "--quiet",
            "--",
            "echo",
            "hello",
        ]
    )
    assert rc_run == 11
    assert recorded[-1] == [
        "run",
        "--profile",
        "gpu",
        "--est-sec",
        "30.0",
        "--priority",
        "0",
        "--env",
        "FAST_WORKER_DELEGATE=0",
        "--label=default_on",
        "--quiet",
        "--",
        "echo",
        "hello",
    ]

    rc_stat = gq_mod.main(["status", "--lock-path", str(default_lock), "--json"])
    assert rc_stat == 5
    assert recorded[-1] == ["status", "--json"]


def test_fast_worker_delegate_run_and_status_translates_args_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    import types
    import fast_shared.gpu_queue as gq_mod

    recorded: list[list[str]] = []

    def _fake_fw_main(argv: list[str] | None = None) -> int:
        recorded.append(list(argv or ()))
        return 7 if (argv and argv[0] == "run") else 3

    try:
        import fast_worker.cli as fw_cli_mod
        import fast_worker.client as fw_client_mod

        monkeypatch.setattr(fw_cli_mod, "main", _fake_fw_main)
        monkeypatch.setattr(
            fw_client_mod,
            "connect_or_autostart",
            lambda **kwargs: types.SimpleNamespace(health=lambda: {"status": "ok"}),
        )
    except ImportError:
        fake_pkg = types.ModuleType("fast_worker")
        fake_cli = types.ModuleType("fast_worker.cli")
        fake_client = types.ModuleType("fast_worker.client")
        fake_proto = types.ModuleType("fast_worker.protocol")
        fake_cli.main = _fake_fw_main  # type: ignore[attr-defined]
        fake_client.connect_or_autostart = lambda **kwargs: types.SimpleNamespace(  # type: ignore[attr-defined]
            health=lambda: {"status": "ok"}
        )
        fake_proto.FastWorkerError = Exception  # type: ignore[attr-defined]
        fake_pkg.cli = fake_cli  # type: ignore[attr-defined]
        fake_pkg.client = fake_client  # type: ignore[attr-defined]
        fake_pkg.protocol = fake_proto  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fast_worker", fake_pkg)
        monkeypatch.setitem(sys.modules, "fast_worker.cli", fake_cli)
        monkeypatch.setitem(sys.modules, "fast_worker.client", fake_client)
        monkeypatch.setitem(sys.modules, "fast_worker.protocol", fake_proto)

    monkeypatch.setenv("FAST_WORKER_DELEGATE", "1")
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(tmp_path / "fw_state"))
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)

    rc_run = gq_mod.main(
        [
            "run",
            "--est-sec",
            "42",
            "--priority",
            "-1",
            "--max-wait-sec",
            "450",
            "--label=-smoke",
            "--lock-path",
            str(tmp_path / "custom.lock"),
            "--quiet",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_run == 7
    assert recorded[-1] == [
        "run",
        "--profile",
        "gpu",
        "--est-sec",
        "42.0",
        "--priority",
        "-1",
        "--env",
        "FAST_WORKER_DELEGATE=0",
        "--max-wait-sec",
        "450.0",
        "--label=-smoke",
        "--quiet",
        "--",
        "echo",
        "hi",
    ]

    rc_stat = gq_mod.main(
        [
            "status",
            "--lock-path",
            str(tmp_path / "custom.lock"),
            "--json",
        ]
    )
    assert rc_stat == 3
    assert recorded[-1] == ["status", "--json"]


def test_fast_worker_delegate_skips_when_lock_inherited_or_custom_lock_without_target_cpu(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import types
    import fast_shared.gpu_queue as gq_mod

    called: list[list[str]] = []

    def _spy_fw_main(argv: list[str] | None = None) -> int:
        called.append(list(argv or ()))
        return 99

    try:
        import fast_worker.cli as fw_cli_mod

        monkeypatch.setattr(fw_cli_mod, "main", _spy_fw_main)
    except ImportError:
        fake_pkg = types.ModuleType("fast_worker")
        fake_cli = types.ModuleType("fast_worker.cli")
        fake_cli.main = _spy_fw_main  # type: ignore[attr-defined]
        fake_pkg.cli = fake_cli  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fast_worker", fake_pkg)
        monkeypatch.setitem(sys.modules, "fast_worker.cli", fake_cli)

    # (a) Inherited M4_GPU_LOCK_HELD=1 MUST bypass delegation (zero re-submission loop!).
    fake_default_lock = tmp_path / "default_m4.lock"
    qroot = tmp_path / "inherited_q"
    monkeypatch.setattr(gq_mod, "DEFAULT_LOCK_PATH", str(fake_default_lock))
    monkeypatch.setenv("FAST_WORKER_DELEGATE", "1")
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(tmp_path / "fw_state"))
    monkeypatch.setenv("M4_GPU_LOCK_HELD", "1")
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)

    marker_a = tmp_path / "inherited_ran.txt"
    rc_a = gq_mod.main(
        [
            "run",
            "--est-sec",
            "5",
            "--lock-path",
            str(fake_default_lock),
            "--queue-root",
            str(qroot),
            "--quiet",
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker_a)!r}).write_text('INHERITED_OK', encoding='utf-8')",
        ]
    )
    assert rc_a == 0
    assert called == [], f"Expected inherited lock to bypass delegation, but fw_main got {called}"
    assert marker_a.read_text(encoding="utf-8") == "INHERITED_OK"

    # (b) Simulate a caller with no inherited lock, including when pytest runs in a GPU job.
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_STATE_DIR", raising=False)
    custom_lock = tmp_path / "isolated_custom.lock"
    marker_b = tmp_path / "custom_ran.txt"
    rc_b = gq_mod.main(
        [
            "run",
            "--est-sec",
            "5",
            "--lock-path",
            str(custom_lock),
            "--queue-root",
            str(qroot),
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker_b)!r}).write_text('CUSTOM_FALLBACK_OK', encoding='utf-8')",
        ]
    )
    assert rc_b == 0
    assert called == [], f"Expected custom lock without target to fall back locally, got {called}"
    assert marker_b.read_text(encoding="utf-8") == "CUSTOM_FALLBACK_OK"
    err_out = capsys.readouterr().err
    assert "skipped for custom --lock-path" in err_out

    # (c) Generic FAST_SILICON_GPU_LOCK_HELD=1 (e.g. M5 lock held by parent fast-worker GPU job)
    #     also bypasses delegation on default --lock-path even when FAST_WORKER_DELEGATE is unset.
    monkeypatch.delenv("FAST_WORKER_DELEGATE", raising=False)
    monkeypatch.setenv("FAST_SILICON_GPU_LOCK_HELD", "1")
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    marker_c = tmp_path / "m5_nested_ran.txt"
    rc_c = gq_mod.main(
        [
            "run",
            "--est-sec",
            "5",
            "--lock-path",
            str(fake_default_lock),
            "--queue-root",
            str(qroot),
            "--quiet",
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker_c)!r}).write_text('M5_NESTED_OK', encoding='utf-8')",
        ]
    )
    assert rc_c == 0
    assert called == [], f"Expected FAST_SILICON_GPU_LOCK_HELD=1 to bypass delegation, got {called}"
    assert marker_c.read_text(encoding="utf-8") == "M5_NESTED_OK"


def test_fast_worker_delegate_falls_back_cleanly_when_fast_worker_missing_cpu(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import fast_shared.gpu_queue as gq_mod

    # Default (env unset) delegates, and falls back gracefully with a single stderr notice if fast_worker is missing.
    monkeypatch.delenv("FAST_WORKER_DELEGATE", raising=False)
    monkeypatch.setenv("FAST_WORKER_STATE_DIR", str(tmp_path / "fw_state"))
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    # Force `from fast_worker.cli import main` to raise ImportError/ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, "fast_worker.cli", None)

    lock_path = tmp_path / "missing_fw.lock"
    qroot = tmp_path / "missing_fw_q"
    marker = tmp_path / "fallback_ran.txt"

    rc = gq_mod.main(
        [
            "run",
            "--est-sec",
            "5",
            "--lock-path",
            str(lock_path),
            "--queue-root",
            str(qroot),
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker)!r}).write_text('LOCAL_FALLBACK_OK', encoding='utf-8')",
        ]
    )
    assert rc == 0
    assert marker.read_text(encoding="utf-8") == "LOCAL_FALLBACK_OK"
    err_out = capsys.readouterr().err
    assert err_out.count("fast_worker is not installed") == 1


def test_max_wait_sec_zero_disables_starvation_promotion_cpu() -> None:
    """max_wait_sec <= 0.0 must disable cross-priority promotion instead of instant promotion at waited==0."""
    now = 1000.0
    bg_ticket = QueueTicket(
        ticket_id="bg",
        pid=701,
        est_sec=5.0,
        enqueued_at=now,
        priority=10,
        label="bg_p10",
        cmd="",
        state="queued",
    )
    normal_ticket = QueueTicket(
        ticket_id="norm",
        pid=702,
        est_sec=600.0,
        enqueued_at=now,
        priority=0,
        label="norm_p0",
        cmd="",
        state="queued",
    )
    for disabled_val in (0.0, -10.0):
        assert bg_ticket.is_starvation_promoted(now, max_wait_sec=disabled_val) is False
        assert bg_ticket.effective_priority(now, max_wait_sec=disabled_val) == 10
        ordered = sorted(
            [bg_ticket, normal_ticket],
            key=lambda t: t.sort_key(now, max_wait_sec=disabled_val),
        )
        assert [t.label for t in ordered] == ["norm_p0", "bg_p10"]


def test_m5_nested_lock_preserves_held_path_and_exports_generic_flag_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    """Nested default-lock calls under an M5 ancestor lock inherit cleanly without clobbering HELD_PATH."""
    import fast_shared.gpu_queue as gq_mod

    m4_default = tmp_path / "m4_gpu_validation.lock"
    m5_lock = tmp_path / "m5_gpu_validation.lock"
    qroot = tmp_path / "m5_nested_q"
    monkeypatch.setattr(gq_mod, "DEFAULT_LOCK_PATH", str(m4_default))
    monkeypatch.delenv("FAST_WORKER_DELEGATE", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)

    # 1. Standalone acquisition exports FAST_SILICON_GPU_LOCK_HELD="1" and restores cleanly on exit.
    with gpu_queue_lock(est_sec=5.0, label="m5_outer", lock_path=m5_lock, queue_root=qroot) as tk:
        assert tk.state == "running"
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH") == os.path.realpath(str(m5_lock))
        assert os.environ.get("M4_GPU_LOCK_HELD") is None

        # Even if another fd holds m4_default right now, nested default-lock call inherits and NEVER blocks
        # or clobbers FAST_SILICON_GPU_LOCK_HELD_PATH!
        busy_m4_fd = os.open(str(m4_default), os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(busy_m4_fd, fcntl.LOCK_EX)
        try:
            with gpu_queue_lock(
                est_sec=5.0, label="inner_default", lock_path=m4_default, queue_root=qroot
            ) as inner_tk:
                assert inner_tk.state == "inherited"
                assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
                assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH") == os.path.realpath(
                    str(m5_lock)
                )
                assert os.environ.get("M4_GPU_LOCK_HELD") is None

            # Also verify _run_subcommand preserves FAST_SILICON_GPU_LOCK_HELD_PATH for child processes!
            out_json = tmp_path / "child_env.json"
            rc = gq_mod.main(
                [
                    "run",
                    "--est-sec",
                    "5",
                    "--lock-path",
                    str(m4_default),
                    "--queue-root",
                    str(qroot),
                    "--quiet",
                    "--",
                    sys.executable,
                    "-c",
                    (
                        "import json, os; from pathlib import Path; "
                        f"Path({str(out_json)!r}).write_text(json.dumps({{"
                        "'held': os.environ.get('FAST_SILICON_GPU_LOCK_HELD'), "
                        "'held_path': os.environ.get('FAST_SILICON_GPU_LOCK_HELD_PATH'), "
                        "'m4_held': os.environ.get('M4_GPU_LOCK_HELD')"
                        "}), encoding='utf-8')"
                    ),
                ]
            )
            assert rc == 0
            child_snap = json.loads(out_json.read_text(encoding="utf-8"))
            assert child_snap["held"] == "1"
            assert child_snap["held_path"] == os.path.realpath(str(m5_lock))
            assert child_snap["m4_held"] is None
        finally:
            fcntl.flock(busy_m4_fd, fcntl.LOCK_UN)
            os.close(busy_m4_fd)

    # Environment restored cleanly after outer lock exits.
    assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") is None
    assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH") is None
    assert os.environ.get("M4_GPU_LOCK_HELD") is None


def test_fast_worker_delegate_startup_failure_and_status_fallback_cpu(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """run falls back to standalone queue on daemon startup error; implicit status falls back when daemon absent."""
    import fast_shared.gpu_queue as gq_mod
    import fast_worker.cli as fw_cli_mod
    import fast_worker.client as fw_client_mod

    default_lock = tmp_path / "fallback_m4.lock"
    qroot = tmp_path / "fallback_q"
    monkeypatch.setattr(gq_mod, "DEFAULT_LOCK_PATH", str(default_lock))
    monkeypatch.delenv("FAST_WORKER_DELEGATE", raising=False)
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_STATE_DIR", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)

    fw_calls: list[list[str]] = []
    monkeypatch.setattr(fw_cli_mod, "main", lambda argv=None: (fw_calls.append(list(argv or ())), 99)[1])

    # 1. Daemon startup error (CoordinatorStartupError / ClientConfigError / OSError) falls back to standalone run!
    for exc_factory in (
        lambda: fw_client_mod.CoordinatorStartupError("socket bind failed"),
        lambda: fw_client_mod.CoordinatorUnreachableError("connection refused"),
        lambda: fw_client_mod.ClientConfigError("bad token"),
        lambda: OSError("permission denied"),
    ):
        def _boom(**_kwargs):
            raise exc_factory()

        monkeypatch.setattr(fw_client_mod, "connect_or_autostart", _boom)
        marker = tmp_path / f"fb_{len(fw_calls)}_{time.time_ns()}.txt"
        rc = gq_mod.main(
            [
                "run",
                "--est-sec",
                "5",
                "--lock-path",
                str(default_lock),
                "--queue-root",
                str(qroot),
                "--",
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).write_text('FALLBACK_OK', encoding='utf-8')",
            ]
        )
        assert rc == 0
        assert marker.read_text(encoding="utf-8") == "FALLBACK_OK"
        assert fw_calls == []
        err_text = capsys.readouterr().err
        assert err_text.count("falling back to standalone fast-gpu-queue") == 1

    # 2. Implicit status (FAST_WORKER_DELEGATE unset) falls back to standalone status when daemon is NOT running.
    monkeypatch.setattr(fw_client_mod, "connect_or_autostart", lambda **kwargs: None)
    capsys.readouterr()
    rc_stat = gq_mod.main(
        [
            "status",
            "--lock-path",
            str(default_lock),
            "--queue-root",
            str(qroot),
            "--json",
        ]
    )
    assert rc_stat == 0
    assert fw_calls == []
    parsed_stat = json.loads(capsys.readouterr().out)
    assert parsed_stat["lock_path"] == str(default_lock)
    assert parsed_stat["running"] == []

    # 3. Implicit status ALSO falls back if client.health() raises CoordinatorUnreachableError.
    class _UnhealthyClient:
        def health(self):
            raise fw_client_mod.CoordinatorUnreachableError("stale socket")

    monkeypatch.setattr(fw_client_mod, "connect_or_autostart", lambda **kwargs: _UnhealthyClient())
    rc_stat2 = gq_mod.main(
        [
            "status",
            "--lock-path",
            str(default_lock),
            "--queue-root",
            str(qroot),
            "--json",
        ]
    )
    assert rc_stat2 == 0
    assert fw_calls == []
    assert json.loads(capsys.readouterr().out)["lock_path"] == str(default_lock)

    # 4. Explicit FAST_WORKER_DELEGATE=1 delegates status directly to fw_main even when daemon absent.
    monkeypatch.setenv("FAST_WORKER_DELEGATE", "1")
    monkeypatch.setattr(fw_client_mod, "connect_or_autostart", lambda **kwargs: None)
    rc_forced = gq_mod.main(["status", "--lock-path", str(default_lock), "--json"])
    assert rc_forced == 99
    assert fw_calls == [["status", "--json"]]


def test_gpu_queue_delegates_m5_host_default_lock_to_fast_worker_fs_a2g6(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """On M5 hosts, default /tmp/m5_gpu_validation.lock delegates to fast-worker while custom locks still stay local (fs-a2g6)."""
    import fast_shared.gpu_queue as gq_mod
    import fast_worker.cli as fw_cli_mod

    monkeypatch.setattr(gq_mod, "_probe_host_cpu_brand_stdlib", lambda: "Apple M5")
    monkeypatch.setattr(gq_mod, "_INITIAL_DEFAULT_LOCK_PATH", gq_mod.DEFAULT_M5_LOCK_PATH)
    monkeypatch.setattr(gq_mod, "DEFAULT_LOCK_PATH", gq_mod.DEFAULT_M5_LOCK_PATH)
    monkeypatch.delenv("FAST_WORKER_DELEGATE", raising=False)
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_STATE_DIR", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)

    fw_calls: list[list[str]] = []
    monkeypatch.setattr(fw_cli_mod, "main", lambda argv=None: (fw_calls.append(list(argv or ())), 0)[1])

    # 1. Explicit M5 host-default lock path delegates cleanly.
    rc_m5 = gq_mod.main(
        ["run", "--est-sec", "10", "--lock-path", gq_mod.DEFAULT_M5_LOCK_PATH, "--", "echo", "m5"]
    )
    assert rc_m5 == 0
    assert len(fw_calls) == 1
    assert "--" in fw_calls[0] and fw_calls[0][-2:] == ["echo", "m5"]

    # 2. Omitted --lock-path on M5 resolves /tmp/m5_gpu_validation.lock and delegates cleanly.
    rc_omit = gq_mod.main(["run", "--est-sec", "10", "--", "echo", "m5-auto"])
    assert rc_omit == 0
    assert len(fw_calls) == 2

    # 3. Unrelated custom --lock-path STILL skips delegation locally.
    custom_lock = tmp_path / "isolated_m5_custom.lock"
    qroot = tmp_path / "m5_custom_q"
    rc_custom = gq_mod.main(
        [
            "run",
            "--est-sec",
            "5",
            "--lock-path",
            str(custom_lock),
            "--queue-root",
            str(qroot),
            "--",
            sys.executable,
            "-c",
            "print('custom-ok')",
        ]
    )
    assert rc_custom == 0
    assert len(fw_calls) == 2
    assert "skipped for custom --lock-path" in capsys.readouterr().err

