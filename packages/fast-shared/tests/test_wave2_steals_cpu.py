"""CPU-only unit tests for Wave-2 steals: `fs-wvqg` (`fast-ir-guard` + post-lock swap) & `fs-noar`."""

from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from fast_shared.bench import (
    InsufficientUmaHeadroomError,
    check_uma_headroom,
    locked_swap_window,
    optional_locked_swap_window,
    read_host_free_mem_gib,
    read_host_swap_used_mib,
)
from fast_shared.grammar import compute_loop_breaker_penalties, is_repeat_loop_abort
from fast_shared.ir_dtype_guard import check_mlx_source


def test_ir_guard_catches_small_metal_buf_const_device_ptr() -> None:
    bad_src = """
import mlx.core as mx
k = mx.fast.metal_kernel(
    name="bad_k",
    input_names=["x", "w_q4"],
    output_names=["out"],
    source="const device uint* p = w_q4 + 0; out[0] = bfloat(p[0]);",
)
def run(x):
    dummy = mx.zeros((1,), dtype=mx.uint32)
    return k(inputs=[x, dummy], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.bfloat16])[0]
"""
    rep = check_mlx_source(bad_src, filename="bad_metal.py")
    assert any(f.rule_id == "MLX_METAL_SMALL_BUF_DEVICE_PTR" for f in rep.errors)

    good_src = """
import mlx.core as mx
k = mx.fast.metal_kernel(
    name="good_k",
    input_names=["x", "w_q4"],
    output_names=["out"],
    source="out[0] = bfloat(w_q4[0]);",
)
def run(x):
    dummy = mx.zeros((1,), dtype=mx.uint32)
    return k(inputs=[x, dummy], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.bfloat16])[0]
"""
    rep_ok = check_mlx_source(good_src, filename="good_metal.py")
    assert not any(f.rule_id == "MLX_METAL_SMALL_BUF_DEVICE_PTR" for f in rep_ok.findings)


def test_ir_guard_catches_unchained_loop_dce_and_allows_chained() -> None:
    bad_bench = """
import mlx.core as mx
def bench(x):
    for _ in range(32):
        o = mx.add(x, x)
    mx.eval(o)
"""
    rep = check_mlx_source(bad_bench, filename="bench_bad.py")
    assert any(f.rule_id == "MLX_BENCH_UNCHAINED_LOOP_DCE" for f in rep.warnings)

    good_chained = """
import mlx.core as mx
def bench(x):
    o = x
    for _ in range(32):
        o = mx.add(o, x)
    mx.eval(o)
"""
    rep_ok = check_mlx_source(good_chained, filename="bench_good.py")
    assert not any(f.rule_id == "MLX_BENCH_UNCHAINED_LOOP_DCE" for f in rep_ok.findings)

    good_collect = """
import mlx.core as mx
def bench(x):
    outs = []
    for _ in range(32):
        o = mx.add(x, x)
        outs.append(o)
    mx.eval(*outs)
"""
    rep_ok2 = check_mlx_source(good_collect, filename="bench_good2.py")
    assert not any(f.rule_id == "MLX_BENCH_UNCHAINED_LOOP_DCE" for f in rep_ok2.findings)


def test_locked_swap_window_samples_after_lock_acquire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.bench as bench_mod

    # Real macOS probe succeeds without raising and returns a non-negative float.
    real_swap = read_host_swap_used_mib()
    assert isinstance(real_swap, float) and real_swap >= 0.0

    lock_file = tmp_path / "test.lock"
    # [pre-lock, post-lock start, live snapshot inside block, final exit]
    swap_vals = [1000.0, 2500.0, 2625.5, 2400.0]

    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: swap_vals.pop(0))
    # First call is pre-lock (simulating another process raising swap while holding lock)
    assert bench_mod.read_host_swap_used_mib() == 1000.0
    with locked_swap_window(lock_file, label="unit") as info:
        time.sleep(0.01)
        # fs-mdwd: in-block .snapshot() must capture live hold_s > 0 and live swap_delta_mib (never silent 0.0!)
        mid = info.snapshot()
        assert mid["finalized"] is False
        assert mid["swap_start_mib"] == 2500.0
        assert mid["swap_end_mib"] == 2625.5
        assert mid["swap_delta_mib"] == 125.5
        assert mid["hold_s"] >= 0.005
    assert info["finalized"] is True
    assert info["swap_start_mib"] == 2500.0
    assert info["swap_end_mib"] == 2400.0
    assert info["swap_delta_mib"] == -100.0
    assert info["hold_s"] >= 0.005
    # Subsequent snapshot/finalize calls after __exit__ are idempotent and do not re-sample
    assert info.snapshot()["swap_end_mib"] == 2400.0
    assert info.finalize()["swap_delta_mib"] == -100.0


def test_locked_swap_window_excludes_pre_lock_ambient_swap_under_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fs-1u5t(a): Wait-time host swap spike (+2,617 MiB) while blocked on flock is strictly excluded."""
    import fast_shared.bench as bench_mod

    lock_file = tmp_path / "ambient_swap.lock"
    state = {"swap_mib": 1000.0}
    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: state["swap_mib"])

    holder_locked = threading.Event()
    waiter_started = threading.Event()
    holder_release = threading.Event()

    def _holder() -> None:
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            holder_locked.set()
            assert waiter_started.wait(timeout=5.0)
            time.sleep(0.03)
            # Simulate competing multi-GB process spiking host swap by +2,617 MiB before releasing lock.
            state["swap_mib"] = 3617.0
            holder_release.set()
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    t = threading.Thread(target=_holder)
    t.start()
    try:
        assert holder_locked.wait(timeout=5.0)
        waiter_started.set()
        with locked_swap_window(lock_file, label="active_run") as info:
            assert holder_release.is_set()
            assert info["swap_start_mib"] == 3617.0
            # Simulate active run reclaiming 486.6 MiB swap during its own window.
            state["swap_mib"] = 3130.4
            time.sleep(0.01)
            live = json.loads(json.dumps(info))
            assert live["swap_start_mib"] == 3617.0
            assert live["swap_delta_mib"] == -486.6
            assert live["hold_s"] >= 0.005
    finally:
        t.join(timeout=5.0)

    assert info["finalized"] is True
    assert info["wait_s"] >= 0.02
    assert info["swap_start_mib"] == 3617.0
    assert info["swap_end_mib"] == 3130.4
    assert info["swap_delta_mib"] == -486.6


def test_swap_window_info_auto_refreshes_on_all_in_block_serializations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fs-1u5t(b): json.dumps(info), dict(info), {**info}, copy(), snapshot(), and live keys never emit stale 0.0/0.0."""
    import fast_shared.bench as bench_mod

    lock_file = tmp_path / "serialize.lock"
    calls = {"n": 0}
    # Deterministic increasing swap readings: start=1000.0, then +10.0 per sample
    def _next_swap() -> float:
        val = 1000.0 + calls["n"] * 10.0
        calls["n"] += 1
        return val

    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", _next_swap)

    with locked_swap_window(lock_file, label="ser") as info:
        assert calls["n"] == 1  # post-lock baseline only
        time.sleep(0.01)

        # 1. Direct json.dumps(info) refreshes once
        c_before = calls["n"]
        j1 = json.loads(json.dumps(info))
        assert calls["n"] == c_before + 1
        assert j1["finalized"] is False
        assert j1["hold_s"] >= 0.005
        assert j1["swap_delta_mib"] == 10.0

        # 2. Nested json.dumps({"swap": info}) refreshes once
        c_before = calls["n"]
        j2 = json.loads(json.dumps({"swap": info}))["swap"]
        assert calls["n"] == c_before + 1
        assert j2["swap_delta_mib"] == 20.0
        assert j2["hold_s"] >= 0.005

        # 3. dict(info) refreshes atomically in ONE sample (not once per key!)
        c_before = calls["n"]
        d1 = dict(info)
        assert calls["n"] == c_before + 1
        assert d1["swap_end_mib"] == 1030.0
        assert d1["swap_delta_mib"] == 30.0
        assert d1["hold_s"] >= 0.005

        # 4. Dict unpack {**info} and copy/deepcopy/union refresh once
        c_before = calls["n"]
        d2 = {**info}
        assert calls["n"] == c_before + 1
        assert d2["swap_delta_mib"] == 40.0

        c_before = calls["n"]
        d3 = copy.copy(info)
        assert calls["n"] == c_before + 1
        assert type(d3) is dict and d3["swap_delta_mib"] == 50.0

        c_before = calls["n"]
        d4 = info.snapshot()
        assert calls["n"] == c_before + 1
        assert type(d4) is dict and d4["swap_delta_mib"] == 60.0

        c_before = calls["n"]
        d5 = info | {"extra": True}
        assert calls["n"] == c_before + 1
        assert d5["extra"] is True and d5["swap_delta_mib"] == 70.0

        # 5. Direct live-key access refreshes, static key does not waste a syscall
        c_before = calls["n"]
        assert info["label"] == "ser"
        assert calls["n"] == c_before
        assert info["swap_delta_mib"] == 80.0
        assert calls["n"] == c_before + 1
        assert info.get("swap_delta_mib") == 90.0
        assert calls["n"] == c_before + 2

    # Exit finalize() performs exactly 1 final sample (100.0 delta), then freezes forever
    final_calls = calls["n"]
    assert info["finalized"] is True
    assert info["swap_delta_mib"] == 100.0
    assert json.loads(json.dumps(info))["swap_delta_mib"] == 100.0
    assert dict(info)["swap_delta_mib"] == 100.0
    assert info.snapshot()["swap_delta_mib"] == 100.0
    assert calls["n"] == final_calls


def test_min_free_mem_gib_headroom_guard_and_zero_overhead_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fs-1u5t(c): min_free_mem_gib guards post-lock UMA headroom, releases lock on fail, and has 0 overhead when None."""
    import fast_shared.bench as bench_mod

    # 1. Zero overhead when min_free_mem_gib is None: free-mem probe must NEVER be called.
    monkeypatch.setattr(
        bench_mod,
        "read_host_free_mem_gib",
        lambda: (_ for _ in ()).throw(AssertionError("read_host_free_mem_gib must not run when min_free_mem_gib=None")),
    )
    lock_none = tmp_path / "no_headroom.lock"
    with locked_swap_window(lock_none, label="no_guard") as info_none:
        assert "min_free_mem_gib" not in info_none
        assert "free_mem_gib_start" not in info_none

    with optional_locked_swap_window(None, label="opt_none") as opt_info:
        assert opt_info is None

    # 2. Invalid min_free_mem_gib raises ValueError BEFORE creating/locking lock_path.
    bad_lock = tmp_path / "never_created.lock"
    for bad_val in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_free_mem_gib"):
            with locked_swap_window(bad_lock, min_free_mem_gib=bad_val):
                pass
    assert not bad_lock.exists()

    # 3. Insufficient UMA headroom raises actionable InsufficientUmaHeadroomError AND unlocks the lock file!
    lock_fail = tmp_path / "low_mem.lock"
    with pytest.raises(InsufficientUmaHeadroomError) as exc_info:
        with locked_swap_window(
            lock_fail,
            label="qwen4_pack",
            min_free_mem_gib=12.0,
            free_mem_reader=lambda: 4.75,
        ):
            raise AssertionError("body must not execute when UMA headroom is insufficient")
    err = exc_info.value
    assert err.available_gib == pytest.approx(4.75)
    assert err.required_gib == pytest.approx(12.0)
    assert err.label == "qwen4_pack"
    msg = str(err)
    assert "4.75 GiB" in msg and "12.00 GiB" in msg
    assert "fast-bench-check" in msg and "--min-free-mem-gib" in msg

    # Verify lock was cleanly released after headroom rejection (non-blocking lock succeeds immediately).
    fd = os.open(str(lock_fail), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    # 4. Sufficient UMA headroom passes and records min_free_mem_gib + free_mem_gib_start.
    lock_ok = tmp_path / "ok_mem.lock"
    with locked_swap_window(
        lock_ok,
        label="eval_ok",
        min_free_mem_gib=8.0,
        free_mem_reader=lambda: 14.25,
    ) as info_ok:
        assert info_ok["min_free_mem_gib"] == 8.0
        assert info_ok["free_mem_gib_start"] == 14.25

    # 5. Post-lock ordering: waiter sees RAM freed by prior lock holder once lock is released.
    lock_post = tmp_path / "post_lock_headroom.lock"
    mem_state = {"avail": 2.5}
    holder_ready = threading.Event()
    waiter_go = threading.Event()

    def _prior_holder() -> None:
        hfd = os.open(str(lock_post), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(hfd, fcntl.LOCK_EX)
            holder_ready.set()
            assert waiter_go.wait(timeout=5.0)
            time.sleep(0.03)
            # Prior holder finishes and releases 14 GiB of RAM before unlocking.
            mem_state["avail"] = 16.5
        finally:
            fcntl.flock(hfd, fcntl.LOCK_UN)
            os.close(hfd)

    th = threading.Thread(target=_prior_holder)
    th.start()
    try:
        assert holder_ready.wait(timeout=5.0)
        waiter_go.set()
        with locked_swap_window(
            lock_post,
            label="after_holder",
            min_free_mem_gib=10.0,
            free_mem_reader=lambda: mem_state["avail"],
        ) as info_post:
            assert info_post["free_mem_gib_start"] == 16.5
            assert info_post["wait_s"] >= 0.02
    finally:
        th.join(timeout=5.0)

    # 6. Unavailable probe (None) degrades gracefully without raising.
    assert check_uma_headroom(10.0, reader=lambda: None) is None


def test_locked_swap_window_multiprocess_serialization(tmp_path: Path) -> None:
    """fs-1u5t(d): Concurrent multi-process callers serialize strictly on tmp_path / 'test.lock'."""
    lock_file = tmp_path / "test.lock"
    events_file = tmp_path / "events.jsonl"
    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{src_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root

    worker_code = (
        "import json, os, pathlib, sys, time\n"
        "from fast_shared.bench import locked_swap_window\n"
        "lock_path, out_path, ready_file, worker_id = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n"
        "pathlib.Path(ready_file).write_text(str(os.getpid()), encoding='utf-8')\n"
        "with locked_swap_window(lock_path, label=f'mp_{worker_id}') as info:\n"
        "    t_enter = time.monotonic()\n"
        "    time.sleep(0.06)\n"
        "    in_block = json.loads(json.dumps(info))\n"
        "    t_exit = time.monotonic()\n"
        "rec = {'id': worker_id, 'pid': os.getpid(), 'enter': t_enter, 'exit': t_exit, "
        "'in_block_hold_s': in_block['hold_s'], 'final': dict(info)}\n"
        "with open(out_path, 'a', encoding='utf-8') as fp:\n"
        "    fp.write(json.dumps(rec) + '\\n')\n"
    )

    # Hold lock in parent while all 3 child processes start up & import bench, then release simultaneously
    # so all 3 OS processes contend deterministically on the exact same flock without startup-time races.
    parent_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
    procs: list[subprocess.Popen[str]] = []
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        ready_files = [ready_dir / f"w_{i}.ready" for i in range(3)]
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code, str(lock_file), str(events_file), str(ready_files[i]), str(i)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for i in range(3)
        ]
        deadline = time.monotonic() + 15.0
        while not all(rf.exists() for rf in ready_files):
            assert time.monotonic() < deadline, "Timed out waiting for worker subprocesses to reach lock barrier"
            time.sleep(0.01)
        # Hold briefly after all 3 workers signaled ready so all 3 are queued inside flock(LOCK_EX).
        time.sleep(0.05)
    finally:
        fcntl.flock(parent_fd, fcntl.LOCK_UN)
        os.close(parent_fd)

    for proc in procs:
        out, err = proc.communicate(timeout=20.0)
        assert proc.returncode == 0, f"worker failed rc={proc.returncode} out={out} err={err}"

    records = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 3
    records.sort(key=lambda r: float(r["enter"]))
    # Strictly non-overlapping critical sections across OS processes
    for prev_r, cur_r in zip(records, records[1:]):
        assert prev_r["exit"] <= cur_r["enter"] + 1e-4, f"Overlap detected: {prev_r} vs {cur_r}"
    # Every worker saw live non-zero hold_s inside the block AND finalized after exit
    for r in records:
        assert r["in_block_hold_s"] >= 0.04
        assert r["final"]["finalized"] is True
        assert r["final"]["hold_s"] >= 0.04
    # All 3 workers waited on the barrier, and at least 2 waited behind earlier child holders (>= 0.08s)
    assert all(float(r["final"]["wait_s"]) >= 0.03 for r in records)
    assert sum(1 for r in records if float(r["final"]["wait_s"]) >= 0.08) >= 2


def test_is_repeat_loop_abort_and_structural_penalty_exemption() -> None:
    # Back-to-back cycle x5 aborts; x4 does not
    cyc = [11, 12, 13, 14]
    assert not is_repeat_loop_abort(cyc * 4, min_consecutive_4gram=5)
    assert is_repeat_loop_abort(cyc * 5, min_consecutive_4gram=5)

    # Non-consecutive LaTeX motifs spared by both is_repeat_loop_abort and compute_loop_breaker_penalties
    toks = {1: "\\frac", 2: "{1}{", 3: "} + ", 10: "2", 11: "4", 12: "8", 13: "16", 14: "32", 15: "64"}
    seq = []
    for d in (10, 11, 12, 13, 14, 15):
        seq.extend([1, 2, d, 3])
    dec = lambda ids: "".join(toks.get(int(i), "?") for i in ids)
    assert not is_repeat_loop_abort(seq, decode_fn=dec)
    assert compute_loop_breaker_penalties(seq[:-1], decode_fn=dec) == {}
