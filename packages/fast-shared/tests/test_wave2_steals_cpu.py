"""CPU-only unit tests for Wave-2 steals: `fs-wvqg` (`fast-ir-guard` + post-lock swap) & `fs-noar`."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from fast_shared.bench import locked_swap_window, read_host_swap_used_mib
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
