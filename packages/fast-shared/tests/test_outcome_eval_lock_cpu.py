"""Focused CPU-only unit tests for `fs-1u5t` opt-in `--lock-path` & `--min-free-mem-gib` in `scripts/benchmark_outcomes.py`."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "benchmark_outcomes.py"


def _load_outcomes_module(name: str) -> Any:
    if not _SCRIPT_PATH.is_file():
        pytest.skip("scripts/benchmark_outcomes.py not present in standalone package mirror")
    spec = importlib.util.spec_from_file_location(name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _dummy_ok_record(out: Any) -> dict[str, Any]:
    return out._build_record(
        package="fast-pplx",
        category=1,
        config_label="gpu",
        benchmark="retrieval",
        valid_flags=[True, True],
        item_scores=[0.85, 0.85],
        wall_sec=1.0,
        diagnostics={},
        memory_4bucket_gb={"combined_with_model_mapped_gb": 1.0},
        sub_benchmarks={},
        host_mem_gb=48.0,
    )


def test_outcome_eval_cli_default_preserves_zero_headroom_overhead_cpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Omitting --lock-path and --min-free-mem-gib preserves default _hw_lock() contract with zero headroom probes."""
    import fast_shared.bench as bench_mod

    out = _load_outcomes_module("test_fs1u5t_outcomes_default")
    monkeypatch.setattr(
        bench_mod,
        "read_host_free_mem_gib",
        lambda: (_ for _ in ()).throw(AssertionError("must not probe UMA headroom when --min-free-mem-gib is omitted")),
    )
    hw_lock_called = {"n": 0}

    def _null_spy():
        hw_lock_called["n"] += 1
        return out._null_ctx()

    monkeypatch.setattr(out, "_hw_lock", _null_spy)
    monkeypatch.setattr(out, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(out, "_spawn_isolated_worker", lambda **_kw: [_dummy_ok_record(out)])

    rc = out.main(["run", "--packages", "fast-pplx", "--allow-contended"])
    _ = capsys.readouterr()
    assert rc == 0
    assert hw_lock_called["n"] == 1


def test_outcome_eval_cli_opt_in_lock_path_emits_post_lock_telemetry_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Opt-in --lock-path uses tmp_path lock via locked_swap_window, propagates M4_GPU_LOCK_HELD, and logs lock_telemetry."""
    import fast_shared.bench as bench_mod

    out = _load_outcomes_module("test_fs1u5t_outcomes_lock")
    lock_file = tmp_path / "test.lock"
    json_out = tmp_path / "outcomes.json"

    # Zero headroom probe when --min-free-mem-gib is omitted
    monkeypatch.setattr(
        bench_mod,
        "read_host_free_mem_gib",
        lambda: (_ for _ in ()).throw(AssertionError("must not probe UMA headroom when --min-free-mem-gib is omitted")),
    )
    swap_vals = [1200.0, 1245.5]
    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: swap_vals.pop(0))
    monkeypatch.setattr(out, "check_system_quiescence", lambda: [])

    seen_lock_held: list[str | None] = []
    seen_flock_busy: list[bool] = []

    def _fake_worker(**_kw: Any) -> list[dict[str, Any]]:
        seen_lock_held.append(os.environ.get("M4_GPU_LOCK_HELD"))
        # Confirm lock_file is actually exclusively held during worker execution
        fd = os.open(str(lock_file), os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen_flock_busy.append(False)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                seen_flock_busy.append(True)
        finally:
            os.close(fd)
        time.sleep(0.01)
        return [_dummy_ok_record(out)]

    monkeypatch.setattr(out, "_spawn_isolated_worker", _fake_worker)
    prev_held = os.environ.get("M4_GPU_LOCK_HELD")
    rc = out.main(
        [
            "run",
            "--packages",
            "fast-pplx",
            "--allow-contended",
            "--lock-path",
            str(lock_file),
            "--json-out",
            str(json_out),
        ]
    )
    _ = capsys.readouterr()
    assert rc == 0
    assert seen_lock_held == ["1"]
    assert seen_flock_busy == [True]
    assert os.environ.get("M4_GPU_LOCK_HELD") == prev_held

    doc = json.loads(json_out.read_text(encoding="utf-8"))
    lt = doc["lock_telemetry"]
    assert lt["label"] == "benchmark_outcomes"
    assert lt["lock_path"] == str(lock_file)
    assert lt["finalized"] is True
    assert lt["hold_s"] >= 0.005
    assert lt["swap_start_mib"] == 1200.0
    assert lt["swap_end_mib"] == 1245.5
    assert lt["swap_delta_mib"] == 45.5


def test_outcome_eval_cli_min_free_mem_gib_guard_blocks_before_worker_spawn_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--min-free-mem-gib aborts cleanly (exit 2) with actionable stderr before spawning any worker, and unlocks."""
    import fast_shared.bench as bench_mod

    out = _load_outcomes_module("test_fs1u5t_outcomes_guard")
    lock_file = tmp_path / "guard.lock"
    spawn_called = {"n": 0}

    def _never_spawn(**_kw: Any) -> list[dict[str, Any]]:
        spawn_called["n"] += 1
        return [_dummy_ok_record(out)]

    monkeypatch.setattr(bench_mod, "read_host_free_mem_gib", lambda: 6.25)
    monkeypatch.setattr(out, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(out, "_spawn_isolated_worker", _never_spawn)

    # 1. Insufficient RAM -> exit 2, 0 workers spawned, actionable error, lock released
    rc_fail = out.main(
        [
            "run",
            "--packages",
            "fast-pplx",
            "--allow-contended",
            "--lock-path",
            str(lock_file),
            "--min-free-mem-gib",
            "12.0",
        ]
    )
    cap = capsys.readouterr()
    assert rc_fail == 2
    assert spawn_called["n"] == 0
    assert "UMA HEADROOM GUARD FAILED" in cap.err
    assert "6.25 GiB" in cap.err and "12.00 GiB" in cap.err

    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    # 2. Sufficient RAM -> exit 0, worker runs, telemetry includes min_free_mem_gib & free_mem_gib_start
    json_ok = tmp_path / "ok.json"
    rc_ok = out.main(
        [
            "run",
            "--packages",
            "fast-pplx",
            "--allow-contended",
            "--lock-path",
            str(lock_file),
            "--min-free-mem-gib",
            "4.0",
            "--json-out",
            str(json_ok),
        ]
    )
    _ = capsys.readouterr()
    assert rc_ok == 0
    assert spawn_called["n"] == 1
    doc_ok = json.loads(json_ok.read_text(encoding="utf-8"))
    assert doc_ok["lock_telemetry"]["min_free_mem_gib"] == 4.0
    assert doc_ok["lock_telemetry"]["free_mem_gib_start"] == 6.25

    # 3. Dry-run records configured lock_path & min_free_mem_gib without acquiring lock or probing memory
    dry_lock = tmp_path / "dry_never_created.lock"
    rc_dry = out.main(
        [
            "run",
            "--packages",
            "fast-pplx",
            "--dry-run",
            "--lock-path",
            str(dry_lock),
            "--min-free-mem-gib",
            "10.5",
        ]
    )
    dry_out = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert dry_out["lock_path"] == str(dry_lock)
    assert dry_out["min_free_mem_gib"] == 10.5
    assert not dry_lock.exists()

    # 4. Negative --min-free-mem-gib rejected cleanly by argparse
    with pytest.raises(SystemExit) as sysexc:
        out.main(["run", "--packages", "fast-pplx", "--min-free-mem-gib", "-2.0"])
    assert sysexc.value.code == 2
