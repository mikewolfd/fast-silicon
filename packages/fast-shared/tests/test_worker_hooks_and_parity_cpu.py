"""Pure-CPU tests for ``fast_shared.worker_hooks`` (fs-l2nv) and ``fast_worker`` telemetry parity (fs-t1ut)."""

from __future__ import annotations

import ctypes
import math
import platform
import struct
import subprocess
import sys
import time
import types
from typing import Any

import pytest

from fast_shared import worker_hooks as wh


# ---------------------------------------------------------------------------
# Helpers for cross-package telemetry parity checks (fs-t1ut)
# ---------------------------------------------------------------------------


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _assert_telemetry_parity(
    fw_sample: Any,
    agx_result: dict[str, Any] | None,
    ref_swap_mib: float | None,
    *,
    util_tol_pct: float | None = 40.0,
    cltm_tol: float = 0.25,
) -> None:
    """Assert schema & numeric parity between ``fast_worker.telemetry`` and ``fast_shared.agx_telemetry``."""
    # 1. AGX device utilization %: both finite in [0, 100] (and within tolerance when checked), or both None.
    fw_util = fw_sample.agx_device_util_pct
    agx_util = agx_result.get("device_utilization_pct_end") if isinstance(agx_result, dict) else None
    if fw_util is None or agx_util is None:
        assert fw_util is None and agx_util is None, (
            f"AGX util availability mismatch: fast_worker={fw_util!r}, agx_telemetry={agx_util!r}"
        )
    else:
        assert _is_finite_number(fw_util) and 0.0 <= float(fw_util) <= 100.0
        assert _is_finite_number(agx_util) and 0.0 <= float(agx_util) <= 100.0
        if util_tol_pct is not None:
            assert abs(float(fw_util) - float(agx_util)) <= util_tol_pct, (
                f"AGX util delta too wide: fast_worker={fw_util}, agx_telemetry={agx_util}"
            )

    # 2. GPU CLTM clamped fraction: both finite in [0, 1] or both None.
    fw_cltm = fw_sample.gpu_cltm_clamped_frac
    agx_cltm = agx_result.get("cltm_clamped_frac") if isinstance(agx_result, dict) else None
    if fw_cltm is None or agx_cltm is None:
        assert fw_cltm is None and agx_cltm is None, (
            f"GPU CLTM availability mismatch: fast_worker={fw_cltm!r}, agx_telemetry={agx_cltm!r}"
        )
    else:
        assert _is_finite_number(fw_cltm) and 0.0 <= float(fw_cltm) <= 1.0
        assert _is_finite_number(agx_cltm) and 0.0 <= float(agx_cltm) <= 1.0
        assert abs(float(fw_cltm) - float(agx_cltm)) <= cltm_tol, (
            f"GPU CLTM delta too wide: fast_worker={fw_cltm}, agx_telemetry={agx_cltm}"
        )

    # 3. AGX recoveryCount: identical non-negative int when both return non-None.
    fw_rec = fw_sample.agx_recovery_count
    agx_rec = agx_result.get("recovery_count") if isinstance(agx_result, dict) else None
    if fw_rec is not None and agx_rec is not None:
        assert isinstance(fw_rec, int) and not isinstance(fw_rec, bool) and fw_rec >= 0
        assert isinstance(agx_rec, int) and not isinstance(agx_rec, bool) and agx_rec >= 0
        assert fw_rec == agx_rec, f"recovery_count mismatch: fast_worker={fw_rec}, agx_telemetry={agx_rec}"

    # 4. Host swap_used_mib via vm.swapusage: agree within 5% or 256 MiB.
    fw_swap = fw_sample.swap_used_mib
    if fw_swap is not None and ref_swap_mib is not None:
        assert _is_finite_number(fw_swap) and float(fw_swap) >= 0.0
        assert _is_finite_number(ref_swap_mib) and float(ref_swap_mib) >= 0.0
        tol_mib = max(256.0, 0.05 * max(float(fw_swap), float(ref_swap_mib)))
        assert abs(float(fw_swap) - float(ref_swap_mib)) <= tol_mib, (
            f"swap_used_mib mismatch: fast_worker={fw_swap:.2f} MiB vs ref={ref_swap_mib:.2f} MiB "
            f"(tol={tol_mib:.2f} MiB)"
        )


# ---------------------------------------------------------------------------
# Part 1: worker_hooks.py tests (fs-l2nv)
# ---------------------------------------------------------------------------


def test_worker_hooks_bare_import_zero_mlx_cpu() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, pathlib, sys\n"
                "import fast_shared.worker_hooks as wh\n"
                "for mod in ('mlx', 'torch', 'transformers'):\n"
                "    assert mod not in sys.modules, f'{mod} imported by fast_shared.worker_hooks'\n"
                "assert wh.DVFS_PREWARM_ENV == 'FAST_WORKER_DVFS_PREWARM'\n"
                "assert wh.SAFE_WIRED_LIMIT_BYTES_ENV == 'FAST_WORKER_SAFE_WIRED_LIMIT_BYTES'\n"
                "print('OK')\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout

    # Also verify worker_hooks.py itself imports zero third-party packages (including numpy).
    mod_path = wh.__file__
    assert mod_path is not None
    proc_iso = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('_wh_iso', {mod_path!r})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "for pkg in ('mlx', 'torch', 'transformers', 'numpy'):\n"
                "    assert pkg not in sys.modules, f'{pkg} imported by standalone worker_hooks.py'\n"
                "print('ISO_OK')\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ISO_OK" in proc_iso.stdout


def test_dvfs_prewarm_requested_env_edge_cases_cpu() -> None:
    for falsy in (None, "", "   ", "0", "false", "FALSE", "no", "off", "2", "disabled"):
        env = {} if falsy is None else {wh.DVFS_PREWARM_ENV: falsy}
        assert wh.dvfs_prewarm_requested(env) is False, f"Expected False for {falsy!r}"

    for truthy in ("1", "true", "TRUE", "True", " yes ", "on", "ON"):
        assert wh.dvfs_prewarm_requested({wh.DVFS_PREWARM_ENV: truthy}) is True, (
            f"Expected True for {truthy!r}"
        )


def test_safe_wired_limit_bytes_from_env_edge_cases_cpu() -> None:
    for bad in (None, "", "  ", "0", "-1", "-1048576", "12.5", "1e9", "abc", "inf", "nan"):
        env = {} if bad is None else {wh.SAFE_WIRED_LIMIT_BYTES_ENV: bad}
        assert wh.safe_wired_limit_bytes_from_env(env) is None, f"Expected None for {bad!r}"

    assert wh.safe_wired_limit_bytes_from_env({wh.SAFE_WIRED_LIMIT_BYTES_ENV: "1073741824"}) == 1_073_741_824
    assert wh.safe_wired_limit_bytes_from_env({wh.SAFE_WIRED_LIMIT_BYTES_ENV: " 2147483648 "}) == 2_147_483_648
    assert wh.safe_wired_limit_bytes_from_env({wh.SAFE_WIRED_LIMIT_BYTES_ENV: "+4096"}) == 4096


def test_maybe_dvfs_prewarm_disabled_and_invalid_duration_cpu() -> None:
    res_unset = wh.maybe_dvfs_prewarm_from_env(env={})
    assert res_unset == {"ran": False, "reason": "env_not_set"}

    res_off = wh.maybe_dvfs_prewarm_from_env(env={wh.DVFS_PREWARM_ENV: "0"})
    assert res_off == {"ran": False, "reason": "env_not_set"}

    for bad_dur in (0.0, -10.0, float("nan"), float("inf")):
        res = wh.maybe_dvfs_prewarm_from_env(
            duration_ms=bad_dur,
            env={wh.DVFS_PREWARM_ENV: "1"},
        )
        assert res["ran"] is False
        assert res["error"]


def test_maybe_dvfs_prewarm_with_mocked_agx_telemetry_cpu(monkeypatch) -> None:
    calls: list[float] = []

    fake_agx = types.ModuleType("fast_shared.agx_telemetry")

    def _ok_prewarm(duration_ms: float = 15.0) -> bool:
        calls.append(float(duration_ms))
        return True

    fake_agx.gpu_dvfs_prewarm = _ok_prewarm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fast_shared.agx_telemetry", fake_agx)

    res_ok = wh.maybe_dvfs_prewarm_from_env(duration_ms=22.5, env={wh.DVFS_PREWARM_ENV: "true"})
    assert res_ok["ran"] is True
    assert res_ok["backend"] == "agx_telemetry"
    assert res_ok["error"] is None
    assert res_ok["duration_ms"] >= 0.0
    assert calls == [22.5]

    # Return False -> fail-soft ran=False with error message
    fake_agx.gpu_dvfs_prewarm = lambda duration_ms=15.0: False  # type: ignore[attr-defined]
    res_false = wh.maybe_dvfs_prewarm_from_env(duration_ms=15.0, env={wh.DVFS_PREWARM_ENV: "1"})
    assert res_false["ran"] is False
    assert res_false["backend"] == "agx_telemetry"
    assert res_false["error"]

    # Exception -> strictly fail-soft, never raises
    def _boom(_duration_ms: float = 15.0) -> bool:
        raise RuntimeError("agx init failed")

    fake_agx.gpu_dvfs_prewarm = _boom  # type: ignore[attr-defined]
    res_err = wh.maybe_dvfs_prewarm_from_env(duration_ms=15.0, env={wh.DVFS_PREWARM_ENV: "yes"})
    assert res_err["ran"] is False
    assert res_err["backend"] == "agx_telemetry"
    assert "RuntimeError" in str(res_err["error"])


def test_maybe_dvfs_prewarm_mlx_fallback_and_fail_soft_cpu(monkeypatch) -> None:
    # Force agx_telemetry unavailable so fallback path runs.
    monkeypatch.setitem(sys.modules, "fast_shared.agx_telemetry", None)

    # (a) Non-Darwin platform fails soft without touching mlx.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    res_linux = wh.maybe_dvfs_prewarm_from_env(duration_ms=5.0, env={wh.DVFS_PREWARM_ENV: "1"})
    assert res_linux["ran"] is False
    assert res_linux["backend"] == "none"

    # (b) Darwin arm64 with mocked mlx.core executes 4-deep async_eval ring.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")

    stats = {"ones": 0, "matmul": 0, "eval": 0, "async_eval": 0, "sync": 0}
    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.float16 = "float16"  # type: ignore[attr-defined]

    def _ones(shape, dtype=None):
        stats["ones"] += 1
        return ("ones", shape, dtype)

    def _matmul(a, b):
        stats["matmul"] += 1
        return ("matmul", stats["matmul"])

    def _eval(*args):
        stats["eval"] += 1

    def _async_eval(*args):
        stats["async_eval"] += 1

    def _sync():
        stats["sync"] += 1

    fake_core.ones = _ones  # type: ignore[attr-defined]
    fake_core.matmul = _matmul  # type: ignore[attr-defined]
    fake_core.eval = _eval  # type: ignore[attr-defined]
    fake_core.async_eval = _async_eval  # type: ignore[attr-defined]
    fake_core.synchronize = _sync  # type: ignore[attr-defined]
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    res_mlx = wh.maybe_dvfs_prewarm_from_env(duration_ms=2.0, env={wh.DVFS_PREWARM_ENV: "on"})
    assert res_mlx["ran"] is True
    assert res_mlx["backend"] == "mlx_fallback"
    assert res_mlx["error"] is None
    assert stats["ones"] == 2
    assert stats["async_eval"] >= 4
    assert stats["matmul"] >= 4
    assert stats["sync"] >= 1

    # (c) Darwin arm64 when mlx.core raises inside matmul -> strictly fail-soft.
    def _bad_matmul(_a, _b):
        raise RuntimeError("metal command buffer error")

    fake_core.matmul = _bad_matmul  # type: ignore[attr-defined]
    res_fail = wh.maybe_dvfs_prewarm_from_env(duration_ms=2.0, env={wh.DVFS_PREWARM_ENV: "1"})
    assert res_fail["ran"] is False
    assert res_fail["backend"] == "mlx_fallback"
    assert "RuntimeError" in str(res_fail["error"])

    # (d) Darwin arm64 when mlx.core is not importable -> strictly fail-soft.
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    res_missing = wh.maybe_dvfs_prewarm_from_env(duration_ms=2.0, env={wh.DVFS_PREWARM_ENV: "1"})
    assert res_missing["ran"] is False
    assert res_missing["backend"] == "mlx_fallback"
    assert res_missing["error"]


def test_apply_worker_wired_limit_from_env_cpu(monkeypatch) -> None:
    # Unset / invalid env returns None without requiring mlx.
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    assert wh.apply_worker_wired_limit_from_env(env={}) is None
    assert wh.apply_worker_wired_limit_from_env(env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: "0"}) is None
    # Valid env when mlx.core is unavailable fails soft to None.
    assert wh.apply_worker_wired_limit_from_env(env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: "4096"}) is None

    applied: list[int] = []
    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")

    def _set_wired_limit(nbytes: int) -> int:
        applied.append(int(nbytes))
        return 0

    fake_core.set_wired_limit = _set_wired_limit  # type: ignore[attr-defined]
    fake_core.device_info = lambda: {  # type: ignore[attr-defined]
        "memory_size": 24 * 1024**3,
        "max_recommended_working_set_size": 8 * 1024**3,
    }
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    # Below working set cap -> applies exact requested value.
    four_gib = 4 * 1024**3
    got_below = wh.apply_worker_wired_limit_from_env(
        env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(four_gib)}
    )
    assert got_below == four_gib
    assert applied[-1] == four_gib

    # Above working set cap -> clamps to max_recommended_working_set_size.
    sixteen_gib = 16 * 1024**3
    eight_gib = 8 * 1024**3
    got_clamped = wh.apply_worker_wired_limit_from_env(
        env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(sixteen_gib)}
    )
    assert got_clamped == eight_gib
    assert applied[-1] == eight_gib

    # Failing set_wired_limit -> fail-soft returns None.
    def _boom_wired(_nbytes: int) -> int:
        raise RuntimeError("unsupported wired limit")

    fake_core.set_wired_limit = _boom_wired  # type: ignore[attr-defined]
    assert wh.apply_worker_wired_limit_from_env(
        env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(four_gib)}
    ) is None

    # Fallback to mx.metal.set_wired_limit & mx.metal.device_info when top-level attrs absent,
    # and respect mx.metal.is_available() when False or raising.
    metal_applied: list[int] = []
    fake_core_metal = types.ModuleType("mlx.core")
    fake_metal = types.SimpleNamespace(
        is_available=lambda: True,
        set_wired_limit=lambda n: (metal_applied.append(int(n)), 0)[1],
        device_info=lambda: {
            "memory_size": 24 * 1024**3,
            "max_recommended_working_set_size": 6 * 1024**3,
        },
    )
    fake_core_metal.metal = fake_metal  # type: ignore[attr-defined]
    fake_mlx.core = fake_core_metal  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core_metal)

    got_metal = wh.apply_worker_wired_limit_from_env(
        env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(eight_gib)}
    )
    assert got_metal == 6 * 1024**3
    assert metal_applied == [6 * 1024**3]

    # When mx.metal.is_available() is False, return None without invoking set_wired_limit.
    fake_metal.is_available = lambda: False
    assert (
        wh.apply_worker_wired_limit_from_env(
            env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(four_gib)}
        )
        is None
    )
    assert len(metal_applied) == 1

    # When mx.metal.is_available() raises, fail soft and return None.
    def _boom_avail() -> bool:
        raise RuntimeError("no metal")

    fake_metal.is_available = _boom_avail
    assert (
        wh.apply_worker_wired_limit_from_env(
            env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(four_gib)}
        )
        is None
    )
    assert len(metal_applied) == 1


# ---------------------------------------------------------------------------
# Part 2: Cross-package telemetry parity tests (fs-t1ut)
# ---------------------------------------------------------------------------


def test_fast_worker_bare_import_is_pure_stdlib_cpu() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import fast_worker\n"
                "import fast_worker.telemetry\n"
                "for mod in ('mlx', 'numpy', 'fast_shared', 'torch', 'transformers'):\n"
                "    assert mod not in sys.modules, f'fast_worker imported forbidden module {mod}'\n"
                "print('PURE_STDLIB_OK')\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PURE_STDLIB_OK" in proc.stdout


def test_fast_worker_telemetry_probe_host_invariants_cpu() -> None:
    from fast_worker.telemetry import HostBurdenSample, create_telemetry_probe

    probe = create_telemetry_probe(enable_ioreport=True)
    try:
        hw = probe.probe_hardware()
        assert hw.cpu_cores >= 1
        assert hw.os.lower() in ("darwin", "linux", platform.system().lower())

        # Prime delta counters (CPU ticks / IOReport) then take measured sample.
        _ = probe.sample_burden()
        time.sleep(0.03)
        sample = probe.sample_burden()
        assert isinstance(sample, HostBurdenSample)
        assert sample.timestamp > 0.0
        assert sample.sample_ms >= 0.0

        if sample.total_mem_gb is not None:
            assert _is_finite_number(sample.total_mem_gb) and sample.total_mem_gb > 0.0
        if sample.free_uma_gb is not None:
            assert _is_finite_number(sample.free_uma_gb) and sample.free_uma_gb >= 0.0
        if sample.swap_used_mib is not None:
            assert _is_finite_number(sample.swap_used_mib) and sample.swap_used_mib >= 0.0
        if sample.agx_device_util_pct is not None:
            assert _is_finite_number(sample.agx_device_util_pct)
            assert 0.0 <= sample.agx_device_util_pct <= 100.0
        if sample.gpu_cltm_clamped_frac is not None:
            assert _is_finite_number(sample.gpu_cltm_clamped_frac)
            assert 0.0 <= sample.gpu_cltm_clamped_frac <= 1.0
        if sample.agx_recovery_count is not None:
            assert isinstance(sample.agx_recovery_count, int) and sample.agx_recovery_count >= 0

        if sys.platform == "darwin":
            from fast_shared.bench import read_host_swap_used_mib

            assert sample.total_mem_gb is not None and sample.total_mem_gb > 0.0
            assert sample.swap_used_mib is not None and sample.swap_used_mib >= 0.0
            ref_swap = read_host_swap_used_mib()
            tol_mib = max(256.0, 0.05 * max(sample.swap_used_mib, ref_swap))
            assert abs(sample.swap_used_mib - ref_swap) <= tol_mib
    finally:
        close_fn = getattr(probe, "close", None)
        if callable(close_fn):
            close_fn()


def test_cross_package_telemetry_contract_parity_mocked_cpu() -> None:
    """Deterministic schema & unit parity check between fast_worker.telemetry and agx_telemetry contracts."""
    from fast_worker.telemetry import HostBurdenSample, parse_xsw_usage

    # Verify xsw_usage binary struct parsing matches vm.swapusage MiB semantics.
    mib = 1024 * 1024
    raw_xsw = struct.pack("<QQQII", 4096 * mib, 1024 * mib, 1536 * mib, 16384, 1)
    parsed_swap = parse_xsw_usage(raw_xsw)
    assert parsed_swap["swap_total_mib"] == 4096.0
    assert parsed_swap["swap_used_mib"] == 1536.0

    # (a) Matching Apple Silicon active sample passes tight parity tolerances.
    fw_active = HostBurdenSample(
        timestamp=time.time(),
        swap_used_mib=parsed_swap["swap_used_mib"],
        agx_device_util_pct=24.0,
        gpu_cltm_clamped_frac=0.05,
        agx_recovery_count=2,
    )
    agx_active = {
        "available": True,
        "device_utilization_pct_end": 26,
        "cltm_clamped_frac": 0.06,
        "recovery_count": 2,
    }
    _assert_telemetry_parity(fw_active, agx_active, ref_swap_mib=1550.0, util_tol_pct=5.0, cltm_tol=0.05)

    # (b) Graceful Linux / non-Apple Silicon all-None parity passes cleanly.
    fw_none = HostBurdenSample(
        timestamp=time.time(),
        swap_used_mib=0.0,
        agx_device_util_pct=None,
        gpu_cltm_clamped_frac=None,
        agx_recovery_count=None,
    )
    _assert_telemetry_parity(fw_none, None, ref_swap_mib=0.0)

    # (c) Genuine divergence (e.g. recovery_count mismatch or swap drift) is caught.
    bad_agx = dict(agx_active, recovery_count=3)
    with pytest.raises(AssertionError, match="recovery_count mismatch"):
        _assert_telemetry_parity(fw_active, bad_agx, ref_swap_mib=1550.0)

    with pytest.raises(AssertionError, match="swap_used_mib mismatch"):
        _assert_telemetry_parity(fw_active, agx_active, ref_swap_mib=3000.0)


def test_cross_package_live_agx_telemetry_parity_cpu() -> None:
    """Live zero-sudo parity test when fast_shared.agx_telemetry is present in the tree."""
    try:
        import fast_shared.agx_telemetry as agx_mod
    except ImportError:
        pytest.skip("fast_shared.agx_telemetry not present in this tree")

    from fast_shared.bench import read_host_swap_used_mib
    from fast_worker.telemetry import create_telemetry_probe

    probe = create_telemetry_probe(enable_ioreport=True)
    try:
        if sys.platform != "darwin":
            sample = probe.sample_burden()
            assert sample.agx_device_util_pct is None
            assert sample.gpu_cltm_clamped_frac is None
            assert agx_mod.read_agx_performance_stats() is None
            return

        # 1. Live overlapping IOReport + non-destructive channel parity.
        # Note (fs-0a3v): macOS AGXAccelerator.PerformanceStatistics resets its
        # hardware "Device Utilization %" delta window on every IOKit read, so
        # AgxTelemetryWindow.__exit__() clears the counter 0.1 ms before
        # probe.sample_burden() runs (deterministically reading 100% vs 0% under
        # active GPU load). Compare IOReport/recovery/swap live over the exact
        # same 50 ms span, then verify exact 0% PerformanceStatistics parity
        # below against a single frozen live CFDictionary snapshot.
        last_err: AssertionError | None = None
        for _ in range(5):
            # Prime probe right before opening AgxTelemetryWindow so both
            # independent IOReport subscriptions span the same 50 ms window.
            _ = probe.sample_burden()
            with agx_mod.AgxTelemetryWindow(include_perf_stats=True) as win:
                time.sleep(0.05)
            fw_sample = probe.sample_burden()
            ref_swap_mib = read_host_swap_used_mib()
            try:
                _assert_telemetry_parity(
                    fw_sample,
                    win.result,
                    ref_swap_mib,
                    util_tol_pct=None,
                    cltm_tol=0.25,
                )
                last_err = None
                break
            except AssertionError as exc:
                last_err = exc
        if last_err is not None:
            raise last_err

        # 2. Exact PerformanceStatistics parity on a single frozen live kernel
        # CFDictionary snapshot (immune to destructive reset-on-read regardless
        # of whether the GPU is idle at 0% or saturated at 100%).
        agx_handle = agx_mod._get_native_handle()
        orig_fw_iokit = getattr(probe, "_iokit", None)
        fw_cf = getattr(probe, "_cf", None)
        fw_agx_svc = getattr(probe, "_agx_svc", 0)
        fw_k_perf = getattr(probe, "_cf_keys", {}).get("PerformanceStatistics", 0)
        if agx_handle is not None and orig_fw_iokit and fw_cf and fw_agx_svc and fw_k_perf:
            fw_cf.CFRetain.argtypes = [ctypes.c_void_p]
            fw_cf.CFRetain.restype = ctypes.c_void_p
            frozen_prop = orig_fw_iokit.IORegistryEntryCreateCFProperty(
                fw_agx_svc, fw_k_perf, None, 0
            )
            assert frozen_prop, "Expected live AGXAccelerator PerformanceStatistics CFDictionary"

            class _FrozenPerfIOKit:
                def __init__(self, inner: Any, cf_lib: Any, prop_ptr: int) -> None:
                    self._inner = inner
                    self._cf = cf_lib
                    self._prop = prop_ptr

                def IORegistryEntryCreateCFProperty(
                    self, _svc: int, _key: Any, _alloc: Any, _opts: int
                ) -> int:
                    return int(self._cf.CFRetain(self._prop))

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._inner, name)

            orig_agx_iokit = agx_handle.iokit
            try:
                with agx_mod._STATE_LOCK:
                    probe._iokit = _FrozenPerfIOKit(orig_fw_iokit, fw_cf, frozen_prop)
                    agx_handle.iokit = _FrozenPerfIOKit(orig_agx_iokit, fw_cf, frozen_prop)
                    fw_dev_u, fw_ren_u, fw_alloc_gb, fw_in_use_gb, fw_rec = (
                        probe._read_agx_perf_stats()
                    )
                    agx_perf = agx_handle.read_agx_perf_stats()
            finally:
                probe._iokit = orig_fw_iokit
                agx_handle.iokit = orig_agx_iokit
                fw_cf.CFRelease(frozen_prop)

            assert agx_perf is not None
            if agx_perf["device_utilization_pct"] is None:
                assert fw_dev_u is None
            else:
                assert fw_dev_u == float(agx_perf["device_utilization_pct"])
            if agx_perf["renderer_utilization_pct"] is None:
                assert fw_ren_u is None
            else:
                assert fw_ren_u == float(agx_perf["renderer_utilization_pct"])
            if agx_perf["alloc_system_memory_bytes"] is None:
                assert fw_alloc_gb is None
            else:
                assert fw_alloc_gb == round(
                    float(agx_perf["alloc_system_memory_bytes"]) / (1024.0**3), 3
                )
            if agx_perf["in_use_system_memory_bytes"] is None:
                assert fw_in_use_gb is None
            else:
                assert fw_in_use_gb == round(
                    float(agx_perf["in_use_system_memory_bytes"]) / (1024.0**3), 3
                )
            assert fw_rec == agx_perf["recovery_count"]
    finally:
        close_fn = getattr(probe, "close", None)
        if callable(close_fn):
            close_fn()


def test_worker_hooks_production_wiring_and_zero_mlx_eager_import_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Verify production wiring of `apply_worker_wired_limit_from_env` and `maybe_dvfs_prewarm_from_env`
    with zero eager MLX import across `runtime_lessons`, `bench`, and all 3 benchmark scripts."""
    from contextlib import nullcontext
    import importlib.util
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    scripts_dir = repo_root / "scripts"

    # 1. Subprocess zero-MLX eager import check across all 5 wired modules
    code = (
        "import importlib.util, sys\n"
        f"scripts_dir = {str(scripts_dir)!r}\n"
        "sys.path.insert(0, scripts_dir)\n"
        "import fast_shared.runtime_lessons\n"
        "import fast_shared.bench\n"
        "for name in ('benchmark_hardest', 'benchmark_outcomes', 'benchmark_monorepo'):\n"
        "    spec = importlib.util.spec_from_file_location(f'_zero_mlx_{name}', f'{scripts_dir}/{name}.py')\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    sys.modules[f'_zero_mlx_{name}'] = mod\n"
        "    spec.loader.exec_module(mod)\n"
        "leaked = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]\n"
        "assert not leaked, f'Unexpected eager MLX import: {leaked}'\n"
        "print('ZERO_MLX_ALL5_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "ZERO_MLX_ALL5_OK" in proc.stdout

    # 2. LiveMemoryGovernor applies FAST_WORKER_SAFE_WIRED_LIMIT_BYTES once on first apply_mlx=True
    from fast_shared.runtime_lessons import HostMemorySnapshot, LiveMemoryGovernor

    fake_snap = HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=24 << 30,
        available_bytes=16 << 30,
        healthy_bytes=14 << 30,
        phys_footprint_bytes=4 << 30,
        compressed_bytes=0,
        file_backed_bytes=2 << 30,
        inactive_bytes=4 << 30,
        file_cache_minimum_bytes=1 << 30,
        free_pages=1000,
        speculative_pages=0,
        external_pages=100,
        purgeable_pages=100,
        internal_pages=100,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level="normal",
        pressure_code=1,
        uma_fraction=4.0 / 24.0,
        host_headroom_fraction=14.0 / 24.0,
        source="synthetic_unit_test",
    )
    monkeypatch.setattr("fast_shared.embeddings.set_mlx_cache_limit", lambda _mb: None)
    monkeypatch.delenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
    gov_unset = LiveMemoryGovernor(poll_interval_sec=0.0)
    gov_unset.adapt(base_b_slots=8, base_cache_limit_mb=256, apply_mlx=True, snapshot=fake_snap)
    assert gov_unset._applied_worker_wired_limit_bytes is None

    applied_calls: list[int] = []
    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.set_wired_limit = lambda n: (applied_calls.append(int(n)), 999)[1]  # type: ignore[attr-defined]
    fake_core.device_info = lambda: {  # type: ignore[attr-defined]
        "memory_size": 24 * 1024**3,
        "max_recommended_working_set_size": 16 * 1024**3,
    }
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    cap_10g = 10 * 1024**3
    monkeypatch.setenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, str(cap_10g))
    gov_set = LiveMemoryGovernor(poll_interval_sec=0.0)
    gov_set.adapt(base_b_slots=8, base_cache_limit_mb=256, apply_mlx=True, snapshot=fake_snap)
    gov_set.adapt(base_b_slots=8, base_cache_limit_mb=256, apply_mlx=True, snapshot=fake_snap)
    assert gov_set._applied_worker_wired_limit_bytes == cap_10g
    assert applied_calls == [cap_10g]

    # 3. fast_shared.bench.wired_limit() honors FAST_WORKER_SAFE_WIRED_LIMIT_BYTES, clamps, explicit precedence, & invalid env
    from fast_shared.bench import wired_limit

    applied_calls.clear()
    with wired_limit() as eff:
        assert eff == cap_10g
    assert applied_calls == [cap_10g, 999]

    # Explicit limit_bytes takes precedence over FAST_WORKER_SAFE_WIRED_LIMIT_BYTES
    explicit_4g = 4 * 1024**3
    applied_calls.clear()
    with wired_limit(explicit_4g) as eff_explicit:
        assert eff_explicit == explicit_4g
    assert applied_calls == [explicit_4g, 999]

    # env_cap > rec_max clamps to rec_max (16 GiB)
    monkeypatch.setenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, str(32 * 1024**3))
    applied_calls.clear()
    with wired_limit() as eff_clamped:
        assert eff_clamped == 16 * 1024**3
    assert applied_calls == [16 * 1024**3, 999]

    # Invalid / non-positive env values fall back cleanly to rec_max (16 GiB)
    for bad_env in ("0", "-5", "abc"):
        monkeypatch.setenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, bad_env)
        applied_calls.clear()
        with wired_limit() as eff_bad:
            assert eff_bad == 16 * 1024**3
        assert applied_calls == [16 * 1024**3, 999]

    # Unset -> falls back to max_recommended_working_set_size (16 GiB)
    monkeypatch.delenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
    applied_calls.clear()
    with wired_limit() as eff_default:
        assert eff_default == 16 * 1024**3
    assert applied_calls == [16 * 1024**3, 999]

    # 4. Parent orchestrators must NOT prewarm MLX; child GPU worker entrypoints DO invoke maybe_dvfs_prewarm_from_env
    def _load_bench_script(alias: str, filename: str) -> Any:
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        spec = importlib.util.spec_from_file_location(alias, scripts_dir / filename)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod

    prewarm_hits: list[str] = []

    def _spy_prewarm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        prewarm_hits.append("called")
        return {"ran": True, "backend": "spy", "duration_ms": 0.1, "error": None}

    monkeypatch.setattr(wh, "maybe_dvfs_prewarm_from_env", _spy_prewarm)
    monkeypatch.setenv(wh.DVFS_PREWARM_ENV, "1")

    # (a) benchmark_hardest.py parent orchestrator: NEVER prewarms (neither --dry-run, --only-cpu, nor live orchestration)
    bh = _load_bench_script("_test_wh_bh", "benchmark_hardest.py")
    assert bh.main(["--text-2m", "--dry-run"]) == 0
    assert prewarm_hits == []
    assert bh.main(["--only-cpu", "--text-2m", "--skip-cpu-vpack", "--json-out", str(tmp_path / "bh_cpu.json")]) == 0
    assert prewarm_hits == []

    monkeypatch.setattr(bh, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(bh, "_outer_gpu_lock", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(
        bh,
        "_run_outcome_package_subprocess",
        lambda **kw: [
            {
                "package": kw["pkg_name"],
                "category": 1,
                "config_label": "stub",
                "benchmark": "stub",
                "status": "ok",
                "n_items": 1,
                "n_valid": 1,
                "wall_sec": 0.1,
                "peak_mem_gb": 0.1,
                "objective_score_e2e": 1.0,
                "effective_outcome_per_sec": 10.0,
                "gate_verdict": "PASS",
            }
        ],
    )
    rc_bh = bh.main(
        [
            "--text-2m",
            "--packages",
            "fast-bge-small",
            "--skip-cpu-vpack",
            "--allow-contended",
            "--json-out",
            str(tmp_path / "bh.json"),
        ]
    )
    assert rc_bh == 0
    assert prewarm_hits == []

    # (b) benchmark_outcomes.py: parent _cmd_run does NOT prewarm; child _run_worker_main DOES prewarm
    bo = _load_bench_script("_test_wh_bo", "benchmark_outcomes.py")
    prewarm_hits.clear()
    assert bo.main(["run", "--dry-run", "--packages", "fast-bge-small"]) == 0
    assert prewarm_hits == []

    monkeypatch.setattr(bo, "check_system_quiescence", lambda: [])
    monkeypatch.setattr(bo, "_hw_lock", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(
        bo,
        "_spawn_isolated_worker",
        lambda **kw: [
            {
                "package": kw["pkg_name"],
                "category": 1,
                "config_label": kw["label"] or "stub",
                "benchmark": "stub",
                "status": "ok",
                "n_items": 1,
                "n_valid": 1,
                "wall_sec": 0.1,
                "peak_mem_gb": 0.1,
                "objective_score_e2e": 1.0,
                "effective_outcome_per_sec": 10.0,
                "gate_verdict": "PASS",
            }
        ],
    )
    rc_bo = bo.main(
        ["run", "--packages", "fast-bge-small", "--allow-contended", "--json-out", str(tmp_path / "bo.json")]
    )
    assert rc_bo == 0
    assert prewarm_hits == []

    # Child worker entrypoint _run_worker_main MUST invoke maybe_dvfs_prewarm_from_env()
    monkeypatch.setattr(bo, "load_lockfile", lambda *_a, **_kw: ({}, "deadbeef"))
    monkeypatch.setattr(bo, "collect_env_telemetry", lambda: {"mem_gb": 24.0})
    monkeypatch.setattr(bo, "_resolve_gauntlet_slice", lambda *_a, **_kw: (None, None, None))
    monkeypatch.setattr(bo, "wired_limit", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(
        bo,
        "_run_cat1_worker",
        lambda *_a, **_kw: [
            {
                "package": "fast-bge-small",
                "category": 1,
                "config_label": "stub",
                "benchmark": "stub",
                "status": "ok",
                "n_items": 1,
                "n_valid": 1,
                "wall_sec": 0.1,
                "peak_mem_gb": 0.1,
                "objective_score_e2e": 1.0,
                "effective_outcome_per_sec": 10.0,
                "gate_verdict": "PASS",
            }
        ],
    )
    worker_args = types.SimpleNamespace(
        lockfile=None,
        cache_dir=None,
        worker_package="fast-bge-small",
        worker_extra_flags="",
        worker_label="stub",
        slice="default",
        gauntlet_manifest=None,
        max_coarse_tokens=None,
        no_wired_limit=False,
        tier="tier1",
        local_files_only=True,
        max_items=1,
        smoke=True,
        coreai_python=None,
        pplx_mlx_path=None,
    )
    rc_worker = bo._run_worker_main(worker_args)
    assert rc_worker == 0
    assert len(prewarm_hits) == 1

    # (c) benchmark_monorepo.py: parent main() does NOT prewarm; _CHILD_HARNESS DOES prewarm & applies wired cap safely
    bm = _load_bench_script("_test_wh_bm", "benchmark_monorepo.py")
    prewarm_hits.clear()
    assert bm.main(["--packages", "fast-bge-small", "--dry-run"]) == 0
    assert prewarm_hits == []

    monkeypatch.setattr(bm, "_hw_lock", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr("fast_shared.bench.check_system_quiescence", lambda: [])
    monkeypatch.setattr(
        bm,
        "_run_isolated_step",
        lambda *_a, **_kw: {
            "rc": 0,
            "status": "ok",
            "resolved_home": str(tmp_path),
            "elapsed_s": 0.1,
            "mlx_peak_gb": 0.0,
            "peak_footprint_gb": 0.1,
            "phys_footprint_gb": 0.1,
            "rss_gb": 0.1,
            "wired_limit_bytes": None,
            "highlight": "stub ok",
            "stderr_tail": "",
            "error": None,
        },
    )
    rc_bm = bm.main(
        [
            "--packages",
            "fast-bge-small",
            "--skip-extra-baselines",
            "--skip-public-baselines",
            "--allow-contended",
            "--abba-rounds",
            "1",
            "--json-out",
            str(tmp_path / "bm.json"),
        ]
    )
    assert rc_bm == 0
    assert prewarm_hits == []

    # Execute benchmark_monorepo._CHILD_HARNESS directly with mocked mlx (both healthy & failing worker_hooks)
    import io
    import json as _json

    target_py = tmp_path / "dummy_bench_target.py"
    target_py.write_text("x = 1 + 1\n", encoding="utf-8")

    def _exec_child_harness(*, raise_in_hooks: bool) -> tuple[dict[str, Any], list[str], list[int]]:
        events: list[str] = []
        wl_history: list[int] = []

        ch_mlx = types.ModuleType("mlx")
        ch_core = types.ModuleType("mlx.core")
        ch_core.device_info = lambda: {  # type: ignore[attr-defined]
            "memory_size": 24 * 1024**3,
            "max_recommended_working_set_size": 16 * 1024**3,
        }
        ch_core.set_wired_limit = lambda n: (wl_history.append(int(n)), events.append(f"wired:{int(n)}"), 777)[2]  # type: ignore[attr-defined]
        ch_core.reset_peak_memory = lambda: events.append("reset_peak")  # type: ignore[attr-defined]
        ch_core.synchronize = lambda: events.append("sync")  # type: ignore[attr-defined]
        ch_core.get_peak_memory = lambda: 123_000_000  # type: ignore[attr-defined]
        ch_core.clear_cache = lambda: events.append("clear_cache")  # type: ignore[attr-defined]
        ch_mlx.core = ch_core  # type: ignore[attr-defined]

        def _hook_wired(*_a: Any, **_kw: Any) -> int | None:
            if raise_in_hooks:
                raise RuntimeError("wired env boom")
            events.append("read_wired_env")
            return 10 * 1024**3

        def _hook_prewarm(*_a: Any, **_kw: Any) -> dict[str, Any]:
            if raise_in_hooks:
                raise RuntimeError("prewarm boom")
            events.append("prewarm")
            return {"ran": True}

        monkeypatch.setitem(sys.modules, "mlx", ch_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", ch_core)
        monkeypatch.setattr(wh, "safe_wired_limit_bytes_from_env", _hook_wired)
        monkeypatch.setattr(wh, "maybe_dvfs_prewarm_from_env", _hook_prewarm)
        monkeypatch.setattr(sys, "argv", ["_child_harness", "path", str(target_py), "[]"])
        buf = io.StringIO()
        monkeypatch.setattr(sys, "stdout", buf)
        ns: dict[str, Any] = {"__name__": "__main__"}
        with pytest.raises(SystemExit) as exc_info:
            exec(compile(bm._CHILD_HARNESS, "<_CHILD_HARNESS>", "exec"), ns)
        assert exc_info.value.code == 0
        metric_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("__MONOREPO_METRICS__=")]
        assert len(metric_lines) == 1
        return _json.loads(metric_lines[0].split("=", 1)[1]), events, wl_history

    # (i) Healthy hooks: clamped wired cap applied, prewarm runs BEFORE reset_peak, prev_wired restored
    summary_ok, events_ok, wl_ok = _exec_child_harness(raise_in_hooks=False)
    assert summary_ok["rc"] == 0
    assert summary_ok["wired_limit_bytes"] == 10 * 1024**3
    assert summary_ok["mlx_peak_gb"] == pytest.approx(0.123, abs=1e-4)
    assert wl_ok == [10 * 1024**3, 777]
    assert events_ok.index("prewarm") < events_ok.index("reset_peak")
    assert "sync" in events_ok and "clear_cache" in events_ok

    # (ii) Failing hooks: mx_mod is NOT clobbered, fallback max_rec still applied, reset_peak/sync/peak still run!
    summary_err, events_err, wl_err = _exec_child_harness(raise_in_hooks=True)
    assert summary_err["rc"] == 0
    assert summary_err["wired_limit_bytes"] == 16 * 1024**3
    assert summary_err["mlx_peak_gb"] == pytest.approx(0.123, abs=1e-4)
    assert wl_err == [16 * 1024**3, 777]
    assert "reset_peak" in events_err and "sync" in events_err and "clear_cache" in events_err


def test_worker_hooks_safe_clamp_and_governor_never_raises_stricter_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify apply_worker_wired_limit_from_env clamps to recommended_safe and governor never raises a stricter limit."""
    from fast_shared.runtime_lessons import (
        HostMemorySnapshot,
        LiveMemoryGovernor,
        recommended_safe_wired_limit_bytes,
    )

    gib = 1 << 30
    host_24 = 24 * gib
    rec_19 = 19 * gib
    safe_24 = recommended_safe_wired_limit_bytes(host_24, rec_19)
    assert safe_24 == int(0.72 * host_24)

    applied: list[int] = []
    state = {"wired": 0}

    def _set_wired(n: int) -> int:
        prev = state["wired"]
        state["wired"] = int(n)
        applied.append(int(n))
        return prev

    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.set_wired_limit = _set_wired  # type: ignore[attr-defined]
    fake_core.device_info = lambda: {  # type: ignore[attr-defined]
        "memory_size": host_24,
        "max_recommended_working_set_size": rec_19,
    }
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    # 1. Looser fast-worker 0.78 * 24 GiB env is clamped to 0.72 * 24 GiB safe cap.
    env_78pct = int(0.78 * host_24)
    got_24 = wh.apply_worker_wired_limit_from_env(
        env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(env_78pct)}
    )
    assert got_24 == safe_24
    assert state["wired"] == safe_24

    # 2. LiveMemoryGovernor never raises an already-active stricter engine limit (8 GiB < 12 GiB).
    applied.clear()
    stricter_8g = 8 * gib
    state["wired"] = stricter_8g
    monkeypatch.setenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, str(12 * gib))
    monkeypatch.setattr("fast_shared.embeddings.set_mlx_cache_limit", lambda _mb: None)
    fake_snap = HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=host_24,
        available_bytes=16 * gib,
        healthy_bytes=14 * gib,
        phys_footprint_bytes=4 * gib,
        compressed_bytes=0,
        file_backed_bytes=2 * gib,
        inactive_bytes=4 * gib,
        file_cache_minimum_bytes=1 * gib,
        free_pages=1000,
        speculative_pages=0,
        external_pages=100,
        purgeable_pages=100,
        internal_pages=100,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level="normal",
        pressure_code=1,
        uma_fraction=4.0 / 24.0,
        host_headroom_fraction=14.0 / 24.0,
        source="synthetic_unit_test",
    )
    gov = LiveMemoryGovernor(poll_interval_sec=0.0)
    gov.adapt(base_b_slots=8, base_cache_limit_mb=256, apply_mlx=True, snapshot=fake_snap)
    assert state["wired"] == stricter_8g
    assert gov._applied_worker_wired_limit_bytes == stricter_8g
    assert applied == [12 * gib, stricter_8g]


def test_wired_limit_review_hardening_edge_cases_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify independent numeric guards, host_bytes probing symmetry, server monkeypatch, and prewarm_fn."""
    import fast_shared
    from fast_shared import bench
    from fast_shared import runtime_lessons as rl
    from fast_shared import server as srv_mod

    gib = 1 << 30

    # 1. resolve_safe_wired_limit_bytes exported cleanly in runtime_lessons & fast_shared.
    assert "resolve_safe_wired_limit_bytes" in rl.__all__
    assert "resolve_safe_wired_limit_bytes" in fast_shared.__all__
    assert fast_shared.resolve_safe_wired_limit_bytes is rl.resolve_safe_wired_limit_bytes

    # 2. Bad/NaN memory_size does NOT discard valid max_recommended_working_set_size.
    bad_mem_mx = types.SimpleNamespace(
        device_info=lambda: {
            "max_recommended_working_set_size": 16 * gib,
            "memory_size": float("nan"),
        }
    )
    assert wh._probe_mlx_device_memory_info(bad_mem_mx) == (16 * gib, 0)

    # 3. resolve_safe_wired_limit_bytes probes memory_size from mx_mod when host_bytes is None & rec_max_bytes is given.
    dev_24_mx = types.SimpleNamespace(
        device_info=lambda: {"memory_size": 24 * gib, "max_recommended_working_set_size": 20 * gib}
    )
    assert (
        rl.resolve_safe_wired_limit_bytes(
            host_bytes=None,
            rec_max_bytes=19 * gib,
            env={},
            mx_mod=dev_24_mx,
        )
        == int(0.72 * (24 * gib))
    )

    # 4. Non-finite / non-int raw_prev from set_wired_limit fails soft without raising.
    weird_prev_mx = types.SimpleNamespace(
        metal=types.SimpleNamespace(is_available=lambda: True),
        device_info=lambda: {"memory_size": 24 * gib, "max_recommended_working_set_size": 19 * gib},
        set_wired_limit=lambda _n: float("inf"),
    )
    applied_b, prev_b = bench.apply_safe_wired_limit(env={}, mx_mod=weird_prev_mx)
    assert applied_b == int(0.72 * (24 * gib))
    assert prev_b is None

    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=weird_prev_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", weird_prev_mx)
    assert (
        wh.apply_worker_wired_limit_from_env(
            env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(12 * gib)},
            never_raise_existing=True,
        )
        == 12 * gib
    )

    # 5. server.resolve_server_wired_limit_bytes respects monkeypatched host_phys_memory_bytes -> 0.
    monkeypatch.setattr(srv_mod, "host_phys_memory_bytes", lambda default=0: 0)
    monkeypatch.delenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
    assert srv_mod.resolve_server_wired_limit_bytes(rec_max_bytes=19 * gib) == 19 * gib

    # 6. prewarm_fn non-callable fails soft without importing agx_telemetry; keyword + positional fallback work.
    agx_called: list[str] = []
    fake_agx = types.ModuleType("fast_shared.agx_telemetry")
    fake_agx.gpu_dvfs_prewarm = lambda duration_ms=15.0: (agx_called.append("agx"), True)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fast_shared.agx_telemetry", fake_agx)

    res_bad_fn = wh.maybe_dvfs_prewarm_from_env(
        duration_ms=5.0,
        env={wh.DVFS_PREWARM_ENV: "1"},
        prewarm_fn="not-callable",  # type: ignore[arg-type]
    )
    assert res_bad_fn["ran"] is False
    assert "not callable" in str(res_bad_fn["error"])
    assert agx_called == []

    kw_seen: list[float] = []
    res_kw = wh.maybe_dvfs_prewarm_from_env(
        duration_ms=7.5,
        env={wh.DVFS_PREWARM_ENV: "1"},
        prewarm_fn=lambda *, duration_ms: (kw_seen.append(duration_ms), True)[1],
    )
    assert res_kw["ran"] is True and kw_seen == [7.5]

    pos_seen: list[float] = []
    res_pos = wh.maybe_dvfs_prewarm_from_env(
        duration_ms=6.5,
        env={wh.DVFS_PREWARM_ENV: "1"},
        prewarm_fn=lambda d, /: (pos_seen.append(d), True)[1],
    )
    assert res_pos["ran"] is True and pos_seen == [6.5]

    # 7. Explicit mx=None early returns in embedding engines & kev_mlx never touch real mlx.core.
    import importlib

    for mod_name in ("fast_embeddinggemma_2.engine", "fast_bge_small.engine"):
        try:
            eng_mod = importlib.import_module(mod_name)
        except Exception:
            continue
        monkeypatch.setattr(eng_mod, "mx", None, raising=False)
        called_bench: list[str] = []
        monkeypatch.setattr(
            eng_mod,
            "apply_safe_wired_limit",
            lambda *_a, **_kw: (called_bench.append("apply"), (None, None))[1],
        )
        monkeypatch.setattr(
            eng_mod,
            "restore_wired_limit",
            lambda *_a, **_kw: called_bench.append("restore"),
        )
        assert eng_mod._apply_mlx_wired_limit() is None
        eng_mod._restore_mlx_wired_limit(12345)
        assert called_bench == []

    try:
        kev_mod = importlib.import_module("fast_decision_models.kev_mlx")
    except Exception:
        kev_mod = None
    if kev_mod is not None:
        mock_kev = kev_mod.Kev08bMlxBackend.__new__(kev_mod.Kev08bMlxBackend)
        mock_kev._mx = None
        mock_kev._prev_wired_limit = 67890
        mock_kev._prev_cache_limit = 12345
        mock_kev._limits_restored = False
        called_restore: list[str] = []
        monkeypatch.setattr(
            bench,
            "restore_wired_limit",
            lambda *_a, **_kw: called_restore.append("restore"),
        )
        mock_kev._restore_mlx_limits()
        assert called_restore == []
        assert mock_kev._prev_wired_limit is None
        assert mock_kev._prev_cache_limit is None
