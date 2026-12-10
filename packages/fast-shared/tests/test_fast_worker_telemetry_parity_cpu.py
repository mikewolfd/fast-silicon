"""Pure-CPU & live macOS parity tests for ``fast-worker`` env hooks in ``bench.py`` (`fs-8yp4`).

Verifies:
1. ``FAST_WORKER_DVFS_PREWARM`` unset/falsy -> zero MLX import and zero pre-warm calls.
2. ``FAST_WORKER_DVFS_PREWARM`` truthy (``1``/``true``/``yes``/``on``) ->
   - ``maybe_auto_dvfs_prewarm_from_env()`` invokes ``gpu_dvfs_prewarm(duration_ms=...)`` fail-soft.
   - ``interleaved_abba(..., dvfs_prewarm_ms=None)`` defaults to ``15.0 ms`` and records
     ``dvfs_prewarm_auto_from_env=True``, while explicit ``dvfs_prewarm_ms=0.0`` opts out cleanly.
   - ``locked_swap_window(...)`` invokes auto-prewarm once after lock acquisition and isolates errors.
3. ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`` in ``wired_limit(None)`` -> honored & safely clamped to
   ``min(env_bytes, recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes))`` (and
   strictly ``<= rec_max_bytes``), overridden by explicit ``limit_bytes``, with safe fallback on
   invalid/non-positive env and ``mx.metal`` compatibility.
4. AST zero-coupling guard on ``packages/fast-worker/src/fast_worker/telemetry.py`` ensuring zero
   ``fast_shared`` / ``mlx`` / ``numpy`` imports.
5. Live macOS zero-coupling cross-check between ``fast_worker.telemetry.DarwinTelemetryProbe`` and
   ``fast_shared.agx_telemetry`` / ``runtime_lessons`` / ``bench``.
"""

from __future__ import annotations

import ast
import fcntl
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import types
from typing import Any

import pytest

from fast_shared import bench
from fast_shared.runtime_lessons import recommended_safe_wired_limit_bytes


_GIB = 1 << 30
_FORBIDDEN_FAST_WORKER_IMPORTS: frozenset[str] = frozenset(
    {"fast_shared", "mlx", "numpy", "torch", "transformers"}
)
_VALID_THERMAL_LEVELS: frozenset[str] = frozenset({"nominal", "fair", "serious", "critical"})


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# ---------------------------------------------------------------------------
# 1. FAST_WORKER_DVFS_PREWARM unset/falsy -> zero MLX import & no-op
# ---------------------------------------------------------------------------


def test_dvfs_prewarm_unset_zero_mlx_import_and_noop_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When FAST_WORKER_DVFS_PREWARM is unset/falsy, bench never imports mlx or triggers prewarm."""
    prewarm_calls: list[float] = []
    monkeypatch.setattr(
        bench,
        "gpu_dvfs_prewarm",
        lambda duration_ms=15.0, **_kw: prewarm_calls.append(float(duration_ms)) or True,
    )

    monkeypatch.delenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, raising=False)
    assert bench.maybe_auto_dvfs_prewarm_from_env() is None
    for falsy in ("", "  ", "0", "false", "FALSE", "no", "off", "2", "disabled"):
        monkeypatch.setenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, falsy)
        assert bench.maybe_auto_dvfs_prewarm_from_env() is None, f"Expected None for {falsy!r}"
    assert prewarm_calls == []

    # Fresh subprocess verification: zero mlx import even across locked_swap_window() when unset.
    lock_file = tmp_path / "unset_zero_mlx.lock"
    sub_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            bench.FAST_WORKER_DVFS_PREWARM_ENV,
            "FAST_SILICON_GPU_LOCK_HELD_PATH",
            "M4_GPU_LOCK_HELD",
            "FAST_SILICON_GPU_LOCK_HELD",
        )
    }
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    sub_env["PYTHONPATH"] = f"{src_root}:{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else src_root

    code = (
        "import sys\n"
        "from fast_shared import bench\n"
        "assert bench.maybe_auto_dvfs_prewarm_from_env() is None\n"
        f"with bench.locked_swap_window({str(lock_file)!r}, label='unset-check') as info:\n"
        "    assert 'dvfs_prewarm' not in info\n"
        "for mod in ('mlx', 'mlx.core'):\n"
        "    assert mod not in sys.modules, f'Unexpected eager import of {mod}'\n"
        "print('ZERO_MLX_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_MLX_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. FAST_WORKER_DVFS_PREWARM=1 -> helper, interleaved_abba, locked_swap_window
# ---------------------------------------------------------------------------


def test_maybe_auto_dvfs_prewarm_truthy_values_and_fail_soft_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []

    def _ok_prewarm(duration_ms: float = 15.0) -> bool:
        calls.append(float(duration_ms))
        return True

    monkeypatch.setattr(bench, "gpu_dvfs_prewarm", _ok_prewarm)

    for raw in ("1", "true", "TRUE", " yes ", "on", "ON"):
        monkeypatch.setenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, raw)
        res = bench.maybe_auto_dvfs_prewarm_from_env(duration_ms=18.5)
        assert res is not None
        assert res["triggered"] is True
        assert res["ran"] is True
        assert res["requested_duration_ms"] == 18.5
        assert res["source"] == bench.FAST_WORKER_DVFS_PREWARM_ENV
        assert res["error"] is None
    assert calls == [18.5] * 6

    # Explicit False return -> fail-soft ran=False with error string.
    monkeypatch.setenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, "1")
    monkeypatch.setattr(bench, "gpu_dvfs_prewarm", lambda duration_ms=15.0: False)
    res_false = bench.maybe_auto_dvfs_prewarm_from_env()
    assert res_false is not None
    assert res_false["triggered"] is True
    assert res_false["ran"] is False
    assert res_false["error"]

    # Exception -> fail-soft, never raises.
    def _boom_prewarm(duration_ms: float = 15.0) -> bool:
        raise RuntimeError(f"metal prewarm boom ({duration_ms})")

    monkeypatch.setattr(bench, "gpu_dvfs_prewarm", _boom_prewarm)
    res_err = bench.maybe_auto_dvfs_prewarm_from_env(duration_ms=15.0)
    assert res_err is not None
    assert res_err["triggered"] is True
    assert res_err["ran"] is False
    assert "RuntimeError" in str(res_err["error"])

    # Invalid / non-positive duration -> fail-soft without invoking gpu_dvfs_prewarm.
    bad_calls: list[float] = []
    monkeypatch.setattr(
        bench,
        "gpu_dvfs_prewarm",
        lambda duration_ms=15.0: bad_calls.append(float(duration_ms)) or True,
    )
    for bad_dur in (0.0, -5.0, float("nan"), float("inf")):
        res_bad = bench.maybe_auto_dvfs_prewarm_from_env(duration_ms=bad_dur)
        assert res_bad is not None
        assert res_bad["ran"] is False
        assert res_bad["error"]
    assert bad_calls == []


def test_interleaved_abba_dvfs_prewarm_env_default_and_explicit_opt_out_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FAST_WORKER_DVFS_PREWARM=1 defaults interleaved_abba to 15 ms; explicit 0.0 opts out."""

    class _FakeAgxWin:
        def start(self) -> _FakeAgxWin:
            return self

        def stop(self) -> dict[str, Any]:
            return {
                "available": True,
                "active_mhz": 1578.0,
                "peak_mhz": 1578.0,
                "active_mhz_pct_of_peak": 100.0,
                "active_frac": 1.0,
                "cltm_clamped_frac": 0.0,
                "cltm_clamped": False,
                "hwpi_throttles": 0,
                "dpe_throttles": 0,
                "ivdm_throttles": 0,
                "ivdm_max_throttle_pct": 0,
                "recovery_delta": 0,
                "spill_events": 0,
                "spill_max_kib": 0,
                "gpu_energy_j": 0.04,
                "gpu_power_w": 11.0,
                "sampler_overhead_ms": 0.5,
            }

    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.float16 = "float16"  # type: ignore[attr-defined]
    fake_core.ones = lambda shape, dtype=None: ("ones", shape, dtype)  # type: ignore[attr-defined]
    fake_core.matmul = lambda a, b: ("matmul", a, b)  # type: ignore[attr-defined]
    fake_core.eval = lambda *args: None  # type: ignore[attr-defined]
    fake_core.synchronize = lambda: None  # type: ignore[attr-defined]
    fake_core.reset_peak_memory = lambda: None  # type: ignore[attr-defined]
    fake_core.get_peak_memory = lambda: 0  # type: ignore[attr-defined]
    fake_core.get_cache_memory = lambda: 0  # type: ignore[attr-defined]
    fake_core.clear_cache = lambda: None  # type: ignore[attr-defined]
    fake_mlx.core = fake_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    prewarm_calls: list[float] = []
    monkeypatch.setattr(bench, "AgxTelemetryWindow", _FakeAgxWin)
    monkeypatch.setattr(bench, "warm_agx_telemetry", lambda: True)
    monkeypatch.setattr(
        bench,
        "gpu_dvfs_prewarm",
        lambda dur, **_kw: prewarm_calls.append(float(dur)) or True,
    )

    # 1. Env unset + warmup=False + dvfs_prewarm_ms=None -> 0 prewarm calls.
    monkeypatch.delenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, raising=False)
    res_unset = bench.interleaved_abba(
        lambda: {"v": 1},
        lambda: {"v": 2},
        warmup=False,
        rounds=2,
        include_telemetry=False,
        dvfs_prewarm_ms=None,
    )
    assert prewarm_calls == []
    assert res_unset["agx_telemetry"]["dvfs_prewarm_ms"] == 0.0
    assert res_unset["agx_telemetry"]["dvfs_prewarm_auto_from_env"] is False

    # 2. FAST_WORKER_DVFS_PREWARM=1 + dvfs_prewarm_ms=None -> auto-defaults to 15.0 ms.
    monkeypatch.setenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, "1")
    res_auto = bench.interleaved_abba(
        lambda: {"v": 1},
        lambda: {"v": 2},
        warmup=False,
        rounds=2,
        include_telemetry=False,
        dvfs_prewarm_ms=None,
    )
    assert prewarm_calls == [15.0, 15.0, 15.0, 15.0]
    assert res_auto["agx_telemetry"]["dvfs_prewarm_ms"] == 15.0
    assert res_auto["agx_telemetry"]["dvfs_prewarm_auto_from_env"] is True

    # 3. FAST_WORKER_DVFS_PREWARM=1 + explicit dvfs_prewarm_ms=0.0 -> cleanly opts out!
    prewarm_calls.clear()
    res_optout = bench.interleaved_abba(
        lambda: {"v": 1},
        lambda: {"v": 2},
        warmup=False,
        rounds=2,
        include_telemetry=False,
        dvfs_prewarm_ms=0.0,
    )
    assert prewarm_calls == []
    assert res_optout["agx_telemetry"]["dvfs_prewarm_ms"] == 0.0
    assert res_optout["agx_telemetry"]["dvfs_prewarm_auto_from_env"] is False

    # 4. FAST_WORKER_DVFS_PREWARM=1 + explicit dvfs_prewarm_ms=25.0 -> honors explicit value.
    prewarm_calls.clear()
    res_explicit = bench.interleaved_abba(
        lambda: {"v": 1},
        lambda: {"v": 2},
        warmup=False,
        rounds=2,
        include_telemetry=False,
        dvfs_prewarm_ms=25.0,
    )
    assert prewarm_calls == [25.0, 25.0, 25.0, 25.0]
    assert res_explicit["agx_telemetry"]["dvfs_prewarm_ms"] == 25.0
    assert res_explicit["agx_telemetry"]["dvfs_prewarm_auto_from_env"] is False


def test_locked_swap_window_auto_dvfs_prewarm_and_error_isolation_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """locked_swap_window triggers auto-prewarm once post-lock ONLY under FAST_WORKER_DVFS_PREWARM=1."""
    lock_file = tmp_path / "dvfs_swap.lock"
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD_PATH", raising=False)
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("FAST_SILICON_GPU_LOCK_HELD", raising=False)
    monkeypatch.setattr(bench, "read_host_swap_used_mib", lambda: 100.0)

    calls: list[tuple[float, bool]] = []

    def _spy_prewarm(duration_ms: float = 15.0) -> bool:
        # Confirm exclusive flock is ALREADY held when prewarm executes.
        fd = os.open(str(lock_file), os.O_RDWR)
        held = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                held = True
        finally:
            os.close(fd)
        calls.append((float(duration_ms), held))
        return True

    monkeypatch.setattr(bench, "gpu_dvfs_prewarm", _spy_prewarm)

    # 1. Unset -> 0 calls, no dvfs_prewarm key injected.
    monkeypatch.delenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, raising=False)
    with bench.locked_swap_window(lock_file, label="unset") as info_unset:
        assert "dvfs_prewarm" not in info_unset
    assert calls == []

    # 2. Truthy -> called once after lock acquisition.
    monkeypatch.setenv(bench.FAST_WORKER_DVFS_PREWARM_ENV, "1")
    with bench.locked_swap_window(lock_file, label="enabled") as info_on:
        assert info_on["dvfs_prewarm"]["triggered"] is True
        assert info_on["dvfs_prewarm"]["ran"] is True
    assert calls == [(15.0, True)]

    # 3. Error inside maybe_auto_dvfs_prewarm_from_env is isolated and never aborts caller.
    monkeypatch.setattr(
        bench,
        "maybe_auto_dvfs_prewarm_from_env",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("unexpected hook crash")),
    )
    body_ran = False
    with bench.locked_swap_window(lock_file, label="isolated-error") as info_err:
        body_ran = True
        assert info_err["dvfs_prewarm"]["triggered"] is True
        assert info_err["dvfs_prewarm"]["ran"] is False
        assert "RuntimeError" in str(info_err["dvfs_prewarm"]["error"])
    assert body_ran is True

    # Lock must be released after exit.
    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    # 4. Failing UMA headroom guard aborts BEFORE invoking prewarm.
    headroom_calls: list[int] = []
    monkeypatch.setattr(
        bench,
        "maybe_auto_dvfs_prewarm_from_env",
        lambda **_kw: headroom_calls.append(1) or {"triggered": True, "ran": True},
    )
    with pytest.raises(bench.InsufficientUmaHeadroomError):
        with bench.locked_swap_window(
            lock_file,
            label="oom-guard",
            min_free_mem_gib=16.0,
            free_mem_reader=lambda: 2.0,
        ):
            pass
    assert headroom_calls == []


# ---------------------------------------------------------------------------
# 3. FAST_WORKER_SAFE_WIRED_LIMIT_BYTES in wired_limit(None)
# ---------------------------------------------------------------------------


def test_wired_limit_honors_and_clamps_safe_env_with_mx_and_mx_metal_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wired_limit(None) honors FAST_WORKER_SAFE_WIRED_LIMIT_BYTES clamped safely, with explicit override."""

    def _install_fake_mlx(
        *,
        rec_max_bytes: int,
        memory_size: int = 0,
        metal_only: bool = False,
        metal_available: bool = True,
        metal_avail_raises: bool = False,
        device_info_raises: bool = False,
    ) -> list[int]:
        applied: list[int] = []
        state = {"current": 1024}

        def _set_wired(nbytes: int) -> int:
            prev = state["current"]
            state["current"] = int(nbytes)
            applied.append(int(nbytes))
            return prev

        def _dev_info() -> dict[str, int]:
            if device_info_raises:
                raise RuntimeError("device_info unavailable")
            out: dict[str, int] = {}
            if rec_max_bytes > 0:
                out["max_recommended_working_set_size"] = rec_max_bytes
            if memory_size > 0:
                out["memory_size"] = memory_size
            return out

        def _is_avail() -> bool:
            if metal_avail_raises:
                raise RuntimeError("metal check failed")
            return metal_available

        fake_mlx = types.ModuleType("mlx")
        fake_core = types.ModuleType("mlx.core")
        fake_metal = types.SimpleNamespace(
            is_available=_is_avail,
            set_wired_limit=_set_wired,
            device_info=_dev_info,
        )
        fake_core.metal = fake_metal  # type: ignore[attr-defined]
        if not metal_only:
            fake_core.set_wired_limit = _set_wired  # type: ignore[attr-defined]
            fake_core.device_info = _dev_info  # type: ignore[attr-defined]
        fake_mlx.core = fake_core  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
        return applied

    # Profile A: 24 GiB Base M5 (rec=19 GiB -> recommended_safe = int(0.72 * 24 GiB)).
    host_24 = 24 * _GIB
    rec_19 = 19 * _GIB
    safe_24 = recommended_safe_wired_limit_bytes(host_24, rec_19)
    assert safe_24 == int(0.72 * host_24)
    applied = _install_fake_mlx(rec_max_bytes=rec_19, memory_size=host_24)

    # (a) Env below safe cap -> exact env value honored & restored on exit.
    env_12 = 12 * _GIB
    monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, str(env_12))
    with bench.wired_limit(None) as lim:
        assert lim == env_12
    assert applied == [env_12, 1024]

    # (b) Env above safe cap -> clamped to recommended_safe_wired_limit_bytes(host, rec).
    applied.clear()
    monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, str(22 * _GIB))
    with bench.wired_limit(None) as lim:
        assert lim == safe_24
        assert lim <= rec_19
    assert applied == [safe_24, 1024]

    # (c) Explicit limit_bytes always overrides env.
    applied.clear()
    explicit_15 = 15 * _GIB
    monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, str(8 * _GIB))
    with bench.wired_limit(explicit_15) as lim:
        assert lim == explicit_15
    assert applied == [explicit_15, 1024]

    # (d) Invalid / non-positive env falls back safely to recommended_safe_wired_limit_bytes (safe_24).
    for bad in ("", "   ", "0", "-1", "-4096", "abc", "12.5", "nan", "inf"):
        applied.clear()
        monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, bad)
        with bench.wired_limit(None) as lim:
            assert lim == safe_24, f"Expected safe_24 fallback for env={bad!r}, got {lim!r}"
            assert lim <= rec_19
        assert applied == [safe_24, 1024]

    # (e) Unset env also clamps to recommended_safe_wired_limit_bytes (safe_24, NOT raw rec_19).
    applied.clear()
    monkeypatch.delenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
    with bench.wired_limit(None) as lim:
        assert lim == safe_24
        assert lim <= rec_19
    assert applied == [safe_24, 1024]

    # Profile B: rec_max_bytes < 0.72 * host_bytes (e.g. 16 GiB rec on 24 GiB host) -> strictly <= rec.
    rec_16 = 16 * _GIB
    applied_b = _install_fake_mlx(rec_max_bytes=rec_16, memory_size=host_24)
    monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, str(17 * _GIB))
    with bench.wired_limit(None) as lim:
        assert lim == rec_16
    assert applied_b == [rec_16, 1024]

    # Profile C: 48 GiB M4 Pro via mx.metal fallback only (no top-level mx.set_wired_limit).
    host_48 = 48 * _GIB
    rec_48 = 40_200_896_512
    safe_48 = recommended_safe_wired_limit_bytes(host_48, rec_48)
    assert safe_48 == 36 * _GIB
    applied_metal = _install_fake_mlx(rec_max_bytes=rec_48, memory_size=host_48, metal_only=True)
    monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, str(39 * _GIB))
    with bench.wired_limit(None) as lim:
        assert lim == safe_48
    assert applied_metal == [safe_48, 1024]

    # (f) mx.metal.is_available() == False or raising -> yields None with zero set_wired calls.
    applied_off = _install_fake_mlx(
        rec_max_bytes=rec_48, memory_size=host_48, metal_only=True, metal_available=False
    )
    with bench.wired_limit(None) as lim:
        assert lim is None
    assert applied_off == []

    applied_boom = _install_fake_mlx(
        rec_max_bytes=rec_48, memory_size=host_48, metal_only=True, metal_avail_raises=True
    )
    with bench.wired_limit(None) as lim:
        assert lim is None
    assert applied_boom == []

    # (g) Both device_info unavailable and host_phys_memory_bytes == 0 -> honors env_bytes directly.
    monkeypatch.setattr(bench, "host_phys_memory_bytes", lambda default=0: 0)
    applied_no_host = _install_fake_mlx(rec_max_bytes=0, memory_size=0, device_info_raises=True)
    env_6 = 6 * _GIB
    monkeypatch.setenv(bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV, str(env_6))
    with bench.wired_limit(None) as lim:
        assert lim == env_6
    assert applied_no_host == [env_6, 1024]


def test_unified_wired_limit_profiles_and_migrated_engines_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the single canonical wired-limit contract across 24/36/48 GiB, bench helpers, and migrated engines."""
    import importlib

    from fast_shared import worker_hooks as wh
    from fast_shared.runtime_lessons import resolve_safe_wired_limit_bytes

    # 1. bench env wrappers delegate identically to worker_hooks.
    assert bench.FAST_WORKER_DVFS_PREWARM_ENV == wh.DVFS_PREWARM_ENV
    assert bench.FAST_WORKER_SAFE_WIRED_LIMIT_BYTES_ENV == wh.SAFE_WIRED_LIMIT_BYTES_ENV
    assert bench._parse_safe_wired_limit_env({wh.SAFE_WIRED_LIMIT_BYTES_ENV: "8192"}) == 8192
    assert bench._parse_safe_wired_limit_env({wh.SAFE_WIRED_LIMIT_BYTES_ENV: "-1"}) is None
    assert bench._is_env_dvfs_prewarm_enabled({wh.DVFS_PREWARM_ENV: "yes"}) is True
    assert bench._is_env_dvfs_prewarm_enabled({wh.DVFS_PREWARM_ENV: "0"}) is False

    # 2. resolve_safe_wired_limit_bytes across 24/36/48 GiB profiles (unset, looser env, stricter env, explicit).
    for host_gib, rec_bytes, expected_safe in (
        (24, 19 * _GIB, int(0.72 * (24 * _GIB))),
        (36, 29 * _GIB, int(0.735 * (36 * _GIB))),
        (48, 40_200_896_512, 36 * _GIB),
    ):
        host_b = host_gib * _GIB
        assert resolve_safe_wired_limit_bytes(host_b, rec_bytes, env={}) == expected_safe
        # Looser fast-worker 0.78*host env is clamped down to safe.
        looser_env = {wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(int(0.78 * host_b))}
        assert resolve_safe_wired_limit_bytes(host_b, rec_bytes, env=looser_env) == expected_safe
        # Stricter env cap wins cleanly.
        strict_b = 10 * _GIB
        strict_env = {wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(strict_b)}
        assert resolve_safe_wired_limit_bytes(host_b, rec_bytes, env=strict_env) == strict_b
        # Explicit limit clamps to env when respect_env=True, overrides when respect_env=False.
        assert (
            resolve_safe_wired_limit_bytes(
                explicit_limit_bytes=20 * _GIB, env=strict_env, respect_env=True
            )
            == strict_b
        )
        assert (
            resolve_safe_wired_limit_bytes(
                explicit_limit_bytes=20 * _GIB, env=strict_env, respect_env=False
            )
            == 20 * _GIB
        )

    # 3. apply_safe_wired_limit / restore_wired_limit + wired_limit() with 24 GiB & 48 GiB profiles.
    applied_log: list[int] = []
    cur_dev = {"memory_size": 24 * _GIB, "max_recommended_working_set_size": 19 * _GIB}
    fake_mx = types.SimpleNamespace(
        metal=types.SimpleNamespace(is_available=lambda: True),
        device_info=lambda: dict(cur_dev),
        set_wired_limit=lambda n: (applied_log.append(int(n)), 2222)[1],
    )
    monkeypatch.delenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
    applied, prev = bench.apply_safe_wired_limit(mx_mod=fake_mx)
    assert applied == int(0.72 * (24 * _GIB))
    assert prev == 2222
    bench.restore_wired_limit(prev, mx_mod=fake_mx)
    assert applied_log == [int(0.72 * (24 * _GIB)), 2222]

    # Stricter env cap applied via apply_safe_wired_limit.
    applied_log.clear()
    applied_env, prev_env = bench.apply_safe_wired_limit(
        env={wh.SAFE_WIRED_LIMIT_BYTES_ENV: str(11 * _GIB)},
        mx_mod=fake_mx,
    )
    assert applied_env == 11 * _GIB
    assert prev_env == 2222
    bench.restore_wired_limit(prev_env, mx_mod=fake_mx)
    assert applied_log == [11 * _GIB, 2222]

    # 4. Every migrated engine helper honors safe cap (0.72..0.75) AND FAST_WORKER_SAFE_WIRED_LIMIT_BYTES.
    def _check_engine_helper(
        mod_name: str,
        apply_attr: str,
        restore_attr: str,
    ) -> None:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            return
        mx_obj = getattr(mod, "mx", None)
        if mx_obj is None:
            return
        calls: list[int] = []
        monkeypatch.setattr(
            mx_obj,
            "device_info",
            lambda: {"memory_size": 24 * _GIB, "max_recommended_working_set_size": 19 * _GIB},
            raising=False,
        )
        monkeypatch.setattr(
            mx_obj,
            "set_wired_limit",
            lambda n: (calls.append(int(n)), 3333)[1],
            raising=False,
        )
        if hasattr(mx_obj, "metal"):
            monkeypatch.setattr(mx_obj.metal, "is_available", lambda: True, raising=False)

        monkeypatch.delenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
        prev_val = getattr(mod, apply_attr)()
        assert prev_val == 3333
        assert calls == [int(0.72 * (24 * _GIB))], f"{mod_name}.{apply_attr} did not clamp 24 GiB to 0.72"
        getattr(mod, restore_attr)(prev_val)
        assert calls[-1] == 3333

        calls.clear()
        monkeypatch.setenv(wh.SAFE_WIRED_LIMIT_BYTES_ENV, str(9 * _GIB))
        prev_val2 = getattr(mod, apply_attr)()
        assert prev_val2 == 3333
        assert calls == [9 * _GIB], f"{mod_name}.{apply_attr} did not honor FAST_WORKER_SAFE_WIRED_LIMIT_BYTES"
        getattr(mod, restore_attr)(prev_val2)
        assert calls[-1] == 3333

    _check_engine_helper("fast_bge_small.engine", "_apply_mlx_wired_limit", "_restore_mlx_wired_limit")
    _check_engine_helper("fast_embeddinggemma_2.engine", "_apply_mlx_wired_limit", "_restore_mlx_wired_limit")
    _check_engine_helper("fast_pplx.gpu", "_apply_recommended_wired_limit", "_restore_wired_limit")

    # Verify roofline.py invokes wired_limit() with no raw rec_max override.
    repo_root = Path(__file__).resolve().parents[3]
    roofline_src = (
        repo_root / "packages" / "fast-shared" / "src" / "fast_shared" / "roofline.py"
    ).read_text(encoding="utf-8")
    assert "with wired_limit():" in roofline_src
    assert 'wired_limit(hw["max_recommended_working_set_bytes"]' not in roofline_src

    # Verify remaining migrated engines delegate directly to apply_safe_wired_limit / resolve_safe_wired_limit_bytes.
    for rel_path, expected_sym in (
        ("packages/fast-gemma4/src/fast_gemma4/engine.py", "apply_safe_wired_limit"),
        ("packages/fast-qwen3/src/fast_qwen3/engine.py", "apply_safe_wired_limit"),
        ("packages/fast-qwen4/src/fast_qwen4/engine.py", "resolve_safe_wired_limit_bytes"),
        ("packages/fast-gpt-oss/src/fast_gpt_oss/engine.py", "apply_safe_wired_limit"),
        ("packages/fast-decision-models/src/fast_decision_models/kev_mlx.py", "apply_safe_wired_limit"),
        ("scripts/benchmark_monorepo.py", "apply_safe_wired_limit"),
        ("scripts/public_baselines.py", "apply_safe_wired_limit"),
    ):
        fpath = repo_root / rel_path
        if fpath.is_file():
            txt = fpath.read_text(encoding="utf-8")
            assert expected_sym in txt, f"{rel_path} missing unified helper {expected_sym}"


# ---------------------------------------------------------------------------
# 4. AST zero-coupling guard on packages/fast-worker/src/fast_worker/telemetry.py
# ---------------------------------------------------------------------------


def test_fast_worker_telemetry_ast_has_zero_forbidden_imports_cpu() -> None:
    """Ensure packages/fast-worker/src/fast_worker/telemetry.py stays 100% stdlib (zero fast_shared/mlx/numpy)."""
    repo_root = Path(__file__).resolve().parents[3]
    telemetry_path = repo_root / "packages" / "fast-worker" / "src" / "fast_worker" / "telemetry.py"
    if not telemetry_path.is_file():
        pytest.skip("packages/fast-worker/src/fast_worker/telemetry.py not present in standalone package mirror")

    source = telemetry_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(telemetry_path))

    found_forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_FAST_WORKER_IMPORTS:
                    found_forbidden.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".", 1)[0]
                if root in _FORBIDDEN_FAST_WORKER_IMPORTS:
                    found_forbidden.append(f"L{node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            is_dyn_import = (
                (isinstance(fn, ast.Name) and fn.id == "__import__")
                or (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
            )
            if is_dyn_import and node.args and isinstance(node.args[0], ast.Constant):
                arg_val = node.args[0].value
                if isinstance(arg_val, str) and arg_val.split(".", 1)[0] in _FORBIDDEN_FAST_WORKER_IMPORTS:
                    found_forbidden.append(f"L{node.lineno}: dynamic import {arg_val!r}")

    assert found_forbidden == [], (
        f"Forbidden non-stdlib imports in fast_worker/telemetry.py: {found_forbidden}"
    )


# ---------------------------------------------------------------------------
# 5. Live macOS zero-coupling cross-check: fast_worker vs fast_shared telemetry
# ---------------------------------------------------------------------------


def test_live_macos_zero_coupling_telemetry_parity_cpu() -> None:
    """Back-to-back live macOS parity check between fast_worker.DarwinTelemetryProbe and fast_shared."""
    if platform.system() != "Darwin":
        pytest.skip("Live Darwin telemetry cross-check runs on macOS only")

    fw_telemetry = pytest.importorskip("fast_worker.telemetry")

    from fast_shared import agx_telemetry as agx
    from fast_shared.runtime_lessons import poll_macos_thermal_state

    agx.warm_agx_telemetry()
    probe = fw_telemetry.DarwinTelemetryProbe(enable_ioreport=True)
    try:
        last_err: AssertionError | None = None
        for _attempt in range(3):
            # Prime right before each paired window so both IOReport deltas cover the same 50 ms span.
            _ = probe.sample_burden()
            with agx.AgxTelemetryWindow(include_perf_stats=True) as win:
                time.sleep(0.05)
            perf_stats = agx.read_agx_performance_stats()
            fw_sample = probe.sample_burden()
            fs_thermal = poll_macos_thermal_state()
            fs_swap_mib = bench.read_host_swap_used_mib()
            win_res = win.result

            try:
                assert win_res is not None and win_res.get("available") is True
                assert perf_stats is not None

                # 1. recovery_count: exact or abs(diff) <= 1.
                fw_rec = fw_sample.agx_recovery_count
                perf_rec = perf_stats.get("recovery_count")
                win_rec = win_res.get("recovery_count")
                assert isinstance(fw_rec, int) and not isinstance(fw_rec, bool) and fw_rec >= 0
                assert isinstance(perf_rec, int) and not isinstance(perf_rec, bool) and perf_rec >= 0
                assert isinstance(win_rec, int) and not isinstance(win_rec, bool) and win_rec >= 0
                assert abs(fw_rec - perf_rec) <= 1, (
                    f"recovery_count mismatch vs read_agx_performance_stats: fw={fw_rec}, agx={perf_rec}"
                )
                assert abs(fw_rec - win_rec) <= 1, (
                    f"recovery_count mismatch vs AgxTelemetryWindow: fw={fw_rec}, agx={win_rec}"
                )

                # 2. thermal_state: identical normalized level string.
                fw_therm = str(fw_sample.thermal_state).strip().lower()
                fs_therm = str(fs_thermal.level).strip().lower()
                assert fw_therm in _VALID_THERMAL_LEVELS, f"Unexpected fast_worker thermal_state={fw_therm!r}"
                assert fs_therm in _VALID_THERMAL_LEVELS, f"Unexpected fast_shared thermal_state={fs_therm!r}"
                assert fw_therm == fs_therm, (
                    f"thermal_state mismatch: fast_worker={fw_therm!r}, fast_shared={fs_therm!r}"
                )

                # 3. swap_used_mib: generous dynamic tolerance (<= 256 MiB or 5%).
                fw_swap = fw_sample.swap_used_mib
                assert _is_finite_number(fw_swap) and float(fw_swap) >= 0.0
                assert _is_finite_number(fs_swap_mib) and float(fs_swap_mib) >= 0.0
                swap_tol_mib = max(256.0, 0.05 * max(float(fw_swap), float(fs_swap_mib)))
                assert abs(float(fw_swap) - float(fs_swap_mib)) <= swap_tol_mib, (
                    f"swap_used_mib drift: fast_worker={fw_swap:.2f} MiB vs fast_shared={fs_swap_mib:.2f} MiB "
                    f"(tol={swap_tol_mib:.2f} MiB)"
                )

                # 4. device_utilization_pct & cltm_clamped types, valid ranges, and boolean parity.
                fw_util = fw_sample.agx_device_util_pct
                perf_util = perf_stats.get("device_utilization_pct")
                win_util = win_res.get("device_utilization_pct_end")
                assert _is_finite_number(fw_util) and 0.0 <= float(fw_util) <= 100.0
                assert _is_finite_number(perf_util) and 0.0 <= float(perf_util) <= 100.0
                assert _is_finite_number(win_util) and 0.0 <= float(win_util) <= 100.0

                fw_cltm = fw_sample.gpu_cltm_clamped_frac
                agx_cltm = win_res.get("cltm_clamped_frac")
                agx_cltm_bool = win_res.get("cltm_clamped")
                assert (fw_cltm is None) == (agx_cltm is None), (
                    f"CLTM availability mismatch: fast_worker={fw_cltm!r}, agx_telemetry={agx_cltm!r}"
                )
                if fw_cltm is not None and agx_cltm is not None:
                    assert _is_finite_number(fw_cltm) and 0.0 <= float(fw_cltm) <= 1.0
                    assert _is_finite_number(agx_cltm) and 0.0 <= float(agx_cltm) <= 1.0
                    assert isinstance(agx_cltm_bool, bool)
                    assert agx_cltm_bool is (float(agx_cltm) > 0.0)
                    fw_cltm_bool = float(fw_cltm) > 0.0
                    # Consistent booleans when both windows are idle (0.0) or consistently clamped (> 0.0).
                    assert fw_cltm_bool is bool(agx_cltm_bool), (
                        f"CLTM boolean mismatch: fast_worker frac={fw_cltm} ({fw_cltm_bool}) vs "
                        f"agx_telemetry frac={agx_cltm} ({agx_cltm_bool})"
                    )

                last_err = None
                break
            except AssertionError as exc:
                last_err = exc
                time.sleep(0.05)

        if last_err is not None:
            raise last_err
    finally:
        probe.close()
