"""CPU unit tests + live non-sudo smoke for `fast_shared.agx_telemetry`, `hw_check`, `bench`, and `roofline` (`fs-ne5f`)."""

from __future__ import annotations

import platform
import struct
import time
from typing import Any

import pytest

from fast_shared import agx_telemetry as agx
from fast_shared import hw_check


def _pack_pstates(entries: list[tuple[int, int]]) -> bytes:
    return b"".join(struct.pack("<II", hz, mv) for hz, mv in entries)


# ---------------------------------------------------------------------------
# Part A: Pure parsers & graceful fallback (works on macOS and non-macOS)
# ---------------------------------------------------------------------------


def test_parse_sgx_perf_states_single_and_multi_table_cpu() -> None:
    table0 = [
        (0, 125),
        (338_000_000, 600),
        (796_000_000, 680),
        (1_470_000_000, 935),
        (1_578_000_000, 1005),
    ]
    table1 = [
        (0, 125),
        (338_000_000, 580),
        (796_000_000, 685),
        (1_470_000_000, 930),
        (1_578_000_000, 1015),
    ]
    blob = _pack_pstates(table0 + table1)

    parsed = agx.parse_sgx_perf_states(blob, perf_state_count=5, table_count=2)
    assert parsed is not None
    assert parsed["pstate_count"] == 5
    assert parsed["active_pstate_count"] == 4
    assert parsed["peak_mhz"] == pytest.approx(1578.0)
    assert parsed["table_count"] == 2
    assert parsed["freq_mhz_by_state"]["OFF"] == 0.0
    assert parsed["freq_mhz_by_state"]["P1"] == pytest.approx(338.0)
    assert parsed["freq_mhz_by_state"]["P2"] == pytest.approx(796.0)
    assert parsed["freq_mhz_by_state"]["P4"] == pytest.approx(1578.0)

    # Without explicit perf_state_count, table_count still slices cleanly
    parsed_by_tbl = agx.parse_sgx_perf_states(blob, table_count=2)
    assert parsed_by_tbl is not None
    assert parsed_by_tbl["pstate_count"] == 5
    assert parsed_by_tbl["peak_mhz"] == pytest.approx(1578.0)

    # Non-zero-initial table (no OFF row at index 0) maps P1 -> index 0
    nonzero_blob = _pack_pstates([(400_000_000, 620), (1_200_000_000, 900)])
    parsed_nz = agx.parse_sgx_perf_states(nonzero_blob)
    assert parsed_nz is not None
    assert parsed_nz["pstate_count"] == 2
    assert parsed_nz["freq_mhz_by_state"]["P1"] == pytest.approx(400.0)
    assert parsed_nz["freq_mhz_by_state"]["P2"] == pytest.approx(1200.0)

    # Invalid/short payloads degrade to None
    assert agx.parse_sgx_perf_states(b"") is None
    assert agx.parse_sgx_perf_states(b"\x01\x02\x03") is None


def test_compute_gpuph_cltm_and_energy_parsers_cpu() -> None:
    sgx = agx.parse_sgx_perf_states(
        _pack_pstates(
            [
                (0, 125),
                (338_000_000, 600),
                (796_000_000, 680),
                (1_578_000_000, 1005),
            ]
        )
    )
    assert sgx is not None

    # 25% P2 (796 MHz) + 75% P3 (1578 MHz) active, plus OFF ticks excluded from active_mhz
    gm = agx.compute_gpuph_metrics({"OFF": 1000, "P2": 250, "P3": 750}, sgx)
    expected_mhz = (796.0 * 250 + 1578.0 * 750) / 1000.0
    assert gm["active_mhz"] == pytest.approx(expected_mhz, abs=0.05)
    assert gm["peak_mhz"] == pytest.approx(1578.0)
    assert gm["active_frac"] == pytest.approx(0.5)
    assert gm["active_mhz_pct_of_peak"] == pytest.approx(expected_mhz / 1578.0 * 100.0, abs=0.05)

    # Pure idle (OFF only) -> active_mhz is None, active_frac == 0.0
    gm_idle = agx.compute_gpuph_metrics({"OFF": 5000}, sgx)
    assert gm_idle["active_mhz"] is None
    assert gm_idle["active_frac"] == 0.0

    # CLTM clamped fraction excludes OFF and compares P1..P15 against NO_CLTM
    cm_clamped = agx.compute_cltm_metrics({"OFF": 100, "P9": 300, "P10": 100, "NO_CLTM": 600})
    assert cm_clamped["cltm_clamped_frac"] == pytest.approx(0.4)
    assert cm_clamped["cltm_clamped"] is True

    cm_free = agx.compute_cltm_metrics({"OFF": 200, "NO_CLTM": 800})
    assert cm_free["cltm_clamped_frac"] == 0.0
    assert cm_free["cltm_clamped"] is False

    cm_empty = agx.compute_cltm_metrics({})
    assert cm_empty["cltm_clamped_frac"] is None
    assert cm_empty["cltm_clamped"] is None

    # Energy unit scaling (nJ / uJ / mJ / J / unknown)
    assert agx.scale_energy_to_joules(1_500_000_000, "nJ") == pytest.approx(1.5)
    assert agx.scale_energy_to_joules(2_500_000, "uJ") == pytest.approx(2.5)
    assert agx.scale_energy_to_joules(2_500_000, "µJ") == pytest.approx(2.5)
    assert agx.scale_energy_to_joules(750, "mJ") == pytest.approx(0.75)
    assert agx.scale_energy_to_joules(3.25, "J") == pytest.approx(3.25)
    assert agx.scale_energy_to_joules(100, "mystery_unit") is None
    assert agx.scale_energy_to_joules(-10, "nJ") == 0.0


def test_parse_perf_stats_and_pmset_cpu() -> None:
    raw_stats = {
        "Device Utilization %": 18,
        "Renderer Utilization %": 15,
        "Tiler Utilization %": 4,
        "Alloc system memory": 4_000_000_000,
        "In use system memory": 2_000_000_000,
        "recoveryCount": 1,
        "lastRecoveryTime": 123456,
    }
    norm = agx.parse_agx_performance_statistics(raw_stats)
    assert norm == {
        "device_utilization_pct": 18,
        "renderer_utilization_pct": 15,
        "tiler_utilization_pct": 4,
        "alloc_system_memory_bytes": 4_000_000_000,
        "in_use_system_memory_bytes": 2_000_000_000,
        "recovery_count": 1,
        "last_recovery_time": 123456,
    }
    assert agx.parse_agx_performance_statistics({}) is None
    assert agx.parse_agx_performance_statistics(None) is None

    pm_high = agx.parse_pmset_power_mode(
        "System-wide power settings:\nCurrently in use:\n powermode            2\n"
    )
    assert pm_high == {"powermode": 2, "lowpowermode": None, "powermode_name": "high_power"}

    pm_both = agx.parse_pmset_power_mode(" lowpowermode         1\n powermode            1\n")
    assert pm_both == {"powermode": 1, "lowpowermode": 1, "powermode_name": "low_power"}

    assert agx.parse_pmset_power_mode("no power keys here") is None
    assert agx.parse_pmset_power_mode("") is None


def test_graceful_fallback_non_macos_and_missing_libs_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Non-macOS host -> all readers return None cleanly without calling ctypes/subprocess
    monkeypatch.setattr(agx.platform, "system", lambda: "Linux")
    assert agx.read_agx_performance_stats() is None
    assert agx.read_sgx_perf_states(use_cache=False) is None
    assert agx.has_dual_gfx_asc(use_cache=False) is None
    assert agx.read_pmset_power_mode() is None
    assert agx.warm_agx_telemetry() is False
    with agx.AgxTelemetryWindow() as win_lin:
        pass
    assert win_lin.result is None

    # 2. macOS host with missing dylibs AND missing ioreg/pmset binaries -> clean None, zero crash
    monkeypatch.setattr(agx.platform, "system", lambda: "Darwin")
    agx._reset_caches()
    try:
        monkeypatch.setattr(agx.ctypes, "CDLL", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("missing dylib")))
        monkeypatch.setattr(
            agx.subprocess,
            "check_output",
            lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("missing binary")),
        )
        assert agx.read_agx_performance_stats() is None
        assert agx.read_sgx_perf_states(use_cache=False) is None
        assert agx.has_dual_gfx_asc(use_cache=False) is None
        assert agx.read_pmset_power_mode() is None
        with agx.AgxTelemetryWindow() as win_fail:
            pass
        assert win_fail.result is None
    finally:
        agx._reset_caches()


def test_hw_check_expanded_agx_and_sgx_fields_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify non-macOS graceful None fields on probe_host_hardware()
    monkeypatch.setattr(hw_check.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw_check.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hw_check, "_ioreg_first_plist", lambda _cls: {})
    hw_lin = hw_check.probe_host_hardware()
    for key in (
        "agx_io_class",
        "metal_plugin_name",
        "metal_plugin_class_name",
        "agx_trace_code_version",
        "dual_gfx_asc",
        "gpu_peak_mhz",
        "gpu_pstate_count",
    ):
        assert key in hw_lin
        assert hw_lin[key] is None

    # Verify mocked Darwin AGX plist parsing adds zero extra AGXAccelerator syscalls
    ioreg_calls: list[str] = []

    def _fake_ioreg(io_class: str) -> dict[str, Any]:
        ioreg_calls.append(io_class)
        if io_class == "AGXAccelerator":
            return {
                "gpu-core-count": 40,
                "IOClass": "AGXAcceleratorG16X",
                "MetalPluginName": "AGXMetalG16X",
                "MetalPluginClassName": "AGXG16CDevice",
                "AGXTraceCodeVersion": "3.44.6",
            }
        return {}

    monkeypatch.setattr(hw_check.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw_check.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hw_check, "_ioreg_first_plist", _fake_ioreg)
    monkeypatch.setattr(hw_check, "_run_cmd", lambda *_a, **_kw: "")
    monkeypatch.setattr(hw_check, "_probe_metal_device_caps", lambda: {
        "supports_apple9": True,
        "supports_apple10": False,
        "supports_metal4": True,
        "supports_placement_sparse": False,
    })
    monkeypatch.setattr(hw_check, "_probe_arm_optional_features", lambda: {})
    monkeypatch.setattr(agx, "has_dual_gfx_asc", lambda: True)
    monkeypatch.setattr(agx, "read_sgx_perf_states", lambda: {"peak_mhz": 1578.0, "pstate_count": 16})

    hw_dar = hw_check.probe_host_hardware()
    assert ioreg_calls.count("AGXAccelerator") == 1
    assert hw_dar["agx_io_class"] == "AGXAcceleratorG16X"
    assert hw_dar["metal_plugin_name"] == "AGXMetalG16X"
    assert hw_dar["metal_plugin_class_name"] == "AGXG16CDevice"
    assert hw_dar["agx_trace_code_version"] == "3.44.6"
    assert hw_dar["dual_gfx_asc"] is True
    assert hw_dar["gpu_peak_mhz"] == pytest.approx(1578.0)
    assert hw_dar["gpu_pstate_count"] == 16


def test_live_non_sudo_agx_telemetry_smoke_cpu() -> None:
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        pytest.skip("Live AGX telemetry smoke runs on Apple Silicon macOS only")

    assert agx.warm_agx_telemetry() is True
    sgx = agx.read_sgx_perf_states()
    assert sgx is not None
    assert sgx["pstate_count"] >= 4
    assert sgx["peak_mhz"] >= 500.0

    perf = agx.read_agx_performance_stats()
    assert perf is not None
    assert perf["device_utilization_pct"] is not None
    assert perf["recovery_count"] is not None

    pm = agx.read_pmset_power_mode()
    assert pm is not None
    assert pm["powermode"] is not None or pm["lowpowermode"] is not None

    assert agx.has_dual_gfx_asc() in (True, False)

    # Context-manager window smoke + total-SoC J/tok + <= 5 ms steady-state overhead gate
    overheads: list[float] = []
    for _ in range(10):
        with agx.AgxTelemetryWindow(include_soc_energy=True, tokens=64) as win:
            time.sleep(0.002)
        m = win.result
        assert m is not None and m["available"] is True
        assert m["peak_mhz"] == pytest.approx(sgx["peak_mhz"])
        assert m["spill_events"] is not None and m["spill_events"] >= 0
        assert m["gpu_energy_j"] is not None and m["gpu_energy_j"] >= 0.0
        assert m["recovery_delta"] is not None and m["recovery_delta"] >= 0
        assert m["gpu_j_per_tok"] is not None and m["gpu_j_per_tok"] >= 0.0
        if m["soc_energy_j"] is not None:
            assert m["soc_energy_j"] >= m["gpu_energy_j"]
            assert m["soc_power_w"] is not None and m["soc_power_w"] >= 0.0
            assert m["soc_j_per_tok"] is not None and m["soc_j_per_tok"] >= m["gpu_j_per_tok"]
            assert isinstance(m["soc_energy_components"], list) and len(m["soc_energy_components"]) >= 2
        overheads.append(float(m["sampler_overhead_ms"]))
    overheads.sort()
    assert overheads[len(overheads) // 2] <= 5.0, f"Median sampler overhead > 5 ms: {overheads}"

    # Live hw_check probe populates the new AGX/sgx fields
    live_hw = hw_check.probe_host_hardware()
    assert live_hw["agx_io_class"] is not None
    assert live_hw["metal_plugin_name"] is not None
    assert live_hw["metal_plugin_class_name"] is not None
    assert live_hw["agx_trace_code_version"] is not None
    assert live_hw["dual_gfx_asc"] in (True, False)
    assert live_hw["gpu_peak_mhz"] is not None and live_hw["gpu_peak_mhz"] >= 500.0
    assert live_hw["gpu_pstate_count"] is not None and live_hw["gpu_pstate_count"] >= 4


# ---------------------------------------------------------------------------
# Part B: bench.py & roofline.py Quiescence, Telemetry, Flags & DVFS Pre-Warm
# ---------------------------------------------------------------------------


def test_check_system_quiescence_detects_low_cpu_gpu_contention_and_opts_out_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared import bench

    idle_ps = (
        "USER PID %CPU %MEM VSZ RSS TT STAT STARTED TIME COMMAND\n"
        "user 424242 1.2 1.0 100 200 ?? S 10:00 0:05 /venv/bin/python metal_worker.py\n"
    )
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_kw: idle_ps)

    # 1. Idle GPU (0% or 4%) -> clean (0 warnings)
    assert bench.check_system_quiescence(agx_stats_reader=lambda: {"device_utilization_pct": 0}) == []
    assert bench.check_system_quiescence(agx_stats_reader=lambda: {"device_utilization_pct": 4}) == []

    # 2. Active low-CPU Metal workload (Device Utilization % >= 5%) -> flagged cleanly without PII
    warns = bench.check_system_quiescence(
        agx_stats_reader=lambda: {
            "device_utilization_pct": 63,
            "renderer_utilization_pct": 58,
            "tiler_utilization_pct": 12,
            "in_use_system_memory_bytes": 4 * (1024**3),
        }
    )
    assert len(warns) == 1
    assert "GPU_CONTENTION" in warns[0]
    assert "Device Utilization=63%" in warns[0]
    assert ("/" + "Users/") not in warns[0]

    # 3. Also accepts raw IORegistry key names (`Device Utilization %`)
    warns_raw = bench.check_system_quiescence(agx_stats_reader=lambda: {"Device Utilization %": 5})
    assert len(warns_raw) == 1 and "Device Utilization=5%" in warns_raw[0]

    # 4. Monkeypatching bench.read_agx_performance_stats directly also works
    monkeypatch.setattr(bench, "read_agx_performance_stats", lambda: {"device_utilization_pct": 22})
    warns_mp = bench.check_system_quiescence()
    assert len(warns_mp) == 1 and "Device Utilization=22%" in warns_mp[0]

    # 5. Clean opt-out via check_gpu=False
    assert (
        bench.check_system_quiescence(
            check_gpu=False,
            agx_stats_reader=lambda: {"device_utilization_pct": 99},
        )
        == []
    )

    # 6. Graceful fallback if AGX stats reader raises or returns None
    assert bench.check_system_quiescence(agx_stats_reader=lambda: None) == []
    assert (
        bench.check_system_quiescence(
            agx_stats_reader=lambda: (_ for _ in ()).throw(RuntimeError("iokit boom"))
        )
        == []
    )


def test_check_system_quiescence_fast_worker_parity_and_agx_settle_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared import bench

    header = "USER PID %CPU %MEM VSZ RSS TT STAT STARTED TIME COMMAND"

    # 1. Exact advisory boundary checks matching fast-worker:
    #    WindowServer 79.9% (< 80%), IDE helper 60.0% (<= 60%), Chromium GPU helper 14.9% (< 15%),
    #    and dormant 0.0% Chromium helper with AGX < 5% -> clean.
    desktop_ps = "\n".join(
        [
            header,
            "_windowserver 394 79.9 1.2 1000 2000 ?? R 10:00 1:00 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer -daemon",
            "dev 83666 60.0 2.0 2000 3000 ?? R 10:00 1:00 /Applications/CodeEditor.app/Contents/Frameworks/CodeEditor Helper (Renderer).app/Contents/MacOS/CodeEditor Helper (Renderer) --type=renderer",
            "dev 90123 14.9 0.8 1000 1500 ?? S 10:00 0:10 /Applications/Arc.app/Contents/Frameworks/Arc Helper (GPU).app/Contents/MacOS/Arc Helper (GPU)",
            "dev 90125 0.0 0.8 1000 1500 ?? S 10:00 0:00 /Applications/Arc.app/Contents/Frameworks/Arc Helper (GPU).app/Contents/MacOS/Arc Helper (GPU)",
        ]
    )
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_kw: desktop_ps)
    assert bench.check_system_quiescence(agx_stats_reader=lambda: {"device_utilization_pct": 0}) == []

    # 2. Above-threshold boundaries & Row-61 binary lists remain strictly fail-closed:
    #    WindowServer 80.0%, IDE helper 60.1%, browser 15.0%, non-UI language_server 50.0%,
    #    mediaanalysisd/photoanalysisd 12.0%, ANECompilerService 18.0%, arbitrary ffmpeg 45.0%.
    for pid, line in (
        (
            "394",
            "_windowserver 394 80.0 1.2 1000 2000 ?? R 10:00 1:00 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer -daemon",
        ),
        (
            "83667",
            "dev 83667 60.1 2.0 2000 3000 ?? R 10:00 1:00 /Applications/CodeEditor.app/Contents/Frameworks/CodeEditor Helper (Renderer).app/Contents/MacOS/CodeEditor Helper (Renderer) --type=renderer",
        ),
        (
            "90124",
            "dev 90124 15.0 0.8 1000 1500 ?? R 10:00 0:10 /Applications/Arc.app/Contents/Frameworks/Arc Helper (GPU).app/Contents/MacOS/Arc Helper (GPU)",
        ),
        (
            "83668",
            "dev 83668 50.0 2.0 2000 3000 ?? R 10:00 0:30 /Applications/CodeEditor.app/Contents/Resources/bin/language_server --stdio",
        ),
        (
            "59322",
            "dev 59322 12.0 1.5 2000 3000 ?? R 10:00 0:40 /System/Library/PrivateFrameworks/MediaAnalysis.framework/Versions/A/mediaanalysisd",
        ),
        (
            "59323",
            "dev 59323 8.0 1.5 2000 3000 ?? R 10:00 0:40 /System/Library/PrivateFrameworks/PhotoAnalysis.framework/Versions/A/photoanalysisd",
        ),
        (
            "59324",
            "root 59324 18.0 1.0 1000 2000 ?? R 10:00 0:15 /System/Library/PrivateFrameworks/AppleNeuralEngine.framework/XPCServices/ANECompilerService.xpc/Contents/MacOS/ANECompilerService",
        ),
        (
            "77777",
            "dev 77777 45.0 1.0 1000 2000 ?? R 10:00 0:20 /usr/local/bin/ffmpeg -i in.mp4 out.mp4",
        ),
    ):
        ps_text = f"{header}\n{line}\n"
        monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, _t=ps_text, **_kw: _t)
        warns = bench.check_system_quiescence(agx_stats_reader=lambda: {"device_utilization_pct": 0})
        assert len(warns) == 1 and f"PID={pid}" in warns[0], f"Missed blocker PID={pid}: {warns}"

    # 3. Strict headless ide_helper_block_cpu_pct=0.0 blocks IDE helpers at >= 10% (e.g. 25%)
    #    and ignores < 10% (e.g. 7%), matching fast-worker; NaN thresholds stay fail-closed;
    #    browser_block_cpu_pct=0.0 never blocks dormant 0.0% helpers.
    ide_25_ps = (
        f"{header}\n"
        "dev 83670 25.0 2.0 2000 3000 ?? R 10:00 0:10 /Applications/CodeEditor.app/Contents/Frameworks/CodeEditor Helper (Renderer).app/Contents/MacOS/CodeEditor Helper (Renderer) --type=renderer\n"
        "dev 83671 7.0 2.0 2000 3000 ?? S 10:00 0:05 /Applications/CodeEditor.app/Contents/Frameworks/CodeEditor Helper (Renderer).app/Contents/MacOS/CodeEditor Helper (Renderer) --type=renderer\n"
        "dev 90126 0.0 0.8 1000 1500 ?? S 10:00 0:00 /Applications/Arc.app/Contents/Frameworks/Arc Helper (GPU).app/Contents/MacOS/Arc Helper (GPU)\n"
    )
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_kw: ide_25_ps)
    warns_strict_ide = bench.check_system_quiescence(
        agx_stats_reader=lambda: {"device_utilization_pct": 0},
        ide_helper_block_cpu_pct=0.0,
        browser_block_cpu_pct=0.0,
    )
    assert len(warns_strict_ide) == 1 and "PID=83670" in warns_strict_ide[0]
    warns_low_ide_cap = bench.check_system_quiescence(
        agx_stats_reader=lambda: {"device_utilization_pct": 0},
        ide_helper_block_cpu_pct=5.0,
    )
    assert len(warns_low_ide_cap) == 1 and "PID=83670" in warns_low_ide_cap[0]
    warns_nan = bench.check_system_quiescence(
        agx_stats_reader=lambda: {"device_utilization_pct": 0},
        ide_helper_block_cpu_pct=float("nan"),
    )
    assert len(warns_nan) == 1 and "PID=83670" in warns_nan[0]

    ws_25_ps = f"{header}\n_windowserver 394 25.0 1.2 1000 2000 ?? R 10:00 1:00 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer -daemon\n"
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_kw: ws_25_ps)
    warns_ws_nan = bench.check_system_quiescence(
        agx_stats_reader=lambda: {"device_utilization_pct": 0},
        window_server_block_cpu_pct=float("nan"),
    )
    assert len(warns_ws_nan) == 1 and "PID=394" in warns_ws_nan[0]

    # 4. Bounded AGX settle poll: transient post-job decay (28% -> 12% -> 2%) settles to clean [].
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_kw: desktop_ps)
    slept: list[float] = []
    now = [100.0]

    def _fake_monotonic() -> float:
        return now[0]

    def _fake_sleep(dt: float) -> None:
        slept.append(float(dt))
        now[0] += float(dt)

    monkeypatch.setattr(bench.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(bench.time, "sleep", _fake_sleep)

    decay_samples = iter([{"device_utilization_pct": 28}, {"device_utilization_pct": 12}, {"device_utilization_pct": 2}])
    assert (
        bench.check_system_quiescence(
            agx_stats_reader=lambda: next(decay_samples),
            agx_settle_sec=2.0,
            agx_settle_interval_sec=0.25,
        )
        == []
    )
    assert len(slept) == 2

    # 5. Sustained AGX load (>= 5% throughout settle window) stays fail-closed.
    slept.clear()
    now[0] = 200.0
    sustained = bench.check_system_quiescence(
        agx_stats_reader=lambda: {"device_utilization_pct": 63},
        agx_settle_sec=1.0,
        agx_settle_interval_sec=0.5,
    )
    assert len(sustained) == 1 and "Device Utilization=63%" in sustained[0]
    assert len(slept) == 2

    # 6. Retry exception or transient None/malformed sample MUST preserve confirmed gpu_warn (never fail open).
    slept.clear()
    now[0] = 300.0
    retry_err_calls = [0]

    def _flaky_agx_err() -> dict[str, int]:
        retry_err_calls[0] += 1
        if retry_err_calls[0] == 1:
            return {"device_utilization_pct": 41}
        raise RuntimeError("transient iokit error")

    warns_err = bench.check_system_quiescence(
        agx_stats_reader=_flaky_agx_err,
        agx_settle_sec=1.0,
        agx_settle_interval_sec=0.25,
    )
    assert len(warns_err) == 1 and "Device Utilization=41%" in warns_err[0]
    assert len(slept) == 1

    slept.clear()
    now[0] = 400.0
    none_samples = iter([{"device_utilization_pct": 37}, None, {}, {"device_utilization_pct": 37}])
    warns_none = bench.check_system_quiescence(
        agx_stats_reader=lambda: next(none_samples, None),
        agx_settle_sec=0.75,
        agx_settle_interval_sec=0.25,
    )
    assert len(warns_none) == 1 and "Device Utilization=37%" in warns_none[0]

    # 7. Non-finite or negative settle parameters never sleep and stay fail-closed.
    slept.clear()
    for bad_settle in (-1.0, float("nan")):
        warns_bad = bench.check_system_quiescence(
            agx_stats_reader=lambda: {"device_utilization_pct": 55},
            agx_settle_sec=bad_settle,
            agx_settle_interval_sec=float("nan"),
        )
        assert len(warns_bad) == 1 and "Device Utilization=55%" in warns_bad[0]
    assert slept == []

    # 8. If a process contender already exists, skip AGX settle sleep immediately and report both.
    slept.clear()
    busy_ps = f"{header}\nuser 999999 42.0 1.0 100 200 ?? R 10:00 0:10 /venv/bin/python -c import mlx\n"
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_kw: busy_ps)
    both = bench.check_system_quiescence(
        agx_stats_reader=lambda: {"device_utilization_pct": 45},
        agx_settle_sec=2.0,
        agx_settle_interval_sec=0.5,
    )
    assert len(both) == 2
    assert slept == []


def test_collect_env_telemetry_adds_pmset_thermal_and_agx_fields_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared import bench

    monkeypatch.setattr(
        bench,
        "read_pmset_power_mode",
        lambda: {"powermode": 2, "lowpowermode": 0, "powermode_name": "high_power"},
    )
    telem = bench.collect_env_telemetry()
    for key in (
        "brand",
        "macos_version",
        "mlx_version",
        "pmset_powermode",
        "pmset_lowpowermode",
        "pmset_powermode_name",
        "thermal_state",
        "thermal_state_raw",
        "thermal_state_source",
        "agx_trace_code_version",
        "dual_gfx_asc",
        "gpu_peak_mhz",
        "gpu_pstate_count",
    ):
        assert key in telem
    assert telem["pmset_powermode"] == 2
    assert telem["pmset_lowpowermode"] == 0
    assert telem["pmset_powermode_name"] == "high_power"
    assert telem["thermal_state"] in ("nominal", "fair", "serious", "critical", None)


def test_interleaved_abba_agx_telemetry_flags_and_prewarm_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared import bench

    # 1. Pure aggregation & flagging unit tests: clean vs recovery vs >10% MHz mismatch
    clean = bench._summarize_abba_agx_telemetry(
        [
            {
                "agx_telemetry": {
                    "active_mhz": 1578.0,
                    "cltm_clamped_frac": 0.0,
                    "ivdm_throttles": 0,
                    "recovery_delta": 0,
                    "spill_events": 0,
                    "gpu_energy_j": 0.4,
                    "gpu_power_w": 20.0,
                    "sampler_overhead_ms": 0.8,
                }
            }
        ],
        [
            {
                "agx_telemetry": {
                    "active_mhz": 1540.0,
                    "cltm_clamped_frac": 0.0,
                    "ivdm_throttles": 0,
                    "recovery_delta": 0,
                    "spill_events": 0,
                    "gpu_energy_j": 0.38,
                    "gpu_power_w": 19.0,
                    "sampler_overhead_ms": 0.9,
                }
            }
        ],
        dvfs_prewarm_ms=15.0,
    )
    assert clean["available"] is True
    assert clean["valid"] is True
    assert clean["flags"] == []
    assert clean["mhz_mismatch_pct"] < 5.0
    assert clean["dvfs_prewarm_ms"] == 15.0

    flagged = bench._summarize_abba_agx_telemetry(
        [
            {
                "agx_telemetry": {
                    "active_mhz": 1578.0,
                    "cltm_clamped_frac": 0.25,
                    "ivdm_throttles": 3,
                    "recovery_delta": 1,
                    "spill_events": 2,
                    "gpu_energy_j": 0.5,
                    "gpu_power_w": 25.0,
                    "sampler_overhead_ms": 1.0,
                }
            }
        ],
        [
            {
                "agx_telemetry": {
                    "active_mhz": 796.0,
                    "cltm_clamped_frac": 0.0,
                    "ivdm_throttles": 0,
                    "recovery_delta": 0,
                    "spill_events": 0,
                    "gpu_energy_j": 0.2,
                    "gpu_power_w": 10.0,
                    "sampler_overhead_ms": 1.1,
                }
            }
        ],
        dvfs_prewarm_ms=0.0,
    )
    assert flagged["valid"] is False
    assert flagged["total_recovery_delta"] == 1
    assert flagged["total_spill_events"] == 2
    assert flagged["total_ivdm_throttles"] == 3
    assert flagged["max_cltm_clamped_frac"] == pytest.approx(0.25)
    assert any("gpu_recovery_detected" in f for f in flagged["flags"])
    assert any("dvfs_mhz_mismatch_gt_10pct" in f for f in flagged["flags"])

    # 2. Mocked interleaved_abba with explicit dvfs_prewarm_ms=15.0 and mocked telemetry window
    prewarm_calls: list[float] = []

    class _FakeWindow:
        def __init__(self) -> None:
            self.result: dict[str, Any] | None = None

        def start(self) -> _FakeWindow:
            return self

        def stop(self) -> dict[str, Any]:
            self.result = {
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
                "gpu_energy_j": 0.05,
                "gpu_power_w": 12.0,
                "sampler_overhead_ms": 0.65,
            }
            return self.result

    monkeypatch.setattr(bench, "AgxTelemetryWindow", _FakeWindow)
    monkeypatch.setattr(bench, "warm_agx_telemetry", lambda: True)
    monkeypatch.setattr(
        bench,
        "gpu_dvfs_prewarm",
        lambda dur, **_kw: prewarm_calls.append(float(dur)) or True,
    )

    # Avoid real MLX GPU matmul for prewarm buffer init in this pure CPU test
    import mlx.core as mx

    monkeypatch.setattr(mx, "ones", lambda shape, dtype=None: None)
    monkeypatch.setattr(mx, "matmul", lambda a, b: None)
    monkeypatch.setattr(mx, "eval", lambda *args: None)
    monkeypatch.setattr(mx, "synchronize", lambda: None)
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 0)

    res = bench.interleaved_abba(
        lambda: {"v": 1},
        lambda: {"v": 2},
        warmup=False,
        rounds=2,
        include_telemetry=False,
        dvfs_prewarm_ms=15.0,
    )
    assert len(prewarm_calls) == 4 and all(d == 15.0 for d in prewarm_calls)
    assert res["agx_telemetry"]["available"] is True
    assert res["agx_telemetry"]["valid"] is True
    assert res["agx_telemetry"]["dvfs_prewarm_ms"] == 15.0
    assert res["agx_telemetry"]["A_median"]["active_mhz"] == pytest.approx(1578.0)
    assert all("agx_telemetry" in r for r in res["A_runs"] + res["B_runs"])


def test_roofline_measure_gemm_ceilings_prewarm_and_telemetry_wiring_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    from fast_shared import roofline

    sig = inspect.signature(roofline.measure_gemm_ceilings)
    assert "dvfs_prewarm_ms" in sig.parameters
    assert float(sig.parameters["dvfs_prewarm_ms"].default) >= 15.0
    assert "collect_agx_telemetry" in sig.parameters

    prewarm_calls: list[float] = []

    class _FakeWin:
        def start(self) -> _FakeWin:
            return self

        def stop(self) -> dict[str, Any]:
            return {
                "available": True,
                "active_mhz": 1578.0,
                "peak_mhz": 1578.0,
                "active_mhz_pct_of_peak": 100.0,
                "cltm_clamped_frac": 0.0,
                "cltm_clamped": False,
                "gpu_energy_j": 0.12,
                "spill_events": 0,
                "recovery_delta": 0,
            }

    class _FakeArr:
        @property
        def T(self) -> _FakeArr:
            return self

        def astype(self, _dt: Any) -> _FakeArr:
            return self

    import mlx.core as mx

    monkeypatch.setattr(roofline, "probe_host_hardware", lambda: {"mlx_enable_tf32": True, "mlx_metal_no_nax": False})
    monkeypatch.setattr(roofline, "supports_metal4_fp16", lambda _h: False)
    monkeypatch.setattr(roofline, "supports_metal4_bf16", lambda _h: False)
    monkeypatch.setattr(roofline, "warm_agx_telemetry", lambda: True)
    monkeypatch.setattr(roofline, "AgxTelemetryWindow", _FakeWin)
    monkeypatch.setattr(
        roofline,
        "gpu_dvfs_prewarm",
        lambda dur, **_kw: prewarm_calls.append(float(dur)) or True,
    )
    monkeypatch.setattr(roofline, "_bench_pipe_ms", lambda _fn, **_kw: 1.0)
    monkeypatch.setattr(mx.random, "normal", lambda _shape: _FakeArr())
    monkeypatch.setattr(mx, "quantize", lambda _w, **_kw: (_FakeArr(), _FakeArr(), _FakeArr()))
    monkeypatch.setattr(mx, "ones", lambda _shape, dtype=None: _FakeArr())
    monkeypatch.setattr(mx, "array", lambda _val, dtype=None: _FakeArr())
    monkeypatch.setattr(mx, "matmul", lambda _a, _b: _FakeArr())
    monkeypatch.setattr(mx, "eval", lambda *args: None)
    monkeypatch.setattr(mx, "synchronize", lambda: None)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)

    out = roofline.measure_gemm_ceilings([1, 16, 32, 128], k_dim=256, n_dim=256)
    # Pre-warm runs for small M=1, 16, 32 (3 calls), NOT needed again for large M=128
    assert len(prewarm_calls) == 3 and all(d == 15.0 for d in prewarm_calls)
    assert out["dvfs_prewarm_ms"] == 15.0
    assert out["agx_telemetry"]["available"] is True
    assert out["agx_telemetry"]["median_active_mhz"] == pytest.approx(1578.0)
    assert out["agx_telemetry"]["any_cltm_clamped"] is False
    assert len(out["rows"]) == 4
    for row in out["rows"]:
        assert row["gpuph_active_mhz"] == pytest.approx(1578.0)
        assert row["gpu_cltm_clamped_frac"] == 0.0
        assert row["gpu_cltm_clamped"] is False


def test_compute_soc_energy_metrics_gpu_vs_total_soc_j_per_tok_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Full GPU + CPU + ANE + DRAM total-SoC rollup avoids double-counting GPU (uses max(agx, pmgr) + gpu_sram)
    full = agx.compute_soc_energy_metrics(
        gpu_energy_j=1.2,
        gpu_pmgr_energy_j=1.0,
        gpu_sram_energy_j=0.1,
        cpu_energy_j=2.5,
        ane_energy_j=0.4,
        dram_energy_j=0.8,
        elapsed_s=0.5,
        tokens=100,
    )
    assert full["gpu_energy_j"] == pytest.approx(1.2)
    assert full["gpu_power_w"] == pytest.approx(2.4)
    assert full["gpu_j_per_tok"] == pytest.approx(0.012)
    # 1.2 (max GPU) + 0.1 (GPU SRAM) + 2.5 (CPU) + 0.4 (ANE) + 0.8 (DRAM) = 5.0 J
    assert full["soc_energy_j"] == pytest.approx(5.0)
    assert full["soc_power_w"] == pytest.approx(10.0)
    assert full["soc_j_per_tok"] == pytest.approx(0.05)
    assert full["soc_energy_j"] >= full["gpu_energy_j"]
    assert full["soc_j_per_tok"] >= full["gpu_j_per_tok"]
    assert full["soc_energy_components"] == ["ane", "cpu", "dram", "gpu", "gpu_sram"]

    # 2. GPU-only rails MUST NOT mislabel GPU energy as total-SoC package energy
    gpu_only = agx.compute_soc_energy_metrics(
        gpu_energy_j=0.8,
        gpu_pmgr_energy_j=None,
        gpu_sram_energy_j=None,
        cpu_energy_j=None,
        ane_energy_j=None,
        dram_energy_j=None,
        elapsed_s=0.2,
        tokens=40,
    )
    assert gpu_only["gpu_energy_j"] == pytest.approx(0.8)
    assert gpu_only["gpu_j_per_tok"] == pytest.approx(0.02)
    assert gpu_only["soc_energy_j"] is None
    assert gpu_only["soc_power_w"] is None
    assert gpu_only["soc_j_per_tok"] is None

    # 3. Missing or zero tokens yield None J/tok without ZeroDivisionError
    no_tok = agx.compute_soc_energy_metrics(
        gpu_energy_j=1.0,
        cpu_energy_j=2.0,
        dram_energy_j=0.5,
        elapsed_s=0.5,
        tokens=0,
    )
    assert no_tok["gpu_j_per_tok"] is None
    assert no_tok["soc_j_per_tok"] is None
    assert no_tok["soc_energy_j"] == pytest.approx(3.5)

    # 4. Graceful None off-macOS with include_soc_energy=True and tokens set
    monkeypatch.setattr(agx.platform, "system", lambda: "Linux")
    with agx.AgxTelemetryWindow(include_soc_energy=True, tokens=64) as win_linux:
        pass
    assert win_linux.result is None


def test_roofline_slc_rotation_dual_engine_and_measure_dram_bw_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_shared import roofline

    # 1. >=3x chip SLC out-of-cache policy across Apple Silicon tiers
    pol_m4_pro = roofline.resolve_slc_rotation_policy({"brand": "Apple M4 Pro", "gpu_cores": 20, "mem_gb": 48})
    assert pol_m4_pro["slc_bytes"] == 24 * 1024 * 1024
    assert pol_m4_pro["min_out_of_cache_mb"] >= 72

    pol_m5_base = roofline.resolve_slc_rotation_policy({"brand": "Apple M5", "gpu_cores": 10, "mem_gb": 24})
    assert pol_m5_base["slc_bytes"] == 16 * 1024 * 1024
    assert pol_m5_base["min_out_of_cache_mb"] >= 48

    pol_m4_max = roofline.resolve_slc_rotation_policy({"brand": "Apple M4 Max", "gpu_cores": 40, "mem_gb": 128})
    assert pol_m4_max["slc_bytes"] == 48 * 1024 * 1024
    assert pol_m4_max["min_out_of_cache_mb"] >= 144

    # 2. Multi-buffer rotation defeats single-buffer SLC mirages and ensures an out-of-cache size is probed
    plan = roofline.plan_dram_bw_probe_sizes([16], min_out_of_cache_mb=72, enforce_slc_rotation=True)
    assert len(plan) == 2
    assert plan[0]["mb"] == 16 and plan[0]["rotation_slots"] == 5 and plan[0]["working_set_mb"] == 80
    assert plan[0]["exceeds_3x_slc"] is True
    assert plan[1]["mb"] == 72 and plan[1]["rotation_slots"] == 1 and plan[1]["working_set_mb"] == 72

    # 3. Distinct GPU unified-DRAM vs ANE dual-ridge roofline descriptors
    eng = roofline.build_engine_rooflines(
        {"brand": "Apple M4 Pro", "gpu_cores": 20, "gpu_family": "Apple9", "ane_cores": 16, "ane_arch": "H16G", "mem_gb": 48}
    )
    assert eng["gpu"]["engine"] == "gpu"
    assert eng["gpu"]["roofline_domain"] == "gpu_unified_dram"
    assert eng["gpu"]["min_out_of_cache_mb"] >= 72
    assert eng["ane"]["engine"] == "ane"
    assert eng["ane"]["roofline_domain"] == "ane_dual_ridge"
    assert eng["ane"]["ridge_model"] == "dual_ridge_activation_vs_weight_stream"
    assert eng["ane"]["available"] is True and eng["ane"]["ane_cores"] == 16

    # 4. Mocked pure-CPU `measure_dram_bw`: >=15 ms DVFS prewarm, >=3x SLC rotation, AGX SoC telemetry, BW sanity gate
    import mlx.core as mx

    prewarm_calls: list[float] = []
    alloc_counts: list[int] = []

    class _FakeWin:
        def __init__(self, **_kw: Any) -> None:
            pass

        def start(self) -> _FakeWin:
            return self

        def stop(self) -> dict[str, Any]:
            return {
                "available": True,
                "active_mhz": 1578.0,
                "peak_mhz": 1578.0,
                "active_mhz_pct_of_peak": 100.0,
                "cltm_clamped": False,
                "recovery_delta": 0,
                "gpu_energy_j": 0.25,
                "soc_energy_j": 0.60,
                "soc_energy_components": ["ane", "cpu", "dram", "gpu"],
                "sampler_overhead_ms": 3.4,
            }

    def _fake_ones(shape: Any, dtype: Any = None) -> tuple[Any, Any]:
        alloc_counts.append(len(shape) if isinstance(shape, tuple) else 1)
        return (shape, dtype)

    def _fake_kernel(**_kw: Any) -> Any:
        def _call(**_ckw: Any) -> list[int]:
            return [0]

        return _call

    monkeypatch.setattr(roofline, "warm_agx_telemetry", lambda: True)
    monkeypatch.setattr(roofline, "AgxTelemetryWindow", _FakeWin)
    monkeypatch.setattr(roofline, "gpu_dvfs_prewarm", lambda dur, **_kw: prewarm_calls.append(float(dur)) or True)
    monkeypatch.setattr(mx.fast, "metal_kernel", _fake_kernel)
    monkeypatch.setattr(mx, "ones", _fake_ones)
    monkeypatch.setattr(mx, "sum", lambda x: x)
    monkeypatch.setattr(mx, "eval", lambda *args: None)
    monkeypatch.setattr(mx, "synchronize", lambda: None)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)

    # Realistic ~230 GB/s read on M4 Pro (273 GB/s nominal): bw_sanity MUST pass
    bench_ms_realistic = iter([0.075, 0.072, 0.160, 0.340, 0.330, 0.700])
    monkeypatch.setattr(roofline, "_bench_ms", lambda _fn, **_kw: next(bench_ms_realistic))
    m4_host = {"brand": "Apple M4 Pro", "gpu_cores": 20, "mem_gb": 48}
    out_ok = roofline.measure_dram_bw([16, 72], dvfs_prewarm_ms=5.0, host=m4_host)
    assert out_ok["engine"] == "gpu"
    assert out_ok["roofline_domain"] == "gpu_unified_dram"
    assert out_ok["dvfs_prewarm_ms"] == 15.0
    assert out_ok["dvfs_prewarm_ran"] is True
    assert len(prewarm_calls) == 2 and all(d == 15.0 for d in prewarm_calls)
    assert out_ok["rows"][0]["rotation_slots"] == 5
    assert out_ok["rows"][0]["working_set_mb"] == 80
    assert out_ok["rows"][1]["rotation_slots"] == 1
    assert out_ok["bw_sanity"]["ok"] is True
    assert out_ok["bw_sanity"]["suspect"] is False
    assert out_ok["agx_telemetry"]["soc_energy_j"] == pytest.approx(0.60)
    # 5 slots * 2 rings (a_ring + u4_ring) for 16 MiB + 1 slot * 2 rings for 72 MiB = 12 allocations
    assert len(alloc_counts) == 12

    # Impossible ~750 GB/s on 72 MiB (>1.05x M4 Pro 273 GB/s DRAM peak) MUST trigger SUSPECT_DCE_OR_CACHE_HIT
    bench_ms_mirage = iter([0.100, 0.100, 0.200])
    monkeypatch.setattr(roofline, "_bench_ms", lambda _fn, **_kw: next(bench_ms_mirage))
    out_bad = roofline.measure_dram_bw([72], dvfs_prewarm_ms=15.0, host=m4_host)
    assert out_bad["bw_sanity"]["suspect"] is True
    assert out_bad["bw_sanity"]["ok"] is False
    assert out_bad["rows"][0]["bw_sanity_ok"] is False
    assert any("SUSPECT_DCE_OR_CACHE_HIT" in w for w in out_bad["bw_sanity"]["warnings"])

