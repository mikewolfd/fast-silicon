"""Tests for self-contained telemetry, Row-61 quiescence, burden classification, and server eviction."""

from __future__ import annotations

import concurrent.futures
import fcntl
import http.client
import http.server
import json
import os
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from fast_worker.eviction import EvictionResult, IdleEvictHttpHook, ServerEvictionHook
from fast_worker.quiescence import (
    BURDEN_STATES,
    CONTENDER_CATEGORIES,
    BurdenAssessment,
    BurdenThresholds,
    ContenderProcess,
    QuiescenceReport,
    _extract_cmd_base,
    assess_host_burden,
    check_external_flock,
    classify_contender_process,
    scan_quiescence,
)
from fast_worker.telemetry import (
    DarwinTelemetryProbe,
    HostBurdenSample,
    HostHardwareProfile,
    LinuxTelemetryProbe,
    ProcessInfo,
    TelemetryProbe,
    _DarwinIOReportReader,
    _SwapDeltaTracker,
    compute_cpu_util_pct,
    create_telemetry_probe,
    detect_apple_silicon_profile,
    parse_cgroup_cpu_max,
    parse_cgroup_v1_cpu_quota,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
    parse_proc_pid_stat,
    parse_proc_stat,
    parse_ps_aux_lines,
    parse_ps_axo_lines,
    parse_vm_stat64_bytes,
    parse_xsw_usage,
    read_vm_swap_disk_free_mib,
    sanitize_node_id,
    scan_weight_dirs,
)


# ---------------------------------------------------------------------------
# 1. Zero-Dependency Isolation & Serialization Round-Trips
# ---------------------------------------------------------------------------


def test_zero_forbidden_imports_in_process_and_fresh_subprocess() -> None:
    """Ensure fast_worker telemetry/quiescence/eviction never pull fast_shared, mlx, or numpy."""
    for mod_name in ("fast_shared", "mlx", "numpy"):
        assert mod_name not in sys.modules

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    code = (
        "import sys; "
        "import fast_worker.telemetry, fast_worker.quiescence, fast_worker.eviction; "
        "bad = [m for m in ('fast_shared', 'mlx', 'numpy') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports present: {bad}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_all_dataclasses_json_round_trip() -> None:
    hw = HostHardwareProfile(
        os="Darwin",
        arch="arm64",
        hostname="lab-node-01.local",
        node_id="lab-node-01",
        brand="Apple M4 Pro",
        chip_family="M4 Pro",
        hw_model="Mac16,8",
        mem_gb=48.0,
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_eff_cores=True,
        gpu_cores=20,
        has_nax=False,
        ane_cores=16,
        os_version="26.6",
        cgroup_cpu_limit=None,
        has_weights=["org/model-a"],
    )
    assert HostHardwareProfile.from_dict(json.loads(json.dumps(hw.to_dict()))) == hw

    sample = HostBurdenSample(
        timestamp=1700000000.5,
        free_uma_gb=24.5,
        total_mem_gb=48.0,
        swap_used_mib=128.25,
        swap_total_mib=1024.0,
        swap_free_mib=895.75,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        cpu_load_1m=1.25,
        cpu_util_pct=14.2,
        agx_device_util_pct=2.0,
        agx_renderer_util_pct=1.0,
        agx_alloc_mem_gb=1.5,
        agx_in_use_mem_gb=0.9,
        agx_recovery_count=0,
        gpu_active_mhz=618.0,
        gpu_cltm_clamped_frac=0.0,
        gpu_power_w=3.2,
        power_mode="normal",
        sample_ms=0.85,
    )
    assert HostBurdenSample.from_dict(json.loads(json.dumps(sample.to_dict()))) == sample
    node_tel = sample.to_node_telemetry()
    assert node_tel.swap_free_mib == 895.75
    assert node_tel.swap_used_mib == 128.25
    assert node_tel.free_uma_gb == 24.5

    proc = ProcessInfo(
        pid=1234,
        ppid=1,
        pgid=1234,
        cpu_pct=12.5,
        rss_mib=64.0,
        phys_footprint_mib=48.5,
        command="python3 worker.py",
        priority=31,
    )
    assert ProcessInfo.from_dict(json.loads(json.dumps(proc.to_dict()))) == proc

    contender = ContenderProcess(
        pid=2222,
        ppid=1,
        pgid=2222,
        cpu_pct=22.0,
        category="browser",
        command="Google Chrome Helper (GPU)",
    )
    assert ContenderProcess.from_dict(json.loads(json.dumps(contender.to_dict()))) == contender

    qrep = QuiescenceReport(
        quiescent=False,
        contender_count=1,
        categories=["browser"],
        contenders=[contender],
        agx_util_pct=1.0,
        external_flock_held=False,
        reason="external_contenders:browser",
    )
    assert QuiescenceReport.from_dict(json.loads(json.dumps(qrep.to_dict()))) == qrep

    thresholds = BurdenThresholds(
        max_uma_fraction=0.75,
        min_free_mem_gb=6.0,
        min_free_swap_mb=2048.0,
    )
    assert BurdenThresholds.from_dict(json.loads(json.dumps(thresholds.to_dict()))) == thresholds

    assessment = BurdenAssessment(
        burden_state="contended_external",
        allow_gpu=True,
        allow_cpu=True,
        allow_ane=True,
        allow_strict_bench=False,
        reasons=["external_contenders:browser"],
        telemetry=sample,
        quiescence=qrep,
    )
    assert BurdenAssessment.from_dict(json.loads(json.dumps(assessment.to_dict()))) == assessment

    ev_res = EvictionResult(
        url="http://127.0.0.1:8080",
        ok=True,
        state="UNLOADED",
        evicted=True,
        active_requests=0,
        attempts=2,
        elapsed_ms=14.3,
        reason="unloaded",
        detail=None,
    )
    assert EvictionResult.from_dict(json.loads(json.dumps(ev_res.to_dict()))) == ev_res


# ---------------------------------------------------------------------------
# 2. Pure Cross-Platform Parsers (Darwin + Linux + M5 Pro/Max)
# ---------------------------------------------------------------------------


def test_apple_silicon_chip_detection_and_m5_pro_max_no_eff_cores() -> None:
    m4_pro = detect_apple_silicon_profile(
        "Apple M4 Pro",
        hw_model="Mac16,8",
        perflevel0_cpu=10,
        perflevel1_cpu=4,
        perflevel1_name="Efficiency",
        total_cores=14,
        agx_metal_plugin="AGXMetalG16X",
    )
    assert m4_pro["chip_family"] == "M4 Pro"
    assert m4_pro["has_nax"] is False
    assert m4_pro["perf_cores"] == 10
    assert m4_pro["eff_cores"] == 4
    assert m4_pro["has_eff_cores"] is True

    base_m5 = detect_apple_silicon_profile(
        "Apple M5",
        hw_model="Mac17,2",
        perflevel0_cpu=4,
        perflevel1_cpu=6,
        perflevel1_name="Efficiency",
        total_cores=10,
    )
    assert base_m5["chip_family"] == "M5"
    assert base_m5["has_nax"] is True
    assert base_m5["perf_cores"] == 4
    assert base_m5["eff_cores"] == 6
    assert base_m5["has_eff_cores"] is True

    # M5 Pro with eff_cores=0
    m5_pro_zero = detect_apple_silicon_profile(
        "Apple M5 Pro",
        hw_model="Mac17,5",
        perflevel0_cpu=18,
        perflevel1_cpu=0,
        total_cores=18,
    )
    assert m5_pro_zero["chip_family"] == "M5 Pro"
    assert m5_pro_zero["has_nax"] is True
    assert m5_pro_zero["perf_cores"] == 18
    assert m5_pro_zero["eff_cores"] == 0
    assert m5_pro_zero["has_eff_cores"] is False

    # M5 Max reporting 6 Super (perflevel0) + 12 Performance (perflevel1, NOT Efficiency)
    m5_max_super = detect_apple_silicon_profile(
        "Apple M5 Max",
        hw_model="Mac17,6",
        perflevel0_cpu=6,
        perflevel1_cpu=12,
        perflevel1_name="Performance",
        total_cores=18,
    )
    assert m5_max_super["chip_family"] == "M5 Max"
    assert m5_max_super["has_nax"] is True
    assert m5_max_super["perf_cores"] == 18
    assert m5_max_super["eff_cores"] == 0
    assert m5_max_super["has_eff_cores"] is False

    # Secondary Apple10 NAX detection via AGX Metal plugin / Mac17 hw_model
    unknown_g17 = detect_apple_silicon_profile(
        "Unknown SoC",
        hw_model="Mac17,9",
        total_cores=12,
        agx_metal_plugin="AGXG17SDevice",
    )
    assert unknown_g17["has_nax"] is True
    assert unknown_g17["has_eff_cores"] is False


def test_parse_xsw_usage_and_vm_stat64() -> None:
    raw = struct.pack(
        "<QQQII",
        4 * 1024 * 1024 * 1024,  # 4096 MiB total
        3 * 1024 * 1024 * 1024,  # 3072 MiB avail
        1 * 1024 * 1024 * 1024,  # 1024 MiB used
        16384,
        1,
    )
    parsed = parse_xsw_usage(raw)
    assert parsed["swap_total_mib"] == 4096.0
    assert parsed["swap_avail_mib"] == 3072.0
    assert parsed["swap_free_mib"] == 3072.0
    assert parsed["swap_used_mib"] == 1024.0
    assert parsed["pagesize"] == 16384
    assert parsed["encrypted"] is True

    with pytest.raises(ValueError):
        parse_xsw_usage(b"short")

    # Build synthetic vm_statistics64 buffer (416 bytes, 16 KiB pages)
    page_size = 16384
    pages_per_gib = (1 << 30) // page_size
    buf = bytearray(416)
    struct.pack_into("<I", buf, 0, 4 * pages_per_gib)  # free = 4 GiB
    struct.pack_into("<I", buf, 88, 1 * pages_per_gib)  # purgeable = 1 GiB
    struct.pack_into("<I", buf, 92, 1 * pages_per_gib)  # speculative = 1 GiB
    struct.pack_into("<I", buf, 128, 2 * pages_per_gib)  # compressor = 2 GiB
    struct.pack_into("<I", buf, 136, 3 * pages_per_gib)  # external = 3 GiB
    struct.pack_into("<I", buf, 140, 4 * pages_per_gib)  # internal = 4 GiB
    struct.pack_into("<Q", buf, 144, 6 * pages_per_gib)  # compressed = 6 GiB (> 2x compressor)
    # reclaimable = (4 - 1) + 3 + 1 = 7 GiB; credit = 4 // 2 = 2 GiB -> 9.0 GiB
    assert parse_vm_stat64_bytes(bytes(buf), page_size, pressure_level="normal") == 9.0
    # Under critical pressure, compression credit is disabled -> 7.0 GiB
    assert parse_vm_stat64_bytes(bytes(buf), page_size, pressure_level="critical") == 7.0


def test_swap_delta_tracker_10s_sliding_window() -> None:
    tracker = _SwapDeltaTracker(window_sec=10.0)
    assert tracker.record(100.0, now_mono=0.0) == 0.0
    assert tracker.record(120.0, now_mono=4.0) == 20.0
    assert tracker.record(180.0, now_mono=10.0) == 80.0
    # At t=15.0, anchor advances to t=4.0 (120.0) -> delta = 190 - 120 = 70.0
    assert tracker.record(190.0, now_mono=15.0) == 70.0
    # At t=25.0, anchor advances to t=15.0 (190.0) -> delta = 190 - 190 = 0.0
    assert tracker.record(190.0, now_mono=25.0) == 0.0


def test_linux_parsers_meminfo_stat_cgroup_cpuinfo_and_ps() -> None:
    meminfo = """
MemTotal:       67108864 kB
MemFree:        10485760 kB
MemAvailable:   33554432 kB
SwapTotal:       8388608 kB
SwapFree:        6291456 kB
"""
    m = parse_proc_meminfo(meminfo)
    assert m["total_mem_gb"] == 64.0
    assert m["free_uma_gb"] == 32.0
    assert m["swap_total_mib"] == 8192.0
    assert m["swap_used_mib"] == 2048.0
    assert m["swap_free_mib"] == 6144.0

    stat1 = parse_proc_stat("cpu  100 0 50 850 0 0 0 0 0 0\ncpu0 50 0 25 425 0 0 0 0 0 0\n")
    stat2 = parse_proc_stat("cpu  140 0 70 890 0 0 0 0 0 0\n")
    assert stat1 is not None and stat2 is not None
    # d_total = 100, d_idle = 40 -> 60.0% busy
    assert compute_cpu_util_pct(stat1["total"], stat1["idle_total"], stat2["total"], stat2["idle_total"]) == 60.0

    assert parse_cgroup_cpu_max("max 100000\n") is None
    assert parse_cgroup_cpu_max("250000 100000\n") == 2.5
    assert parse_cgroup_cpu_max("bad") is None
    assert parse_cgroup_v1_cpu_quota("400000", "100000") == 4.0
    assert parse_cgroup_v1_cpu_quota("-1", "100000") is None

    cpuinfo = """
processor\t: 0
model name\t: AMD EPYC 9654 96-Core Processor

processor\t: 1
model name\t: AMD EPYC 9654 96-Core Processor
"""
    ci = parse_proc_cpuinfo(cpuinfo)
    assert ci["cpu_cores"] == 2
    assert "EPYC 9654" in ci["brand"]

    # /proc/<pid>/stat with spaces and parens inside comm
    st = parse_proc_pid_stat(
        "4321 (Web (Content) Proc) S 100 4300 4300 0 -1 4194304 0 0 0 0 120 30 0 0 20 0 4 0 1000 1048576 2048"
    )
    assert st is not None
    assert st["pid"] == 4321
    assert st["comm"] == "Web (Content) Proc"
    assert st["ppid"] == 100
    assert st["pgid"] == 4300
    assert st["utime"] == 120
    assert st["stime"] == 30
    assert st["rss_pages"] == 2048

    ps_aux = """
USER       PID  %CPU %MEM      VSZ    RSS   TT  STAT STARTED      TIME COMMAND
worker     501  42.5  1.2  1000000  65536   ??  S    10:00AM   0:10.00 /usr/bin/python3 train.py --lr 1e-4
root       394  18.0  0.5   500000  32768   ??  Ss   09:00AM   5:00.00 /System/Library/WindowServer
"""
    aux_procs = parse_ps_aux_lines(ps_aux)
    assert len(aux_procs) == 2
    assert aux_procs[0].pid == 501
    assert aux_procs[0].cpu_pct == 42.5
    assert aux_procs[0].rss_mib == 64.0
    assert "train.py --lr 1e-4" in aux_procs[0].command

    ps_axo = """
  501   500   500  25.0  131072  31 /usr/bin/python3 worker.py
  502   501   500  12.5   65536   4 /bin/sleep 10
  503     1   503  99.0   16384   - /usr/bin/rt_worker
"""
    axo_procs = parse_ps_axo_lines(ps_axo)
    assert len(axo_procs) == 3
    assert axo_procs[1].ppid == 501
    assert axo_procs[1].pgid == 500
    assert axo_procs[1].priority == 4
    assert axo_procs[2].pid == 503
    assert axo_procs[2].cpu_pct == 99.0
    assert axo_procs[2].priority is None

    assert sanitize_node_id("Worker-Node_01.Example.Local") == "worker-node_01"
    assert sanitize_node_id("   ") == "node"


def test_linux_cgroup_v2_non_root_slice_and_parent_fallback(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    sys_root = tmp_path / "sys"
    (proc_root / "self").mkdir(parents=True)
    slice_dir = sys_root / "fs" / "cgroup" / "system.slice" / "worker.service"
    slice_dir.mkdir(parents=True)

    # Root has unbounded max, leaf slice has 2.5 CPU quota
    (sys_root / "fs" / "cgroup" / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (slice_dir / "cpu.max").write_text("250000 100000\n", encoding="utf-8")
    (proc_root / "self" / "cgroup").write_text(
        "0::/system.slice/worker.service\n", encoding="utf-8"
    )
    (proc_root / "cpuinfo").write_text("processor : 0\nmodel name : Test CPU\n", encoding="utf-8")
    (proc_root / "meminfo").write_text("MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n", encoding="utf-8")

    probe = LinuxTelemetryProbe(proc_root=proc_root, sys_root=sys_root)
    assert probe.probe_hardware().cgroup_cpu_limit == 2.5

    # When leaf slice is unbounded ("max"), walk up to parent slice before root
    (slice_dir / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (sys_root / "fs" / "cgroup" / "system.slice" / "cpu.max").write_text(
        "300000 100000\n", encoding="utf-8"
    )
    assert probe.probe_hardware(refresh=True).cgroup_cpu_limit == 3.0


def test_host_burden_sample_from_dict_none_coalescing_and_cf_type_guards() -> None:
    sample = HostBurdenSample.from_dict({"vm_pressure": None, "thermal_state": None})
    assert sample.vm_pressure == "unknown"
    assert sample.thermal_state == "unknown"

    # Verify CFTypeID guards prevent calling CFNumberGetValue / CFStringGetCString on mismatched types
    class _FakeCF:
        def __init__(self) -> None:
            self.released: list[int] = []

        def CFDictionaryGetValue(self, _d: int, _k: int) -> int:
            return 12345

        def CFGetTypeID(self, _p: int) -> int:
            return 999  # neither CFNumber nor CFString

        def CFNumberGetTypeID(self) -> int:
            return 1

        def CFStringGetTypeID(self) -> int:
            return 2

        def CFNumberGetValue(self, *_args: Any) -> bool:
            raise AssertionError("CFNumberGetValue must not be called on non-CFNumber")

        def CFStringGetCString(self, *_args: Any) -> bool:
            raise AssertionError("CFStringGetCString must not be called on non-CFString")

        def CFRelease(self, ptr: int) -> None:
            self.released.append(ptr)

    class _FakeIOKit:
        def IORegistryEntryCreateCFProperty(self, *_args: Any) -> int:
            return 54321

    fake_cf = _FakeCF()
    probe = DarwinTelemetryProbe.__new__(DarwinTelemetryProbe)
    probe._cf = fake_cf
    probe._iokit = _FakeIOKit()
    probe._cf_keys = {"k": 1}
    assert probe._cf_dict_int(10, "k") is None
    assert probe._cf_prop_int(10, "k") is None
    assert fake_cf.released == [54321]

    reader = _DarwinIOReportReader.__new__(_DarwinIOReportReader)
    reader._cf = fake_cf
    assert reader._cfstr_to_py(12345) == ""


def test_mocked_linux_telemetry_probe_end_to_end(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    sys_root = tmp_path / "sys"
    weights_root = tmp_path / "weights"
    os_release = tmp_path / "os-release"

    (proc_root / "pressure").mkdir(parents=True)
    (sys_root / "fs" / "cgroup").mkdir(parents=True)
    (sys_root / "devices" / "virtual" / "dmi" / "id").mkdir(parents=True)
    (sys_root / "class" / "thermal" / "thermal_zone0").mkdir(parents=True)
    (weights_root / "models--acme--demo-7b").mkdir(parents=True)
    local_model = weights_root / "local-model-q4"
    local_model.mkdir(parents=True)
    (local_model / "weights.safetensors").write_bytes(b"")

    os_release.write_text('PRETTY_NAME="Ubuntu 24.04.1 LTS"\n', encoding="utf-8")
    (sys_root / "fs" / "cgroup" / "cpu.max").write_text("400000 100000\n", encoding="utf-8")
    (sys_root / "devices" / "virtual" / "dmi" / "id" / "product_name").write_text(
        "Standard PC (Q35)\n", encoding="utf-8"
    )
    (sys_root / "class" / "thermal" / "thermal_zone0" / "temp").write_text(
        "58000\n", encoding="utf-8"
    )
    (proc_root / "cpuinfo").write_text(
        "processor : 0\nmodel name : Intel(R) Xeon(R) Gold 6430\n\n"
        "processor : 1\nmodel name : Intel(R) Xeon(R) Gold 6430\n",
        encoding="utf-8",
    )
    (proc_root / "meminfo").write_text(
        "MemTotal:       33554432 kB\n"
        "MemAvailable:   25165824 kB\n"
        "SwapTotal:       4194304 kB\n"
        "SwapFree:        4194304 kB\n",
        encoding="utf-8",
    )
    (proc_root / "loadavg").write_text("0.42 0.35 0.28 1/128 999\n", encoding="utf-8")
    (proc_root / "stat").write_text("cpu  1000 0 200 8800 0 0 0 0\n", encoding="utf-8")
    (proc_root / "pressure" / "memory").write_text(
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n", encoding="utf-8"
    )

    # Create two mocked PIDs in pgid 7700 and one in pgid 8800
    for pid, ppid, pgid, pss_kb in ((7700, 1, 7700, 10240), (7701, 7700, 7700, 20480), (8800, 1, 8800, 5120)):
        pdir = proc_root / str(pid)
        pdir.mkdir(parents=True)
        (pdir / "stat").write_text(
            f"{pid} (worker) S {ppid} {pgid} {pgid} 0 -1 0 0 0 0 0 50 10 0 0 20 0 1 0 100 0 100\n",
            encoding="utf-8",
        )
        (pdir / "smaps_rollup").write_text(f"Pss:            {pss_kb} kB\n", encoding="utf-8")
        (pdir / "cmdline").write_text("python3\x00job.py\x00", encoding="utf-8")

    probe = LinuxTelemetryProbe(
        proc_root=proc_root,
        sys_root=sys_root,
        etc_os_release=os_release,
        weights_dirs=[weights_root],
    )
    assert isinstance(probe, TelemetryProbe)

    hw = probe.probe_hardware()
    assert hw.os == "Linux"
    assert hw.cpu_cores == 2
    assert hw.perf_cores == 2
    assert hw.eff_cores == 0
    assert hw.has_eff_cores is False
    assert hw.has_nax is False
    assert hw.mem_gb == 32.0
    assert hw.cgroup_cpu_limit == 4.0
    assert hw.hw_model == "Standard PC (Q35)"
    assert hw.os_version == "Ubuntu 24.04.1 LTS"
    assert hw.has_weights == ["acme/demo-7b", "local-model-q4"]
    assert probe.probe_hardware() is hw

    # Advance /proc/stat and /proc/meminfo before sampling
    (proc_root / "stat").write_text("cpu  1050 0 250 8900 0 0 0 0\n", encoding="utf-8")
    sample = probe.sample_burden()
    assert sample.total_mem_gb == 32.0
    assert sample.free_uma_gb == 24.0
    assert sample.swap_used_mib == 0.0
    assert sample.swap_free_mib == 4096.0
    assert sample.swap_delta_10s_mib == 0.0
    assert sample.cpu_load_1m == 0.42
    assert sample.cpu_util_pct == 50.0  # 100 busy / 200 total
    assert sample.vm_pressure == "normal"
    assert sample.thermal_state == "nominal"
    assert sample.agx_device_util_pct is None
    assert sample.gpu_cltm_clamped_frac is None
    assert sample.gpu_power_w is None

    assert probe.list_pgrp_pids(7700) == [7700, 7701]
    assert probe.read_pgrp_footprint_mib(7700) == 30.0
    assert probe.list_pgrp_pids(999999) == []
    assert probe.read_pgrp_footprint_mib(999999) == 0.0

    # Fallback to VmRSS in /proc/<pid>/status when smaps_rollup is absent
    (proc_root / "7700" / "smaps_rollup").unlink()
    (proc_root / "7700" / "status").write_text("Name:\tworker\nVmRSS:\t  12288 kB\n", encoding="utf-8")
    assert probe.read_pgrp_footprint_mib(7700) == 32.0  # 12 MiB (VmRSS) + 20 MiB (Pss)

    # PSI full stall overrides low some stall
    (proc_root / "pressure" / "memory").write_text(
        "some avg10=1.00 avg60=0.50 avg300=0.10 total=10\n"
        "full avg10=12.50 avg60=4.00 avg300=1.00 total=500\n",
        encoding="utf-8",
    )
    assert probe.sample_burden().vm_pressure == "critical"

    # Verify scan_weight_dirs gracefully ignores missing dirs
    assert scan_weight_dirs([tmp_path / "does_not_exist"]) == []


# ---------------------------------------------------------------------------
# 3. Live Darwin Telemetry Probe Tests (Zero Subprocess, < 5 ms Steady-State)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live probe verification")
def test_darwin_live_hardware_and_fast_burden_probe() -> None:
    probe = create_telemetry_probe()
    assert isinstance(probe, DarwinTelemetryProbe)
    assert isinstance(probe, TelemetryProbe)
    try:
        hw = probe.probe_hardware()
        assert hw.os == "Darwin"
        assert hw.mem_gb > 0.0
        assert hw.cpu_cores >= 1
        assert hw.has_eff_cores == (hw.eff_cores > 0)
        assert probe.probe_hardware() is hw  # cached at boot

        if "M4 Pro" in hw.brand:
            assert hw.chip_family == "M4 Pro"
            assert hw.perf_cores == 10
            assert hw.eff_cores == 4
            assert hw.has_eff_cores is True
            assert hw.mem_gb >= 48.0
            assert hw.has_nax is False
            assert hw.gpu_cores == 20
            assert hw.ane_cores == 16

        # Warm one sample, then measure steady-state latency
        time.sleep(0.03)
        _ = probe.sample_burden()

        steady_samples: list[HostBurdenSample] = []
        for _ in range(5):
            time.sleep(0.015)
            steady_samples.append(probe.sample_burden())

        latencies_ms = sorted(s.sample_ms for s in steady_samples)
        median_ms = latencies_ms[len(latencies_ms) // 2]
        assert median_ms < 5.0, f"Steady-state Darwin probe median {median_ms:.3f}ms >= 5ms ({latencies_ms})"

        last = steady_samples[-1]
        assert last.free_uma_gb is not None and last.free_uma_gb > 0.0
        assert last.total_mem_gb is not None and last.total_mem_gb >= 8.0
        assert last.swap_used_mib is not None and last.swap_used_mib >= 0.0
        assert last.swap_free_mib is not None and last.swap_free_mib >= 0.0
        assert last.swap_delta_10s_mib is not None
        assert last.vm_pressure in {"normal", "warning", "critical"}
        assert last.thermal_state in {"nominal", "fair", "serious", "critical"}
        assert last.cpu_load_1m is not None and last.cpu_load_1m >= 0.0
        assert last.agx_device_util_pct is not None

        # Sub-ms budget without IOReport
        probe_fast = DarwinTelemetryProbe(enable_ioreport=False)
        try:
            _ = probe_fast.sample_burden()
            fast_ms = sorted(probe_fast.sample_burden().sample_ms for _ in range(5))
            assert fast_ms[2] < 2.0, f"No-IOReport steady-state median {fast_ms[2]:.3f}ms too slow"
        finally:
            probe_fast.close()

        # Thread-safety check across concurrent callers
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(probe.sample_burden) for _ in range(8)]
            results = [f.result(timeout=5.0) for f in futs]
        assert len(results) == 8
        assert all(r.free_uma_gb is not None for r in results)
    finally:
        probe.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only libproc PGID verification")
def test_darwin_live_pgrp_pids_and_footprint() -> None:
    probe = DarwinTelemetryProbe(enable_ioreport=False)
    # Spawn a detached process group containing a shell + Python child holding ~16 MiB
    child_code = (
        "import time; "
        "buf = bytearray(16 * 1024 * 1024); "
        "buf[0::4096] = b'x' * (len(buf) // 4096); "
        "time.sleep(10)"
    )
    proc = subprocess.Popen(
        ["/bin/sh", "-c", f'"{sys.executable}" -c "{child_code}" & wait'],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pgid = os.getpgid(proc.pid)
    try:
        pids: list[int] = []
        footprint_mib = 0.0
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            pids = probe.list_pgrp_pids(pgid)
            footprint_mib = probe.read_pgrp_footprint_mib(pgid)
            if len(pids) >= 2 and footprint_mib >= 10.0:
                break
            time.sleep(0.05)

        assert proc.pid in pids
        assert len(pids) >= 2, f"Expected shell + python child in PGID {pgid}, got {pids}"
        assert footprint_mib >= 10.0, f"Expected >= 10 MiB PGID footprint, got {footprint_mib} MiB"
    finally:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)
        probe.close()


def test_darwin_probe_degrades_gracefully_without_native_handles() -> None:
    probe = DarwinTelemetryProbe(enable_ioreport=False)
    try:
        probe.close()
        probe._libsystem = None
        probe._libproc = None
        probe._iokit = None
        probe._cf = None
        probe._objc = None
        probe._ns_proc_info = 0
        sample = probe.sample_burden()
        assert sample.free_uma_gb is None
        assert sample.swap_used_mib is None
        assert sample.swap_free_mib is None
        assert sample.vm_pressure == "unknown"
        assert sample.thermal_state == "unknown"
        assert sample.agx_device_util_pct is None
        assert sample.gpu_power_w is None
        assert probe.list_pgrp_pids(os.getpgrp()) == []
        assert probe.read_pgrp_footprint_mib(os.getpgrp()) == 0.0
    finally:
        probe.close()


# ---------------------------------------------------------------------------
# 4. Row-61 Contender Classifier, Managed Tree Separation & 6-State Machine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "cpu", "expected"),
    [
        ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", 0.7, None),
        ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", 9.9, None),
        ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", 10.5, "browser"),
        ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper (GPU)", 0.4, None),
        ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper (GPU)", 0.5, "browser"),
        ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper (GPU)", 0.8, "browser"),
        ("/Applications/Arc.app/Contents/MacOS/Arc", 0.7, None),
        ("/Applications/Arc.app/Contents/MacOS/Arc", 10.5, "browser"),
        ("/Applications/Arc.app/Contents/MacOS/Arc Helper (GPU)", 0.8, "browser"),
        ("/Applications/Safari.app/Contents/MacOS/Safari", 14.9, None),
        ("/Applications/Safari.app/Contents/MacOS/Safari", 15.0, "browser"),
        ("/Applications/Firefox.app/Contents/MacOS/firefox", 18.0, "browser"),
        ("/usr/bin/python3 -m pytest tests/", 9.9, None),
        ("/usr/bin/python3 -m pytest tests/", 10.0, "compute_worker"),
        ("/opt/bin/llama-server -m model.gguf", 12.0, "compute_worker"),
        ("/usr/bin/python3 train_loop.py", 15.0, "compute_worker"),
        ("/System/Library/Frameworks/CoreServices.framework/mds_stores", 4.9, None),
        ("/System/Library/Frameworks/CoreServices.framework/mds_stores", 5.0, "os_indexing_or_backup"),
        ("/System/Library/CoreServices/backupd", 5.1, "os_indexing_or_backup"),
        ("/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer", 14.9, None),
        ("/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer", 15.0, "window_server"),
        ("/usr/bin/clang++ -O3 kernel.cpp", 9.9, None),
        ("/usr/bin/clang++ -O3 kernel.cpp", 10.0, "compiler_toolchain"),
        ("/Applications/Xcode.app/Contents/Developer/usr/bin/xcodebuild", 20.0, "compiler_toolchain"),
        ("/usr/bin/swift-frontend -c file.swift", 11.0, "compiler_toolchain"),
        ("/usr/bin/metal -c shader.metal", 12.0, "compiler_toolchain"),
        ("/usr/local/bin/custom_encoder", 39.9, None),
        ("/usr/local/bin/custom_encoder", 40.0, "high_cpu_process"),
        ("python3 scripts/ab_bench_harness.py --suite smoke", 95.0, None),
        ("fast-bench-check --strict", 95.0, None),
    ],
)
def test_row61_contender_classifier_boundaries(cmd: str, cpu: float, expected: str | None) -> None:
    proc = ProcessInfo(
        pid=5000,
        ppid=1,
        pgid=5000,
        cpu_pct=cpu,
        rss_mib=100.0,
        phys_footprint_mib=None,
        command=cmd,
    )
    cat = classify_contender_process(proc)
    assert cat == expected
    if cat is not None:
        assert cat in CONTENDER_CATEGORIES


def test_extract_cmd_base_ignores_app_and_slash_in_positional_args() -> None:
    assert (
        _extract_cmd_base("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --type=renderer")
        == "google chrome"
    )
    assert (
        _extract_cmd_base(
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper (GPU) --type=gpu"
        )
        == "google chrome helper (gpu)"
    )
    # .app/Contents/MacOS/ in positional or flag argument must not hijack executable basename
    assert (
        _extract_cmd_base("open /Applications/Fake.app/Contents/MacOS/WindowServer")
        == "open"
    )
    assert (
        _extract_cmd_base("open -a /Applications/Fake.app/Contents/MacOS/clang")
        == "open"
    )
    assert (
        _extract_cmd_base("python3 Fake.app/Contents/MacOS/mds_stores")
        == "python3"
    )
    # Positional file path arguments containing '/' after .app executable must not corrupt basename
    assert (
        _extract_cmd_base("/Applications/MyApp.app/Contents/MacOS/MyApp /tmp/path/WindowServer")
        == "myapp"
    )
    assert (
        _extract_cmd_base("/Applications/MyApp.app/Contents/MacOS/MyApp relative/dir/clang")
        != "clang"
    )
    # Verify classifier does not falsely tag open/MyApp as window_server
    p_arg = ProcessInfo(
        pid=6001,
        ppid=1,
        pgid=6001,
        cpu_pct=20.0,
        rss_mib=50.0,
        phys_footprint_mib=None,
        command="open /Applications/Fake.app/Contents/MacOS/WindowServer",
    )
    p_file = ProcessInfo(
        pid=6002,
        ppid=1,
        pgid=6002,
        cpu_pct=20.0,
        rss_mib=50.0,
        phys_footprint_mib=None,
        command="/Applications/MyApp.app/Contents/MacOS/MyApp /tmp/path/WindowServer",
    )
    assert classify_contender_process(p_arg) is None
    assert classify_contender_process(p_file) is None


def test_quiescence_separates_managed_pgid_trees_and_catches_external() -> None:
    procs = [
        # Launcher ancestor + self agent
        ProcessInfo(pid=100, ppid=1, pgid=100, cpu_pct=0.2, rss_mib=10.0, phys_footprint_mib=None, command="zsh"),
        ProcessInfo(pid=200, ppid=100, pgid=200, cpu_pct=18.0, rss_mib=30.0, phys_footprint_mib=None, command="python3 -m fast_worker agent"),
        # Managed job PGID 3000 + child + setsid grandchild
        ProcessInfo(pid=3000, ppid=200, pgid=3000, cpu_pct=95.0, rss_mib=512.0, phys_footprint_mib=None, command="python3 run_mlx_eval.py"),
        ProcessInfo(pid=3001, ppid=3000, pgid=3000, cpu_pct=88.0, rss_mib=256.0, phys_footprint_mib=None, command="python3 -m pytest worker"),
        ProcessInfo(pid=3002, ppid=3001, pgid=3002, cpu_pct=75.0, rss_mib=128.0, phys_footprint_mib=None, command="clang++ -O3 helper.cc"),
        # Unrelated sibling under zsh (pid 100) MUST still be caught as external!
        ProcessInfo(pid=4000, ppid=100, pgid=4000, cpu_pct=55.0, rss_mib=200.0, phys_footprint_mib=None, command="python3 rogue_script.py"),
    ]

    # Without external rogue process -> quiescent even though managed tree burns 258% CPU
    rep_clean = scan_quiescence(
        processes=procs[:-1],
        managed_pgids={3000},
        exclude_self=True,
        self_pid=200,
        agx_device_util_pct=92.0,
        active_gpu_jobs=1,
    )
    assert rep_clean.quiescent is True
    assert rep_clean.contender_count == 0
    assert rep_clean.categories == []

    # With rogue sibling process -> caught as external compute_worker
    rep_dirty = scan_quiescence(
        processes=procs,
        managed_pgids={3000},
        exclude_self=True,
        self_pid=200,
        agx_device_util_pct=0.0,
        active_gpu_jobs=0,
    )
    assert rep_dirty.quiescent is False
    assert rep_dirty.contender_count == 1
    assert rep_dirty.categories == ["compute_worker"]
    assert rep_dirty.contenders[0].pid == 4000

    # Silent low-CPU external Metal job caught via AGX util >= 5% when active_gpu_jobs == 0
    rep_agx = scan_quiescence(
        processes=procs[:2],
        exclude_self=True,
        self_pid=200,
        agx_device_util_pct=12.0,
        active_gpu_jobs=0,
    )
    assert rep_agx.quiescent is False
    assert rep_agx.contender_count == 0
    assert "external_agx_util" in rep_agx.reason


def test_check_external_flock_non_blocking(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.lock"
    assert check_external_flock(missing) is False
    assert not missing.exists()  # must not create lockfile on probe

    lock_file = tmp_path / "gpu_validation.lock"
    lock_file.write_text("", encoding="utf-8")
    assert check_external_flock(lock_file) is False

    # Hold exclusive flock in a separate open file description
    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert check_external_flock(lock_file, held_by_self=False) is True
        assert check_external_flock(lock_file, held_by_self=True) is False
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert check_external_flock(lock_file) is False


def _healthy_sample(**overrides: Any) -> HostBurdenSample:
    base: dict[str, Any] = {
        "timestamp": 1700000000.0,
        "free_uma_gb": 30.0,
        "total_mem_gb": 48.0,
        "swap_used_mib": 128.0,
        "swap_total_mib": 4096.0,
        "swap_free_mib": 3968.0,
        "swap_delta_10s_mib": 0.0,
        "vm_pressure": "normal",
        "thermal_state": "nominal",
        "cpu_load_1m": 1.0,
        "cpu_util_pct": 8.0,
        "agx_device_util_pct": 0.0,
        "gpu_cltm_clamped_frac": 0.0,
    }
    base.update(overrides)
    return HostBurdenSample(**base)


def test_six_state_burden_machine_transitions() -> None:
    seen_states: set[str] = set()

    # 1. idle
    a_idle = assess_host_burden(_healthy_sample())
    seen_states.add(a_idle.burden_state)
    assert a_idle.burden_state == "idle"
    assert a_idle.allow_gpu is True
    assert a_idle.allow_cpu is True
    assert a_idle.allow_ane is True
    assert a_idle.allow_strict_bench is True

    # Small positive swap delta (<= 64 MiB halt, > 0 strict gate) keeps idle but blocks strict bench
    a_swap_drift = assess_host_burden(_healthy_sample(swap_delta_10s_mib=8.0))
    assert a_swap_drift.burden_state == "idle"
    assert a_swap_drift.allow_gpu is True
    assert a_swap_drift.allow_strict_bench is False

    # 2. busy_managed (CPU job active -> GPU still allowed, strict bench blocked)
    a_busy_cpu = assess_host_burden(_healthy_sample(), active_cpu_jobs=2)
    seen_states.add(a_busy_cpu.burden_state)
    assert a_busy_cpu.burden_state == "busy_managed"
    assert a_busy_cpu.allow_gpu is True
    assert a_busy_cpu.allow_cpu is True
    assert a_busy_cpu.allow_ane is True
    assert a_busy_cpu.allow_strict_bench is False

    # busy_managed with GPU job active -> GPU slot occupied, co-exec CPU/ANE allowed by host gate
    a_busy_gpu = assess_host_burden(
        _healthy_sample(agx_device_util_pct=85.0),
        active_gpu_jobs=1,
    )
    assert a_busy_gpu.burden_state == "busy_managed"
    assert a_busy_gpu.allow_gpu is False
    assert a_busy_gpu.allow_cpu is True
    assert a_busy_gpu.allow_strict_bench is False

    # 3. reserving_strict (still draining active CPU job -> strict not yet ready)
    a_res_wait = assess_host_burden(_healthy_sample(), active_cpu_jobs=1, reserving_strict=True)
    seen_states.add(a_res_wait.burden_state)
    assert a_res_wait.burden_state == "reserving_strict"
    assert a_res_wait.allow_gpu is False
    assert a_res_wait.allow_cpu is False
    assert a_res_wait.allow_ane is False
    assert a_res_wait.allow_strict_bench is False

    # reserving_strict once drained & quiet -> ready to launch strict bench!
    a_res_ready = assess_host_burden(_healthy_sample(), reserving_strict=True)
    assert a_res_ready.burden_state == "reserving_strict"
    assert a_res_ready.allow_gpu is False
    assert a_res_ready.allow_cpu is False
    assert a_res_ready.allow_ane is False
    assert a_res_ready.allow_strict_bench is True

    # 4. contended_external (external raw flock -> blocks GPU + strict bench, allows CPU/ANE)
    a_flock = assess_host_burden(_healthy_sample(), external_flock_held=True)
    seen_states.add(a_flock.burden_state)
    assert a_flock.burden_state == "contended_external"
    assert a_flock.allow_gpu is False
    assert a_flock.allow_cpu is True
    assert a_flock.allow_ane is True
    assert a_flock.allow_strict_bench is False

    # contended_external (external AGX util >= 5% with 0 managed GPU jobs -> blocks GPU + strict)
    a_ext_agx = assess_host_burden(_healthy_sample(agx_device_util_pct=25.0))
    assert a_ext_agx.burden_state == "contended_external"
    assert a_ext_agx.allow_gpu is False
    assert a_ext_agx.allow_strict_bench is False

    # contended_external (Row-61 browser only, flock free, AGX 0% -> blocks strict, allows GPU/CPU)
    q_browser = QuiescenceReport(
        quiescent=False,
        contender_count=1,
        categories=["browser"],
        contenders=[
            ContenderProcess(pid=99, ppid=1, pgid=99, cpu_pct=1.0, category="browser", command="Chrome")
        ],
        agx_util_pct=0.0,
        external_flock_held=False,
        reason="external_contenders:browser",
    )
    a_browser = assess_host_burden(_healthy_sample(), quiescence=q_browser)
    assert a_browser.burden_state == "contended_external"
    assert a_browser.allow_gpu is True
    assert a_browser.allow_strict_bench is False

    # 5. pressured (verify every single real backpressure trigger!)
    pressure_cases = [
        _healthy_sample(vm_pressure="warning"),
        _healthy_sample(vm_pressure="critical"),
        _healthy_sample(free_uma_gb=3.5),
        _healthy_sample(free_uma_gb=8.0, total_mem_gb=48.0),  # 83.3% > 78%
        _healthy_sample(swap_free_mib=512.0),  # < 1024 MiB free swap floor
        _healthy_sample(thermal_state="serious"),
        _healthy_sample(thermal_state="critical"),
        _healthy_sample(gpu_cltm_clamped_frac=0.35),
    ]
    for sample in pressure_cases:
        a_pres = assess_host_burden(sample)
        seen_states.add(a_pres.burden_state)
        assert a_pres.burden_state == "pressured"
        assert a_pres.allow_gpu is False
        assert a_pres.allow_cpu is False
        assert a_pres.allow_ane is False
        assert a_pres.allow_strict_bench is False
        assert len(a_pres.reasons) >= 1

    # 6. draining
    a_drain = assess_host_burden(_healthy_sample(), draining=True)
    seen_states.add(a_drain.burden_state)
    assert a_drain.burden_state == "draining"
    assert a_drain.allow_gpu is False
    assert a_drain.allow_cpu is False
    assert a_drain.allow_ane is False
    assert a_drain.allow_strict_bench is False

    assert seen_states == set(BURDEN_STATES)


def test_burden_reserving_strict_precedence_reasons_and_agx_fallback() -> None:
    # 1. pressured outranks reserving_strict, while preserving "reserving_strict" in reasons
    a_pres_res = assess_host_burden(
        _healthy_sample(thermal_state="SERIOUS"),
        reserving_strict=True,
    )
    assert a_pres_res.burden_state == "pressured"
    assert a_pres_res.allow_gpu is False
    assert a_pres_res.allow_cpu is False
    assert a_pres_res.allow_ane is False
    assert a_pres_res.allow_strict_bench is False
    assert "reserving_strict" in a_pres_res.reasons
    assert "thermal_state:serious" in a_pres_res.reasons

    # 2. reserving_strict + external_flock_held with quiescent report never appends "quiescent"
    q_clean = QuiescenceReport(
        quiescent=True,
        contender_count=0,
        categories=[],
        contenders=[],
        agx_util_pct=0.0,
        external_flock_held=False,
        reason="quiescent",
    )
    a_res_flock = assess_host_burden(
        _healthy_sample(),
        quiescence=q_clean,
        reserving_strict=True,
        external_flock_held=True,
    )
    assert a_res_flock.burden_state == "reserving_strict"
    assert a_res_flock.allow_strict_bench is False
    assert "reserving_strict" in a_res_flock.reasons
    assert "external_flock_held" in a_res_flock.reasons
    assert "quiescent" not in a_res_flock.reasons

    # 3. Fallback to quiescence.agx_util_pct when telemetry.agx_device_util_pct is None
    q_agx = QuiescenceReport(
        quiescent=True,
        contender_count=0,
        categories=[],
        contenders=[],
        agx_util_pct=18.5,
        external_flock_held=False,
        reason="quiescent",
    )
    a_fallback_cont = assess_host_burden(
        _healthy_sample(agx_device_util_pct=None),
        quiescence=q_agx,
    )
    assert a_fallback_cont.burden_state == "contended_external"
    assert a_fallback_cont.allow_gpu is False
    assert a_fallback_cont.allow_strict_bench is False
    assert "external_agx_util:18.5%" in a_fallback_cont.reasons
    assert "quiescent" not in a_fallback_cont.reasons

    a_fallback_res = assess_host_burden(
        _healthy_sample(agx_device_util_pct=None),
        quiescence=q_agx,
        reserving_strict=True,
    )
    assert a_fallback_res.burden_state == "reserving_strict"
    assert a_fallback_res.allow_strict_bench is False
    assert "external_agx_util:18.5%" in a_fallback_res.reasons
    assert "quiescent" not in a_fallback_res.reasons

    # 4. Case normalization and None-coalesced from_dict do not falsely trigger pressure
    from_none = HostBurdenSample.from_dict(
        {
            "timestamp": 1700000000.0,
            "free_uma_gb": 30.0,
            "total_mem_gb": 48.0,
            "vm_pressure": None,
            "thermal_state": None,
        }
    )
    assert assess_host_burden(from_none).burden_state == "idle"
    assert (
        assess_host_burden(_healthy_sample(vm_pressure="NORMAL", thermal_state="NOMINAL")).burden_state
        == "idle"
    )
    a_warn_upper = assess_host_burden(_healthy_sample(vm_pressure="WARNING"))
    assert a_warn_upper.burden_state == "pressured"
    assert "vm_pressure:warning" in a_warn_upper.reasons


def test_swap_free_floor_and_transient_swap_delta_spike_policy() -> None:
    # 1. swap_free_mib < min_free_swap_mb -> real pressure, blocks all admissions.
    a_low_swap = assess_host_burden(_healthy_sample(swap_free_mib=512.0))
    assert a_low_swap.burden_state == "pressured"
    assert a_low_swap.allow_gpu is False
    assert a_low_swap.allow_cpu is False
    assert a_low_swap.allow_ane is False
    assert a_low_swap.allow_strict_bench is False
    assert any(r.startswith("low_free_swap:") for r in a_low_swap.reasons)

    # Disabling min_free_swap_mb=0.0 or unknown swap_free_mib=None does not trigger low_free_swap.
    a_floor_off = assess_host_burden(
        _healthy_sample(swap_free_mib=256.0),
        thresholds=BurdenThresholds(min_free_swap_mb=0.0),
    )
    assert a_floor_off.burden_state == "idle"
    assert a_floor_off.allow_gpu is True

    a_unknown_swap = assess_host_burden(_healthy_sample(swap_free_mib=None))
    assert a_unknown_swap.burden_state == "idle"
    assert a_unknown_swap.allow_gpu is True

    # 2. Transient swap_delta_10s_mib > swap_delta_halt_mib with healthy UMA & swap_free_mib:
    #    blocks strict_bench and cpu, but allows normal non-strict gpu (not pressured!).
    for swap_free_val in (3968.0, None):
        a_spike = assess_host_burden(
            _healthy_sample(swap_delta_10s_mib=128.0, swap_free_mib=swap_free_val)
        )
        assert a_spike.burden_state == "idle"
        assert a_spike.allow_gpu is True
        assert a_spike.allow_cpu is False
        assert a_spike.allow_strict_bench is False
        assert any(r.startswith("swap_delta_spike:") for r in a_spike.reasons)

    # Active GPU job or external GPU contention still blocks GPU during a swap spike.
    a_spike_busy_gpu = assess_host_burden(
        _healthy_sample(swap_delta_10s_mib=128.0),
        active_gpu_jobs=1,
    )
    assert a_spike_busy_gpu.burden_state == "busy_managed"
    assert a_spike_busy_gpu.allow_gpu is False
    assert a_spike_busy_gpu.allow_cpu is False
    assert a_spike_busy_gpu.allow_strict_bench is False

    a_spike_busy_cpu = assess_host_burden(
        _healthy_sample(swap_delta_10s_mib=128.0),
        active_cpu_jobs=1,
    )
    assert a_spike_busy_cpu.burden_state == "busy_managed"
    assert a_spike_busy_cpu.allow_gpu is True
    assert a_spike_busy_cpu.allow_cpu is False
    assert a_spike_busy_cpu.allow_strict_bench is False

    a_spike_flock = assess_host_burden(
        _healthy_sample(swap_delta_10s_mib=128.0),
        external_flock_held=True,
    )
    assert a_spike_flock.burden_state == "contended_external"
    assert a_spike_flock.allow_gpu is False
    assert a_spike_flock.allow_cpu is False
    assert a_spike_flock.allow_strict_bench is False

    a_spike_res = assess_host_burden(
        _healthy_sample(swap_delta_10s_mib=128.0),
        reserving_strict=True,
    )
    assert a_spike_res.burden_state == "reserving_strict"
    assert a_spike_res.allow_strict_bench is False
    assert any(r.startswith("swap_delta_spike:") for r in a_spike_res.reasons)

    # 3. Swap spike combined with real pressure (low swap_free, VM pressure, or thermal) -> pressured.
    for combined in (
        _healthy_sample(swap_delta_10s_mib=128.0, swap_free_mib=512.0),
        _healthy_sample(swap_delta_10s_mib=128.0, vm_pressure="warning"),
        _healthy_sample(swap_delta_10s_mib=128.0, thermal_state="serious"),
    ):
        a_comb = assess_host_burden(combined)
        assert a_comb.burden_state == "pressured"
        assert a_comb.allow_gpu is False
        assert a_comb.allow_cpu is False
        assert a_comb.allow_strict_bench is False


def test_macos_dynamic_swap_headroom_and_zero_swap_linux_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Raw parse_xsw_usage on fresh macOS (total=0, avail=0, used=0) emits swap_free_mib=None.
    raw_zero = struct.pack("<QQQII", 0, 0, 0, 16384, 1)
    parsed_zero = parse_xsw_usage(raw_zero)
    assert parsed_zero["swap_total_mib"] == 0.0
    assert parsed_zero["swap_avail_mib"] == 0.0
    assert parsed_zero["swap_used_mib"] == 0.0
    assert parsed_zero["swap_free_mib"] is None

    # 2. read_vm_swap_disk_free_mib computes (f_bavail * f_frsize) / 1 MiB and fails soft on error.
    class _FakeStatVfs:
        f_frsize = 4096
        f_bsize = 4096
        f_bavail = (72 * 1024 * 1024 * 1024) // 4096  # 72 GiB

    monkeypatch.setattr(os, "statvfs", lambda _p: _FakeStatVfs(), raising=False)
    assert read_vm_swap_disk_free_mib("/private/var/vm") == pytest.approx(72.0 * 1024.0)

    def _fail_statvfs(_p: Any) -> Any:
        raise OSError("statvfs unavailable")

    monkeypatch.setattr(os, "statvfs", _fail_statvfs, raising=False)
    assert read_vm_swap_disk_free_mib("/private/var/vm") is None

    # 3. DarwinTelemetryProbe.sample_burden() dynamic APFS swap headroom cases.
    def _make_stub_darwin_probe(swap_tuple: tuple[float | None, float | None, float | None]) -> DarwinTelemetryProbe:
        probe = DarwinTelemetryProbe.__new__(DarwinTelemetryProbe)
        probe._lock = threading.Lock()
        probe._swap_tracker = _SwapDeltaTracker(window_sec=10.0)
        probe._prev_cpu_ticks = None
        probe._ioreport = None
        probe._total_mem_gb = 48.0
        probe._read_vm_pressure = lambda: "normal"  # type: ignore[method-assign]
        probe._read_free_uma_gb = lambda _p: 30.0  # type: ignore[method-assign]
        probe._read_swap_usage = lambda: swap_tuple  # type: ignore[method-assign]
        probe._read_thermal_and_power = lambda: ("nominal", "normal")  # type: ignore[method-assign]
        probe._read_cpu_ticks = lambda: None  # type: ignore[method-assign]
        probe._read_agx_perf_stats = lambda: (0.0, 0.0, 1.0, 0.5, 0)  # type: ignore[method-assign]
        return probe

    # 3a. Fresh macOS (xsu_total=0, xsu_used=0, xsu_avail=0)
    fresh_probe = _make_stub_darwin_probe((0.0, 0.0, 0.0))
    # Healthy 72 GiB APFS disk -> high headroom (72 GiB - 4 GiB reserve = 69632 MiB), NOT pressured
    monkeypatch.setattr("fast_worker.telemetry.read_vm_swap_disk_free_mib", lambda _p="/private/var/vm": 72.0 * 1024.0)
    s_fresh_ok = fresh_probe.sample_burden()
    assert s_fresh_ok.swap_free_mib == pytest.approx(69632.0)
    a_fresh_ok = assess_host_burden(s_fresh_ok)
    assert a_fresh_ok.burden_state == "idle"
    assert a_fresh_ok.allow_gpu is True

    # Low APFS disk (< 4.5 GiB, e.g., 4.4 GiB = 4505.6 MiB -> 409.6 MiB headroom) -> pressured
    monkeypatch.setattr("fast_worker.telemetry.read_vm_swap_disk_free_mib", lambda _p="/private/var/vm": 4.4 * 1024.0)
    s_fresh_low = fresh_probe.sample_burden()
    assert s_fresh_low.swap_free_mib == pytest.approx(409.6)
    a_fresh_low = assess_host_burden(s_fresh_low)
    assert a_fresh_low.burden_state == "pressured"
    assert any(r.startswith("low_free_swap:") for r in a_fresh_low.reasons)

    # Critically low APFS disk (3.0 GiB <= 4 GiB reserve -> 0.0 MiB headroom) -> still pressured!
    monkeypatch.setattr("fast_worker.telemetry.read_vm_swap_disk_free_mib", lambda _p="/private/var/vm": 3.0 * 1024.0)
    s_fresh_crit = fresh_probe.sample_burden()
    assert s_fresh_crit.swap_free_mib == 0.0
    a_fresh_crit = assess_host_burden(s_fresh_crit)
    assert a_fresh_crit.burden_state == "pressured"
    assert any(r.startswith("low_free_swap:") for r in a_fresh_crit.reasons)

    # statvfs unavailable (None) on fresh 0M/0M Mac -> swap_free_mib=None, never false-blocks
    monkeypatch.setattr("fast_worker.telemetry.read_vm_swap_disk_free_mib", lambda _p="/private/var/vm": None)
    s_fresh_nodisk = fresh_probe.sample_burden()
    assert s_fresh_nodisk.swap_free_mib is None
    assert assess_host_burden(s_fresh_nodisk).burden_state == "idle"

    # 3b. Active macOS (xsu_total=1024M, xsu_used=200M, xsu_avail=824M)
    active_probe = _make_stub_darwin_probe((200.0, 1024.0, 824.0))
    # Healthy 72 GiB APFS disk -> 824 + 69632 = 70456 MiB, NOT pressured
    monkeypatch.setattr("fast_worker.telemetry.read_vm_swap_disk_free_mib", lambda _p="/private/var/vm": 72.0 * 1024.0)
    s_act_ok = active_probe.sample_burden()
    assert s_act_ok.swap_free_mib == pytest.approx(70456.0)
    assert assess_host_burden(s_act_ok).burden_state == "idle"

    # Low APFS disk (< 4.5 GiB, e.g., 4.1 GiB = 4198.4 MiB -> 824 + 102.4 = 926.4 MiB < 1024) -> pressured
    monkeypatch.setattr("fast_worker.telemetry.read_vm_swap_disk_free_mib", lambda _p="/private/var/vm": 4.1 * 1024.0)
    s_act_low = active_probe.sample_burden()
    assert s_act_low.swap_free_mib == pytest.approx(926.4)
    a_act_low = assess_host_burden(s_act_low)
    assert a_act_low.burden_state == "pressured"
    assert any(r.startswith("low_free_swap:") for r in a_act_low.reasons)

    # 4. Linux swapless host (SwapTotal: 0 kB, SwapFree: 0 kB) -> swap_free_mib is None, NOT pressured!
    swapless_meminfo = (
        "MemTotal:       33554432 kB\n"
        "MemAvailable:   25165824 kB\n"
        "SwapTotal:             0 kB\n"
        "SwapFree:              0 kB\n"
    )
    parsed_linux = parse_proc_meminfo(swapless_meminfo)
    assert parsed_linux["swap_total_mib"] == 0.0
    assert parsed_linux["swap_used_mib"] == 0.0
    assert parsed_linux["swap_free_mib"] is None

    proc_root = tmp_path / "proc_swapless"
    sys_root = tmp_path / "sys_swapless"
    proc_root.mkdir(parents=True)
    sys_root.mkdir(parents=True)
    (proc_root / "meminfo").write_text(swapless_meminfo, encoding="utf-8")
    (proc_root / "loadavg").write_text("0.10 0.10 0.10 1/64 123\n", encoding="utf-8")
    (proc_root / "stat").write_text("cpu  100 0 20 880 0 0 0 0\n", encoding="utf-8")
    linux_probe = LinuxTelemetryProbe(proc_root=proc_root, sys_root=sys_root)
    linux_sample = linux_probe.sample_burden()
    assert linux_sample.swap_total_mib == 0.0
    assert linux_sample.swap_free_mib is None
    a_linux = assess_host_burden(linux_sample)
    assert a_linux.burden_state == "idle"
    assert a_linux.allow_gpu is True
    assert a_linux.allow_cpu is True

    # Real Linux swap exhaustion (SwapTotal > 0, SwapFree == 0) MUST still trigger low_free_swap!
    exhausted_meminfo = (
        "MemTotal:       33554432 kB\n"
        "MemAvailable:   25165824 kB\n"
        "SwapTotal:       2097152 kB\n"
        "SwapFree:              0 kB\n"
    )
    (proc_root / "meminfo").write_text(exhausted_meminfo, encoding="utf-8")
    linux_exhausted = linux_probe.sample_burden()
    assert linux_exhausted.swap_total_mib == 2048.0
    assert linux_exhausted.swap_free_mib == 0.0
    a_linux_exh = assess_host_burden(linux_exhausted)
    assert a_linux_exh.burden_state == "pressured"
    assert any(r.startswith("low_free_swap:") for r in a_linux_exh.reasons)

    # 5. quiescence.py zero-swap guard: synthetic (swap_total_mib=0.0, swap_free_mib=0.0) -> NOT low_free_swap.
    a_zero_synth = assess_host_burden(_healthy_sample(swap_total_mib=0.0, swap_free_mib=0.0))
    assert a_zero_synth.burden_state == "idle"
    assert a_zero_synth.allow_gpu is True
    assert not any(r.startswith("low_free_swap:") for r in a_zero_synth.reasons)

    # Real swap exhaustion with swap_total_mib > 0 and swap_free_mib == 0.0 -> IS low_free_swap.
    a_real_exh = assess_host_burden(_healthy_sample(swap_total_mib=4096.0, swap_free_mib=0.0))
    assert a_real_exh.burden_state == "pressured"
    assert any(r.startswith("low_free_swap:") for r in a_real_exh.reasons)

    # 6. Pure transient swap_delta_spike keeps allow_ane=True (matching scheduler.py).
    a_spike_ane = assess_host_burden(_healthy_sample(swap_delta_10s_mib=128.0))
    assert a_spike_ane.burden_state == "idle"
    assert a_spike_ane.allow_ane is True
    assert a_spike_ane.allow_cpu is False
    assert a_spike_ane.allow_gpu is True

    # 7. HostBurdenSample.to_node_telemetry forwards swap_total_mib when NodeTelemetry declares it.
    import dataclasses as _dc
    import fast_worker.models as _fw_models

    tel_cur = _healthy_sample(swap_total_mib=2048.0, swap_free_mib=1536.0).to_node_telemetry()
    assert tel_cur.swap_free_mib == 1536.0

    @_dc.dataclass
    class _FakeNodeTelemetryWithSwapTotal:
        free_uma_gb: float | None = None
        swap_used_mib: float = 0.0
        swap_total_mib: float | None = None
        swap_free_mib: float | None = None
        swap_delta_10s_mib: float = 0.0
        vm_pressure: str = "unknown"
        thermal_state: str = "unknown"
        agx_util_pct: float = 0.0
        gpu_cltm_frac: float = 0.0
        sampled_at: float = 0.0

    monkeypatch.setattr(_fw_models, "NodeTelemetry", _FakeNodeTelemetryWithSwapTotal)
    tel_with_total = _healthy_sample(swap_total_mib=2048.0, swap_free_mib=1536.0).to_node_telemetry()
    assert tel_with_total.swap_total_mib == 2048.0
    assert tel_with_total.swap_free_mib == 1536.0
    tel_override = _healthy_sample(swap_total_mib=2048.0).to_node_telemetry(swap_total_mib=0.0)
    assert tel_override.swap_total_mib == 0.0


# ---------------------------------------------------------------------------
# 5. IdleEvictHttpHook Loopback HTTP Mock Tests (Critical P1-5 Verification)
# ---------------------------------------------------------------------------


class _MockLifecycleServer:
    """Thread-backed local loopback HTTP server simulating ``idle_evict`` endpoints."""

    def __init__(self, post_responses: list[tuple[int, Any]], get_response: tuple[int, Any] | None = None) -> None:
        self.post_responses = list(post_responses)
        self.get_response = get_response or (200, {"lifecycle": {"state": "UNLOADED", "active_requests": 0}})
        self.post_calls = 0
        self.get_calls = 0
        self._lock = threading.Lock()

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: Any) -> None:
                raw = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path != "/v1/lifecycle":
                    self._send(404, {"error": "not found"})
                    return
                with parent._lock:
                    parent.get_calls += 1
                    code, body = parent.get_response
                self._send(code, body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 0:
                    _ = self.rfile.read(length)
                if self.path != "/v1/lifecycle/evict":
                    self._send(404, {"error": "not found"})
                    return
                with parent._lock:
                    idx = min(parent.post_calls, len(parent.post_responses) - 1)
                    parent.post_calls += 1
                    code, body = parent.post_responses[idx]
                self._send(code, body)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockLifecycleServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_eviction_already_unloaded_returns_ok_true() -> None:
    """P1-5: evicted=False with lifecycle.state=='UNLOADED' MUST succeed (ok=True)."""
    hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02)
    assert isinstance(hook, ServerEvictionHook)
    with _MockLifecycleServer(
        [(200, {"evicted": False, "lifecycle": {"state": "UNLOADED", "active_requests": 0}})]
    ) as srv:
        res = hook.evict(srv.url, timeout_sec=2.0)
        assert res.ok is True
        assert res.state == "UNLOADED"
        assert res.evicted is False
        assert res.attempts == 1
        assert res.reason == "already_unloaded"

        lc = hook.get_lifecycle(srv.url)
        assert lc is not None
        assert lc["lifecycle"]["state"] == "UNLOADED"


def test_eviction_retries_while_busy_then_succeeds() -> None:
    """P1-5: evicted=False with active_requests=1 retries until lifecycle.state=='UNLOADED'."""
    hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.05)
    with _MockLifecycleServer(
        [
            (200, {"evicted": False, "lifecycle": {"state": "LOADED", "active_requests": 1}}),
            (200, {"evicted": False, "lifecycle": {"state": "LOADED", "active_requests": 1}}),
            (200, {"evicted": True, "lifecycle": {"state": "UNLOADED", "active_requests": 0}}),
        ]
    ) as srv:
        res = hook.evict(srv.url, timeout_sec=2.0)
        assert res.ok is True
        assert res.state == "UNLOADED"
        assert res.evicted is True
        assert res.attempts == 3
        assert res.reason == "unloaded"
        assert srv.post_calls == 3


def test_eviction_permanently_busy_returns_ok_false() -> None:
    hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.04)
    with _MockLifecycleServer(
        [(200, {"evicted": False, "lifecycle": {"state": "LOADED", "active_requests": 2}})]
    ) as srv:
        res = hook.evict(srv.url, timeout_sec=0.15)
        assert res.ok is False
        assert res.state == "LOADED"
        assert res.active_requests == 2
        assert res.attempts >= 2
        assert res.reason == "server_busy"


def test_eviction_verifies_via_get_lifecycle_when_post_omits_state() -> None:
    hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02)
    with _MockLifecycleServer(
        post_responses=[(200, {"evicted": True})],
        get_response=(200, {"lifecycle": {"state": "UNLOADED", "active_requests": 0}}),
    ) as srv:
        res = hook.evict(srv.url, timeout_sec=1.0)
        assert res.ok is True
        assert res.state == "UNLOADED"
        assert res.evicted is True
        assert srv.get_calls == 1


def test_eviction_connection_refused_and_error_handling() -> None:
    closed_url = f"http://127.0.0.1:{_unused_loopback_port()}"

    hook_tolerant = IdleEvictHttpHook(http_timeout_sec=0.5, ignore_unreachable=True)
    res_ok = hook_tolerant.evict(closed_url, timeout_sec=1.0)
    assert res_ok.ok is True
    assert res_ok.state == "UNREACHABLE"
    assert res_ok.reason == "server_not_running"
    assert hook_tolerant.get_lifecycle(closed_url) is None

    hook_strict = IdleEvictHttpHook(http_timeout_sec=0.5, ignore_unreachable=False)
    res_fail = hook_strict.evict(closed_url, timeout_sec=1.0)
    assert res_fail.ok is False
    assert res_fail.state == "UNREACHABLE"
    assert res_fail.reason == "server_unreachable"

    # Malformed JSON & invalid scheme never crash
    with _MockLifecycleServer([(200, "not-json{")]) as srv:
        res_bad = hook_tolerant.evict(srv.url, timeout_sec=0.5)
        assert res_bad.ok is False
        assert res_bad.reason == "invalid_response"

    res_scheme = hook_tolerant.evict("file:///etc/passwd", timeout_sec=0.5)
    assert res_scheme.ok is False
    assert res_scheme.reason == "invalid_url"

    # Invalid URL / port / hostname / query / fragment / whitespace / control chars
    for bad_url in (
        "http://127.0.0.1:badport",
        "http://:8080",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:8080?x=1",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:8080/foo bar",
        "http://127.0.0.1:8080\r\n",
    ):
        res_u = hook_tolerant.evict(bad_url, timeout_sec=0.5)
        assert res_u.ok is False, f"Expected failure for {bad_url!r}"
        assert res_u.reason == "invalid_url", f"Unexpected reason for {bad_url!r}: {res_u.reason}"


def test_eviction_malformed_http_tls_mismatch_and_empty_state_fallback() -> None:
    hook = IdleEvictHttpHook(http_timeout_sec=0.5, poll_interval_sec=0.02, ignore_unreachable=True)

    # 1. Raw loopback TCP server emitting malformed HTTP status line -> BadStatusLine caught
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(4)
    bad_port = int(srv_sock.getsockname()[1])
    stop_evt = threading.Event()

    def _serve_garbage() -> None:
        srv_sock.settimeout(0.1)
        while not stop_evt.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                try:
                    conn.settimeout(0.2)
                    conn.recv(1024)
                except OSError:
                    pass
                try:
                    conn.sendall(b"NOT_HTTP_GARBAGE\r\n\r\n")
                except OSError:
                    pass

    t = threading.Thread(target=_serve_garbage, daemon=True)
    t.start()
    try:
        bad_url = f"http://127.0.0.1:{bad_port}"
        res_bad = hook.evict(bad_url, timeout_sec=1.0)
        assert res_bad.ok is False
        assert res_bad.reason == "invalid_response"
        assert hook.get_lifecycle(bad_url) is None
    finally:
        stop_evt.set()
        srv_sock.close()
        t.join(timeout=2.0)

    # 2. Non-ECONNREFUSED URLError (e.g. TLS mismatch against plain HTTP server) MUST fail closed
    #    even when ignore_unreachable=True!
    with _MockLifecycleServer(
        [(200, {"evicted": True, "lifecycle": {"state": "UNLOADED", "active_requests": 0}})]
    ) as plain_srv:
        tls_url = plain_srv.url.replace("http://", "https://", 1)
        res_tls = hook.evict(tls_url, timeout_sec=1.0, ignore_unreachable=True)
        assert res_tls.ok is False
        assert res_tls.state == "UNREACHABLE"
        assert res_tls.reason == "server_unreachable"

    # Explicit non-refused URLError(SSLError) & ConnectionResetError also fail closed
    for err in (
        urllib.error.URLError(ssl.SSLError("WRONG_VERSION_NUMBER")),
        ConnectionResetError("peer reset"),
    ):
        hook_err = IdleEvictHttpHook(http_timeout_sec=0.5, ignore_unreachable=True)

        def _raise_err(*_args: Any, _exc: BaseException = err, **_kwargs: Any) -> Any:
            raise _exc

        hook_err._request_json = _raise_err  # type: ignore[method-assign]
        res_err = hook_err.evict("http://127.0.0.1:8080", timeout_sec=0.5, ignore_unreachable=True)
        assert res_err.ok is False
        assert res_err.reason == "server_unreachable"

    # Explicit http.client.BadStatusLine via _request_json -> invalid_response & get_lifecycle -> None
    hook_bsl = IdleEvictHttpHook(http_timeout_sec=0.5, ignore_unreachable=True)

    def _raise_bsl(*_args: Any, **_kwargs: Any) -> Any:
        raise http.client.BadStatusLine("GARBAGE")

    hook_bsl._request_json = _raise_bsl  # type: ignore[method-assign]
    res_bsl = hook_bsl.evict("http://127.0.0.1:8080", timeout_sec=0.5)
    assert res_bsl.ok is False
    assert res_bsl.reason == "invalid_response"
    assert hook_bsl.get_lifecycle("http://127.0.0.1:8080") is None

    # 3. Empty string state ("") triggers GET /v1/lifecycle fallback
    with _MockLifecycleServer(
        post_responses=[(200, {"evicted": True, "lifecycle": {"state": "", "active_requests": 0}})],
        get_response=(200, {"lifecycle": {"state": "UNLOADED", "active_requests": 0}}),
    ) as srv_empty:
        res_empty = hook.evict(srv_empty.url, timeout_sec=1.0)
        assert res_empty.ok is True
        assert res_empty.state == "UNLOADED"
        assert srv_empty.get_calls == 1


def test_eviction_503_retry_state_check_and_evict_all() -> None:
    hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.04)

    # HTTP 503 retries until UNLOADED
    with _MockLifecycleServer(
        [
            (503, {"error": "busy"}),
            (200, {"evicted": True, "lifecycle": {"state": "UNLOADED", "active_requests": 0}}),
        ]
    ) as srv1, _MockLifecycleServer(
        [
            # Even if evicted=True, state != UNLOADED must NOT falsely succeed
            (200, {"evicted": True, "lifecycle": {"state": "LOADED", "active_requests": 0}}),
        ]
    ) as srv2:
        results = hook.evict_all([srv1.url, srv2.url], timeout_sec=0.15)
        assert len(results) == 2
        assert results[0].ok is True
        assert results[0].attempts == 2
        assert results[1].ok is False
        assert results[1].state == "LOADED"
        assert results[1].reason == "eviction_incomplete"


def test_window_server_desktop_threshold_and_agx_guard_fs_gxd3() -> None:
    """fs-gxd3: routine desktop WindowServer (<80% CPU, idle AGX) is advisory, not a strict-bench blocker."""
    ws_desktop = ProcessInfo(
        pid=394,
        ppid=1,
        pgid=394,
        cpu_pct=42.5,
        rss_mib=180.0,
        phys_footprint_mib=None,
        command="/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer -daemon",
    )
    ws_heavy = ProcessInfo(
        pid=394,
        ppid=1,
        pgid=394,
        cpu_pct=85.0,
        rss_mib=220.0,
        phys_footprint_mib=None,
        command="/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer -daemon",
    )

    # 1. Routine desktop WindowServer (42.5% CPU, AGX 0.5% idle) -> quiescent=True, advisory only.
    rep_desktop = scan_quiescence(
        processes=[ws_desktop],
        exclude_self=False,
        agx_device_util_pct=0.5,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_desktop.quiescent is True
    assert rep_desktop.contender_count == 0
    assert rep_desktop.contenders == []
    assert len(rep_desktop.advisory_contenders) == 1
    assert rep_desktop.advisory_contenders[0].category == "window_server"
    assert QuiescenceReport.from_dict(rep_desktop.to_dict()) == rep_desktop

    # 2. Routine desktop WindowServer WITH active external AGX (>= 5%) STILL blocks via AGX guard.
    rep_agx = scan_quiescence(
        processes=[ws_desktop],
        exclude_self=False,
        agx_device_util_pct=12.0,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_agx.quiescent is False
    assert "external_agx_util:12.0%" in rep_agx.reason

    # 3. Heavy WindowServer (>= 80% default) STILL blocks as window_server contender.
    rep_heavy = scan_quiescence(
        processes=[ws_heavy],
        exclude_self=False,
        agx_device_util_pct=0.5,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_heavy.quiescent is False
    assert rep_heavy.contender_count == 1
    assert rep_heavy.categories == ["window_server"]
    assert rep_heavy.advisory_contenders == []

    # 4. Operator can opt into stricter WindowServer blocking (e.g. headless Mac at 15%).
    rep_strict = scan_quiescence(
        processes=[ws_desktop],
        exclude_self=False,
        agx_device_util_pct=0.5,
        active_gpu_jobs=0,
        window_server_block_cpu_pct=15.0,
        external_flock_held=False,
    )
    assert rep_strict.quiescent is False
    assert rep_strict.contender_count == 1
    assert rep_strict.categories == ["window_server"]

    th = BurdenThresholds(window_server_block_cpu_pct=55.0, browser_block_cpu_pct=12.0)
    th_rt = BurdenThresholds.from_dict(th.to_dict())
    assert th_rt.window_server_block_cpu_pct == 55.0
    assert th_rt.browser_block_cpu_pct == 12.0

    # 5. Idle background browser helpers (<15% CPU, AGX idle) are advisory; active (>=15% or AGX>=5%) block.
    chrome_idle_helper = ProcessInfo(
        pid=39046,
        ppid=38902,
        pgid=38902,
        cpu_pct=1.2,
        rss_mib=210.0,
        phys_footprint_mib=None,
        command="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper (Renderer) --type=renderer",
    )
    chrome_active_helper = ProcessInfo(
        pid=39047,
        ppid=38902,
        pgid=38902,
        cpu_pct=22.0,
        rss_mib=400.0,
        phys_footprint_mib=None,
        command="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper (GPU) --type=gpu-process",
    )
    rep_idle_browser = scan_quiescence(
        processes=[chrome_idle_helper],
        exclude_self=False,
        agx_device_util_pct=0.4,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_idle_browser.quiescent is True
    assert rep_idle_browser.contender_count == 0
    assert len(rep_idle_browser.advisory_contenders) == 1
    assert rep_idle_browser.advisory_contenders[0].category == "browser"

    rep_active_browser = scan_quiescence(
        processes=[chrome_active_helper],
        exclude_self=False,
        agx_device_util_pct=0.4,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_active_browser.quiescent is False
    assert rep_active_browser.contender_count == 1
    assert rep_active_browser.categories == ["browser"]

    rep_strict_browser = scan_quiescence(
        processes=[chrome_idle_helper],
        exclude_self=False,
        agx_device_util_pct=0.4,
        active_gpu_jobs=0,
        browser_block_cpu_pct=0.5,
        external_flock_held=False,
    )
    assert rep_strict_browser.quiescent is False
    assert rep_strict_browser.contender_count == 1


def test_mediaanalysisd_classification_and_sanitized_summary_fs_fvof() -> None:
    """fs-fvof: classify MediaAnalysis/photoanalysisd as os_indexing_or_backup and surface sanitized basenames."""
    from fast_worker.quiescence import format_contender_summary, sanitize_contender_basename

    media_proc = ProcessInfo(
        pid=43666,
        ppid=1,
        pgid=43666,
        cpu_pct=171.2,
        rss_mib=230.0,
        phys_footprint_mib=None,
        command="/System/Library/PrivateFrameworks/MediaAnalysis.framework/Versions/A/mediaanalysisd",
    )
    photo_proc = ProcessInfo(
        pid=43667,
        ppid=1,
        pgid=43667,
        cpu_pct=12.4,
        rss_mib=180.0,
        phys_footprint_mib=None,
        command="/System/Library/PrivateFrameworks/PhotoAnalysis.framework/Versions/A/Support/photoanalysisd",
    )
    truncated_media = ProcessInfo(
        pid=43668,
        ppid=1,
        pgid=43668,
        cpu_pct=55.0,
        rss_mib=100.0,
        phys_footprint_mib=None,
        command="/System/Library/PrivateFrameworks/MediaAnalysis.framework/Versio",
    )
    quiet_media = ProcessInfo(
        pid=43669,
        ppid=1,
        pgid=43669,
        cpu_pct=1.2,
        rss_mib=90.0,
        phys_footprint_mib=None,
        command="/System/Library/PrivateFrameworks/MediaAnalysis.framework/Versions/A/mediaanalysisd",
    )
    ide_helper = ProcessInfo(
        pid=83666,
        ppid=83926,
        pgid=83926,
        cpu_pct=74.3,
        rss_mib=80.0,
        phys_footprint_mib=None,
        command=(
            "/Applications/CodeEditor.app/Contents/Frameworks/CodeEditor Helper.app/"
            "Contents/MacOS/CodeEditor Helper --type=gpu-process --user-data-dir=/private/secret_profile/data"
        ),
    )
    ws_heavy = ProcessInfo(
        pid=394,
        ppid=1,
        pgid=394,
        cpu_pct=86.0,
        rss_mib=400.0,
        phys_footprint_mib=None,
        command="/System/Library/Frameworks/CoreServices.framework/WindowServer -daemon",
    )

    assert classify_contender_process(media_proc) == "os_indexing_or_backup"
    assert classify_contender_process(photo_proc) == "os_indexing_or_backup"
    assert classify_contender_process(truncated_media) == "os_indexing_or_backup"
    assert classify_contender_process(quiet_media) is None

    rep = scan_quiescence(
        processes=[media_proc, ide_helper, ws_heavy],
        exclude_self=False,
        agx_device_util_pct=0.5,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep.quiescent is False
    assert rep.contender_count == 3
    assert "os_indexing_or_backup" in rep.categories

    summary = format_contender_summary(rep.contenders)
    assert summary is not None
    assert "os_indexing_or_backup:mediaanalysisd(pid=43666,171%)" in summary
    assert "ide_helper:codeeditor_helper(pid=83666,74%)" in summary
    assert "window_server(pid=394,86%)" in summary
    # Never expose private paths or CLI arguments in telemetry summaries.
    assert "secret_profile" not in summary
    assert "/System/Library" not in summary
    assert "--user-data-dir" not in summary
    assert sanitize_contender_basename("/var/private/secret_dir/my_daemon --token=xyz") == "my_daemon"
    assert sanitize_contender_basename("") is None

    # Deep >120-char macOS framework paths must keep their full executable basename
    # (not truncated at char 120 like "mdworker_s" or "anecompi"), and ANECompilerService
    # classifies under compiler_toolchain.
    deep_mdworker = ProcessInfo(
        pid=11613,
        ppid=1,
        pgid=11613,
        cpu_pct=8.5,
        rss_mib=14.0,
        phys_footprint_mib=None,
        command=(
            "/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/"
            "Metadata.framework/Versions/A/Support/mdworker_shared -s mdworker"
        ),
    )
    deep_ane = ProcessInfo(
        pid=35806,
        ppid=1,
        pgid=35806,
        cpu_pct=98.6,
        rss_mib=111.0,
        phys_footprint_mib=None,
        command=(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/XPCServices/"
            "ANECompilerService.xpc/Contents/MacOS/ANECompilerService"
        ),
    )
    rep_deep = scan_quiescence(
        processes=[deep_mdworker, deep_ane],
        exclude_self=False,
        agx_device_util_pct=0.2,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    deep_summary = format_contender_summary(rep_deep.contenders)
    assert deep_summary is not None
    assert "os_indexing_or_backup:mdworker_shared(pid=11613,8%)" in deep_summary or (
        "os_indexing_or_backup:mdworker_shared(pid=11613,9%)" in deep_summary
    )
    assert "compiler_toolchain:anecompilerservice(pid=35806,99%)" in deep_summary
    assert "mdworker_s(" not in deep_summary
    assert "anecompi(" not in deep_summary


def test_ide_helper_advisory_threshold_and_agx_guard_fs_rjg3() -> None:
    """fs-rjg3: Electron/IDE UI helpers <= threshold with AGX < 5% are advisory; AGX >= 5% or > threshold blocks."""
    ide_idle = ProcessInfo(
        pid=83666,
        ppid=83926,
        pgid=83926,
        cpu_pct=51.0,
        rss_mib=59.0,
        phys_footprint_mib=None,
        command=(
            "/Applications/CodeEditor.app/Contents/Frameworks/CodeEditor Helper.app/"
            "Contents/MacOS/CodeEditor Helper --type=gpu-process"
        ),
    )
    vscode_renderer = ProcessInfo(
        pid=83667,
        ppid=83926,
        pgid=83926,
        cpu_pct=60.0,
        rss_mib=120.0,
        phys_footprint_mib=None,
        command=(
            "/Applications/Visual Studio Code.app/Contents/Frameworks/Code Helper (Renderer).app/"
            "Contents/MacOS/Code Helper (Renderer) --type=renderer"
        ),
    )
    ide_heavy = ProcessInfo(
        pid=83668,
        ppid=83926,
        pgid=83926,
        cpu_pct=75.0,
        rss_mib=180.0,
        phys_footprint_mib=None,
        command=(
            "/Applications/Cursor.app/Contents/Frameworks/Cursor Helper (GPU).app/"
            "Contents/MacOS/Cursor Helper (GPU) --type=gpu-process"
        ),
    )
    lang_server = ProcessInfo(
        pid=84557,
        ppid=83926,
        pgid=83926,
        cpu_pct=50.0,
        rss_mib=400.0,
        phys_footprint_mib=None,
        command="/Applications/CodeEditor.app/Contents/Resources/bin/language_server --standalone",
    )

    assert classify_contender_process(ide_idle) == "ide_helper"
    assert classify_contender_process(vscode_renderer) == "ide_helper"
    assert classify_contender_process(ide_heavy) == "ide_helper"
    # Non-UI backend servers / compute workers must NOT be downgraded to ide_helper.
    assert classify_contender_process(lang_server) == "high_cpu_process"

    # 1. IDE helpers <= threshold (default 60%) with AGX < 5% -> advisory & quiescent!
    rep_advisory = scan_quiescence(
        processes=[ide_idle, vscode_renderer],
        exclude_self=False,
        agx_device_util_pct=0.0,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_advisory.quiescent is True
    assert rep_advisory.contender_count == 0
    assert len(rep_advisory.advisory_contenders) == 2
    assert all(c.category == "ide_helper" for c in rep_advisory.advisory_contenders)

    # 2. High AGX GPU util (>= 5%) STILL blocks strict admission even when IDE CPU <= threshold.
    rep_agx_busy = scan_quiescence(
        processes=[ide_idle],
        exclude_self=False,
        agx_device_util_pct=12.0,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_agx_busy.quiescent is False
    assert "external_agx_util:12.0%" in rep_agx_busy.reason

    # 3. IDE helper > threshold blocks strict admission.
    rep_heavy = scan_quiescence(
        processes=[ide_heavy],
        exclude_self=False,
        agx_device_util_pct=0.5,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_heavy.quiescent is False
    assert rep_heavy.contender_count == 1
    assert rep_heavy.categories == ["ide_helper"]

    # 4. Tightening threshold via config (e.g. 40% or 0% on headless node) blocks 51% helper.
    for cap in (40.0, 0.0):
        rep_tight = scan_quiescence(
            processes=[ide_idle],
            exclude_self=False,
            agx_device_util_pct=0.0,
            active_gpu_jobs=0,
            ide_helper_block_cpu_pct=cap,
            external_flock_held=False,
        )
        assert rep_tight.quiescent is False
        assert rep_tight.contender_count == 1

    # 5. BurdenThresholds round-trip preserves ide_helper_block_cpu_pct.
    th = BurdenThresholds(ide_helper_block_cpu_pct=45.0)
    assert BurdenThresholds.from_dict(th.to_dict()).ide_helper_block_cpu_pct == 45.0


def test_darwin_agx_perf_stats_min_interval_prevents_self_reset_fs_pw8p() -> None:
    """fs-pw8p: throttling sample_burden() prevents back-to-back calls from self-zeroing AGX util."""
    from fast_worker.telemetry import DarwinTelemetryProbe

    probe = object.__new__(DarwinTelemetryProbe)
    probe._lock = threading.Lock()
    probe._swap_tracker = _SwapDeltaTracker(window_sec=10.0)
    probe._prev_cpu_ticks = None
    probe._ioreport = None
    probe._total_mem_gb = 48.0
    probe.agx_perf_min_interval_sec = 0.10
    probe._last_agx_perf_mono = 0.0
    probe._last_agx_perf_vals = None
    probe._read_vm_pressure = lambda: "normal"  # type: ignore[method-assign]
    probe._read_free_uma_gb = lambda _p: 30.0  # type: ignore[method-assign]
    probe._read_swap_usage = lambda: (0.0, 0.0, 0.0)  # type: ignore[method-assign]
    probe._read_thermal_and_power = lambda: ("nominal", "normal")  # type: ignore[method-assign]
    probe._read_cpu_ticks = lambda: None  # type: ignore[method-assign]

    iokit_reads = {"count": 0}

    def _fake_read_agx() -> tuple[float | None, float | None, float | None, float | None, int | None]:
        iokit_reads["count"] += 1
        # First kernel read returns 28%; immediate second read simulates macOS reset-on-read (0%).
        return (28.0 if iokit_reads["count"] == 1 else 0.0, 12.0, 1.0, 0.5, 0)

    probe._read_agx_perf_stats = _fake_read_agx  # type: ignore[method-assign]

    s1 = probe.sample_burden()
    s2 = probe.sample_burden()
    assert s1.agx_device_util_pct == 28.0
    assert s2.agx_device_util_pct == 28.0
    assert iokit_reads["count"] == 1

    # Direct _read_agx_perf_stats() call stays uncached.
    direct = probe._read_agx_perf_stats()
    assert iokit_reads["count"] == 2
    assert direct[0] == 0.0


def test_mtl_compiler_service_xpc_active_gpu_vs_idle_fs_65t4() -> None:
    """fs-65t4: MTLCompilerService blocks when active_gpu_jobs=0, advisory when active_gpu_jobs>0."""
    mtl_xpc = ProcessInfo(
        pid=28094,
        ppid=1,
        pgid=28094,
        cpu_pct=88.5,
        rss_mib=180.0,
        phys_footprint_mib=None,
        command=(
            "/System/Library/Frameworks/Metal.framework/Versions/A/XPCServices/"
            "MTLCompilerService.xpc/Contents/MacOS/MTLCompilerService"
        ),
    )
    mtl_bare = ProcessInfo(
        pid=28095,
        ppid=1,
        pgid=28095,
        cpu_pct=42.0,
        rss_mib=90.0,
        phys_footprint_mib=None,
        command="MTLCompilerService",
    )
    mtl_idle = ProcessInfo(
        pid=28096,
        ppid=1,
        pgid=28096,
        cpu_pct=2.0,
        rss_mib=30.0,
        phys_footprint_mib=None,
        command=(
            "/System/Library/Frameworks/Metal.framework/Versions/A/XPCServices/"
            "MTLCompilerService.xpc/Contents/MacOS/MTLCompilerService"
        ),
    )
    ext_clang = ProcessInfo(
        pid=28097,
        ppid=1,
        pgid=28097,
        cpu_pct=75.0,
        rss_mib=250.0,
        phys_footprint_mib=None,
        command="/usr/bin/clang++ -O3 foo.cpp",
    )

    assert classify_contender_process(mtl_xpc) == "compiler_toolchain"
    assert classify_contender_process(mtl_bare) == "compiler_toolchain"
    assert classify_contender_process(mtl_idle) is None

    # 1. Before admission (active_gpu_jobs=0): MTLCompilerService blocks as external contender.
    rep_idle = scan_quiescence(
        processes=[mtl_xpc, mtl_bare, mtl_idle],
        exclude_self=False,
        agx_device_util_pct=0.0,
        active_gpu_jobs=0,
        external_flock_held=False,
    )
    assert rep_idle.quiescent is False
    assert rep_idle.contender_count == 2
    assert rep_idle.categories == ["compiler_toolchain"]
    assert all(c.basename == "mtlcompilerservice" for c in rep_idle.contenders)
    assert rep_idle.advisory_contenders == []

    # 2. During an active managed GPU job (active_gpu_jobs=1): MTLCompilerService is advisory only.
    rep_active = scan_quiescence(
        processes=[mtl_xpc, mtl_bare],
        exclude_self=False,
        agx_device_util_pct=92.0,
        active_gpu_jobs=1,
        external_flock_held=False,
    )
    assert rep_active.quiescent is True
    assert rep_active.contender_count == 0
    assert rep_active.categories == []
    assert rep_active.contenders == []
    assert len(rep_active.advisory_contenders) == 2
    assert all(c.basename == "mtlcompilerservice" for c in rep_active.advisory_contenders)

    # 3. Real external compiler/contender during an active GPU job STILL blocks.
    rep_mixed = scan_quiescence(
        processes=[mtl_xpc, ext_clang],
        exclude_self=False,
        agx_device_util_pct=90.0,
        active_gpu_jobs=1,
        external_flock_held=False,
    )
    assert rep_mixed.quiescent is False
    assert rep_mixed.contender_count == 1
    assert rep_mixed.contenders[0].pid == 28097
    assert rep_mixed.contenders[0].category == "compiler_toolchain"
    assert len(rep_mixed.advisory_contenders) == 1
    assert rep_mixed.advisory_contenders[0].pid == 28094


def test_cltm_off_exclusion_dvfs_guards_and_heavy_ml_quiescence_fs_sm9y() -> None:
    """Verify CLTM OFF/IDLE exclusion, DVFS P0/starts_with_off guards, and heavy ML Python quiescence (fs-sm9y)."""
    from fast_worker.telemetry import (
        DarwinTelemetryProbe,
        compute_cltm_clamped_frac,
        resolve_dvfs_state_freq_mhz,
    )
    import ctypes
    import fast_worker.placement as placement_mod

    # 1. CLTM denominator skips OFF/IDLE ticks: 80% OFF + 20% P3_CLTM -> 1.00 (not 0.20).
    assert compute_cltm_clamped_frac([("OFF", 80), ("P3_CLTM", 20)]) == pytest.approx(1.0)
    assert compute_cltm_clamped_frac([("OFF", 80), ("IDLE", 20)]) == pytest.approx(0.0)
    assert compute_cltm_clamped_frac(
        [("OFF", 50), ("NO_CLTM", 30), ("P3_CLTM", 20)]
    ) == pytest.approx(0.4)
    assert compute_cltm_clamped_frac([("NO_CLTM", 100)]) == pytest.approx(0.0)
    assert compute_cltm_clamped_frac([]) is None

    # 2. DVFS P0 and starts_with_off table mapping guards.
    table_with_off = [0.0, 338.0, 618.0, 1400.0]
    assert resolve_dvfs_state_freq_mhz(table_with_off, "OFF", 0) == 0.0
    assert resolve_dvfs_state_freq_mhz(table_with_off, "IDLE", 0) == 0.0
    assert resolve_dvfs_state_freq_mhz(table_with_off, "P0", 0) == 0.0
    assert resolve_dvfs_state_freq_mhz(table_with_off, "P1", 1) == 338.0
    assert resolve_dvfs_state_freq_mhz(table_with_off, "P3", 3) == 1400.0
    assert resolve_dvfs_state_freq_mhz(table_with_off, "P99", 1) is None

    table_no_off = [338.0, 618.0, 1400.0]
    assert resolve_dvfs_state_freq_mhz(table_no_off, "P0", 0) == 0.0
    assert resolve_dvfs_state_freq_mhz(table_no_off, "P1", 0) == 338.0
    assert resolve_dvfs_state_freq_mhz(table_no_off, "P2", 1) == 618.0
    assert resolve_dvfs_state_freq_mhz(table_no_off, "P3", 2) == 1400.0
    assert resolve_dvfs_state_freq_mhz(table_no_off, "P4", 0) is None

    # 3. Heavy >= 1 GiB ML Python workers caught at >= 0.5% CPU; LSPs exempt from compute_worker.
    heavy_ml_rss = ProcessInfo(
        pid=51001,
        ppid=1,
        pgid=51001,
        cpu_pct=0.8,
        rss_mib=1536.0,
        phys_footprint_mib=None,
        command="/opt/repo/.venv/bin/python3 scripts/bench_suite.py --model qwen",
    )
    heavy_ml_phys = ProcessInfo(
        pid=51002,
        ppid=1,
        pgid=51002,
        cpu_pct=0.6,
        rss_mib=200.0,
        phys_footprint_mib=1280.0,
        command="python3.12 -m mlx_vlm.generate --prompt hi",
    )
    light_ml = ProcessInfo(
        pid=51003,
        ppid=1,
        pgid=51003,
        cpu_pct=0.8,
        rss_mib=256.0,
        phys_footprint_mib=256.0,
        command="python3 scripts/bench_suite.py",
    )
    heavy_non_ml = ProcessInfo(
        pid=51004,
        ppid=1,
        pgid=51004,
        cpu_pct=0.8,
        rss_mib=1536.0,
        phys_footprint_mib=None,
        command="python3 -m http.server 8000",
    )
    lsp_py_low = ProcessInfo(
        pid=51005,
        ppid=1,
        pgid=51005,
        cpu_pct=18.0,
        rss_mib=2048.0,
        phys_footprint_mib=None,
        command="python3 /opt/lsp/pyright-language-server --mlx-project --stdio",
    )
    lsp_bin_low = ProcessInfo(
        pid=51006,
        ppid=1,
        pgid=51006,
        cpu_pct=20.0,
        rss_mib=1800.0,
        phys_footprint_mib=None,
        command="/Applications/Editor.app/Contents/Resources/bin/language_server --mlx",
    )
    lsp_high = ProcessInfo(
        pid=51007,
        ppid=1,
        pgid=51007,
        cpu_pct=50.0,
        rss_mib=2048.0,
        phys_footprint_mib=None,
        command="python3 /opt/lsp/language_server --stdio",
    )

    assert classify_contender_process(heavy_ml_rss) == "compute_worker"
    assert classify_contender_process(heavy_ml_phys) == "compute_worker"
    assert classify_contender_process(light_ml) is None
    assert classify_contender_process(heavy_non_ml) is None
    assert classify_contender_process(lsp_py_low) is None
    assert classify_contender_process(lsp_bin_low) is None
    assert classify_contender_process(lsp_high) == "high_cpu_process"

    # 4. DarwinTelemetryProbe.read_pid_footprint_mib uses shared RUSAGE_INFO_V6 (phys + neural).
    mib = 1 << 20

    class _MockLP:
        def proc_pid_rusage(self, pid: Any, flavor: int, buf_ptr: Any) -> int:
            if int(flavor) != placement_mod._RUSAGE_INFO_V6:
                return -1
            dst = ctypes.cast(buf_ptr, ctypes.POINTER(placement_mod._RusageInfoV6)).contents
            dst.ri_phys_footprint = 64 * mib
            dst.ri_neural_footprint = 32 * mib
            return 0

    probe = object.__new__(DarwinTelemetryProbe)
    probe._libproc = _MockLP()
    assert probe.read_pid_footprint_mib(4242) == pytest.approx(96.0)


def test_server_registry_auto_discovery_ssrf_and_dead_pid_pruning_fs_dfwu(
    tmp_path: Path,
) -> None:
    """Verify pure-stdlib server registry discovery, anti-SSRF, dead-PID pruning, and ECONNREFUSED fail-soft (fs-dfwu)."""
    import json
    import socket
    import subprocess
    import sys
    from fast_worker.eviction import (
        SERVER_REGISTRY_SCHEMA,
        discover_registered_evict_urls,
        merge_evict_urls,
    )

    state_dir = tmp_path / "fw_state"
    servers_dir = state_dir / "servers"
    servers_dir.mkdir(parents=True)

    # Spawn and reap a short child to obtain a guaranteed-dead PID.
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = dead_proc.pid
    dead_proc.wait(timeout=5.0)
    live_pid = os.getpid()

    # Reserve an ephemeral closed loopback port to prove fail-soft on ECONNREFUSED.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]

    def _write_reg(name: str, payload: dict[str, Any]) -> Path:
        p = servers_dir / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    _write_reg(
        f"{live_pid}_18080.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://127.0.0.1:18080/", "pid": live_pid, "lifecycle_evict": True},
    )
    _write_reg(
        f"{live_pid}_18081.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://localhost:18081", "pid": live_pid, "lifecycle_evict": True},
    )
    # Anti-SSRF: non-loopback LAN/metadata/external URLs MUST be rejected fail-closed!
    _write_reg(
        f"{live_pid}_ssrf1.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://192.168.1.99:8080", "pid": live_pid, "lifecycle_evict": True},
    )
    _write_reg(
        f"{live_pid}_ssrf2.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://169.254.169.254:80", "pid": live_pid, "lifecycle_evict": True},
    )
    _write_reg(
        f"{live_pid}_ssrf3.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://example.com:8080", "pid": live_pid, "lifecycle_evict": True},
    )
    # Wrong schema / lifecycle_evict=False / malformed JSON / dead PID.
    _write_reg(
        f"{live_pid}_badschema.json",
        {"schema": "other.v1", "url": "http://127.0.0.1:18082", "pid": live_pid, "lifecycle_evict": True},
    )
    _write_reg(
        f"{live_pid}_noevict.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://127.0.0.1:18083", "pid": live_pid, "lifecycle_evict": False},
    )
    (servers_dir / "corrupt.json").write_text("{not-json", encoding="utf-8")
    dead_file = _write_reg(
        f"{dead_pid}_18084.json",
        {"schema": SERVER_REGISTRY_SCHEMA, "url": "http://127.0.0.1:18084", "pid": dead_pid, "lifecycle_evict": True},
    )
    # Symlink to valid JSON must be ignored.
    ext_file = tmp_path / "external.json"
    ext_file.write_text(
        json.dumps({"schema": SERVER_REGISTRY_SCHEMA, "url": "http://127.0.0.1:18085", "pid": live_pid, "lifecycle_evict": True}),
        encoding="utf-8",
    )
    (servers_dir / "sym.json").symlink_to(ext_file)

    discovered = discover_registered_evict_urls(state_dir, prune_dead=True)
    assert discovered == ["http://127.0.0.1:18080", "http://localhost:18081"]
    assert not dead_file.exists(), "dead PID registry file should have been pruned"

    # Deduplicating merge preserves static order then appends unique discovered URLs.
    assert merge_evict_urls(["http://127.0.0.1:18080/"], discovered) == [
        "http://127.0.0.1:18080/",
        "http://localhost:18081",
    ]

    # Fail-soft on stale/crashed loopback port (ECONNREFUSED never blocks eviction).
    hook = IdleEvictHttpHook(http_timeout_sec=0.5, poll_interval_sec=0.02, ignore_unreachable=True)
    res_refused = hook.evict(f"http://127.0.0.1:{closed_port}", timeout_sec=1.0)
    assert res_refused.ok is True
    assert res_refused.reason == "server_not_running"








