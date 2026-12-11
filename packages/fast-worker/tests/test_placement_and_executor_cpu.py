"""CPU-only tests for fast_worker.placement, legacy_lock, and executor.

Verifies:
- Zero forbidden imports (fast_shared, mlx, numpy)
- Cross-platform placement plans (Darwin M4 Pro vs E-coreless M5 Pro/Max fallback,
  Linux disjoint CoreSetAllocator + sched_setaffinity + ionice + /proc parsing)
- Non-blocking LegacyFlockGuard & 3-var lock inheritance env vars
- Process-group teardown (grandchild kill + lock held until grandchild dies)
- SIGSTOP + cancel immediate exit via SIGCONT+SIGTERM
- Live Darwin PGID-wide taskpolicy -b/-B -p demotion & promotion on parent + child
- PGID phys_footprint memory watchdog catching grandchild allocations
- Timeout, exit code classification, and non-blocking log cap truncation
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from unittest import mock

import pytest

from fast_worker.executor import (
    CappedLogWriter,
    ExecutionReceipt,
    ExecutionSpec,
    JobExecutor,
    RECEIPT_SCHEMA_VERSION,
    RunningProcessHandle,
    _DarwinSigInfo,
    _apply_preexec,
    _peek_child_exited,
    execute_job,
    read_pgid_footprint_mib,
)
from fast_worker.legacy_lock import (
    DEFAULT_M4_LOCK_PATH,
    DEFAULT_M5_LOCK_PATH,
    GENERIC_GPU_LOCK_HELD_ENV,
    GPU_LOCK_HELD_PATH_ENV,
    LegacyFlockGuard,
    LegacyLockBusyError,
    M4_LOCK_HELD_ENV,
    _parse_lsof_flock_output,
    canonical_lock_path,
    inspect_external_flock_holder,
    is_lock_busy,
)
from fast_worker.placement import (
    CoreSetAllocator,
    DVFS_PREWARM_ENV,
    DarwinTaskpolicyPlacement,
    HostPlacementCaps,
    LinuxAffinityPlacement,
    NoopPlacement,
    PlacementDecision,
    PlacementPlan,
    PlacementRequest,
    SAFE_WIRED_LIMIT_BYTES_ENV,
    THREAD_ENV_KEYS,
    TOKENIZERS_PARALLELISM_ENV,
    _list_pgid_pids_procfs,
    _read_linux_proc_status_kb,
    build_child_env,
    build_placement_env,
    compute_safe_wired_limit_bytes,
    create_placement_backend,
    detect_host_placement_caps,
    list_pgid_pids,
    pause_process_group,
    read_pid_lifetime_max_footprint_mib,
    resume_process_group,
)

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_for_file_int(path: Path, timeout_sec: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if path.exists():
            txt = path.read_text(encoding="utf-8").strip()
            if txt.isdigit():
                return int(txt)
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for integer PID in {path}")


def _read_darwin_pri(pid: int) -> int:
    out = subprocess.check_output(
        ["ps", "-o", "pri=", "-p", str(pid)],
        text=True,
        timeout=5.0,
    ).strip()
    return int(out)


# ---------------------------------------------------------------------------
# 1. Zero forbidden imports & dataclass serialization
# ---------------------------------------------------------------------------


def test_zero_forbidden_imports_isolated_subprocess() -> None:
    """Importing placement, legacy_lock, and executor loads zero fast_shared/mlx/numpy."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    code = (
        "import sys; "
        "import fast_worker.placement, fast_worker.legacy_lock, fast_worker.executor; "
        "forbidden = [m for m in ('fast_shared', 'mlx', 'numpy') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden imports loaded: {forbidden}'; "
        "print('CLEAN')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10.0,
    )
    assert res.stdout.strip() == "CLEAN"
    for mod in ("fast_shared", "mlx", "numpy"):
        assert mod not in sys.modules


def test_dataclass_round_trips_and_validation() -> None:
    req = PlacementRequest(
        core_tier="eff",
        cpu_cores=2,
        cpu_threads=4,
        pin_cores=[3, 1, 3],
        mem_limit_gb=1.5,
        nice=5,
        io_class="idle",
        preserve_thread_env=False,
        prevent_sleep=True,
        dvfs_prewarm_hint=True,
        safe_wired_limit_bytes=8 * (1 << 30),
    )
    assert req.pin_cores == [3, 1]
    assert req.effective_threads() == 4
    req2 = PlacementRequest.from_dict(json.loads(json.dumps(req.to_dict())))
    assert req2 == req

    caps = HostPlacementCaps(
        system="Darwin",
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_taskpolicy=True,
        has_caffeinate=True,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
        mem_gb=48.0,
    )
    assert HostPlacementCaps.from_dict(json.loads(json.dumps(caps.to_dict()))) == caps

    plan = PlacementPlan(
        argv_prefix=["taskpolicy", "-c", "utility", "--"],
        env_overrides={"OMP_NUM_THREADS": "2"},
        preexec_affinity=None,
        preexec_nice=10,
        effective_tier="utility",
        warnings=["fallback"],
        prevent_sleep=True,
    )
    assert PlacementDecision is PlacementPlan
    assert PlacementPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan

    spec = ExecutionSpec(
        job_id="job-roundtrip",
        cmd=[sys.executable, "-c", "print('ok')"],
        cwd="/tmp",
        env={"CUSTOM_VAR": "42"},
        placement=req,
        timeout_sec=30.0,
        kill_grace_sec=5.0,
        mem_limit_gb=2.0,
        legacy_lock_path="/tmp/test.lock",
        log_path="/tmp/job.log",
        max_log_bytes=4096,
        pausable=True,
        demotable=True,
        watchdog_interval_sec=0.25,
        stall_timeout_sec=12.5,
        on_output_liveness=lambda _ts, _line: None,
    )
    serialized_spec = spec.to_dict()
    assert "on_output_liveness" not in serialized_spec
    assert serialized_spec["stall_timeout_sec"] == 12.5
    assert ExecutionSpec.from_dict(json.loads(json.dumps(serialized_spec))) == spec

    receipt = ExecutionReceipt(
        job_id="job-roundtrip",
        state="succeeded",
        exit_code=0,
        failure_reason=None,
        started_at=100.0,
        finished_at=101.5,
        duration_s=1.5,
        peak_pgrp_footprint_mib=12.5,
        end_pgrp_footprint_mib=10.0,
        placement_tier="utility",
        placement_warnings=["warn1"],
        legacy_lock_path="/private/tmp/test.lock",
        log_bytes_written=128,
        log_truncated=False,
        demoted_count=1,
        paused_count=0,
        last_output_at=101.25,
        last_log_line="final line",
    )
    assert receipt.schema_version == RECEIPT_SCHEMA_VERSION
    assert ExecutionReceipt.from_dict(json.loads(json.dumps(receipt.to_dict()))) == receipt

    with pytest.raises(ValueError):
        PlacementRequest(core_tier="invalid")
    with pytest.raises(ValueError):
        PlacementRequest(io_class="realtime")
    with pytest.raises(ValueError):
        PlacementRequest(cpu_cores=0)
    with pytest.raises(ValueError):
        PlacementRequest(mem_limit_gb=float("nan"))
    with pytest.raises(ValueError):
        PlacementRequest(nice=25)
    with pytest.raises(ValueError):
        PlacementRequest(safe_wired_limit_bytes=0)
    with pytest.raises(ValueError):
        ExecutionSpec(job_id="bad-stall", cmd=["true"], stall_timeout_sec=0.0)
    with pytest.raises(ValueError):
        ExecutionSpec(job_id="bad-stall-nan", cmd=["true"], stall_timeout_sec=float("nan"))
    with pytest.raises(ValueError):
        ExecutionSpec(job_id="bad-stall-bool", cmd=["true"], stall_timeout_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExecutionReceipt(state="bogus")


# ---------------------------------------------------------------------------
# 2. Darwin taskpolicy & M5 Pro/Max eff_cores=0 fallback placement tests
# ---------------------------------------------------------------------------


def test_darwin_placement_rules_and_m5_pro_eff_cores_zero_fallback() -> None:
    m4_caps = HostPlacementCaps(
        system="Darwin",
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_taskpolicy=True,
        has_caffeinate=True,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    m4_backend = create_placement_backend(m4_caps)
    assert isinstance(m4_backend, DarwinTaskpolicyPlacement)

    # perf and auto MUST omit `-c` (never `-c default` / `-c user-initiated`, which fail rc=64).
    for tier in ("auto", "perf"):
        plan = m4_backend.plan(PlacementRequest(core_tier=tier, cpu_cores=2))
        assert plan.argv_prefix == []
        assert "-c" not in plan.argv_prefix
        assert plan.effective_tier == tier
        assert plan.warnings == []

    # utility avoids IOPOL_THROTTLE unless io_class='idle' is explicitly set.
    util_plan = m4_backend.plan(PlacementRequest(core_tier="utility", cpu_cores=2))
    assert util_plan.argv_prefix == ["taskpolicy", "-c", "utility", "--"]
    assert "-d" not in util_plan.argv_prefix

    util_idle = m4_backend.plan(PlacementRequest(core_tier="utility", io_class="idle"))
    assert util_idle.argv_prefix == ["taskpolicy", "-c", "utility", "-d", "throttle", "--"]

    # eff on M4 Pro (eff_cores=4) uses `-c background`.
    eff_m4 = m4_backend.plan(PlacementRequest(core_tier="eff", cpu_cores=2))
    assert eff_m4.argv_prefix == ["taskpolicy", "-c", "background", "--"]
    assert eff_m4.effective_tier == "eff"
    assert eff_m4.preexec_nice is None
    assert eff_m4.warnings == []

    # bg uses `-b`.
    bg_m4 = m4_backend.plan(PlacementRequest(core_tier="bg"))
    assert bg_m4.argv_prefix == ["taskpolicy", "-b", "--"]
    assert bg_m4.effective_tier == "bg"

    # Optional `-m <MiB> -P kill` direct-child hint.
    mem_plan = m4_backend.plan(PlacementRequest(core_tier="perf", mem_limit_gb=2.0))
    assert mem_plan.argv_prefix == ["taskpolicy", "-m", "2048", "-P", "kill", "--"]
    no_hint_backend = DarwinTaskpolicyPlacement(m4_caps, enable_mem_limit_hint=False)
    assert no_hint_backend.plan(PlacementRequest(core_tier="perf", mem_limit_gb=2.0)).argv_prefix == []

    # M5 Pro / M5 Max (eff_cores == 0): MUST NOT emit `-c background`; falls back to utility + nice=10 + warning.
    m5_pro_caps = HostPlacementCaps(
        system="Darwin",
        cpu_cores=18,
        perf_cores=18,
        eff_cores=0,
        has_taskpolicy=True,
        has_caffeinate=True,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    m5_pro_backend = DarwinTaskpolicyPlacement(m5_pro_caps)
    eff_m5_pro = m5_pro_backend.plan(PlacementRequest(core_tier="eff", cpu_cores=4))
    assert eff_m5_pro.argv_prefix == ["taskpolicy", "-c", "utility", "--"]
    assert "background" not in eff_m5_pro.argv_prefix
    assert eff_m5_pro.effective_tier == "utility"
    assert eff_m5_pro.preexec_nice == 10
    assert any("eff_cores=0" in w for w in eff_m5_pro.warnings)

    # pin_cores warns on Darwin; prevent_sleep respects has_caffeinate.
    pin_plan = m4_backend.plan(PlacementRequest(pin_cores=[0, 1], prevent_sleep=True))
    assert pin_plan.preexec_affinity is None
    assert pin_plan.prevent_sleep is True
    assert any("pin_cores" in w for w in pin_plan.warnings)


def test_thread_env_injection_and_dvfs_prewarm() -> None:
    env1 = build_placement_env(PlacementRequest(cpu_cores=1, dvfs_prewarm_hint=True))
    for k in THREAD_ENV_KEYS:
        assert env1[k] == "1"
    assert env1[TOKENIZERS_PARALLELISM_ENV] == "false"
    assert env1[DVFS_PREWARM_ENV] == "1"

    env4 = build_placement_env(PlacementRequest(cpu_cores=2, cpu_threads=4))
    for k in THREAD_ENV_KEYS:
        assert env4[k] == "4"
    assert TOKENIZERS_PARALLELISM_ENV not in env4
    assert DVFS_PREWARM_ENV not in env4

    env_preserved = build_placement_env(
        PlacementRequest(cpu_cores=1, preserve_thread_env=True, dvfs_prewarm_hint=True)
    )
    for k in THREAD_ENV_KEYS:
        assert k not in env_preserved
    assert TOKENIZERS_PARALLELISM_ENV not in env_preserved
    assert env_preserved[DVFS_PREWARM_ENV] == "1"


# ---------------------------------------------------------------------------
# 3. Mocked Linux CoreSetAllocator, LinuxAffinityPlacement & /proc parsing
# ---------------------------------------------------------------------------


def test_linux_core_set_allocator_disjoint_and_oversubscribed() -> None:
    alloc = CoreSetAllocator(available_cores=[0, 1, 2, 3, 4, 5, 6, 7])

    c1, w1 = alloc.allocate(2)
    c2, w2 = alloc.allocate(2)
    c3, w3 = alloc.allocate(2)
    c4, w4 = alloc.allocate(2)
    assert [c1, c2, c3, c4] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert w1 == w2 == w3 == w4 == []

    # Oversubscription falls back to least-used cores with a warning.
    c5, w5 = alloc.allocate(2)
    assert c5 == [0, 1]
    assert any("oversubscribed" in w.lower() for w in w5)

    # Releasing [2, 3] frees them for the next disjoint allocation.
    alloc.release(c2)
    c6, w6 = alloc.allocate(2)
    assert c6 == [2, 3]
    assert w6 == []

    # Explicit pin_cores honors requested cores and warns on unavailable IDs.
    c7, w7 = alloc.allocate(1, pin_cores=[6, 99])
    assert c7 == [6]
    assert any("unavailable" in w.lower() for w in w7)

    # Thread safety stress test.
    alloc_mt = CoreSetAllocator(available_cores=list(range(8)))
    results: list[list[int]] = []
    lock = threading.Lock()

    def _worker() -> None:
        cores, _ = alloc_mt.allocate(1)
        with lock:
            results.append(cores)
        time.sleep(0.01)
        alloc_mt.release(cores)

    threads = [threading.Thread(target=_worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 16
    assert all(v == 0 for v in alloc_mt.in_use_counts().values())


def test_linux_affinity_placement_and_sched_setaffinity_mock(tmp_path: Path) -> None:
    linux_caps = HostPlacementCaps(
        system="Linux",
        cpu_cores=8,
        perf_cores=8,
        eff_cores=0,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=True,
        has_ionice=True,
        has_systemd_run=True,
    )
    backend = create_placement_backend(
        linux_caps,
        available_cores=[0, 1, 2, 3, 4, 5, 6, 7],
        use_systemd_run_mem=True,
    )
    assert isinstance(backend, LinuxAffinityPlacement)

    p1 = backend.plan(
        PlacementRequest(core_tier="eff", cpu_cores=2, io_class="idle", mem_limit_gb=1.0)
    )
    p2 = backend.plan(PlacementRequest(core_tier="bg", cpu_cores=2))
    assert p1.preexec_affinity == [0, 1]
    assert p2.preexec_affinity == [2, 3]
    assert p1.preexec_nice == 10
    assert p2.preexec_nice == 15
    assert "ionice" in p1.argv_prefix
    assert "systemd-run" in p1.argv_prefix

    backend.release_plan(p1)
    p3 = backend.plan(PlacementRequest(core_tier="perf", cpu_cores=2))
    assert p3.preexec_affinity == [0, 1]
    assert p3.preexec_nice is None

    # Verify _apply_preexec calls os.sched_setaffinity and os.setpriority when available.
    fake_setaffinity = mock.Mock()
    fake_setpriority = mock.Mock()
    with (
        mock.patch.object(os, "sched_setaffinity", fake_setaffinity, create=True),
        mock.patch.object(os, "setpriority", fake_setpriority),
    ):
        _apply_preexec([2, 3], 10)
    fake_setaffinity.assert_called_once_with(0, {2, 3})
    fake_setpriority.assert_called_once_with(os.PRIO_PROCESS, 0, 10)

    # Verify Linux /proc/<pid>/stat & /proc/<pid>/status helpers handle tricky comm names.
    proc_root = tmp_path / "proc"
    (proc_root / "101").mkdir(parents=True)
    (proc_root / "101" / "stat").write_text("101 (python 3 (worker)) S 1 101 101 0 -1\n", encoding="utf-8")
    (proc_root / "101" / "status").write_text("Name:\tpython3\nVmRSS:\t20480 kB\nVmHWM:\t24576 kB\n", encoding="utf-8")
    (proc_root / "102").mkdir(parents=True)
    (proc_root / "102" / "stat").write_text("102 (child) S 101 101 101 0 -1\n", encoding="utf-8")
    (proc_root / "103").mkdir(parents=True)
    (proc_root / "103" / "stat").write_text("103 (other) S 1 999 999 0 -1\n", encoding="utf-8")

    assert _list_pgid_pids_procfs(101, proc_root=proc_root) == [101, 102]
    assert _read_linux_proc_status_kb(101, "VmRSS", proc_root=proc_root) == pytest.approx(20.0)
    assert _read_linux_proc_status_kb(101, "VmHWM", proc_root=proc_root) == pytest.approx(24.0)

    # Noop backend dispatch for unknown OS.
    noop = create_placement_backend(
        HostPlacementCaps(
            system="FreeBSD",
            cpu_cores=4,
            perf_cores=4,
            eff_cores=0,
            has_taskpolicy=False,
            has_caffeinate=False,
            has_taskset=False,
            has_ionice=False,
            has_systemd_run=False,
        )
    )
    assert isinstance(noop, NoopPlacement)


# ---------------------------------------------------------------------------
# 4. Non-blocking LegacyFlockGuard & 3-var env inheritance
# ---------------------------------------------------------------------------


def test_legacy_flock_nonblocking_and_three_env_vars(tmp_path: Path) -> None:
    nonexistent = tmp_path / "does_not_exist.lock"
    assert is_lock_busy(nonexistent) is False
    assert not nonexistent.exists()

    # Symlink canonicalization invariant (mirrors macOS /tmp -> /private/tmp).
    real_dir = tmp_path / "real_locks"
    real_dir.mkdir()
    link_dir = tmp_path / "link_locks"
    link_dir.symlink_to(real_dir)
    lock_via_link = link_dir / "custom_gpu.lock"
    lock_via_real = real_dir / "custom_gpu.lock"

    guard = LegacyFlockGuard(lock_via_link)
    assert guard.lock_path == canonical_lock_path(lock_via_real)

    # Verify child_env_vars on custom / M5 lock (strictly NO M4_GPU_LOCK_HELD!).
    custom_env = guard.child_env_vars()
    assert custom_env == {
        GPU_LOCK_HELD_PATH_ENV: canonical_lock_path(lock_via_real),
        GENERIC_GPU_LOCK_HELD_ENV: "1",
    }
    assert M4_LOCK_HELD_ENV not in custom_env

    m5_env = LegacyFlockGuard(DEFAULT_M5_LOCK_PATH).child_env_vars()
    assert m5_env == {
        GPU_LOCK_HELD_PATH_ENV: canonical_lock_path(DEFAULT_M5_LOCK_PATH),
        GENERIC_GPU_LOCK_HELD_ENV: "1",
    }
    assert M4_LOCK_HELD_ENV not in m5_env

    # Verify M4_GPU_LOCK_HELD="1" is set ONLY for DEFAULT_M4_LOCK_PATH (pure in-memory, no disk touch!).
    m4_env = LegacyFlockGuard(DEFAULT_M4_LOCK_PATH).child_env_vars()
    assert m4_env == {
        GPU_LOCK_HELD_PATH_ENV: canonical_lock_path(DEFAULT_M4_LOCK_PATH),
        GENERIC_GPU_LOCK_HELD_ENV: "1",
        M4_LOCK_HELD_ENV: "1",
    }

    # Acquire and release lifecycle + idempotence.
    guard.acquire_nonblocking(retry_sec=0.05)
    assert guard.held is True
    assert is_lock_busy(lock_via_real) is True
    guard.release()
    guard.release()  # idempotent
    assert guard.held is False
    assert is_lock_busy(lock_via_real) is False

    # External process holding raw fcntl.flock causes immediate LegacyLockBusyError!
    ready_file = tmp_path / "holder_ready"
    holder_script = (
        "import fcntl, os, pathlib, sys, time; "
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "pathlib.Path(sys.argv[2]).write_text('1'); "
        "time.sleep(10)"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(lock_via_real), str(ready_file)],
        start_new_session=True,
    )
    try:
        _wait_for_file_int(ready_file, timeout_sec=5.0)
        assert is_lock_busy(lock_via_link) is True

        t0 = time.monotonic()
        with pytest.raises(LegacyLockBusyError):
            LegacyFlockGuard(lock_via_link).acquire_nonblocking(retry_sec=0.06, poll_sec=0.01)
        assert (time.monotonic() - t0) < 1.0

        # Executor must also fail fast with LegacyLockBusyError without spawning the job.
        executor = JobExecutor()
        spec = ExecutionSpec(
            job_id="blocked-by-flock",
            cmd=[sys.executable, "-c", "print('should not run')"],
            legacy_lock_path=str(lock_via_link),
            legacy_lock_retry_sec=0.05,
            log_path=str(tmp_path / "blocked.log"),
        )
        with pytest.raises(LegacyLockBusyError):
            executor.launch(spec)
    finally:
        os.killpg(holder.pid, signal.SIGKILL)
        holder.wait(timeout=5.0)

    assert is_lock_busy(lock_via_real) is False


def test_executor_injects_lock_env_and_clears_stale_m4_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(M4_LOCK_HELD_ENV, "1")
    lock_file = tmp_path / "custom_m5_like.lock"
    out_json = tmp_path / "env_dump.json"
    code = (
        "import json, os, pathlib, sys; "
        "keys = ['FAST_SILICON_GPU_LOCK_HELD_PATH', 'FAST_SILICON_GPU_LOCK_HELD', 'M4_GPU_LOCK_HELD', "
        "'OMP_NUM_THREADS', 'TOKENIZERS_PARALLELISM', 'FAST_WORKER_DVFS_PREWARM']; "
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({k: os.environ.get(k) for k in keys}))"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="env-check",
            cmd=[sys.executable, "-c", code, str(out_json)],
            placement=PlacementRequest(cpu_cores=1, dvfs_prewarm_hint=True),
            legacy_lock_path=str(lock_file),
            log_path=str(tmp_path / "env.log"),
        )
    )
    assert receipt.state == "succeeded"
    assert receipt.legacy_lock_path == canonical_lock_path(lock_file)
    dumped = json.loads(out_json.read_text(encoding="utf-8"))
    assert dumped[GPU_LOCK_HELD_PATH_ENV] == canonical_lock_path(lock_file)
    assert dumped[GENERIC_GPU_LOCK_HELD_ENV] == "1"
    assert dumped[M4_LOCK_HELD_ENV] is None
    assert dumped["OMP_NUM_THREADS"] == "1"
    assert dumped["TOKENIZERS_PARALLELISM"] == "false"
    assert dumped["FAST_WORKER_DVFS_PREWARM"] == "1"
    assert is_lock_busy(lock_file) is False


# ---------------------------------------------------------------------------
# 5. Grandchild kill & strict teardown-before-lock-release invariant
# ---------------------------------------------------------------------------


def test_grandchild_kill_and_lock_released_only_after_grandchild_dies(tmp_path: Path) -> None:
    # Part A: Standard shell spawning sleep 60 grandchild.
    pid_file = tmp_path / "gc_sleep.pid"
    lock_file = tmp_path / "gc_sleep.lock"
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="gc-sleep-kill",
            cmd=["sh", "-c", f"sleep 60 & echo $! > {pid_file}; wait"],
            legacy_lock_path=str(lock_file),
            log_path=str(tmp_path / "gc_sleep.log"),
            kill_grace_sec=2.0,
        )
    )
    gc_pid = _wait_for_file_int(pid_file, timeout_sec=5.0)
    assert _pid_alive(gc_pid)
    assert is_lock_busy(lock_file) is True

    handle.cancel(reason="user_cancel")
    receipt = handle.wait(timeout=10.0)
    assert receipt.state == "cancelled"
    assert receipt.failure_reason == "user_cancel"
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(handle.pid, 0)
    assert is_lock_busy(lock_file) is False

    # Part B: Stubborn grandchild ignoring SIGTERM (killed by SIGKILL after kill_grace_sec).
    # Prove lock stays HELD for the entire lifetime of the grandchild even after parent shell dies!
    stubborn_pid_file = tmp_path / "stubborn_gc.pid"
    stubborn_lock = tmp_path / "stubborn_gc.lock"
    gc_code = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    shell_cmd = f"'{sys.executable}' -c {gc_code!r} '{stubborn_pid_file}' & wait"
    handle2 = executor.launch(
        ExecutionSpec(
            job_id="gc-stubborn-lock-order",
            cmd=["sh", "-c", shell_cmd],
            legacy_lock_path=str(stubborn_lock),
            log_path=str(tmp_path / "stubborn.log"),
            kill_grace_sec=0.35,
        )
    )
    stubborn_pid = _wait_for_file_int(stubborn_pid_file, timeout_sec=5.0)
    assert _pid_alive(stubborn_pid)

    violations: list[tuple[bool, bool]] = []
    seen_alive_after_cancel = 0
    stop_obs = threading.Event()

    def _observer() -> None:
        nonlocal seen_alive_after_cancel
        while not stop_obs.is_set():
            # Check lock BEFORE checking pid alive? No: if we check lock_busy FIRST and it is
            # False, then check alive: if alive is STILL True, lock was released before death!
            busy = is_lock_busy(stubborn_lock)
            alive = _pid_alive(stubborn_pid)
            if alive:
                seen_alive_after_cancel += 1
                if not busy:
                    violations.append((alive, busy))
            time.sleep(0.01)

    obs_thread = threading.Thread(target=_observer, daemon=True)
    obs_thread.start()
    try:
        handle2.cancel()
        receipt2 = handle2.wait(timeout=10.0)
    finally:
        stop_obs.set()
        obs_thread.join(timeout=2.0)

    assert receipt2.state == "cancelled"
    assert seen_alive_after_cancel >= 1, "Expected stubborn grandchild to survive SIGTERM during grace"
    assert violations == [], f"Legacy lock was released while grandchild was still alive: {violations}"
    with pytest.raises(ProcessLookupError):
        os.kill(stubborn_pid, 0)
    assert is_lock_busy(stubborn_lock) is False


# ---------------------------------------------------------------------------
# 6. SIGSTOP + cancel via SIGCONT+SIGTERM (must not stall for kill_grace_sec)
# ---------------------------------------------------------------------------


def test_sigstop_pause_then_cancel_terminates_immediately(tmp_path: Path) -> None:
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="pause-then-cancel",
            cmd=["sh", "-c", "sleep 60"],
            log_path=str(tmp_path / "pause_cancel.log"),
            kill_grace_sec=15.0,
            pausable=True,
        )
    )
    time.sleep(0.15)
    assert handle.pause() is True
    assert handle.is_paused is True
    time.sleep(0.1)

    t0 = time.monotonic()
    handle.cancel()
    receipt = handle.wait(timeout=5.0)
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0, f"Cancelled SIGSTOP job waited too long ({elapsed:.2f}s >= 2.0s)"
    assert receipt.state == "cancelled"
    assert receipt.paused_count == 1
    assert list_pgid_pids(handle.pgid) == []


def test_sigstop_pause_resume_and_succeed(tmp_path: Path) -> None:
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="pause-resume-succeed",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.25); print('resumed-ok')"],
            log_path=str(tmp_path / "pause_resume.log"),
            pausable=True,
        )
    )
    time.sleep(0.08)
    assert handle.pause() is True
    assert handle.is_paused is True
    # Stay paused across several monitor ticks: must NOT falsely exit!
    time.sleep(0.25)
    assert handle.is_running is True
    assert handle.resume() is True
    assert handle.is_paused is False

    receipt = handle.wait(timeout=5.0)
    assert receipt.state == "succeeded"
    assert receipt.exit_code == 0
    assert receipt.paused_count == 1
    assert "resumed-ok" in (tmp_path / "pause_resume.log").read_text(encoding="utf-8")


def test_pause_and_demote_rejected_when_disabled(tmp_path: Path) -> None:
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="non-pausable-non-demotable",
            cmd=["sh", "-c", "sleep 10"],
            log_path=str(tmp_path / "non_pausable.log"),
            pausable=False,
            demotable=False,
        )
    )
    try:
        with pytest.raises(RuntimeError, match="not pausable"):
            handle.pause()
        with pytest.raises(RuntimeError, match="not demotable"):
            handle.demote()
    finally:
        handle.cancel()
        handle.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# 7. Live Darwin PGID-wide taskpolicy -b/-B -p demotion & promotion
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live taskpolicy PGID PRI test")
def test_darwin_live_pgid_demote_and_promote_parent_and_child(tmp_path: Path) -> None:
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="darwin-pgid-demote",
            cmd=["sh", "-c", "sleep 15 & wait"],
            log_path=str(tmp_path / "demote.log"),
            demotable=True,
        )
    )
    try:
        # Wait until both parent shell and child sleep are visible in the PGID.
        deadline = time.monotonic() + 5.0
        pids: list[int] = []
        while time.monotonic() < deadline:
            pids = list_pgid_pids(handle.pgid)
            if len(pids) >= 2:
                break
            time.sleep(0.02)
        assert len(pids) >= 2, f"Expected >= 2 PIDs in PGID {handle.pgid}, got {pids}"
        assert handle.pid in pids

        initial_pris = {pid: _read_darwin_pri(pid) for pid in pids}
        assert all(pri >= 20 for pri in initial_pris.values()), f"Unexpected initial PRIs: {initial_pris}"

        demoted = handle.demote()
        assert set(pids).issubset(set(demoted))
        assert handle.is_demoted is True
        demoted_pris = {pid: _read_darwin_pri(pid) for pid in pids}
        assert all(pri < 10 for pri in demoted_pris.values()), (
            f"Expected ALL PGID PIDs (parent & child) PRI < 10 after demote, got {demoted_pris}"
        )

        promoted = handle.promote()
        assert set(pids).issubset(set(promoted))
        assert handle.is_demoted is False
        promoted_pris = {pid: _read_darwin_pri(pid) for pid in pids}
        assert all(pri >= 20 for pri in promoted_pris.values()), (
            f"Expected ALL PGID PIDs (parent & child) PRI >= 20 after promote, got {promoted_pris}"
        )
    finally:
        handle.cancel()
        receipt = handle.wait(timeout=5.0)

    assert receipt.state == "cancelled"
    assert receipt.demoted_count == 1
    assert list_pgid_pids(handle.pgid) == []


# ---------------------------------------------------------------------------
# 8. PGID phys_footprint memory watchdog (catching grandchild allocation)
# ---------------------------------------------------------------------------


def test_pgid_memory_watchdog_kills_grandchild_over_limit(tmp_path: Path) -> None:
    # Touch all pages of a 40 MiB allocation inside a GRANDCHILD python spawned by sh.
    # On macOS, taskpolicy -m only caps sh (~2 MiB) and completely misses the grandchild;
    # our PGID phys_footprint watchdog MUST detect and kill the entire PGID!
    alloc_code = (
        "import time; "
        "buf = bytearray(b'\\x5a') * (40 * 1024 * 1024); "
        "time.sleep(20); "
        "print(len(buf))"
    )
    shell_cmd = f"'{sys.executable}' -c {alloc_code!r}"
    t0 = time.monotonic()
    receipt = execute_job(
        ExecutionSpec(
            job_id="pgid-mem-watchdog",
            cmd=["sh", "-c", shell_cmd],
            mem_limit_gb=0.015,  # 15.36 MiB
            watchdog_interval_sec=0.1,
            kill_grace_sec=1.0,
            log_path=str(tmp_path / "mem_watchdog.log"),
        )
    )
    elapsed = time.monotonic() - t0
    assert receipt.state == "mem_limit_exceeded"
    assert receipt.failure_reason == "mem_limit_exceeded"
    assert receipt.peak_pgrp_footprint_mib > 15.0
    assert elapsed < 10.0


def test_direct_child_mem_limit_classified_as_mem_limit_exceeded(tmp_path: Path) -> None:
    # Even when Darwin `taskpolicy -m <MiB> -P kill` kills a direct child well before the
    # periodic watchdog tick fires (watchdog_interval_sec=5.0, alloc starts after the initial
    # 50ms sample), pre-reap WNOWAIT zombie lifetime max footprint classifies it cleanly.
    alloc_code = (
        "import time; "
        "time.sleep(0.08); "
        "buf = bytearray(b'\\x5a') * (40 * 1024 * 1024); "
        "time.sleep(10); "
        "print(len(buf))"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="direct-mem-limit",
            cmd=[sys.executable, "-c", alloc_code],
            mem_limit_gb=0.015,
            watchdog_interval_sec=5.0,
            kill_grace_sec=1.0,
            log_path=str(tmp_path / "direct_mem.log"),
        )
    )
    assert receipt.state == "mem_limit_exceeded"
    assert receipt.failure_reason == "mem_limit_exceeded"
    assert receipt.peak_pgrp_footprint_mib >= 14.5


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only ctypes waitid WNOWAIT fallback test")
def test_darwin_ctypes_waitid_fallback_peeks_without_reaping_and_ignores_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify exact Darwin <sys/signal.h> siginfo_t ABI layout.
    assert ctypes.sizeof(_DarwinSigInfo) == 104
    assert _DarwinSigInfo.si_code.offset == 8
    assert _DarwinSigInfo.si_pid.offset == 12
    assert _DarwinSigInfo.si_status.offset == 20

    # Force Darwin ctypes waitid path by removing os.waitid (mirrors Python 3.12 on macOS).
    monkeypatch.delattr(os, "waitid", raising=False)
    assert not hasattr(os, "waitid")

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert _peek_child_exited(proc) is False
        assert proc.returncode is None

        # SIGSTOP causes XNU waitid(WEXITED|WNOHANG|WNOWAIT) to emit CLD_STOPPED=5; must return False.
        os.killpg(proc.pid, signal.SIGSTOP)
        time.sleep(0.05)
        assert _peek_child_exited(proc) is False
        assert proc.returncode is None

        # SIGCONT + SIGKILL -> _peek_child_exited returns True WITHOUT reaping zombie.
        os.killpg(proc.pid, signal.SIGCONT)
        os.killpg(proc.pid, signal.SIGKILL)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not _peek_child_exited(proc):
            time.sleep(0.01)
        assert _peek_child_exited(proc) is True
        assert proc.returncode is None
        # Second peek still sees the unreaped zombie, and pre-reap rusage still works!
        assert _peek_child_exited(proc) is True
        z_max = read_pid_lifetime_max_footprint_mib(proc.pid)
        assert z_max is not None and z_max > 0.0
        assert proc.poll() == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGCONT)
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)

    # End-to-end verification with os.waitid absent + watchdog_interval_sec=5.0.
    alloc_code = (
        "import time; "
        "time.sleep(0.08); "
        "buf = bytearray(b'\\x5a') * (40 * 1024 * 1024); "
        "time.sleep(10); "
        "print(len(buf))"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="direct-mem-limit-ctypes-waitid",
            cmd=[sys.executable, "-c", alloc_code],
            mem_limit_gb=0.015,
            watchdog_interval_sec=5.0,
            kill_grace_sec=1.0,
            log_path=str(tmp_path / "direct_mem_ctypes.log"),
        )
    )
    assert receipt.state == "mem_limit_exceeded"
    assert receipt.failure_reason == "mem_limit_exceeded"
    assert receipt.peak_pgrp_footprint_mib >= 14.5


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only caffeinate prevent_sleep test")
def test_darwin_prevent_sleep_caffeinate_lifecycle(tmp_path: Path) -> None:
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="caffeinate-smoke",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.15); print('awake')"],
            placement=PlacementRequest(core_tier="perf", prevent_sleep=True),
            log_path=str(tmp_path / "caffeinate.log"),
        )
    )
    caff_proc = handle._caffeinate_proc
    receipt = handle.wait(timeout=5.0)
    assert receipt.state == "succeeded"
    assert handle.plan.prevent_sleep is True
    assert caff_proc is not None
    assert caff_proc.poll() is not None
    assert "awake" in (tmp_path / "caffeinate.log").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live taskpolicy + preexec nice test")
def test_darwin_m5_pro_fallback_executes_with_utility_and_nice_10(tmp_path: Path) -> None:
    m5_pro_caps = HostPlacementCaps(
        system="Darwin",
        cpu_cores=18,
        perf_cores=18,
        eff_cores=0,
        has_taskpolicy=True,
        has_caffeinate=True,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    executor = JobExecutor(placement_backend=DarwinTaskpolicyPlacement(m5_pro_caps))
    log_path = tmp_path / "m5_fallback.log"
    receipt = executor.run(
        ExecutionSpec(
            job_id="m5-pro-eff-fallback-live",
            cmd=[sys.executable, "-c", "import os; print(f'NICE={os.nice(0)}')"],
            placement=PlacementRequest(core_tier="eff", cpu_cores=2),
            log_path=str(log_path),
        )
    )
    assert receipt.state == "succeeded"
    assert receipt.placement_tier == "utility"
    assert any("eff_cores=0" in w for w in receipt.placement_warnings)
    assert "NICE=10" in log_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 9. Timeout, exit codes, log cap truncation, and host caps detection
# ---------------------------------------------------------------------------


def test_timeout_exit_codes_and_log_cap_truncation(tmp_path: Path) -> None:
    # Wall-clock timeout.
    t0 = time.monotonic()
    r_timeout = execute_job(
        ExecutionSpec(
            job_id="timeout-job",
            cmd=["sh", "-c", "sleep 20"],
            timeout_sec=0.3,
            kill_grace_sec=1.0,
            log_path=str(tmp_path / "timeout.log"),
        )
    )
    assert r_timeout.state == "timed_out"
    assert r_timeout.failure_reason == "timed_out"
    assert (time.monotonic() - t0) < 5.0

    # Non-zero exit code.
    r_fail = execute_job(
        ExecutionSpec(
            job_id="fail-job",
            cmd=[sys.executable, "-c", "import sys; print('err line', file=sys.stderr); sys.exit(7)"],
            log_path=str(tmp_path / "fail.log"),
        )
    )
    assert r_fail.state == "failed"
    assert r_fail.exit_code == 7
    assert r_fail.failure_reason == "exit_code_7"
    assert "err line" in (tmp_path / "fail.log").read_text(encoding="utf-8")
    assert r_fail.log_truncated is False

    # Log cap truncation (200 KiB output capped at 2048 bytes without blocking child!).
    log_path = tmp_path / "capped.log"
    r_cap = execute_job(
        ExecutionSpec(
            job_id="log-cap-job",
            cmd=[sys.executable, "-c", "import sys; sys.stdout.write('A' * 200000); sys.stdout.flush()"],
            log_path=str(log_path),
            max_log_bytes=2048,
        )
    )
    assert r_cap.state == "succeeded"
    assert r_cap.exit_code == 0
    assert r_cap.log_truncated is True
    raw = log_path.read_bytes()
    assert r_cap.log_bytes_written == len(raw)
    assert len(raw) < 2300
    assert b"log truncated" in raw

    # Host caps smoke check + read_pgid_footprint_mib self-check.
    caps = detect_host_placement_caps()
    assert caps.cpu_cores >= 1
    assert caps.perf_cores >= 1
    if sys.platform == "darwin":
        assert caps.system == "Darwin"
        assert read_pgid_footprint_mib(os.getpgid(0)) > 0.0


# ---------------------------------------------------------------------------
# 10. Failure cleanup invariants & P1/P2 hardening regressions
# ---------------------------------------------------------------------------


def test_launch_failures_release_cores_locks_and_kill_spawned_children(tmp_path: Path) -> None:
    linux_caps = HostPlacementCaps(
        system="Linux",
        cpu_cores=4,
        perf_cores=4,
        eff_cores=0,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    backend = LinuxAffinityPlacement(linux_caps, available_cores=[0, 1, 2, 3])
    executor = JobExecutor(placement_backend=backend)
    lock_file = tmp_path / "launch_fail.lock"

    # (a) Spawn failure (missing executable): releases CoreSetAllocator & LegacyFlockGuard.
    with pytest.raises(FileNotFoundError):
        executor.launch(
            ExecutionSpec(
                job_id="spawn-missing-bin",
                cmd=["/nonexistent_fast_worker_binary_1c"],
                placement=PlacementRequest(cpu_cores=2),
                legacy_lock_path=str(lock_file),
                log_path=str(tmp_path / "spawn_fail.log"),
            )
        )
    assert all(v == 0 for v in backend.allocator.in_use_counts().values())
    assert is_lock_busy(lock_file) is False

    # (b) Pre-spawn log_path failure (path is a directory): never calls Popen, releases cores & lock.
    bad_log_dir = tmp_path / "existing_dir"
    bad_log_dir.mkdir()
    with mock.patch("fast_worker.executor.subprocess.Popen") as popen_mock:
        with pytest.raises(IsADirectoryError):
            executor.launch(
                ExecutionSpec(
                    job_id="bad-log-dir",
                    cmd=["sh", "-c", "sleep 60"],
                    placement=PlacementRequest(cpu_cores=2),
                    legacy_lock_path=str(lock_file),
                    log_path=str(bad_log_dir),
                )
            )
        popen_mock.assert_not_called()
    assert all(v == 0 for v in backend.allocator.in_use_counts().values())
    assert is_lock_busy(lock_file) is False

    # (c) Post-spawn failure in CappedLogWriter.start: kills & reaps leader + grandchild BEFORE releasing lock/cores.
    gc_pid_file = tmp_path / "post_spawn_gc.pid"
    spawned_leaders: list[int] = []
    real_popen = subprocess.Popen

    def _tracking_popen(*args, **kwargs):
        p = real_popen(*args, **kwargs)
        spawned_leaders.append(p.pid)
        return p

    def _failing_log_start(self, pipe):
        _wait_for_file_int(gc_pid_file, timeout_sec=5.0)
        raise RuntimeError("injected post-spawn log_writer.start failure")

    with (
        mock.patch("fast_worker.executor.subprocess.Popen", side_effect=_tracking_popen),
        mock.patch.object(CappedLogWriter, "start", _failing_log_start),
    ):
        with pytest.raises(RuntimeError, match="injected post-spawn"):
            executor.launch(
                ExecutionSpec(
                    job_id="post-spawn-log-fail",
                    cmd=["sh", "-c", f"sleep 60 & echo $! > {gc_pid_file}; wait"],
                    placement=PlacementRequest(cpu_cores=2),
                    legacy_lock_path=str(lock_file),
                    log_path=str(tmp_path / "post_spawn_fail.log"),
                )
            )
    assert len(spawned_leaders) == 1
    leader_pid = spawned_leaders[0]
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
    assert not _pid_alive(leader_pid)
    assert not _pid_alive(gc_pid)
    assert list_pgid_pids(leader_pid) == []
    assert all(v == 0 for v in backend.allocator.in_use_counts().values())
    assert is_lock_busy(lock_file) is False

    # (d) Post-log-start failure in RunningProcessHandle.__init__: kills & reaps child, joins log, releases cores & lock.
    spawned_leaders.clear()
    with (
        mock.patch("fast_worker.executor.subprocess.Popen", side_effect=_tracking_popen),
        mock.patch.object(
            RunningProcessHandle,
            "__init__",
            side_effect=RuntimeError("injected handle init failure"),
        ),
    ):
        with pytest.raises(RuntimeError, match="injected handle init"):
            executor.launch(
                ExecutionSpec(
                    job_id="post-log-handle-fail",
                    cmd=["sh", "-c", "sleep 60"],
                    placement=PlacementRequest(cpu_cores=2),
                    legacy_lock_path=str(lock_file),
                    log_path=str(tmp_path / "post_handle_fail.log"),
                )
            )
    assert len(spawned_leaders) == 1
    assert not _pid_alive(spawned_leaders[0])
    assert list_pgid_pids(spawned_leaders[0]) == []
    assert all(v == 0 for v in backend.allocator.in_use_counts().values())
    assert is_lock_busy(lock_file) is False


def test_p1_p2_hardening_regressions(tmp_path: Path) -> None:
    # P1-3: pause_process_group / resume_process_group return False on PermissionError.
    with mock.patch("fast_worker.placement.os.killpg", side_effect=PermissionError("EPERM")):
        assert pause_process_group(12345) is False
        assert resume_process_group(12345) is False

    # P1-4 & P1-2 finally guard: _terminating is True on normal exit; monitor exception kills PGID in finally.
    executor = JobExecutor()
    normal_handle = executor.launch(
        ExecutionSpec(
            job_id="normal-exit-terminating-flag",
            cmd=[sys.executable, "-c", "print('done')"],
            pausable=True,
            log_path=str(tmp_path / "normal_flag.log"),
        )
    )
    normal_receipt = normal_handle.wait(timeout=5.0)
    assert normal_receipt.state == "succeeded"
    assert normal_handle._terminating is True
    assert normal_handle.pause() is False
    assert normal_handle.resume() is False
    assert normal_handle.demote() == []
    assert normal_handle.promote() == []

    # Monitor-loop exception triggers finally guard and kills live child before releasing lock.
    err_lock = tmp_path / "monitor_err.lock"
    with mock.patch(
        "fast_worker.executor.read_pgid_footprint_mib",
        side_effect=RuntimeError("injected watchdog crash"),
    ):
        err_handle = executor.launch(
            ExecutionSpec(
                job_id="monitor-crash-finally-kill",
                cmd=["sh", "-c", "sleep 60"],
                legacy_lock_path=str(err_lock),
                watchdog_interval_sec=0.05,
                log_path=str(tmp_path / "monitor_crash.log"),
            )
        )
        err_receipt = err_handle.wait(timeout=5.0)
    assert err_receipt.state == "failed"
    assert err_receipt.failure_reason is not None
    assert "injected watchdog crash" in err_receipt.failure_reason
    assert not _pid_alive(err_handle.pid)
    assert list_pgid_pids(err_handle.pgid) == []
    assert is_lock_busy(err_lock) is False

    # P2-5: LinuxAffinityPlacement / create_placement_backend honor os.sched_getaffinity when caps is None.
    fake_linux_caps = HostPlacementCaps(
        system="Linux",
        cpu_cores=16,
        perf_cores=16,
        eff_cores=0,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=True,
        has_ionice=False,
        has_systemd_run=False,
    )
    with (
        mock.patch("fast_worker.placement.detect_host_placement_caps", return_value=fake_linux_caps),
        mock.patch.object(os, "sched_getaffinity", return_value={2, 3}, create=True),
    ):
        cpuset_direct = LinuxAffinityPlacement()
        assert cpuset_direct.allocator.available_cores == [2, 3]
        cpuset_factory = create_placement_backend()
        assert isinstance(cpuset_factory, LinuxAffinityPlacement)
        assert cpuset_factory.allocator.available_cores == [2, 3]
        explicit_caps_backend = LinuxAffinityPlacement(fake_linux_caps)
        assert explicit_caps_backend.allocator.available_cores == list(range(16))

    # P2-6: spec.mem_limit_gb overrides a different non-None spec.placement.mem_limit_gb.
    m4_caps_with_tp = HostPlacementCaps(
        system="Darwin",
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_taskpolicy=True,
        has_caffeinate=True,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    m4_caps_launch = (
        m4_caps_with_tp
        if sys.platform == "darwin"
        else HostPlacementCaps(
            system="Darwin",
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            has_taskpolicy=False,
            has_caffeinate=False,
            has_taskset=False,
            has_ionice=False,
            has_systemd_run=False,
        )
    )
    darwin_backend = DarwinTaskpolicyPlacement(m4_caps_launch)
    recorded_reqs: list[PlacementRequest] = []
    real_plan = darwin_backend.plan

    def _spy_plan(req: PlacementRequest) -> PlacementPlan:
        recorded_reqs.append(req)
        return real_plan(req)

    with mock.patch.object(darwin_backend, "plan", side_effect=_spy_plan):
        override_exec = JobExecutor(placement_backend=darwin_backend)
        override_handle = override_exec.launch(
            ExecutionSpec(
                job_id="mem-override-consistency",
                cmd=[sys.executable, "-c", "print('ok')"],
                placement=PlacementRequest(core_tier="perf", mem_limit_gb=8.0),
                mem_limit_gb=2.0,
                log_path=str(tmp_path / "mem_override.log"),
            )
        )
        override_handle.wait(timeout=5.0)
    assert len(recorded_reqs) == 1
    assert recorded_reqs[0].mem_limit_gb == 2.0
    if sys.platform == "darwin":
        assert override_handle.plan.argv_prefix == ["taskpolicy", "-m", "2048", "-P", "kill", "--"]
    else:
        assert DarwinTaskpolicyPlacement(m4_caps_with_tp).plan(recorded_reqs[0]).argv_prefix == [
            "taskpolicy",
            "-m",
            "2048",
            "-P",
            "kill",
            "--",
        ]

    # P2-7: is_lock_busy never double-closes fd when reopen fails after EBADF/EINVAL.
    busy_file = tmp_path / "double_close.lock"
    busy_file.write_bytes(b"")
    real_open = os.open
    real_close = os.close
    open_calls = 0
    closed_fds: list[int] = []

    def _mock_open(path, flags, *args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        if open_calls == 2:
            raise OSError(errno.EACCES, "denied on reopen")
        return real_open(path, flags, *args, **kwargs)

    def _spy_close(fd_num):
        closed_fds.append(fd_num)
        return real_close(fd_num)

    with (
        mock.patch("fast_worker.legacy_lock.os.open", side_effect=_mock_open),
        mock.patch("fast_worker.legacy_lock.os.close", side_effect=_spy_close),
        mock.patch("fast_worker.legacy_lock.fcntl.flock", side_effect=OSError(errno.EBADF, "bad fd")),
    ):
        with pytest.raises(PermissionError):
            is_lock_busy(busy_file)
    assert len(closed_fds) == 1, f"Expected os.close once, got {closed_fds}"

    # P2-8: slow demote() must not block cancel().
    entered_demote = threading.Event()
    release_demote = threading.Event()
    slow_backend = create_placement_backend()

    def _slow_demote(pgid: int) -> list[int]:
        entered_demote.set()
        release_demote.wait(timeout=5.0)
        return [pgid]

    with mock.patch.object(slow_backend, "demote_pgid", side_effect=_slow_demote):
        slow_exec = JobExecutor(placement_backend=slow_backend)
        slow_handle = slow_exec.launch(
            ExecutionSpec(
                job_id="demote-does-not-block-cancel",
                cmd=["sh", "-c", "sleep 60"],
                demotable=True,
                log_path=str(tmp_path / "slow_demote.log"),
            )
        )
        demote_thread = threading.Thread(target=slow_handle.demote, daemon=True)
        demote_thread.start()
        assert entered_demote.wait(timeout=5.0)

        t0 = time.monotonic()
        slow_handle.cancel(reason="urgent_cancel")
        cancel_elapsed = time.monotonic() - t0
        assert cancel_elapsed < 0.25, f"cancel() blocked on slow demote() ({cancel_elapsed:.3f}s)"

        receipt = slow_handle.wait(timeout=5.0)
        assert receipt.state == "cancelled"
        assert receipt.failure_reason == "urgent_cancel"

        release_demote.set()
        demote_thread.join(timeout=5.0)
        assert slow_handle.is_demoted is False


# ---------------------------------------------------------------------------
# 11. Child env hooks (fs-l2nv): TMPDIR, NO_PROXY, SAFE_WIRED_LIMIT_BYTES
# ---------------------------------------------------------------------------


def test_child_env_hooks_tmpdir_no_proxy_and_safe_wired_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SAFE_WIRED_LIMIT_BYTES_ENV == "FAST_WORKER_SAFE_WIRED_LIMIT_BYTES"

    # compute_safe_wired_limit_bytes uses piecewise 0.72..0.75 curve (Row 93) and honors stricter caps.
    expected_24g_72 = int(24.0 * 0.72 * (1 << 30))
    expected_36g_735 = int(36.0 * 0.735 * (1 << 30))
    expected_48g_75 = int(48.0 * 0.75 * (1 << 30))
    expected_48g_70 = int(48.0 * 0.70 * (1 << 30))
    expected_24g_65 = int(24.0 * 0.65 * (1 << 30))
    assert compute_safe_wired_limit_bytes(16.0) == int(16.0 * 0.72 * (1 << 30))
    assert compute_safe_wired_limit_bytes(24.0) == expected_24g_72
    assert compute_safe_wired_limit_bytes(24.0, max_uma_fraction=0.95) == expected_24g_72
    assert compute_safe_wired_limit_bytes(24.0, max_uma_fraction=0.65) == expected_24g_65
    assert compute_safe_wired_limit_bytes(36.0) == expected_36g_735
    assert compute_safe_wired_limit_bytes(48.0) == expected_48g_75
    assert compute_safe_wired_limit_bytes(48.0, max_uma_fraction=0.95) == expected_48g_75
    assert compute_safe_wired_limit_bytes(48.0, max_uma_fraction=0.70) == expected_48g_70
    assert compute_safe_wired_limit_bytes(64.0) == int(64.0 * 0.75 * (1 << 30))
    assert compute_safe_wired_limit_bytes(None) is None
    assert compute_safe_wired_limit_bytes(0.0) is None
    assert compute_safe_wired_limit_bytes(float("nan")) is None

    # Darwin TMPDIR normalization: unset, empty, /tmp, /tmp/ -> /private/tmp; custom preserved.
    for raw_tmp in (None, "", "   ", "/tmp", "/tmp/"):
        base = {} if raw_tmp is None else {"TMPDIR": raw_tmp}
        env = build_child_env(
            PlacementRequest(cpu_cores=1, dvfs_prewarm_hint=True),
            base_env=base,
            system="Darwin",
            host_ram_gb=48.0,
        )
        assert env["TMPDIR"] == "/private/tmp"
        assert env[DVFS_PREWARM_ENV] == "1"
        assert env[SAFE_WIRED_LIMIT_BYTES_ENV] == str(expected_48g_75)
        assert env["NO_PROXY"] == "127.0.0.1,localhost"

    custom_env = build_child_env(
        PlacementRequest(cpu_cores=2),
        base_env={
            "TMPDIR": "/custom/work/tmp",
            "HTTP_PROXY": "http://proxy.example:8080",
            "NO_PROXY": "corp.internal, 127.0.0.1, corp.internal",
            SAFE_WIRED_LIMIT_BYTES_ENV: "987654321",
        },
        system="Darwin",
        host_ram_gb=48.0,
    )
    assert custom_env["TMPDIR"] == "/custom/work/tmp"
    assert custom_env["HTTP_PROXY"] == "http://proxy.example:8080"
    assert custom_env["NO_PROXY"] == "corp.internal,127.0.0.1,localhost"
    assert custom_env[SAFE_WIRED_LIMIT_BYTES_ENV] == "987654321"

    # Linux never injects macOS /private/tmp, but still populates NO_PROXY and wired limit.
    linux_env = build_child_env(
        PlacementRequest(cpu_cores=2),
        base_env={"NO_PROXY": "LOCALHOST,internal.lan"},
        system="Linux",
        safe_wired_limit_bytes=4 * (1 << 30),
    )
    assert "TMPDIR" not in linux_env
    assert linux_env["NO_PROXY"] == "LOCALHOST,internal.lan,127.0.0.1"
    assert linux_env[SAFE_WIRED_LIMIT_BYTES_ENV] == str(4 * (1 << 30))

    # Placement backend plan propagates HostPlacementCaps.mem_gb into env_overrides.
    m4_caps = HostPlacementCaps(
        system="Darwin",
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_taskpolicy=True,
        has_caffeinate=True,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
        mem_gb=48.0,
    )
    plan = DarwinTaskpolicyPlacement(m4_caps).plan(PlacementRequest(dvfs_prewarm_hint=True))
    assert plan.env_overrides["TMPDIR"] == "/private/tmp"
    assert plan.env_overrides["NO_PROXY"] == "127.0.0.1,localhost"
    assert plan.env_overrides[SAFE_WIRED_LIMIT_BYTES_ENV] == str(expected_48g_75)
    assert plan.env_overrides[DVFS_PREWARM_ENV] == "1"

    # End-to-end live subprocess verification through JobExecutor.
    monkeypatch.setenv("TMPDIR", "/tmp")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("NO_PROXY", "mesh.internal")
    monkeypatch.delenv(SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)

    out_json = tmp_path / "child_hooks_env.json"
    code = (
        "import json, os, pathlib, sys; "
        "keys = ['TMPDIR', 'NO_PROXY', 'HTTP_PROXY', 'FAST_WORKER_SAFE_WIRED_LIMIT_BYTES', 'FAST_WORKER_DVFS_PREWARM']; "
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({k: os.environ.get(k) for k in keys}))"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="child-env-hooks-live",
            cmd=[sys.executable, "-c", code, str(out_json)],
            placement=PlacementRequest(cpu_cores=1, dvfs_prewarm_hint=True),
            log_path=str(tmp_path / "hooks.log"),
        )
    )
    assert receipt.state == "succeeded"
    dumped = json.loads(out_json.read_text(encoding="utf-8"))
    if sys.platform == "darwin":
        assert dumped["TMPDIR"] == "/private/tmp"
    assert dumped["HTTP_PROXY"] == "http://127.0.0.1:9999"
    no_proxy_parts = [p.strip().lower() for p in (dumped["NO_PROXY"] or "").split(",") if p.strip()]
    assert "mesh.internal" in no_proxy_parts
    assert "127.0.0.1" in no_proxy_parts
    assert "localhost" in no_proxy_parts
    assert dumped[DVFS_PREWARM_ENV] == "1"
    wired_raw = dumped[SAFE_WIRED_LIMIT_BYTES_ENV]
    assert wired_raw is not None and wired_raw.isdigit() and int(wired_raw) > 0

    # Custom non-/tmp TMPDIR override in caller env MUST be preserved end-to-end.
    custom_tmp_dir = str(tmp_path / "custom_tmp")
    Path(custom_tmp_dir).mkdir()
    monkeypatch.setenv("TMPDIR", custom_tmp_dir)
    out_json2 = tmp_path / "child_hooks_custom_tmp.json"
    receipt2 = execute_job(
        ExecutionSpec(
            job_id="child-env-custom-tmp",
            cmd=[sys.executable, "-c", code, str(out_json2)],
            log_path=str(tmp_path / "hooks_custom.log"),
        )
    )
    assert receipt2.state == "succeeded"
    dumped2 = json.loads(out_json2.read_text(encoding="utf-8"))
    assert dumped2["TMPDIR"] == custom_tmp_dir


# ---------------------------------------------------------------------------
# 12. Silent-stall detection & live output liveness (fs-tvaw)
# ---------------------------------------------------------------------------


def test_stall_timeout_kills_silent_pgid_and_records_sanitized_last_line(tmp_path: Path) -> None:
    gc_pid_file = tmp_path / "stall_gc.pid"
    script = (
        f"printf '\\033[32mboot\\tready\\033[0m\\n'; "
        f"sleep 30 & echo $! > '{gc_pid_file}'; wait"
    )
    t0 = time.monotonic()
    receipt = execute_job(
        ExecutionSpec(
            job_id="stall-silent-pgid",
            cmd=["sh", "-c", script],
            stall_timeout_sec=0.35,
            kill_grace_sec=0.5,
            log_path=str(tmp_path / "stall.log"),
        )
    )
    elapsed = time.monotonic() - t0
    assert receipt.state == "timed_out"
    assert receipt.failure_reason == "stall_timeout"
    assert elapsed < 5.0
    assert receipt.last_output_at is not None and receipt.last_output_at >= receipt.started_at
    assert receipt.last_log_line == "boot ready"
    if gc_pid_file.exists():
        gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        assert not _pid_alive(gc_pid)


def test_periodic_output_resets_stall_timer_including_after_log_truncation(tmp_path: Path) -> None:
    code = (
        "import sys, time\n"
        "for i in range(6):\n"
        "    print(f'tick {i} ' + ('X' * 30), flush=True)\n"
        "    time.sleep(0.14)\n"
        "print('final tick', flush=True)\n"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="periodic-output-alive",
            cmd=[sys.executable, "-c", code],
            stall_timeout_sec=0.45,
            max_log_bytes=64,
            log_path=str(tmp_path / "periodic.log"),
        )
    )
    assert receipt.state == "succeeded"
    assert receipt.exit_code == 0
    assert receipt.log_truncated is True
    assert receipt.last_log_line == "final tick"
    assert receipt.last_output_at is not None and receipt.last_output_at >= receipt.started_at


def test_sigstop_pause_freezes_stall_timeout_clock(tmp_path: Path) -> None:
    code = (
        "import time\n"
        "print('phase-start', flush=True)\n"
        "time.sleep(0.25)\n"
        "print('phase-complete', flush=True)\n"
    )
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="pause-freezes-stall-clock",
            cmd=[sys.executable, "-c", code],
            stall_timeout_sec=0.5,
            pausable=True,
            log_path=str(tmp_path / "pause_stall.log"),
        )
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and handle.last_log_line != "phase-start":
        time.sleep(0.01)
    assert handle.last_log_line == "phase-start"

    assert handle.pause() is True
    assert handle.is_paused is True
    # Remain paused longer than stall_timeout_sec: stall clock MUST stay frozen!
    time.sleep(0.75)
    assert handle.is_running is True
    assert handle.is_paused is True

    assert handle.resume() is True
    receipt = handle.wait(timeout=5.0)
    assert receipt.state == "succeeded"
    assert receipt.exit_code == 0
    assert receipt.paused_count == 1
    assert receipt.last_log_line == "phase-complete"


def test_output_liveness_callback_sanitizes_throttles_and_survives_exceptions(tmp_path: Path) -> None:
    events: list[tuple[float, str]] = []

    def _on_liveness(ts: float, line: str) -> None:
        events.append((ts, line))

    burst_code = (
        "import sys, time\n"
        "for i in range(40):\n"
        "    print(f'\\x1b[36mline-{i}\\x1b[0m', flush=True)\n"
        "time.sleep(0.55)\n"
        "print('after-throttle', flush=True)\n"
    )
    spec = ExecutionSpec(
        job_id="liveness-throttle",
        cmd=[sys.executable, "-c", burst_code],
        log_path=str(tmp_path / "liveness.log"),
        on_output_liveness=_on_liveness,
    )
    receipt = execute_job(spec)
    assert receipt.state == "succeeded"
    assert receipt.last_log_line == "after-throttle"
    assert len(events) >= 2
    assert len(events) < 20  # throttled well below 41 raw lines
    assert all("\x1b" not in line for _, line in events)
    assert events[-1][1] == "after-throttle"

    # Raising callback passed via execute_job(..., on_output_liveness=...) must not break log pump.
    cb_calls = 0

    def _exploding_cb(_ts: float, _line: str) -> None:
        nonlocal cb_calls
        cb_calls += 1
        raise RuntimeError("injected callback error")

    log_path2 = tmp_path / "exploding_cb.log"
    receipt2 = execute_job(
        ExecutionSpec(
            job_id="liveness-exploding-cb",
            cmd=[sys.executable, "-c", "print('hello-1'); print('hello-2')"],
            log_path=str(log_path2),
        ),
        on_output_liveness=_exploding_cb,
    )
    assert receipt2.state == "succeeded"
    assert cb_calls >= 1
    assert receipt2.last_log_line == "hello-2"
    text = log_path2.read_text(encoding="utf-8")
    assert "hello-1" in text and "hello-2" in text


# ---------------------------------------------------------------------------
# 13. External flock holder inspection (fs-tvaw)
# ---------------------------------------------------------------------------


def test_parse_lsof_flock_output_deterministic() -> None:
    assert _parse_lsof_flock_output("", self_pid=100) is None
    assert _parse_lsof_flock_output("p100\ncpython3\nf3\n", self_pid=100) is None

    single = "p12345\ncpython3\nf4\n"
    assert _parse_lsof_flock_output(single, self_pid=100) == "pid=12345 cmd=python3"

    multi = (
        "p100\ncfast-worker\nf3\n"
        "p200\nc/opt/tools/bin/python3.12\nf5\n"
        "p200\nc/opt/tools/bin/python3.12\nf6\n"
        "p201\ncGoogle\\x20Chrome\nf7\n"
        "p202\nc\x1b[31mbench\x1b[0m\nf8\n"
    )
    parsed = _parse_lsof_flock_output(multi, self_pid=100)
    assert parsed == "pid=200 cmd=python3.12 (+2)"
    assert "/" not in parsed
    assert len(parsed) <= 120

    missing_cmd = "p555\nf3\n"
    assert _parse_lsof_flock_output(missing_cmd, self_pid=100) == "pid=555 cmd=unknown"


def test_inspect_external_flock_holder_live_and_fail_soft(tmp_path: Path) -> None:
    # Missing file and invalid timeouts fail soft with None.
    missing = tmp_path / "no_such_lock.lock"
    assert inspect_external_flock_holder(missing) is None
    assert inspect_external_flock_holder(missing, timeout_sec=0.0) is None
    assert inspect_external_flock_holder(missing, timeout_sec=float("nan")) is None

    lock_file = tmp_path / "inspect_holder.lock"
    lock_file.write_bytes(b"")

    # Missing lsof or subprocess timeout never raises.
    with mock.patch("fast_worker.legacy_lock.shutil.which", return_value=None):
        assert inspect_external_flock_holder(lock_file) is None

    with mock.patch(
        "fast_worker.legacy_lock.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["lsof"], timeout=0.05),
    ):
        assert inspect_external_flock_holder(lock_file, timeout_sec=0.05) is None

    # Live child holding exclusive flock -> reported with PID and sanitized command.
    if not shutil.which("lsof"):
        pytest.skip("lsof binary unavailable on host")

    ready_file = tmp_path / "inspect_ready"
    holder_script = (
        "import fcntl, os, pathlib, sys, time; "
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "pathlib.Path(sys.argv[2]).write_text(str(os.getpid())); "
        "time.sleep(15)"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(lock_file), str(ready_file)],
        start_new_session=True,
    )
    try:
        holder_pid = _wait_for_file_int(ready_file, timeout_sec=5.0)
        summary = inspect_external_flock_holder(lock_file, timeout_sec=5.0)
        assert summary is not None
        assert f"pid={holder_pid} cmd=" in summary
        assert "/" not in summary
        assert len(summary) <= 120
    finally:
        os.killpg(holder.pid, signal.SIGKILL)
        holder.wait(timeout=5.0)

    assert inspect_external_flock_holder(lock_file, timeout_sec=5.0) is None


# ---------------------------------------------------------------------------
# 14. Review regressions: plan_wired precedence, pause idempotency, root lsof
# ---------------------------------------------------------------------------


def test_build_child_env_and_executor_preserve_backend_plan_wired_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(SAFE_WIRED_LIMIT_BYTES_ENV, raising=False)
    expected_50 = int(48.0 * 0.50 * (1 << 30))
    expected_75 = int(48.0 * 0.75 * (1 << 30))
    explicit_kwarg = 16 * (1 << 30)

    # Unit precedence: spec_env/base_env > explicit kwarg > plan_wired > fallback curve (0.75 on 48G).
    plan_env_50 = {SAFE_WIRED_LIMIT_BYTES_ENV: str(expected_50)}
    env_plan_wins = build_child_env(
        PlacementRequest(cpu_cores=1),
        base_env={},
        plan_env=plan_env_50,
        system="Darwin",
        host_ram_gb=48.0,
    )
    assert env_plan_wins[SAFE_WIRED_LIMIT_BYTES_ENV] == str(expected_50)

    env_kwarg_wins = build_child_env(
        PlacementRequest(cpu_cores=1),
        base_env={},
        plan_env=plan_env_50,
        system="Darwin",
        host_ram_gb=48.0,
        safe_wired_limit_bytes=explicit_kwarg,
    )
    assert env_kwarg_wins[SAFE_WIRED_LIMIT_BYTES_ENV] == str(explicit_kwarg)

    env_spec_wins = build_child_env(
        PlacementRequest(cpu_cores=1),
        base_env={},
        plan_env=plan_env_50,
        spec_env={SAFE_WIRED_LIMIT_BYTES_ENV: "123456789"},
        system="Darwin",
        host_ram_gb=48.0,
        safe_wired_limit_bytes=explicit_kwarg,
    )
    assert env_spec_wins[SAFE_WIRED_LIMIT_BYTES_ENV] == "123456789"

    env_fallback = build_child_env(
        PlacementRequest(cpu_cores=1),
        base_env={},
        plan_env={},
        system="Darwin",
        host_ram_gb=48.0,
    )
    assert env_fallback[SAFE_WIRED_LIMIT_BYTES_ENV] == str(expected_75)

    # End-to-end: DarwinTaskpolicyPlacement(caps, max_uma_fraction=0.50) through JobExecutor
    # preserves the 0.50 plan_wired limit instead of clobbering it with 0.78.
    caps_48g = HostPlacementCaps(
        system="Darwin",
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_taskpolicy=(sys.platform == "darwin"),
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
        mem_gb=48.0,
    )
    backend = DarwinTaskpolicyPlacement(caps_48g, max_uma_fraction=0.50)
    executor = JobExecutor(placement_backend=backend)
    out_json = tmp_path / "wired_50.json"
    code = (
        "import json, os, pathlib, sys; "
        "pathlib.Path(sys.argv[1]).write_text("
        "json.dumps({'wired': os.environ.get('FAST_WORKER_SAFE_WIRED_LIMIT_BYTES')}))"
    )
    receipt = executor.run(
        ExecutionSpec(
            job_id="plan-wired-50-pct",
            cmd=[sys.executable, "-c", code, str(out_json)],
            placement=PlacementRequest(core_tier="perf", cpu_cores=1),
            log_path=str(tmp_path / "wired_50.log"),
        )
    )
    assert receipt.state == "succeeded"
    dumped = json.loads(out_json.read_text(encoding="utf-8"))
    assert dumped["wired"] == str(expected_50)


def test_double_pause_increments_paused_count_only_once(tmp_path: Path) -> None:
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="double-pause-count",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.2); print('done')"],
            log_path=str(tmp_path / "double_pause.log"),
            pausable=True,
        )
    )
    try:
        time.sleep(0.06)
        assert handle.pause() is True
        assert handle.is_paused is True
        # Second pause while already paused must NOT double-count _paused_count!
        assert handle.pause() is True
        assert handle.is_paused is True
        assert handle._paused_count == 1

        assert handle.resume() is True
        assert handle.is_paused is False

        # Pausing again after a resume DOES count as a second pause cycle.
        assert handle.pause() is True
        assert handle._paused_count == 2
        assert handle.resume() is True
    finally:
        receipt = handle.wait(timeout=5.0)
    assert receipt.state == "succeeded"
    assert receipt.paused_count == 2


def test_inspect_external_flock_holder_omits_uid_filter_when_root(tmp_path: Path) -> None:
    lock_file = tmp_path / "uid_filter.lock"
    lock_file.write_bytes(b"")

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="p99999\ncpython3\n", stderr="")

    with (
        mock.patch("fast_worker.legacy_lock.shutil.which", return_value="/usr/sbin/lsof"),
        mock.patch("fast_worker.legacy_lock.subprocess.run", side_effect=_fake_run),
        mock.patch("fast_worker.legacy_lock.os.getuid", return_value=501),
    ):
        assert inspect_external_flock_holder(lock_file) == "pid=99999 cmd=python3"

    with (
        mock.patch("fast_worker.legacy_lock.shutil.which", return_value="/usr/sbin/lsof"),
        mock.patch("fast_worker.legacy_lock.subprocess.run", side_effect=_fake_run),
        mock.patch("fast_worker.legacy_lock.os.getuid", return_value=0),
    ):
        assert inspect_external_flock_holder(lock_file) == "pid=99999 cmd=python3"

    assert len(seen_cmds) == 2
    assert "-a" in seen_cmds[0] and "-u" in seen_cmds[0] and "501" in seen_cmds[0]
    assert "-u" not in seen_cmds[1] and "-a" not in seen_cmds[1]


def test_teardown_kills_start_new_session_grandchildren_fs_917e(tmp_path: Path) -> None:
    """fs-917e: timeout and parent-exit teardown must kill start_new_session=True grandchildren."""
    executor = JobExecutor()

    # 1. Timeout: parent launches a start_new_session=True grandchild that ignores SIGTERM.
    gc_pid_file = tmp_path / "gc_timeout.pid"
    gc_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        "time.sleep(60)"
    )
    parent_code = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {gc_code!r}], start_new_session=True); "
        "time.sleep(60)"
    )
    lock_file = tmp_path / "fs_917e_timeout.lock"
    handle = executor.launch(
        ExecutionSpec(
            job_id="fs-917e-timeout",
            cmd=[sys.executable, "-c", parent_code],
            timeout_sec=1.2,
            kill_grace_sec=0.3,
            watchdog_interval_sec=0.1,
            legacy_lock_path=str(lock_file),
            log_path=str(tmp_path / "fs_917e_timeout.log"),
        )
    )
    gc_pid: int | None = None
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if gc_pid_file.exists():
                raw = gc_pid_file.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    gc_pid = int(raw)
                    break
            time.sleep(0.02)
        assert gc_pid is not None, "detached grandchild did not start"
        assert os.getpgid(gc_pid) == gc_pid and gc_pid != handle.pgid

        receipt = handle.wait(timeout=8.0)
        assert receipt.state == "timed_out"
        assert is_lock_busy(lock_file) is False
        # Wait briefly for init/launchd to reap the SIGKILLed detached grandchild.
        reap_deadline = time.monotonic() + 2.0
        while time.monotonic() < reap_deadline and _pid_alive(gc_pid):
            time.sleep(0.02)
        assert not _pid_alive(gc_pid), f"detached grandchild {gc_pid} survived timeout teardown!"
    finally:
        if gc_pid is not None and _pid_alive(gc_pid):
            try:
                os.killpg(gc_pid, signal.SIGKILL)
            except OSError:
                pass

    # 2. Parent exits 0 on its own after watchdog observes a start_new_session=True grandchild.
    gc_exit_pid_file = tmp_path / "gc_exit.pid"
    gc_exit_code = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(gc_exit_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        "time.sleep(60)"
    )
    parent_exit_code = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {gc_exit_code!r}], start_new_session=True); "
        "time.sleep(0.45)"
    )
    lock_exit = tmp_path / "fs_917e_exit.lock"
    h2 = executor.launch(
        ExecutionSpec(
            job_id="fs-917e-parent-exit",
            cmd=[sys.executable, "-c", parent_exit_code],
            kill_grace_sec=0.3,
            watchdog_interval_sec=0.05,
            legacy_lock_path=str(lock_exit),
            log_path=str(tmp_path / "fs_917e_exit.log"),
        )
    )
    gc2_pid: int | None = None
    try:
        r2 = h2.wait(timeout=8.0)
        assert r2.state == "succeeded"
        assert is_lock_busy(lock_exit) is False
        assert gc_exit_pid_file.exists()
        gc2_pid = int(gc_exit_pid_file.read_text(encoding="utf-8").strip())
        reap_deadline = time.monotonic() + 2.0
        while time.monotonic() < reap_deadline and _pid_alive(gc2_pid):
            time.sleep(0.02)
        assert not _pid_alive(gc2_pid), f"detached grandchild {gc2_pid} survived parent exit!"
    finally:
        if gc2_pid is not None and _pid_alive(gc2_pid):
            try:
                os.killpg(gc2_pid, signal.SIGKILL)
            except OSError:
                pass


def test_rusage_v6_neural_footprint_and_v4_fallback_fs_sm9y(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RUSAGE_INFO_V6 neural footprint accounting, V4 fallback, and libproc dedup (fs-sm9y)."""
    import ctypes
    import fast_worker.placement as placement_mod

    mib = 1 << 20
    assert ctypes.sizeof(placement_mod._RusageInfoV6) == 464
    assert placement_mod._RusageInfoV6.ri_resident_size.offset == 64
    assert placement_mod._RusageInfoV6.ri_phys_footprint.offset == 72
    assert placement_mod._RusageInfoV6.ri_lifetime_max_phys_footprint.offset == 240
    assert placement_mod._RusageInfoV6.ri_neural_footprint.offset == 368
    assert placement_mod._RusageInfoV6.ri_lifetime_max_neural_footprint.offset == 376

    # 1. Mock libproc supporting RUSAGE_INFO_V6 (phys + ANE neural footprint).
    class _FakeLibprocV6:
        def __init__(self) -> None:
            self.flavors: list[int] = []

        def proc_pid_rusage(self, pid: Any, flavor: int, buf_ptr: Any) -> int:
            self.flavors.append(int(flavor))
            if int(flavor) != placement_mod._RUSAGE_INFO_V6:
                return -1
            dst = ctypes.cast(buf_ptr, ctypes.POINTER(placement_mod._RusageInfoV6)).contents
            dst.ri_resident_size = 90 * mib
            dst.ri_phys_footprint = 100 * mib
            dst.ri_lifetime_max_phys_footprint = 120 * mib
            dst.ri_neural_footprint = 50 * mib
            dst.ri_lifetime_max_neural_footprint = 60 * mib
            return 0

    fake_v6 = _FakeLibprocV6()
    ru6 = placement_mod.read_darwin_pid_rusage(12345, libproc=fake_v6)
    assert ru6 is not None
    assert ru6["rusage_version"] == 6
    assert ru6["phys_footprint_bytes"] == 100 * mib
    assert ru6["neural_footprint_bytes"] == 50 * mib
    assert ru6["lifetime_max_neural_footprint_bytes"] == 60 * mib
    assert fake_v6.flavors == [6]

    monkeypatch.setattr(placement_mod.sys, "platform", "darwin")
    monkeypatch.setattr(placement_mod, "_get_libproc", lambda: fake_v6)
    assert placement_mod.read_pid_footprint_mib(12345) == pytest.approx(150.0)
    assert placement_mod.read_pid_lifetime_max_footprint_mib(12345) == pytest.approx(180.0)

    # 2. Mock libproc where V6 fails and V4 succeeds -> seamless fallback with neural=0.
    class _FakeLibprocV4Only:
        def __init__(self) -> None:
            self.flavors: list[int] = []

        def proc_pid_rusage(self, pid: Any, flavor: int, buf_ptr: Any) -> int:
            self.flavors.append(int(flavor))
            if int(flavor) == placement_mod._RUSAGE_INFO_V6:
                return -1
            if int(flavor) == placement_mod._RUSAGE_INFO_V4:
                dst = ctypes.cast(buf_ptr, ctypes.POINTER(placement_mod._RusageInfoV4)).contents
                dst.ri_resident_size = 70 * mib
                dst.ri_phys_footprint = 80 * mib
                dst.ri_lifetime_max_phys_footprint = 96 * mib
                return 0
            return -1

    fake_v4 = _FakeLibprocV4Only()
    ru4 = placement_mod.read_darwin_pid_rusage(12345, libproc=fake_v4)
    assert ru4 is not None
    assert ru4["rusage_version"] == 4
    assert ru4["phys_footprint_bytes"] == 80 * mib
    assert ru4["neural_footprint_bytes"] == 0
    assert fake_v4.flavors == [6, 4]

    monkeypatch.setattr(placement_mod, "_get_libproc", lambda: fake_v4)
    assert placement_mod.read_pid_footprint_mib(12345) == pytest.approx(80.0)
    assert placement_mod.read_pid_lifetime_max_footprint_mib(12345) == pytest.approx(96.0)

    # 3. Verify telemetry.py deduplicates libproc (no direct CDLL load of libproc.dylib).
    telemetry_src = (
        Path(__file__).resolve().parents[1] / "src" / "fast_worker" / "telemetry.py"
    ).read_text(encoding="utf-8")
    assert "libproc.dylib" not in telemetry_src


def test_executor_bundle_python_mode_and_pythonpath_e2e_fs_sm9y(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove --sync bundle -- .venv/bin/python runs without bundled .venv & shadows base repo (fs-sm9y)."""
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    # Create a fake remote base repo with .venv/bin/python, stale package source, and artifacts/.
    base_repo = tmp_path / "remote_repo"
    (base_repo / ".venv" / "bin").mkdir(parents=True)
    venv_py = base_repo / ".venv" / "bin" / "python"
    venv_py.symlink_to(sys.executable)
    base_pkg_src = base_repo / "packages" / "demo-pkg" / "src"
    base_pkg_src.mkdir(parents=True)
    (base_pkg_src / "demo_bundle_mod.py").write_text(
        "VALUE = 'STALE_REMOTE_REPO'\n", encoding="utf-8"
    )
    base_artifacts = base_repo / "artifacts"
    base_artifacts.mkdir()

    # Create a materialized bundle workdir with NO .venv/ and an edited package file.
    workdir = tmp_path / "bundle_workdir"
    wd_pkg_src = workdir / "packages" / "demo-pkg" / "src"
    wd_pkg_src.mkdir(parents=True)
    (wd_pkg_src / "demo_bundle_mod.py").write_text(
        "VALUE = 'FRESH_BUNDLED_EDIT'\n", encoding="utf-8"
    )
    assert not (workdir / ".venv").exists()

    out_json = tmp_path / "bundle_out.json"
    probe_code = (
        "import demo_bundle_mod, json, os, pathlib, sys; "
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({"
        "'val': demo_bundle_mod.VALUE, "
        "'mod_file': demo_bundle_mod.__file__, "
        "'artifacts_root': os.environ.get('FAST_ARTIFACTS_ROOT'), "
        "'pythonpath': os.environ.get('PYTHONPATH'), "
        "'exe': sys.executable"
        "}))"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="fs-sm9y-bundle-auto",
            cmd=[".venv/bin/python", "-c", probe_code, str(out_json)],
            cwd=str(workdir),
            env={"PYTHONPATH": str(base_pkg_src)},
            sync_mode="bundle",
            python_mode="auto",
            base_repo_dir=str(base_repo),
            log_path=str(tmp_path / "bundle_auto.log"),
        )
    )
    assert receipt.state == "succeeded"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["val"] == "FRESH_BUNDLED_EDIT"
    assert os.path.realpath(data["mod_file"]).startswith(os.path.realpath(workdir))
    assert os.path.realpath(data["artifacts_root"]) == os.path.realpath(base_artifacts)
    assert data["pythonpath"].split(os.pathsep)[0] == str(wd_pkg_src)

    # python_mode='none' preserves raw argv/env unchanged (fails to launch missing .venv/bin/python).
    with pytest.raises(FileNotFoundError):
        execute_job(
            ExecutionSpec(
                job_id="fs-sm9y-bundle-none",
                cmd=[".venv/bin/python", "-c", "print('should-not-run')"],
                cwd=str(workdir),
                sync_mode="bundle",
                python_mode="none",
                base_repo_dir=str(base_repo),
                log_path=str(tmp_path / "bundle_none.log"),
            )
        )

    # sync_mode='none' preserves raw argv/env unchanged (does NOT rewrite .venv/bin/python or PYTHONPATH).
    out_none = tmp_path / "sync_none_out.json"
    receipt_none = execute_job(
        ExecutionSpec(
            job_id="fs-sm9y-sync-none",
            cmd=[
                sys.executable,
                "-c",
                (
                    "import json, os, pathlib, sys; "
                    "pathlib.Path(sys.argv[1]).write_text(json.dumps({"
                    "'pp': os.environ.get('PYTHONPATH'), "
                    "'art': os.environ.get('FAST_ARTIFACTS_ROOT')"
                    "}))"
                ),
                str(out_none),
            ],
            cwd=str(workdir),
            env={"PYTHONPATH": "/custom/only"},
            sync_mode="none",
            python_mode="auto",
            base_repo_dir=str(base_repo),
            log_path=str(tmp_path / "sync_none.log"),
        )
    )
    assert receipt_none.state == "succeeded"
    data_none = json.loads(out_none.read_text(encoding="utf-8"))
    assert data_none["pp"] == "/custom/only"
    assert data_none["art"] is None


def test_fake_clock_pause_resume_and_timeout_during_second_pause_fs_d9i1(tmp_path: Path) -> None:
    """Fake-clock executor test: pause/resume once, time out during second pause, verify split receipt (fs-d9i1)."""

    class _FakeClock:
        def __init__(self, mono: float = 1000.0, wall: float = 1700000000.0) -> None:
            self._lock = threading.Lock()
            self._mono = mono
            self._wall = wall

        def monotonic(self) -> float:
            with self._lock:
                return self._mono

        def time(self) -> float:
            with self._lock:
                return self._wall

        def advance(self, seconds: float) -> None:
            with self._lock:
                self._mono += seconds
                self._wall += seconds

    clock = _FakeClock()
    executor = JobExecutor(monotonic_fn=clock.monotonic, time_fn=clock.time)
    handle = executor.launch(
        ExecutionSpec(
            job_id="fs-d9i1-pause-timeout",
            cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
            cwd=str(tmp_path),
            pausable=True,
            timeout_sec=600.0,
            kill_grace_sec=0.5,
            log_path=str(tmp_path / "pause_timeout.log"),
        )
    )
    try:
        # 50s active execution -> Pause #1 for 120s -> Resume -> 30s active -> Pause #2 for 400s (hits 600s deadline).
        clock.advance(50.0)
        assert handle.pause() is True
        assert handle.is_paused is True
        assert handle.paused_count == 1
        assert handle.paused_since == pytest.approx(1700000050.0)

        clock.advance(120.0)
        assert handle.paused_sec == pytest.approx(120.0, abs=0.01)

        assert handle.resume() is True
        assert handle.is_paused is False
        assert handle.paused_since is None
        assert handle.paused_sec == pytest.approx(120.0, abs=0.01)
        assert handle.paused_count == 1

        clock.advance(30.0)
        assert handle.pause() is True
        assert handle.is_paused is True
        assert handle.paused_count == 2
        assert handle.paused_since == pytest.approx(1700000200.0)

        # Advance 400s while paused -> hits 600s wall timeout during second pause.
        clock.advance(400.0)
        receipt = handle.wait(timeout=5.0)
    finally:
        if handle.is_running:
            handle.cancel()
            handle.wait(timeout=5.0)

    assert receipt.state == "timed_out"
    assert receipt.failure_reason == "timed_out"
    assert receipt.duration_s == pytest.approx(600.0, abs=0.05)
    assert receipt.paused_count == 2
    assert receipt.paused_s == pytest.approx(520.0, abs=0.05)
    assert receipt.exec_duration_s == pytest.approx(80.0, abs=0.05)
    assert receipt.paused_at_exit is True
    assert ExecutionReceipt.from_dict(json.loads(json.dumps(receipt.to_dict()))) == receipt



