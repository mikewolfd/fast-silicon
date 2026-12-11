"""CPU-only unit and concurrency stress tests for fast-worker store & scheduler."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from fast_worker import (
    BoPFAgedSJFPolicy,
    BurdenState,
    ClaimResult,
    ClusterStatus,
    ConflictError,
    CoordinatorClient,
    CoreTier,
    FastWorkerError,
    FencingAbortError,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    LeaseHeartbeatResult,
    LogChunk,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    NotFoundError,
    Profile,
    QueueConfig,
    QuiesceMode,
    RECEIPT_SCHEMA_VERSION,
    SchedulingPolicy,
    StateStore,
    ValidationError,
    WorkloadClass,
    apply_profile,
    error_from_http,
)
from fast_worker import protocol


def _m4_pro_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="m4_pro",
        hw_model="Mac16,8",
        mem_gb=48.0,
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        gpu_cores=20,
        has_nax=False,
        ane_cores=16,
        sme2_units=2,
        tags=["lab", "apple9"],
        has_weights=["qwen3-32b"],
    )


def _base_m5_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="m5",
        hw_model="Mac17,1",
        mem_gb=24.0,
        cpu_cores=10,
        perf_cores=4,
        eff_cores=6,
        gpu_cores=10,
        has_nax=True,
        ane_cores=16,
        sme2_units=2,
        tags=["lab", "apple10", "nax"],
        has_weights=["ocr-v2"],
    )


def _linux_cpu_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="linux",
        arch="x86_64",
        chip_family="x86_64",
        hw_model="generic-x64",
        mem_gb=16.0,
        cpu_cores=8,
        perf_cores=8,
        eff_cores=0,
        gpu_cores=0,
        has_nax=False,
        ane_cores=0,
        tags=["ci", "cpu-pool"],
        has_weights=[],
    )


# ---------------------------------------------------------------------------
# 1. Import Latency & Zero External Dependencies
# ---------------------------------------------------------------------------


def test_import_fast_worker_under_50ms_and_zero_heavy_deps() -> None:
    """import fast_worker must stay fast (< 50 ms bare, < 200 ms full) with zero heavy deps."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    script = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_worker\n"
        "bare_ms = (time.perf_counter() - t0) * 1000.0\n"
        "from fast_worker import StateStore, BoPFAgedSJFPolicy, JobSpec, CoordinatorClient\n"
        "full_ms = (time.perf_counter() - t0) * 1000.0\n"
        "assert 'mlx' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fast_shared' not in sys.modules\n"
        "print(json.dumps({'bare_ms': bare_ms, 'full_ms': full_ms, 'version': fast_worker.__version__}))\n"
    )
    bare_timings: list[float] = []
    full_timings: list[float] = []
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        bare_timings.append(float(payload["bare_ms"]))
        full_timings.append(float(payload["full_ms"]))
    assert min(bare_timings) < 50.0, f"bare import too slow: {bare_timings}"
    assert min(full_timings) < 200.0, f"full import too slow: {full_timings}"
    assert "mlx" not in sys.modules
    assert "numpy" not in sys.modules
    assert "fast_shared" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Models, Profiles, Validation & Protocol Wire Round-Trips
# ---------------------------------------------------------------------------


def test_profiles_and_validation_rules() -> None:
    bench = JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], mem_gb=12.0)
    assert bench.queue == "gpu"
    assert bench.workload_class == WorkloadClass.GPU_DECODE
    assert bench.quiesce == QuiesceMode.HEADROOM
    assert bench.core_tier == CoreTier.PERF
    assert bench.mem_gb == 12.0
    assert bench.dvfs_prewarm_hint is True
    assert bench.pausable is False

    # apply_profile ignores None overrides for preset keys but applies explicit overrides.
    cpu_kwargs = apply_profile("cpu", {"queue": None, "cpu_cores": 4, "pausable": True})
    cpu_spec = JobSpec(cmd=["pytest", "-q"], **cpu_kwargs)
    cpu_spec.validate()
    assert cpu_spec.queue == "cpu"
    assert cpu_spec.workload_class == WorkloadClass.CPU_COMPUTE
    assert cpu_spec.cpu_cores == 4
    assert cpu_spec.cpu_threads == 4
    assert cpu_spec.demotable is True
    assert cpu_spec.pausable is True

    gpu_spec = JobSpec.from_profile("gpu", ["python", "decode.py"], priority=-10)
    assert gpu_spec.workload_class == WorkloadClass.GPU_DECODE
    assert gpu_spec.quiesce == QuiesceMode.SOFT
    assert gpu_spec.priority == -10

    ane_spec = JobSpec.from_profile("ane", ["python", "ocr.py"])
    assert ane_spec.queue == "ane"
    assert ane_spec.workload_class == WorkloadClass.ANE_LIGHT
    assert ane_spec.mem_gb == 1.0

    # est_sec == 0.0 is valid and floored to 1.0 for scoring.
    zero_est = JobSpec(cmd=["echo", "fast"], est_sec=0.0)
    zero_est.validate()
    assert zero_est.effective_est_sec == 1.0

    # P1-2: pausable=True MUST be rejected for all GPU, ANE, and exclusive_bench classes.
    for wc in (
        WorkloadClass.EXCLUSIVE_BENCH,
        WorkloadClass.GPU_DECODE,
        WorkloadClass.GPU_PREFILL,
        WorkloadClass.GPU_TRAIN,
        WorkloadClass.ANE_LIGHT,
        WorkloadClass.ANE_HEAVY,
    ):
        bad = JobSpec(cmd=["python", "run.py"], workload_class=wc, pausable=True)
        with pytest.raises(ValidationError):
            bad.validate()

    # pausable=True allowed on both CPU classes.
    for wc in (WorkloadClass.CPU_COMPUTE, WorkloadClass.CPU_IO):
        ok = JobSpec(cmd=["python", "cpu.py"], workload_class=wc, pausable=True)
        ok.validate()

    # Non-finite or negative est_sec rejected.
    for bad_est in (float("nan"), float("inf"), float("-inf"), -1.0, -0.01):
        bad = JobSpec(cmd=["echo", "x"], est_sec=bad_est)
        with pytest.raises(ValidationError):
            bad.validate()

    # Empty cmd, negative resources/retries, and invalid enums rejected.
    with pytest.raises(ValidationError):
        JobSpec(cmd=[]).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["   "]).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], cpu_cores=-1).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], mem_gb=-0.5).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], retries=-1).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], workload_class="quantum_gpu").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], quiesce="nuclear").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], core_tier="superfast").validate()
    with pytest.raises(ValidationError):
        apply_profile("unknown")


def test_models_and_protocol_json_roundtrip() -> None:
    spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py", "--iter", "10"],
        label="qwen-bench",
        group="nightly",
        require={"chip_family": "m4_pro", "min_mem_gb": 32},
        prefer={"has_weights": ["qwen3-32b"]},
        artifacts=["out/*.json"],
    )
    assert JobSpec.from_dict(json.loads(json.dumps(spec.to_dict()))).to_dict() == spec.to_dict()

    receipt = JobReceipt(
        job_id="job-1",
        node_id="m4-pro",
        queue="gpu",
        workload_class="exclusive_bench",
        state="succeeded",
        exit_code=0,
        swap_start_mib=128.0,
        swap_end_mib=128.0,
        swap_delta_mib=0.0,
        quiesce_mode="strict",
    )
    assert receipt.schema_version == RECEIPT_SCHEMA_VERSION
    assert JobReceipt.from_dict(receipt.to_dict()).to_dict() == receipt.to_dict()

    rec = JobRecord(job_id="job-1", spec=spec, state=JobState.QUEUED, created_at=10.0, enqueued_at=10.0)
    assert JobRecord.from_dict(rec.to_dict()).to_dict() == rec.to_dict()

    qcfg = QueueConfig(name="gpu", max_concurrent=1)
    assert QueueConfig.from_dict(qcfg.to_dict()).to_dict() == qcfg.to_dict()

    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
        config=NodeConfig(tags=["primary"]),
    )
    assert node.all_tags == {"lab", "apple9", "primary"}
    assert NodeRecord.from_dict(node.to_dict()).to_dict() == node.to_dict()

    claim = ClaimResult(job=rec, needs_strict_drain=False, reason="claimed")
    assert ClaimResult.from_dict(claim.to_dict()).to_dict() == claim.to_dict()

    hb = LeaseHeartbeatResult(abort=False, cancel_requested=True, lease_expires_at=42.0)
    assert LeaseHeartbeatResult.from_dict(hb.to_dict()).to_dict() == hb.to_dict()

    chunk = LogChunk(offset=0, next_offset=12, data="hello world\n", eof=True)
    assert LogChunk.from_dict(chunk.to_dict()).to_dict() == chunk.to_dict()

    status = ClusterStatus(nodes=[node], queues=[qcfg], jobs=[rec], rankings=[], server_time=100.0)
    assert ClusterStatus.from_dict(status.to_dict()).to_dict() == status.to_dict()

    # Protocol helpers & HTTP error reconstruction.
    assert protocol.job_release_path("job/1") == "/v1/jobs/job%2F1/release"
    assert protocol.job_logs_path("job-1") == "/v1/jobs/job-1/logs"
    err = error_from_http(409, {"abort": True, "reason": "stale token"})
    assert isinstance(err, FencingAbortError)
    assert err.status_code == 409
    assert err.to_payload()["abort"] is True
    assert isinstance(error_from_http(401, {"message": "bad token"}), protocol.AuthError)
    assert isinstance(error_from_http(404, {"message": "missing"}), NotFoundError)
    assert isinstance(error_from_http(400, {"message": "invalid"}), ValidationError)
    assert isinstance(error_from_http(409, {"message": "exists"}), ConflictError)
    assert isinstance(error_from_http(503, {"message": "down"}), FastWorkerError)
    assert isinstance(BoPFAgedSJFPolicy(), SchedulingPolicy)
    assert hasattr(CoordinatorClient, "claim_job")


# ---------------------------------------------------------------------------
# 3. 16-Thread Concurrent SQLite WAL Stress (Zero SQLITE_BUSY, Zero Double-Claim)
# ---------------------------------------------------------------------------


def test_16_thread_concurrent_wal_submit_claim_heartbeat_stress(tmp_path: Path) -> None:
    db_path = tmp_path / "stress.db"
    store = StateStore(db_path)
    try:
        # Increase cpu queue concurrency so all 16 worker threads actively race.
        store.update_queue("cpu", {"max_concurrent": 32})
        node_ids = [f"node-{i}" for i in range(4)]
        for nid in node_ids:
            store.register_node(
                nid,
                NodeCapabilities(
                    os="linux",
                    arch="x86_64",
                    mem_gb=128.0,
                    cpu_cores=64,
                    perf_cores=64,
                    eff_cores=0,
                    gpu_cores=0,
                ),
                telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=120.0),
                now=1000.0,
            )

        total_jobs = 160
        claimed_log: list[tuple[str, int]] = []
        claim_lock = threading.Lock()
        errors: list[BaseException] = []
        completed_count = 0

        def submit_worker(worker_idx: int) -> None:
            try:
                for j in range(10):
                    store.submit_job(
                        JobSpec(
                            cmd=["echo", f"{worker_idx}-{j}"],
                            queue="cpu",
                            workload_class=WorkloadClass.CPU_COMPUTE,
                            est_sec=float(10 + (j % 5) * 10),
                            cpu_cores=1,
                            mem_gb=0.5,
                            min_free_mem_gb=1.0,
                        ),
                        now=1000.0 + worker_idx * 0.01 + j * 0.001,
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def claim_worker(worker_idx: int) -> None:
            nonlocal completed_count
            nid = node_ids[worker_idx % len(node_ids)]
            try:
                while True:
                    res = store.claim_next_job(nid, now=1010.0, lease_ttl_sec=60.0)
                    if res.job is None:
                        with claim_lock:
                            if completed_count >= total_jobs:
                                return
                        time.sleep(0.002)
                        continue
                    job = res.job
                    with claim_lock:
                        claimed_log.append((job.job_id, job.fencing_token))
                    hb = store.renew_lease(
                        job.job_id, nid, job.fencing_token, now=1015.0, lease_ttl_sec=60.0
                    )
                    assert hb["abort"] is False
                    store.complete_job(
                        job.job_id,
                        nid,
                        job.fencing_token,
                        state=JobState.SUCCEEDED,
                        exit_code=0,
                        now=1020.0,
                    )
                    with claim_lock:
                        completed_count += 1
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        # Concurrent 16 submitters + 16 claim/heartbeat/complete workers.
        with ThreadPoolExecutor(max_workers=32) as pool:
            futs = [pool.submit(submit_worker, i) for i in range(16)]
            futs += [pool.submit(claim_worker, i) for i in range(16)]
            for f in futs:
                f.result(timeout=30.0)

        assert not errors, f"unexpected errors: {errors}"
        assert completed_count == total_jobs
        # Every job_id must be claimed exactly once (zero double-claim).
        claimed_ids = [jid for jid, _ in claimed_log]
        assert len(claimed_ids) == total_jobs
        assert len(set(claimed_ids)) == total_jobs

        # Verify journal mode is WAL and all jobs succeeded.
        conn = sqlite3.connect(store.db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

        jobs = store.list_jobs(limit=500)
        assert len(jobs) == total_jobs
        assert all(j.state == JobState.SUCCEEDED for j in jobs)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Live 13-Job M4 Pro Trace Replay (Hyperbolic Aged-SJF + BoPF max_jumps=4)
# ---------------------------------------------------------------------------


def test_live_13_job_m4_pro_trace_replay_bopf_and_hyperbolic_aging(tmp_path: Path) -> None:
    """Replay the 13-job M4 Pro queue: 10s/35s beat 900s (waited 3343s) without starving it."""
    store = StateStore(tmp_path / "trace.db")
    try:
        now = 3343.0
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=now,
        )

        # 13-job trace: oldest 900s sweep waited 3343s, followed by mixed long/medium/short jobs.
        # Under old linear score max(0, est - 0.5*waited), 9/12 waiters clamped to 0.0 -> FIFO.
        # With hyperbolic aging: 900 / (1 + 3343/600) = 136.95s (never clamps to 0.0!).
        # Set max_wait_sec=7200 so we exercise exact BoPF max_jumps=4 ceiling here.
        trace_specs: list[tuple[str, float, float]] = [
            ("j-900-old", 900.0, 0.0),      # waited 3343s -> aged ~136.95s
            ("j-620-a", 620.0, 1200.0),     # waited 2143s -> aged ~135.6s
            ("j-620-b", 620.0, 2000.0),     # waited 1343s -> aged ~191.5s
            ("j-280-a", 280.0, 2200.0),     # waited 1143s -> aged ~96.4s
            ("j-280-b", 280.0, 2900.0),     # waited 443s  -> aged ~161.1s
            ("j-180-a", 180.0, 3100.0),     # waited 243s  -> aged ~128.1s
            ("j-120-a", 120.0, 3200.0),     # waited 143s  -> aged ~96.9s
            ("j-90-a", 90.0, 3250.0),       # waited 93s   -> aged ~77.9s
            ("j-60-a", 60.0, 3280.0),       # waited 63s   -> aged ~54.3s
            ("j-45-a", 45.0, 3300.0),       # waited 43s   -> aged ~42.0s
            ("j-35-short", 35.0, 3330.0),   # waited 13s   -> aged ~34.3s
            ("j-20-short", 20.0, 3335.0),   # waited 8s    -> aged ~19.7s
            ("j-10-short", 10.0, 3340.0),   # waited 3s    -> aged ~9.95s
        ]
        assert len(trace_specs) == 13

        for jid, est_sec, enq_at in trace_specs:
            store.submit_job(
                JobSpec(
                    cmd=["python", f"{jid}.py"],
                    label=jid,
                    queue="gpu",
                    workload_class=WorkloadClass.GPU_DECODE,
                    est_sec=est_sec,
                    max_wait_sec=7200.0,
                    max_jumps=4,
                    mem_gb=6.0,
                    min_free_mem_gb=4.0,
                ),
                job_id=jid,
                now=enq_at,
            )

        # Verify read-only explain_ranking sees 10s first and non-clamping aged_est for 900s.
        status = store.build_cluster_status(include_why=True, now=now)
        assert len(status.rankings) == 13
        assert status.rankings[0]["job_id"] == "j-10-short"
        old_entry = next(r for r in status.rankings if r["job_id"] == "j-900-old")
        assert 130.0 < old_entry["aged_est_sec"] < 145.0
        assert old_entry["starvation_promoted"] is False

        # Run claims sequentially on M4 Pro at t=3343..3347.
        claim_order: list[str] = []
        for step in range(6):
            t = now + step
            claimed = store.claim_next_job("m4-pro", now=t, lease_ttl_sec=60.0)
            assert claimed.job is not None
            claim_order.append(claimed.job.job_id)
            store.complete_job(
                claimed.job.job_id,
                "m4-pro",
                claimed.job.fencing_token,
                state=JobState.SUCCEEDED,
                exit_code=0,
                now=t + 0.5,
            )

        # First 4 claims are the fastest short jobs (10s, 20s, 35s, 45s).
        assert claim_order[:4] == ["j-10-short", "j-20-short", "j-35-short", "j-45-a"]
        # After exactly 4 jumps, j-900-old hit jumps_suffered == 4 == max_jumps and
        # MUST be starvation-promoted on the 5th claim ahead of j-60-a!
        assert claim_order[4] == "j-900-old"
        # Next oldest starvation-promoted waiter (j-620-a, also jumped 4 times, older than j-620-b)
        # wins FIFO among promoted jobs on claim #6!
        assert claim_order[5] == "j-620-a"
    finally:
        store.close()


def test_max_wait_sec_promotion_and_priority_bands(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "prio.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=0.0,
        )
        # Normal job that exceeded max_wait_sec -> starvation promoted within band 0.
        store.submit_job(
            JobSpec(
                cmd=["python", "old_normal.py"],
                queue="gpu",
                priority=0,
                est_sec=900.0,
                max_wait_sec=1800.0,
                max_jumps=10,
            ),
            job_id="old-normal",
            now=0.0,
        )
        # Fresh fast normal job (band 0) -> beaten by starvation-promoted old-normal.
        store.submit_job(
            JobSpec(
                cmd=["python", "fast_normal.py"],
                queue="gpu",
                priority=0,
                est_sec=5.0,
            ),
            job_id="fast-normal",
            now=2000.0,
        )
        # Urgent job (band -10) -> ALWAYS preempts band 0 even if band 0 is promoted.
        store.submit_job(
            JobSpec(
                cmd=["python", "urgent.py"],
                queue="gpu",
                priority=-10,
                est_sec=500.0,
            ),
            job_id="urgent",
            now=2001.0,
        )
        # Unstarved backfill job (band 10) -> runs last even though earlier & shorter than fast-normal.
        # (Starved priority >= 1 jobs promote to effective_priority=0 per fs-sgkq; tested separately.)
        store.submit_job(
            JobSpec(
                cmd=["python", "backfill.py"],
                queue="gpu",
                priority=10,
                est_sec=1.0,
            ),
            job_id="backfill",
            now=1900.0,
        )

        order: list[str] = []
        for i in range(4):
            res = store.claim_next_job("m4-pro", now=2005.0 + i)
            assert res.job is not None
            order.append(res.job.job_id)
            store.complete_job(
                res.job.job_id,
                "m4-pro",
                res.job.fencing_token,
                state=JobState.SUCCEEDED,
                exit_code=0,
                now=2005.5 + i,
            )

        assert order == ["urgent", "old-normal", "fast-normal", "backfill"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Heterogeneous Node Jump-Isolation & DRFH/Thermal/Locality Node Scoring
# ---------------------------------------------------------------------------


def test_heterogeneous_node_jump_isolation(tmp_path: Path) -> None:
    """Base M5 claiming an M5-only job must NOT bump jumps_suffered on an M4-Pro-48GB job."""
    store = StateStore(tmp_path / "hetero.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.register_node(
            "base-m5",
            _base_m5_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0),
            now=100.0,
        )

        # Older M4-Pro-48GB-only job in the shared "gpu" queue.
        store.submit_job(
            JobSpec(
                cmd=["python", "m4_big.py"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                est_sec=900.0,
                mem_gb=28.0,
                require={"min_mem_gb": 32},
            ),
            job_id="m4-only-big",
            now=100.0,
        )
        # Newer Base-M5-only job in the same "gpu" queue.
        store.submit_job(
            JobSpec(
                cmd=["python", "m5_nax.py"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                est_sec=20.0,
                mem_gb=8.0,
                require={"chip_family": "m5", "has_nax": True},
            ),
            job_id="m5-only-nax",
            now=150.0,
        )

        # Base M5 claims the M5-only job.
        claimed = store.claim_next_job("base-m5", now=200.0)
        assert claimed.job is not None
        assert claimed.job.job_id == "m5-only-nax"

        # M4-Pro-only job was NOT eligible on Base M5 -> jumps_suffered MUST stay 0!
        m4_job = store.get_job("m4-only-big")
        assert m4_job.jumps_suffered == 0

        # Burden-state jump isolation: on contended_external M4 Pro, an older strict
        # job is ineligible, so claiming a newer non-strict job must NOT bump its jumps!
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=36.0,
                external_contenders=2,
            ),
            now=205.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict.py"],
                quiesce="strict",
                est_sec=300.0,
                mem_gb=8.0,
            ),
            job_id="strict-older",
            now=200.0,
        )
        store.submit_job(
            JobSpec(
                cmd=["python", "soft_fast.py"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                quiesce=QuiesceMode.NONE,
                est_sec=10.0,
                mem_gb=4.0,
            ),
            job_id="non-strict-newer",
            now=210.0,
        )
        c2 = store.claim_next_job("m4-pro", now=215.0)
        assert c2.job is not None
        assert c2.job.job_id == "non-strict-newer"
        # strict-older was ineligible under contended_external -> jumps_suffered stays 0.
        assert store.get_job("strict-older").jumps_suffered == 0
        # m4-only-big WAS eligible on M4 Pro (quiesce=none, 28GB <= 37.4GB) -> jumped once!
        assert store.get_job("m4-only-big").jumps_suffered == 1
    finally:
        store.close()


def test_heterogeneous_node_scoring_coolness_locality_and_fit() -> None:
    policy = BoPFAgedSJFPolicy()

    cool_m4 = NodeRecord(
        node_id="m4-cool",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )
    warm_m4 = NodeRecord(
        node_id="m4-warm",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            thermal_state="fair",
            gpu_cltm_frac=0.20,
        ),
    )
    m5_node = NodeRecord(
        node_id="base-m5",
        caps=_base_m5_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=14.0,
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )
    linux_node = NodeRecord(
        node_id="linux-x64",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=12.0,
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )

    gpu_job = JobRecord(
        job_id="g1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "decode.py"], mem_gb=8.0),
    )
    # Coolness-first: nominal+CLTM=0 beats fair+CLTM=0.20.
    assert policy.score_node_for_job(cool_m4, gpu_job).score > policy.score_node_for_job(
        warm_m4, gpu_job
    ).score
    # Higher fractional UMA headroom: 48GB M4 Pro (36GB free) beats 24GB M5 (14GB free).
    assert policy.score_node_for_job(cool_m4, gpu_job).score > policy.score_node_for_job(
        m5_node, gpu_job
    ).score

    # Astraea locality: prefer has_weights boosts M5 with cached ocr-v2 weights.
    ocr_job = JobRecord(
        job_id="g2",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "ocr.py"],
            mem_gb=4.0,
            prefer={"has_weights": ["ocr-v2"]},
        ),
    )
    assert policy.score_node_for_job(m5_node, ocr_job).score > policy.score_node_for_job(
        cool_m4, ocr_job
    ).score

    # Tighter fit: small CPU job prefers cool Linux CPU node over heating a quiet M4 Pro.
    small_cpu = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest", "-q"], cpu_cores=2, mem_gb=2.0),
    )
    assert policy.score_node_for_job(linux_node, small_cpu).score > policy.score_node_for_job(
        cool_m4, small_cpu
    ).score


# ---------------------------------------------------------------------------
# 6. PhaseGate Co-Execution Matrix, UMA, Pressure, Strict Drain
# ---------------------------------------------------------------------------


def test_phasegate_coexecution_matrix_and_strict_drain(tmp_path: Path) -> None:
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            agx_util_pct=0.5,
            swap_delta_10s_mib=0.0,
        ),
    )
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_ane = QueueConfig(name="ane", max_concurrent=2)
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    active_decode = JobRecord(
        job_id="gpu-dec",
        spec=JobSpec(
            cmd=["python", "dec.py"],
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            mem_gb=8.0,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_prefill = JobRecord(
        job_id="gpu-pre",
        spec=JobSpec(
            cmd=["python", "pre.py"],
            queue="gpu",
            workload_class=WorkloadClass.GPU_PREFILL,
            mem_gb=8.0,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_bench = JobRecord(
        job_id="bench-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )

    cpu_job = JobRecord(
        job_id="cpu-1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, mem_gb=2.0),
    )
    cpu_job_2 = JobRecord(
        job_id="cpu-2",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    cpu_job_3 = JobRecord(
        job_id="cpu-3",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    ane_light_ok = JobRecord(
        job_id="ane-1",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.8),
    )
    ane_light_big = JobRecord(
        job_id="ane-big",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=1.5),
    )
    ane_heavy = JobRecord(
        job_id="ane-heavy",
        spec=JobSpec(
            cmd=["python", "ane_big.py"],
            queue="ane",
            workload_class=WorkloadClass.ANE_HEAVY,
            mem_gb=4.0,
        ),
    )
    bench_incoming = JobRecord(
        job_id="bench-in",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", mem_gb=8.0),
    )

    # 1) gpu_decode blocks CPU jobs (default coexec_cpu_during_gpu_decode == 0).
    dec = policy.can_node_admit(node, q_cpu, cpu_job, [active_decode])
    assert dec.admitted is False
    assert "gpu_decode" in dec.reason

    # 2) gpu_prefill allows up to 2 CPU jobs, blocks the 3rd.
    assert policy.can_node_admit(node, q_cpu, cpu_job, [active_prefill]).admitted is True
    assert policy.can_node_admit(node, q_cpu, cpu_job, [active_prefill, cpu_job_2]).admitted is True
    d3 = policy.can_node_admit(node, q_cpu, cpu_job, [active_prefill, cpu_job_2, cpu_job_3])
    assert d3.admitted is False
    assert "gpu_prefill" in d3.reason

    # 3) ane_light <= 1.0 GB co-runs with GPU (up to 1); >1.0 GB and ane_heavy blocked.
    assert policy.can_node_admit(node, q_ane, ane_light_ok, [active_decode]).admitted is True
    assert policy.can_node_admit(node, q_ane, ane_light_big, [active_decode]).admitted is False
    assert policy.can_node_admit(node, q_ane, ane_heavy, [active_decode]).admitted is False
    # Second ane_light blocked when cap == 1.
    ane_light_running = JobRecord(
        job_id="ane-run",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.5),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    assert policy.can_node_admit(
        node, q_ane, ane_light_ok, [active_decode, ane_light_running]
    ).admitted is False

    # 4) Active exclusive_bench blocks ALL other jobs (CPU, ANE, GPU).
    assert policy.can_node_admit(node, q_cpu, cpu_job, [active_bench]).admitted is False
    assert policy.can_node_admit(node, q_ane, ane_light_ok, [active_bench]).admitted is False
    assert policy.can_node_admit(node, q_gpu, active_decode, [active_bench]).admitted is False

    # 5) Incoming exclusive_bench flags needs_strict_drain when active CPU jobs exist.
    drain_dec = policy.can_node_admit(node, q_gpu, bench_incoming, [cpu_job_2])
    assert drain_dec.admitted is False
    assert drain_dec.needs_strict_drain is True

    # End-to-end store test of strict drain reservation preventing new CPU claims.
    store = StateStore(tmp_path / "strict_drain.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c1.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c1",
            now=10.0,
        )
        c1_claim = store.claim_next_job("m4-pro", now=11.0)
        assert c1_claim.job is not None and c1_claim.job.job_id == "c1"

        # Now queue both a strict bench job and another CPU job.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b1.py"], quiesce="strict", mem_gb=8.0),
            job_id="b1",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c2.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c2",
            now=13.0,
        )

        # Next claim MUST signal needs_strict_drain for b1 instead of starting c2!
        res_drain = store.claim_next_job("m4-pro", now=14.0)
        assert res_drain.job is None
        assert res_drain.needs_strict_drain is True
        assert res_drain.reserved_job_id == "b1"
        assert store.get_node("m4-pro").reserved_strict_job_id == "b1"

        # Complete c1 -> now b1 is admitted immediately and clears reservation!
        store.complete_job("c1", "m4-pro", c1_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=15.0)
        res_bench = store.claim_next_job("m4-pro", now=16.0)
        assert res_bench.job is not None and res_bench.job.job_id == "b1"
        assert store.get_node("m4-pro").reserved_strict_job_id is None
    finally:
        store.close()


def test_uma_pressure_flock_drain_and_pause_gates() -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)

    gpu_job = JobRecord(
        job_id="g1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=10.0, min_free_mem_gb=6.0),
    )
    cpu_job = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=2.0, min_free_mem_gb=2.0),
    )
    urgent_gpu = JobRecord(
        job_id="g-urg",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "urg.py"], priority=-10, mem_gb=6.0, min_free_mem_gb=4.0
        ),
    )

    # Pressured node (swap spike / thermal serious / CLTM > 0.15) blocks CPU & non-urgent,
    # while allowing urgent non-CPU jobs if UMA holds.
    pressured_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            thermal_state="serious",
            gpu_cltm_frac=0.25,
        ),
    )
    assert policy.can_node_admit(pressured_node, q_cpu, cpu_job, []).admitted is False
    assert policy.can_node_admit(pressured_node, q_gpu, gpu_job, []).admitted is False
    assert policy.can_node_admit(pressured_node, q_gpu, urgent_gpu, []).admitted is True

    # External flock blocks GPU but still allows CPU.
    flock_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            external_flock_held=True,
        ),
    )
    assert policy.can_node_admit(flock_node, q_gpu, gpu_job, []).admitted is False
    assert policy.can_node_admit(flock_node, q_cpu, cpu_job, []).admitted is True

    # Free UMA below min_free_mem_gb floor blocks job.
    low_uma_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=3.0),
    )
    assert policy.can_node_admit(low_uma_node, q_gpu, gpu_job, []).admitted is False

    # Node drain and queue pause block admission.
    drain_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(drain=True),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    assert policy.can_node_admit(drain_node, q_cpu, cpu_job, []).admitted is False
    paused_q = QueueConfig(name="cpu", paused=True, max_concurrent=4)
    idle_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    assert policy.can_node_admit(idle_node, paused_q, cpu_job, []).admitted is False


# ---------------------------------------------------------------------------
# 7. Lease Expiry, Fencing Tokens, Retry on Lease Loss & release_claim
# ---------------------------------------------------------------------------


def test_lease_expiry_fencing_and_release_claim(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "leases.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )

        # Case A: release_claim (BlockingIOError on legacy flock) must NOT consume attempts.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g.py"], retries=0),
            job_id="rel-job",
            now=100.0,
        )
        c1 = store.claim_next_job("m4-pro", now=101.0, lease_ttl_sec=30.0)
        assert c1.job is not None
        assert c1.job.fencing_token == 1
        assert c1.job.attempts == 1

        released = store.release_claim(
            "rel-job", "m4-pro", c1.job.fencing_token, reason="external_flock_busy", now=101.2
        )
        assert released.state == JobState.QUEUED
        assert released.attempts == 0
        assert released.fencing_token == 2  # Monotonic!

        # Old token must be rejected with FencingAbortError.
        with pytest.raises(FencingAbortError) as exc_info:
            store.renew_lease("rel-job", "m4-pro", 1, now=102.0)
        assert exc_info.value.status_code == 409
        assert exc_info.value.to_payload()["abort"] is True

        # Reclaim after release: attempts == 1, fencing_token == 3.
        c2 = store.claim_next_job("m4-pro", now=105.0, lease_ttl_sec=30.0)
        assert c2.job is not None
        assert c2.job.attempts == 1
        assert c2.job.fencing_token == 3

        # Wrong node_id or wrong token rejected.
        with pytest.raises(FencingAbortError):
            store.renew_lease("rel-job", "other-node", c2.job.fencing_token, now=110.0)
        with pytest.raises(FencingAbortError):
            store.renew_lease("rel-job", "m4-pro", c2.job.fencing_token - 1, now=110.0)

        # Valid lease renew extends expiry.
        hb = store.renew_lease("rel-job", "m4-pro", c2.job.fencing_token, now=120.0, lease_ttl_sec=30.0)
        assert hb == {"abort": False, "cancel_requested": False, "lease_expires_at": 150.0}

        # Stale worker waking AFTER expiry gets FencingAbortError immediately even pre-reap.
        with pytest.raises(FencingAbortError):
            store.renew_lease("rel-job", "m4-pro", c2.job.fencing_token, now=151.0, lease_ttl_sec=30.0)

        # Case B: retry_on_lease_loss=False -> transitions to lease_lost & cascades DAG!
        store.submit_job(
            JobSpec(cmd=["python", "child.py"], depends_on=["rel-job"], on_dep_fail="cancel"),
            job_id="rel-child",
            now=125.0,
        )
        assert store.get_job("rel-child").state == JobState.PENDING

        reaped = store.reap_expired_leases(now=155.0)
        assert [j.job_id for j in reaped] == ["rel-job"]
        assert reaped[0].state == JobState.LEASE_LOST
        assert store.get_job("rel-child").state == JobState.DEP_FAILED

        # Stale worker trying to complete after reap fails with FencingAbortError.
        with pytest.raises(FencingAbortError):
            store.complete_job("rel-job", "m4-pro", c2.job.fencing_token, JobState.SUCCEEDED, 0, now=156.0)

        # Case C: retry_on_lease_loss=True with retries=1 -> requeues once, then lease_lost.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "idem.py"],
                retries=1,
                retry_backoff_sec=0.0,
                retry_on_lease_loss=True,
            ),
            job_id="idem-job",
            now=200.0,
        )
        ic1 = store.claim_next_job("m4-pro", now=201.0, lease_ttl_sec=10.0)
        assert ic1.job is not None and ic1.job.attempts == 1
        reaped2 = store.reap_expired_leases(now=220.0)
        assert reaped2[0].state == JobState.QUEUED  # Requeued since attempts (1) <= retries (1)

        ic2 = store.claim_next_job("m4-pro", now=221.0, lease_ttl_sec=10.0)
        assert ic2.job is not None
        assert ic2.job.attempts == 2
        assert ic2.job.fencing_token > ic1.job.fencing_token

        reaped3 = store.reap_expired_leases(now=240.0)
        assert reaped3[0].state == JobState.LEASE_LOST  # Exhausted retries (2 > 1)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 8. DAG depends_on, Retries, Live tune_job, cancel_job & Disk GC
# ---------------------------------------------------------------------------


def test_dag_unlock_cascade_retries_tune_cancel_and_disk_gc(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "dag.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )

        # Multi-hop DAG: root -> mid -> leaf (cancel), plus run_any (on_dep_fail="run").
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "root.py"], retries=1, retry_backoff_sec=10.0),
            job_id="root",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "mid.py"], depends_on=["root"]),
            job_id="mid",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "leaf.py"], depends_on=["mid"]),
            job_id="leaf",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "cleanup.py"], depends_on=["root"], on_dep_fail="run"
            ),
            job_id="cleanup",
            now=100.0,
        )
        assert store.get_job("mid").state == JobState.PENDING
        assert store.get_job("leaf").state == JobState.PENDING
        assert store.get_job("cleanup").state == JobState.PENDING

        # Attempt 1 of root fails -> requeues with retry_backoff_sec=10.0 (not_before=115.0).
        r1 = store.claim_next_job("m4-pro", now=101.0)
        assert r1.job is not None and r1.job.job_id == "root"
        retried = store.complete_job(
            "root", "m4-pro", r1.job.fencing_token, JobState.FAILED, exit_code=1, now=105.0
        )
        assert retried.state == JobState.QUEUED
        assert retried.not_before == 115.0
        # Not claimable before backoff window elapses.
        assert store.claim_next_job("m4-pro", now=110.0).job is None
        # Dependents still PENDING while root is retrying!
        assert store.get_job("mid").state == JobState.PENDING

        # Attempt 2 of root fails -> terminal FAILED -> cascades DEP_FAILED to mid AND leaf,
        # while cleanup (on_dep_fail="run") unlocks to QUEUED!
        r2 = store.claim_next_job("m4-pro", now=116.0)
        assert r2.job is not None and r2.job.job_id == "root" and r2.job.attempts == 2
        done = store.complete_job(
            "root", "m4-pro", r2.job.fencing_token, JobState.FAILED, exit_code=2, now=120.0
        )
        assert done.state == JobState.FAILED
        assert store.get_job("mid").state == JobState.DEP_FAILED
        assert store.get_job("leaf").state == JobState.DEP_FAILED
        assert store.get_job("cleanup").state == JobState.QUEUED

        # Submitting a child against an already-failed dep immediately sets dep_failed.
        late_child = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "late"], depends_on=["root"]),
            job_id="late-child",
            now=121.0,
        )
        assert late_child.state == JobState.DEP_FAILED

        # Success DAG unlock: ok1 -> ok2.
        store.submit_job(JobSpec.from_profile(Profile.CPU, ["echo", "1"]), job_id="ok1", now=122.0)
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "2"], depends_on=["ok1"]),
            job_id="ok2",
            now=122.0,
        )
        assert store.get_job("ok2").state == JobState.PENDING

        # Live tune_job on pending ok2 works; invalid field/value raises ValidationError.
        tuned = store.tune_job(
            "ok2",
            {
                "priority": -5,
                "est_sec": 30.0,
                "max_wait_sec": 600.0,
                "max_jumps": 2,
                "core_tier": CoreTier.EFF,
                "require": {"min_p_cores": 4},
                "prefer": {"tags": ["lab"]},
                "timeout_sec": 90.0,
            },
            now=123.0,
        )
        assert tuned.priority == -5
        assert tuned.est_sec == 30.0
        assert tuned.max_jumps == 2
        assert tuned.core_tier == CoreTier.EFF
        assert tuned.timeout_sec == 90.0

        with pytest.raises(ValidationError):
            store.tune_job("ok2", {"est_sec": float("nan")})
        with pytest.raises(ValidationError):
            store.tune_job("ok2", {"cmd": ["evil"]})

        # Complete cleanup & ok1 -> ok2 unlocks to QUEUED!
        c_claim = store.claim_next_job("m4-pro", now=125.0)
        assert c_claim.job is not None
        store.complete_job(c_claim.job.job_id, "m4-pro", c_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=126.0)
        ok1_claim = store.claim_next_job("m4-pro", now=127.0)
        assert ok1_claim.job is not None and ok1_claim.job.job_id == "ok1"
        # Cannot tune a running job.
        with pytest.raises(ConflictError):
            store.tune_job("ok1", {"priority": -10})
        store.complete_job("ok1", "m4-pro", ok1_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=128.0)
        assert store.get_job("ok2").state == JobState.QUEUED

        # Submitting a job depending on already-succeeded ok1 starts QUEUED directly.
        already_ok = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "3"], depends_on=["ok1"]),
            job_id="ok3",
            now=129.0,
        )
        assert already_ok.state == JobState.QUEUED

        # cancel_job: running job gets cancel_requested=True on heartbeat; queued cancels immediately.
        ok2_claim = store.claim_next_job("m4-pro", now=130.0)
        assert ok2_claim.job is not None and ok2_claim.job.job_id == "ok2"
        cancelling = store.cancel_job("ok2", now=131.0, reason="user_interrupt")
        assert cancelling.state == JobState.RUNNING
        assert cancelling.cancel_requested is True
        hb = store.renew_lease("ok2", "m4-pro", ok2_claim.job.fencing_token, now=132.0)
        assert hb["cancel_requested"] is True

        cancelled_q = store.cancel_job("ok3", now=133.0)
        assert cancelled_q.state == JobState.CANCELLED

        # Disk GC (K11): protects active jobs/bundles, prunes expired & oldest completed over cap.
        storage = tmp_path / "storage"
        (storage / "logs").mkdir(parents=True)
        (storage / "artifacts" / "root").mkdir(parents=True)
        (storage / "artifacts" / "ok1").mkdir(parents=True)
        (storage / "bundles").mkdir(parents=True)

        # Active job ok2 log + active bundle MUST survive GC.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "b"], sync_mode="bundle", bundle_id="bnd-active"
            ),
            job_id="active-b",
            now=135.0,
        )
        store.record_bundle("bnd-active", "sha-active", 4096, now=10.0)
        store.record_bundle("bnd-old", "sha-old", 4096, now=10.0)

        (storage / "logs" / "ok2.log").write_bytes(b"a" * 4096)
        (storage / "logs" / "root.log").write_bytes(b"r" * 4096)
        (storage / "logs" / "ok1.log").write_bytes(b"o" * 4096)
        (storage / "artifacts" / "root" / "a.bin").write_bytes(b"x" * 4096)
        (storage / "artifacts" / "ok1" / "b.bin").write_bytes(b"y" * 4096)
        (storage / "bundles" / "bnd-active.tar.gz").write_bytes(b"z" * 4096)
        (storage / "bundles" / "bnd-old.tar.gz").write_bytes(b"w" * 4096)

        # Total = 28 KiB (8 KiB protected + 20 KiB completed).
        # Cap at 12 KiB (~0.0117 MiB) with 1-day retention at now = 1000.0 (so retention alone
        # doesn't prune 120s-old items, forcing size-cap oldest-first pruning!).
        gc_res = store.gc_completed_artifacts(
            storage,
            max_total_mib=12.0 / 1024.0,
            retention_days=1.0,
            now=1000.0,
        )
        assert gc_res["deleted_items"] >= 4
        assert gc_res["remaining_bytes"] <= 12 * 1024
        # Active files MUST remain intact!
        assert (storage / "logs" / "ok2.log").exists()
        assert (storage / "bundles" / "bnd-active.tar.gz").exists()
        # Oldest completed bundle & root artifacts pruned first!
        assert not (storage / "bundles" / "bnd-old.tar.gz").exists()
        assert not (storage / "logs" / "root.log").exists()

        # Retention-days pass deletes aged completed logs even when well below max_total_mib.
        (storage / "logs" / "aged.log").write_bytes(b"old")
        os.utime(storage / "logs" / "aged.log", (10.0, 10.0))
        gc_ret = store.gc_completed_artifacts(
            storage,
            max_total_mib=1024.0,
            retention_days=1.0,
            now=200_000.0,
        )
        assert gc_ret["deleted_items"] >= 1
        assert not (storage / "logs" / "aged.log").exists()
        assert (storage / "logs" / "ok2.log").exists()
    finally:
        store.close()


def test_store_crud_fencing_artifacts_and_readonly_status(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "crud.db")
    try:
        # Default seeded queues exist.
        queues = {q.name: q for q in store.list_queues()}
        assert set(queues.keys()) == {"gpu", "cpu", "ane", "mem"}
        assert queues["gpu"].max_concurrent == 1
        assert queues["cpu"].max_concurrent == 4
        assert queues["ane"].max_concurrent == 1
        assert queues["mem"].max_concurrent == 1

        # Upsert & update queue + validation.
        custom = store.upsert_queue(QueueConfig(name="sweep", max_concurrent=2, bopf_max_jumps=3), now=10.0)
        assert custom.max_concurrent == 2
        updated_q = store.update_queue("sweep", {"paused": True, "coexec_cpu_during_gpu_decode": 1}, now=11.0)
        assert updated_q.paused is True
        assert updated_q.coexec_cpu_during_gpu_decode == 1
        with pytest.raises(ValidationError):
            store.update_queue("sweep", {"max_concurrent": 0})

        # Node registration & live config updates.
        node = store.register_node("m4-pro", _m4_pro_caps(), now=10.0)
        assert node.config.max_uma_fraction == 0.78
        upd_node = store.update_node_config(
            "m4-pro",
            {"drain": True, "max_uma_fraction": 0.75, "tags": ["bench-only"]},
        )
        assert upd_node.config.drain is True
        assert upd_node.config.max_uma_fraction == 0.75
        assert "bench-only" in upd_node.all_tags
        store.update_node_config("m4-pro", {"drain": False})
        with pytest.raises(ValidationError):
            store.update_node_config("m4-pro", {"max_uma_fraction": 1.5})

        # Artifact registration + fencing verification + strictly read-only status.
        store.submit_job(JobSpec.from_profile(Profile.GPU, ["python", "g.py"]), job_id="j1", now=10.0)
        claimed = store.claim_next_job("m4-pro", now=11.0, lease_ttl_sec=10.0)
        assert claimed.job is not None
        store.verify_job_fencing("j1", "m4-pro", claimed.job.fencing_token, now=15.0)
        with pytest.raises(FencingAbortError):
            store.verify_job_fencing("j1", "m4-pro", claimed.job.fencing_token, now=25.0)

        with_art = store.add_job_artifact("j1", "m4-pro", claimed.job.fencing_token, "metrics.json", now=15.0)
        assert with_art.artifact_ids == ["metrics.json"]

        # Read-only status after lease expiry MUST NOT mutate job state in SQLite!
        status = store.build_cluster_status(include_why=True, now=500.0)
        assert len(status.jobs) == 1
        assert status.jobs[0].state == JobState.RUNNING
        assert store.get_job("j1").state == JobState.RUNNING
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 9. Regression Tests for Blind Code Reviewer Findings (P0-1 through P2-9)
# ---------------------------------------------------------------------------


def test_p0_1_thread_conn_cleanup_on_exit_and_close_race(tmp_path: Path) -> None:
    """Exited worker threads must release and close their SQLite connections on GC."""
    store = StateStore(tmp_path / "conn_leak.db")
    captured_conns: list[sqlite3.Connection] = []
    cap_lock = threading.Lock()
    try:
        def worker() -> None:
            queues = store.list_queues()
            assert len(queues) >= 3
            holder = getattr(store._local, "holder", None)
            assert holder is not None
            with cap_lock:
                captured_conns.append(holder.conn)

        threads = [threading.Thread(target=worker) for _ in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        del threads
        gc.collect()

        # Only the main thread's connection (<= 1) should remain tracked, NOT 31!
        assert len(store._connections) <= 1
        assert len(captured_conns) == 30
        # Every worker thread's SQLite connection must actually have been closed by finalize.
        for conn in captured_conns:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")
    finally:
        store.close()

    assert len(store._connections) == 0
    with pytest.raises(RuntimeError, match="closed"):
        store.list_queues()

    # Verify close() race: if store closes after _open_connection() and before lock registration,
    # the newly opened connection is closed immediately and RuntimeError is raised.
    store2 = StateStore(tmp_path / "conn_race.db")
    opened_in_race: list[sqlite3.Connection] = []
    orig_open = store2._open_connection

    def racing_open() -> sqlite3.Connection:
        c = orig_open()
        opened_in_race.append(c)
        store2.close()
        return c

    store2._open_connection = racing_open  # type: ignore[method-assign]
    err_holder: list[BaseException] = []

    def racing_worker() -> None:
        try:
            store2.list_queues()
        except BaseException as exc:
            err_holder.append(exc)

    t = threading.Thread(target=racing_worker)
    t.start()
    t.join(timeout=5.0)
    assert len(err_holder) == 1 and isinstance(err_holder[0], RuntimeError)
    assert len(opened_in_race) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened_in_race[0].execute("SELECT 1")
    assert len(store2._connections) == 0


def test_p1_2_stale_strict_reservation_cleared_on_pause_claim_tune_and_not_before(
    tmp_path: Path,
) -> None:
    """Paused gpu queue, sibling claim, tune_job, and future not_before clear strict reservations."""
    store = StateStore(tmp_path / "stale_res.db")
    try:
        store.register_node(
            "m4-a",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        store.register_node(
            "m4-b",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        # c1 running on m4-a; b1 (strict) and c2 (cpu) queued.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c1.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c1",
            now=10.0,
        )
        c1_claim = store.claim_next_job("m4-a", now=11.0)
        assert c1_claim.job is not None and c1_claim.job.job_id == "c1"

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b1.py"], quiesce="strict", mem_gb=8.0),
            job_id="b1",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c2.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c2",
            now=13.0,
        )

        # m4-a reserves b1 for strict drain.
        drain_res = store.claim_next_job("m4-a", now=14.0)
        assert drain_res.needs_strict_drain is True
        assert drain_res.reserved_job_id == "b1"
        assert store.get_node("m4-a").reserved_strict_job_id == "b1"

        # Case 1: Pause gpu queue -> stale strict reservation MUST clear so c2 is admitted immediately!
        store.update_queue("gpu", {"paused": True}, now=15.0)
        c2_claim = store.claim_next_job("m4-a", now=16.0)
        assert c2_claim.job is not None and c2_claim.job.job_id == "c2"
        assert store.get_node("m4-a").reserved_strict_job_id is None

        # Unpause gpu queue, finish c2, re-reserve b1 on m4-a (while c1 still runs).
        store.update_queue("gpu", {"paused": False}, now=17.0)
        store.complete_job("c2", "m4-a", c2_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=18.0)
        drain_res2 = store.claim_next_job("m4-a", now=19.0)
        assert drain_res2.needs_strict_drain is True
        assert store.get_node("m4-a").reserved_strict_job_id == "b1"

        # Case 2: tune_job clears any node reservations pointing at b1.
        store.tune_job("b1", {"priority": -5}, now=20.0)
        assert store.get_node("m4-a").reserved_strict_job_id is None

        # Re-reserve b1 on m4-a, then sibling m4-b claims b1 -> m4-a's reservation MUST clear too!
        drain_res3 = store.claim_next_job("m4-a", now=21.0)
        assert drain_res3.needs_strict_drain is True
        assert store.get_node("m4-a").reserved_strict_job_id == "b1"
        b1_on_b = store.claim_next_job("m4-b", now=22.0)
        assert b1_on_b.job is not None and b1_on_b.job.job_id == "b1"
        assert store.get_node("m4-a").reserved_strict_job_id is None

        # Case 3: Reserved job with not_before > now is treated as stale.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "b2.py"], quiesce="strict", mem_gb=8.0, retries=1, retry_backoff_sec=50.0
            ),
            job_id="b2",
            now=23.0,
        )
        store.complete_job("b1", "m4-b", b1_on_b.job.fencing_token, JobState.SUCCEEDED, 0, now=24.0)
        # m4-a reserves b2 while c1 runs, then m4-b claims & fails b2 -> backoff not_before=76.0.
        assert store.claim_next_job("m4-a", now=25.0).needs_strict_drain is True
        b2_on_b = store.claim_next_job("m4-b", now=25.5)
        assert b2_on_b.job is not None and b2_on_b.job.job_id == "b2"
        store.complete_job("b2", "m4-b", b2_on_b.job.fencing_token, JobState.FAILED, 1, now=26.0)
        assert store.get_job("b2").not_before == 76.0
        # Force a stale reservation on m4-a for b2 and confirm claim_next_job clears it immediately.
        with store._write_tx() as tx:
            tx.execute("UPDATE nodes SET reserved_strict_job_id = 'b2' WHERE node_id = 'm4-a'")
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c3.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c3",
            now=27.0,
        )
        c3_claim = store.claim_next_job("m4-a", now=28.0)
        assert c3_claim.job is not None and c3_claim.job.job_id == "c3"
        assert store.get_node("m4-a").reserved_strict_job_id is None
    finally:
        store.close()


def test_p1_3_release_claim_respects_cancel_requested_and_cascades_dag(tmp_path: Path) -> None:
    """cancel_job + release_claim must transition to CANCELLED and cascade on_dep_fail='cancel'."""
    store = StateStore(tmp_path / "release_cancel.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "parent.py"]),
            job_id="parent",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "child.py"], depends_on=["parent"], on_dep_fail="cancel"
            ),
            job_id="child-cancel",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "cleanup.py"], depends_on=["parent"], on_dep_fail="run"
            ),
            job_id="child-run",
            now=100.0,
        )

        claimed = store.claim_next_job("m4-pro", now=101.0)
        assert claimed.job is not None and claimed.job.job_id == "parent"
        token = claimed.job.fencing_token

        cancelling = store.cancel_job("parent", now=102.0, reason="operator_cancel")
        assert cancelling.state == JobState.RUNNING
        assert cancelling.cancel_requested is True

        released = store.release_claim(
            "parent", "m4-pro", token, reason="external_flock_busy", now=103.0
        )
        assert released.state == JobState.CANCELLED
        assert released.finished_at == 103.0
        assert released.node_id is None
        assert released.lease_expires_at is None
        assert released.fencing_token == token + 1
        assert released.failure_reason == "operator_cancel"

        # Dependents must cascade cleanly instead of staying pending forever.
        assert store.get_job("child-cancel").state == JobState.DEP_FAILED
        assert store.get_job("child-run").state == JobState.QUEUED

        # Old token must remain permanently fenced off.
        with pytest.raises(FencingAbortError):
            store.renew_lease("parent", "m4-pro", token, now=104.0)
    finally:
        store.close()


def test_p1_4_strict_bench_drains_ane_and_gpu_without_livelock(tmp_path: Path) -> None:
    """Urgent exclusive_bench must set needs_strict_drain=True when ane_light or gpu_decode runs."""
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=85.0,
            swap_delta_10s_mib=0.0,
        ),
    )
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "dec.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_ane = JobRecord(
        job_id="ane-running",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.8),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    urgent_bench = JobRecord(
        job_id="bench-urgent",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", priority=-10, mem_gb=8.0),
    )

    # 1) Active gpu_decode (same gpu queue, max_concurrent=1, high managed AGX util):
    #    urgent exclusive_bench MUST request strict drain rather than failing queue_max_concurrent.
    dec_gpu = policy.can_node_admit(node, q_gpu, urgent_bench, [active_gpu])
    assert dec_gpu.admitted is False
    assert dec_gpu.needs_strict_drain is True
    assert dec_gpu.reason == "strict_needs_drain"

    # 2) Active ane_light (low AGX util): urgent exclusive_bench MUST request strict drain!
    node_ane = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=35.0,
            agx_util_pct=0.5,
            swap_delta_10s_mib=0.0,
        ),
    )
    dec_ane = policy.can_node_admit(node_ane, q_gpu, urgent_bench, [active_ane])
    assert dec_ane.admitted is False
    assert dec_ane.needs_strict_drain is True
    assert dec_ane.reason == "strict_needs_drain"

    # 3) End-to-end store test: while ane_light is active, urgent exclusive_bench prevents a
    #    lower-priority gpu_decode from slipping ahead; and while gpu_decode is active, it prevents
    #    ane_light from slipping ahead!
    store = StateStore(tmp_path / "strict_livelock.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        # Start an ane_light job.
        store.submit_job(
            JobSpec.from_profile(Profile.ANE, ["python", "ane1.py"], mem_gb=0.8),
            job_id="ane-1",
            now=10.0,
        )
        ane_claim = store.claim_next_job("m4-pro", now=11.0)
        assert ane_claim.job is not None and ane_claim.job.job_id == "ane-1"

        # Queue both urgent exclusive_bench and lower-priority gpu_decode.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", priority=-10, mem_gb=8.0),
            job_id="bench-1",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "dec.py"], priority=0, mem_gb=6.0),
            job_id="gpu-1",
            now=12.5,
        )

        # Next claim MUST drain for bench-1 instead of letting gpu-1 slip ahead!
        drain1 = store.claim_next_job("m4-pro", now=13.0)
        assert drain1.job is None
        assert drain1.needs_strict_drain is True
        assert drain1.reserved_job_id == "bench-1"

        # Finish ane-1 -> bench-1 is claimed immediately!
        store.complete_job("ane-1", "m4-pro", ane_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=14.0)
        b_claim = store.claim_next_job("m4-pro", now=15.0)
        assert b_claim.job is not None and b_claim.job.job_id == "bench-1"
        store.complete_job("bench-1", "m4-pro", b_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=16.0)

        # Now start gpu-1, queue bench-2 (urgent) and ane-2 (normal): ane-2 MUST NOT slip ahead!
        g_claim = store.claim_next_job("m4-pro", now=17.0)
        assert g_claim.job is not None and g_claim.job.job_id == "gpu-1"
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", priority=-10, mem_gb=8.0),
            job_id="bench-2",
            now=18.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.ANE, ["python", "ane2.py"], priority=0, mem_gb=0.8),
            job_id="ane-2",
            now=18.5,
        )
        drain2 = store.claim_next_job(
            "m4-pro",
            now=19.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=30.0,
                agx_util_pct=92.0,
            ),
        )
        assert drain2.job is None
        assert drain2.needs_strict_drain is True
        assert drain2.reserved_job_id == "bench-2"
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-2"
    finally:
        store.close()


def test_p1_5_selector_validation_rejects_poison_pills_and_scheduler_guards(
    tmp_path: Path,
) -> None:
    """Poison-pill require/prefer values must fail ValidationError at submit/tune and never crash scheduler."""
    store = StateStore(tmp_path / "poison.db")
    try:
        bad_selectors: list[dict[str, object]] = [
            {"min_mem_gb": "32GB"},
            {"min_mem_gb": True},
            {"min_mem_gb": -4.0},
            {"min_mem_gb": float("nan")},
            {"min_p_cores": "8"},
            {"min_p_cores": True},
            {"min_p_cores": 2.5},
            {"min_perf_cores": -1},
            {"min_cpu_cores": "all"},
            {"min_gpu_cores": False},
            {"min_ane_cores": "16"},
            {"has_nax": "false"},
            {"has_eff_cores": 1},
            {"uses_sme2": "yes"},
        ]
        for bad in bad_selectors:
            with pytest.raises(ValidationError):
                store.submit_job(JobSpec(cmd=["echo", "x"], require=bad))
            with pytest.raises(ValidationError):
                store.submit_job(JobSpec(cmd=["echo", "x"], prefer=bad))

        # Valid job submitted cleanly, then poison tune_job MUST fail ValidationError.
        good = store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["echo", "ok"],
                require={"min_mem_gb": 16, "min_p_cores": 4, "uses_sme2": True},
                prefer={"min_mem_gb": 32.0, "has_nax": False},
            ),
            job_id="good-job",
            now=10.0,
        )
        assert good.state == JobState.QUEUED
        with pytest.raises(ValidationError):
            store.tune_job("good-job", {"require": {"min_mem_gb": "32GB"}})
        with pytest.raises(ValidationError):
            store.tune_job("good-job", {"prefer": {"min_mem_gb": "32GB"}})

        # Defense-in-depth: unvalidated JobRecord with bad require/prefer does not crash scheduler.
        policy = BoPFAgedSJFPolicy()
        node = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps())
        unvalidated = JobRecord(
            job_id="raw",
            spec=JobSpec(
                cmd=["echo", "x"],
                require={"min_mem_gb": "32GB"},
                prefer={"min_mem_gb": "not-a-float"},
            ),
        )
        ok, reason = policy.matches_capabilities(node, unvalidated)
        assert ok is False
        assert "invalid_require_min_mem_gb" in reason
        nscore = policy.score_node_for_job(node, unvalidated)
        assert isinstance(nscore.score, float)
    finally:
        store.close()


def test_p1_6_record_bundle_refresh_and_gc_toctou_and_grace_period(tmp_path: Path) -> None:
    """record_bundle re-upload refreshes created_at; GC respects grace period and lock-rechecks bundles."""
    store = StateStore(tmp_path / "gc_safety.db")
    try:
        storage = tmp_path / "storage"
        (storage / "bundles").mkdir(parents=True)
        (storage / "logs").mkdir(parents=True)

        # 1) record_bundle re-upload refreshes created_at so retention GC does not delete it.
        store.record_bundle("bnd-reuse", "sha-v1", 1024, now=10.0)
        assert store.get_bundle("bnd-reuse")["created_at"] == 10.0
        store.record_bundle("bnd-reuse", "sha-v1", 1024, now=200_000.0)
        assert store.get_bundle("bnd-reuse")["created_at"] == 200_000.0
        (storage / "bundles" / "bnd-reuse.tar.gz").write_bytes(b"r" * 1024)

        # 2) Unlinked/unknown log created within the 60s grace period survives GC even over cap.
        fresh_log = storage / "logs" / "inflight-job.log"
        fresh_log.write_bytes(b"f" * 4096)
        os.utime(fresh_log, (199_980.0, 199_980.0))  # 25s old at now=200_005.0 (< 60s grace)

        # 3) Aged unknown log older than 60s grace IS eligible for retention GC.
        stale_log = storage / "logs" / "ancient-orphan.log"
        stale_log.write_bytes(b"s" * 4096)
        os.utime(stale_log, (10.0, 10.0))

        gc1 = store.gc_completed_artifacts(
            storage,
            max_total_mib=1024.0,
            retention_days=1.0,
            now=200_005.0,
        )
        assert (storage / "bundles" / "bnd-reuse.tar.gz").exists()
        assert fresh_log.exists()
        assert not stale_log.exists()
        assert gc1["deleted_items"] == 1

        # 4) Simulated TOCTOU: bundle becomes referenced by a newly submitted active job AFTER
        #    GC's initial SQLite snapshot, BEFORE bundle deletion -> lock re-check MUST save it!
        store.record_bundle("bnd-race", "sha-race", 2048, now=10.0)
        race_path = storage / "bundles" / "bnd-race.tar.gz"
        race_path.write_bytes(b"x" * 2048)

        orig_read = store._read_execute
        injected = False

        def hook_read(sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
            nonlocal injected
            rows = orig_read(sql, params)
            if "FROM bundles" in sql and not injected:
                injected = True
                # Concurrent submit_job links bnd-race right after GC took its DB snapshot!
                store.submit_job(
                    JobSpec.from_profile(
                        Profile.CPU,
                        ["echo", "race"],
                        sync_mode="bundle",
                        bundle_id="bnd-race",
                    ),
                    job_id="race-job",
                    now=200_010.0,
                )
            return rows

        store._read_execute = hook_read  # type: ignore[method-assign]
        gc2 = store.gc_completed_artifacts(
            storage,
            max_total_mib=0.0,
            retention_days=1.0,
            now=200_010.0,
        )
        store._read_execute = orig_read  # type: ignore[method-assign]

        assert race_path.exists()
        assert store.get_bundle("bnd-race")["bundle_id"] == "bnd-race"
        assert str(race_path) not in gc2["deleted_paths"]
    finally:
        store.close()


def test_p1_7_write_tx_commit_busy_retry_and_rollback_unwedges_connection(tmp_path: Path) -> None:
    """Transient COMMIT busy errors retry; unrecoverable COMMIT failure rolls back cleanly."""
    store = StateStore(tmp_path / "commit_tx.db")
    try:
        real_conn = store._get_conn()

        class _ProxyConn:
            def __init__(self, inner: sqlite3.Connection, fail_commits: int, fatal: bool) -> None:
                self._inner = inner
                self._remaining = fail_commits
                self._fatal = fatal
                self.commit_calls = 0

            def execute(self, sql: str, *args: object, **kwargs: object) -> sqlite3.Cursor:
                if sql.strip().upper().startswith("COMMIT"):
                    self.commit_calls += 1
                    if self._remaining > 0:
                        self._remaining -= 1
                        if self._fatal:
                            raise sqlite3.OperationalError("disk I/O error")
                        raise sqlite3.OperationalError("database is locked")
                return self._inner.execute(sql, *args, **kwargs)  # type: ignore[arg-type]

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        # Case 1: Transient busy error twice on COMMIT -> retries and commits cleanly.
        orig_get_conn = store._get_conn
        proxy_retry = _ProxyConn(real_conn, fail_commits=2, fatal=False)
        store._get_conn = lambda: proxy_retry  # type: ignore[method-assign, assignment]
        store.record_bundle("bnd-retry", "sha", 10, now=1.0)
        assert proxy_retry.commit_calls == 3
        assert real_conn.in_transaction is False

        # Case 2: Unrecoverable error on COMMIT -> ROLLBACK runs so conn is NOT wedged!
        proxy_fatal = _ProxyConn(real_conn, fail_commits=1, fatal=True)
        store._get_conn = lambda: proxy_fatal  # type: ignore[method-assign, assignment]
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            store.record_bundle("bnd-fatal", "sha", 10, now=2.0)
        assert real_conn.in_transaction is False

        # Subsequent write on the SAME thread/connection must succeed immediately.
        store._get_conn = orig_get_conn  # type: ignore[method-assign]
        store.record_bundle("bnd-after", "sha", 10, now=3.0)
        assert store.get_bundle("bnd-after")["size_bytes"] == 10
        with pytest.raises(NotFoundError):
            store.get_bundle("bnd-fatal")
    finally:
        store.close()


def test_p2_8_strict_from_dict_bools_validation_errors_and_null_telemetry() -> None:
    """from_dict rejects string bools / bad numbers with ValidationError and handles null telemetry."""
    # String "false" MUST NOT coerce to True via bool("false")!
    with pytest.raises(ValidationError):
        QueueConfig.from_dict({"name": "gpu", "paused": "false"})
    with pytest.raises(ValidationError):
        QueueConfig.from_dict({"name": "gpu", "max_concurrent": "two"})
    with pytest.raises(ValidationError):
        NodeConfig.from_dict({"drain": "false"})
    with pytest.raises(ValidationError):
        NodeConfig.from_dict({"max_uma_fraction": "not-a-float"})
    with pytest.raises(ValidationError):
        NodeConfig.from_dict({"max_log_mib": "huge"})
    with pytest.raises(ValidationError):
        NodeCapabilities.from_dict({"mem_gb": "48GB"})
    with pytest.raises(ValidationError):
        NodeCapabilities.from_dict({"has_nax": "false"})
    with pytest.raises(ValidationError):
        JobRecord.from_dict({"job_id": "j1", "cmd": ["echo"], "fencing_token": "abc"})
    with pytest.raises(ValidationError):
        ClaimResult.from_dict({"needs_strict_drain": "false"})
    with pytest.raises(ValidationError):
        LeaseHeartbeatResult.from_dict({"abort": "false"})
    with pytest.raises(ValidationError):
        LogChunk.from_dict({"offset": "zero"})

    # Explicit JSON null values on optional NodeTelemetry fields coalesce cleanly.
    tel = NodeTelemetry.from_dict(
        {
            "burden_state": None,
            "free_uma_gb": None,
            "swap_used_mib": None,
            "swap_delta_10s_mib": None,
            "vm_pressure": None,
            "thermal_state": None,
            "agx_util_pct": None,
            "gpu_cltm_frac": None,
            "external_contenders": None,
            "external_flock_held": None,
            "active_jobs": None,
            "active_mem_gb": None,
            "active_cpu_cores": None,
            "active_gpu_slots": None,
            "active_ane_slots": None,
            "sampled_at": None,
        }
    )
    assert tel.burden_state == BurdenState.IDLE
    assert tel.free_uma_gb is None
    assert tel.swap_delta_10s_mib == 0.0
    assert tel.vm_pressure == "unknown"
    assert tel.thermal_state == "unknown"
    assert tel.agx_util_pct == 0.0
    assert tel.gpu_cltm_frac == 0.0
    assert tel.external_contenders == 0
    assert tel.external_flock_held is False

    # Scheduler must also guard against directly constructed None telemetry fields.
    policy = BoPFAgedSJFPolicy()
    raw_none_tel = NodeTelemetry(
        free_uma_gb=None,
        swap_delta_10s_mib=None,  # type: ignore[arg-type]
        vm_pressure=None,  # type: ignore[arg-type]
        thermal_state=None,  # type: ignore[arg-type]
        agx_util_pct=None,  # type: ignore[arg-type]
        gpu_cltm_frac=None,  # type: ignore[arg-type]
        external_contenders=None,  # type: ignore[arg-type]
        external_flock_held=None,  # type: ignore[arg-type]
    )
    node = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps(), telemetry=raw_none_tel)
    bench = JobRecord(
        job_id="b1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce="strict", mem_gb=4.0),
    )
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    assert policy.can_node_admit(node, q_gpu, bench, []).admitted is True
    assert isinstance(policy.score_node_for_job(node, bench).score, float)


def test_p2_9_sme2_stale_node_not_before_explain_full_rankings_ttl_and_protocol(
    tmp_path: Path,
) -> None:
    """Verify SME2 matching, stale node blocking, explain_ranking backoff, full queued rankings,
    non-finite lease_ttl_sec rejection, and CoordinatorClient.complete_job receipt annotation.
    """
    policy = BoPFAgedSJFPolicy()
    linux_no_sme2 = NodeRecord(node_id="linux-x64", caps=_linux_cpu_caps())
    m4_with_sme2 = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps())
    sme2_job = JobRecord(
        job_id="sme2-job",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "gemm.py"], require={"uses_sme2": True}),
    )
    ok_linux, reason_linux = policy.matches_capabilities(linux_no_sme2, sme2_job)
    assert ok_linux is False
    assert reason_linux == "node_has_no_sme2"
    assert policy.matches_capabilities(m4_with_sme2, sme2_job)[0] is True

    # Stale node must not be treated as online!
    stale_node = NodeRecord(
        node_id="m4-stale",
        caps=_m4_pro_caps(),
        status="stale",
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    dec_stale = policy.can_node_admit(
        stale_node, QueueConfig(name="cpu", max_concurrent=4), sme2_job, []
    )
    assert dec_stale.admitted is False
    assert dec_stale.reason == "node_stale"

    # Store checks: non-finite lease_ttl_sec, not_before in explain_ranking, full queued rankings.
    store = StateStore(tmp_path / "p2_9.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        for bad_ttl in (0.0, -5.0, float("nan"), float("inf"), float("-inf"), True):
            with pytest.raises(ValidationError):
                store.claim_next_job("m4-pro", now=100.0, lease_ttl_sec=bad_ttl)  # type: ignore[arg-type]

        # Submit an older job that retries with backoff, plus 5 newer jobs; build_cluster_status
        # with limit=2 MUST still include all queued jobs (including oldest!) in rankings!
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "oldest.py"], retries=1, retry_backoff_sec=30.0
            ),
            job_id="j-oldest",
            now=100.0,
        )
        c = store.claim_next_job("m4-pro", now=101.0)
        assert c.job is not None
        for bad_ttl in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValidationError):
                store.renew_lease(
                    "j-oldest", "m4-pro", c.job.fencing_token, now=102.0, lease_ttl_sec=bad_ttl  # type: ignore[arg-type]
                )
        store.complete_job("j-oldest", "m4-pro", c.job.fencing_token, JobState.FAILED, 1, now=105.0)
        assert store.get_job("j-oldest").not_before == 135.0

        for idx in range(5):
            store.submit_job(
                JobSpec.from_profile(Profile.CPU, ["python", f"new{idx}.py"], est_sec=60.0),
                job_id=f"j-new-{idx}",
                now=110.0 + idx,
            )

        status = store.build_cluster_status(include_why=True, limit=2, now=120.0)
        assert len(status.jobs) == 2  # jobs list respects limit=2
        ranked_ids = {r["job_id"] for r in status.rankings}
        assert len(status.rankings) == 6  # rankings includes ALL queued jobs!
        assert "j-oldest" in ranked_ids

        oldest_rank = next(r for r in status.rankings if r["job_id"] == "j-oldest")
        assert oldest_rank["eligible_nodes"] == []
        assert oldest_rank["backoff_remaining_sec"] == 15.0
        assert "not_before_backoff" in oldest_rank["summary"]
        assert oldest_rank["blocked_nodes"][0]["reason"].startswith("not_before_backoff")
    finally:
        store.close()

    # Protocol: CoordinatorClient.complete_job receipt parameter accepts JobReceipt.
    sig = inspect.signature(CoordinatorClient.complete_job)
    receipt_ann = str(sig.parameters["receipt"].annotation)
    assert "JobReceipt" in receipt_ann


def test_strict_admits_when_only_pausable_cpu_jobs_paused_under_reserving_strict(
    tmp_path: Path,
) -> None:
    """Strict bench admits under RESERVING_STRICT + active_jobs==0 when only pausable CPU jobs remain,
    while preserving UMA memory accounting for SIGSTOP'd processes and rejecting non-pausable/GPU/ANE jobs."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    pausable_cpu = JobRecord(
        job_id="cpu-pausable",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "worker.py"],
            mem_gb=4.0,
            pausable=True,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    nonpausable_cpu = JobRecord(
        job_id="cpu-nonpausable",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "critical.py"],
            mem_gb=2.0,
            pausable=False,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "decode.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_ane = JobRecord(
        job_id="ane-running",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.8),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    bench = JobRecord(
        job_id="bench-strict",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
    )

    # 1. Before agent enters RESERVING_STRICT (BUSY_MANAGED, active_jobs=1): still requires strict drain.
    busy_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            active_jobs=1,
        ),
    )
    dec_busy = policy.can_node_admit(busy_node, q_gpu, bench, [pausable_cpu])
    assert dec_busy.admitted is False
    assert dec_busy.needs_strict_drain is True

    # 2. In RESERVING_STRICT but active_jobs=1 (CPU job not yet SIGSTOP'd): still requires strict drain.
    reserving_unpaused = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        reserved_strict_job_id="bench-strict",
        telemetry=NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=30.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            active_jobs=1,
        ),
    )
    dec_unpaused = policy.can_node_admit(reserving_unpaused, q_gpu, bench, [pausable_cpu])
    assert dec_unpaused.admitted is False
    assert dec_unpaused.needs_strict_drain is True

    # 3. In RESERVING_STRICT with active_jobs==0 and ONLY pausable=True CPU jobs: ADMITTED!
    reserving_paused = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        reserved_strict_job_id="bench-strict",
        telemetry=NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=30.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            active_jobs=0,
        ),
    )
    dec_admit = policy.can_node_admit(reserving_paused, q_gpu, bench, [pausable_cpu])
    assert dec_admit.admitted is True
    assert dec_admit.reason == "admitted_strict"

    # 4. Mixed pausable + non-pausable CPU jobs: MUST still drain non-pausable job!
    dec_mixed = policy.can_node_admit(
        reserving_paused, q_gpu, bench, [pausable_cpu, nonpausable_cpu]
    )
    assert dec_mixed.admitted is False
    assert dec_mixed.needs_strict_drain is True

    # 5. Active GPU or ANE alongside pausable CPU: MUST still drain!
    dec_with_gpu = policy.can_node_admit(
        reserving_paused, q_gpu, bench, [pausable_cpu, active_gpu]
    )
    assert dec_with_gpu.admitted is False
    assert dec_with_gpu.needs_strict_drain is True

    dec_with_ane = policy.can_node_admit(
        reserving_paused, q_gpu, bench, [pausable_cpu, active_ane]
    )
    assert dec_with_ane.admitted is False
    assert dec_with_ane.needs_strict_drain is True

    # 6. SIGSTOP'd pausable CPU job STILL counts toward active_mem_gb UMA budget!
    #    m4_pro has 48.0 GB * 0.78 = 37.44 GB max UMA. 31.0 + 8.0 = 39.0 > 37.44 -> rejected!
    heavy_pausable_cpu = JobRecord(
        job_id="cpu-heavy-paused",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "big.py"],
            mem_gb=31.0,
            pausable=True,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    dec_mem = policy.can_node_admit(reserving_paused, q_gpu, bench, [heavy_pausable_cpu])
    assert dec_mem.admitted is False
    assert dec_mem.needs_strict_drain is False
    assert dec_mem.reason.startswith("uma_budget_exceeded")

    # 7. StateStore two-step claim flow: claim 1 sets strict reservation -> claim 2 admits bench
    #    while pausable CPU job remains RUNNING in SQLite.
    store = StateStore(tmp_path / "pausable_strict_store.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu.py"], mem_gb=4.0, pausable=True),
            job_id="cpu-1",
            now=100.0,
        )
        c_cpu = store.claim_next_job("m4-pro", now=101.0)
        assert c_cpu.job is not None and c_cpu.job.job_id == "cpu-1"

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
            job_id="bench-1",
            now=102.0,
        )
        # First claim with BUSY_MANAGED + active_jobs=1 requests strict drain & reserves bench-1.
        c1 = store.claim_next_job(
            "m4-pro",
            now=103.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=32.0,
                active_jobs=1,
            ),
        )
        assert c1.job is None
        assert c1.needs_strict_drain is True
        assert c1.reserved_job_id == "bench-1"

        # Second claim after agent SIGSTOPs cpu-1 (RESERVING_STRICT, active_jobs=0) admits bench-1!
        c2 = store.claim_next_job(
            "m4-pro",
            now=104.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.RESERVING_STRICT,
                free_uma_gb=32.0,
                active_jobs=0,
            ),
        )
        assert c2.job is not None and c2.job.job_id == "bench-1"
        assert c2.needs_strict_drain is False
        assert store.get_job("cpu-1").state == JobState.RUNNING
        assert store.get_job("bench-1").state == JobState.RUNNING

        # 8. P1-2 regression: after bench-1 completes, stale DB telemetry still has
        #    (RESERVING_STRICT, active_jobs=0) with reserved_strict_job_id=None while cpu-1 is
        #    unpaused/running. A second strict bench-2 MUST NOT bypass strict_needs_drain in
        #    either claim_next_job(telemetry=None) or explain_ranking!
        store.complete_job(
            "bench-1",
            "m4-pro",
            int(c2.job.fencing_token),
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=105.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", mem_gb=8.0),
            job_id="bench-2",
            now=106.0,
        )
        st = store.build_cluster_status(include_why=True, now=106.5)
        b2_rank = next(r for r in st.rankings if r["job_id"] == "bench-2")
        assert b2_rank["eligible_nodes"] == []
        assert any(
            b["node_id"] == "m4-pro" and b["needs_strict_drain"] is True
            for b in b2_rank["blocked_nodes"]
        )

        c3 = store.claim_next_job("m4-pro", now=107.0, telemetry=None)
        assert c3.job is None
        assert c3.needs_strict_drain is True
        assert c3.reserved_job_id == "bench-2"

        # 9. P1-2: While m4-pro has reserved_strict_job_id="bench-2", a different strict job
        #    bench-3 is rejected with node_reserved_strict.
        node_reserved_b2 = store.get_node("m4-pro")
        assert node_reserved_b2 is not None and node_reserved_b2.reserved_strict_job_id == "bench-2"
        bench3 = JobRecord(
            job_id="bench-3",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench3.py"], quiesce="strict", mem_gb=8.0),
        )
        dec_other = policy.can_node_admit(node_reserved_b2, q_gpu, bench3, [pausable_cpu])
        assert dec_other.admitted is False
        assert dec_other.reason == "node_reserved_strict"
    finally:
        store.close()

    # 10. P1-1 regression: strict job sharing a queue at max_concurrent with paused pausable CPU
    #     job(s) is admitted on claim2 instead of hitting queue_max_concurrent and thrashing!
    store_shared = StateStore(tmp_path / "pausable_shared_queue.db")
    try:
        store_shared.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=200.0,
        )
        store_shared.upsert_queue(QueueConfig(name="shared-q", max_concurrent=1), now=200.0)
        store_shared.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "cpu.py"],
                queue="shared-q",
                mem_gb=4.0,
                pausable=True,
            ),
            job_id="shared-cpu-1",
            now=200.0,
        )
        c_scpu = store_shared.claim_next_job("m4-pro", now=201.0)
        assert c_scpu.job is not None and c_scpu.job.job_id == "shared-cpu-1"

        store_shared.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "strict_cpu.py"],
                queue="shared-q",
                quiesce=QuiesceMode.STRICT,
                mem_gb=4.0,
            ),
            job_id="shared-strict-1",
            now=202.0,
        )
        c_s1 = store_shared.claim_next_job(
            "m4-pro",
            now=203.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=32.0,
                active_jobs=1,
            ),
        )
        assert c_s1.job is None
        assert c_s1.needs_strict_drain is True
        assert c_s1.reserved_job_id == "shared-strict-1"

        c_s2 = store_shared.claim_next_job(
            "m4-pro",
            now=204.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.RESERVING_STRICT,
                free_uma_gb=32.0,
                active_jobs=0,
            ),
        )
        assert c_s2.job is not None and c_s2.job.job_id == "shared-strict-1"
        assert c_s2.needs_strict_drain is False
    finally:
        store_shared.close()


# ---------------------------------------------------------------------------
# 10. Core Iteration Features (fs-sgkq, fs-tvaw, fs-h6n7, fs-t1ut, fs-hv9y)
# ---------------------------------------------------------------------------


def test_new_profiles_fields_wall_timeout_and_row61_helper() -> None:
    from fast_worker.models import (
        MEM_WORKLOAD_CLASSES,
        NON_PAUSABLE_WORKLOAD_CLASSES,
        compute_valid_row61,
        effective_wall_timeout_sec,
        sanitize_log_line,
    )

    assert WorkloadClass.MEM_HEAVY in MEM_WORKLOAD_CLASSES
    assert WorkloadClass.MEM_HEAVY in NON_PAUSABLE_WORKLOAD_CLASSES

    # mem-heavy and express profile presets.
    mem_spec = JobSpec.from_profile("mem-heavy", ["cargo", "build", "--release"])
    assert mem_spec.queue == "mem"
    assert mem_spec.workload_class == WorkloadClass.MEM_HEAVY
    assert mem_spec.mem_gb == 6.0
    assert mem_spec.min_free_mem_gb == 2.0
    assert mem_spec.min_free_swap_mb == 2048.0
    assert mem_spec.cpu_cores == 2
    assert mem_spec.pausable is False
    assert mem_spec.quiesce == QuiesceMode.NONE

    # Queue <-> WorkloadClass inference for mem queue, and pausable rejection.
    inferred_mem = JobSpec(cmd=["echo", "m"], queue="mem")
    assert inferred_mem.workload_class == WorkloadClass.MEM_HEAVY
    inferred_q = JobSpec(cmd=["echo", "m"], workload_class=WorkloadClass.MEM_HEAVY)
    assert inferred_q.queue == "mem"
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "m"], workload_class=WorkloadClass.MEM_HEAVY, pausable=True).validate()

    express_spec = JobSpec.from_profile("express", ["pytest", "-q", "tests/unit_gpu.py"])
    assert express_spec.queue == "gpu"
    assert express_spec.workload_class == WorkloadClass.GPU_DECODE
    assert express_spec.est_sec == 20.0
    assert express_spec.timeout_sec == 60.0
    assert express_spec.mem_gb == 4.0
    assert express_spec.quiesce == QuiesceMode.NONE
    assert express_spec.pausable is False

    # New JobSpec fields normalization, delegation, and JSON round-trip.
    rich_spec = JobSpec(
        cmd=["python", "eval.py"],
        est_sec=100.0,
        tags=(" eval ", "nightly", "eval", "  ", "m4"),
        dedupe_key="  nightly-eval-01  ",
        unbounded=False,
        stall_timeout_sec=180.0,
        preflight_cmd="git status --short",
        min_free_swap_mb=512.0,
        cow_overlay=True,
        artifact_sync_mode="rsync",
        est_sec_auto=True,
    )
    rich_spec.validate()
    assert rich_spec.tags == ("eval", "nightly", "m4")
    assert rich_spec.dedupe_key == "nightly-eval-01"
    roundtripped_spec = JobSpec.from_dict(json.loads(json.dumps(rich_spec.to_dict())))
    assert roundtripped_spec.to_dict() == rich_spec.to_dict()
    assert roundtripped_spec.tags == ("eval", "nightly", "m4")

    # Validation failures on new JobSpec fields.
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags="not-a-tuple").validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags=tuple(f"t{i}" for i in range(33))).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags=("a" * 65,)).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags=("bad\x00tag",)).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], dedupe_key="k" * 129).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], dedupe_key="bad\nkey").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], unbounded="true").validate()  # type: ignore[arg-type]
    for bad_stall in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "x"], stall_timeout_sec=bad_stall).validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], preflight_cmd="   ").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], preflight_cmd="echo \x00 hi").validate()
    for bad_swap in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "x"], min_free_swap_mb=bad_swap).validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], cow_overlay="yes").validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], artifact_sync_mode="scp").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], est_sec_auto="no").validate()  # type: ignore[arg-type]

    # effective_wall_timeout_sec helper on both JobSpec and JobRecord.
    s_default_short = JobSpec(cmd=["echo", "a"], est_sec=100.0)
    assert effective_wall_timeout_sec(s_default_short) == 700.0  # max(300, 700)
    s_default_long = JobSpec(cmd=["echo", "b"], est_sec=500.0)
    assert effective_wall_timeout_sec(s_default_long) == 1500.0  # max(1500, 1100)
    s_unbounded = JobSpec(cmd=["echo", "c"], est_sec=100.0, unbounded=True)
    assert effective_wall_timeout_sec(s_unbounded) is None
    s_explicit = JobSpec(cmd=["echo", "d"], est_sec=100.0, timeout_sec=45.0, unbounded=True)
    assert effective_wall_timeout_sec(s_explicit) == 45.0

    rec = JobRecord(
        job_id="job-rich",
        spec=rich_spec,
        last_output_at=1234.5,
        last_log_line="\x1b[32mstep 10\x00\x07\t" + ("x" * 300) + "\n",
    )
    assert effective_wall_timeout_sec(rec) == 700.0
    assert rec.tags == ("eval", "nightly", "m4")
    assert rec.dedupe_key == "nightly-eval-01"
    assert rec.stall_timeout_sec == 180.0
    assert rec.preflight_cmd == "git status --short"
    assert rec.min_free_swap_mb == 512.0
    assert rec.cow_overlay is True
    assert rec.artifact_sync_mode == "rsync"
    assert rec.est_sec_auto is True
    assert rec.last_output_at == 1234.5
    assert rec.last_log_line is not None
    assert len(rec.last_log_line) == 240
    assert "\x1b" not in rec.last_log_line
    assert "\x00" not in rec.last_log_line
    assert rec.last_log_line.startswith("step 10 ")
    assert sanitize_log_line(None) is None
    assert JobRecord.from_dict(rec.to_dict()).to_dict() == rec.to_dict()

    # NodeConfig.min_free_swap_mb & NodeTelemetry new fields round-trip.
    cfg = NodeConfig(min_free_swap_mb=2048.0)
    cfg.validate()
    assert NodeConfig.from_dict(cfg.to_dict()).min_free_swap_mb == 2048.0
    NodeConfig(min_free_swap_mb=0.0).validate()
    with pytest.raises(ValidationError):
        NodeConfig(min_free_swap_mb=-10.0).validate()

    tel = NodeTelemetry(swap_free_mib=4096.0, external_flock_holder="pid=4242 python bench.py")
    assert NodeTelemetry.from_dict(tel.to_dict()).to_dict() == tel.to_dict()
    assert NodeTelemetry.from_dict({"swap_free_mib": None, "external_flock_holder": None}).swap_free_mib is None

    # JobReceipt git metadata & compute_valid_row61 helper.
    clean_receipt = JobReceipt(
        job_id="b1",
        state="succeeded",
        exit_code=0,
        swap_delta_mib=0.0,
        agx_util_start_pct=1.2,
        gpu_cltm_frac=0.0,
        quiescence_contenders_start=0,
        git_head="abc123def",
        git_dirty=False,
        valid_row61=True,
    )
    assert JobReceipt.from_dict(clean_receipt.to_dict()).to_dict() == clean_receipt.to_dict()
    assert compute_valid_row61(clean_receipt) is True
    assert compute_valid_row61({"exit_code": 0}) is True
    assert compute_valid_row61(JobReceipt(exit_code=1, state="failed")) is False
    assert compute_valid_row61(JobReceipt(exit_code=None, state="timed_out")) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, state="failed")) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, swap_delta_mib=0.5)) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, quiescence_contenders_start=1)) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, agx_util_start_pct=5.0)) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, gpu_cltm_frac=0.20)) is False
    assert compute_valid_row61({"exit_code": 0, "quiescence_passed": False}) is False
    assert compute_valid_row61({"exit_code": 0, "external_contenders_pre": 2}) is False
    assert compute_valid_row61({"exit_code": 0, "cltm_clamped": True}) is False
    assert compute_valid_row61({"exit_code": 0, "recovery_count_delta": 1}) is False
    assert compute_valid_row61({"exit_code": 0, "agx_util_pre_pct": 6.5}) is False
    assert compute_valid_row61(
        JobReceipt(exit_code=0, extra={"recovery_count_delta": 0, "quiescence_passed": True})
    ) is True


def test_protocol_gc_heartbeat_submit_and_status_etas_roundtrip() -> None:
    assert protocol.ROUTE_GC == "/v1/gc"

    spec = JobSpec.from_profile(
        Profile.MEM_HEAVY,
        ["python", "index.py"],
        tags=("idx", "nightly"),
        dedupe_key="idx-v1",
        stall_timeout_sec=120.0,
        preflight_cmd="true",
        cow_overlay=True,
        artifact_sync_mode="rsync",
        est_sec_auto=True,
    )
    payload = protocol.build_submit_payload(spec)
    assert payload["tags"] == ["idx", "nightly"]
    assert payload["dedupe_key"] == "idx-v1"
    assert payload["min_free_swap_mb"] == 2048.0
    assert payload["cow_overlay"] is True
    assert payload["artifact_sync_mode"] == "rsync"
    assert payload["est_sec_auto"] is True

    rec = JobRecord(job_id="job-1", spec=spec)
    sub_res = protocol.SubmitJobResult(job=rec, deduped=True)
    assert protocol.SubmitJobResult.from_dict(sub_res.to_dict()).to_dict() == sub_res.to_dict()
    # Backward-compatible flattened JobRecord parsing.
    flat_parsed = protocol.SubmitJobResult.from_dict(rec.to_dict())
    assert flat_parsed.job.job_id == "job-1"
    assert flat_parsed.deduped is False

    hb = protocol.JobHeartbeatPayload(
        node_id="m4-pro",
        fencing_token=3,
        lease_ttl_sec=45.0,
        last_output_at=500.25,
        last_log_line="\x1b[31mepoch 4\n",
    )
    hb_rt = protocol.JobHeartbeatPayload.from_dict(hb.to_dict())
    assert hb_rt.last_output_at == 500.25
    assert hb_rt.last_log_line == "epoch 4"
    with pytest.raises(ValidationError):
        protocol.JobHeartbeatPayload.from_dict({"node_id": "m4", "fencing_token": 1, "lease_ttl_sec": 0})

    gc_req = protocol.GcRequest(older_than_sec=3600.0, dry_run=True)
    assert protocol.GcRequest.from_dict(gc_req.to_dict()).to_dict() == gc_req.to_dict()
    with pytest.raises(ValidationError):
        protocol.GcRequest.from_dict({"older_than_sec": -1.0})

    gc_res = protocol.GcResult(
        dry_run=False,
        older_than_sec=3600.0,
        pruned_jobs=2,
        pruned_job_ids=["j1", "j2"],
        removed_files=3,
        freed_bytes=8192,
    )
    assert protocol.GcResult.from_dict(gc_res.to_dict()).to_dict() == gc_res.to_dict()

    status = ClusterStatus(
        server_time=100.0,
        etas={"job-1": {"start_eta_sec": 10.0, "done_eta_sec": 70.0, "overrun_sec": 0.0}},
    )
    assert ClusterStatus.from_dict(status.to_dict()).to_dict() == status.to_dict()
    # Legacy status dict without etas key defaults to {}.
    legacy_status = ClusterStatus.from_dict({"nodes": [], "queues": [], "jobs": [], "server_time": 5.0})
    assert legacy_status.etas == {}


def test_cross_priority_starvation_promotion_beats_prio0_and_yields_to_urgent(
    tmp_path: Path,
) -> None:
    """Starved priority >= 1 job promotes to effective_priority=0, beats new prio=0, yields to prio<0."""
    store = StateStore(tmp_path / "cross_prio.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=0.0,
        )
        # Submit a priority=1 job at t=0 with max_jumps=4.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "low.py"], priority=1, est_sec=60.0, max_jumps=4
            ),
            job_id="p1-waiter",
            now=0.0,
        )
        # Four priority=0 jobs arrive later and jump ahead of p1-waiter.
        for idx in range(4):
            t = 10.0 + idx * 5.0
            store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"p0_{idx}.py"], priority=0, est_sec=10.0),
                job_id=f"p0-{idx}",
                now=t,
            )
            claimed = store.claim_next_job("m4-pro", now=t + 1.0)
            assert claimed.job is not None and claimed.job.job_id == f"p0-{idx}"
            store.complete_job(
                claimed.job.job_id,
                "m4-pro",
                claimed.job.fencing_token,
                JobState.SUCCEEDED,
                0,
                now=t + 2.0,
            )

        assert store.get_job("p1-waiter").jumps_suffered == 4

        # Check score_job & explain_ranking: raw priority stays 1, effective_priority is 0!
        policy = BoPFAgedSJFPolicy()
        q_gpu = store.get_queue("gpu")
        p1_score = policy.score_job(store.get_job("p1-waiter"), q_gpu, now=50.0)
        assert p1_score.starvation_promoted is True
        assert p1_score.promotion_reason == "max_jumps"
        assert p1_score.priority == 1
        assert p1_score.effective_priority == 0
        assert p1_score.sort_key == (0, 0, 0.0, 0.0, "p1-waiter")

        # Submit a brand-new priority=0 job AND an urgent priority=-1 job.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "p0_new.py"], priority=0, est_sec=5.0),
            job_id="p0-new",
            now=50.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent.py"], priority=-1, est_sec=200.0),
            job_id="urgent-neg1",
            now=51.0,
        )

        status = store.build_cluster_status(include_why=True, now=52.0)
        assert [r["job_id"] for r in status.rankings] == ["urgent-neg1", "p1-waiter", "p0-new"]
        p1_rank = next(r for r in status.rankings if r["job_id"] == "p1-waiter")
        assert p1_rank["priority"] == 1
        assert p1_rank["effective_priority"] == 0

        # Claim order MUST be: urgent (-1) -> starved p1-waiter (eff 0) -> fresh p0-new (0).
        order: list[str] = []
        for step in range(3):
            c = store.claim_next_job("m4-pro", now=55.0 + step)
            assert c.job is not None
            order.append(c.job.job_id)
            store.complete_job(
                c.job.job_id, "m4-pro", c.job.fencing_token, JobState.SUCCEEDED, 0, now=55.5 + step
            )
        assert order == ["urgent-neg1", "p1-waiter", "p0-new"]
    finally:
        store.close()


def test_swap_delta_decoupling_for_normal_gpu_and_free_swap_floor() -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_mem = QueueConfig(name="mem", max_concurrent=1)

    normal_gpu = JobRecord(
        job_id="g-norm",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=6.0, min_free_mem_gb=4.0),
    )
    express_gpu = JobRecord(
        job_id="g-exp",
        spec=JobSpec.from_profile(Profile.EXPRESS, ["pytest", "gpu_unit.py"]),
    )
    urgent_gpu = JobRecord(
        job_id="g-urg",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "u.py"], priority=-10, mem_gb=6.0),
    )
    strict_bench = JobRecord(
        job_id="b-strict",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
    )
    cpu_job = JobRecord(
        job_id="c-1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=2.0),
    )
    mem_job = JobRecord(
        job_id="m-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
    )

    # 1) Pure swap_delta spike (with healthy VM/thermal/CLTM/UMA/free_swap):
    #    allows normal non-strict GPU (both IDLE and swap-driven PRESSURED),
    #    while blocking strict bench, CPU, and MEM_HEAVY!
    for state in (BurdenState.IDLE, BurdenState.PRESSURED):
        swap_spike_node = NodeRecord(
            node_id="m4",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=state,
                free_uma_gb=30.0,
                swap_delta_10s_mib=256.0,
                swap_free_mib=4096.0,
                vm_pressure="normal",
                thermal_state="nominal",
                gpu_cltm_frac=0.0,
            ),
        )
        assert policy.can_node_admit(swap_spike_node, q_gpu, normal_gpu, []).admitted is True
        assert policy.can_node_admit(swap_spike_node, q_gpu, express_gpu, []).admitted is True
        assert policy.can_node_admit(swap_spike_node, q_gpu, strict_bench, []).admitted is False
        assert policy.can_node_admit(swap_spike_node, q_cpu, cpu_job, []).admitted is False
        assert policy.can_node_admit(swap_spike_node, q_mem, mem_job, []).admitted is False

    # 2) Swap spike PLUS vm_pressure="warn" or thermal="serious" or CLTM clamp still blocks normal GPU.
    warn_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_delta_10s_mib=256.0,
            swap_free_mib=4096.0,
            vm_pressure="warn",
        ),
    )
    assert policy.can_node_admit(warn_node, q_gpu, normal_gpu, []).admitted is False

    # 3) Critical VM pressure & critical thermal still hard-block even urgent GPU jobs.
    crit_vm = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=30.0, vm_pressure="critical", swap_free_mib=4096.0),
    )
    crit_therm = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=30.0, thermal_state="critical", swap_free_mib=4096.0),
    )
    assert policy.can_node_admit(crit_vm, q_gpu, urgent_gpu, []).admitted is False
    assert policy.can_node_admit(crit_therm, q_gpu, urgent_gpu, []).admitted is False

    # 4) Free-swap floor: blocks when swap_free_mib < max(cfg.min_free_swap_mb, job.min_free_swap_mb),
    #    fail-open when swap_free_mib is None, and respects 0.0 disable on node config.
    low_swap_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=512.0),
    )
    dec_low = policy.can_node_admit(low_swap_node, q_gpu, normal_gpu, [])
    assert dec_low.admitted is False
    assert dec_low.reason == "pressured_backpressure:low_free_swap(512.0<1024.0)"
    dec_urg_low = policy.can_node_admit(low_swap_node, q_gpu, urgent_gpu, [])
    assert dec_urg_low.admitted is False
    assert dec_urg_low.reason == "low_free_swap(512.0<1024.0)"
    assert policy.can_node_admit(low_swap_node, q_mem, mem_job, []).admitted is False

    # Node floor=0.0 disables node gate for general GPU, but mem-heavy job floor (2048 MiB) still applies.
    no_node_floor = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=0.0),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=1500.0),
    )
    assert policy.can_node_admit(no_node_floor, q_gpu, normal_gpu, []).admitted is True
    dec_mem_swap = policy.can_node_admit(no_node_floor, q_mem, mem_job, [])
    assert dec_mem_swap.admitted is False
    assert "low_free_swap(1500.0<2048.0)" == dec_mem_swap.reason

    # Fail-open when swap_free_mib is None.
    unknown_swap = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=None),
    )
    assert policy.can_node_admit(unknown_swap, q_gpu, normal_gpu, []).admitted is True
    assert policy.can_node_admit(unknown_swap, q_mem, mem_job, []).admitted is True


def test_mem_heavy_queue_admission_flock_independence_and_strict_drain() -> None:
    policy = BoPFAgedSJFPolicy()
    q_mem = QueueConfig(name="mem", max_concurrent=1)
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    mem1 = JobRecord(
        job_id="mem-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
    )
    mem1_running = JobRecord(
        job_id="mem-run",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
        state=JobState.RUNNING,
        node_id="m4",
    )
    bench = JobRecord(
        job_id="bench-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
    )
    active_bench = JobRecord(
        job_id="bench-run",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
        state=JobState.RUNNING,
        node_id="m4",
    )

    # 1) External GPU flock does NOT block mem_heavy!
    flock_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            swap_free_mib=4096.0,
            external_flock_held=True,
        ),
    )
    dec_flock = policy.can_node_admit(flock_node, q_mem, mem1, [])
    assert dec_flock.admitted is True
    assert dec_flock.reason == "admitted_mem_heavy"

    # 2) Runs on CPU-only Linux node (no GPU/ANE required).
    linux_node = NodeRecord(
        node_id="linux",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(free_uma_gb=12.0, swap_free_mib=4096.0),
    )
    assert policy.can_node_admit(linux_node, q_mem, mem1, []).admitted is True

    # 3) mem_heavy respects queue.max_concurrent (default 1, raisable to N while UMA & cores fit; fs-b2am).
    idle_m4 = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=4096.0),
    )
    dec_default_busy = policy.can_node_admit(idle_m4, q_mem, mem1, [mem1_running])
    assert dec_default_busy.admitted is False
    assert dec_default_busy.reason == "queue_max_concurrent(1/1)"

    q_mem_2 = QueueConfig(name="mem", max_concurrent=2)
    dec_raised = policy.can_node_admit(idle_m4, q_mem_2, mem1, [mem1_running])
    assert dec_raised.admitted is True
    assert dec_raised.reason == "admitted_mem_heavy"

    # 4) Active exclusive_bench blocks mem_heavy; incoming exclusive_bench drains active mem_heavy!
    assert policy.can_node_admit(idle_m4, q_mem, mem1, [active_bench]).admitted is False
    dec_drain = policy.can_node_admit(idle_m4, q_gpu, bench, [mem1_running])
    assert dec_drain.admitted is False
    assert dec_drain.needs_strict_drain is True


def test_estimate_queue_etas_running_overrun_multi_slot_and_status_integration(
    tmp_path: Path,
) -> None:
    from fast_worker.scheduler import estimate_queue_etas

    m4 = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    linux = NodeRecord(
        node_id="linux",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(free_uma_gb=12.0),
    )
    queues = {
        "gpu": QueueConfig(name="gpu", max_concurrent=1),
        "cpu": QueueConfig(name="cpu", max_concurrent=2),
    }

    # GPU queue: 1 running job (est=100, elapsed=40 -> rem=60), 2 queued (est=20, est=50).
    # Note linux has no GPU so effective GPU slots == 1!
    g_run = JobRecord(
        job_id="g-run",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "r.py"], est_sec=100.0),
        state=JobState.RUNNING,
        started_at=1000.0,
        enqueued_at=990.0,
        node_id="m4-pro",
    )
    g_q1 = JobRecord(
        job_id="g-q1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "q1.py"], est_sec=20.0),
        state=JobState.QUEUED,
        enqueued_at=1010.0,
    )
    g_q2 = JobRecord(
        job_id="g-q2",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "q2.py"], est_sec=50.0),
        state=JobState.QUEUED,
        enqueued_at=1015.0,
    )
    # Overrunning CPU job (est=30, elapsed=50 -> rem=0, overrun=20) on single-node 2-slot CPU queue.
    c_run = JobRecord(
        job_id="c-run",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=30.0),
        state=JobState.RUNNING,
        started_at=990.0,
        enqueued_at=980.0,
        node_id="m4-pro",
    )
    c_q1 = JobRecord(
        job_id="c-q1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=25.0),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    c_q2 = JobRecord(
        job_id="c-q2",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=40.0),
        state=JobState.QUEUED,
        enqueued_at=1005.0,
    )
    c_q3 = JobRecord(
        job_id="c-q3",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=15.0),
        state=JobState.QUEUED,
        enqueued_at=1010.0,
    )

    etas = estimate_queue_etas(
        [g_run, g_q1, g_q2, c_run, c_q1, c_q2, c_q3],
        queues,
        [m4, linux],
        now=1040.0,
    )
    assert etas["g-run"] == {"start_eta_sec": 0.0, "done_eta_sec": 60.0, "overrun_sec": 0.0}
    assert etas["g-q1"] == {"start_eta_sec": 60.0, "done_eta_sec": 80.0, "overrun_sec": 0.0}
    assert etas["g-q2"] == {"start_eta_sec": 80.0, "done_eta_sec": 130.0, "overrun_sec": 0.0}
    assert etas["c-run"] == {"start_eta_sec": 0.0, "done_eta_sec": 0.0, "overrun_sec": 20.0}

    # Verify single-node 2-slot CPU queue fills slots in parallel monotonically.
    etas_cpu_single = estimate_queue_etas(
        [c_run, c_q1, c_q2, c_q3],
        {"cpu": QueueConfig(name="cpu", max_concurrent=2)},
        [m4],
        now=1040.0,
    )
    # 2 slots both at 0.0 (c_run has rem=0.0, 2nd slot idle=0.0):
    # c_q3 (15s) -> start 0, done 15; c_q1 (25s) -> start 0, done 25; c_q2 (40s) -> start 15, done 55!
    assert etas_cpu_single["c-q3"] == {"start_eta_sec": 0.0, "done_eta_sec": 15.0, "overrun_sec": 0.0}
    assert etas_cpu_single["c-q1"] == {"start_eta_sec": 0.0, "done_eta_sec": 25.0, "overrun_sec": 0.0}
    assert etas_cpu_single["c-q2"] == {"start_eta_sec": 15.0, "done_eta_sec": 55.0, "overrun_sec": 0.0}

    # Verify StateStore.build_cluster_status populates status.etas cleanly.
    store = StateStore(tmp_path / "eta_status.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "a.py"], est_sec=60.0),
            job_id="a",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "b.py"], est_sec=30.0),
            job_id="b",
            now=101.0,
        )
        c = store.claim_next_job("m4-pro", now=102.0)
        assert c.job is not None and c.job.job_id == "b"  # shorter est_sec=30 claimed first
        st = store.build_cluster_status(now=112.0)
        assert st.etas["b"] == {"start_eta_sec": 0.0, "done_eta_sec": 20.0, "overrun_sec": 0.0}
        assert st.etas["a"] == {"start_eta_sec": 20.0, "done_eta_sec": 80.0, "overrun_sec": 0.0}
    finally:
        store.close()


def test_store_migration_dedupe_auto_calibration_tags_liveness_and_gc(tmp_path: Path) -> None:
    # 1. Idempotent schema migration on a pre-existing legacy SQLite DB (missing new columns & mem queue).
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript(
            """
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'online',
                caps_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                registered_at REAL NOT NULL,
                last_heartbeat_at REAL NOT NULL,
                reserved_strict_job_id TEXT
            );
            CREATE TABLE queues (
                name TEXT PRIMARY KEY,
                paused INTEGER NOT NULL DEFAULT 0,
                max_concurrent INTEGER NOT NULL DEFAULT 1,
                aging_half_life_sec REAL NOT NULL DEFAULT 600.0,
                bopf_max_jumps INTEGER NOT NULL DEFAULT 4,
                default_quiesce TEXT NOT NULL DEFAULT 'none',
                default_core_tier TEXT NOT NULL DEFAULT 'auto',
                coexec_cpu_during_gpu_decode INTEGER NOT NULL DEFAULT 0,
                coexec_cpu_during_gpu_prefill INTEGER NOT NULL DEFAULT 2,
                coexec_ane_light_during_gpu INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL
            );
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                queue TEXT NOT NULL,
                state TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 0,
                est_sec REAL NOT NULL DEFAULT 120.0,
                max_wait_sec REAL NOT NULL DEFAULT 1800.0,
                max_jumps INTEGER NOT NULL DEFAULT 4,
                workload_class TEXT NOT NULL,
                spec_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                enqueued_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                not_before REAL,
                node_id TEXT,
                fencing_token INTEGER NOT NULL DEFAULT 0,
                lease_expires_at REAL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                jumps_suffered INTEGER NOT NULL DEFAULT 0,
                exit_code INTEGER,
                failure_reason TEXT,
                receipt_json TEXT,
                artifact_ids_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        legacy_spec = json.dumps({"cmd": ["echo", "legacy"], "queue": "cpu"})
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, queue, state, workload_class, spec_json, created_at, enqueued_at
            ) VALUES ('legacy-1', 'cpu', 'succeeded', 'cpu_compute', ?, 10.0, 10.0)
            """,
            (legacy_spec,),
        )
        conn.commit()
    finally:
        conn.close()

    migrated = StateStore(legacy_db)
    try:
        assert migrated.get_job("legacy-1").job_id == "legacy-1"
        assert "mem" in {q.name for q in migrated.list_queues()}
        cols = {
            r[1]
            for r in sqlite3.connect(str(legacy_db)).execute("PRAGMA table_info(jobs)").fetchall()
        }
        assert {"dedupe_key", "tags_json", "last_output_at", "last_log_line"} <= cols
    finally:
        migrated.close()
    # Re-opening migrated DB must be completely idempotent.
    migrated2 = StateStore(legacy_db)
    migrated2.close()

    # 2. Dedupe key, auto-calibration, tags, liveness, and gc_terminal_jobs.
    store = StateStore(tmp_path / "iter_core.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.register_node(
            "base-m5",
            _base_m5_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0),
            now=100.0,
        )

        # Idempotent submit_job_with_dedupe across QUEUED -> RUNNING -> terminal.
        j1, dedup1 = store.submit_job_with_dedupe(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "1"], dedupe_key="nightly-1", tags=("eval", "m4")
            ),
            job_id="ded-1",
            now=100.0,
        )
        assert dedup1 is False
        assert j1.job_id == "ded-1"

        j1_dup, dedup2 = store.submit_job_with_dedupe(
            JobSpec.from_profile(Profile.CPU, ["echo", "1-again"], dedupe_key="nightly-1"),
            job_id="ded-2",
            now=101.0,
        )
        assert dedup2 is True
        assert j1_dup.job_id == "ded-1"

        # Claim -> RUNNING -> still dedupes, plus test live liveness persistence!
        claimed = store.claim_next_job("m4-pro", now=102.0)
        assert claimed.job is not None and claimed.job.job_id == "ded-1"
        assert store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "dup"], dedupe_key="nightly-1"), now=103.0
        ).job_id == "ded-1"

        # Live liveness via update_job_liveness & renew_lease.
        assert store.update_job_liveness(
            "ded-1",
            claimed.job.fencing_token,
            last_output_at=105.0,
            last_log_line="\x1b[33mloss=0.42\x00\n",
        ) is True
        assert store.update_job_liveness("ded-1", claimed.job.fencing_token + 99, last_output_at=106.0) is False
        assert store.update_job_liveness("missing-job", 1, last_output_at=106.0) is False
        live = store.get_job("ded-1")
        assert live.last_output_at == 105.0
        assert live.last_log_line == "loss=0.42"

        hb = store.renew_lease(
            "ded-1",
            "m4-pro",
            claimed.job.fencing_token,
            now=110.0,
            lease_ttl_sec=30.0,
            last_output_at=109.5,
            last_log_line="step 2 " + ("z" * 300),
        )
        assert hb == {"abort": False, "cancel_requested": False, "lease_expires_at": 140.0}
        live2 = store.get_job("ded-1")
        assert live2.last_output_at == 109.5
        assert live2.last_log_line is not None and len(live2.last_log_line) == 240

        store.complete_job(
            "ded-1", "m4-pro", claimed.job.fencing_token, JobState.SUCCEEDED, 0, now=120.0
        )

        # Once terminal, same dedupe_key submits a fresh job!
        j2, dedup3 = store.submit_job_with_dedupe(
            JobSpec.from_profile(Profile.CPU, ["echo", "2"], dedupe_key="nightly-1", tags=("eval",)),
            job_id="ded-new",
            now=125.0,
        )
        assert dedup3 is False
        assert j2.job_id == "ded-new"
        store.cancel_job("ded-new", now=126.0)

        # Tag filtering on list_jobs (with limit applied AFTER tag filtering).
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "other"], tags=("other",)),
            job_id="tag-other",
            now=130.0,
        )
        eval_jobs = store.list_jobs(tag="eval", limit=10)
        assert {j.job_id for j in eval_jobs} == {"ded-1", "ded-new"}
        assert len(store.list_jobs(tag="eval", limit=1)) == 1
        assert [j.job_id for j in store.list_jobs(tag="m4")] == ["ded-1"]

        # Historical duration auto-calibration (per-chip when >= 2 samples, fallback to all chips).
        assert store.estimate_duration_from_history("bench-cal") is None
        for idx, dur in enumerate((40.0, 50.0, 60.0)):
            jid = f"cal-m4-{idx}"
            store.submit_job(
                JobSpec.from_profile(
                    Profile.GPU,
                    ["python", "cal.py"],
                    label="bench-cal",
                    priority=-5,
                    require={"chip_family": "m4_pro"},
                ),
                job_id=jid,
                now=200.0 + idx * 100.0,
            )
            cl = store.claim_next_job("m4-pro", now=200.0 + idx * 100.0)
            assert cl.job is not None and cl.job.job_id == jid
            store.complete_job(
                jid, "m4-pro", cl.job.fencing_token, JobState.SUCCEEDED, 0, now=200.0 + idx * 100.0 + dur
            )
        for idx, dur in enumerate((100.0, 120.0)):
            jid = f"cal-m5-{idx}"
            store.submit_job(
                JobSpec.from_profile(
                    Profile.GPU,
                    ["python", "cal.py"],
                    label="bench-cal",
                    priority=-5,
                    require={"chip_family": "m5"},
                ),
                job_id=jid,
                now=600.0 + idx * 200.0,
            )
            cl = store.claim_next_job("base-m5", now=600.0 + idx * 200.0)
            assert cl.job is not None and cl.job.job_id == jid
            store.complete_job(
                jid, "base-m5", cl.job.fencing_token, JobState.SUCCEEDED, 0, now=600.0 + idx * 200.0 + dur
            )

        assert store.estimate_duration_from_history("bench-cal", chip_family="m4_pro") == 50.0
        assert store.estimate_duration_from_history("bench-cal", chip_family="m5") == 110.0
        # Unknown chip (<2 samples) falls back to all-chip median across [40, 50, 60, 100, 120] = 60.0.
        assert store.estimate_duration_from_history("bench-cal", chip_family="m5_max") == 60.0

        auto_job = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "cal.py"],
                label="bench-cal",
                require={"chip_family": "m4_pro"},
                est_sec=120.0,
                est_sec_auto=True,
            ),
            job_id="auto-cal-job",
            now=1000.0,
        )
        assert auto_job.est_sec == 50.0
        manual_job = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "cal.py"],
                label="bench-cal",
                require={"chip_family": "m4_pro"},
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="manual-cal-job",
            now=1001.0,
        )
        assert manual_job.est_sec == 120.0

        # 3. gc_terminal_jobs: dry_run, active dependent protection, bundle ref protection, symlink safety.
        state_dir = tmp_path / "state"
        outside_file = tmp_path / "outside_secret.txt"
        outside_file.write_text("do not delete")
        (state_dir / "logs").mkdir(parents=True)
        (state_dir / "artifacts" / "ded-1").mkdir(parents=True)
        (state_dir / "bundles").mkdir(parents=True)

        # Create an old terminal job WITH an active dependent -> MUST NOT be pruned!
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "dep-parent"], sync_mode="bundle", bundle_id="bnd-shared"
            ),
            job_id="old-parent",
            now=50.0,
        )
        store.record_bundle("bnd-shared", "sha-s", 128, now=50.0)
        store.record_bundle("bnd-orphan", "sha-o", 256, now=50.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "orphan-b"], sync_mode="bundle", bundle_id="bnd-orphan"
            ),
            job_id="old-orphan",
            now=50.0,
        )
        # Complete old-parent and old-orphan at t=60.0.
        for target_id in ("old-parent", "old-orphan"):
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET state = 'succeeded', finished_at = 60.0 WHERE job_id = ?",
                    (target_id,),
                )
        # Attach an active child depending on old-parent!
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "child"], depends_on=["old-parent"]),
            job_id="active-child",
            now=70.0,
        )
        assert store.get_job("active-child").state == JobState.QUEUED

        # Stage state_dir files + an escaping symlink inside logs for old-orphan.
        (state_dir / "logs" / "ded-1.log").write_bytes(b"a" * 100)
        (state_dir / "artifacts" / "ded-1" / "out.json").write_bytes(b"b" * 200)
        (state_dir / "bundles" / "bnd-orphan.tar.gz").write_bytes(b"c" * 256)
        (state_dir / "bundles" / "bnd-shared.tar.gz").write_bytes(b"d" * 128)
        (state_dir / "logs" / "old-parent.log").write_bytes(b"p" * 64)
        (state_dir / "logs" / "old-orphan.log").symlink_to(outside_file)

        # Cutoff at now=1100.0, older_than_sec=800.0 -> cutoff=300.0.
        # Eligible: old-orphan (60), ded-1 (120), ded-new (126), cal-m4-0 (240).
        # Protected: old-parent (has active-child dependent), cal-m4-1..2 (>=350), all active jobs.
        dry = store.gc_terminal_jobs(800.0, state_dir=state_dir, dry_run=True, now=1100.0)
        assert dry["dry_run"] is True
        assert dry["older_than_sec"] == 800.0
        assert "old-orphan" in dry["pruned_job_ids"]
        assert "ded-1" in dry["pruned_job_ids"]
        assert "old-parent" not in dry["pruned_job_ids"]
        assert "active-child" not in dry["pruned_job_ids"]
        assert "tag-other" not in dry["pruned_job_ids"]
        assert dry["removed_files"] == 3  # ded-1.log, ded-1/out.json, bnd-orphan.tar.gz (symlink skipped)
        assert dry["freed_bytes"] == 100 + 200 + 256
        # Dry run MUST NOT mutate DB or disk!
        assert store.get_job("ded-1").job_id == "ded-1"
        assert (state_dir / "logs" / "ded-1.log").exists()
        assert outside_file.exists()

        real = store.gc_terminal_jobs(800.0, state_dir=state_dir, dry_run=False, now=1100.0)
        assert real["dry_run"] is False
        assert real["pruned_jobs"] == dry["pruned_jobs"]
        assert real["pruned_job_ids"] == dry["pruned_job_ids"]
        assert real["removed_files"] == 3
        assert real["freed_bytes"] == 556
        with pytest.raises(NotFoundError):
            store.get_job("ded-1")
        with pytest.raises(NotFoundError):
            store.get_job("old-orphan")
        with pytest.raises(NotFoundError):
            store.get_bundle("bnd-orphan")
        # Protected rows & files & outside symlink target MUST survive!
        assert store.get_job("old-parent").job_id == "old-parent"
        assert store.get_job("active-child").job_id == "active-child"
        assert store.get_bundle("bnd-shared")["bundle_id"] == "bnd-shared"
        assert (state_dir / "logs" / "old-parent.log").exists()
        assert (state_dir / "bundles" / "bnd-shared.tar.gz").exists()
        assert not (state_dir / "logs" / "ded-1.log").exists()
        assert not (state_dir / "artifacts" / "ded-1").exists()
        assert not (state_dir / "bundles" / "bnd-orphan.tar.gz").exists()
        assert outside_file.exists()
        assert outside_file.read_text() == "do not delete"
    finally:
        store.close()


def test_fs_xa00_specific_pressure_reasons_not_shadowed_by_burden_pressured() -> None:
    """fs-xa00: specific pressure triggers must not be hidden behind generic burden_pressured."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    bench = JobRecord(
        job_id="b-xa00",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=120.0),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    gpu_job = JobRecord(
        job_id="g-xa00",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], est_sec=120.0),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )

    # 1. PRESSURED + gpu_cltm_frac=1.0 > 0.15 must report cltm_clamped (not burden_pressured).
    node_cltm = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=14.4,
            thermal_state="fair",
            vm_pressure="normal",
            gpu_cltm_frac=1.0,
            external_flock_held=False,
        ),
    )
    dec_cltm = policy.can_node_admit(node_cltm, q_gpu, bench, [])
    assert dec_cltm.admitted is False
    assert dec_cltm.reason == "pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 1b. Same CLTM clamp alongside external_flock_held surfaces BOTH causes in status --why!
    node_cltm_flock = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=14.4,
            thermal_state="fair",
            vm_pressure="normal",
            gpu_cltm_frac=1.0,
            external_flock_held=True,
        ),
    )
    dec_both = policy.can_node_admit(node_cltm_flock, q_gpu, bench, [])
    assert dec_both.admitted is False
    assert dec_both.reason == "external_flock_held+pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 2. Same specificity for vm_pressure_warn, thermal_backpressure, swap_delta, and uma_over_cap.
    node_vm = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            vm_pressure="warn",
        ),
    )
    assert policy.can_node_admit(node_vm, q_gpu, bench, []).reason == "pressured_backpressure:vm_pressure_warn"

    node_therm = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            thermal_state="serious",
        ),
    )
    assert (
        policy.can_node_admit(node_therm, q_gpu, bench, []).reason
        == "pressured_backpressure:thermal_backpressure(serious)"
    )

    node_swap = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_delta_10s_mib=256.0,
            swap_free_mib=4096.0,
        ),
    )
    assert (
        policy.can_node_admit(node_swap, q_gpu, bench, []).reason
        == "pressured_backpressure:swap_delta(256.0>64.0)"
    )

    node_uma = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=5.0,  # (48 - 5) / 48 = 0.90 > 0.78
            vm_pressure="normal",
            thermal_state="nominal",
        ),
    )
    dec_uma = policy.can_node_admit(node_uma, q_gpu, gpu_job, [])
    assert dec_uma.admitted is False
    assert dec_uma.reason.startswith("pressured_backpressure:uma_over_cap(")

    # 3. Generic burden_pressured still fires as fallback when no metric threshold is exceeded.
    node_generic = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
            swap_delta_10s_mib=0.0,
        ),
    )
    assert (
        policy.can_node_admit(node_generic, q_gpu, bench, []).reason
        == "pressured_backpressure:burden_pressured"
    )


# ---------------------------------------------------------------------------
# 11. Regression Tests for Review Findings (Zero-Swap, xa00, Priority, Store GC)
# ---------------------------------------------------------------------------


def test_review_p0_p1_swap_total_zero_xa00_specificity_and_ane_alignment() -> None:
    """Zero-swap guard (swap_total_mib==0), low_free_swap/warning specificity, and ANE swap_delta alignment."""
    # 1. NodeTelemetry.swap_total_mib round-trips cleanly and tolerates None.
    tel_rt = NodeTelemetry(swap_total_mib=4096.0, swap_free_mib=2048.0, swap_used_mib=2048.0)
    assert NodeTelemetry.from_dict(tel_rt.to_dict()).to_dict() == tel_rt.to_dict()
    assert NodeTelemetry.from_dict({"swap_total_mib": None}).swap_total_mib is None
    assert NodeTelemetry.from_dict({"swap_total_mib": 0.0}).swap_total_mib == 0.0
    for bad_total in ("not-a-float", True, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            NodeTelemetry.from_dict({"swap_total_mib": bad_total})

    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_ane = QueueConfig(name="ane", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_mem = QueueConfig(name="mem", max_concurrent=1)

    normal_gpu = JobRecord(
        job_id="g1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=4.0, min_free_mem_gb=2.0),
    )
    urgent_gpu = JobRecord(
        job_id="g-urg",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "u.py"], priority=-10, mem_gb=4.0, min_free_mem_gb=2.0
        ),
    )
    ane_light = JobRecord(
        job_id="a1",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "a.py"], mem_gb=0.8),
    )
    ane_heavy = JobRecord(
        job_id="a2",
        spec=JobSpec(
            cmd=["python", "ah.py"],
            queue="ane",
            workload_class=WorkloadClass.ANE_HEAVY,
            mem_gb=2.0,
            min_free_mem_gb=2.0,
        ),
    )
    ane_strict = JobRecord(
        job_id="a-strict",
        spec=JobSpec.from_profile(
            Profile.ANE, ["python", "as.py"], quiesce=QuiesceMode.STRICT, mem_gb=0.8
        ),
    )
    cpu_job = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=2.0),
    )
    mem_job = JobRecord(
        job_id="m1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
    )
    strict_bench = JobRecord(
        job_id="b1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=6.0),
    )

    # 2. Swapless host (swap_total_mib == 0.0, swap_free_mib == 0.0) MUST fail-open for ALL classes.
    swapless_m4 = NodeRecord(
        node_id="m4-swapless",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=30.0,
            swap_total_mib=0.0,
            swap_free_mib=0.0,
            swap_used_mib=0.0,
        ),
    )
    assert policy.can_node_admit(swapless_m4, q_gpu, normal_gpu, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_gpu, urgent_gpu, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_ane, ane_light, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_cpu, cpu_job, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_mem, mem_job, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_gpu, strict_bench, []).admitted is True

    # 3. PRESSURED + low_free_swap surfaces exact low_free_swap(...) (never shadowed by burden_pressured
    #    or swap_delta), and surfaces external_flock_held alongside it when both hold.
    low_swap_pressured = NodeRecord(
        node_id="m4-low-swap",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=256.0,
            swap_delta_10s_mib=256.0,
        ),
    )
    dec_gpu_ls = policy.can_node_admit(low_swap_pressured, q_gpu, normal_gpu, [])
    assert dec_gpu_ls.admitted is False
    assert dec_gpu_ls.reason == "pressured_backpressure:low_free_swap(256.0<1024.0)"
    dec_ane_ls = policy.can_node_admit(low_swap_pressured, q_ane, ane_light, [])
    assert dec_ane_ls.admitted is False
    assert dec_ane_ls.reason == "pressured_backpressure:low_free_swap(256.0<1024.0)"

    low_swap_flock = NodeRecord(
        node_id="m4-low-swap-flock",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=256.0,
            external_flock_held=True,
        ),
    )
    dec_flock_ls = policy.can_node_admit(low_swap_flock, q_gpu, normal_gpu, [])
    assert dec_flock_ls.admitted is False
    assert dec_flock_ls.reason == "external_flock_held+pressured_backpressure:low_free_swap(256.0<1024.0)"

    # 4. Darwin vm_pressure="warning" triggers vm_pressure_warn (not burden_pressured or swap_delta).
    darwin_warn = NodeRecord(
        node_id="m4-warn",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=256.0,
            vm_pressure="warning",
        ),
    )
    dec_warn = policy.can_node_admit(darwin_warn, q_gpu, normal_gpu, [])
    assert dec_warn.admitted is False
    assert dec_warn.reason == "pressured_backpressure:vm_pressure_warn"

    # 5. Pure swap_delta spike exempts non-strict GPU AND ANE (aligning with quiescence.py),
    #    while still blocking strict bench, strict ANE, CPU, and MEM_HEAVY.
    swap_spike = NodeRecord(
        node_id="m4-spike",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=256.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )
    assert policy.can_node_admit(swap_spike, q_gpu, normal_gpu, []).admitted is True
    assert policy.can_node_admit(swap_spike, q_ane, ane_light, []).admitted is True
    assert policy.can_node_admit(swap_spike, q_ane, ane_heavy, []).admitted is True
    assert policy.can_node_admit(swap_spike, q_ane, ane_strict, []).admitted is False
    assert policy.can_node_admit(swap_spike, q_gpu, strict_bench, []).admitted is False
    assert policy.can_node_admit(swap_spike, q_cpu, cpu_job, []).admitted is False
    assert policy.can_node_admit(swap_spike, q_mem, mem_job, []).admitted is False


def test_review_p1_zero_max_jumps_max_wait_priority_inversion_and_jump_accounting(
    tmp_path: Path,
) -> None:
    """max_jumps==0, bopf_max_jumps==0, and max_wait_sec==0.0 must never cause instant priority inversion."""
    policy = BoPFAgedSJFPolicy()
    q_default = QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=4)
    q_fifo = QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=0)

    # 1. priority=10 with max_jumps=0 on arrival stays in priority band 10 (intra-band FIFO).
    p10_zero_jumps = JobRecord(
        job_id="p10-j0",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "bg.py"],
            priority=10,
            est_sec=10.0,
            max_jumps=0,
            max_wait_sec=1800.0,
        ),
        enqueued_at=100.0,
    )
    p0_fresh = JobRecord(
        job_id="p0-fresh",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "norm.py"],
            priority=0,
            est_sec=600.0,
            max_jumps=4,
            max_wait_sec=1800.0,
        ),
        enqueued_at=100.0,
    )
    s_p10_j0 = policy.score_job(p10_zero_jumps, q_default, now=100.0)
    s_p0 = policy.score_job(p0_fresh, q_default, now=100.0)
    assert s_p10_j0.starvation_promoted is False
    assert s_p10_j0.promotion_reason is None
    assert s_p10_j0.effective_priority == 10
    assert s_p10_j0.sort_key == (10, 0, 100.0, 0.0, "p10-j0")
    assert s_p0.sort_key < s_p10_j0.sort_key

    # After actually waiting >= max_wait_sec (> 0), priority=10 with max_jumps=0 DOES promote to 0.
    s_p10_starved = policy.score_job(p10_zero_jumps, q_default, now=1900.0)
    assert s_p10_starved.starvation_promoted is True
    assert s_p10_starved.promotion_reason == "max_wait_sec"
    assert s_p10_starved.effective_priority == 0
    assert s_p10_starved.sort_key == (0, 0, 100.0, 0.0, "p10-j0")

    # 2. bopf_max_jumps == 0 enforces strict intra-band FIFO without promoting priority >= 1.
    p0_old_long = JobRecord(
        job_id="p0-old-long",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], priority=0, est_sec=600.0),
        enqueued_at=10.0,
    )
    p0_new_short = JobRecord(
        job_id="p0-new-short",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "b.py"], priority=0, est_sec=5.0),
        enqueued_at=20.0,
    )
    p5_very_old = JobRecord(
        job_id="p5-old",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "c.py"], priority=5, est_sec=5.0, max_wait_sec=1800.0
        ),
        enqueued_at=1.0,
    )
    ranked_fifo = sorted(
        [p5_very_old, p0_new_short, p0_old_long],
        key=lambda j: policy.score_job(j, q_fifo, now=25.0).sort_key,
    )
    assert [j.job_id for j in ranked_fifo] == ["p0-old-long", "p0-new-short", "p5-old"]

    # 3. priority=10 with max_wait_sec=0.0 never promotes on arrival (waited == 0.0).
    p10_zero_wait = JobRecord(
        job_id="p10-w0",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "bg.py"],
            priority=10,
            est_sec=5.0,
            max_jumps=4,
            max_wait_sec=0.0,
        ),
        enqueued_at=100.0,
    )
    s_p10_w0 = policy.score_job(p10_zero_wait, q_default, now=100.0)
    assert s_p10_w0.starvation_promoted is False
    assert s_p10_w0.promotion_reason is None
    assert s_p10_w0.effective_priority == 10
    assert s_p0.sort_key < s_p10_w0.sort_key

    # 4. Jump accounting compares effective_priority (starved p1 jumping older p0 increments p0's jumps).
    store = StateStore(tmp_path / "eff_prio_jumps.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=0.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "p0_old.py"],
                priority=0,
                est_sec=600.0,
                max_wait_sec=7200.0,
                max_jumps=4,
            ),
            job_id="p0-old",
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "p1_starved.py"],
                priority=1,
                est_sec=60.0,
                max_wait_sec=10.0,
                max_jumps=4,
            ),
            job_id="p1-starved",
            now=20.0,
        )
        # At now=35.0: p1-starved waited 15s >= 10s -> effective_priority=0, promoted FIFO;
        # beats non-promoted p0-old (enqueued earlier at 10.0), so p0-old MUST suffer 1 jump!
        claim = store.claim_next_job("m4-pro", now=35.0)
        assert claim.job is not None and claim.job.job_id == "p1-starved"
        assert store.get_job("p0-old").jumps_suffered == 1
    finally:
        store.close()


def test_review_p2_mem_heavy_phasegate_during_gpu_decode_and_scoring() -> None:
    """MEM_HEAVY is blocked on top of active gpu_decode/gpu_train when coexec_cpu_during_gpu_decode==0."""
    policy = BoPFAgedSJFPolicy()
    q_mem_default = QueueConfig(name="mem", max_concurrent=1, coexec_cpu_during_gpu_decode=0)
    q_mem_allow = QueueConfig(name="mem", max_concurrent=1, coexec_cpu_during_gpu_decode=1)

    m4_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0, swap_free_mib=4096.0),
    )
    linux_node = NodeRecord(
        node_id="linux-x64",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=14.0, swap_total_mib=0.0, swap_free_mib=0.0),
    )

    active_decode = JobRecord(
        job_id="gpu-dec",
        spec=JobSpec(cmd=["python", "dec.py"], queue="gpu", workload_class=WorkloadClass.GPU_DECODE, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_train = JobRecord(
        job_id="gpu-trn",
        spec=JobSpec(cmd=["python", "trn.py"], queue="gpu", workload_class=WorkloadClass.GPU_TRAIN, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_prefill = JobRecord(
        job_id="gpu-pre",
        spec=JobSpec(cmd=["python", "pre.py"], queue="gpu", workload_class=WorkloadClass.GPU_PREFILL, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    mem_job = JobRecord(
        job_id="mem-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"], mem_gb=6.0),
    )

    dec_decode = policy.can_node_admit(m4_node, q_mem_default, mem_job, [active_decode])
    assert dec_decode.admitted is False
    assert "phasegate_mem_heavy_during_gpu_decode" in dec_decode.reason

    dec_train = policy.can_node_admit(m4_node, q_mem_default, mem_job, [active_train])
    assert dec_train.admitted is False
    assert "phasegate_mem_heavy_during_gpu_decode" in dec_train.reason

    # Operator override (coexec_cpu_during_gpu_decode=1) or gpu_prefill allows admission when UMA fits.
    assert policy.can_node_admit(m4_node, q_mem_allow, mem_job, [active_decode]).admitted is True
    assert policy.can_node_admit(m4_node, q_mem_default, mem_job, [active_prefill]).admitted is True

    # Node scoring penalizes active GPU overlap for MEM_HEAVY and prefers idle / CPU-only nodes.
    score_idle = policy.score_node_for_job(m4_node, mem_job, [])
    score_gpu_busy = policy.score_node_for_job(m4_node, mem_job, [active_prefill])
    assert score_idle.score > score_gpu_busy.score
    assert score_gpu_busy.breakdown["fit"] < 0.0
    assert policy.score_node_for_job(linux_node, mem_job, []).breakdown["fit"] > 0.0


def test_review_p1_store_concurrent_dedupe_migration_gc_toctou_and_p2_fixes(
    tmp_path: Path,
) -> None:
    """Concurrent dedupe, concurrent legacy migration, gc_terminal_jobs bundle safety, and P2 store fixes."""
    # 1. Concurrent legacy DB _init_database migration across threads AND separate processes.
    legacy_db = tmp_path / "concurrent_legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript(
            """
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'online',
                caps_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                registered_at REAL NOT NULL,
                last_heartbeat_at REAL NOT NULL,
                reserved_strict_job_id TEXT
            );
            CREATE TABLE queues (
                name TEXT PRIMARY KEY,
                paused INTEGER NOT NULL DEFAULT 0,
                max_concurrent INTEGER NOT NULL DEFAULT 1,
                aging_half_life_sec REAL NOT NULL DEFAULT 600.0,
                bopf_max_jumps INTEGER NOT NULL DEFAULT 4,
                default_quiesce TEXT NOT NULL DEFAULT 'none',
                default_core_tier TEXT NOT NULL DEFAULT 'auto',
                coexec_cpu_during_gpu_decode INTEGER NOT NULL DEFAULT 0,
                coexec_cpu_during_gpu_prefill INTEGER NOT NULL DEFAULT 2,
                coexec_ane_light_during_gpu INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL
            );
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                queue TEXT NOT NULL,
                state TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 0,
                est_sec REAL NOT NULL DEFAULT 120.0,
                max_wait_sec REAL NOT NULL DEFAULT 1800.0,
                max_jumps INTEGER NOT NULL DEFAULT 4,
                workload_class TEXT NOT NULL,
                spec_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                enqueued_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                not_before REAL,
                node_id TEXT,
                fencing_token INTEGER NOT NULL DEFAULT 0,
                lease_expires_at REAL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                jumps_suffered INTEGER NOT NULL DEFAULT 0,
                exit_code INTEGER,
                failure_reason TEXT,
                receipt_json TEXT,
                artifact_ids_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    proc_env = dict(os.environ)
    proc_env["PYTHONPATH"] = src_dir
    mig_procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "from fast_worker.store import StateStore; "
                    f"s = StateStore({str(legacy_db)!r}); "
                    "assert 'mem' in {q.name for q in s.list_queues()}; "
                    "s.close()"
                ),
            ],
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]
    for p in mig_procs:
        out, err = p.communicate(timeout=20.0)
        assert p.returncode == 0, f"concurrent migration crashed: out={out} err={err}"

    # 2. 16-thread concurrent submit_job_with_dedupe produces exactly 1 row & 15 dedupes.
    store = StateStore(tmp_path / "review_store.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        barrier = threading.Barrier(16)

        def _submit_dedupe(idx: int) -> tuple[str, bool]:
            barrier.wait(timeout=10.0)
            job, deduped = store.submit_job_with_dedupe(
                JobSpec.from_profile(
                    Profile.CPU,
                    ["echo", f"w{idx}"],
                    dedupe_key="race-dedupe-key",
                ),
                now=100.0 + idx * 0.001,
            )
            return job.job_id, deduped

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_submit_dedupe, range(16)))
        unique_ids = {jid for jid, _ in results}
        assert len(unique_ids) == 1
        assert sum(1 for _, ded in results if not ded) == 1
        assert sum(1 for _, ded in results if ded) == 15

        # 3. Blank/ANSI-only last_log_line never overwrites meaningful last_log_line.
        claim = store.claim_next_job("m4-pro", now=105.0)
        assert claim.job is not None
        jid = claim.job.job_id
        tok = claim.job.fencing_token
        assert store.update_job_liveness(
            jid, tok, last_output_at=106.0, last_log_line="epoch=3 loss=0.12"
        ) is True
        assert store.update_job_liveness(
            jid, tok, last_output_at=107.0, last_log_line="\x1b[2K\x1b[1G   \r\n"
        ) is True
        j_after_blank = store.get_job(jid)
        assert j_after_blank.last_output_at == 107.0
        assert j_after_blank.last_log_line == "epoch=3 loss=0.12"

        store.renew_lease(
            jid,
            "m4-pro",
            tok,
            now=108.0,
            lease_ttl_sec=30.0,
            last_output_at=108.0,
            last_log_line="\x1b[0m\t\n",
        )
        j_after_hb = store.get_job(jid)
        assert j_after_hb.last_output_at == 108.0
        assert j_after_hb.last_log_line == "epoch=3 loss=0.12"
        store.complete_job(jid, "m4-pro", tok, JobState.SUCCEEDED, 0, now=110.0)

        # 4. estimate_duration_from_history SQL filtering & est_sec_auto preserving explicit max_wait_sec.
        # Seed 2 succeeded runs of 1000s for label "long-cal", plus a row with non-string JSON label.
        for idx, dur in enumerate((900.0, 1100.0)):
            with store._write_tx() as tx:
                tx.execute(
                    """
                    INSERT INTO jobs (
                        job_id, queue, state, workload_class, spec_json,
                        created_at, enqueued_at, started_at, finished_at, node_id
                    ) VALUES (?, 'gpu', 'succeeded', 'gpu_decode', ?, ?, ?, ?, ?, 'm4-pro')
                    """,
                    (
                        f"hist-long-{idx}",
                        json.dumps({"cmd": ["python", "x.py"], "label": "long-cal", "queue": "gpu"}),
                        200.0 + idx,
                        200.0 + idx,
                        200.0 + idx,
                        200.0 + idx + dur,
                    ),
                )
        with store._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO jobs (
                    job_id, queue, state, workload_class, spec_json,
                    created_at, enqueued_at, started_at, finished_at, node_id
                ) VALUES ('hist-nonstr', 'gpu', 'succeeded', 'gpu_decode', ?, 300.0, 300.0, 300.0, 310.0, 'm4-pro')
                """,
                (json.dumps({"cmd": ["python", "x.py"], "label": 123, "queue": "gpu"}),),
            )
        assert store.estimate_duration_from_history("123") is None
        assert store.estimate_duration_from_history("long-cal", chip_family="m4_pro") == 1000.0

        # Explicit smaller max_wait_sec (300.0) MUST be preserved when est_sec_auto calibrates to 1000.0!
        j_explicit_mw = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "x.py"],
                label="long-cal",
                est_sec=120.0,
                max_wait_sec=300.0,
                est_sec_auto=True,
            ),
            job_id="cal-explicit-mw",
            now=2000.0,
        )
        assert j_explicit_mw.est_sec == 1000.0
        assert j_explicit_mw.max_wait_sec == 300.0

        # Default max_wait_sec (None -> 1800.0) IS bumped to 3 * 1000.0 = 3000.0!
        j_default_mw = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "x.py"],
                label="long-cal",
                est_sec=120.0,
                est_sec_auto=True,
            ),
            job_id="cal-default-mw",
            now=2001.0,
        )
        assert j_default_mw.est_sec == 1000.0
        assert j_default_mw.max_wait_sec == 3000.0

        # 5. gc_terminal_jobs protects fresh bundles (created_at >= ts - 60) AND prevents TOCTOU unlink!
        state_dir = tmp_path / "gc_state"
        (state_dir / "bundles").mkdir(parents=True)
        (state_dir / "logs").mkdir(parents=True)

        # Fresh bundle (created_at = 2970.0, only 30s before now = 3000.0) referenced by a terminal job
        # finished at 2950.0 with older_than_sec = 10.0 (cutoff = 2990.0): job is pruned, bundle SURVIVES!
        store.record_bundle("bnd-fresh", "sha-fresh", 512, now=2970.0)
        (state_dir / "bundles" / "bnd-fresh.tar.gz").write_bytes(b"f" * 512)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "f"], sync_mode="bundle", bundle_id="bnd-fresh"
            ),
            job_id="term-fresh-bnd",
            now=2940.0,
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = 'succeeded', finished_at = 2950.0 WHERE job_id = 'term-fresh-bnd'"
            )

        dry_fresh = store.gc_terminal_jobs(10.0, state_dir=state_dir, dry_run=True, now=3000.0)
        assert "term-fresh-bnd" in dry_fresh["pruned_job_ids"]
        assert dry_fresh["removed_files"] == 0

        real_fresh = store.gc_terminal_jobs(10.0, state_dir=state_dir, dry_run=False, now=3000.0)
        assert "term-fresh-bnd" in real_fresh["pruned_job_ids"]
        assert (state_dir / "bundles" / "bnd-fresh.tar.gz").exists()
        assert store.get_bundle("bnd-fresh")["bundle_id"] == "bnd-fresh"

        # TOCTOU test: an old orphan bundle becomes active right after the job-deletion tx commits,
        # BEFORE the per-bundle unlink tx runs -> per-bundle lock recheck MUST spare tarball & row!
        store.record_bundle("bnd-toctou", "sha-t", 256, now=10.0)
        toctou_tar = state_dir / "bundles" / "bnd-toctou.tar.gz"
        toctou_tar.write_bytes(b"t" * 256)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "old"], sync_mode="bundle", bundle_id="bnd-toctou"
            ),
            job_id="term-toctou",
            now=10.0,
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = 'succeeded', finished_at = 20.0 WHERE job_id = 'term-toctou'"
            )

        orig_is_active = store._is_bundle_active_locked
        injected = False

        def _inject_concurrent_submit(tx: sqlite3.Connection, bid: str) -> bool:
            nonlocal injected
            if bid == "bnd-toctou" and not injected:
                injected = True
                # Simulate concurrent POST /v1/bundles + POST /v1/jobs having landed just before lock!
                tx.execute(
                    "UPDATE bundles SET created_at = ? WHERE bundle_id = ?",
                    (3000.0, bid),
                )
            return orig_is_active(tx, bid)

        store._is_bundle_active_locked = _inject_concurrent_submit  # type: ignore[method-assign]
        try:
            res_toctou = store.gc_terminal_jobs(100.0, state_dir=state_dir, dry_run=False, now=3000.0)
        finally:
            store._is_bundle_active_locked = orig_is_active  # type: ignore[method-assign]

        assert "term-toctou" in res_toctou["pruned_job_ids"]
        assert toctou_tar.exists(), "TOCTOU deleted a freshly re-uploaded bundle tarball!"
        assert store.get_bundle("bnd-toctou")["created_at"] == 3000.0
    finally:
        store.close()


def test_fs_gxd3_contender_summary_and_promoted_strict_settling_anti_leapfrog(
    tmp_path: Path,
) -> None:
    """fs-gxd3: contender summary surfaces in admission reasons and promoted strict bench avoids settle leapfrog."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    # 1. NodeTelemetry.external_contender_summary round-trips and appears in strict rejection reason.
    tel_contended = NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL,
        free_uma_gb=32.0,
        external_contenders=1,
        external_contender_summary="browser(pid=4321,28%)",
    )
    assert (
        NodeTelemetry.from_dict(tel_contended.to_dict()).external_contender_summary
        == "browser(pid=4321,28%)"
    )
    node_contended = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=tel_contended,
    )
    strict_job = JobRecord(
        job_id="bench-promoted",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="strict",
            est_sec=240.0,
            mem_gb=8.0,
            max_wait_sec=1800.0,
        ),
        state=JobState.QUEUED,
        created_at=100.0,
        enqueued_at=100.0,
    )
    dec_contended = policy.can_node_admit(node_contended, q_gpu, strict_job, [])
    assert dec_contended.admitted is False
    assert dec_contended.reason == "strict_external_contenders(browser(pid=4321,28%))"

    # 2. Promoted strict bench waiting on brief post-job swap settle (<= swap_delta_halt_mib)
    # holds equal-priority gpu_decode from leapfrogging and re-heating the GPU.
    gpu_job = JobRecord(
        job_id="gpu-cutter",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "decode.py"],
            est_sec=60.0,
            mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        created_at=200.0,
        enqueued_at=200.0,
    )
    node_settling = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_delta_10s_mib=2.5,
            agx_util_pct=0.5,
            external_contenders=0,
        ),
    )
    sel_settle = policy.select_next_job(
        node_settling,
        {"gpu": q_gpu},
        [strict_job, gpu_job],
        active_jobs_on_node=[],
        all_active_jobs=[],
        now=2500.0,  # bench-promoted waited 2400s > max_wait_sec=1800s
    )
    assert sel_settle.selected_job is None
    assert sel_settle.needs_strict_drain is False
    assert sel_settle.reason.startswith("strict_settling:strict_swap_delta(")

    # Once swap_delta settles to 0.0, bench-promoted is immediately claimed first.
    node_settled = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_delta_10s_mib=0.0,
            agx_util_pct=0.5,
            external_contenders=0,
        ),
    )
    sel_ready = policy.select_next_job(
        node_settled,
        {"gpu": q_gpu},
        [strict_job, gpu_job],
        active_jobs_on_node=[],
        all_active_jobs=[],
        now=2510.0,
    )
    assert sel_ready.selected_job is not None
    assert sel_ready.selected_job.job_id == "bench-promoted"

    # 3. NodeConfig.window_server_block_cpu_pct persists through StateStore.update_node_config.
    store = StateStore(tmp_path / "gxd3.db")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), now=10.0)
        updated = store.update_node_config(
            "m4-pro", {"window_server_block_cpu_pct": 25.0}
        )
        assert updated.config.window_server_block_cpu_pct == 25.0
        assert store.get_node("m4-pro").config.window_server_block_cpu_pct == 25.0
    finally:
        store.close()


def test_fs_zk8k_exclusive_bench_cltm_strict_drain_cooldown_and_guards(
    tmp_path: Path,
) -> None:
    """fs-zk8k: non-critical CLTM clamp during active gpu_decode or reserved cooldown
    reserves strict drain instead of starving exclusive_bench; critical pressure & external flock still block."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    bench_job = JobRecord(
        job_id="bench-rank1",
        spec=JobSpec.from_profile(
            Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=180.0, mem_gb=6.0
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    gpu_cutter = JobRecord(
        job_id="gpu-cutter",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "decode.py"], est_sec=10.0, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=200.0,
    )
    gpu_urgent = JobRecord(
        job_id="gpu-urgent",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "urgent.py"], priority=-5, est_sec=10.0, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=205.0,
    )

    # 1. Active gpu_decode + gpu_cltm_frac=1.0 > 0.15 (thermal=fair, non-critical)
    #    -> Rank-1 exclusive_bench returns needs_strict_drain=True instead of short-circuiting!
    hot_active_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=1.0,
            external_flock_held=False,
            external_contenders=0,
            active_jobs=1,
            active_gpu_slots=1,
        ),
    )
    dec_hot = policy.can_node_admit(hot_active_node, q_gpu, bench_job, [active_gpu])
    assert dec_hot.admitted is False
    assert dec_hot.needs_strict_drain is True
    assert dec_hot.reason == "strict_needs_drain_cltm_cooldown:cltm_clamped(1.00>0.15)"

    # 2. Critical pressure (thermal=critical OR vm_pressure=critical) MUST still hard-block!
    for crit_kwargs, expected_prefix in (
        ({"thermal_state": "critical"}, "critical_pressure:thermal_critical"),
        ({"vm_pressure": "critical"}, "critical_pressure:vm_pressure_critical"),
    ):
        crit_node = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=22.0,
                gpu_cltm_frac=1.0,
                **crit_kwargs,
            ),
            reserved_strict_job_id="bench-rank1",
        )
        dec_crit = policy.can_node_admit(crit_node, q_gpu, bench_job, [active_gpu])
        assert dec_crit.admitted is False
        assert dec_crit.needs_strict_drain is False
        assert dec_crit.reason == expected_prefix

    # 3. Non-CLTM soft pressure (vm_pressure=warn, thermal=serious, low_free_swap) still blocks without strict drain.
    for soft_kwargs, expected_reason in (
        ({"vm_pressure": "warn"}, "pressured_backpressure:vm_pressure_warn"),
        ({"thermal_state": "serious"}, "pressured_backpressure:thermal_backpressure(serious)"),
        (
            {"swap_total_mib": 4096.0, "swap_free_mib": 256.0},
            "pressured_backpressure:low_free_swap(256.0<1024.0)",
        ),
    ):
        soft_node = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            config=NodeConfig(min_free_swap_mb=1024.0),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=22.0,
                gpu_cltm_frac=1.0,
                **soft_kwargs,
            ),
        )
        dec_soft = policy.can_node_admit(soft_node, q_gpu, bench_job, [active_gpu])
        assert dec_soft.admitted is False
        assert dec_soft.needs_strict_drain is False
        assert dec_soft.reason == expected_reason

    # 4. External legacy flock alongside cltm_clamped still blocks cleanly with needs_strict_drain=False.
    flock_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            thermal_state="fair",
            vm_pressure="normal",
            gpu_cltm_frac=1.0,
            external_flock_held=True,
        ),
    )
    dec_flock = policy.can_node_admit(flock_node, q_gpu, bench_job, [active_gpu])
    assert dec_flock.admitted is False
    assert dec_flock.needs_strict_drain is False
    assert dec_flock.reason == "external_flock_held+pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 5. End-to-end StateStore lifecycle:
    #    running gpu_decode heats CLTM to 1.0 -> bench reserves strict drain -> gpu_decode finishes
    #    -> during post-drain CLTM cooldown (0.80 -> 0.25), newly arriving gpu_decode (prio=0 & prio=-5)
    #    are blocked by node_reserved_strict and reservation stays intact -> CLTM drops to 0.05 -> bench runs!
    store = StateStore(tmp_path / "zk8k_livelock.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=30.0,
                thermal_state="nominal",
                vm_pressure="normal",
                gpu_cltm_frac=0.0,
            ),
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g1.py"], est_sec=60.0, mem_gb=6.0),
            job_id="gpu-1",
            now=10.0,
        )
        c_g1 = store.claim_next_job("m4-pro", now=11.0)
        assert c_g1.job is not None and c_g1.job.job_id == "gpu-1"

        # Submit Rank-1 bench AND shorter gpu-cutter while gpu-1 heats GPU CLTM to 1.00
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=180.0, mem_gb=6.0
            ),
            job_id="bench-1",
            now=20.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "cutter.py"], est_sec=10.0, mem_gb=4.0
            ),
            job_id="gpu-cutter",
            now=25.0,
        )

        hot_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=1.0,
            active_jobs=1,
            active_gpu_slots=1,
        )
        c_res = store.claim_next_job("m4-pro", telemetry=hot_tel, now=30.0)
        assert c_res.job is None
        assert c_res.needs_strict_drain is True
        assert c_res.reserved_job_id == "bench-1"
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-1"

        # status --why surfaces waiting_strict_drain=['m4-pro'] for bench-1
        st = store.build_cluster_status(include_why=True, now=31.0)
        b_rank = next(r for r in st.rankings if r["job_id"] == "bench-1")
        assert "waiting_strict_drain" in b_rank["summary"]

        # gpu-1 finishes, while GPU CLTM is still cooling down (0.80 > 0.15) and an urgent gpu job arrives!
        store.complete_job(
            "gpu-1", "m4-pro", c_g1.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=40.0
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "urg.py"], priority=-5, est_sec=5.0, mem_gb=4.0
            ),
            job_id="gpu-urgent",
            now=41.0,
        )

        # Reservation MUST survive post-drain CLTM cooldown & block BOTH gpu-cutter and gpu-urgent!
        for cltm_val, ts in ((0.80, 42.0), (0.35, 45.0)):
            cool_tel = NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=28.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="fair",
                gpu_cltm_frac=cltm_val,
                active_jobs=0,
                active_gpu_slots=0,
            )
            c_cool = store.claim_next_job("m4-pro", telemetry=cool_tel, now=ts)
            assert c_cool.job is None
            assert c_cool.needs_strict_drain is True
            assert c_cool.reserved_job_id == "bench-1"
            assert store.get_node("m4-pro").reserved_strict_job_id == "bench-1"
            assert store.get_job("gpu-cutter").state == JobState.QUEUED
            assert store.get_job("gpu-urgent").state == JobState.QUEUED

        # Verify direct can_node_admit blocks gpu_cutter & gpu_urgent with node_reserved_strict
        reserved_node = store.get_node("m4-pro")
        assert reserved_node is not None
        assert policy.can_node_admit(reserved_node, q_gpu, gpu_cutter, []).reason == "node_reserved_strict"
        assert policy.can_node_admit(reserved_node, q_gpu, gpu_urgent, []).reason == "node_reserved_strict"

        # Once CLTM decays to 0.05 <= 0.15, bench-1 is immediately claimed FIRST!
        ready_tel = NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.05,
            active_jobs=0,
            active_gpu_slots=0,
        )
        c_bench = store.claim_next_job("m4-pro", telemetry=ready_tel, now=50.0)
        assert c_bench.job is not None
        assert c_bench.job.job_id == "bench-1"
        assert store.get_node("m4-pro").reserved_strict_job_id is None
    finally:
        store.close()

    # 6. BoPF jump accounting for strict_settling: when newer gpu_decode jobs bypass an older
    #    unpromoted strict bench waiting on brief post-job swap settle, jumps_suffered increments
    #    until max_jumps promotes it and strict_settling blocks further leapfrogging.
    store_j = StateStore(tmp_path / "zk8k_settle_jumps.db")
    try:
        store_j.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=32.0,
                swap_delta_10s_mib=2.0,
                agx_util_pct=0.5,
                external_contenders=0,
            ),
            now=0.0,
        )
        store_j.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench_old.py"],
                quiesce="strict",
                est_sec=240.0,
                mem_gb=6.0,
                max_jumps=2,
                max_wait_sec=7200.0,
            ),
            job_id="bench-old",
            now=10.0,
        )
        for idx in (1, 2):
            jid = f"gpu-cut-{idx}"
            store_j.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", "g.py"], est_sec=10.0, mem_gb=4.0),
                job_id=jid,
                now=20.0 + idx,
            )
            cl = store_j.claim_next_job("m4-pro", now=30.0 + idx)
            assert cl.job is not None and cl.job.job_id == jid
            store_j.complete_job(
                jid, "m4-pro", cl.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=35.0 + idx
            )
        assert store_j.get_job("bench-old").jumps_suffered == 2

        # 3rd gpu_decode arrives -> bench-old is now PROMOTED via max_jumps=2 -> strict_settling holds GPU!
        store_j.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g3.py"], est_sec=10.0, mem_gb=4.0),
            job_id="gpu-cut-3",
            now=40.0,
        )
        cl3 = store_j.claim_next_job("m4-pro", now=41.0)
        assert cl3.job is None
        assert cl3.reason.startswith("strict_settling:strict_swap_delta(")
    finally:
        store_j.close()


def test_bench_headroom_claim_and_tune(tmp_path: Path) -> None:
    node_id = "cpu-headroom"
    telemetry = NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL, external_contenders=1,
        idle_cpu_cores=13.0, sampled_at=10.0, free_uma_gb=32.0,
    )
    store = StateStore(tmp_path / "bench.db")
    try:
        store.register_node(node_id, _m4_pro_caps(), telemetry=telemetry, now=10.0)
        default = JobSpec.from_profile(Profile.BENCH, ["bench"], cpu_threads=4)
        store.submit_job(default, job_id="default", now=10.0)
        claim = store.claim_next_job(node_id, now=10.5)
        assert claim.job and claim.job.quiesce == QuiesceMode.HEADROOM
        assert claim.job.cpu_cores == 4
        store.complete_job("default", node_id, claim.job.fencing_token, JobState.SUCCEEDED, exit_code=0, now=10.75)
        spec = JobSpec.from_profile(Profile.BENCH, ["bench"], quiesce="strict", cpu_threads=4)
        store.submit_job(spec, job_id="four-thread", now=11.0)
        assert store.claim_next_job(node_id, now=12.0).job is None
        tuned = store.tune_job("four-thread", {"quiesce": "headroom"}, now=13.0)
        assert tuned.cpu_cores == 4
        assert tuned.workload_class == WorkloadClass.GPU_DECODE
        claim = store.claim_next_job(node_id, now=14.0)
        assert claim.job is not None and claim.job.quiesce == QuiesceMode.HEADROOM
    finally:
        store.close()


def test_cpu_headroom_accounts_for_load_and_new_claims() -> None:
    policy = BoPFAgedSJFPolicy()
    job = JobRecord(job_id="incoming", spec=JobSpec.from_profile(
        Profile.CPU, ["bench"], quiesce="headroom", cpu_cores=4,
    ))
    queue = QueueConfig(name="cpu", max_concurrent=4)
    node = NodeRecord(node_id="cpu-headroom", caps=_m4_pro_caps(), telemetry=NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL, external_contenders=1, sampled_at=10.0,
    ))
    assert policy.can_node_admit(node, queue, job, []).reason == "cpu_headroom_unknown"
    node.telemetry.idle_cpu_cores = 3.9
    assert not policy.can_node_admit(node, queue, job, []).admitted
    node.telemetry.idle_cpu_cores = 4.0
    assert policy.can_node_admit(node, queue, job, []).admitted
    running = JobRecord(job_id="new", spec=JobSpec.from_profile(Profile.CPU, ["work"]), started_at=11.0)
    assert not policy.can_node_admit(node, queue, job, [running]).admitted
    running.started_at = 9.0
    assert not policy.can_node_admit(node, queue, job, [running]).admitted
    node.telemetry.active_cpu_cores = 1
    assert policy.can_node_admit(node, queue, job, [running]).admitted
    node.telemetry.thermal_state = "critical"
    assert not policy.can_node_admit(node, queue, job, []).admitted


def test_tune_quiesce_soft_relaxes_exclusive_bench_fs_8yh1(tmp_path: Path) -> None:
    """fs-8yh1: tuning --quiesce soft|none on an exclusive_bench job relaxes strict admission."""
    store = StateStore(tmp_path / "fs8yh1.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=32.0,
                external_contenders=1,
                external_contender_summary="high_cpu_process(pid=43666,170%)",
            ),
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="strict", est_sec=180.0),
            job_id="bench-stuck",
            now=11.0,
        )
        # Blocked while strict under external_contenders=1.
        assert store.claim_next_job("m4-pro", now=12.0).job is None

        # Tune --quiesce soft -> downgrades exclusive_bench -> gpu_decode and persists column.
        tuned = store.tune_job("bench-stuck", {"quiesce": "soft"}, now=13.0)
        assert tuned.quiesce == QuiesceMode.SOFT
        assert tuned.workload_class == WorkloadClass.GPU_DECODE
        reloaded = store.get_job("bench-stuck")
        assert reloaded.workload_class == WorkloadClass.GPU_DECODE
        assert reloaded.quiesce == QuiesceMode.SOFT

        claimed = store.claim_next_job("m4-pro", now=14.0)
        assert claimed.job is not None
        assert claimed.job.job_id == "bench-stuck"
    finally:
        store.close()


def test_strict_reservation_distinguishes_transient_settle_vs_os_daemon_fs_fvof(
    tmp_path: Path,
) -> None:
    """fs-fvof: transient settle/drain reserves strict node; long-running OS daemon lets gpu_decode progress while naming mediaanalysisd."""
    policy = BoPFAgedSJFPolicy()
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    strict_bench = JobRecord(
        job_id="bench-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="strict", est_sec=180.0),
        state=JobState.QUEUED,
        created_at=10.0,
        enqueued_at=10.0,
    )
    normal_gpu = JobRecord(
        job_id="gpu-1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "eval.py"], est_sec=60.0),
        state=JobState.QUEUED,
        created_at=100.0,
        enqueued_at=100.0,
    )

    # 1. Transient post-job settle (brief AGX settle, zero external contenders):
    #    promoted strict bench pauses leapfrogging instead of letting gpu_decode jump it.
    transient_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            agx_util_pct=8.0,
            external_contenders=0,
        ),
    )
    sel_transient = policy.select_next_job(
        transient_node, queues, [strict_bench, normal_gpu], [], [], now=2500.0
    )
    assert sel_transient.selected_job is None
    assert sel_transient.reason.startswith("strict_settling:strict_agx_busy(")

    # 2. Long-running OS background daemon (mediaanalysisd under os_indexing_or_backup):
    #    strict bench stays protected with explicit mediaanalysisd summary, while non-strict
    #    gpu_decode is NOT deadlocked by a strict reservation.
    os_daemon_summary = "os_indexing_or_backup:mediaanalysisd(pid=43666,171%)"
    daemon_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=0.4,
            external_contenders=1,
            external_contender_summary=os_daemon_summary,
        ),
    )
    sel_daemon = policy.select_next_job(
        daemon_node, queues, [strict_bench, normal_gpu], [], [], now=2500.0
    )
    assert sel_daemon.needs_strict_drain is False
    assert sel_daemon.selected_job is not None
    assert sel_daemon.selected_job.job_id == "gpu-1"

    rankings = policy.explain_ranking(
        [strict_bench, normal_gpu], queues, [daemon_node], [], now=2500.0
    )
    bench_rank = next(r for r in rankings if r["job_id"] == "bench-1")
    assert "strict_external_contenders(os_indexing_or_backup:mediaanalysisd(pid=43666,171%))" in bench_rank["summary"]
    assert "high_cpu_process" not in bench_rank["summary"]

    # 3. External AGX utilization >= 5% with 0 process contenders surfaces strict_external_agx_busy(31.0%)
    #    without triggering strict_settling to starve non-strict gpu_decode.
    agx_only_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=31.0,
            external_contenders=0,
            external_contender_summary=None,
        ),
    )
    dec_agx_only = policy.can_node_admit(agx_only_node, queues["gpu"], strict_bench, [])
    assert dec_agx_only.admitted is False
    assert dec_agx_only.reason == "strict_external_agx_busy(31.0%)"
    sel_agx_only = policy.select_next_job(
        agx_only_node, queues, [strict_bench, normal_gpu], [], [], now=2500.0
    )
    assert sel_agx_only.selected_job is not None
    assert sel_agx_only.selected_job.job_id == "gpu-1"


def test_lower_priority_strict_bench_does_not_steal_reservation_ahead_of_urgent_gpu_waiter_fs_r5fi(
    tmp_path: Path,
) -> None:
    """fs-r5fi: lower-priority exclusive_bench must not reserve node ahead of strictly higher-priority queued jobs."""
    store = StateStore(tmp_path / "strict_prio_inversion.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        # 1. Active GPU decode job occupies the 1 GPU slot (with non-critical CLTM clamping).
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "active.py"], priority=-5, mem_gb=6.0),
            job_id="gpu-active",
            now=10.0,
        )
        active_claim = store.claim_next_job("m4-pro", now=11.0)
        assert active_claim.job is not None and active_claim.job.job_id == "gpu-active"

        # 2. Queue an older prio=0 promoted exclusive_bench AND a higher-urgency prio=-5 gpu_decode.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                priority=0,
                mem_gb=6.0,
                est_sec=240.0,
            ),
            job_id="bench-p0",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "urgent.py"],
                priority=-5,
                mem_gb=6.0,
                est_sec=60.0,
            ),
            job_id="gpu-urgent",
            now=2000.0,
        )

        # Even after bench-p0 hits max_wait_sec promotion (still eff_prio=0 > -5) and GPU is CLTM-clamped,
        # bench-p0 MUST NOT reserve m4-pro ahead of prio=-5 gpu-urgent!
        busy_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            agx_util_pct=100.0,
            gpu_cltm_frac=0.95,
            thermal_state="fair",
            active_jobs=1,
            active_gpu_slots=1,
            active_mem_gb=6.0,
        )
        poll = store.claim_next_job("m4-pro", now=2100.0, telemetry=busy_tel)
        assert poll.job is None
        assert poll.needs_strict_drain is False
        assert poll.reserved_job_id is None
        assert store.get_node("m4-pro").reserved_strict_job_id is None

        # 3. Once gpu-active finishes, prio=-5 gpu-urgent runs FIRST (not bench-p0).
        store.complete_job(
            "gpu-active",
            "m4-pro",
            active_claim.job.fencing_token,
            JobState.SUCCEEDED,
            0,
            now=2105.0,
        )
        next_claim = store.claim_next_job(
            "m4-pro",
            now=2106.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=28.0,
                agx_util_pct=0.0,
                gpu_cltm_frac=0.80,
                thermal_state="fair",
            ),
        )
        assert next_claim.job is not None and next_claim.job.job_id == "gpu-urgent"

        # 4. Now queue an equal-priority prio=0 gpu_decode cutter while gpu-urgent runs:
        #    with no prio < 0 waiters left, bench-p0 (prio=0) MUST reserve ahead of prio=0 cutter (fs-zk8k preserved)!
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "cutter.py"],
                priority=0,
                mem_gb=6.0,
                est_sec=10.0,
            ),
            job_id="gpu-p0-cutter",
            now=2107.0,
        )
        drain_eq = store.claim_next_job("m4-pro", now=2108.0, telemetry=busy_tel)
        assert drain_eq.job is None
        assert drain_eq.needs_strict_drain is True
        assert drain_eq.reserved_job_id == "bench-p0"
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-p0"

        # 5. If another urgent prio=-5 waiter arrives later while bench-p0 is reserved and active job is still running,
        #    the stale lower-priority reservation clears so prio=-5 runs next.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "urgent2.py"],
                priority=-5,
                mem_gb=6.0,
                est_sec=30.0,
            ),
            job_id="gpu-urgent-2",
            now=2109.0,
        )
        recheck = store.claim_next_job("m4-pro", now=2110.0, telemetry=busy_tel)
        assert recheck.job is None
        assert recheck.needs_strict_drain is False
        assert store.get_node("m4-pro").reserved_strict_job_id is None

        # 6. A prio=-5 waiter targeting a DIFFERENT node must NOT block bench-p0 from reserving m4-pro.
        store.cancel_job("gpu-urgent-2", now=2111.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "other_node.py"],
                priority=-5,
                mem_gb=6.0,
                require={"node_id": "m5-other"},
            ),
            job_id="gpu-other-node",
            now=2112.0,
        )
        drain_other = store.claim_next_job("m4-pro", now=2113.0, telemetry=busy_tel)
        assert drain_other.needs_strict_drain is True
        assert drain_other.reserved_job_id == "bench-p0"
    finally:
        store.close()


def test_profile_bench_quiesce_soft_relaxes_strict_external_contender_blocking_fs_p3jc() -> None:
    """fs-p3jc: --profile bench --quiesce soft|none skips strict_external_contenders while explicit strict mode blocks."""
    policy = BoPFAgedSJFPolicy()
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    contended_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=1.0,
            external_contenders=1,
            external_contender_summary="os_indexing_or_backup:mediaanalysisd(pid=59322,128%)",
        ),
    )

    # Explicit strict mode blocks on external contenders.
    strict_spec = JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict")
    assert strict_spec.workload_class == WorkloadClass.EXCLUSIVE_BENCH
    assert strict_spec.quiesce == QuiesceMode.STRICT
    strict_job = JobRecord(job_id="bench-strict", spec=strict_spec)
    dec_strict = policy.can_node_admit(contended_node, queues["gpu"], strict_job, [])
    assert dec_strict.admitted is False
    assert "strict_external_contenders" in dec_strict.reason

    # 2. --profile bench --quiesce soft (and none) relaxes workload_class to gpu_decode while preserving bench presets.
    for q_mode in (QuiesceMode.SOFT, QuiesceMode.NONE):
        relaxed_spec = JobSpec.from_profile(Profile.BENCH, ["python", "probe.py"], quiesce=q_mode)
        assert relaxed_spec.workload_class == WorkloadClass.GPU_DECODE
        assert relaxed_spec.quiesce == q_mode
        assert relaxed_spec.mem_gb == 8.0
        assert relaxed_spec.min_free_mem_gb == 6.0
        assert relaxed_spec.dvfs_prewarm_hint is True
        relaxed_job = JobRecord(job_id=f"bench-{q_mode.value}", spec=relaxed_spec)
        dec_relaxed = policy.can_node_admit(contended_node, queues["gpu"], relaxed_job, [])
        assert dec_relaxed.admitted is True, f"expected admission for bench --quiesce {q_mode.value}, got {dec_relaxed}"

    # 3. Explicit --class exclusive_bench is respected even if quiesce="soft" is also passed.
    explicit_spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py"],
        workload_class=WorkloadClass.EXCLUSIVE_BENCH,
        quiesce=QuiesceMode.SOFT,
    )
    assert explicit_spec.workload_class == WorkloadClass.EXCLUSIVE_BENCH
    dec_explicit = policy.can_node_admit(
        contended_node, queues["gpu"], JobRecord(job_id="bench-explicit", spec=explicit_spec), []
    )
    assert dec_explicit.admitted is False
    assert "strict_external_contenders" in dec_explicit.reason


def test_max_strict_wait_sec_degrades_rotating_contenders_and_keeps_hard_guards_fs_y6o7(
    tmp_path: Path,
) -> None:
    """fs-y6o7: max_strict_wait_sec unblocks starving strict bench under rotating contenders while keeping flock/critical/drain guards."""
    from fast_worker.models import JobReceipt, compute_valid_row61

    policy = BoPFAgedSJFPolicy()
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    rotating_contenders = [
        ("os_indexing_or_backup:mds(pid=349,62%)", 2.0),
        ("os_indexing_or_backup:bird(pid=711,31%)", 1.0),
        ("os_indexing_or_backup:xprotectremediator(pid=922,54%)", 0.5),
        ("os_indexing_or_backup:contactsd(pid=815,28%)", 0.5),
        ("os_indexing_or_backup:knowledgeconstructiond(pid=998,44%)", 38.0),
    ]

    # 1. Default max_strict_wait_sec=None stays strictly fail-closed even after 3+ hours.
    strict_default = JobRecord(
        job_id="bench-default",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict"),
        enqueued_at=1000.0,
    )
    node_rot = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=38.0,
            external_contenders=1,
            external_contender_summary=rotating_contenders[-1][0],
        ),
    )
    dec_default = policy.can_node_admit(node_rot, queues["gpu"], strict_default, [], now=15000.0)
    assert dec_default.admitted is False
    assert "strict_external_contenders" in dec_default.reason

    # 2. Job-level max_strict_wait_sec=1800 blocks while waited < 1800s across rotating contenders,
    #    then admits with admitted_quiesce_degraded once waited >= 1800s.
    strict_bounded = JobRecord(
        job_id="bench-bounded",
        spec=JobSpec.from_profile(
            Profile.BENCH, ["python", "bench.py"], quiesce="strict", max_strict_wait_sec=1800.0
        ),
        enqueued_at=1000.0,
    )
    for idx, (summary, agx_val) in enumerate(rotating_contenders):
        n_tick = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=32.0,
                agx_util_pct=agx_val,
                external_contenders=1,
                external_contender_summary=summary,
            ),
        )
        t_before = 1000.0 + (idx + 1) * 300.0  # 300s..1500s < 1800s
        dec_pre = policy.can_node_admit(n_tick, queues["gpu"], strict_bounded, [], now=t_before)
        assert dec_pre.admitted is False
        assert "strict_external_contenders" in dec_pre.reason

    dec_post = policy.can_node_admit(node_rot, queues["gpu"], strict_bounded, [], now=2805.0)
    assert dec_post.admitted is True
    assert dec_post.reason == "admitted_quiesce_degraded(waited=1805s>=1800s)"

    # 3. Hard safety invariants STILL block even after max_strict_wait_sec is exceeded:
    #    (a) external legacy GPU flock, (b) critical thermal/VM pressure, (c) active managed job drain.
    node_flock = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            external_flock_held=True,
            external_contenders=1,
        ),
    )
    dec_flock = policy.can_node_admit(node_flock, queues["gpu"], strict_bounded, [], now=5000.0)
    assert dec_flock.admitted is False
    assert "external_flock_held" in dec_flock.reason

    node_crit = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=32.0,
            thermal_state="critical",
        ),
    )
    dec_crit = policy.can_node_admit(node_crit, queues["gpu"], strict_bounded, [], now=5000.0)
    assert dec_crit.admitted is False
    assert "critical_pressure" in dec_crit.reason

    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "run.py"]),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    dec_drain = policy.can_node_admit(node_rot, queues["gpu"], strict_bounded, [active_gpu], now=5000.0)
    assert dec_drain.admitted is False
    assert dec_drain.needs_strict_drain is True

    # 4. Node-level max_strict_wait_sec applies when job omits max_strict_wait_sec, and tune_job supports it live.
    store = StateStore(tmp_path / "y6o7_store.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            config=NodeConfig(max_strict_wait_sec=900.0),
            telemetry=node_rot.telemetry,
            now=1000.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict"),
            job_id="bench-node-opt",
            now=1000.0,
        )
        c_early = store.claim_next_job("m4-pro", now=1500.0)
        assert c_early.job is None
        c_late = store.claim_next_job("m4-pro", now=1950.0)
        assert c_late.job is not None and c_late.job.job_id == "bench-node-opt"

        # Live tune_job can set max_strict_wait_sec on an already-queued strict job.
        store.update_node_config("m4-pro", {"max_strict_wait_sec": None}, now=2000.0)
        store.complete_job("bench-node-opt", "m4-pro", c_late.job.fencing_token, JobState.SUCCEEDED, 0, now=2001.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict"),
            job_id="bench-tuned",
            now=2000.0,
        )
        assert store.claim_next_job("m4-pro", now=2600.0).job is None
        store.tune_job("bench-tuned", {"max_strict_wait_sec": 300.0}, now=2601.0)
        c_tuned = store.claim_next_job("m4-pro", now=2602.0)
        assert c_tuned.job is not None and c_tuned.job.job_id == "bench-tuned"
    finally:
        store.close()

    # 5. compute_valid_row61 MUST return False when quiesce_degraded=True.
    degraded_receipt = JobReceipt(
        job_id="bench-bounded",
        node_id="m4-pro",
        state="succeeded",
        exit_code=0,
        quiesce_mode="strict",
        quiescence_contenders_start=0,
        agx_util_start_pct=1.0,
        swap_delta_mib=0.0,
        extra={"quiesce_degraded": True, "contenders_seen": [rotating_contenders[0][0]]},
    )
    assert compute_valid_row61(degraded_receipt) is False


def test_fs_k8ad_midrun_contention_validity_and_rerun_on_contention(tmp_path: Path) -> None:
    """fs-k8ad: mid-run contender validity gating, blip tolerance, and --rerun-on-contention receipt linking."""
    from fast_worker.models import compute_valid_row61, evaluate_midrun_contention

    def _base_receipt(extra: dict[str, Any], duration_sec: float = 120.0) -> JobReceipt:
        return JobReceipt(
            job_id="bench-k8ad",
            node_id="m4-pro",
            state="succeeded",
            exit_code=0,
            duration_sec=duration_sec,
            quiesce_mode="strict",
            quiescence_contenders_start=0,
            agx_util_start_pct=0.4,
            swap_delta_mib=0.0,
            extra=extra,
        )

    # 1. Clean run stays valid_row61=True.
    clean = _base_receipt({"contender_samples": [], "during_total_ticks": 40})
    assert evaluate_midrun_contention(clean) == (False, None)
    assert compute_valid_row61(clean) is True

    # 2. Managed job's own AGX util (contender_count=0, high agx_util_pct) stays valid_row61=True.
    own_agx = _base_receipt(
        {
            "contender_samples": [
                {"t_sec": 2.0, "phase": "during", "tick_index": 1, "agx_util_pct": 96.0, "contender_count": 0, "contenders": []},
                {"t_sec": 4.0, "phase": "during", "tick_index": 2, "agx_util_pct": 98.0, "contender_count": 0, "contenders": []},
            ],
            "during_total_ticks": 10,
        }
    )
    assert evaluate_midrun_contention(own_agx) == (False, None)
    assert compute_valid_row61(own_agx) is True

    # 3. Single blip under threshold stays valid_row61=True.
    blip = _base_receipt(
        {
            "contender_samples": [
                {
                    "t_sec": 20.0,
                    "phase": "during",
                    "tick_index": 10,
                    "contender_count": 1,
                    "contenders": ["os_indexing_or_backup:mediaanalysisd(180%)"],
                    "categories": ["os_indexing_or_backup"],
                }
            ],
            "during_total_ticks": 60,
            "during_contended_ticks": 1,
            "during_max_consec_contended": 1,
        }
    )
    assert evaluate_midrun_contention(blip) == (False, None)
    assert compute_valid_row61(blip) is True

    # 4. Sustained (>= 2 consecutive) mid-run contender invalidates and records invalid_reason.
    sustained = _base_receipt(
        {
            "contender_samples": [
                {
                    "t_sec": 10.0,
                    "phase": "during",
                    "tick_index": 5,
                    "contender_count": 1,
                    "contenders": ["os_indexing_or_backup:mediaanalysisd(300%)"],
                    "categories": ["os_indexing_or_backup"],
                },
                {
                    "t_sec": 12.0,
                    "phase": "during",
                    "tick_index": 6,
                    "contender_count": 1,
                    "contenders": ["os_indexing_or_backup:mediaanalysisd(310%)"],
                    "categories": ["os_indexing_or_backup"],
                },
            ],
            "during_total_ticks": 60,
            "during_contended_ticks": 2,
            "during_max_consec_contended": 2,
        }
    )
    assert evaluate_midrun_contention(sustained) == (
        True,
        "midrun_contention:os_indexing_or_backup",
    )
    assert compute_valid_row61(sustained) is False
    assert sustained.extra["invalid_reason"] == "midrun_contention:os_indexing_or_backup"
    assert sustained.extra["midrun_contended"] is True

    # 5. Non-consecutive duty-cycle breach (>= 5% of ticks across >= 2 samples) invalidates.
    duty_bad = _base_receipt(
        {
            "contender_samples": [
                {"t_sec": 4.0, "phase": "during", "tick_index": 2, "contender_count": 1, "contenders": ["high_cpu_process:python(120%)"]},
                {"t_sec": 16.0, "phase": "during", "tick_index": 8, "contender_count": 1, "contenders": ["high_cpu_process:python(130%)"]},
                {"t_sec": 28.0, "phase": "during", "tick_index": 14, "contender_count": 1, "contenders": ["high_cpu_process:python(110%)"]},
            ],
            "during_total_ticks": 40,
            "during_contended_ticks": 3,
            "during_max_consec_contended": 1,
        }
    )
    assert evaluate_midrun_contention(duty_bad) == (True, "midrun_contention:high_cpu_process")
    assert compute_valid_row61(duty_bad) is False

    # 6. --rerun-on-contention 1 requeues once, links prior_receipts, and stops after N reruns.
    store = StateStore(tmp_path / "k8ad_rerun.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=1000.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                rerun_on_contention=1,
                retry_backoff_sec=0.0,
            ),
            job_id="bench-rerun-1",
            now=1000.0,
        )
        c1 = store.claim_next_job("m4-pro", now=1001.0)
        assert c1.job is not None and c1.job.attempts == 1
        after_first = store.complete_job(
            "bench-rerun-1",
            "m4-pro",
            c1.job.fencing_token,
            JobState.SUCCEEDED,
            exit_code=0,
            receipt=sustained,
            now=1060.0,
        )
        assert after_first.state == JobState.QUEUED
        assert len(after_first.prior_receipts) == 1
        assert after_first.prior_receipts[0]["valid_row61"] is False
        assert after_first.prior_receipts[0]["extra"]["invalid_reason"] == "midrun_contention:os_indexing_or_backup"

        # Second attempt succeeds cleanly -> terminal SUCCEEDED with prior_receipts linked!
        c2 = store.claim_next_job("m4-pro", now=1061.0)
        assert c2.job is not None and c2.job.attempts == 2
        clean_attempt2 = _base_receipt({"contender_samples": [], "during_total_ticks": 30})
        clean_attempt2.attempt = 2
        clean_attempt2.valid_row61 = compute_valid_row61(clean_attempt2)
        assert clean_attempt2.valid_row61 is True
        after_second = store.complete_job(
            "bench-rerun-1",
            "m4-pro",
            c2.job.fencing_token,
            JobState.SUCCEEDED,
            exit_code=0,
            receipt=clean_attempt2,
            now=1120.0,
        )
        assert after_second.state == JobState.SUCCEEDED
        assert after_second.contended_midrun is False
        assert after_second.receipt is not None
        assert after_second.receipt["valid_row61"] is True
        assert len(after_second.prior_receipts) == 1
        assert len(after_second.receipt["extra"]["prior_receipts"]) == 1

        # Queue-level default_rerun_on_contention applies when job leaves rerun_on_contention=0,
        # and does not loop forever once budget is exhausted.
        store.update_queue("gpu", {"default_rerun_on_contention": 1}, now=1200.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", retry_backoff_sec=0.0),
            job_id="bench-rerun-q",
            now=1200.0,
        )
        cq1 = store.claim_next_job("m4-pro", now=1201.0)
        assert cq1.job is not None
        r1 = store.complete_job(
            "bench-rerun-q", "m4-pro", cq1.job.fencing_token, JobState.SUCCEEDED, 0, receipt=sustained, now=1260.0
        )
        assert r1.state == JobState.QUEUED
        assert len(r1.prior_receipts) == 1

        cq2 = store.claim_next_job("m4-pro", now=1261.0)
        assert cq2.job is not None
        r2 = store.complete_job(
            "bench-rerun-q", "m4-pro", cq2.job.fencing_token, JobState.SUCCEEDED, 0, receipt=sustained, now=1320.0
        )
        assert r2.state == JobState.SUCCEEDED
        assert r2.contended_midrun is True
        assert r2.receipt is not None and r2.receipt["valid_row61"] is False
        assert len(r2.prior_receipts) == 1
        assert len(r2.receipt["extra"]["prior_receipts"]) == 1
    finally:
        store.close()


def test_fs_akyv_node_pin_blocker_hint_chip_gpu_family_and_relax_tune(tmp_path: Path) -> None:
    """fs-akyv: pin-blocker hint emitted only when pin is sole blocker on an admissible sibling; chip/gpu_family selectors; tune require->prefer."""
    policy = BoPFAgedSJFPolicy()
    m4 = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=36.0,
            external_contenders=1,
            agx_util_pct=20.0,
        ),
    )
    m5 = NodeRecord(
        node_id="m5-base",
        caps=NodeCapabilities(
            os="darwin",
            arch="arm64",
            chip_family="M5",
            mem_gb=24.0,
            cpu_cores=10,
            perf_cores=4,
            eff_cores=6,
            gpu_cores=10,
            has_nax=True,
            ane_cores=16,
        ),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0, agx_util_pct=0.0),
    )
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}

    # 1. chip and gpu_family selectors (inferred Apple9 for M4 Pro, Apple10 for M5).
    assert m4.caps.gpu_family == "Apple9"
    assert m5.caps.gpu_family == "Apple10"

    j_chip = JobRecord(
        job_id="j-chip",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], require={"chip": "M4 Pro"}),
    )
    assert policy.matches_capabilities(m4, j_chip) == (True, "ok")
    ok_m5_chip, reason_m5_chip = policy.matches_capabilities(m5, j_chip)
    assert ok_m5_chip is False and reason_m5_chip.startswith("require_chip(")

    j_gfam = JobRecord(
        job_id="j-gfam",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], require={"gpu_family": "Apple10"}),
    )
    assert policy.matches_capabilities(m5, j_gfam) == (True, "ok")
    ok_m4_gf, reason_m4_gf = policy.matches_capabilities(m4, j_gfam)
    assert ok_m4_gf is False and reason_m4_gf.startswith("require_gpu_family(")

    # 2. Pin-blocker hint: hidden before max_wait_sec, shown after max_wait_sec when sibling is admissible.
    pinned_job = JobRecord(
        job_id="bench-pinned",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="strict",
            max_wait_sec=1800.0,
            require={"node_id": "m4-pro"},
        ),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    # Waited 1000s <= max_wait_sec (1800s) -> NO hint yet.
    ranks_early = policy.explain_ranking([pinned_job], queues, [m4, m5], [], now=2000.0)
    assert ranks_early[0]["pin_blocker_hint"] is None
    assert "pinned to" not in ranks_early[0]["summary"]

    # Waited 2500s > max_wait_sec (1800s) and m5-base is admissible now -> hint SHOWN!
    ranks_late = policy.explain_ranking([pinned_job], queues, [m4, m5], [], now=3500.0)
    hint = ranks_late[0]["pin_blocker_hint"]
    assert hint is not None
    assert "pinned to m4-pro; m5-base is admissible now; consider --prefer node_id=m4-pro or --require chip='m4_pro'" in hint
    assert hint in ranks_late[0]["summary"]
    assert ranks_late[0]["pin_unblocked_nodes"] == ["m5-base"]

    # 3. Hint MUST NOT be emitted if sibling also fails another constraint (e.g. external_flock or min_mem_gb).
    m5_locked = NodeRecord(
        node_id="m5-base",
        caps=m5.caps,
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=18.0,
            external_flock_held=True,
        ),
    )
    ranks_locked = policy.explain_ranking([pinned_job], queues, [m4, m5_locked], [], now=3500.0)
    assert ranks_locked[0]["pin_blocker_hint"] is None
    assert "pinned to" not in ranks_locked[0]["summary"]

    heavy_pinned = JobRecord(
        job_id="bench-heavy-pinned",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="strict",
            max_wait_sec=1800.0,
            require={"node_id": "m4-pro", "min_mem_gb": 48.0},
        ),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    ranks_mem = policy.explain_ranking([heavy_pinned], queues, [m4, m5], [], now=3500.0)
    assert ranks_mem[0]["pin_blocker_hint"] is None
    assert "pinned to" not in ranks_mem[0]["summary"]

    # 4. StateStore.tune_job(..., relax_require=["node_id"]) moves require -> prefer cleanly.
    store = StateStore(tmp_path / "akyv_tune.db")
    try:
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                require={"node_id": "m4-pro", "os": "darwin"},
            ),
            job_id="j-relax",
            now=100.0,
        )
        relaxed = store.tune_job("j-relax", {}, now=105.0, relax_require=["node_id"])
        assert relaxed.require == {"os": "darwin"}
        assert relaxed.prefer == {"node_id": "m4-pro"}
    finally:
        store.close()


def test_fs_yard_owner_offsets_fair_share_convergence_and_preemption_policy(
    tmp_path: Path,
) -> None:
    """fs-yard: sanitized owners, owner offsets, fair-share weight convergence, and non-strict --preemptible victim selection."""
    from fast_worker.models import OwnerConfig, sanitize_owner

    # 1. Owner sanitization strips hostnames and rejects filesystem paths.
    assert sanitize_owner("conv-622d8020") == "conv-622d8020"
    assert sanitize_owner("session:alpha") == "session:alpha"
    assert sanitize_owner("agent@mybox.local") == "agent"
    assert sanitize_owner("worker.internal") == "worker"
    assert sanitize_owner("/var/tmp/workspace/fast-silicon") == ""
    assert sanitize_owner("~/" + "secret") == ""

    # 2. Strict/bench jobs MUST reject preemptible=True.
    with pytest.raises(ValidationError):
        JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", preemptible=True)

    # 3. Owner priority offset changes rank order while explaining offset in status --why.
    store = StateStore(tmp_path / "yard_owners.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=1000.0,
        )
        store.update_owner("conv-urgent", {"priority_offset": -6, "weight": 2.0}, now=1000.0)
        store.update_owner("conv-batch", {"priority_offset": 2, "weight": 1.0}, now=1000.0)

        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "a.py"], priority=-2, owner="conv-batch", est_sec=60.0),
            job_id="j-batch",
            now=1000.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "b.py"], priority=0, owner="conv-urgent", est_sec=60.0),
            job_id="j-urgent",
            now=1001.0,
        )

        # Effective priorities: j-urgent = 0 + (-6) = -6 vs j-batch = -2 + 2 = 0 -> j-urgent ranks first!
        st = store.build_cluster_status(include_why=True, now=1005.0)
        assert st.rankings[0]["job_id"] == "j-urgent"
        assert st.rankings[0]["owner"] == "conv-urgent"
        assert st.rankings[0]["owner_priority_offset"] == -6
        assert st.rankings[0]["effective_priority"] == -6
        assert "owner=conv-urgent" in st.rankings[0]["summary"]
        assert st.rankings[1]["job_id"] == "j-batch"
        assert st.rankings[1]["effective_priority"] == 0

        claimed_first = store.claim_next_job("m4-pro", now=1006.0)
        assert claimed_first.job is not None and claimed_first.job.job_id == "j-urgent"
        store.complete_job("j-urgent", "m4-pro", claimed_first.job.fencing_token, JobState.SUCCEEDED, 0, now=1066.0)
        claimed_second = store.claim_next_job("m4-pro", now=1067.0)
        assert claimed_second.job is not None and claimed_second.job.job_id == "j-batch"
        store.complete_job("j-batch", "m4-pro", claimed_second.job.fencing_token, JobState.SUCCEEDED, 0, now=1127.0)
    finally:
        store.close()

    # 4. Fair-share weight convergence: Owner A (weight=3.0) vs Owner B (weight=1.0) over 8 equal 60s jobs -> 6:2 (3:1)!
    fs_store = StateStore(tmp_path / "yard_fairshare.db")
    try:
        fs_store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=2000.0,
        )
        fs_store.update_owner("owner-a", {"weight": 3.0}, now=2000.0)
        fs_store.update_owner("owner-b", {"weight": 1.0}, now=2000.0)
        for idx in range(8):
            fs_store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"a{idx}.py"], owner="owner-a", est_sec=60.0, max_jumps=100),
                job_id=f"a-{idx}",
                now=2000.0 + idx * 0.01,
            )
            fs_store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"b{idx}.py"], owner="owner-b", est_sec=60.0, max_jumps=100),
                job_id=f"b-{idx}",
                now=2000.0 + idx * 0.01 + 0.005,
            )
        counts = {"owner-a": 0, "owner-b": 0}
        t_now = 2010.0
        for _ in range(8):
            c = fs_store.claim_next_job("m4-pro", now=t_now)
            assert c.job is not None
            counts[c.job.owner] += 1
            t_now += 60.0
            fs_store.complete_job(c.job.job_id, "m4-pro", c.job.fencing_token, JobState.SUCCEEDED, 0, now=t_now)
            t_now += 1.0
        assert counts["owner-a"] == 6 and counts["owner-b"] == 2
    finally:
        fs_store.close()

    # 5. Preemption safety: non-preemptible and strict jobs are never auto-preempted; --preemptible victim IS preempted when margin met.
    p_store = StateStore(tmp_path / "yard_preempt.db")
    try:
        p_store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=3000.0,
        )
        # Non-preemptible job is NEVER auto-preempted even by prio=-10.
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "steady.py"], priority=0, preemptible=False),
            job_id="j-nonpreempt",
            now=3000.0,
        )
        c_np = p_store.claim_next_job("m4-pro", now=3001.0)
        assert c_np.job is not None
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent.py"], priority=-10),
            job_id="j-urgent-np",
            now=3002.0,
        )
        hb_np = p_store.renew_lease("j-nonpreempt", "m4-pro", c_np.job.fencing_token, now=3003.0)
        assert bool(hb_np.get("preempt_requested", False)) is False
        p_store.complete_job("j-nonpreempt", "m4-pro", c_np.job.fencing_token, JobState.SUCCEEDED, 0, now=3004.0)
        c_u = p_store.claim_next_job("m4-pro", now=3005.0)
        assert c_u.job is not None
        p_store.complete_job(c_u.job.job_id, "m4-pro", c_u.job.fencing_token, JobState.SUCCEEDED, 0, now=3006.0)

        # Strict bench job is NEVER auto-preempted even by prio=-20.
        p_store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict.py"], quiesce="strict", priority=0),
            job_id="j-strict",
            now=3010.0,
        )
        c_st = p_store.claim_next_job("m4-pro", now=3011.0)
        assert c_st.job is not None
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent2.py"], priority=-20),
            job_id="j-urgent-st",
            now=3012.0,
        )
        hb_st = p_store.renew_lease("j-strict", "m4-pro", c_st.job.fencing_token, now=3013.0)
        assert bool(hb_st.get("preempt_requested", False)) is False
        p_store.complete_job("j-strict", "m4-pro", c_st.job.fencing_token, JobState.SUCCEEDED, 0, now=3014.0)
        c_u2 = p_store.claim_next_job("m4-pro", now=3015.0)
        assert c_u2.job is not None
        p_store.complete_job(c_u2.job.job_id, "m4-pro", c_u2.job.fencing_token, JobState.SUCCEEDED, 0, now=3016.0)

        # Preemptible job IS flagged once queued job outranks it by >= margin (5), and release_claim preserves attempts + enqueued_at.
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "ckpt.py"], priority=0, preemptible=True),
            job_id="j-victim",
            now=3020.0,
        )
        c_vic = p_store.claim_next_job("m4-pro", now=3021.0)
        assert c_vic.job is not None and c_vic.job.attempts == 1
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "probe.py"], priority=-5),
            job_id="j-probe",
            now=3025.0,
        )
        hb_vic = p_store.renew_lease("j-victim", "m4-pro", c_vic.job.fencing_token, now=3026.0)
        assert hb_vic["preempt_requested"] is True
        assert hb_vic["preempted_by"] == "j-probe"

        requeued = p_store.release_claim(
            "j-victim",
            "m4-pro",
            c_vic.job.fencing_token,
            reason="preempted_by:j-probe",
            now=3028.0,
        )
        assert requeued.state == JobState.QUEUED
        assert requeued.attempts == 0  # attempt budget preserved
        assert requeued.enqueued_at == 3020.0  # queue age preserved
        assert requeued.preempted_by == "j-probe"
        assert requeued.failure_reason == "preempted_by:j-probe"
        assert requeued.preempt_requested is False
    finally:
        p_store.close()


def test_mem_heavy_respects_queue_max_concurrent_and_uma_cpu_caps_fs_b2am(
    tmp_path: Path,
) -> None:
    """fs-b2am: mem queue defaults to 1, raising --max-concurrent N admits up to N if UMA & cores fit."""
    policy = BoPFAgedSJFPolicy()
    m4 = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),  # 48 GB UMA (78% cap = 37.44 GB), 14 cores
        telemetry=NodeTelemetry(free_uma_gb=33.0, swap_free_mib=4096.0),
    )

    def _mk_mem(jid: str, *, mem_gb: float = 8.0, cpu_cores: int = 2, state: JobState = JobState.QUEUED, queue: str = "mem") -> JobRecord:
        spec = JobSpec.from_profile(
            Profile.MEM_HEAVY,
            ["lake", "build", jid],
            queue=queue,
            mem_gb=mem_gb,
            cpu_cores=cpu_cores,
        )
        return JobRecord(
            job_id=jid,
            spec=spec,
            state=state,
            node_id="m4-pro" if state == JobState.RUNNING else None,
        )

    # 1. Default StateStore mem queue has max_concurrent=1 (single-slot default preserved).
    store = StateStore(tmp_path / "mem_conc.db")
    try:
        q_default = store.get_queue("mem")
        assert q_default.max_concurrent == 1
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(free_uma_gb=33.0, swap_free_mib=4096.0),
        )
        for i in range(4):
            store.submit_job(
                JobSpec.from_profile(
                    Profile.MEM_HEAVY,
                    ["lake", "build", f"m{i}"],
                    mem_gb=6.0,
                    cpu_cores=2,
                ),
                job_id=f"mem-{i}",
            )
        c0 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c0.job is not None and c0.job.job_id == "mem-0"
        # Default max_concurrent=1 blocks second claim.
        c_blocked = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c_blocked.job is None

        # 2. Raising mem queue max_concurrent=3 admits 2 more concurrent jobs (3 total) while UMA & cores fit!
        q_raised = store.update_queue("mem", {"max_concurrent": 3})
        assert q_raised.max_concurrent == 3
        c1 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        c2 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c1.job is not None and c1.job.job_id == "mem-1"
        assert c2.job is not None and c2.job.job_id == "mem-2"

        # 3. 4th job exceeds queue.max_concurrent=3 and reports a clear cap reason.
        c3 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c3.job is None
        st = store.build_cluster_status(policy=policy, include_why=True)
        assert len(st.rankings) == 1
        assert "queue_max_concurrent(3/3)" in st.rankings[0]["summary"]
        assert "mem_heavy_slot_busy" not in st.rankings[0]["summary"]
    finally:
        store.close()

    # 4. Cross-queue mem_heavy cap reports mem_heavy_max_concurrent(N/N), not hardcoded single-slot.
    q_custom_2 = QueueConfig(name="mem-alt", max_concurrent=2)
    r1 = _mk_mem("r1", mem_gb=6.0, cpu_cores=2, state=JobState.RUNNING, queue="mem")
    r2 = _mk_mem("r2", mem_gb=6.0, cpu_cores=2, state=JobState.RUNNING, queue="mem")
    cand = _mk_mem("c-alt", mem_gb=6.0, cpu_cores=2, queue="mem-alt")
    dec_cross = policy.can_node_admit(m4, q_custom_2, cand, [r1, r2])
    assert dec_cross.admitted is False
    assert dec_cross.reason == "mem_heavy_max_concurrent(2/2)"

    # 5. UMA budget and CPU-core ceilings still gate concurrent mem_heavy jobs safely.
    q_mem_4 = QueueConfig(name="mem", max_concurrent=4)
    big1 = _mk_mem("b1", mem_gb=16.0, cpu_cores=2, state=JobState.RUNNING)
    big2 = _mk_mem("b2", mem_gb=16.0, cpu_cores=2, state=JobState.RUNNING)
    big3 = _mk_mem("b3", mem_gb=10.0, cpu_cores=2)
    dec_uma = policy.can_node_admit(m4, q_mem_4, big3, [big1, big2])
    assert dec_uma.admitted is False
    assert dec_uma.reason.startswith("uma_budget_exceeded(")

    wide1 = _mk_mem("w1", mem_gb=4.0, cpu_cores=8, state=JobState.RUNNING)
    wide2 = _mk_mem("w2", mem_gb=4.0, cpu_cores=8)
    dec_cores = policy.can_node_admit(m4, q_mem_4, wide2, [wide1])
    assert dec_cores.admitted is False
    assert dec_cores.reason == "cpu_cores_exhausted(16/14)"
















