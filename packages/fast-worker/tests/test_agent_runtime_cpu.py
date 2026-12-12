"""Unit and integration tests for fast_worker.agent (pull worker & service units).

Pure CPU tests using Python 3.12+ stdlib + pytest only (zero MLX, numpy, or
fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import fcntl
import hashlib
import http.server
import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from fast_worker.agent import (
    AgentConfig,
    WorkerAgent,
    _probe_git_state,
    default_service_path,
    derive_node_id,
    discover_cached_weights,
    render_launchd_plist,
    render_systemd_unit,
)
from fast_worker.eviction import EvictionResult, IdleEvictHttpHook
from fast_worker.executor import ExecutionReceipt, ExecutionSpec, JobExecutor
from fast_worker.legacy_lock import (
    DEFAULT_M4_LOCK_PATH,
    DEFAULT_M5_LOCK_PATH,
    LegacyLockBusyError,
)
from fast_worker.models import (
    RECEIPT_SCHEMA_VERSION,
    BurdenState,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    Profile,
    QueueConfig,
    QuiesceMode,
    WorkloadClass,
)
from fast_worker.placement import PlacementPlan
from fast_worker.protocol import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    ClusterStatus,
    CoordinatorClient,
    FencingAbortError,
    GcResult,
    LeaseHeartbeatResult,
    LogChunk,
    NotFoundError,
    SubmitJobResult,
    ValidationError,
)
from fast_worker.quiescence import ContenderProcess, QuiescenceReport
from fast_worker.store import StateStore
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile, ProcessInfo


# ---------------------------------------------------------------------------
# Test Helpers & Fakes
# ---------------------------------------------------------------------------


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.02,
    message: str = "condition timed out",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    assert predicate(), message


def _wait_for_two_burden_ticks(agent: WorkerAgent, job_id: str) -> None:
    def ticks() -> int:
        with agent._state_lock:
            entry = agent._active_jobs.get(job_id)
            return entry.during_total_ticks if entry is not None else 0

    start = ticks()
    _wait_until(lambda: ticks() >= start + 2, message=f"Missing burden samples for {job_id}")


class FakeProbe:
    """Thread-safe configurable TelemetryProbe double."""

    def __init__(
        self,
        *,
        hw: HostHardwareProfile | None = None,
        sample: HostBurdenSample | None = None,
        processes: list[ProcessInfo] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.hw = hw or HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="studio-node.local",
            node_id="studio-node",
            brand="Apple M4 Max",
            chip_family="M4 Max",
            hw_model="Mac16,5",
            mem_gb=64.0,
            cpu_cores=16,
            perf_cores=12,
            eff_cores=4,
            has_eff_cores=True,
            gpu_cores=40,
            has_nax=False,
            ane_cores=16,
            os_version="15.0",
            has_weights=["model-a"],
        )
        self._sample = sample or HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=64.0,
            swap_used_mib=100.0,
            swap_total_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        )
        self._processes: list[ProcessInfo] = list(processes or ())

    def set_sample(self, sample: HostBurdenSample) -> None:
        with self._lock:
            self._sample = sample

    def update_sample(self, **kwargs: Any) -> None:
        with self._lock:
            self._sample = replace(self._sample, timestamp=time.time(), **kwargs)

    def set_processes(self, procs: list[ProcessInfo]) -> None:
        with self._lock:
            self._processes = list(procs)

    def probe_hardware(self) -> HostHardwareProfile:
        return self.hw

    def sample_burden(self) -> HostBurdenSample:
        with self._lock:
            return replace(self._sample, timestamp=time.time())

    def list_pgrp_pids(self, pgid: int) -> list[int]:
        return []

    def read_pgrp_footprint_mib(self, pgid: int) -> float:
        return 0.0

    def list_processes(self) -> list[ProcessInfo]:
        with self._lock:
            return list(self._processes)


class FakeCoordinatorClient:
    """Thread-safe mock CoordinatorClient conforming to protocol.CoordinatorClient."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.nodes: dict[str, NodeRecord] = {}
        self.jobs: dict[str, JobRecord] = {}
        self.register_calls: list[tuple[str, NodeCapabilities, NodeConfig | None]] = []
        self.node_heartbeats: list[tuple[str, NodeTelemetry]] = []
        self.claim_calls: list[tuple[str, NodeTelemetry | None]] = []
        self.job_heartbeats: list[tuple[str, str, int]] = []
        self.releases: list[tuple[str, str, int, str]] = []
        self.completions: list[dict[str, Any]] = []
        self.log_chunks: dict[str, list[bytes]] = {}
        self.log_timestamps: dict[str, list[float]] = {}
        self.complete_timestamps: dict[str, float] = {}
        self.uploaded_artifacts: list[tuple[str, str, bytes]] = []

        self.claim_handler: Callable[[str, float, NodeTelemetry | None], ClaimResult] | None = None
        self.heartbeat_node_handler: Callable[[str, NodeTelemetry], NodeRecord] | None = None
        self.heartbeat_job_handler: (
            Callable[[str, str, int, float], LeaseHeartbeatResult] | None
        ) = None

    def health(self) -> dict[str, Any]:
        return {"ok": True, "service": "fast-worker", "api_version": "v1"}

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        with self.lock:
            return ClusterStatus(
                nodes=list(self.nodes.values()),
                queues=[],
                jobs=list(self.jobs.values()),
                server_time=time.time(),
            )

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        with self.lock:
            self.register_calls.append((node_id, caps, config))
            rec = NodeRecord(
                node_id=node_id,
                caps=caps,
                config=config or NodeConfig(),
                telemetry=telemetry or NodeTelemetry(),
                status="online",
                registered_at=time.time(),
                last_heartbeat_at=time.time(),
            )
            self.nodes[node_id] = rec
            return rec

    def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        with self.lock:
            self.node_heartbeats.append((node_id, telemetry))
            handler = self.heartbeat_node_handler
        if handler is not None:
            return handler(node_id, telemetry)
        with self.lock:
            rec = self.nodes.get(node_id)
            if rec is None:
                raise NotFoundError(f"node {node_id!r} not found")
            rec.telemetry = telemetry
            rec.last_heartbeat_at = time.time()
            return rec

    def list_nodes(self) -> list[NodeRecord]:
        with self.lock:
            return list(self.nodes.values())

    def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
        with self.lock:
            rec = self.nodes[node_id]
            for key, val in updates.items():
                setattr(rec.config, key, val)
            return rec

    def list_queues(self) -> list[QueueConfig]:
        return []

    def upsert_queue(self, config: QueueConfig) -> QueueConfig:
        return config

    def update_queue(self, name: str, updates: dict[str, Any]) -> QueueConfig:
        return QueueConfig(name=name)

    def submit_job(self, spec: JobSpec) -> JobRecord:
        with self.lock:
            jid = f"job-{len(self.jobs) + 1}"
            rec = JobRecord(job_id=jid, spec=spec, state=JobState.QUEUED, enqueued_at=time.time())
            self.jobs[jid] = rec
            return rec

    def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
        return SubmitJobResult(job=self.submit_job(spec), deduped=False)

    def list_jobs(
        self,
        *,
        state: str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        group: str | None = None,
        tag: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        with self.lock:
            jobs = list(self.jobs.values())
            if tag is not None:
                jobs = [j for j in jobs if tag in j.tags]
            return jobs

    def gc(
        self,
        *,
        older_than_sec: float = 7.0 * 86400.0,
        dry_run: bool = False,
    ) -> GcResult:
        return GcResult(dry_run=dry_run, older_than_sec=older_than_sec)

    def get_job(self, job_id: str) -> JobRecord:
        with self.lock:
            rec = self.jobs.get(job_id)
            if rec is None:
                raise NotFoundError(f"job {job_id!r} not found")
            return rec

    def tune_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord:
        return self.get_job(job_id)

    def cancel_job(self, job_id: str, *, reason: str | None = None) -> JobRecord:
        rec = self.get_job(job_id)
        rec.cancel_requested = True
        return rec

    def claim_job(
        self,
        node_id: str,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        telemetry: NodeTelemetry | None = None,
    ) -> ClaimResult:
        with self.lock:
            self.claim_calls.append((node_id, telemetry))
            handler = self.claim_handler
        if handler is not None:
            return handler(node_id, lease_ttl_sec, telemetry)
        return ClaimResult(job=None, retry_after_sec=0.05)

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
    ) -> LeaseHeartbeatResult:
        with self.lock:
            self.job_heartbeats.append((job_id, node_id, fencing_token))
            handler = self.heartbeat_job_handler
        if handler is not None:
            return handler(job_id, node_id, fencing_token, lease_ttl_sec)
        return LeaseHeartbeatResult(
            abort=False,
            cancel_requested=False,
            lease_expires_at=time.time() + lease_ttl_sec,
        )

    def release_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        reason: str = "external_flock_busy",
    ) -> JobRecord:
        with self.lock:
            self.releases.append((job_id, node_id, fencing_token, reason))
            rec = self.jobs.get(job_id)
            if rec is None:
                rec = JobRecord(
                    job_id=job_id,
                    spec=JobSpec(cmd=["true"]),
                    state=JobState.QUEUED,
                )
            else:
                rec.state = JobState.QUEUED
                rec.attempts = max(0, rec.attempts - 1)
                rec.node_id = None
            return rec

    def complete_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        state: JobState | str,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        receipt: dict[str, Any] | JobReceipt | None = None,
        artifact_ids: list[str] | None = None,
    ) -> JobRecord:
        with self.lock:
            receipt_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
            self.complete_timestamps[job_id] = time.monotonic()
            self.completions.append(
                {
                    "job_id": job_id,
                    "node_id": node_id,
                    "fencing_token": fencing_token,
                    "state": str(state),
                    "exit_code": exit_code,
                    "failure_reason": failure_reason,
                    "receipt": receipt_dict,
                    "artifact_ids": list(artifact_ids or ()),
                }
            )
            rec = self.jobs.get(job_id)
            if rec is None:
                rec = JobRecord(
                    job_id=job_id,
                    spec=JobSpec(cmd=["true"]),
                    state=JobState(str(state)),
                )
            else:
                rec.state = JobState(str(state))
                rec.exit_code = exit_code
                rec.failure_reason = failure_reason
                rec.receipt = dict(receipt_dict) if receipt_dict is not None else None
                rec.artifact_ids = list(artifact_ids or ())
            return rec

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        data: bytes | str,
    ) -> dict[str, Any]:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        with self.lock:
            self.log_chunks.setdefault(job_id, []).append(raw)
            self.log_timestamps.setdefault(job_id, []).append(time.monotonic())
            total = sum(len(c) for c in self.log_chunks[job_id])
        return {"ok": True, "next_offset": total, "truncated": False}

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = 65536,
        wait_ms: int = 0,
    ) -> LogChunk:
        with self.lock:
            raw = b"".join(self.log_chunks.get(job_id, []))
        sliced = raw[offset : offset + limit]
        return LogChunk(
            offset=offset,
            next_offset=offset + len(sliced),
            data=sliced.decode("utf-8", errors="replace"),
            eof=True,
            truncated=False,
        )

    def upload_bundle(self, data: bytes, *, sha256: str | None = None) -> dict[str, Any]:
        return {"bundle_id": sha256 or "0" * 64, "sha256": sha256 or "0" * 64, "size_bytes": len(data)}

    def download_bundle(self, bundle_id: str) -> bytes:
        return b""

    def upload_artifact(
        self,
        job_id: str,
        name: str,
        data: bytes,
        *,
        node_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        with self.lock:
            self.uploaded_artifacts.append((job_id, name, data))
        return {"job_id": job_id, "name": name, "size_bytes": len(data), "sha256": "0" * 64}

    def download_artifact(self, job_id: str, name: str) -> bytes:
        return b""


class MockHandle:
    """Deterministic RunningProcessHandle double with pause/demote/cancel tracking."""

    def __init__(
        self,
        spec: ExecutionSpec,
        *,
        pgid: int,
        finish_event: threading.Event | None = None,
        exit_code: int = 0,
        pinned_cores: list[int] | None = None,
    ) -> None:
        self.spec = spec
        self._pgid = pgid
        self._finish_event = finish_event or threading.Event()
        self._exit_code = exit_code
        self._plan = PlacementPlan(
            effective_tier=spec.placement.core_tier,
            preexec_affinity=pinned_cores,
        )
        self._lock = threading.Lock()
        self._running = True
        self._paused = False
        self._demoted = False
        self.pause_calls = 0
        self.resume_calls = 0
        self.demote_calls = 0
        self.promote_calls = 0
        self.cancel_reasons: list[str] = []
        self._started_at = time.time()
        self._started_mono = time.monotonic()

    @property
    def job_id(self) -> str:
        return self.spec.job_id

    @property
    def pid(self) -> int:
        return self._pgid

    @property
    def pgid(self) -> int:
        return self._pgid

    @property
    def plan(self) -> PlacementPlan:
        return self._plan

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def is_demoted(self) -> bool:
        with self._lock:
            return self._demoted

    def demote(self) -> list[int]:
        if not self.spec.demotable:
            raise RuntimeError(f"Job {self.spec.job_id} is not demotable")
        with self._lock:
            if not self._running:
                return []
            self._demoted = True
            self.demote_calls += 1
            return [self._pgid]

    def promote(self) -> list[int]:
        with self._lock:
            if not self._running:
                return []
            self._demoted = False
            self.promote_calls += 1
            return [self._pgid]

    def pause(self) -> bool:
        if not self.spec.pausable:
            raise RuntimeError(f"Job {self.spec.job_id} is not pausable")
        with self._lock:
            if not self._running:
                return False
            self._paused = True
            self.pause_calls += 1
            return True

    def resume(self) -> bool:
        with self._lock:
            if not self._running:
                return False
            self._paused = False
            self.resume_calls += 1
            return True

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            self.cancel_reasons.append(reason)
        self._finish_event.set()

    def finish(self) -> None:
        self._finish_event.set()

    def wait(self, timeout: float | None = None) -> ExecutionReceipt:
        done = self._finish_event.wait(timeout=timeout)
        if not done:
            raise TimeoutError(f"MockHandle({self.spec.job_id}) wait timed out")
        with self._lock:
            self._running = False
            self._paused = False
            self._demoted = False
            cancelled = bool(self.cancel_reasons)
            reason = self.cancel_reasons[0] if cancelled else None
            demoted_count = self.demote_calls
            paused_count = self.pause_calls
        state = "cancelled" if cancelled else ("succeeded" if self._exit_code == 0 else "failed")
        return ExecutionReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            job_id=self.spec.job_id,
            state=state,
            exit_code=None if cancelled else self._exit_code,
            failure_reason=reason,
            started_at=self._started_at,
            finished_at=time.time(),
            duration_s=max(0.0, time.monotonic() - self._started_mono),
            peak_pgrp_footprint_mib=12.5,
            end_pgrp_footprint_mib=8.0,
            placement_tier=self._plan.effective_tier,
            legacy_lock_path=self.spec.legacy_lock_path,
            demoted_count=demoted_count,
            paused_count=paused_count,
        )


class MockExecutor:
    """Executor double returning controllable MockHandle instances per job_id."""

    def __init__(
        self,
        *,
        on_launch: Callable[[ExecutionSpec], MockHandle] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._next_pgid = 50_000
        self.handles: dict[str, MockHandle] = {}
        self.specs: dict[str, ExecutionSpec] = {}
        self.finish_events: dict[str, threading.Event] = {}
        self._on_launch = on_launch

    def launch(self, spec: ExecutionSpec) -> MockHandle:
        with self._lock:
            self.specs[spec.job_id] = spec
            if self._on_launch is not None:
                handle = self._on_launch(spec)
            else:
                pgid = self._next_pgid
                self._next_pgid += 1
                ev = self.finish_events.setdefault(spec.job_id, threading.Event())
                handle = MockHandle(spec, pgid=pgid, finish_event=ev)
            self.handles[spec.job_id] = handle
            return handle


def _make_job(
    job_id: str,
    *,
    profile: Profile = Profile.CPU,
    cmd: list[str] | None = None,
    fencing_token: int = 1,
    attempts: int = 1,
    **overrides: Any,
) -> JobRecord:
    spec = JobSpec.from_profile(profile, cmd or [sys.executable, "-c", "print('ok')"], **overrides)
    now = time.time()
    return JobRecord(
        job_id=job_id,
        spec=spec,
        state=JobState.RUNNING,
        created_at=now - 1.0,
        enqueued_at=now - 0.5,
        started_at=now,
        fencing_token=fencing_token,
        attempts=attempts,
    )


def _start_mock_evict_server(
    responses: list[dict[str, Any]],
) -> tuple[http.server.ThreadingHTTPServer, str, list[str]]:
    """Run a tiny local HTTP server exposing /v1/lifecycle/evict and /v1/lifecycle."""
    calls: list[str] = []
    idx_lock = threading.Lock()
    state = {"idx": 0}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _reply(self) -> None:
            with idx_lock:
                calls.append(f"{self.command} {self.path}")
                pos = min(state["idx"], len(responses) - 1)
                payload = responses[pos]
                if self.command == "POST":
                    state["idx"] += 1
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                self.rfile.read(length)
            self._reply()

        def do_GET(self) -> None:  # noqa: N802
            self._reply()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}", calls


# ---------------------------------------------------------------------------
# 1. Deterministic node_id, Boot Probe, Legacy Lock Auto-Resolution & Zero Deps
# ---------------------------------------------------------------------------


def test_derive_node_id_and_boot_probe_auto_lock(tmp_path: Path) -> None:
    # Hard invariant: zero forbidden ML/repo imports.
    assert "mlx" not in sys.modules
    assert "fast_shared" not in sys.modules
    assert "numpy" not in sys.modules

    assert isinstance(FakeCoordinatorClient(), CoordinatorClient)
    assert derive_node_id("My_Mac-Studio.local") == "my_mac-studio"
    assert derive_node_id("  GPU Node 01  ") == "gpu-node-01"
    derived_host = derive_node_id(None, hostname="Build-Box-02.example.lan")
    expected_suffix = hashlib.sha256(b"Build-Box-02.example.lan").hexdigest()[:6]
    assert derived_host.endswith(f"-{expected_suffix}")
    assert "build-box" not in derived_host
    assert "example" not in derived_host
    assert derive_node_id(None, hostname="Build-Box-02.example.lan") == derived_host
    assert (
        derive_node_id(None, hostname="Build-Box-02.example.lan", chip="M4 Pro", ram_gb=48.0)
        == f"m4pro-48g-{expected_suffix}"
    )
    assert derive_node_id("...") == "node"
    assert len(derive_node_id("a" * 200)) <= 128

    with pytest.raises(ValidationError):
        derive_node_id(123)  # type: ignore[arg-type]

    # Auto legacy lock resolution: M5 -> DEFAULT_M5_LOCK_PATH, M4 -> DEFAULT_M4_LOCK_PATH, Linux -> None.
    m5_probe = FakeProbe(
        hw=HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="m5-studio.local",
            node_id="m5-studio",
            brand="Apple M5 Max",
            chip_family="M5 Max",
            hw_model="Mac17,1",
            mem_gb=128.0,
            cpu_cores=16,
            perf_cores=16,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=40,
            has_nax=True,
            ane_cores=16,
            os_version="16.0",
        )
    )
    client_m5 = FakeCoordinatorClient()
    agent_m5 = WorkerAgent(
        client_m5,
        AgentConfig(
            state_dir=tmp_path / "m5",
            tags=("lab",),
            has_weights=("w1",),
            auto_scan_weights=False,
        ),
        probe=m5_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    expected_m5_id = f"m5max-128g-{hashlib.sha256(b'm5-studio.local').hexdigest()[:6]}"
    assert agent_m5.node_id == expected_m5_id
    assert "m5-studio" not in agent_m5.node_id
    agent_m5.start()
    try:
        assert len(client_m5.register_calls) == 1
        reg_id, reg_caps, reg_cfg = client_m5.register_calls[0]
        assert reg_id == expected_m5_id
        assert reg_caps.has_nax is True
        assert reg_caps.gpu_cores == 40
        assert reg_caps.tags == ["lab"]
        assert reg_caps.has_weights == ["w1"]
        assert reg_cfg is not None
        assert reg_cfg.legacy_gpu_lock_path == DEFAULT_M5_LOCK_PATH
    finally:
        agent_m5.shutdown(grace_sec=0.5)

    # M4 Darwin -> DEFAULT_M4_LOCK_PATH.
    client_m4 = FakeCoordinatorClient()
    agent_m4 = WorkerAgent(
        client_m4,
        AgentConfig(state_dir=tmp_path / "m4", auto_scan_weights=False),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent_m4.start()
    try:
        assert client_m4.register_calls[0][2] is not None
        assert client_m4.register_calls[0][2].legacy_gpu_lock_path == DEFAULT_M4_LOCK_PATH
    finally:
        agent_m4.shutdown(grace_sec=0.5)

    # Linux / no GPU -> legacy_gpu_lock_path is None.
    linux_probe = FakeProbe(
        hw=HostHardwareProfile(
            os="linux",
            arch="x86_64",
            hostname="linux-worker.internal",
            node_id="linux-worker",
            brand="AMD EPYC",
            chip_family=None,
            hw_model="epyc",
            mem_gb=64.0,
            cpu_cores=32,
            perf_cores=32,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=0,
            has_nax=False,
            ane_cores=0,
            os_version="6.8",
        )
    )
    client_lin = FakeCoordinatorClient()
    agent_lin = WorkerAgent(
        client_lin,
        AgentConfig(state_dir=tmp_path / "lin", auto_scan_weights=False),
        probe=linux_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    expected_lin_id = f"x86_64-64g-{hashlib.sha256(b'linux-worker.internal').hexdigest()[:6]}"
    agent_lin.start()
    try:
        assert agent_lin.node_id == expected_lin_id
        assert "linux-worker" not in agent_lin.node_id
        assert client_lin.register_calls[0][2] is not None
        assert client_lin.register_calls[0][2].legacy_gpu_lock_path is None
    finally:
        agent_lin.shutdown(grace_sec=0.5)


def test_heartbeat_404_reregisters_and_syncs_operator_drain(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    hb_count = 0

    def _hb_handler(node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        nonlocal hb_count
        hb_count += 1
        if hb_count == 1:
            raise NotFoundError("coordinator restarted")
        rec = client.nodes[node_id]
        rec.telemetry = telemetry
        rec.config.drain = True
        return rec

    client.heartbeat_node_handler = _hb_handler
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            burden_interval_sec=0.05,
            claim_poll_sec=0.05,
            legacy_gpu_lock_path=None,
        ),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.register_calls) >= 2, message="expected 404 re-register")
        _wait_until(lambda: hb_count >= 2, message="expected 2nd heartbeat syncing drain")
        # After operator drain=True synced, claims stop.
        claims_after_drain = len(client.claim_calls)
        time.sleep(0.15)
        assert len(client.claim_calls) <= claims_after_drain + 1
    finally:
        agent.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 2. Strict Reservation State Machine (Pause + Drain + Evict + Quiesce + Resume)
# ---------------------------------------------------------------------------


def test_strict_reservation_pauses_drains_evicts_quiesces_and_resumes(tmp_path: Path) -> None:
    # Real local HTTP server verifying IdleEvictHttpHook P1-5 contract:
    # 1st POST returns evicted=False, state=LOADED, active_requests=1 -> must retry!
    # 2nd POST returns evicted=True, state=UNLOADED, active_requests=0 -> succeeds!
    httpd, server_url, evict_http_calls = _start_mock_evict_server(
        [
            {"evicted": False, "lifecycle": {"state": "LOADED", "active_requests": 1}},
            {"evicted": True, "lifecycle": {"state": "UNLOADED", "active_requests": 0}},
        ]
    )
    try:
        client = FakeCoordinatorClient()
        probe = FakeProbe()
        mock_exec = MockExecutor()

        cpu_pausable = _make_job("cpu-pause", profile=Profile.CPU, pausable=True)
        cpu_nonpausable = _make_job("cpu-drain", profile=Profile.CPU, pausable=False)
        bench_job = _make_job("bench-1", profile=Profile.BENCH, quiesce="strict", min_free_mem_gb=6.0)
        client.jobs["bench-1"] = bench_job

        # Contender present during initial quiescence checks, cleared once evictor runs.
        quiesce_checks = {"count": 0}
        quiesce_ready = threading.Event()

        def _quiesce_checker(**kwargs: Any) -> QuiescenceReport:
            quiesce_checks["count"] += 1
            if not quiesce_ready.is_set():
                return QuiescenceReport(
                    quiescent=False,
                    contender_count=1,
                    categories=["browser"],
                    contenders=[
                        ContenderProcess(
                            pid=9999,
                            ppid=1,
                            pgid=9999,
                            cpu_pct=12.0,
                            category="browser",
                            command="Chromium Helper",
                        )
                    ],
                    agx_util_pct=0.0,
                    external_flock_held=False,
                    reason="external_contenders:browser",
                )
            return QuiescenceReport(
                quiescent=True,
                contender_count=0,
                categories=[],
                contenders=[],
                agx_util_pct=1.0,
                external_flock_held=False,
                reason="quiescent",
            )

        claim_stage = {"n": 0}

        def _claim_handler(
            node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
        ) -> ClaimResult:
            claim_stage["n"] += 1
            n = claim_stage["n"]
            if n == 1:
                return ClaimResult(job=cpu_pausable)
            if n == 2:
                return ClaimResult(job=cpu_nonpausable)
            if n == 3:
                return ClaimResult(
                    job=None,
                    needs_strict_drain=True,
                    reserved_job_id="bench-1",
                    retry_after_sec=0.05,
                    reason="strict_needs_drain",
                )
            if n == 4:
                # Must only be called AFTER pause, drain, eviction, and strict quiescence!
                assert mock_exec.handles["cpu-pause"].is_paused is True
                assert mock_exec.handles["cpu-drain"].is_running is False
                assert len(evict_http_calls) >= 2
                assert quiesce_ready.is_set()
                return ClaimResult(job=bench_job)
            return ClaimResult(job=None, retry_after_sec=0.05)

        client.claim_handler = _claim_handler
        evictor = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.05)

        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "state",
                legacy_gpu_lock_path=None,
                evict_server_urls=(server_url,),
                burden_interval_sec=0.5,
                claim_poll_sec=0.03,
                strict_drain_timeout_sec=5.0,
                strict_quiesce_wait_sec=5.0,
            ),
            probe=probe,
            executor=mock_exec,  # type: ignore[arg-type]
            evictor=evictor,
            quiescence_checker=_quiesce_checker,
        )
        agent.start()
        try:
            # Wait for cpu-pause to be paused while cpu-drain is still running.
            _wait_until(
                lambda: "cpu-pause" in mock_exec.handles and mock_exec.handles["cpu-pause"].is_paused,
                message="pausable CPU job was not paused during strict reservation",
            )
            assert mock_exec.handles["cpu-pause"].pause_calls == 1
            assert mock_exec.handles["cpu-drain"].pause_calls == 0
            assert "bench-1" not in mock_exec.handles

            # Let non-pausable CPU job finish draining.
            mock_exec.handles["cpu-drain"].finish()

            # Wait until HTTP eviction reaches UNLOADED (at least 2 POSTs).
            _wait_until(
                lambda: len(evict_http_calls) >= 2,
                message="IdleEvictHttpHook did not retry until UNLOADED",
            )
            # Bench must STILL wait while external contender is present.
            time.sleep(0.1)
            assert "bench-1" not in mock_exec.handles

            # Clear external contender -> strict quiescence passes -> bench launches!
            probe.update_sample(swap_used_mib=110.0, swap_delta_10s_mib=0.0)
            quiesce_ready.set()
            _wait_until(lambda: "bench-1" in mock_exec.handles, message="bench job did not launch")

            # While bench runs, cpu-pause stays paused.
            assert mock_exec.handles["cpu-pause"].is_paused is True
            assert mock_exec.handles["cpu-pause"].resume_calls == 0

            # Complete bench job -> cpu-pause MUST be resumed in finally!
            probe.update_sample(swap_used_mib=115.0, swap_delta_10s_mib=0.0)
            mock_exec.handles["bench-1"].finish()

            _wait_until(
                lambda: mock_exec.handles["cpu-pause"].resume_calls == 1,
                message="paused CPU job was not resumed after bench completion",
            )
            assert mock_exec.handles["cpu-pause"].is_paused is False

            # Finish paused CPU job cleanly and verify bench receipt.
            mock_exec.handles["cpu-pause"].finish()
            _wait_until(
                lambda: any(c["job_id"] == "bench-1" for c in client.completions),
                message="bench completion not recorded",
            )
            bench_comp = next(c for c in client.completions if c["job_id"] == "bench-1")
            assert bench_comp["state"] == "succeeded"
            receipt = JobReceipt.from_dict(bench_comp["receipt"])
            assert receipt.evicted_servers == [server_url]
            assert receipt.quiesce_mode == "strict"
            assert receipt.swap_delta_mib == pytest.approx(5.0)
        finally:
            for h in list(mock_exec.handles.values()):
                h.finish()
            agent.shutdown(grace_sec=1.0)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_strict_reservation_aborts_resumes_and_heartbeats_contended_on_timeout(
    tmp_path: Path,
) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    cpu_pausable = _make_job("cpu-p", profile=Profile.CPU, pausable=True)
    claim_stage = {"n": 0}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        claim_stage["n"] += 1
        if claim_stage["n"] == 1:
            return ClaimResult(job=cpu_pausable)
        if claim_stage["n"] == 2:
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-blocked",
                retry_after_sec=0.05,
            )
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    # Permanent external contention blocks strict quiescence until timeout.
    always_contended = lambda **_: QuiescenceReport(  # noqa: E731
        quiescent=False,
        contender_count=1,
        categories=["browser"],
        contenders=[],
        agx_util_pct=20.0,
        external_flock_held=False,
        reason="external_contenders:browser",
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=1.0,
            claim_poll_sec=0.03,
            strict_drain_timeout_sec=1.0,
            strict_quiesce_wait_sec=0.12,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        quiescence_checker=always_contended,
    )
    agent.start()
    try:
        # Paused CPU job should be paused then resumed once strict quiescence times out.
        _wait_until(
            lambda: (
                "cpu-p" in mock_exec.handles
                and mock_exec.handles["cpu-p"].pause_calls == 1
                and mock_exec.handles["cpu-p"].resume_calls == 1
            ),
            message="paused job was not resumed after strict quiescence timeout",
        )
        _wait_until(
            lambda: any(
                tel.burden_state == BurdenState.CONTENDED_EXTERNAL
                for _, tel in client.node_heartbeats
            ),
            message="CONTENDED_EXTERNAL heartbeat was not pushed on strict quiescence failure",
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_direct_strict_claim_releases_when_eviction_or_quiescence_fails(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()
    bench_job = _make_job("bench-direct", profile=Profile.BENCH, quiesce="strict", fencing_token=3)

    dispatched = {"done": False}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    class _BusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=2,
                attempts=1,
                elapsed_ms=5.0,
                reason="server_busy",
            )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:9999",),
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.1,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=_BusyEvictor(),
    )
    agent.start()
    try:
        _wait_until(
            lambda: len(client.releases) == 1,
            message="direct strict job was not released on eviction failure",
        )
        assert client.releases[0] == ("bench-direct", agent.node_id, 3, "strict_quiescence_contended")
        assert "bench-direct" not in mock_exec.handles
        assert any(
            tel.burden_state == BurdenState.CONTENDED_EXTERNAL
            for _, tel in client.node_heartbeats
        )
    finally:
        agent.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 3. PGID-Wide Soft Demotion & Refcounted Re-Promotion + Fork-Straggler Guard
# ---------------------------------------------------------------------------


def test_soft_demotion_refcounted_repromotion_and_straggler_guard(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    cpu_demotable = _make_job("cpu-dem", profile=Profile.CPU, demotable=True)
    cpu_pinned = _make_job("cpu-nodem", profile=Profile.CPU, demotable=False)
    gpu_1 = _make_job("gpu-1", profile=Profile.GPU, quiesce=QuiesceMode.SOFT)
    soft_2 = _make_job(
        "soft-2",
        profile=Profile.ANE,
        quiesce=QuiesceMode.SOFT,
        demotable=False,
    )

    queue_to_dispatch: list[JobRecord] = [cpu_demotable, cpu_pinned]
    q_lock = threading.Lock()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        with q_lock:
            if queue_to_dispatch:
                return ClaimResult(job=queue_to_dispatch.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.06,
            claim_poll_sec=0.02,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: "cpu-dem" in mock_exec.handles and "cpu-nodem" in mock_exec.handles,
            message="initial CPU jobs did not start",
        )
        assert mock_exec.handles["cpu-dem"].is_demoted is False
        assert mock_exec.handles["cpu-nodem"].demote_calls == 0

        # Launch gpu-1 -> cpu-dem must be demoted; cpu-nodem must stay untouched.
        with q_lock:
            queue_to_dispatch.append(gpu_1)
        _wait_until(
            lambda: "gpu-1" in mock_exec.handles and mock_exec.handles["cpu-dem"].is_demoted,
            message="cpu-dem was not demoted when gpu-1 started",
        )
        assert mock_exec.handles["cpu-nodem"].demote_calls == 0

        # Launch overlapping soft-2 while gpu-1 is still active (refcount = 2).
        with q_lock:
            queue_to_dispatch.append(soft_2)
        _wait_until(lambda: "soft-2" in mock_exec.handles, message="soft-2 did not start")

        # Finish gpu-1: soft-2 is STILL active (refcount = 1), so cpu-dem MUST NOT be promoted!
        mock_exec.handles["gpu-1"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "gpu-1" for c in client.completions),
            message="gpu-1 completion missing",
        )
        demotes_before_straggler = mock_exec.handles["cpu-dem"].demote_calls
        assert mock_exec.handles["cpu-dem"].is_demoted is True
        assert mock_exec.handles["cpu-dem"].promote_calls == 0

        # Fork-straggler guard in burden loop re-applies demote() while soft-2 stays active!
        _wait_until(
            lambda: mock_exec.handles["cpu-dem"].demote_calls > demotes_before_straggler,
            message="PGID fork-straggler guard did not re-apply demote()",
        )
        assert mock_exec.handles["cpu-dem"].promote_calls == 0

        # Finish soft-2 -> refcount hits 0 -> cpu-dem MUST be promoted!
        mock_exec.handles["soft-2"].finish()
        _wait_until(
            lambda: mock_exec.handles["cpu-dem"].promote_calls == 1,
            message="cpu-dem was not re-promoted after all overlapping soft/GPU jobs finished",
        )
        assert mock_exec.handles["cpu-dem"].is_demoted is False
        assert mock_exec.handles["cpu-nodem"].demote_calls == 0
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


# ---------------------------------------------------------------------------
# 4. Non-Blocking LegacyLockBusyError -> CONTENDED_EXTERNAL + release_job
# ---------------------------------------------------------------------------


def test_legacy_lock_busy_pushes_contended_heartbeat_and_releases_without_burning_retries(
    tmp_path: Path,
) -> None:
    lock_file = tmp_path / "m4_test.lock"
    lock_file.write_text("", encoding="utf-8")

    # Hold exclusive flock externally (simulating a standalone legacy script).
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        client = FakeCoordinatorClient()
        probe = FakeProbe()
        gpu_job = _make_job(
            "gpu-lock-test",
            profile=Profile.GPU,
            cmd=[sys.executable, "-c", "print('should not run')"],
            fencing_token=7,
            attempts=1,
        )
        client.jobs["gpu-lock-test"] = gpu_job

        dispatched = {"done": False}

        def _claim_handler(
            node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
        ) -> ClaimResult:
            if not dispatched["done"]:
                dispatched["done"] = True
                return ClaimResult(job=gpu_job)
            return ClaimResult(job=None, retry_after_sec=0.05)

        client.claim_handler = _claim_handler

        # Use REAL JobExecutor so real LegacyFlockGuard raises LegacyLockBusyError!
        real_executor = JobExecutor()
        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "state",
                legacy_gpu_lock_path=str(lock_file),
                burden_interval_sec=1.0,
                claim_poll_sec=0.03,
            ),
            probe=probe,
            executor=real_executor,
        )
        agent.start()
        try:
            _wait_until(
                lambda: len(client.releases) == 1,
                message="job was not released on LegacyLockBusyError",
            )
            assert client.releases[0] == (
                "gpu-lock-test",
                agent.node_id,
                7,
                "external_flock_busy",
            )
            # Zero complete_job calls and zero retries burned!
            assert client.completions == []
            assert client.jobs["gpu-lock-test"].attempts == 0
            assert client.jobs["gpu-lock-test"].state == JobState.QUEUED

            # Immediate CONTENDED_EXTERNAL heartbeat with external_flock_held=True.
            contended_hbs = [
                tel
                for _, tel in client.node_heartbeats
                if tel.burden_state == BurdenState.CONTENDED_EXTERNAL
                and tel.external_flock_held is True
            ]
            assert len(contended_hbs) >= 1
        finally:
            agent.shutdown(grace_sec=1.0)
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)


def test_legacy_lock_busy_mock_executor_raises_sets_cooldown(tmp_path: Path) -> None:
    """Also verify LegacyLockBusyError handling cleanly triggers cooldown even if flock releases immediately."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    gpu_job = _make_job("gpu-busy-2", profile=Profile.GPU, fencing_token=2)

    class _BusyLockExecutor:
        def launch(self, spec: ExecutionSpec) -> Any:
            raise LegacyLockBusyError("busy", lock_path=str(tmp_path / "l.lock"))

    dispatched = {"done": False}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=gpu_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=str(tmp_path / "l.lock"),
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
        ),
        probe=probe,
        executor=_BusyLockExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.releases) == 1)
        assert client.releases[0][3] == "external_flock_busy"
        assert client.completions == []
        # Subsequent burden heartbeat within 5s cooldown keeps external_flock_held=True.
        _wait_until(lambda: len(client.node_heartbeats) >= 2)
        assert client.node_heartbeats[-1][1].external_flock_held is True
        assert client.node_heartbeats[-1][1].burden_state == BurdenState.CONTENDED_EXTERNAL
    finally:
        agent.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 5. Lease Heartbeat FencingAbortError (409) & cancel_requested=True
# ---------------------------------------------------------------------------


def test_lease_heartbeat_fencing_abort_cancels_and_skips_complete_logs_and_artifacts(
    tmp_path: Path,
) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    artifact_calls: list[str] = []

    class _SpySyncer:
        def materialize_for_job(self, job: JobRecord, c: CoordinatorClient, work_root: Path) -> Path:
            return tmp_path

        def collect_artifacts(
            self,
            job: JobRecord,
            workdir: Path,
            c: CoordinatorClient,
            *,
            node_id: str,
            fencing_token: int,
        ) -> list[str]:
            artifact_calls.append(job.job_id)
            return ["artifacts.tar.gz"]

        def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
            return None

    # Child prints a line, sleeps, and prints another line on SIGTERM (which must NOT be shipped after 409!).
    script = (
        "import signal, sys, time\n"
        "def _on_term(_s, _f):\n"
        "    print('AFTER_ABORT_MARKER', flush=True)\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "print('STARTED_OK', flush=True)\n"
        "time.sleep(30)\n"
    )
    job = _make_job(
        "job-fence-409",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", script],
        fencing_token=4,
        kill_grace_sec=1.0,
        artifacts=["*.txt"],
    )

    dispatched = {"done": False}
    hb_calls = {"n": 0}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    def _hb_job_handler(
        job_id: str, node_id: str, fencing_token: int, lease_ttl_sec: float
    ) -> LeaseHeartbeatResult:
        hb_calls["n"] += 1
        if hb_calls["n"] >= 2:
            raise FencingAbortError("stale fencing_token")
        return LeaseHeartbeatResult(abort=False, cancel_requested=False)

    client.claim_handler = _claim_handler
    client.heartbeat_job_handler = _hb_job_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.03,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.05,
            log_flush_interval_sec=0.04,
        ),
        probe=probe,
        executor=JobExecutor(),
        syncer=_SpySyncer(),
    )
    agent.start()
    try:
        # Wait until heartbeat triggered 409 and job thread cleaned up.
        _wait_until(lambda: hb_calls["n"] >= 2, message="lease heartbeat did not fire")
        _wait_until(
            lambda: "job-fence-409" not in agent._active_jobs,  # noqa: SLF001
            message="job did not terminate promptly on 409 FencingAbortError",
        )
        # On 409: complete_job, artifact upload, and final log flush MUST be skipped!
        assert client.completions == []
        assert artifact_calls == []
        shipped = b"".join(client.log_chunks.get("job-fence-409", []))
        assert b"AFTER_ABORT_MARKER" not in shipped
    finally:
        agent.shutdown(grace_sec=1.0)


def test_lease_heartbeat_abort_flag_and_cancel_requested(tmp_path: Path) -> None:
    # Subtest A: LeaseHeartbeatResult(abort=True) skips complete_job just like 409.
    client_abort = FakeCoordinatorClient()
    mock_exec_abort = MockExecutor()
    job_a = _make_job("job-abort-flag", profile=Profile.CPU, fencing_token=1)
    sent_a = {"done": False}
    client_abort.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_a)
        if not sent_a["done"] and not sent_a.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_abort.heartbeat_job_handler = lambda jid, n, ft, ttl: LeaseHeartbeatResult(
        abort=True, reason="lease_reaped"
    )
    agent_a = WorkerAgent(
        client_abort,
        AgentConfig(
            state_dir=tmp_path / "a",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=mock_exec_abort,  # type: ignore[arg-type]
    )
    agent_a.start()
    try:
        _wait_until(
            lambda: "job-abort-flag" in mock_exec_abort.handles
            and "job-abort-flag" not in agent_a._active_jobs,  # noqa: SLF001
        )
        assert mock_exec_abort.handles["job-abort-flag"].cancel_reasons == ["fencing_abort"]
        assert client_abort.completions == []
    finally:
        agent_a.shutdown(grace_sec=0.5)

    # Subtest B: LeaseHeartbeatResult(cancel_requested=True) cancels handle AND calls complete_job(cancelled).
    client_cancel = FakeCoordinatorClient()
    mock_exec_cancel = MockExecutor()
    job_c = _make_job("job-cancel-req", profile=Profile.CPU, fencing_token=2)
    sent_c = {"done": False}
    client_cancel.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_c)
        if not sent_c["done"] and not sent_c.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_cancel.heartbeat_job_handler = lambda jid, n, ft, ttl: LeaseHeartbeatResult(
        abort=False, cancel_requested=True
    )
    agent_c = WorkerAgent(
        client_cancel,
        AgentConfig(
            state_dir=tmp_path / "c",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=mock_exec_cancel,  # type: ignore[arg-type]
    )
    agent_c.start()
    try:
        _wait_until(
            lambda: any(c["job_id"] == "job-cancel-req" for c in client_cancel.completions),
            message="cancelled job did not report complete_job",
        )
        assert mock_exec_cancel.handles["job-cancel-req"].cancel_reasons == ["cancelled"]
        comp = client_cancel.completions[0]
        assert comp["state"] == "cancelled"
        assert comp["failure_reason"] == "cancelled"
    finally:
        agent_c.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 6. Soft Backpressure (BurdenState.PRESSURED)
# ---------------------------------------------------------------------------


def test_soft_backpressure_leaves_running_jobs_untouched_and_pauses_claims(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    job_1 = _make_job("cpu-running", profile=Profile.CPU)
    job_2 = _make_job("cpu-waiting", profile=Profile.CPU)

    ready_queue: list[JobRecord] = [job_1]
    q_lock = threading.Lock()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        with q_lock:
            if ready_queue:
                return ClaimResult(job=ready_queue.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: "cpu-running" in mock_exec.handles)

        # Trigger critical pressure (vm_pressure="critical" + thermal="critical") and enqueue job_2.
        probe.update_sample(vm_pressure="critical", thermal_state="critical")
        _wait_until(
            lambda: any(
                tel.burden_state == BurdenState.PRESSURED and tel.vm_pressure == "critical"
                for _, tel in client.node_heartbeats
            ),
            message="expected PRESSURED heartbeat with vm_pressure='critical'",
        )

        claims_while_pressured_start = len(client.claim_calls)
        with q_lock:
            ready_queue.append(job_2)

        time.sleep(0.15)
        # Running job MUST be completely untouched, and job_2 MUST NOT be claimed under critical pressure!
        assert mock_exec.handles["cpu-running"].is_running is True
        assert mock_exec.handles["cpu-running"].cancel_reasons == []
        assert mock_exec.handles["cpu-running"].pause_calls == 0
        assert "cpu-waiting" not in mock_exec.handles
        assert len(client.claim_calls) == claims_while_pressured_start

        # Clear pressure -> job_2 is immediately claimed!
        probe.update_sample(vm_pressure="normal", thermal_state="nominal")
        _wait_until(
            lambda: "cpu-waiting" in mock_exec.handles,
            message="job_2 was not claimed after pressure cleared",
        )
        mock_exec.handles["cpu-running"].finish()
        mock_exec.handles["cpu-waiting"].finish()
        _wait_until(lambda: len(client.completions) == 2)
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_soft_pressure_single_authority_blocks_normal_but_admits_urgent_gpu(
    tmp_path: Path,
) -> None:
    """Verify agent + real StateStore/scheduler parity under soft PRESSURED:
    normal priority>=0 CPU/GPU and strict bench jobs stay blocked while running jobs stay
    untouched, and an explicit urgent priority<0 non-strict GPU job (reported eligible by
    `status --why`) is admitted immediately without split-brain stalling.
    """
    store = StateStore(tmp_path / "soft_pressure.db")

    class _SoftStoreClient(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: NodeCapabilities,
            *,
            config: NodeConfig | None = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    client = _SoftStoreClient()
    probe = FakeProbe(
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=24.0,
            total_mem_gb=48.0,
            swap_used_mib=0.0,
            swap_total_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="warning",
            thermal_state="serious",
            cpu_load_1m=1.0,
            cpu_util_pct=5.0,
            agx_device_util_pct=0.0,
            agx_renderer_util_pct=0.0,
            agx_alloc_mem_gb=0.0,
            agx_in_use_mem_gb=0.0,
            agx_recovery_count=0,
            gpu_active_mhz=0.0,
            gpu_cltm_clamped_frac=0.5,
            gpu_power_w=1.0,
            power_mode="automatic",
            sample_ms=0.2,
        )
    )
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-soft",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: (node := store.get_node("m4-soft")) is not None
            and node.telemetry.burden_state == BurdenState.PRESSURED
            and node.telemetry.vm_pressure == "warn",
            message="expected node registered in soft PRESSURED state with normalized vm_pressure='warn'",
        )
        normal_cpu = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "cpu"], priority=0, min_free_mem_gb=1.0),
            job_id="normal-cpu",
        )
        normal_gpu = store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["echo", "gpu"], priority=0, min_free_mem_gb=1.0),
            job_id="normal-gpu",
        )
        strict_urgent = store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["echo", "bench"], quiesce="strict", priority=-5, min_free_mem_gb=1.0),
            job_id="strict-urgent",
        )
        time.sleep(0.15)
        assert store.get_job(normal_cpu.job_id).state == JobState.QUEUED
        assert store.get_job(normal_gpu.job_id).state == JobState.QUEUED
        assert store.get_job(strict_urgent.job_id).state == JobState.QUEUED

        # Urgent non-strict GPU job is eligible in status --why AND claimed by agent!
        # Verify eligibility deterministically before/around agent claim to avoid a load race
        # where the background claim loop pops urgent_gpu before build_cluster_status() runs.
        urgent_gpu = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["echo", "urgent"],
                priority=-5,
                quiesce=QuiesceMode.SOFT,
                min_free_mem_gb=1.0,
            ),
            job_id="urgent-gpu",
        )
        st = store.build_cluster_status(include_why=True)
        urg_rank = next((r for r in st.rankings if r["job_id"] == urgent_gpu.job_id), None)
        if urg_rank is not None:
            assert any(e["node_id"] == "m4-soft" for e in urg_rank["eligible_nodes"])
        else:
            # Already claimed by the agent loop on a fast tick -> verify running/finished state.
            assert store.get_job(urgent_gpu.job_id).state in (
                JobState.RUNNING,
                JobState.SUCCEEDED,
            )

        _wait_until(
            lambda: urgent_gpu.job_id in mock_exec.handles,
            timeout=3.0,
            message="expected urgent priority<0 non-strict GPU job to be claimed under soft pressure",
        )
        assert store.get_job(normal_cpu.job_id).state == JobState.QUEUED
        assert store.get_job(normal_gpu.job_id).state == JobState.QUEUED
        assert store.get_job(strict_urgent.job_id).state == JobState.QUEUED
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=2.0)
        store.close()


# ---------------------------------------------------------------------------
# 7. Graceful SIGTERM / Shutdown Drain (Within Grace & Past Grace)
# ---------------------------------------------------------------------------


def test_graceful_shutdown_drains_within_grace_and_stops_claiming(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    started_flag = tmp_path / "j1.started"
    j1 = _make_job(
        "drain-fast",
        profile=Profile.CPU,
        cmd=[
            sys.executable,
            "-c",
            f"from pathlib import Path; import time; Path({str(started_flag)!r}).write_text('1'); time.sleep(0.18); print('done')",
        ],
    )
    j2 = _make_job("drain-never-claimed", profile=Profile.CPU)

    queue_jobs = [j1, j2]
    q_lock = threading.Lock()
    allow_j2 = threading.Event()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        with q_lock:
            if queue_jobs and (queue_jobs[0].job_id == "drain-fast" or allow_j2.is_set()):
                return ClaimResult(job=queue_jobs.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.1,
            claim_poll_sec=0.02,
            drain_grace_sec=3.0,
        ),
        probe=probe,
        executor=JobExecutor(),
    )
    agent.start()
    _wait_until(lambda: started_flag.exists(), message="drain-fast did not start")

    # Request drain + shutdown: allow_j2 becomes True right after drain starts, yet j2 MUST NOT be claimed!
    agent.request_drain()
    allow_j2.set()
    agent.shutdown(grace_sec=3.0)

    assert len(client.completions) == 1
    assert client.completions[0]["job_id"] == "drain-fast"
    assert client.completions[0]["state"] == "succeeded"
    assert any(tel.burden_state == BurdenState.DRAINING for _, tel in client.node_heartbeats)


def test_sigterm_run_forever_cancels_stragglers_past_grace(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    started_flag = tmp_path / "slow.started"
    slow_job = _make_job(
        "straggler-1",
        profile=Profile.CPU,
        cmd=[
            sys.executable,
            "-c",
            f"from pathlib import Path; import time; Path({str(started_flag)!r}).write_text('1'); time.sleep(30)",
        ],
        kill_grace_sec=0.3,
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=slow_job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.1,
            claim_poll_sec=0.02,
            drain_grace_sec=0.15,
        ),
        probe=probe,
        executor=JobExecutor(),
    )

    def _send_sigterm_when_started() -> None:
        _wait_until(lambda: started_flag.exists(), timeout=5.0)
        os.kill(os.getpid(), signal.SIGTERM)

    trigger = threading.Thread(target=_send_sigterm_when_started, daemon=True)
    trigger.start()

    t0 = time.monotonic()
    agent.run_forever()
    elapsed = time.monotonic() - t0
    trigger.join(timeout=2.0)

    assert elapsed < 4.0
    assert len(client.completions) == 1
    comp = client.completions[0]
    assert comp["job_id"] == "straggler-1"
    assert comp["state"] == "cancelled"
    assert comp["failure_reason"] == "agent_shutdown"


# ---------------------------------------------------------------------------
# 8. Live Log Shipping, Artifact Upload & Full JobReceipt Assembly
# ---------------------------------------------------------------------------


def test_live_log_shipping_artifacts_and_full_job_receipt(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=40.0,
        swap_used_mib=200.0,
        agx_device_util_pct=2.0,
        gpu_cltm_clamped_frac=0.05,
        thermal_state="nominal",
    )

    workdir = tmp_path / "work_src"
    workdir.mkdir()
    sync_events: list[str] = []

    class _FakeSyncer:
        def materialize_for_job(self, job: JobRecord, c: CoordinatorClient, work_root: Path) -> Path:
            sync_events.append(f"materialize:{job.job_id}")
            return workdir

        def collect_artifacts(
            self,
            job: JobRecord,
            wd: Path,
            c: CoordinatorClient,
            *,
            node_id: str,
            fencing_token: int,
        ) -> list[str]:
            sync_events.append(f"collect:{job.job_id}:{node_id}:{fencing_token}")
            out_file = wd / "result.json"
            assert out_file.exists()
            c.upload_artifact(
                job.job_id,
                "artifacts.tar.gz",
                out_file.read_bytes(),
                node_id=node_id,
                fencing_token=fencing_token,
            )
            return ["artifacts.tar.gz"]

        def cleanup_workdir(self, job: JobRecord, wd: Path) -> None:
            sync_events.append(f"cleanup:{job.job_id}")

    script = (
        "from pathlib import Path; import sys\n"
        "print('LINE_ONE_STDOUT', flush=True)\n"
        "print('LINE_TWO_STDERR', file=sys.stderr, flush=True)\n"
        "Path('result.json').write_text('{\"ok\":true}', encoding='utf-8')\n"
    )
    job = _make_job(
        "job-full-receipt",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", script],
        cwd=str(workdir),
        fencing_token=9,
        attempts=2,
        artifacts=["result.json"],
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            log_flush_interval_sec=0.05,
        ),
        probe=probe,
        executor=JobExecutor(),
        syncer=_FakeSyncer(),
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.completions) == 1, message="job did not complete")
        _wait_until(
            lambda: "cleanup:job-full-receipt" in sync_events,
            message="cleanup_workdir did not run",
        )
    finally:
        agent.shutdown(grace_sec=1.0)

    # Verify all logs arrived BEFORE complete_job.
    raw_logs = b"".join(client.log_chunks["job-full-receipt"]).decode("utf-8")
    assert "LINE_ONE_STDOUT" in raw_logs
    assert "LINE_TWO_STDERR" in raw_logs
    assert max(client.log_timestamps["job-full-receipt"]) <= client.complete_timestamps["job-full-receipt"]

    # Verify syncer hooks and full JobReceipt schema.
    assert sync_events == [
        "materialize:job-full-receipt",
        f"collect:job-full-receipt:{agent.node_id}:9",
        "cleanup:job-full-receipt",
    ]
    comp = client.completions[0]
    assert comp["state"] == "succeeded"
    assert comp["exit_code"] == 0
    assert comp["artifact_ids"] == ["artifacts.tar.gz"]

    receipt = JobReceipt.from_dict(comp["receipt"])
    assert receipt.schema_version == RECEIPT_SCHEMA_VERSION
    assert receipt.job_id == "job-full-receipt"
    assert receipt.node_id == agent.node_id
    assert receipt.attempt == 2
    assert receipt.fencing_token == 9
    assert receipt.free_uma_start_gb == pytest.approx(40.0)
    assert receipt.swap_start_mib == pytest.approx(200.0)
    assert receipt.swap_delta_mib == pytest.approx(0.0)
    assert receipt.artifact_names == ["artifacts.tar.gz"]
    assert receipt.duration_sec is not None and receipt.duration_sec >= 0.0
    assert receipt.placement_backend != ""


# ---------------------------------------------------------------------------
# 9. launchd (ProcessType=Interactive) & Rootless systemd --user Templates
# ---------------------------------------------------------------------------


def test_render_launchd_plist_and_systemd_unit_and_default_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "fw state"
    state_dir.mkdir()
    program_args = [
        sys.executable,
        "-m",
        "fast_worker.cli",
        "agent",
        "--state-dir",
        str(state_dir),
        "--token-file",
        str(state_dir / "token"),
    ]

    # launchd plist checks (K10 ProcessType=Interactive, zero --token argv).
    plist_xml = render_launchd_plist(
        role="agent",
        program_args=program_args,
        state_dir=state_dir,
        env_path="/usr/local/bin:/usr/bin:/bin",
    )
    parsed = plistlib.loads(plist_xml.encode("utf-8"))
    assert parsed["ProcessType"] == "Interactive"
    assert parsed["Label"] == "com.fast-silicon.fast-worker.agent"
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["ThrottleInterval"] == 5
    assert parsed["ProgramArguments"] == program_args
    assert parsed["EnvironmentVariables"]["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert "--token" not in parsed["ProgramArguments"]
    assert not any(a.startswith("--token=") for a in parsed["ProgramArguments"])

    # Rootless systemd --user unit checks (KillMode=mixed, zero negative OOMScoreAdjust).
    unit_text = render_systemd_unit(
        role="up",
        program_args=program_args,
        state_dir=state_dir,
    )
    assert "[Unit]" in unit_text
    assert "[Service]" in unit_text
    assert "[Install]" in unit_text
    assert "Type=simple" in unit_text
    assert "KillMode=mixed" in unit_text
    assert "Restart=on-failure" in unit_text
    assert "RestartSec=5" in unit_text
    assert "TimeoutStopSec=45" in unit_text
    assert "WantedBy=default.target" in unit_text
    assert "OOMScoreAdjust=-" not in unit_text
    assert "OOMScoreAdjust" not in unit_text
    assert "--token " not in unit_text
    assert "--token=" not in unit_text
    # Space-containing state_dir: WorkingDirectory is unquoted (%-escaped); Environment quotes spaces without doubling $.
    canonical_state = os.path.realpath(str(state_dir))
    assert f"WorkingDirectory={canonical_state}" in unit_text
    assert f'WorkingDirectory="{canonical_state}"' not in unit_text
    assert f'Environment="FAST_WORKER_STATE_DIR={canonical_state}"' in unit_text

    # Special chars ($ and %) in state_dir: WorkingDirectory has no quotes & %% for %,
    # Environment does NOT double $ to $$, while ExecStart DOES double $ to $$.
    special_state = tmp_path / "fw $dir %1"
    special_state.mkdir()
    special_canonical = os.path.realpath(str(special_state))
    special_unit = render_systemd_unit(
        role="agent",
        program_args=[
            sys.executable,
            "-m",
            "fast_worker.cli",
            "agent",
            "--state-dir",
            str(special_state),
        ],
        state_dir=special_state,
    )
    special_wd = special_canonical.replace("%", "%%")
    assert f"WorkingDirectory={special_wd}\n" in special_unit
    assert f'WorkingDirectory="{special_wd}"' not in special_unit
    assert f'Environment="FAST_WORKER_STATE_DIR={special_wd}"\n' in special_unit
    assert "FAST_WORKER_STATE_DIR=" in special_unit and "$$dir" not in (
        next(line for line in special_unit.splitlines() if line.startswith("Environment="))
    )
    exec_line = next(line for line in special_unit.splitlines() if line.startswith("ExecStart="))
    assert "$$dir" in exec_line and "%%1" in exec_line

    # Forbidden control chars (\r, \n, \x00) in state_dir are rejected.
    for bad_state in (Path("/tmp/bad\rdir"), Path("/tmp/bad\ndir"), Path("/tmp/bad\x00dir")):
        with pytest.raises(ValidationError):
            render_systemd_unit(
                role="agent",
                program_args=["fast-worker", "agent"],
                state_dir=bad_state,
            )

    # Forbidden --token argv rejected in both generators.
    with pytest.raises(ValidationError):
        render_launchd_plist(
            role="serve",
            program_args=["fast-worker", "serve", "--token", "secret"],
            state_dir=state_dir,
        )
    with pytest.raises(ValidationError):
        render_systemd_unit(
            role="agent",
            program_args=["fast-worker", "agent", "--token=secret"],
            state_dir=state_dir,
        )
    with pytest.raises(ValidationError):
        render_systemd_unit(
            role="invalid",  # type: ignore[arg-type]
            program_args=["fast-worker", "agent"],
            state_dir=state_dir,
        )

    # default_service_path checks (using Path.home() / XDG_CONFIG_HOME).
    launchd_path = default_service_path(role="up", platform_kind="launchd")
    assert launchd_path == (
        Path.home() / "Library" / "LaunchAgents" / "com.fast-silicon.fast-worker.up.plist"
    )

    xdg_dir = tmp_path / "xdg_cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    systemd_xdg = default_service_path(role="agent", platform_kind="systemd")
    assert systemd_xdg == xdg_dir / "systemd" / "user" / "fast-worker-agent.service"

    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    systemd_default = default_service_path(role="serve", platform_kind="systemd")
    assert systemd_default == (
        Path.home() / ".config" / "systemd" / "user" / "fast-worker-serve.service"
    )

    with pytest.raises(ValidationError):
        default_service_path(role="agent", platform_kind="windows")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 10. Pre-Launch Low Free-UMA Release, Non-Pausable GPU Defense & Real StateStore E2E
# ---------------------------------------------------------------------------


def test_prelaunch_low_free_uma_releases_job_and_heartbeats_pressured(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    # Node is healthy at claim time (10 GiB free, > 2 GiB node floor), but job requires 24 GiB free.
    probe = FakeProbe(
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=18.0,
            total_mem_gb=64.0,
            swap_used_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
        )
    )
    mock_exec = MockExecutor()
    big_job = _make_job(
        "gpu-big-uma",
        profile=Profile.GPU,
        min_free_mem_gb=24.0,
        fencing_token=5,
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=big_job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.1,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.releases) == 1, message="expected low_free_uma release")
        assert client.releases[0] == ("gpu-big-uma", agent.node_id, 5, "low_free_uma")
        assert "gpu-big-uma" not in mock_exec.handles
        assert client.completions == []
        assert any(tel.burden_state == BurdenState.PRESSURED for _, tel in client.node_heartbeats)
    finally:
        agent.shutdown(grace_sec=0.5)


def test_strict_reservation_never_pauses_gpu_or_ane_jobs(tmp_path: Path) -> None:
    """Defense-in-depth: even if a non-CPU job arrives with pausable=True, NEVER pause it."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    # Construct unvalidated GPU job with pausable=True to test agent-level hard invariant.
    bad_gpu_spec = JobSpec(
        cmd=["true"],
        queue="gpu",
        workload_class=WorkloadClass.GPU_DECODE,
        pausable=True,
        demotable=False,
    )
    gpu_job = JobRecord(
        job_id="gpu-never-pause",
        spec=bad_gpu_spec,
        state=JobState.RUNNING,
        fencing_token=1,
        attempts=1,
    )
    bench_job = _make_job("bench-after-gpu", profile=Profile.BENCH, quiesce="strict")
    client.jobs["bench-after-gpu"] = bench_job

    stage = {"n": 0}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        stage["n"] += 1
        if stage["n"] == 1:
            return ClaimResult(job=gpu_job)
        if stage["n"] == 2:
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-after-gpu",
                retry_after_sec=0.03,
            )
        if stage["n"] == 3:
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=3.0,
            strict_quiesce_wait_sec=2.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: "gpu-never-pause" in mock_exec.handles)
        # Wait until strict reservation begins.
        _wait_until(
            lambda: any(
                tel.burden_state == BurdenState.RESERVING_STRICT
                for _, tel in client.node_heartbeats
            ),
            message="strict reservation did not start",
        )
        time.sleep(0.08)
        # GPU job MUST NOT be paused and bench MUST wait for GPU job to drain naturally!
        assert mock_exec.handles["gpu-never-pause"].pause_calls == 0
        assert mock_exec.handles["gpu-never-pause"].is_paused is False
        assert "bench-after-gpu" not in mock_exec.handles

        # Finish GPU job -> bench launches cleanly.
        mock_exec.handles["gpu-never-pause"].finish()
        _wait_until(lambda: "bench-after-gpu" in mock_exec.handles)
        mock_exec.handles["bench-after-gpu"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "bench-after-gpu" for c in client.completions),
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_agent_end_to_end_with_real_state_store_and_job_executor(tmp_path: Path) -> None:
    """Verify WorkerAgent + real Wave 1A StateStore + real Wave 1C JobExecutor seamlessly cooperate."""
    store = StateStore(tmp_path / "queue.db")

    class _StoreClientAdapter(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: NodeCapabilities,
            *,
            config: NodeConfig | None = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "external_flock_busy",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: JobState | str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            rec_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=rec_dict,
                artifact_ids=artifact_ids,
            )

    adapter = _StoreClientAdapter()
    cpu_rec = store.submit_job(
        JobSpec.from_profile(
            Profile.CPU,
            [sys.executable, "-c", "import time; print('cpu-start', flush=True); time.sleep(0.15); print('cpu-end')"],
            est_sec=5.0,
        )
    )
    bench_rec = store.submit_job(
        JobSpec.from_profile(
            Profile.BENCH,
            [sys.executable, "-c", "print('bench-ok')"],
            quiesce="strict",
            est_sec=2.0,
        )
    )

    agent = WorkerAgent(
        adapter,
        AgentConfig(
            state_dir=tmp_path / "agent_state",
            node_id="e2e-node",
            legacy_gpu_lock_path=str(tmp_path / "e2e_gpu.lock"),
            burden_interval_sec=0.1,
            claim_poll_sec=0.03,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.2,
            log_flush_interval_sec=0.04,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent.start()
    try:
        _wait_until(
            lambda: (
                store.get_job(cpu_rec.job_id).state == JobState.SUCCEEDED
                and store.get_job(bench_rec.job_id).state == JobState.SUCCEEDED
            ),
            timeout=10.0,
            message="real StateStore jobs did not both succeed",
        )
        done_bench = store.get_job(bench_rec.job_id)
        assert done_bench.exit_code == 0
        assert done_bench.receipt is not None
        parsed_receipt = JobReceipt.from_dict(done_bench.receipt)
        assert parsed_receipt.node_id == "e2e-node"
        assert parsed_receipt.quiesce_mode == "strict"
        assert b"bench-ok" in b"".join(adapter.log_chunks[bench_rec.job_id])
        assert b"cpu-end" in b"".join(adapter.log_chunks[cpu_rec.job_id])
    finally:
        agent.shutdown(grace_sec=1.0)
        store.close()


# ---------------------------------------------------------------------------
# 11. Blind Code Review Regression Tests (P0-1 through P2-7)
# ---------------------------------------------------------------------------


def test_p0_1_strict_reservation_no_sigstop_sigcont_thrash_when_claim2_needs_drain(
    tmp_path: Path,
) -> None:
    """P0-1: when claim2 returns needs_strict_drain=True with paused CPU jobs, resume once and drain naturally."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    cpu_pausable = _make_job("cpu-pause-thrash", profile=Profile.CPU, pausable=True)
    bench_job = _make_job("bench-after-drain", profile=Profile.BENCH, quiesce="strict")
    client.jobs["bench-after-drain"] = bench_job

    claim_stage = {"n": 0}
    saw_claim2_needs_drain = threading.Event()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        claim_stage["n"] += 1
        n = claim_stage["n"]
        if n == 1:
            return ClaimResult(job=cpu_pausable)
        if n == 2:
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-after-drain",
                retry_after_sec=0.03,
                reason="strict_needs_drain",
            )
        if n == 3:
            # Simulate coordinator still seeing paused cpu_pausable as active -> needs_strict_drain!
            assert mock_exec.handles["cpu-pause-thrash"].is_paused is True
            saw_claim2_needs_drain.set()
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-after-drain",
                retry_after_sec=0.03,
                reason="strict_needs_drain",
            )
        if n == 4:
            # Must only arrive AFTER cpu-pause-thrash finished naturally without re-pausing!
            assert mock_exec.handles["cpu-pause-thrash"].is_running is False
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.5,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        assert saw_claim2_needs_drain.wait(timeout=5.0), "claim2 was not called"
        # Wait until cpu-pause-thrash is resumed for natural drain.
        _wait_until(
            lambda: mock_exec.handles["cpu-pause-thrash"].resume_calls == 1
            and mock_exec.handles["cpu-pause-thrash"].is_paused is False,
            message="previously paused job was not resumed after claim2 needs_strict_drain",
        )
        # Let time pass while cpu-pause-thrash is still running -> MUST NOT re-pause / thrash!
        time.sleep(0.18)
        assert mock_exec.handles["cpu-pause-thrash"].pause_calls == 1
        assert mock_exec.handles["cpu-pause-thrash"].resume_calls == 1
        assert mock_exec.handles["cpu-pause-thrash"].is_paused is False
        assert "bench-after-drain" not in mock_exec.handles
        assert claim_stage["n"] == 3

        # Finish cpu-pause-thrash naturally -> quiescence + claim2 succeeds and launches bench!
        mock_exec.handles["cpu-pause-thrash"].finish()
        _wait_until(
            lambda: "bench-after-drain" in mock_exec.handles,
            message="bench job did not launch after previously paused CPU job finished naturally",
        )
        assert mock_exec.handles["cpu-pause-thrash"].pause_calls == 1
        assert mock_exec.handles["cpu-pause-thrash"].resume_calls == 1

        mock_exec.handles["bench-after-drain"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "bench-after-drain" for c in client.completions),
            message="bench job did not complete",
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_p1_2_shutdown_mid_claim_rpc_releases_late_job_and_closes_probe_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: shutdown() during in-flight claim_job releases the late job and closes probe strictly last."""

    class _SpyProbe(FakeProbe):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False
            self.sample_after_close = False

        def sample_burden(self) -> HostBurdenSample:
            with self._lock:
                if self.closed:
                    self.sample_after_close = True
                return replace(self._sample, timestamp=time.time())

        def close(self) -> None:
            with self._lock:
                self.closed = True

    spy_probe = _SpyProbe()
    monkeypatch.setattr("fast_worker.agent.create_telemetry_probe", lambda **_: spy_probe)

    client = FakeCoordinatorClient()
    mock_exec = MockExecutor()
    late_job = _make_job("late-job-rpc", profile=Profile.CPU, fencing_token=11)

    in_claim_rpc = threading.Event()
    unblock_claim_rpc = threading.Event()
    returned_once = {"done": False}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not returned_once["done"]:
            returned_once["done"] = True
            in_claim_rpc.set()
            unblock_claim_rpc.wait(timeout=5.0)
            return ClaimResult(job=late_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    # probe=None so WorkerAgent owns spy_probe and must close it strictly last.
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.04,
            claim_poll_sec=0.02,
        ),
        probe=None,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        assert in_claim_rpc.wait(timeout=5.0), "claim_job RPC did not start"

        # Invoke two concurrent shutdown() calls while claim_job is blocked mid-RPC.
        t1 = threading.Thread(target=lambda: agent.shutdown(grace_sec=0.1))
        t2 = threading.Thread(target=lambda: agent.shutdown(grace_sec=0.1))
        t1.start()
        t2.start()

        # While claim_job is still blocked, probe MUST NOT be closed yet!
        time.sleep(0.15)
        assert spy_probe.closed is False

        # Release the mid-flight claim_job RPC so it returns late_job during shutdown.
        unblock_claim_rpc.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()

        assert "late-job-rpc" not in mock_exec.handles
        assert ("late-job-rpc", agent.node_id, 11, "agent_shutdown") in client.releases
        assert spy_probe.closed is True
        assert spy_probe.sample_after_close is False
        assert agent._claim_thread is None  # noqa: SLF001
        assert agent._burden_thread is None  # noqa: SLF001
        assert len(agent._job_threads) == 0  # noqa: SLF001
    finally:
        unblock_claim_rpc.set()
        agent.shutdown(grace_sec=0.5)


def test_p1_3_eviction_failure_holds_contended_external_cooldown_without_hot_loop(
    tmp_path: Path,
) -> None:
    """P1-3: eviction failure sets 5s CONTENDED_EXTERNAL cooldown (external_flock_held=False) preventing hot-loop."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()
    bench_job = _make_job("bench-cooldown", profile=Profile.BENCH, quiesce="strict", fencing_token=6)

    evict_calls = {"count": 0}

    class _BusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            evict_calls["count"] += 1
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=2.0,
                reason="server_busy",
            )

    claim_telemetry_after_release: list[NodeTelemetry] = []

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if client.releases and telemetry is not None:
            claim_telemetry_after_release.append(telemetry)
        # Coordinator refuses to dispatch strict jobs while node reports CONTENDED_EXTERNAL.
        if telemetry is not None and telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL:
            return ClaimResult(job=None, retry_after_sec=0.03)
        return ClaimResult(job=bench_job)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19999",),
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.08,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=_BusyEvictor(),
    )
    agent.start()
    try:
        _wait_until(
            lambda: len(client.releases) == 1,
            message="initial strict job was not released on eviction failure",
        )
        evicts_after_first = evict_calls["count"]
        hbs_at_release = len(client.node_heartbeats)

        # Wait for several subsequent claim polls AND burden heartbeats during the 5s cooldown.
        _wait_until(
            lambda: len(claim_telemetry_after_release) >= 3
            and len(client.node_heartbeats) >= hbs_at_release + 2,
            message="expected subsequent claims and heartbeats during cooldown",
        )

        # Must NOT hot-loop re-claiming & re-evicting!
        assert len(client.releases) == 1
        assert evict_calls["count"] == evicts_after_first
        assert all(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL and t.external_flock_held is False
            for t in claim_telemetry_after_release
        )
        post_hbs = [t for _, t in client.node_heartbeats[hbs_at_release:]]
        assert all(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL and t.external_flock_held is False
            for t in post_hbs
        )
    finally:
        agent.shutdown(grace_sec=0.5)


def test_p1_4_direct_strict_precheck_handles_409_shutdown_and_cancel_promptly(
    tmp_path: Path,
) -> None:
    """P1-4: direct strict eviction slices timeout <= 1s and handles 409, shutdown, and cancel in strict order."""
    # Subtest A: 409 FencingAbortError during slow eviction -> wakes promptly, no release/complete, no materialize.
    client_a = FakeCoordinatorClient()
    mock_exec_a = MockExecutor()
    sync_calls_a: list[str] = []

    class _SpySyncer:
        def materialize_for_job(self, job: JobRecord, c: CoordinatorClient, work_root: Path) -> Path:
            sync_calls_a.append(job.job_id)
            return tmp_path

        def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
            return None

    observed_slices: list[float] = []

    class _SlowBusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            observed_slices.append(timeout_sec)
            time.sleep(min(timeout_sec, 0.12))
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=10.0,
                reason="server_busy",
            )

    job_a = _make_job("bench-409", profile=Profile.BENCH, quiesce="strict", fencing_token=2)
    sent_a = {"done": False}
    client_a.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_a)
        if not sent_a["done"] and not sent_a.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_a.heartbeat_job_handler = lambda jid, n, ft, ttl: (_ for _ in ()).throw(
        FencingAbortError("stale token")
    )

    agent_a = WorkerAgent(
        client_a,
        AgentConfig(
            state_dir=tmp_path / "a",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19991",),
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
            strict_quiesce_wait_sec=10.0,
        ),
        probe=FakeProbe(),
        executor=mock_exec_a,  # type: ignore[arg-type]
        syncer=_SpySyncer(),
        evictor=_SlowBusyEvictor(),
    )
    t0 = time.monotonic()
    agent_a.start()
    try:
        _wait_until(
            lambda: len(observed_slices) >= 1 and "bench-409" not in agent_a._active_jobs,  # noqa: SLF001
            timeout=2.5,
            message="409 FencingAbortError did not wake slow eviction promptly",
        )
        assert time.monotonic() - t0 < 2.0
        assert all(s <= 1.0 + 1e-6 for s in observed_slices)
        assert client_a.releases == []
        assert client_a.completions == []
        assert sync_calls_a == []
        assert not any(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL
            for _, t in client_a.node_heartbeats
        )
    finally:
        agent_a.shutdown(grace_sec=0.5)

    # Subtest B: shutdown() during slow eviction -> wakes promptly and releases with agent_shutdown.
    client_b = FakeCoordinatorClient()
    evict_started = threading.Event()

    class _SlowShutdownEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            assert timeout_sec <= 1.0 + 1e-6
            evict_started.set()
            time.sleep(min(timeout_sec, 0.12))
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=10.0,
                reason="server_busy",
            )

    job_b = _make_job("bench-shut", profile=Profile.BENCH, quiesce="strict", fencing_token=3)
    sent_b = {"done": False}
    client_b.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_b)
        if not sent_b["done"] and not sent_b.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_b = WorkerAgent(
        client_b,
        AgentConfig(
            state_dir=tmp_path / "b",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19992",),
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=10.0,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
        evictor=_SlowShutdownEvictor(),
    )
    agent_b.start()
    assert evict_started.wait(timeout=5.0)
    t_shut = time.monotonic()
    agent_b.shutdown(grace_sec=0.05)
    assert time.monotonic() - t_shut < 2.0
    assert ("bench-shut", agent_b.node_id, 3, "agent_shutdown") in client_b.releases
    assert client_b.completions == []

    # Subtest C: cancel_requested during slow eviction -> completes as CANCELLED (no release).
    client_c = FakeCoordinatorClient()
    job_c = _make_job("bench-cancel", profile=Profile.BENCH, quiesce="strict", fencing_token=4)
    sent_c = {"done": False}
    client_c.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_c)
        if not sent_c["done"] and not sent_c.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_c.heartbeat_job_handler = lambda jid, n, ft, ttl: LeaseHeartbeatResult(
        abort=False, cancel_requested=True
    )
    agent_c = WorkerAgent(
        client_c,
        AgentConfig(
            state_dir=tmp_path / "c",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19993",),
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
            strict_quiesce_wait_sec=10.0,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
        evictor=_SlowBusyEvictor(),
    )
    agent_c.start()
    try:
        _wait_until(
            lambda: len(client_c.completions) == 1,
            timeout=2.5,
            message="cancelled direct strict job did not complete as CANCELLED",
        )
        assert client_c.completions[0]["job_id"] == "bench-cancel"
        assert client_c.completions[0]["state"] == "cancelled"
        assert client_c.releases == []
    finally:
        agent_c.shutdown(grace_sec=0.5)


def test_p2_6_agent_config_slot_overrides_cpu_zero_clamp_and_linux_gpu_ane(
    tmp_path: Path,
) -> None:
    """P2-6: cpu_slots=0, cpu_slots < hw.cpu_cores clamping, and Linux gpu_slots/ane_slots overrides."""
    darwin_probe = FakeProbe()  # 16 cpu (12 perf, 4 eff), 40 gpu, 16 ane

    # cpu_slots=0 must keep cpu_cores=0 (not restored by NodeCapabilities.__post_init__!).
    c0 = FakeCoordinatorClient()
    a0 = WorkerAgent(
        c0,
        AgentConfig(state_dir=tmp_path / "c0", cpu_slots=0, legacy_gpu_lock_path=None),
        probe=darwin_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert a0._caps.cpu_cores == 0  # noqa: SLF001
    assert a0._caps.perf_cores == 0  # noqa: SLF001
    assert a0._caps.eff_cores == 0  # noqa: SLF001
    assert a0._caps.has_eff_cores is False  # noqa: SLF001

    # cpu_slots=6 (< perf_cores=12) clamps perf_cores=6, eff_cores=0, has_eff_cores=False.
    a6 = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(state_dir=tmp_path / "c6", cpu_slots=6, legacy_gpu_lock_path=None),
        probe=darwin_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert a6._caps.cpu_cores == 6  # noqa: SLF001
    assert a6._caps.perf_cores == 6  # noqa: SLF001
    assert a6._caps.eff_cores == 0  # noqa: SLF001
    assert a6._caps.has_eff_cores is False  # noqa: SLF001

    # cpu_slots=14 clamps perf_cores=12, eff_cores=2, has_eff_cores=True.
    a14 = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(state_dir=tmp_path / "c14", cpu_slots=14, legacy_gpu_lock_path=None),
        probe=darwin_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert a14._caps.cpu_cores == 14  # noqa: SLF001
    assert a14._caps.perf_cores == 12  # noqa: SLF001
    assert a14._caps.eff_cores == 2  # noqa: SLF001
    assert a14._caps.has_eff_cores is True  # noqa: SLF001

    # Linux hw with gpu_cores=0, ane_cores=0 + explicit gpu_slots=2, ane_slots=1.
    linux_probe = FakeProbe(
        hw=HostHardwareProfile(
            os="linux",
            arch="x86_64",
            hostname="linux-gpu.internal",
            node_id="linux-gpu",
            brand="AMD EPYC",
            chip_family=None,
            hw_model="epyc",
            mem_gb=64.0,
            cpu_cores=32,
            perf_cores=32,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=0,
            has_nax=False,
            ane_cores=0,
            os_version="6.8",
        )
    )
    alin = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "lin",
            gpu_slots=2,
            ane_slots=1,
            legacy_gpu_lock_path=None,
        ),
        probe=linux_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert alin._caps.gpu_cores == 2  # noqa: SLF001
    assert alin._caps.ane_cores == 1  # noqa: SLF001


def test_p2_7_hardening_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-7: unstarted shutdown heartbeat skip, acquiring_legacy_lock, permanent http_error, log retry, spawn rollback."""
    # 1. Unstarted agent.shutdown() skips DRAINING heartbeat, and 404 during shutdown skips re-register.
    client_unstarted = FakeCoordinatorClient()
    agent_unstarted = WorkerAgent(
        client_unstarted,
        AgentConfig(state_dir=tmp_path / "unstarted", legacy_gpu_lock_path=None),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent_unstarted.shutdown(grace_sec=0.1)
    assert client_unstarted.node_heartbeats == []
    assert client_unstarted.register_calls == []
    # Even if a status heartbeat fires while shutdown_requested=True and coordinator returns 404, never re-register.
    client_unstarted.heartbeat_node_handler = lambda nid, tel: (_ for _ in ()).throw(
        NotFoundError("gone")
    )
    agent_unstarted._push_status_heartbeat(override_state=BurdenState.DRAINING)  # noqa: SLF001
    assert client_unstarted.register_calls == []

    # 2. acquiring_legacy_lock prevents false external_flock=True while executor.launch() holds flock.
    lock_file = tmp_path / "self_gpu.lock"
    lock_file.write_text("", encoding="utf-8")
    in_launch = threading.Event()
    proceed_launch = threading.Event()
    observed_self_holds: list[bool] = []
    observed_ext_flock: list[bool] = []

    class _SlowLockExecutor:
        def launch(self, spec: ExecutionSpec) -> MockHandle:
            from fast_worker.legacy_lock import LegacyFlockGuard

            # Use bounded-retry LegacyFlockGuard (matching real JobExecutor) so a concurrent
            # burden-thread is_lock_busy() probe cannot trigger a spurious one-shot BlockingIOError.
            guard = LegacyFlockGuard(lock_file)
            guard.acquire_nonblocking(retry_sec=2.0, poll_sec=0.005)
            try:
                in_launch.set()
                proceed_launch.wait(timeout=5.0)
            finally:
                guard.release()
            ev = threading.Event()
            ev.set()
            return MockHandle(spec, pgid=55555, finish_event=ev)

    client_lk = FakeCoordinatorClient()
    gpu_j = _make_job("gpu-self-lock", profile=Profile.GPU)
    sent_lk = {"done": False}
    client_lk.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=gpu_j)
        if not sent_lk["done"] and not sent_lk.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_lk = WorkerAgent(
        client_lk,
        AgentConfig(
            state_dir=tmp_path / "lk",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=1.0,
            claim_poll_sec=0.02,
        ),
        probe=FakeProbe(),
        executor=_SlowLockExecutor(),  # type: ignore[arg-type]
    )
    agent_lk.start()
    try:
        assert in_launch.wait(timeout=5.0)
        snap = agent_lk._snapshot_managed_state()  # noqa: SLF001
        observed_self_holds.append(snap["self_holds_lock"])
        observed_ext_flock.append(
            agent_lk._probe_external_flock(  # noqa: SLF001
                lock_path=snap["lock_path"],
                self_holds_lock=snap["self_holds_lock"],
                flock_cooldown=snap["flock_cooldown"],
            )
        )
        proceed_launch.set()
        _wait_until(lambda: len(client_lk.completions) == 1)
    finally:
        proceed_launch.set()
        agent_lk.shutdown(grace_sec=0.5)
    assert observed_self_holds == [True]
    assert observed_ext_flock == [False]

    # 3. Permanent http_error from evictor fails immediately on attempt 1 (no retry loop).
    http_err_calls = {"n": 0}

    class _HttpErrorEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            http_err_calls["n"] += 1
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=2.0,
                reason="http_error",
                detail="HTTP 500: Internal Server Error",
            )

    agent_ev = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(state_dir=tmp_path / "ev", legacy_gpu_lock_path=None),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
        evictor=_HttpErrorEvictor(),
    )
    ok_ev, servers_ev = agent_ev._run_eviction(  # noqa: SLF001
        ["http://127.0.0.1:19995"], timeout_sec=5.0
    )
    assert ok_ev is False
    assert servers_ev == []
    assert http_err_calls["n"] == 1

    # 4. _LocalLogShipper.stop_and_final_flush retries up to 3 times on transient errors.
    from fast_worker.agent import _ActiveJob, _LocalLogShipper

    flaky_client = FakeCoordinatorClient()
    append_attempts = {"n": 0}
    orig_append = flaky_client.append_job_logs

    def _flaky_append(jid: str, nid: str, ft: int, data: bytes | str) -> dict[str, Any]:
        append_attempts["n"] += 1
        if append_attempts["n"] < 3:
            raise OSError("transient network blip")
        return orig_append(jid, nid, ft, data)

    flaky_client.append_job_logs = _flaky_append  # type: ignore[method-assign]
    log_file = tmp_path / "retry.log"
    log_file.write_bytes(b"final-trailing-bytes\n")
    entry_log = _ActiveJob(job=_make_job("job-log-retry"), fencing_token=1)
    shipper = _LocalLogShipper(
        log_path=log_file,
        entry=entry_log,
        node_id="node-1",
        client=flaky_client,
        interval_sec=5.0,
        on_fencing_abort=lambda *_a, **_kw: None,
    )
    shipper.stop_and_final_flush()
    assert append_attempts["n"] == 3
    assert b"".join(flaky_client.log_chunks["job-log-retry"]) == b"final-trailing-bytes\n"

    # 5. _spawn_job rolls back _active_jobs/_job_threads/_reserving_strict_job_id if thread.start() raises,
    #    and _execute_strict_reservation resumes paused_handles instead of clearing them early.
    client_rb = FakeCoordinatorClient()
    agent_rb = WorkerAgent(
        client_rb,
        AgentConfig(state_dir=tmp_path / "rb", legacy_gpu_lock_path=None),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    strict_rb_job = _make_job("bench-spawn-fail", profile=Profile.BENCH, quiesce="strict")
    paused_handle = MockHandle(
        ExecutionSpec(job_id="cpu-paused-rb", cmd=["true"], pausable=True),
        pgid=60001,
    )
    assert paused_handle.pause() is True

    def _fail_start(self_thr: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _fail_start)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        agent_rb._spawn_job(strict_rb_job, paused_handles=[paused_handle])  # noqa: SLF001

    assert "bench-spawn-fail" not in agent_rb._active_jobs  # noqa: SLF001
    assert len(agent_rb._job_threads) == 0  # noqa: SLF001
    assert agent_rb._reserving_strict_job_id is None  # noqa: SLF001

    # Also test _execute_strict_reservation rollback preserves and resumes paused_handles!
    cpu_entry = _ActiveJob(
        job=_make_job("cpu-paused-rb", profile=Profile.CPU, pausable=True),
        fencing_token=1,
        handle=paused_handle,  # type: ignore[arg-type]
        phase="running",
    )
    agent_rb._active_jobs["cpu-paused-rb"] = cpu_entry  # noqa: SLF001
    paused_handle.resume()  # reset to running unpaused so _execute_strict_reservation pauses it
    client_rb.claim_handler = lambda n, ttl, tel: ClaimResult(job=strict_rb_job)
    agent_rb._execute_strict_reservation("bench-spawn-fail")  # noqa: SLF001
    assert paused_handle.is_paused is False
    assert paused_handle.pause_calls == 2
    assert paused_handle.resume_calls == 2
    assert agent_rb._reserving_strict_job_id is None  # noqa: SLF001
    assert "bench-spawn-fail" not in agent_rb._active_jobs  # noqa: SLF001


def test_pausable_cpu_sigstop_strict_bench_and_sigcont_resume_real_store_and_executor(
    tmp_path: Path,
) -> None:
    """Real StateStore + real JobExecutor E2E: pausable=True CPU job is SIGSTOP'd while strict bench
    claims & runs cleanly with zero thrashing, then SIGCONT-resumed and completes after bench finishes."""
    from fast_worker.placement import list_pgid_pids

    store = StateStore(tmp_path / "pausable_strict_e2e.db")
    claim_events: list[tuple[str | None, bool, str | None]] = []

    class _TrackingStoreAdapter(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: NodeCapabilities,
            *,
            config: NodeConfig | None = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            res = store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)
            if res.job is not None or res.needs_strict_drain:
                claim_events.append(
                    (
                        res.job.job_id if res.job is not None else None,
                        res.needs_strict_drain,
                        res.reserved_job_id,
                    )
                )
            return res

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "external_flock_busy",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: JobState | str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            rec_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=rec_dict,
                artifact_ids=artifact_ids,
            )

    adapter = _TrackingStoreAdapter()
    cpu_ready = tmp_path / "cpu.ready"
    cpu_ticks = tmp_path / "cpu.ticks"
    cpu_stop = tmp_path / "cpu.stop"
    bench_report = tmp_path / "bench.report.json"

    cpu_script = (
        "import os, pathlib, time\n"
        f"ready = pathlib.Path({str(cpu_ready)!r})\n"
        f"ticks = pathlib.Path({str(cpu_ticks)!r})\n"
        f"stop = pathlib.Path({str(cpu_stop)!r})\n"
        "ready.write_text(str(os.getpgrp()), encoding='utf-8')\n"
        "while not stop.exists():\n"
        "    with open(ticks, 'a', encoding='utf-8') as fh:\n"
        "        fh.write(f'{time.monotonic():.6f}\\n')\n"
        "        fh.flush()\n"
        "    time.sleep(0.03)\n"
        "print('CPU_RESUMED_AND_DONE', flush=True)\n"
    )
    bench_script = (
        "import json, pathlib, time\n"
        f"ticks = pathlib.Path({str(cpu_ticks)!r})\n"
        f"report = pathlib.Path({str(bench_report)!r})\n"
        "def _count():\n"
        "    return len(ticks.read_text(encoding='utf-8').splitlines()) if ticks.exists() else 0\n"
        "start_n = _count()\n"
        "time.sleep(0.35)\n"
        "end_n = _count()\n"
        "report.write_text(json.dumps({'start_n': start_n, 'end_n': end_n}), encoding='utf-8')\n"
        "print('BENCH_STRICT_OK', flush=True)\n"
    )

    cpu_rec = store.submit_job(
        JobSpec.from_profile(
            Profile.CPU,
            [sys.executable, "-c", cpu_script],
            est_sec=20.0,
            mem_gb=2.0,
            pausable=True,
        ),
        job_id="cpu-pausable-e2e",
    )

    agent = WorkerAgent(
        adapter,
        AgentConfig(
            state_dir=tmp_path / "agent_state",
            node_id="e2e-pausable-node",
            legacy_gpu_lock_path=str(tmp_path / "pausable_gpu.lock"),
            burden_interval_sec=0.1,
            claim_poll_sec=0.03,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.2,
            log_flush_interval_sec=0.04,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent.start()
    cpu_pgid: int | None = None
    try:
        # 1. Wait until pausable CPU job is live and actively emitting ticks.
        _wait_until(
            lambda: cpu_ready.exists()
            and cpu_ticks.exists()
            and len(cpu_ticks.read_text(encoding="utf-8").splitlines()) >= 2,
            timeout=10.0,
            message="pausable CPU job did not start emitting ticks",
        )
        cpu_pgid = int(cpu_ready.read_text(encoding="utf-8").strip())

        # 2. Submit strict bench job -> agent must SIGSTOP cpu-pausable and claim/run bench immediately!
        bench_rec = store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                [sys.executable, "-c", bench_script],
                quiesce="strict",
                est_sec=2.0,
                mem_gb=8.0,
            ),
            job_id="bench-strict-e2e",
        )

        # Wait for bench to complete while cpu_stop does NOT yet exist (proving bench did NOT wait
        # for cpu-pausable to finish naturally!).
        _wait_until(
            lambda: store.get_job(bench_rec.job_id).state == JobState.SUCCEEDED,
            timeout=10.0,
            message="strict bench job did not succeed while pausable CPU job was paused",
        )
        assert bench_report.exists()
        bench_data = json.loads(bench_report.read_text(encoding="utf-8"))
        # Zero CPU ticks during the entire 350ms strict bench window proves real OS SIGSTOP!
        assert bench_data["end_n"] == bench_data["start_n"], (
            f"pausable CPU job continued ticking during strict bench: {bench_data}"
        )
        # CPU job must still be RUNNING (resumed after bench), NOT prematurely terminated.
        assert store.get_job(cpu_rec.job_id).state == JobState.RUNNING

        # 3. Verify CPU job genuinely resumed via SIGCONT (emits new ticks after bench ends).
        _wait_until(
            lambda: len(cpu_ticks.read_text(encoding="utf-8").splitlines())
            > bench_data["end_n"] + 1,
            timeout=10.0,
            message="pausable CPU job did not resume emitting ticks after strict bench completed",
        )

        # 4. Signal CPU job to exit cleanly and verify both receipts + zero thrashing.
        cpu_stop.write_text("STOP", encoding="utf-8")
        _wait_until(
            lambda: store.get_job(cpu_rec.job_id).state == JobState.SUCCEEDED,
            timeout=10.0,
            message="pausable CPU job did not succeed after resume",
        )

        done_cpu = store.get_job(cpu_rec.job_id)
        done_bench = store.get_job(bench_rec.job_id)
        assert done_cpu.exit_code == 0
        assert done_bench.exit_code == 0
        assert done_cpu.receipt is not None
        assert done_cpu.receipt["extra"]["paused_count"] == 1
        assert b"CPU_RESUMED_AND_DONE" in b"".join(adapter.log_chunks[cpu_rec.job_id])
        assert b"BENCH_STRICT_OK" in b"".join(adapter.log_chunks[bench_rec.job_id])

        # Exact claim sequence: cpu claimed -> single strict drain request -> bench claimed (zero thrash!).
        assert claim_events == [
            ("cpu-pausable-e2e", False, None),
            (None, True, "bench-strict-e2e"),
            ("bench-strict-e2e", False, None),
        ], f"Unexpected claim sequence (thrashing?): {claim_events}"
    finally:
        cpu_stop.write_text("STOP", encoding="utf-8")
        agent.shutdown(grace_sec=2.0)
        store.close()
        if cpu_pgid is not None:
            assert list_pgid_pids(cpu_pgid) == []


# ---------------------------------------------------------------------------
# 11. Iteration Features: Leak-Safe Node ID, Zero-Lock Preflight, Weight Auto-Scan,
#     Live Liveness & Flock Holder, Row-61 Receipts, APFS CoW Overlay & Rsync Pull
# ---------------------------------------------------------------------------


def test_derive_node_id_leak_safe_slug_and_lazy_probe_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-sgkq: leak-safe hardware slug, explicit override passthrough, lazy probe & fallback."""
    from fast_worker import telemetry as telemetry_mod

    secret_host = "private-workstation-99.corp.local"
    h6 = hashlib.sha256(secret_host.encode("utf-8")).hexdigest()[:6]

    # Explicit override always passes through verbatim (sanitized), never probing telemetry.
    probe_calls = {"n": 0}

    def _boom_probe() -> Any:
        probe_calls["n"] += 1
        raise AssertionError("probe_host_capabilities should not be called")

    monkeypatch.setattr(telemetry_mod, "probe_host_capabilities", _boom_probe, raising=False)
    assert derive_node_id("explicit-gpu-01", hostname=secret_host) == "explicit-gpu-01"
    assert (
        derive_node_id(None, hostname=secret_host, chip="Apple M4 Pro", ram_gb=48.0)
        == f"m4pro-48g-{h6}"
    )
    assert derive_node_id(None, hostname=secret_host, chip="arm64") == f"arm64-{h6}"
    assert derive_node_id(None, hostname=secret_host, chip="") == f"node-{h6}"
    assert probe_calls["n"] == 0

    # When neither explicit nor (chip, ram_gb) is given, lazily calls telemetry.probe_host_capabilities().
    def _fake_probe() -> NodeCapabilities:
        probe_calls["n"] += 1
        return NodeCapabilities(chip_family="M4 Pro", arch="arm64", mem_gb=48.0)

    monkeypatch.setattr(telemetry_mod, "probe_host_capabilities", _fake_probe, raising=False)
    slug = derive_node_id(None, hostname=secret_host)
    assert slug == f"m4pro-48g-{h6}"
    assert "private-workstation" not in slug
    assert "corp" not in slug
    assert probe_calls["n"] == 1
    # Deterministic across repeated calls.
    assert derive_node_id(None, hostname=secret_host) == slug

    # Fail-soft to platform.machine() when probe raises.
    def _failing_probe() -> Any:
        raise RuntimeError("sysctl unavailable")

    monkeypatch.setattr(telemetry_mod, "probe_host_capabilities", _failing_probe, raising=False)
    monkeypatch.setattr("fast_worker.agent.platform.machine", lambda: "arm64")
    fallback_slug = derive_node_id(None, hostname=secret_host)
    assert fallback_slug == f"arm64-{h6}"
    assert "private-workstation" not in fallback_slug

    # Fail-soft to node-<6hex> if platform.machine() is empty.
    monkeypatch.setattr("fast_worker.agent.platform.machine", lambda: "")
    assert derive_node_id(None, hostname=secret_host) == f"node-{h6}"


def test_zero_lock_preflight_fail_fast_timeout_and_success(tmp_path: Path) -> None:
    """fs-hv9y: preflight fails fast BEFORE eviction, quiescence, or flock, and runs normally on exit 0."""
    workdir = tmp_path / "job_wd"
    workdir.mkdir()
    lock_file = tmp_path / "held_gpu.lock"
    lock_file.write_text("", encoding="utf-8")

    # Hold external flock so any attempt to acquire legacy_flock would immediately raise LegacyLockBusyError!
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        evict_calls = {"n": 0}
        quiesce_calls = {"n": 0}

        class _NeverCalledEvictor:
            def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
                evict_calls["n"] += 1
                return EvictionResult(
                    url=url,
                    ok=True,
                    state="UNLOADED",
                    evicted=True,
                    active_requests=0,
                    attempts=1,
                    elapsed_ms=1.0,
                )

        def _counting_quiesce(**kwargs: Any) -> QuiescenceReport:
            quiesce_calls["n"] += 1
            return QuiescenceReport(
                quiescent=True,
                contender_count=0,
                categories=[],
                contenders=[],
                agx_util_pct=0.0,
                external_flock_held=False,
                reason="quiescent",
            )

        # Subtest A: strict BENCH job whose preflight exits 7 -> fails immediately with zero lock/evict/launch!
        client_a = FakeCoordinatorClient()
        mock_exec_a = MockExecutor()
        bad_bench = _make_job(
            "bench-preflight-fail",
            profile=Profile.BENCH,
            quiesce="strict",
            cwd=str(workdir),
            preflight_cmd="echo 'missing weights file' >&2; exit 7",
            fencing_token=3,
        )
        sent_a = {"done": False}
        client_a.claim_handler = lambda n, ttl, tel: (
            ClaimResult(job=bad_bench)
            if not sent_a["done"] and not sent_a.__setitem__("done", True)
            else ClaimResult(job=None, retry_after_sec=0.05)
        )

        agent_a = WorkerAgent(
            client_a,
            AgentConfig(
                state_dir=tmp_path / "state_a",
                legacy_gpu_lock_path=str(lock_file),
                evict_server_urls=("http://127.0.0.1:19997",),
                burden_interval_sec=5.0,
                claim_poll_sec=0.02,
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=mock_exec_a,  # type: ignore[arg-type]
            evictor=_NeverCalledEvictor(),
            quiescence_checker=_counting_quiesce,
        )
        agent_a.start()
        try:
            _wait_until(
                lambda: len(client_a.completions) == 1,
                timeout=5.0,
                message="preflight failure did not complete job promptly",
            )
        finally:
            agent_a.shutdown(grace_sec=0.5)

        comp_a = client_a.completions[0]
        assert comp_a["job_id"] == "bench-preflight-fail"
        assert comp_a["state"] == "failed"
        assert comp_a["exit_code"] == 7
        assert "preflight_failed" in (comp_a["failure_reason"] or "")
        assert "missing weights file" in (comp_a["failure_reason"] or "")
        assert client_a.releases == []
        assert mock_exec_a.handles == {}
        assert evict_calls["n"] == 0
        # Only registration/claim quiescence scan ran; never strict precheck eviction or executor launch!
        receipt_a = JobReceipt.from_dict(comp_a["receipt"])
        assert receipt_a.exit_code == 7
        assert receipt_a.extra.get("preflight_failed") is True
        assert receipt_a.valid_row61 is False
        shipped_a = b"".join(client_a.log_chunks.get("bench-preflight-fail", [])).decode("utf-8")
        assert "preflight failed" in shipped_a
        assert "missing weights file" in shipped_a

        # Subtest B: preflight timeout fails promptly and cleans up child PGID without locking/evicting.
        client_b = FakeCoordinatorClient()
        mock_exec_b = MockExecutor()
        slow_pf = _make_job(
            "bench-preflight-timeout",
            profile=Profile.BENCH,
            quiesce="strict",
            cwd=str(workdir),
            timeout_sec=0.25,
            preflight_cmd="sleep 30",
            fencing_token=4,
        )
        sent_b = {"done": False}
        client_b.claim_handler = lambda n, ttl, tel: (
            ClaimResult(job=slow_pf)
            if not sent_b["done"] and not sent_b.__setitem__("done", True)
            else ClaimResult(job=None, retry_after_sec=0.05)
        )
        agent_b = WorkerAgent(
            client_b,
            AgentConfig(
                state_dir=tmp_path / "state_b",
                legacy_gpu_lock_path=str(lock_file),
                evict_server_urls=("http://127.0.0.1:19998",),
                burden_interval_sec=5.0,
                claim_poll_sec=0.02,
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=mock_exec_b,  # type: ignore[arg-type]
            evictor=_NeverCalledEvictor(),
        )
        t0 = time.monotonic()
        agent_b.start()
        try:
            _wait_until(
                lambda: len(client_b.completions) == 1,
                timeout=4.0,
                message="preflight timeout did not fail promptly",
            )
            assert time.monotonic() - t0 < 3.5
        finally:
            agent_b.shutdown(grace_sec=0.5)

        comp_b = client_b.completions[0]
        assert comp_b["state"] == "failed"
        assert "preflight_timeout" in (comp_b["failure_reason"] or "")
        assert mock_exec_b.handles == {}
        assert evict_calls["n"] == 0
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)

    # Subtest C: preflight exits 0 -> main command runs in workdir and succeeds!
    client_c = FakeCoordinatorClient()
    marker = workdir / "pf_ok.txt"
    good_job = _make_job(
        "cpu-preflight-ok",
        profile=Profile.CPU,
        cwd=str(workdir),
        preflight_cmd="echo READY > pf_ok.txt",
        cmd=[
            sys.executable,
            "-c",
            "from pathlib import Path; print('MAIN_SAW:' + Path('pf_ok.txt').read_text().strip())",
        ],
    )
    sent_c = {"done": False}
    client_c.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=good_job)
        if not sent_c["done"] and not sent_c.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_c = WorkerAgent(
        client_c,
        AgentConfig(
            state_dir=tmp_path / "state_c",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            log_flush_interval_sec=0.04,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_c.start()
    try:
        _wait_until(lambda: len(client_c.completions) == 1, timeout=5.0)
    finally:
        agent_c.shutdown(grace_sec=1.0)

    assert marker.exists()
    assert client_c.completions[0]["state"] == "succeeded"
    assert client_c.completions[0]["exit_code"] == 0
    shipped_c = b"".join(client_c.log_chunks.get("cpu-preflight-ok", [])).decode("utf-8")
    assert "MAIN_SAW:READY" in shipped_c


def test_discover_cached_weights_filters_readme_only_and_registers_on_boot(
    tmp_path: Path,
) -> None:
    """fs-hv9y: discover_cached_weights detects real weights, rejects README-only/dangling snapshots."""
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"

    # 1. Valid safetensors snapshot.
    s1 = hub / "models--mlx-community--Qwen3-32B-4bit" / "snapshots" / "rev1"
    s1.mkdir(parents=True)
    (s1 / "model.safetensors").write_bytes(b"weights")

    # 2. Valid .mlmodelc directory bundle inside snapshot.
    s2 = hub / "models--acme--vision-ane" / "snapshots" / "rev2" / "encoder.mlmodelc"
    s2.mkdir(parents=True)
    (s2 / "model.mil").write_text("mil", encoding="utf-8")

    # 3. Valid Hugging Face relative symlink into blobs/.
    m3 = hub / "models--acme--sym-model"
    (m3 / "blobs").mkdir(parents=True)
    (m3 / "blobs" / "blob_abc").write_bytes(b"real-blob")
    s3 = m3 / "snapshots" / "rev3"
    s3.mkdir(parents=True)
    os.symlink("../../blobs/blob_abc", s3 / "model.bin")

    # 4. README-only incomplete snapshot (MUST be ignored!).
    s4 = hub / "models--openai--gpt-oss-20b" / "snapshots" / "rev4"
    s4.mkdir(parents=True)
    (s4 / "README.md").write_text("# incomplete", encoding="utf-8")
    (s4 / "config.json").write_text("{}", encoding="utf-8")

    # 5. Broken symlink snapshot (MUST be ignored!).
    s5 = hub / "models--broken--dangling-7b" / "snapshots" / "rev5"
    s5.mkdir(parents=True)
    os.symlink("../../blobs/does_not_exist", s5 / "model.safetensors")

    # 6. No snapshots directory at all (MUST be ignored!).
    (hub / "models--empty--no-snaps").mkdir(parents=True)

    # 7. Custom weights_dirs with valid .npz/.aimodel and invalid README-only dir.
    wdir = tmp_path / "local_weights"
    (wdir / "custom-npz").mkdir(parents=True)
    (wdir / "custom-npz" / "weights.npz").write_bytes(b"npz")
    (wdir / "custom-aimodel").mkdir(parents=True)
    (wdir / "custom-aimodel" / "net.aimodel").write_bytes(b"ai")
    (wdir / "readme-only-local").mkdir(parents=True)
    (wdir / "readme-only-local" / "README.md").write_text("only readme", encoding="utf-8")

    discovered = discover_cached_weights(
        [wdir],
        hf_home=hf_home,
        explicit=("pinned-first", "vision-ane"),
    )
    # Explicit entries come first in order, deduplicated.
    assert discovered[0] == "pinned-first"
    assert discovered[1] == "vision-ane"
    assert discovered.count("vision-ane") == 1
    assert "mlx-community/Qwen3-32B-4bit" in discovered
    assert "Qwen3-32B-4bit" in discovered
    assert "acme/vision-ane" in discovered
    assert "acme/sym-model" in discovered
    assert "sym-model" in discovered
    assert "custom-npz" in discovered
    assert "custom-aimodel" in discovered
    # README-only, dangling symlink, and empty models MUST be absent!
    assert "openai/gpt-oss-20b" not in discovered
    assert "gpt-oss-20b" not in discovered
    assert "broken/dangling-7b" not in discovered
    assert "dangling-7b" not in discovered
    assert "empty/no-snaps" not in discovered
    assert "readme-only-local" not in discovered

    # Bounded max_entries preserves explicit first.
    capped = discover_cached_weights([wdir], hf_home=hf_home, explicit=("pinned-first",), max_entries=3)
    assert len(capped) == 3
    assert capped[0] == "pinned-first"

    # WorkerAgent advertises auto-discovered weights on registration.
    client = FakeCoordinatorClient()
    probe = FakeProbe(
        hw=replace(FakeProbe().hw, has_weights=[]),
    )
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            has_weights=("explicit-w",),
            weights_dirs=(str(wdir),),
            hf_home=str(hf_home),
            auto_scan_weights=True,
        ),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        reg_caps = client.register_calls[0][1]
        assert reg_caps.has_weights[0] == "explicit-w"
        assert "mlx-community/Qwen3-32B-4bit" in reg_caps.has_weights
        assert "Qwen3-32B-4bit" in reg_caps.has_weights
        assert "custom-npz" in reg_caps.has_weights
        assert "openai/gpt-oss-20b" not in reg_caps.has_weights
    finally:
        agent.shutdown(grace_sec=0.5)


def test_liveness_forwarding_overrun_cap_flock_holder_and_swap_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-tvaw: overrun cap, flock holder inspection, swap_free_mib, and live heartbeat liveness."""
    from fast_worker import legacy_lock as legacy_lock_mod

    # 1. External flock holder + swap_free_mib forwarded into NodeTelemetry.
    lock_file = tmp_path / "ext.lock"
    lock_file.write_text("", encoding="utf-8")
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        monkeypatch.setattr(
            legacy_lock_mod,
            "inspect_external_flock_holder",
            lambda path: f"pid=4242 bench.py ({Path(path).name})",
            raising=False,
        )

        class _SwapFreeProbe(FakeProbe):
            def sample_burden(self) -> Any:
                base = super().sample_burden()
                data = base.to_dict()
                data["swap_free_mib"] = 2048.5
                return SimpleNamespace(**data)

        client_t = FakeCoordinatorClient()
        agent_t = WorkerAgent(
            client_t,
            AgentConfig(
                state_dir=tmp_path / "state_t",
                legacy_gpu_lock_path=str(lock_file),
                auto_scan_weights=False,
            ),
            probe=_SwapFreeProbe(),
            executor=MockExecutor(),  # type: ignore[arg-type]
        )
        _, tel = agent_t._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
        assert tel.external_flock_held is True
        assert tel.external_flock_holder == "pid=4242 bench.py (ext.lock)"
        assert tel.swap_free_mib == pytest.approx(2048.5)
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)

    # 2. Default overrun cap via effective_wall_timeout_sec (bounded vs unbounded vs explicit).
    client_cap = FakeCoordinatorClient()
    mock_exec_cap = MockExecutor()
    j_default = _make_job("j-default-cap", profile=Profile.CPU, est_sec=120.0)
    j_unbounded = _make_job("j-unbounded", profile=Profile.CPU, est_sec=120.0, unbounded=True)
    j_explicit = _make_job("j-explicit", profile=Profile.CPU, est_sec=120.0, timeout_sec=45.0)
    cap_q = [j_default, j_unbounded, j_explicit]
    cap_lock = threading.Lock()

    def _cap_claim(n: str, ttl: float, tel: NodeTelemetry | None) -> ClaimResult:
        with cap_lock:
            if cap_q:
                return ClaimResult(job=cap_q.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.05)

    client_cap.claim_handler = _cap_claim
    agent_cap = WorkerAgent(
        client_cap,
        AgentConfig(
            state_dir=tmp_path / "state_cap",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=mock_exec_cap,  # type: ignore[arg-type]
    )
    agent_cap.start()
    try:
        _wait_until(lambda: len(mock_exec_cap.specs) == 3, timeout=5.0)
        assert mock_exec_cap.specs["j-default-cap"].timeout_sec == pytest.approx(720.0)
        assert mock_exec_cap.specs["j-unbounded"].timeout_sec is None
        assert mock_exec_cap.specs["j-explicit"].timeout_sec == pytest.approx(45.0)
    finally:
        for h in list(mock_exec_cap.handles.values()):
            h.finish()
        agent_cap.shutdown(grace_sec=1.0)

    # 3. Live liveness forwarding (last_output_at + last_log_line) to client.heartbeat_job!
    class _LivenessClient(FakeCoordinatorClient):
        def __init__(self) -> None:
            super().__init__()
            self.liveness_heartbeats: list[tuple[str, float | None, str | None]] = []

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            last_output_at: float | None = None,
            last_log_line: str | None = None,
        ) -> LeaseHeartbeatResult:
            with self.lock:
                self.liveness_heartbeats.append((job_id, last_output_at, last_log_line))
            return super().heartbeat_job(
                job_id,
                node_id,
                fencing_token,
                lease_ttl_sec=lease_ttl_sec,
            )

    client_live = _LivenessClient()
    stop_flag = tmp_path / "live.stop"
    live_script = (
        "import pathlib, time\n"
        f"stop = pathlib.Path({str(stop_flag)!r})\n"
        "print('\\x1b[32mepoch 1/3 loss=0.42\\x1b[0m', flush=True)\n"
        "while not stop.exists():\n"
        "    time.sleep(0.03)\n"
    )
    live_job = _make_job(
        "job-live-hb",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", live_script],
    )
    sent_live = {"done": False}
    client_live.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=live_job)
        if not sent_live["done"] and not sent_live.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_live = WorkerAgent(
        client_live,
        AgentConfig(
            state_dir=tmp_path / "state_live",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.6,
            lease_heartbeat_sec=0.04,
            log_flush_interval_sec=0.03,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_live.start()
    try:
        _wait_until(
            lambda: any(
                out_at is not None and line == "epoch 1/3 loss=0.42"
                for _, out_at, line in client_live.liveness_heartbeats
            ),
            timeout=5.0,
            message=f"expected liveness heartbeat, saw {client_live.liveness_heartbeats!r}",
        )
        stop_flag.write_text("1", encoding="utf-8")
        _wait_until(lambda: len(client_live.completions) == 1, timeout=5.0)
    finally:
        stop_flag.write_text("1", encoding="utf-8")
        agent_live.shutdown(grace_sec=1.0)

    # 4. Also verify polling handle.last_output_at / handle.last_log_line forwards cleanly.
    from fast_worker.agent import _ActiveJob

    polled_handle = MockHandle(ExecutionSpec(job_id="j-poll", cmd=["true"]), pgid=51234)
    polled_handle.last_output_at = 1700000123.5  # type: ignore[attr-defined]
    polled_handle.last_log_line = "step=42 tok/s=98.4"  # type: ignore[attr-defined]
    entry_poll = _ActiveJob(job=_make_job("j-poll"), fencing_token=1, handle=polled_handle)  # type: ignore[arg-type]
    hb_kw = agent_live._heartbeat_liveness_kwargs(entry_poll)  # noqa: SLF001
    assert hb_kw == {"last_output_at": 1700000123.5, "last_log_line": "step=42 tok/s=98.4"}


def test_row61_receipt_git_state_and_valid_row61(tmp_path: Path) -> None:
    """fs-h6n7: _probe_git_state + JobReceipt git_head, git_dirty, and valid_row61."""
    # Non-git directory fails soft cleanly.
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    assert _probe_git_state(non_git) == (None, None)
    assert _probe_git_state(None) == (None, None)

    # Create a real temporary git repo.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.test"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=str(repo), check=True)
    tracked = repo / "app.py"
    tracked.write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

    head_sha, dirty = _probe_git_state(repo)
    assert head_sha is not None and len(head_sha) >= 7
    assert dirty is False

    # Run a clean Row-61 job in the clean repo -> valid_row61=True, git_dirty=False.
    client_clean = FakeCoordinatorClient()
    probe_clean = FakeProbe()
    probe_clean.update_sample(
        swap_used_mib=50.0,
        agx_device_util_pct=1.0,
        gpu_cltm_clamped_frac=0.0,
    )
    job_clean = _make_job(
        "row61-clean",
        profile=Profile.BENCH,
        quiesce="strict",
        cwd=str(repo),
        cmd=[sys.executable, "-c", "print('bench ok')"],
    )
    sent_clean = {"done": False}
    client_clean.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_clean)
        if not sent_clean["done"] and not sent_clean.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_clean = WorkerAgent(
        client_clean,
        AgentConfig(
            state_dir=tmp_path / "state_clean",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=probe_clean,
        executor=JobExecutor(),
    )
    agent_clean.start()
    try:
        _wait_until(lambda: len(client_clean.completions) == 1, timeout=5.0)
    finally:
        agent_clean.shutdown(grace_sec=1.0)

    r_clean = JobReceipt.from_dict(client_clean.completions[0]["receipt"])
    assert r_clean.git_head == head_sha
    assert r_clean.git_dirty is False
    assert r_clean.valid_row61 is True
    assert "git_dirty_note" not in r_clean.extra

    # Dirty the tracked file AND introduce swap growth during execution -> git_dirty=True, valid_row61=False.
    tracked.write_text("print('v2-dirty')\n", encoding="utf-8")
    client_dirty = FakeCoordinatorClient()
    probe_dirty = FakeProbe()
    probe_dirty.update_sample(swap_used_mib=50.0, agx_device_util_pct=0.5, gpu_cltm_clamped_frac=0.0)
    mock_exec_dirty = MockExecutor()
    job_dirty = _make_job("row61-dirty", profile=Profile.BENCH, quiesce="strict", cwd=str(repo))
    sent_dirty = {"done": False}
    client_dirty.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_dirty)
        if not sent_dirty["done"] and not sent_dirty.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_dirty = WorkerAgent(
        client_dirty,
        AgentConfig(
            state_dir=tmp_path / "state_dirty",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=probe_dirty,
        executor=mock_exec_dirty,  # type: ignore[arg-type]
    )
    agent_dirty.start()
    try:
        _wait_until(lambda: "row61-dirty" in mock_exec_dirty.handles, timeout=5.0)
        # Swap grows while job runs -> swap_delta_mib == +15.0 -> invalid Row-61!
        probe_dirty.update_sample(swap_used_mib=65.0)
        mock_exec_dirty.handles["row61-dirty"].finish()
        _wait_until(lambda: len(client_dirty.completions) == 1, timeout=5.0)
    finally:
        agent_dirty.shutdown(grace_sec=1.0)

    r_dirty = JobReceipt.from_dict(client_dirty.completions[0]["receipt"])
    assert r_dirty.git_head == head_sha
    assert r_dirty.git_dirty is True
    assert "git_dirty_note" in r_dirty.extra
    assert r_dirty.swap_delta_mib == pytest.approx(15.0)
    assert r_dirty.valid_row61 is False


def test_apfs_cow_overlay_and_symlink_escape_rejection(tmp_path: Path) -> None:
    """fs-hv9y: overlay_cow_artifacts clones packages/*/{artifacts,build}, rejects symlink escapes, wires into HttpBundleSyncer."""
    from fast_worker.sync import (
        BundleSecurityError,
        BundleWorkspaceSyncer,
        HttpBundleSyncer,
        overlay_cow_artifacts,
        pack_bundle,
    )

    assert BundleWorkspaceSyncer is HttpBundleSyncer

    base_repo = tmp_path / "base_repo"
    (base_repo / "packages" / "fast-bge-small" / "artifacts").mkdir(parents=True)
    (base_repo / "packages" / "fast-bge-small" / "artifacts" / "model.bin").write_bytes(b"bge-data")
    (base_repo / "packages" / "fast-bge-small" / "build").mkdir(parents=True)
    (base_repo / "packages" / "fast-bge-small" / "build" / "lib.o").write_bytes(b"obj-data")

    target_dir = tmp_path / "target"
    # Pre-create build/ in target to verify existing target subdirs are NOT overwritten.
    (target_dir / "packages" / "fast-bge-small" / "build").mkdir(parents=True)
    (target_dir / "packages" / "fast-bge-small" / "build" / "keep.txt").write_text("keep", encoding="utf-8")

    cloned = overlay_cow_artifacts(base_repo, target_dir)
    assert cloned == ["packages/fast-bge-small/artifacts"]
    assert (target_dir / "packages" / "fast-bge-small" / "artifacts" / "model.bin").read_bytes() == b"bge-data"
    assert (target_dir / "packages" / "fast-bge-small" / "build" / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (target_dir / "packages" / "fast-bge-small" / "build" / "lib.o").exists()

    # Verify fallback when cp -cR fails (e.g. non-APFS volume) using injected runner stub.
    target_fb = tmp_path / "target_fb"
    target_fb.mkdir()
    invoked_cmds: list[list[str]] = []

    def _fallback_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        invoked_cmds.append(list(cmd))
        if cmd[:2] == ["cp", "-cR"]:
            return subprocess.CompletedProcess(cmd, 1, "", "Operation not supported")
        # Fall back to real cp -a (or copytree if cp -a fails)
        return subprocess.CompletedProcess(cmd, 1, "", "simulated fallback")

    cloned_fb = overlay_cow_artifacts(base_repo, target_fb, runner=_fallback_runner)
    assert cloned_fb == ["packages/fast-bge-small/artifacts", "packages/fast-bge-small/build"]
    if sys.platform == "darwin":
        assert any(c[:2] == ["cp", "-cR"] for c in invoked_cmds)
    assert any(c[:2] == ["cp", "-a"] for c in invoked_cmds)
    assert (target_fb / "packages" / "fast-bge-small" / "artifacts" / "model.bin").read_bytes() == b"bge-data"

    # Symlink escape rejection: top-level subdir symlink outside base_repo.
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret", encoding="utf-8")
    evil_base_1 = tmp_path / "evil_base_1"
    (evil_base_1 / "packages" / "pkg-a").mkdir(parents=True)
    os.symlink(str(outside), evil_base_1 / "packages" / "pkg-a" / "artifacts")
    t_evil_1 = tmp_path / "t_evil_1"
    t_evil_1.mkdir()
    with pytest.raises(BundleSecurityError):
        overlay_cow_artifacts(evil_base_1, t_evil_1)

    # Symlink escape rejection: nested file symlink escaping base_repo.
    evil_base_2 = tmp_path / "evil_base_2"
    (evil_base_2 / "packages" / "pkg-b" / "artifacts").mkdir(parents=True)
    os.symlink(str(outside / "secret.txt"), evil_base_2 / "packages" / "pkg-b" / "artifacts" / "leak.txt")
    t_evil_2 = tmp_path / "t_evil_2"
    t_evil_2.mkdir()
    with pytest.raises(BundleSecurityError):
        overlay_cow_artifacts(evil_base_2, t_evil_2)

    # Wired into HttpBundleSyncer.materialize_for_job when job.cow_overlay=True!
    bundle_src = tmp_path / "bundle_src"
    bundle_src.mkdir()
    (bundle_src / "script.py").write_text("print('hi')\n", encoding="utf-8")
    archive_bytes, bundle_sha = pack_bundle(bundle_src)

    class _BundleClient(FakeCoordinatorClient):
        def download_bundle(self, bundle_id: str) -> bytes:
            assert bundle_id == bundle_sha
            return archive_bytes

    syncer = HttpBundleSyncer(base_repo_dir=base_repo)
    cow_job = _make_job(
        "job-cow-bundle",
        profile=Profile.CPU,
        sync_mode="bundle",
        bundle_id=bundle_sha,
        cow_overlay=True,
    )
    work_root = tmp_path / "work_root"
    mat_dir = syncer.materialize_for_job(cow_job, _BundleClient(), work_root)
    try:
        assert (mat_dir / "script.py").exists()
        assert (mat_dir / "packages" / "fast-bge-small" / "artifacts" / "model.bin").read_bytes() == b"bge-data"
    finally:
        syncer.cleanup_workdir(cow_job, mat_dir)


def test_rsync_artifact_pull_sha256_verification_and_fail_closed_delete(tmp_path: Path) -> None:
    """fs-hv9y: pull_artifacts_rsync + SHA-256 verification (pass, mismatch fail-closed, delete_remote)."""
    from fast_worker.sync import (
        ArtifactSyncError,
        BundleSecurityError,
        RsyncArtifactSyncer,
        compute_file_sha256,
        pull_artifacts_rsync,
        verify_sha256_manifest,
    )

    # Helper payload & exact SHA-256.
    src_payload = b"large-model-checkpoint-bytes-1234567890"
    src_file = tmp_path / "source_weights.safetensors"
    src_file.write_bytes(src_payload)
    expected_digest = compute_file_sha256(src_file)
    assert expected_digest == hashlib.sha256(src_payload).hexdigest()

    # 1. Pass case (delete_remote=False) + exact rsync argv check (zero shell=True).
    dest_ok = tmp_path / "dest_ok"
    calls_ok: list[tuple[list[str], dict[str, Any]]] = []

    def _sim_rsync_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_ok.append((list(cmd), dict(kwargs)))
        assert kwargs.get("shell") is None or kwargs.get("shell") is False
        if cmd[0] == "rsync":
            stage_dir = Path(cmd[-1])
            assert stage_dir != dest_ok
            (stage_dir / "weights.safetensors").write_bytes(src_payload)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    res_ok = pull_artifacts_rsync(
        "worker@10.0.0.12",
        ["/var/tmp/fw/job-1/weights.safetensors"],
        dest_ok,
        expected_sha256={"weights.safetensors": expected_digest},
        delete_remote=False,
        runner=_sim_rsync_ok,
    )
    assert res_ok["ok"] is True
    assert res_ok["verified"] is True
    assert res_ok["deleted_remote"] is False
    assert res_ok["sha256"] == {"weights.safetensors": expected_digest}
    assert len(calls_ok) == 1
    rsync_argv = calls_ok[0][0]
    assert rsync_argv[:6] == [
        "rsync",
        "-rt",
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--partial",
    ]
    e_idx = rsync_argv.index("-e")
    assert "ServerAliveInterval=15" in rsync_argv[e_idx + 1]
    assert "ServerAliveCountMax=3" in rsync_argv[e_idx + 1]
    assert "BatchMode=yes" in rsync_argv[e_idx + 1]
    assert "worker@10.0.0.12:/var/tmp/fw/job-1/weights.safetensors" in rsync_argv
    assert not any(p.name.startswith(".dest_ok.fw-stage-") for p in tmp_path.iterdir())
    assert verify_sha256_manifest(dest_ok, {"weights.safetensors": expected_digest}) == {
        "weights.safetensors": expected_digest
    }

    # 2. Pass case with delete_remote=True -> remote rm runs ONLY AFTER SHA-256 verified!
    dest_del = tmp_path / "dest_del"
    calls_del: list[list[str]] = []

    def _sim_rsync_del(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_del.append(list(cmd))
        if cmd[0] == "rsync":
            (Path(cmd[-1]) / "weights.safetensors").write_bytes(src_payload)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    syncer = RsyncArtifactSyncer("worker@10.0.0.12", delete_remote=True, runner=_sim_rsync_del)
    res_del = syncer.pull(
        ["/var/tmp/fw/job-1/weights.safetensors"],
        dest_del,
        expected_sha256={"weights.safetensors": expected_digest},
    )
    assert res_del["deleted_remote"] is True
    assert len(calls_del) == 2
    assert calls_del[0][0] == "rsync"
    assert calls_del[1][0] == "ssh"
    assert "rm -rf -- /var/tmp/fw/job-1/weights.safetensors" in calls_del[1][-1]

    # 3. SHA-256 mismatch fail-closed: raises BundleSecurityError, cleans staging, NEVER pollutes dest or deletes remote!
    dest_bad = tmp_path / "dest_bad"
    calls_bad: list[list[str]] = []

    def _sim_rsync_corrupt(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_bad.append(list(cmd))
        if cmd[0] == "rsync":
            (Path(cmd[-1]) / "weights.safetensors").write_bytes(b"CORRUPTED-BYTES")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(BundleSecurityError, match="SHA-256 mismatch"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/job-1/weights.safetensors"],
            dest_bad,
            expected_sha256={"weights.safetensors": expected_digest},
            delete_remote=True,
            runner=_sim_rsync_corrupt,
        )
    # CRITICAL: ssh rm MUST NOT have been invoked, dest_bad MUST NOT be polluted, staging MUST be gone!
    assert len(calls_bad) == 1
    assert calls_bad[0][0] == "rsync"
    assert not (dest_bad / "weights.safetensors").exists()
    assert not any(p.name.startswith(".dest_bad.fw-stage-") for p in tmp_path.iterdir())

    # 4. Fail-closed validation: delete_remote=True without expected_sha256, traversal, and injection!
    never_called: list[list[str]] = []

    def _never_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        never_called.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(ValidationError, match="expected_sha256"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/job-1/weights.safetensors"],
            tmp_path / "dest_no_hash",
            expected_sha256=None,
            delete_remote=True,
            runner=_never_run,
        )
    with pytest.raises(BundleSecurityError):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/../../etc/passwd"],
            tmp_path / "dest_trav",
            runner=_never_run,
        )
    with pytest.raises(BundleSecurityError):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/ok.bin"],
            tmp_path / "a" / ".." / "escape",
            runner=_never_run,
        )
    with pytest.raises(BundleSecurityError):
        pull_artifacts_rsync(
            "-oProxyCommand=evil",
            ["/var/tmp/fw/ok.bin"],
            tmp_path / "dest_host",
            runner=_never_run,
        )
    assert never_called == []

    # 5. Non-zero rsync exit raises ArtifactSyncError (subclass of RuntimeError & FastWorkerError).
    with pytest.raises(ArtifactSyncError, match="exit=23"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/missing.bin"],
            tmp_path / "dest_err",
            runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 23, "", "file vanished"),
        )

    # 6. WorkerAgent with artifact_sync_mode="rsync" emits SHA-256 manifest in receipt instead of HTTP upload.
    art_wd = tmp_path / "rsync_art_wd"
    art_wd.mkdir()
    client_rs = FakeCoordinatorClient()
    rs_job = _make_job(
        "job-rsync-manifest",
        profile=Profile.CPU,
        cwd=str(art_wd),
        cmd=[
            sys.executable,
            "-c",
            "from pathlib import Path; Path('big.safetensors').write_bytes(b'big-weights-payload')",
        ],
        artifacts=["*.safetensors"],
        artifact_sync_mode="rsync",
    )
    sent_rs = {"done": False}
    client_rs.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=rs_job)
        if not sent_rs["done"] and not sent_rs.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_rs = WorkerAgent(
        client_rs,
        AgentConfig(
            state_dir=tmp_path / "state_rs",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_rs.start()
    try:
        _wait_until(lambda: len(client_rs.completions) == 1, timeout=5.0)
    finally:
        agent_rs.shutdown(grace_sec=1.0)

    comp_rs = client_rs.completions[0]
    assert comp_rs["state"] == "succeeded"
    assert client_rs.uploaded_artifacts == []
    assert comp_rs["artifact_ids"] == ["big.safetensors"]
    receipt_rs = JobReceipt.from_dict(comp_rs["receipt"])
    assert receipt_rs.extra["artifact_sync_mode"] == "rsync"
    assert receipt_rs.extra["artifact_sha256"] == {
        "big.safetensors": hashlib.sha256(b"big-weights-payload").hexdigest()
    }


def test_preflight_abortable_pgid_reap_and_build_child_env_strips_stale_locks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind review P1: preflight aborts promptly on abort_event, reaps grandchild PGID, strips stale lock env."""
    from fast_worker.agent import _run_preflight_cmd
    from fast_worker.legacy_lock import (
        GENERIC_GPU_LOCK_HELD_ENV,
        GPU_LOCK_HELD_PATH_ENV,
        M4_LOCK_HELD_ENV,
    )
    from fast_worker.placement import list_pgid_pids

    # 1. Direct abort_event interrupts hanging preflight with grandchild in < 1.0s and reaps full PGID.
    pid_marker = tmp_path / "pf_pgid.txt"
    abort_ev = threading.Event()
    result_holder: dict[str, Any] = {}

    def _run_pf() -> None:
        result_holder["res"] = _run_preflight_cmd(
            f"echo $$ > {pid_marker}; (sleep 30 & wait)",
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_sec=20.0,
            abort_event=abort_ev,
        )

    t0 = time.monotonic()
    pf_thr = threading.Thread(target=_run_pf, daemon=True)
    pf_thr.start()
    _wait_until(
        lambda: pid_marker.exists() and pid_marker.read_text(encoding="utf-8").strip().isdigit(),
        timeout=3.0,
        message="preflight process did not record its pgid",
    )
    pf_pgid = int(pid_marker.read_text(encoding="utf-8").strip())
    t_abort = time.monotonic()
    abort_ev.set()
    pf_thr.join(timeout=2.0)
    assert not pf_thr.is_alive(), "preflight did not abort promptly"
    assert time.monotonic() - t_abort < 1.0
    assert time.monotonic() - t0 < 5.0
    pf_ok, pf_rc, pf_err, pf_log = result_holder["res"]
    assert pf_ok is False
    assert pf_rc is None
    assert pf_err == "preflight_aborted"
    assert "aborted" in pf_log.lower()
    assert list_pgid_pids(pf_pgid) == []

    # 2. WorkerAgent builds preflight_env via build_child_env and strips stale inherited GPU lock env vars.
    monkeypatch.setenv(M4_LOCK_HELD_ENV, "1")
    monkeypatch.setenv(GENERIC_GPU_LOCK_HELD_ENV, "1")
    monkeypatch.setenv(GPU_LOCK_HELD_PATH_ENV, "/tmp/m4_gpu_validation.lock")
    monkeypatch.setenv("TMPDIR", "/tmp")

    wd = tmp_path / "pf_env_wd"
    wd.mkdir()
    env_dump = wd / "pf_env.json"
    dump_script = (
        f"{sys.executable} -c "
        "\"import json, os; "
        f"open({str(env_dump)!r}, 'w').write(json.dumps(dict(os.environ)))\""
    )
    client_env = FakeCoordinatorClient()
    job_env = _make_job(
        "job-pf-env",
        profile=Profile.CPU,
        cwd=str(wd),
        preflight_cmd=dump_script,
        cmd=[sys.executable, "-c", "print('ok')"],
    )
    sent_env = {"done": False}
    client_env.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_env)
        if not sent_env["done"] and not sent_env.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_env = WorkerAgent(
        client_env,
        AgentConfig(
            state_dir=tmp_path / "state_pf_env",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_env.start()
    try:
        _wait_until(lambda: len(client_env.completions) == 1, timeout=5.0)
    finally:
        agent_env.shutdown(grace_sec=1.0)

    assert client_env.completions[0]["state"] == "succeeded"
    seen_env = json.loads(env_dump.read_text(encoding="utf-8"))
    assert M4_LOCK_HELD_ENV not in seen_env
    assert GENERIC_GPU_LOCK_HELD_ENV not in seen_env
    assert GPU_LOCK_HELD_PATH_ENV not in seen_env
    assert "127.0.0.1" in seen_env.get("NO_PROXY", "")
    assert "localhost" in seen_env.get("NO_PROXY", "")
    if sys.platform == "darwin":
        assert seen_env.get("TMPDIR") == "/private/tmp"

    # 3. WorkerAgent cancels a hanging preflight via lease-heartbeat cancel_requested in < 1.5s.
    client_cancel = FakeCoordinatorClient()
    cancel_flag = {"hit": False}

    def _cancel_on_hb(*_a: Any, **_k: Any) -> LeaseHeartbeatResult:
        cancel_flag["hit"] = True
        return LeaseHeartbeatResult(
            abort=False,
            cancel_requested=True,
            lease_expires_at=time.time() + 30.0,
        )

    client_cancel.heartbeat_job = _cancel_on_hb  # type: ignore[method-assign]
    job_cancel = _make_job(
        "job-pf-cancel",
        profile=Profile.CPU,
        cwd=str(wd),
        preflight_cmd="sleep 30",
        fencing_token=9,
    )
    sent_cancel = {"done": False}
    client_cancel.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_cancel)
        if not sent_cancel["done"] and not sent_cancel.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_cancel = WorkerAgent(
        client_cancel,
        AgentConfig(
            state_dir=tmp_path / "state_pf_cancel",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.6,
            lease_heartbeat_sec=0.05,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    t_start = time.monotonic()
    agent_cancel.start()
    try:
        _wait_until(
            lambda: len(client_cancel.completions) == 1,
            timeout=3.0,
            message="hanging preflight did not cancel promptly on heartbeat cancel_requested",
        )
        assert time.monotonic() - t_start < 2.0
    finally:
        agent_cancel.shutdown(grace_sec=0.5)

    assert cancel_flag["hit"] is True
    assert client_cancel.completions[0]["state"] == "cancelled"
    assert client_cancel.completions[0]["receipt"]["extra"].get("preflight_aborted") is True


def test_agent_p2_hardening_weights_log_shipper_flock_nonblocking_cltm_quiescence_and_mem_heavy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind review P2: .gguf/.mlx+bounds, log shipper liveness, non-blocking flock, max CLTM, quiescence fail-closed, MEM_HEAVY count."""
    from fast_worker import legacy_lock as legacy_lock_mod
    from fast_worker.agent import _ActiveJob, _LocalLogShipper

    # 1. discover_cached_weights detects .gguf & .mlx, respects per-dir cap, max_entries, and deadline.
    wdir = tmp_path / "weights_p2"
    (wdir / "llama3-gguf").mkdir(parents=True)
    (wdir / "llama3-gguf" / "model.q4.gguf").write_bytes(b"gguf")
    (wdir / "qwen-mlx").mkdir(parents=True)
    (wdir / "qwen-mlx" / "weights.mlx").write_bytes(b"mlx")
    (wdir / "standalone.gguf").write_bytes(b"solo-gguf")
    (wdir / "empty-readme").mkdir(parents=True)
    (wdir / "empty-readme" / "README.md").write_text("hi", encoding="utf-8")

    found = discover_cached_weights([wdir], hf_home=tmp_path / "no_hf")
    assert "llama3-gguf" in found
    assert "qwen-mlx" in found
    assert "standalone.gguf" in found
    assert "empty-readme" not in found

    # Immediate deadline_sec=0.0 returns cleanly without stalling and preserves explicit entries.
    expired = discover_cached_weights(
        [wdir],
        hf_home=tmp_path / "no_hf",
        explicit=("pinned-model",),
        deadline_sec=0.0,
    )
    assert expired == ("pinned-model",)

    # Per-dir entry cap bounds huge directories.
    capped_dir = tmp_path / "many_dirs"
    capped_dir.mkdir()
    for idx in range(15):
        d = capped_dir / f"m{idx:02d}"
        d.mkdir()
        (d / "w.gguf").write_bytes(b"g")
    bounded = discover_cached_weights(
        [capped_dir],
        hf_home=tmp_path / "no_hf",
        max_entries_per_dir=3,
    )
    assert len(bounded) <= 3

    # 2. _LocalLogShipper MUST NOT advance _line_tail or call _on_output_liveness when append_job_logs fails.
    log_file = tmp_path / "ship.log"
    log_file.write_bytes(b"step 1 ok\n")
    liveness_events: list[tuple[float, str | None]] = []

    class _FlakyLogClient(FakeCoordinatorClient):
        def __init__(self) -> None:
            super().__init__()
            self.should_fail = True

        def append_job_logs(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            data: bytes,
        ) -> Any:
            if self.should_fail:
                raise ConnectionError("transient coordinator blip")
            return super().append_job_logs(job_id, node_id, fencing_token, data)

    flaky_client = _FlakyLogClient()
    ship_entry = _ActiveJob(job=_make_job("j-ship"), fencing_token=1)
    shipper = _LocalLogShipper(
        log_path=log_file,
        entry=ship_entry,
        node_id="n1",
        client=flaky_client,
        interval_sec=1.0,
        on_fencing_abort=lambda *_a, **_k: None,
        on_output_liveness=lambda _e, ts, line: liveness_events.append((ts, line)),
    )
    shipper.flush_once()
    assert liveness_events == []
    assert shipper._offset == 0  # noqa: SLF001
    assert shipper._line_tail == ""  # noqa: SLF001

    # Once coordinator recovers, retry ships the chunk and records liveness exactly once.
    flaky_client.should_fail = False
    shipper.flush_once()
    assert len(liveness_events) == 1
    assert liveness_events[0][1] == "step 1 ok"
    assert shipper._offset == len(b"step 1 ok\n")  # noqa: SLF001

    # 3. Non-blocking single-flight external_flock_holder refresh NEVER blocks _claim_loop path.
    lock_file = tmp_path / "slow_lsof.lock"
    lock_file.write_text("", encoding="utf-8")
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inspect_started = threading.Event()
    release_inspect = threading.Event()
    inspect_calls = {"n": 0}
    try:
        def _slow_inspect(path: str) -> str:
            inspect_calls["n"] += 1
            inspect_started.set()
            release_inspect.wait(timeout=5.0)
            return f"pid=9999 slow.py ({Path(path).name})"

        monkeypatch.setattr(
            legacy_lock_mod,
            "inspect_external_flock_holder",
            _slow_inspect,
            raising=False,
        )
        agent_nb = WorkerAgent(
            FakeCoordinatorClient(),
            AgentConfig(
                state_dir=tmp_path / "state_nb",
                legacy_gpu_lock_path=str(lock_file),
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=MockExecutor(),  # type: ignore[arg-type]
        )
        t_nb = time.monotonic()
        for _ in range(3):
            _, tel_nb = agent_nb._sample_and_assess_burden(  # noqa: SLF001
                force_quiescence_scan=False,
                allow_flock_holder_probe=False,
            )
            assert tel_nb.external_flock_held is True
        elapsed_nb = time.monotonic() - t_nb
        assert elapsed_nb < 0.25, f"claim-loop telemetry blocked on lsof ({elapsed_nb:.2f}s)"
        assert inspect_started.wait(timeout=1.0)
        assert inspect_calls["n"] == 1  # Strictly single-flight!
        release_inspect.set()
        _wait_until(
            lambda: agent_nb._sample_and_assess_burden(  # noqa: SLF001
                force_quiescence_scan=False,
                allow_flock_holder_probe=False,
            )[1].external_flock_holder
            == "pid=9999 slow.py (slow_lsof.lock)",
            timeout=2.0,
        )
    finally:
        release_inspect.set()
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)

    # 4. _assemble_receipt uses max(pre, post) for gpu_cltm_clamped_frac (catching pre-launch clamping).
    agent_rec = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "state_rec",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    pre_clamped = HostBurdenSample(
        timestamp=time.time(),
        swap_used_mib=10.0,
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.35,
    )
    post_clear = HostBurdenSample(
        timestamp=time.time(),
        swap_used_mib=10.0,
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
    )
    rec_cltm = agent_rec._assemble_receipt(  # noqa: SLF001
        entry=_ActiveJob(job=_make_job("j-cltm", profile=Profile.BENCH, quiesce="strict"), fencing_token=1),
        exec_receipt=None,
        state=str(JobState.SUCCEEDED),
        exit_code=0,
        failure_reason=None,
        pre_sample=pre_clamped,
        post_sample=post_clear,
        pre_contenders=0,
        artifact_names=[],
        pinned_cores=None,
    )
    assert rec_cltm.gpu_cltm_frac == pytest.approx(0.35)
    assert rec_cltm.valid_row61 is False

    # 5. _run_quiescence_scan raising during _run_job sets extra["quiescence_passed"]=False -> valid_row61=False!
    client_qfail = FakeCoordinatorClient()
    boom_armed = {"on": False}

    def _boom_quiesce_on_job(**_kwargs: Any) -> QuiescenceReport:
        if boom_armed["on"]:
            raise RuntimeError("ps scan failed")
        return QuiescenceReport(
            quiescent=True,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=0.0,
            external_flock_held=False,
            reason="quiescent",
        )

    qfail_job = _make_job(
        "job-qscan-err",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", "print('ran')"],
    )
    sent_qf = {"done": False}

    def _claim_qfail(n: str, ttl: float, tel: NodeTelemetry | None) -> ClaimResult:
        if not sent_qf["done"]:
            sent_qf["done"] = True
            boom_armed["on"] = True
            return ClaimResult(job=qfail_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client_qfail.claim_handler = _claim_qfail
    probe_qf = FakeProbe()
    probe_qf.update_sample(swap_used_mib=10.0, agx_device_util_pct=0.0, gpu_cltm_clamped_frac=0.0)
    agent_qf = WorkerAgent(
        client_qfail,
        AgentConfig(
            state_dir=tmp_path / "state_qf",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            burden_interval_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe_qf,
        executor=JobExecutor(),
        quiescence_checker=_boom_quiesce_on_job,
    )
    agent_qf.start()
    try:
        _wait_until(lambda: len(client_qfail.completions) == 1, timeout=5.0)
    finally:
        agent_qf.shutdown(grace_sec=1.0)

    r_qf = JobReceipt.from_dict(client_qfail.completions[0]["receipt"])
    assert r_qf.exit_code == 0
    assert r_qf.extra.get("quiescence_passed") is False
    assert r_qf.valid_row61 is False

    # 6. MEM_WORKLOAD_CLASSES active job counts as managed -> busy_managed & allow_strict_bench=False!
    agent_mem = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "state_mem",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    mem_job = _make_job("j-mem-1", profile=Profile.MEM_HEAVY)
    with agent_mem._state_lock:  # noqa: SLF001
        agent_mem._active_jobs[mem_job.job_id] = _ActiveJob(job=mem_job, fencing_token=1)  # noqa: SLF001
    assessment_mem, tel_mem = agent_mem._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
    assert assessment_mem.burden_state == "busy_managed"
    assert assessment_mem.allow_strict_bench is False
    assert tel_mem.active_jobs == 1
    assert tel_mem.active_gpu_slots == 0


def test_fs_zk8k_agent_strict_reservation_waits_for_cltm_cooldown_without_gpu_livelock(
    tmp_path: Path,
) -> None:
    """fs-zk8k: WorkerAgent holds strict reservation across GPU drain + multi-slice CLTM cooldown
    without pushing fake CONTENDED_EXTERNAL or allowing gpu_decode jobs to cut ahead and re-heat."""
    store = StateStore(tmp_path / "zk8k_agent.db")
    heartbeats_seen: list[NodeTelemetry] = []

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            heartbeats_seen.append(telemetry)
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=32.0,
        total_mem_gb=48.0,
        swap_used_mib=0.0,
        swap_total_mib=4096.0,
        swap_free_mib=4096.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
    )
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-zk8k",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.08,  # Intentionally shorter than CLTM cooldown to prove multi-slice safety!
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: store.get_node("m4-zk8k") is not None, timeout=3.0)

        # 1. Start active gpu_decode job -> heats GPU CLTM to 1.00 (thermal=fair, non-critical).
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g1.py"], est_sec=60.0, mem_gb=4.0),
            job_id="gpu-active",
        )
        _wait_until(lambda: "gpu-active" in mock_exec.handles, timeout=3.0)
        probe.update_sample(thermal_state="fair", gpu_cltm_clamped_frac=1.0)

        # 2. Submit Rank-1 exclusive_bench + a shorter gpu_decode cutter.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=180.0, mem_gb=4.0),
            job_id="bench-starved",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "cutter.py"], est_sec=5.0, mem_gb=4.0),
            job_id="gpu-cutter",
        )

        # Coordinator MUST reserve strict drain for bench-starved even while gpu_cltm_frac == 1.0!
        _wait_until(
            lambda: (n := store.get_node("m4-zk8k")) is not None
            and n.reserved_strict_job_id == "bench-starved",
            timeout=3.0,
            message="expected strict reservation for bench-starved while gpu-active heated CLTM to 1.0",
        )

        # 3. Finish gpu-active while GPU CLTM stays at 0.80 > 0.15 for > 2x strict_quiesce_wait_sec (0.20s).
        mock_exec.handles["gpu-active"].finish()
        probe.update_sample(thermal_state="fair", gpu_cltm_clamped_frac=0.80, agx_device_util_pct=0.0)
        time.sleep(0.22)

        # MUST NOT push fake CONTENDED_EXTERNAL, MUST NOT admit gpu-cutter, MUST preserve reservation!
        assert not any(hb.burden_state == BurdenState.CONTENDED_EXTERNAL for hb in heartbeats_seen)
        assert "gpu-cutter" not in mock_exec.handles
        assert store.get_job("gpu-cutter").state == JobState.QUEUED
        assert store.get_node("m4-zk8k").reserved_strict_job_id == "bench-starved"

        # 4. GPU CLTM cools down to 0.05 <= 0.15 -> bench-starved MUST claim & run FIRST!
        probe.update_sample(thermal_state="nominal", gpu_cltm_clamped_frac=0.05)
        _wait_until(
            lambda: "bench-starved" in mock_exec.handles,
            timeout=3.0,
            message="expected bench-starved to claim immediately once CLTM cooled below threshold",
        )
        assert "gpu-cutter" not in mock_exec.handles
        mock_exec.handles["bench-starved"].finish()
        _wait_until(lambda: store.get_job("bench-starved").state == JobState.SUCCEEDED, timeout=3.0)
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_burden_loop_emits_rate_limited_warning_on_consecutive_heartbeat_failures_fs_jnfe(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-jnfe: consecutive heartbeat failures emit a rate-limited stderr warning + recovery notice."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    fail_mode = {"active": True, "calls": 0}
    orig_hb = client.heartbeat_node

    def _flaky_hb(node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        fail_mode["calls"] += 1
        if fail_mode["active"]:
            raise OSError(65, "No route to host")
        return orig_hb(node_id, telemetry)

    client.heartbeat_node = _flaky_hb  # type: ignore[method-assign]
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m5-jnfe-test",
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.03,
            claim_poll_sec=0.5,
        ),
        probe=probe,
        executor=MockExecutor(),
    )
    agent.start()
    try:
        _wait_until(lambda: fail_mode["calls"] >= 5, timeout=3.0, message="expected >=5 heartbeat attempts")
        err1 = capsys.readouterr().err
        assert err1.count("WARNING: node m5-jnfe-test heartbeat failed") == 1
        assert "No route to host" in err1

        # Recovery logs a single recovery line.
        fail_mode["active"] = False
        before = fail_mode["calls"]
        _wait_until(lambda: fail_mode["calls"] >= before + 2, timeout=3.0)
        err2 = capsys.readouterr().err
        assert "coordinator heartbeat recovered" in err2
    finally:
        agent.shutdown(grace_sec=1.0)


def test_legacy_gpu_queue_sjf_ticket_bridge_handoff_fs_5fq9(tmp_path: Path) -> None:
    """fs-5fq9: fast-worker registers a pure-stdlib legacy SJF ticket while external flock is held and clears it on claim/shutdown."""
    from fast_worker.legacy_lock import (
        LegacyFlockGuard,
        LegacyQueueTicketBridge,
        legacy_queue_dir_for_lock,
    )

    lock_file = tmp_path / "m4_gpu_validation.lock"
    q_root = tmp_path / "legacy_queue"
    q_dir = legacy_queue_dir_for_lock(lock_file, queue_root=q_root)
    q_dir.mkdir(parents=True)

    # Simulate an active legacy gpu_queue holder + a legacy waiter ticket in q_dir.
    legacy_waiter = q_dir / "legacy_waiter_1.json"
    legacy_waiter.write_text(
        json.dumps(
            {
                "ticket_id": "legacy_waiter_1",
                "pid": os.getpid(),
                "est_sec": 600.0,
                "enqueued_at": time.time(),
                "priority": 0,
                "label": "legacy-slow",
                "cmd": "legacy",
                "state": "queued",
                "started_at": None,
            }
        ),
        encoding="utf-8",
    )

    # Unit check on LegacyQueueTicketBridge atomic upsert + clear.
    bridge = LegacyQueueTicketBridge(node_id="m4-test", queue_root=q_root)
    tpath = bridge.upsert(lock_file, est_sec=30.0, enqueued_at=1000.0, priority=0, label="fast-worker:short")
    assert tpath is not None and tpath.exists()
    data = json.loads(tpath.read_text(encoding="utf-8"))
    assert data["state"] == "queued"
    assert data["pid"] == os.getpid()
    assert data["est_sec"] == 30.0
    assert data["enqueued_at"] == 1000.0
    bridge.clear()
    assert not tpath.exists()

    # Integration check: WorkerAgent publishes bridge ticket while external flock is held and
    # clears it automatically once the external flock releases and fast-worker claims the job.
    store = StateStore(tmp_path / "fs5fq9.db")

    class _BridgeStoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def status(
            self,
            *,
            include_why: bool = False,
            include_terminal: bool = False,
            queue: str | None = None,
            limit: int = 100,
        ) -> Any:
            return store.build_cluster_status(
                include_why=include_why,
                include_terminal=include_terminal,
                queue=queue,
                limit=limit,
            )

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult.from_dict(
                store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            )

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    client: Any = _BridgeStoreClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    # Hold the legacy flock from a child process so is_lock_busy(lock_file) is True.
    holder_ready = tmp_path / "holder.ready"
    holder_release = tmp_path / "holder.release"
    holder_code = (
        "import fcntl, pathlib, time\n"
        f"f = open({str(lock_file)!r}, 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        f"pathlib.Path({str(holder_ready)!r}).write_text('1')\n"
        f"while not pathlib.Path({str(holder_release)!r}).exists():\n"
        "    time.sleep(0.02)\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_UN)\n"
        "f.close()\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", holder_code])
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-5fq9",
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=str(lock_file),
            legacy_queue_root=q_root,
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    try:
        _wait_until(lambda: holder_ready.exists(), timeout=3.0, message="holder did not acquire flock")
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["echo", "fast-job"],
                est_sec=20.0,
                label="aged-fast-worker-job",
            ),
            job_id="fw-gpu-1",
            now=time.time() - 2400.0,  # promoted (>1800s wait)
        )
        agent.start()
        _wait_until(
            lambda: agent._legacy_ticket_bridge.active
            and agent._legacy_ticket_bridge.active_path is not None
            and agent._legacy_ticket_bridge.active_path.exists(),
            timeout=3.0,
            message="expected WorkerAgent to publish legacy SJF bridge ticket while external flock held",
        )
        ticket_path = agent._legacy_ticket_bridge.active_path
        assert ticket_path is not None
        ticket_json = json.loads(ticket_path.read_text(encoding="utf-8"))
        assert ticket_json["label"] == "fast-worker:aged-fast-worker-job"
        assert ticket_json["est_sec"] == 20.0
        assert ticket_json["state"] == "queued"

        # Release external flock -> agent claims fw-gpu-1 and clears the bridge ticket!
        holder_release.write_text("1", encoding="utf-8")
        holder.wait(timeout=3.0)
        _wait_until(lambda: "fw-gpu-1" in mock_exec.handles, timeout=3.0, message="expected fw-gpu-1 claimed after flock release")
        _wait_until(lambda: not ticket_path.exists(), timeout=3.0, message="expected bridge ticket cleared after claim")
        mock_exec.handles["fw-gpu-1"].finish()
        _wait_until(lambda: store.get_job("fw-gpu-1").state == JobState.SUCCEEDED, timeout=3.0)
    finally:
        holder_release.write_text("1", encoding="utf-8")
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=2.0)
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_burden_loop_skips_stale_pre_transition_heartbeat_after_status_push(
    tmp_path: Path,
) -> None:
    """In-flight _burden_loop sample taken before _push_status_heartbeat(CONTENDED_EXTERNAL) must not overwrite it."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.03,
            claim_poll_sec=1.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    entered_soft_demotion = threading.Event()
    release_soft_demotion = threading.Event()
    orig_sync_soft = agent._sync_soft_demotion
    paused_once = {"done": False}

    def _blocking_sync_soft(*, reapply_for_stragglers: bool = False) -> None:
        if reapply_for_stragglers and not paused_once["done"]:
            paused_once["done"] = True
            entered_soft_demotion.set()
            release_soft_demotion.wait(timeout=2.0)
        orig_sync_soft(reapply_for_stragglers=reapply_for_stragglers)

    agent._sync_soft_demotion = _blocking_sync_soft  # type: ignore[method-assign]
    agent.start()
    try:
        assert entered_soft_demotion.wait(timeout=2.0), "_burden_loop did not reach sampling window"
        # Simulate strict precheck failure occurring while _burden_loop holds a pre-cooldown IDLE sample.
        with agent._state_lock:
            agent._strict_contended_until = time.monotonic() + 5.0
            agent._heartbeat_epoch += 1
        agent._push_status_heartbeat(override_state=BurdenState.CONTENDED_EXTERNAL)
        hb_idx_after_push = len(client.node_heartbeats)
        assert hb_idx_after_push >= 1
        assert client.node_heartbeats[-1][1].burden_state == BurdenState.CONTENDED_EXTERNAL

        # Unblock the stale _burden_loop tick and wait for subsequent fresh heartbeats.
        release_soft_demotion.set()
        _wait_until(
            lambda: len(client.node_heartbeats) >= hb_idx_after_push + 2,
            timeout=2.0,
            message="expected fresh post-cooldown heartbeats",
        )
        post_states = [t.burden_state for _, t in client.node_heartbeats[hb_idx_after_push - 1 :]]
        assert all(st == BurdenState.CONTENDED_EXTERNAL for st in post_states), (
            f"Stale pre-cooldown heartbeat overwrote CONTENDED_EXTERNAL: {post_states}"
        )
    finally:
        release_soft_demotion.set()
        agent.shutdown(grace_sec=0.5)


def test_strict_quiescence_confirms_zero_agx_after_refresh_interval_fs_pw8p(
    tmp_path: Path,
) -> None:
    """fs-pw8p: _wait_for_strict_quiescence confirms a 0.0% AGX read after one refresh interval."""
    import dataclasses

    # Case 1: first read is a reset-on-read 0.0%, confirmatory read reveals true 28.0% GPU load -> rejected!
    client1 = FakeCoordinatorClient()
    probe1 = FakeProbe()
    probe1.agx_perf_min_interval_sec = 0.03  # type: ignore[attr-defined]
    reads1 = {"n": 0}
    orig_sample1 = probe1.sample_burden

    def _reset_then_busy() -> HostBurdenSample:
        reads1["n"] += 1
        base = orig_sample1()
        util = 0.0 if reads1["n"] == 1 else 28.0
        return dataclasses.replace(base, agx_device_util_pct=util)

    probe1.sample_burden = _reset_then_busy  # type: ignore[method-assign]
    agent1 = WorkerAgent(
        client1,
        AgentConfig(
            state_dir=tmp_path / "s1",
            legacy_gpu_lock_path=None,
            strict_quiesce_wait_sec=0.12,
        ),
        probe=probe1,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    ok1, tel1 = agent1._wait_for_strict_quiescence(min_free_mem_gb=4.0)
    assert ok1 is False
    assert reads1["n"] >= 2
    assert tel1 is not None and tel1.agx_util_pct == 28.0

    # Case 2: genuinely idle GPU (0.0% on both initial and confirmatory read) -> admitted!
    client2 = FakeCoordinatorClient()
    probe2 = FakeProbe()
    probe2.agx_perf_min_interval_sec = 0.02  # type: ignore[attr-defined]
    reads2 = {"n": 0}
    orig_sample2 = probe2.sample_burden

    def _genuinely_idle() -> HostBurdenSample:
        reads2["n"] += 1
        return dataclasses.replace(orig_sample2(), agx_device_util_pct=0.0)

    probe2.sample_burden = _genuinely_idle  # type: ignore[method-assign]
    agent2 = WorkerAgent(
        client2,
        AgentConfig(
            state_dir=tmp_path / "s2",
            legacy_gpu_lock_path=None,
            strict_quiesce_wait_sec=0.30,
        ),
        probe=probe2,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    ok2, tel2 = agent2._wait_for_strict_quiescence(min_free_mem_gb=4.0)
    assert ok2 is True
    assert reads2["n"] == 2
    assert tel2 is not None and tel2.agx_util_pct == 0.0


def test_strict_precheck_failure_clears_reserving_strict_before_release_heartbeats(
    tmp_path: Path,
) -> None:
    """Clearing _reserving_strict_job_id before release prevents RESERVING_STRICT heartbeats in finally window."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()
    bench_job = _make_job("bench-clear-reserving", profile=Profile.BENCH, quiesce="strict", fencing_token=9)

    class _BusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=1.0,
                reason="server_busy",
            )

    release_seen = threading.Event()
    allow_finally = threading.Event()
    orig_release = client.release_job

    def _delayed_release(*args: Any, **kwargs: Any) -> Any:
        res = orig_release(*args, **kwargs)
        release_seen.set()
        allow_finally.wait(timeout=1.0)
        return res

    client.release_job = _delayed_release  # type: ignore[method-assign]
    client.claim_handler = lambda _nid, _ttl, t: (
        ClaimResult(job=None, retry_after_sec=0.03)
        if (t is not None and t.burden_state == BurdenState.CONTENDED_EXTERNAL)
        else ClaimResult(job=bench_job)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19999",),
            burden_interval_sec=0.02,
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.05,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=_BusyEvictor(),
    )
    agent.start()
    try:
        assert release_seen.wait(timeout=3.0), "strict job was not released on eviction failure"
        hbs_at_release = len(client.node_heartbeats)
        _wait_until(
            lambda: len(client.node_heartbeats) >= hbs_at_release + 3,
            timeout=2.0,
            message="expected burden heartbeats while _run_job was stalled between release and finally",
        )
        post_states = [t.burden_state for _, t in client.node_heartbeats[hbs_at_release:]]
        assert all(st == BurdenState.CONTENDED_EXTERNAL for st in post_states), (
            f"Stale RESERVING_STRICT leaked into post-release heartbeats: {post_states}"
        )
    finally:
        allow_finally.set()
        agent.shutdown(grace_sec=0.5)


def test_rotating_macos_contenders_degrade_admission_and_annotate_receipt_fs_y6o7(
    tmp_path: Path,
) -> None:
    """fs-y6o7: rotating OS daemons degrade after max_strict_wait_sec and annotate receipt with quiesce_degraded + contender_samples."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    # Rotate macOS idle daemons continuously: mds -> bird -> XProtectRemediator -> knowledgeconstructiond.
    probe.set_processes(
        [
            ProcessInfo(
                pid=349,
                ppid=1,
                pgid=349,
                cpu_pct=65.0,
                rss_mib=40.0,
                phys_footprint_mib=30.0,
                command="/System/Library/Frameworks/CoreServices.framework/mds",
            ),
        ]
    )
    probe.update_sample(agx_device_util_pct=22.0)

    # Strict bench job that has already waited > max_strict_wait_sec=10s.
    spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py"],
        quiesce="strict",
        max_strict_wait_sec=10.0,
        est_sec=60.0,
    )
    bench_job = JobRecord(
        job_id="bench-degraded-rot",
        spec=spec,
        state=JobState.RUNNING,
        created_at=time.time() - 120.0,
        enqueued_at=time.time() - 120.0,
        fencing_token=1,
    )
    dispatched = {"done": False}

    def _claim_once(_nid: str, _ttl: float, _tel: NodeTelemetry | None) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_once

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.03,
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.25,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: "bench-degraded-rot" in mock_exec.handles,
            timeout=3.0,
            message="degraded strict bench job failed to launch after exceeding max_strict_wait_sec",
        )
        # Rotate contenders while the job is running so _burden_loop captures mid-run samples.
        probe.set_processes(
            [
                ProcessInfo(
                    pid=711,
                    ppid=1,
                    pgid=711,
                    cpu_pct=35.0,
                    rss_mib=25.0,
                    phys_footprint_mib=20.0,
                    command="/System/Library/PrivateFrameworks/CloudDocsDaemon.framework/bird",
                ),
            ]
        )
        time.sleep(0.08)
        probe.set_processes(
            [
                ProcessInfo(
                    pid=922,
                    ppid=1,
                    pgid=922,
                    cpu_pct=52.0,
                    rss_mib=30.0,
                    phys_footprint_mib=25.0,
                    command="/Library/Apple/System/Library/CoreServices/XProtect.app/Contents/MacOS/XProtectRemediatorSnowflake",
                ),
                ProcessInfo(
                    pid=998,
                    ppid=1,
                    pgid=998,
                    cpu_pct=41.0,
                    rss_mib=35.0,
                    phys_footprint_mib=30.0,
                    command="/System/Library/PrivateFrameworks/IntelligencePlatformCore.framework/knowledgeconstructiond",
                ),
            ]
        )
        time.sleep(0.08)
        mock_exec.handles["bench-degraded-rot"].finish()

        _wait_until(
            lambda: len(client.completions) == 1,
            timeout=3.0,
            message="degraded strict bench job did not report completion",
        )
        comp = client.completions[0]
        assert comp["state"] == JobState.SUCCEEDED
        receipt = comp["receipt"]
        assert receipt is not None
        assert receipt["valid_row61"] is False
        extra = receipt.get("extra") or {}
        assert extra.get("quiesce_degraded") is True
        assert float(extra.get("quiesce_degraded_wait_sec", 0.0)) >= 10.0
        contenders_seen = extra.get("contenders_seen") or []
        samples = extra.get("contender_samples") or []
        assert len(samples) >= 2
        joined_seen = " ".join(contenders_seen)
        assert "os_indexing_or_backup:mds" in joined_seen
        assert any(
            token in joined_seen
            for token in (
                "os_indexing_or_backup:bird",
                "os_indexing_or_backup:xprotectremediatorsnowflake",
                "os_indexing_or_backup:knowledgeconstructiond",
            )
        ), f"Expected rotating OS daemons in contenders_seen, got: {contenders_seen}"
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)


def test_agent_midrun_own_agx_valid_and_sustained_contender_invalidates_fs_k8ad(
    tmp_path: Path,
) -> None:
    """fs-k8ad: managed GPU bench's own AGX util stays valid_row61=True; mid-run mediaanalysisd invalidates & heartbeats contended_midrun."""
    # Subtest A: Managed GPU bench drives AGX to 95% with zero external contenders -> valid_row61=True, zero 'during' samples.
    client_clean = FakeCoordinatorClient()
    mock_exec_clean = MockExecutor()
    probe_clean = FakeProbe()
    probe_clean.update_sample(agx_device_util_pct=0.0)
    probe_clean.set_processes([])

    bench_clean = JobRecord(
        job_id="bench-own-agx",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=60.0),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent_clean = {"done": False}
    client_clean.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=bench_clean)
        if not sent_clean["done"] and not sent_clean.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_clean = WorkerAgent(
        client_clean,
        AgentConfig(
            state_dir=tmp_path / "clean",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.02,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.2,
        ),
        probe=probe_clean,
        executor=mock_exec_clean,  # type: ignore[arg-type]
    )
    agent_clean.start()
    try:
        _wait_until(
            lambda: "bench-own-agx" in mock_exec_clean.handles,
            timeout=3.0,
            message="clean strict bench did not launch",
        )
        # Simulate the managed GPU bench driving AGX to 96% with zero external contenders.
        probe_clean.update_sample(agx_device_util_pct=96.0)
        _wait_for_two_burden_ticks(agent_clean, "bench-own-agx")
        probe_clean.update_sample(agx_device_util_pct=0.0)
        mock_exec_clean.handles["bench-own-agx"].finish()
        _wait_until(
            lambda: len(client_clean.completions) == 1,
            timeout=3.0,
            message="clean strict bench did not complete",
        )
        rec_clean = client_clean.completions[0]["receipt"]
        assert rec_clean is not None
        assert rec_clean["valid_row61"] is True
        extra_clean = rec_clean.get("extra") or {}
        during_samples_clean = [
            s for s in (extra_clean.get("contender_samples") or []) if s.get("phase") == "during"
        ]
        assert during_samples_clean == []
        assert int(extra_clean.get("during_total_ticks", 0)) >= 2
        assert int(extra_clean.get("during_contended_ticks", 0)) == 0
    finally:
        for h in list(mock_exec_clean.handles.values()):
            h.finish()
        agent_clean.shutdown(grace_sec=0.5)

    # Subtest B: Clean startup followed by sustained mediaanalysisd mid-run -> valid_row61=False + contended_midrun heartbeat.
    client_bad = FakeCoordinatorClient()
    hb_contended_seen: list[bool] = []
    orig_hb = client_bad.heartbeat_job

    def _spy_hb(
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = 30.0,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        contended_midrun: bool | None = None,
    ) -> LeaseHeartbeatResult:
        if contended_midrun is True:
            hb_contended_seen.append(True)
        return orig_hb(
            job_id,
            node_id,
            fencing_token,
            lease_ttl_sec=lease_ttl_sec,
            last_output_at=last_output_at,
            last_log_line=last_log_line,
            phase=phase,
        )

    client_bad.heartbeat_job = _spy_hb  # type: ignore[method-assign]
    mock_exec_bad = MockExecutor()
    probe_bad = FakeProbe()
    probe_bad.update_sample(agx_device_util_pct=0.0)
    probe_bad.set_processes([])

    bench_bad = JobRecord(
        job_id="bench-midrun-bad",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=60.0),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent_bad = {"done": False}
    client_bad.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=bench_bad)
        if not sent_bad["done"] and not sent_bad.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_bad = WorkerAgent(
        client_bad,
        AgentConfig(
            state_dir=tmp_path / "bad",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.02,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.2,
        ),
        probe=probe_bad,
        executor=mock_exec_bad,  # type: ignore[arg-type]
    )
    agent_bad.start()
    try:
        _wait_until(
            lambda: "bench-midrun-bad" in mock_exec_bad.handles,
            timeout=3.0,
            message="midrun strict bench did not launch",
        )
        # Inject sustained mediaanalysisd mid-run.
        probe_bad.set_processes(
            [
                ProcessInfo(
                    pid=4242,
                    ppid=1,
                    pgid=4242,
                    cpu_pct=300.0,
                    rss_mib=180.0,
                    phys_footprint_mib=180.0,
                    command="/System/Library/PrivateFrameworks/MediaAnalysis.framework/Versions/A/mediaanalysisd",
                )
            ]
        )
        _wait_until(
            lambda: len(hb_contended_seen) >= 1,
            timeout=3.0,
            message="agent did not send contended_midrun=True heartbeat",
        )
        mock_exec_bad.handles["bench-midrun-bad"].finish()
        _wait_until(
            lambda: len(client_bad.completions) == 1,
            timeout=3.0,
            message="midrun strict bench did not complete",
        )
        rec_bad = client_bad.completions[0]["receipt"]
        assert rec_bad is not None
        assert rec_bad["valid_row61"] is False
        extra_bad = rec_bad.get("extra") or {}
        assert extra_bad.get("midrun_contended") is True
        assert extra_bad.get("invalid_reason") == "midrun_contention:os_indexing_or_backup"
        assert int(extra_bad.get("during_max_consec_contended", 0)) >= 2
    finally:
        for h in list(mock_exec_bad.handles.values()):
            h.finish()
        agent_bad.shutdown(grace_sec=0.5)


def test_agent_external_flock_holder_age_ownership_and_cwd_basename_fs_u41c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-u41c: tracks external flock holder first-seen/age, resets on PID change or release, detects orphan vs external ownership, and keeps cwd PII-safe."""
    from fast_worker import agent as agent_mod
    from fast_worker import legacy_lock as ll

    # 1. Pure helper checks: PII-safe cwd basename & ownership classification.
    assert ll._sanitize_cwd_basename("/var/tmp/workspace/fast-silicon/") == "fast-silicon"  # noqa: SLF001
    assert ll._classify_env_text_ownership("python3.12 PATH=/usr/bin FAST_SILICON_GPU_LOCK_HELD=1") == "orphaned fast-worker child"  # noqa: SLF001
    assert ll._classify_env_text_ownership("PATH=/usr/bin\x00FAST_SILICON_GPU_LOCK_HELD_PATH=/tmp/m5.lock\x00") == "orphaned fast-worker child"  # noqa: SLF001
    assert ll._classify_env_text_ownership("python3.12 PATH=/usr/bin HOME=/var/empty") == "external"  # noqa: SLF001
    assert ll._classify_env_text_ownership("python3.12 run.py") == "unknown"  # noqa: SLF001

    # 2. Fake external lock holder tracked across heartbeats in WorkerAgent.
    lock_file = tmp_path / "m5_fake.lock"
    lock_file.write_text("", encoding="utf-8")

    state = {
        "busy": True,
        "info": ll.ExternalFlockHolderInfo(
            summary="pid=56578 cmd=python3.12",
            pid=56578,
            cmd="python3.12",
            cwd_basename="my-project",
            ownership="orphaned fast-worker child",
        ),
    }
    monkeypatch.setattr(agent_mod, "is_lock_busy", lambda _p: bool(state["busy"]))
    monkeypatch.setattr(ll, "is_lock_busy", lambda _p: bool(state["busy"]))
    monkeypatch.setattr(
        ll,
        "inspect_external_flock_holder_details",
        lambda _p, timeout_sec=2.0: state["info"] if state["busy"] else None,
    )

    client = FakeCoordinatorClient()
    probe = FakeProbe()
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "u41c",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=0.5,
            claim_poll_sec=0.5,
        ),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )

    _, tel1 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel1.external_flock_held is True
    assert tel1.external_flock_holder == "pid=56578 cmd=python3.12"
    assert tel1.external_flock_holder_cwd == "my-project"
    assert tel1.external_flock_holder_ownership == "orphaned fast-worker child"
    assert tel1.external_flock_holder_first_seen_at is not None
    assert tel1.external_flock_holder_age_sec is not None
    first_seen_1 = tel1.external_flock_holder_first_seen_at

    # Backdate internal monotonic clock by 200s to verify age advances without sleeping.
    agent._flock_holder_first_seen_mono = time.monotonic() - 200.0  # noqa: SLF001
    _, tel2 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel2.external_flock_holder_first_seen_at == first_seen_1
    assert tel2.external_flock_holder_age_sec is not None and tel2.external_flock_holder_age_sec >= 199.0

    # PID change resets first_seen / age and updates ownership cleanly.
    state["info"] = ll.ExternalFlockHolderInfo(
        summary="pid=59910 cmd=python3.13",
        pid=59910,
        cmd="python3.13",
        cwd_basename="other-repo",
        ownership="external",
    )
    agent._cached_flock_holder_mono = 0.0  # force cache refresh  # noqa: SLF001
    _, tel3 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel3.external_flock_holder == "pid=59910 cmd=python3.13"
    assert tel3.external_flock_holder_ownership == "external"
    assert tel3.external_flock_holder_cwd == "other-repo"
    assert tel3.external_flock_holder_age_sec is not None and tel3.external_flock_holder_age_sec < 5.0

    # Lock release clears all holder telemetry cleanly.
    state["busy"] = False
    _, tel4 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel4.external_flock_held is False
    assert tel4.external_flock_holder is None
    assert tel4.external_flock_holder_first_seen_at is None
    assert tel4.external_flock_holder_age_sec is None
    assert tel4.external_flock_holder_cwd is None
    assert tel4.external_flock_holder_ownership is None


def test_agent_preemptible_victim_terminates_and_releases_lock_only_after_exit_fs_yard(
    tmp_path: Path,
) -> None:
    """fs-yard & $HOME fix: $HOME cwd redacts username; preempted victim receives cancel/SIGTERM, holds lock until PGID exits, then requeues via release_job."""
    from fast_worker import legacy_lock as ll

    # 1. $HOME redaction prevents OS username leaks in external_flock_holder_cwd.
    assert ll._sanitize_cwd_basename(str(Path.home())) == "$HOME"  # noqa: SLF001
    assert ll._sanitize_cwd_basename(os.path.join(os.sep, "Users", "someuser")) == "$HOME"  # noqa: SLF001
    assert ll._sanitize_cwd_basename("/home/someuser/") == "$HOME"  # noqa: SLF001
    assert ll._sanitize_cwd_basename(os.path.join(os.sep, "Users", "someuser", "Work", "my-repo")) == "my-repo"  # noqa: SLF001

    # 2. Fake executor holding a real LegacyFlockGuard until the child exits:
    #    verify lock stays held during SIGTERM grace and is released STRICTLY after PGID exit
    #    before the agent calls release_job(..., reason="preempted_by:job-urgent").
    lock_file = tmp_path / "gpu_preempt.lock"
    events: list[str] = []
    cancel_seen = threading.Event()
    allow_exit = threading.Event()

    class _LockHoldingHandle:
        def __init__(self, spec: ExecutionSpec) -> None:
            self.job_id = spec.job_id
            self.pgid = 77777
            self.plan = type("Plan", (), {"preexec_affinity": None})()
            self._guard = ll.LegacyFlockGuard(lock_file)
            self._guard.acquire_nonblocking()
            self.is_running = True
            self.cancel_reasons: list[str] = []
            self.last_output_at = time.time()
            self.last_log_line = "step 1"

        def cancel(self, reason: str = "cancelled") -> None:
            self.cancel_reasons.append(reason)
            events.append(f"cancel:{reason}")
            cancel_seen.set()

        def wait(self) -> ExecutionReceipt:
            assert cancel_seen.wait(timeout=3.0)
            # While the child process group is still checkpointing/exiting, the lock MUST still be held!
            assert ll.is_lock_busy(lock_file) is True
            allow_exit.wait(timeout=3.0)
            # Child exits first, THEN guard releases the lock.
            events.append("pgid_exited")
            self.is_running = False
            self._guard.release()
            events.append("lock_released")
            return ExecutionReceipt(
                job_id=self.job_id,
                state="cancelled",
                exit_code=-15,
                failure_reason="preempted_by:job-urgent",
                started_at=time.time() - 1.0,
                finished_at=time.time(),
                duration_s=1.0,
                legacy_lock_path=str(lock_file),
            )

    handle_box: list[_LockHoldingHandle] = []

    class _PreemptExecutor:
        def launch(self, spec: ExecutionSpec) -> _LockHoldingHandle:
            assert spec.env.get("FAST_WORKER_PREEMPTIBLE") == "1"
            assert spec.env.get("FAST_WORKER_PREEMPT_EXIT_CODE") == "75"
            h = _LockHoldingHandle(spec)
            handle_box.append(h)
            return h

    client = FakeCoordinatorClient()
    victim = JobRecord(
        job_id="job-victim",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], preemptible=True, owner="batch-1"),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent = {"done": False}
    client.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=victim)
        if not sent["done"] and not sent.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client.heartbeat_job_handler = lambda _jid, _nid, _ft, _ttl: LeaseHeartbeatResult(
        abort=False,
        cancel_requested=False,
        preempt_requested=True,
        preempted_by="job-urgent",
    )

    orig_release = client.release_job

    def _spy_release(job_id: str, node_id: str, fencing_token: int, *, reason: str = "external_flock_busy") -> JobRecord:
        assert ll.is_lock_busy(lock_file) is False
        events.append(f"release_job:{reason}")
        return orig_release(job_id, node_id, fencing_token, reason=reason)

    client.release_job = _spy_release  # type: ignore[method-assign]

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "yard_agent",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=0.2,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.6,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=_PreemptExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        assert cancel_seen.wait(timeout=3.0)
        # Lock MUST still be held and job MUST NOT be released while process group is still exiting.
        assert ll.is_lock_busy(lock_file) is True
        assert client.releases == []
        assert client.completions == []

        allow_exit.set()
        _wait_until(
            lambda: len(client.releases) == 1,
            timeout=3.0,
            message="preempted victim did not requeue via release_job",
        )
        assert client.completions == []
        assert client.releases[0][0] == "job-victim"
        assert client.releases[0][3] == "preempted_by:job-urgent"
        assert events == [
            "cancel:preempted_by:job-urgent",
            "pgid_exited",
            "lock_released",
            "release_job:preempted_by:job-urgent",
        ]
    finally:
        allow_exit.set()
        agent.shutdown(grace_sec=0.5)


def test_agent_midrun_mtl_compiler_service_preserves_valid_row61_fs_65t4(
    tmp_path: Path,
) -> None:
    """fs-65t4: MTLCompilerService XPC during strict GPU bench does not invalidate valid_row61."""
    from fast_worker.models import compute_valid_row61, evaluate_midrun_contention

    mtl_xpc = ProcessInfo(
        pid=28094,
        ppid=1,
        pgid=28094,
        cpu_pct=88.0,
        rss_mib=160.0,
        phys_footprint_mib=None,
        command=(
            "/System/Library/Frameworks/Metal.framework/Versions/A/XPCServices/"
            "MTLCompilerService.xpc/Contents/MacOS/MTLCompilerService"
        ),
    )

    client = FakeCoordinatorClient()
    mock_exec = MockExecutor()
    probe = FakeProbe()
    probe.update_sample(agx_device_util_pct=0.0)
    probe.set_processes([])

    bench_job = JobRecord(
        job_id="bench-mtl-xpc",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench_abba.py"], quiesce="strict", est_sec=60.0),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent = {"done": False}
    client.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=bench_job)
        if not sent["done"] and not sent.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "mtl-xpc",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.02,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.2,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: "bench-mtl-xpc" in mock_exec.handles,
            timeout=3.0,
            message="strict GPU bench did not launch",
        )
        # Simulate Metal XPC shader compiler spiking to 88% CPU alongside managed GPU AGX util.
        probe.update_sample(agx_device_util_pct=94.0)
        probe.set_processes([mtl_xpc])
        _wait_for_two_burden_ticks(agent, "bench-mtl-xpc")
        probe.set_processes([])
        probe.update_sample(agx_device_util_pct=0.0)
        mock_exec.handles["bench-mtl-xpc"].finish()

        _wait_until(
            lambda: len(client.completions) == 1,
            timeout=3.0,
            message="strict GPU bench did not complete",
        )
        rec = client.completions[0]["receipt"]
        assert rec is not None
        assert rec["valid_row61"] is True
        assert compute_valid_row61(rec) is True
        assert evaluate_midrun_contention(rec) == (False, None)
        extra = rec.get("extra") or {}
        assert int(extra.get("during_total_ticks", 0)) >= 2
        assert int(extra.get("during_contended_ticks", 0)) == 0
        during_samples = [
            s for s in (extra.get("contender_samples") or []) if s.get("phase") == "during"
        ]
        assert during_samples == []
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)


def test_agent_aborts_reserving_strict_immediately_on_cancel_or_relax_fs_jkc4(
    tmp_path: Path,
) -> None:
    """fs-jkc4: cancelling or tuning a reserved strict job exits reserving_strict immediately."""
    from fast_worker.store import StateStore

    store = StateStore(tmp_path / "fs_jkc4.db")

    class _StoreClient(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            last_output_at: float | None = None,
            last_log_line: str | None = None,
            phase: str | None = None,
            contended_midrun: bool | None = None,
        ) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult.from_dict(
                store.renew_lease(
                    job_id,
                    node_id,
                    fencing_token,
                    lease_ttl_sec=lease_ttl_sec,
                    last_output_at=last_output_at,
                    last_log_line=last_log_line,
                    phase=phase,
                    contended_midrun=contended_midrun,
                )
            )

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    client = _StoreClient()
    mock_exec = MockExecutor()
    probe = FakeProbe()
    probe.update_sample(agx_device_util_pct=0.0, free_uma_gb=32.0)
    probe.set_processes([])

    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-jkc4",
            state_dir=tmp_path / "agent",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
            strict_drain_timeout_sec=30.0,
            strict_quiesce_wait_sec=30.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "m4-jkc4" for n in store.list_nodes()),
            timeout=3.0,
            message="agent did not register node",
        )

        # Subtest A: Cancel a reserved strict job mid-drain while a non-pausable mem_heavy job runs.
        store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], mem_gb=4.0, cpu_cores=1),
            job_id="job-mem-active",
        )
        _wait_until(
            lambda: "job-mem-active" in mock_exec.handles,
            timeout=3.0,
            message="mem_heavy job did not launch",
        )

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict.py"], quiesce="strict", priority=-5),
            job_id="job-strict-cancel",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "quick.py"], priority=0),
            job_id="job-cpu-waiter",
        )

        # Wait until agent has entered reserving_strict for job-strict-cancel.
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id == "job-strict-cancel"
                and store.get_node("m4-jkc4").reserved_strict_job_id == "job-strict-cancel"
                and store.get_node("m4-jkc4").telemetry.burden_state == BurdenState.RESERVING_STRICT
            ),
            timeout=3.0,
            message="agent did not enter reserving_strict for job-strict-cancel",
        )
        assert "job-cpu-waiter" not in mock_exec.handles

        # Cancel job-strict-cancel while job-mem-active is STILL running!
        store.cancel_job("job-strict-cancel")

        # Agent must immediately exit reserving_strict and admit job-cpu-waiter (well under 30s drain timeout).
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id is None
                and store.get_node("m4-jkc4").telemetry.burden_state != BurdenState.RESERVING_STRICT
                and "job-cpu-waiter" in mock_exec.handles
            ),
            timeout=2.5,
            message="agent stayed stuck in reserving_strict after strict job was cancelled",
        )

        # Finish Subtest A active jobs before Subtest B.
        mock_exec.handles["job-mem-active"].finish()
        mock_exec.handles["job-cpu-waiter"].finish()
        _wait_until(
            lambda: (
                store.get_job("job-mem-active").state == JobState.SUCCEEDED
                and store.get_job("job-cpu-waiter").state == JobState.SUCCEEDED
            ),
            timeout=3.0,
            message="Subtest A jobs did not complete",
        )

        # Subtest B: Relax a reserved strict job (--quiesce soft) mid-quiescence wait.
        # Hold external AGX busy so _wait_for_strict_quiescence cannot admit strict.
        probe.update_sample(agx_device_util_pct=55.0)
        # Keep a short pausable CPU job running briefly so the strict job triggers reserving_strict
        # while AGX is momentarily quiet, then raise AGX during quiescence wait.
        probe.update_sample(agx_device_util_pct=0.0)
        store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build2"], mem_gb=4.0, cpu_cores=1),
            job_id="job-mem-brief",
        )
        _wait_until(
            lambda: "job-mem-brief" in mock_exec.handles,
            timeout=3.0,
            message="brief mem job did not launch",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict2.py"], quiesce="strict", priority=-5),
            job_id="job-strict-relax",
        )
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id == "job-strict-relax"
                and store.get_node("m4-jkc4").reserved_strict_job_id == "job-strict-relax"
            ),
            timeout=3.0,
            message="agent did not reserve job-strict-relax",
        )
        # Raise external AGX to 55% and finish job-mem-brief so agent enters _wait_for_strict_quiescence.
        probe.update_sample(agx_device_util_pct=55.0)
        mock_exec.handles["job-mem-brief"].finish()
        _wait_until(
            lambda: store.get_job("job-mem-brief").state == JobState.SUCCEEDED,
            timeout=3.0,
            message="brief mem job did not finish",
        )
        time.sleep(0.15)
        assert agent._reserving_strict_job_id == "job-strict-relax"

        # Tune job-strict-relax to --quiesce soft mid-quiescence wait -> must abort wait & run immediately!
        store.tune_job("job-strict-relax", {"quiesce": "soft"})
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id is None
                and "job-strict-relax" in mock_exec.handles
            ),
            timeout=2.5,
            message="relaxed job-strict-relax did not abort quiescence wait and launch immediately",
        )
        mock_exec.handles["job-strict-relax"].finish()
        _wait_until(
            lambda: store.get_job("job-strict-relax").state == JobState.SUCCEEDED,
            timeout=3.0,
            message="relaxed job-strict-relax did not finish",
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)
        store.close()


def test_agent_ships_fail_loud_logs_on_sync_launch_and_artifact_errors_fs_sm9y(
    tmp_path: Path,
) -> None:
    """Verify WorkerAgent ships '[fast-worker]' diagnostics into job logs on sync/launch/artifact errors (fs-sm9y)."""
    from fast_worker.placement import HostPlacementCaps, NoopPlacement

    client = FakeCoordinatorClient()
    queue_jobs: list[JobRecord] = []

    def _claim(node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None) -> ClaimResult:
        with client.lock:
            if queue_jobs:
                rec = queue_jobs.pop(0)
                rec.state = JobState.RUNNING
                rec.node_id = node_id
                rec.fencing_token += 1
                client.jobs[rec.job_id] = rec
                return ClaimResult(job=rec)
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim
    probe = FakeProbe()
    probe.update_sample(free_uma_gb=30.0, agx_device_util_pct=0.0)
    probe.set_processes([])

    class _SelectiveSyncer:
        def __init__(self) -> None:
            self.fail_materialize = False
            self.fail_artifacts = False

        def materialize_for_job(self, job: JobRecord, c: Any, work_root: Path) -> Path:
            if self.fail_materialize:
                raise RuntimeError("corrupt bundle payload")
            wd = work_root / f"{job.job_id}_wd"
            wd.mkdir(parents=True, exist_ok=True)
            return wd

        def collect_artifacts(
            self, job: JobRecord, workdir: Path, c: Any, *, node_id: str, fencing_token: int
        ) -> list[str]:
            if self.fail_artifacts:
                raise RuntimeError("artifact upload rejected")
            return []

        def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
            return None

    syncer = _SelectiveSyncer()
    noop_caps = HostPlacementCaps(
        system="Linux",
        cpu_cores=4,
        perf_cores=4,
        eff_cores=0,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
        mem_gb=32.0,
    )
    real_exec = JobExecutor(placement_backend=NoopPlacement(noop_caps))
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-sm9y",
            state_dir=tmp_path / "agent",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            burden_interval_sec=0.05,
            lease_ttl_sec=5.0,
        ),
        probe=probe,
        executor=real_exec,
        syncer=syncer,
    )
    agent.start()
    try:
        # 1. Missing binary -> launch_error shipped into fast-worker logs.
        missing_bin = str(tmp_path / "definitely_does_not_exist_bin")
        with client.lock:
            queue_jobs.append(
                JobRecord(
                    job_id="job-sm9y-launch-err",
                    spec=JobSpec.from_profile(Profile.CPU, [missing_bin, "--version"]),
                    state=JobState.QUEUED,
                )
            )
        _wait_until(
            lambda: any(c["job_id"] == "job-sm9y-launch-err" for c in client.completions),
            timeout=5.0,
            message="missing-binary job did not fail",
        )
        c_launch = next(c for c in client.completions if c["job_id"] == "job-sm9y-launch-err")
        assert c_launch["state"] == "failed"
        assert c_launch["exit_code"] is None
        assert str(c_launch["failure_reason"]).startswith("launch_error:")
        launch_logs = client.read_job_logs("job-sm9y-launch-err").data
        assert "[fast-worker]" in launch_logs
        assert "launch_error:" in launch_logs

        # 2. Bad bundle / sync failure -> sync_error shipped into fast-worker logs.
        syncer.fail_materialize = True
        with client.lock:
            queue_jobs.append(
                JobRecord(
                    job_id="job-sm9y-sync-err",
                    spec=JobSpec.from_profile(Profile.CPU, [sys.executable, "-c", "print('x')"]),
                    state=JobState.QUEUED,
                )
            )
        _wait_until(
            lambda: any(c["job_id"] == "job-sm9y-sync-err" for c in client.completions),
            timeout=5.0,
            message="sync-error job did not fail",
        )
        c_sync = next(c for c in client.completions if c["job_id"] == "job-sm9y-sync-err")
        assert c_sync["state"] == "failed"
        assert c_sync["exit_code"] is None
        assert str(c_sync["failure_reason"]).startswith("sync_error:")
        sync_logs = client.read_job_logs("job-sm9y-sync-err").data
        assert "[fast-worker]" in sync_logs
        assert "sync_error:RuntimeError:corrupt bundle payload" in sync_logs

        # 3. Artifact collection failure -> artifact_error shipped into fast-worker logs.
        syncer.fail_materialize = False
        syncer.fail_artifacts = True
        with client.lock:
            queue_jobs.append(
                JobRecord(
                    job_id="job-sm9y-art-err",
                    spec=JobSpec.from_profile(
                        Profile.CPU,
                        [sys.executable, "-c", "print('child-ok')"],
                        artifacts=["out.txt"],
                    ),
                    state=JobState.QUEUED,
                )
            )
        _wait_until(
            lambda: any(c["job_id"] == "job-sm9y-art-err" for c in client.completions),
            timeout=5.0,
            message="artifact-error job did not fail",
        )
        c_art = next(c for c in client.completions if c["job_id"] == "job-sm9y-art-err")
        assert c_art["state"] == "failed"
        assert str(c_art["failure_reason"]).startswith("artifact_error:")
        art_logs = client.read_job_logs("job-sm9y-art-err").data
        assert "child-ok" in art_logs
        assert "[fast-worker]" in art_logs
        assert "artifact_error:RuntimeError:artifact upload rejected" in art_logs
    finally:
        agent.shutdown(grace_sec=0.5)


def test_agent_auto_discovers_and_evicts_registered_loopback_server_fs_dfwu(
    tmp_path: Path,
) -> None:
    """Verify WorkerAgent auto-discovers and evicts loopback servers without manual --evict-server (fs-dfwu)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    from fast_worker.eviction import SERVER_REGISTRY_SCHEMA

    lc_state = {"state": "READY", "evict_calls": 0}

    class _MockLifecycleHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/lifecycle":
                self._send(200, {"lifecycle": {"state": lc_state["state"], "active_requests": 0}})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path == "/v1/lifecycle/evict":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    _ = self.rfile.read(length)
                lc_state["evict_calls"] += 1
                was_ready = lc_state["state"] == "READY"
                lc_state["state"] = "UNLOADED"
                self._send(
                    200,
                    {"evicted": was_ready, "lifecycle": {"state": "UNLOADED", "active_requests": 0}},
                )
                return
            self._send(404, {"error": "not found"})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockLifecycleHandler)
    srv_port = int(httpd.server_address[1])
    srv_url = f"http://127.0.0.1:{srv_port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    state_dir = tmp_path / "agent_state"
    servers_dir = state_dir / "servers"
    servers_dir.mkdir(parents=True)
    (servers_dir / f"{os.getpid()}_{srv_port}.json").write_text(
        json.dumps(
            {
                "schema": SERVER_REGISTRY_SCHEMA,
                "url": srv_url,
                "pid": os.getpid(),
                "port": srv_port,
                "lifecycle_evict": True,
            }
        ),
        encoding="utf-8",
    )

    client = FakeCoordinatorClient()
    queue_jobs: list[JobRecord] = [
        JobRecord(
            job_id="job-dfwu-strict",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict"),
            state=JobState.QUEUED,
        )
    ]

    def _claim(node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None) -> ClaimResult:
        with client.lock:
            if queue_jobs:
                rec = queue_jobs.pop(0)
                rec.state = JobState.RUNNING
                rec.node_id = node_id
                rec.fencing_token += 1
                client.jobs[rec.job_id] = rec
                return ClaimResult(job=rec)
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim
    probe = FakeProbe()
    probe.update_sample(free_uma_gb=32.0, agx_device_util_pct=0.0)
    probe.set_processes([])
    mock_exec = MockExecutor()

    # Deliberately configure ZERO static evict_server_urls; eviction MUST come from auto-discovery!
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-dfwu",
            state_dir=state_dir,
            legacy_gpu_lock_path=None,
            evict_server_urls=(),
            claim_poll_sec=0.02,
            burden_interval_sec=0.05,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02),
    )
    agent.start()
    try:
        _wait_until(
            lambda: "job-dfwu-strict" in mock_exec.handles,
            timeout=5.0,
            message="strict bench job did not launch after auto-discovered eviction",
        )
        assert lc_state["state"] == "UNLOADED"
        assert lc_state["evict_calls"] >= 1
        mock_exec.handles["job-dfwu-strict"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "job-dfwu-strict" for c in client.completions),
            timeout=5.0,
            message="strict bench job did not complete",
        )
        comp = next(c for c in client.completions if c["job_id"] == "job-dfwu-strict")
        assert comp["state"] == "succeeded"
        assert srv_url in (comp["receipt"].get("evicted_servers") or [])
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=2.0)


def test_agent_live_status_scheduler_pause_and_timeout_receipt_fs_d9i1(tmp_path: Path) -> None:
    """End-to-end fake-clock test: live status identifies scheduler pause and timeout receipt splits exec vs paused time (fs-d9i1)."""
    from fast_worker.cli import (
        _format_pause_timeout_detail,
        _format_receipt_text,
        _format_status_text,
    )
    from fast_worker.executor import JobExecutor
    from fast_worker.models import JobReceipt, NodeCapabilities
    from fast_worker.protocol import ClusterStatus, JobHeartbeatPayload, LeaseHeartbeatResult
    from fast_worker.scheduler import estimate_queue_etas
    from fast_worker.store import StateStore

    class _FakeClock:
        def __init__(self, mono: float = 2000.0, wall: float = 1700010000.0) -> None:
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
    store = StateStore(tmp_path / "state.db")
    try:
        node_id = "m4-d9i1"
        store.register_node(
            node_id,
            NodeCapabilities(os="darwin", arch="arm64", chip_family="M4 Pro", mem_gb=48.0, cpu_cores=14),
            now=clock.time(),
        )
        job_rec = store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                cmd=[sys.executable, "-c", "import sys, time; print('started', flush=True); time.sleep(60)"],
                cwd=str(tmp_path),
                pausable=True,
                timeout_sec=600.0,
                est_sec=120.0,
                label="gateway-cpu-paused-timeout",
            ),
            now=clock.time(),
        )

        class _StoreBridgeClient:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.claimed_once = False

            def register_node(
                self,
                nid: str,
                caps: Any,
                *,
                config: Any = None,
                telemetry: Any = None,
            ) -> Any:
                return store.register_node(nid, caps, config=config, telemetry=telemetry, now=clock.time())

            def heartbeat_node(self, nid: str, telemetry: Any, **kw: Any) -> Any:
                return store.heartbeat_node(nid, telemetry, now=clock.time())

            def claim_job(
                self,
                nid: str,
                lease_ttl_sec: float = 30.0,
                telemetry: Any = None,
            ) -> ClaimResult:
                with self.lock:
                    if self.claimed_once:
                        return ClaimResult(job=None, retry_after_sec=0.05)
                    res = store.claim_next_job(
                        nid,
                        now=clock.time(),
                        lease_ttl_sec=lease_ttl_sec,
                        telemetry=telemetry,
                    )
                    if res.job is not None:
                        self.claimed_once = True
                    return res

            def heartbeat_job(
                self,
                job_id: str,
                nid: str,
                fencing_token: int,
                *,
                lease_ttl_sec: float = 30.0,
                last_output_at: float | None = None,
                last_log_line: str | None = None,
                phase: str | None = None,
                contended_midrun: bool | None = None,
                paused_since: float | None = None,
                paused_sec: float | None = None,
                paused_count: int | None = None,
            ) -> LeaseHeartbeatResult:
                # Exercise wire payload round-trip as well.
                wire = JobHeartbeatPayload.from_dict(
                    JobHeartbeatPayload(
                        node_id=nid,
                        fencing_token=fencing_token,
                        lease_ttl_sec=lease_ttl_sec,
                        last_output_at=last_output_at,
                        last_log_line=last_log_line,
                        phase=phase,
                        contended_midrun=contended_midrun,
                        paused_since=paused_since,
                        paused_sec=paused_sec,
                        paused_count=paused_count,
                    ).to_dict()
                )
                res = store.renew_lease(
                    job_id,
                    wire.node_id,
                    wire.fencing_token,
                    now=clock.time(),
                    lease_ttl_sec=wire.lease_ttl_sec,
                    last_output_at=wire.last_output_at,
                    last_log_line=wire.last_log_line,
                    phase=wire.phase,
                    contended_midrun=wire.contended_midrun,
                    paused_since=wire.paused_since,
                    paused_sec=wire.paused_sec,
                    paused_count=wire.paused_count,
                )
                return LeaseHeartbeatResult(
                    abort=bool(res["abort"]),
                    cancel_requested=bool(res["cancel_requested"]),
                    preempt_requested=bool(res.get("preempt_requested", False)),
                    preempted_by=res.get("preempted_by"),
                    lease_expires_at=res["lease_expires_at"],
                )

            def append_job_logs(self, job_id: str, nid: str, fencing_token: int, data: str, **kw: Any) -> dict[str, Any]:
                return {"bytes_written": len(data)}

            def complete_job(
                self,
                job_id: str,
                nid: str,
                fencing_token: int,
                *,
                state: JobState | str,
                exit_code: int | None = None,
                failure_reason: str | None = None,
                receipt: dict[str, Any] | None = None,
                artifact_ids: list[str] | None = None,
            ) -> JobRecord:
                return store.complete_job(
                    job_id,
                    nid,
                    fencing_token,
                    state=state,
                    exit_code=exit_code,
                    failure_reason=failure_reason,
                    receipt=receipt,
                    now=clock.time(),
                    artifact_ids=artifact_ids,
                )

            def get_job(self, job_id: str) -> JobRecord:
                return store.get_job(job_id)

        client = _StoreBridgeClient()
        probe = FakeProbe()
        probe.update_sample(free_uma_gb=32.0, agx_device_util_pct=0.0)
        probe.set_processes([])
        real_exec = JobExecutor(monotonic_fn=clock.monotonic, time_fn=clock.time)
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id=node_id,
                state_dir=tmp_path / "agent-state",
                legacy_gpu_lock_path=None,
                claim_poll_sec=0.02,
                burden_interval_sec=0.1,
                lease_ttl_sec=3600.0,
            ),
            probe=probe,
            executor=real_exec,
        )
        agent.start()
        paused_handles: list[Any] = []
        try:
            _wait_until(
                lambda: (
                    job_rec.job_id in agent._active_jobs
                    and agent._active_jobs[job_rec.job_id].handle is not None
                    and agent._active_jobs[job_rec.job_id].phase == "running"
                ),
                timeout=5.0,
                message="pausable CPU job did not reach running phase",
            )

            # 1. Run 50s -> scheduler pause #1 (120s).
            clock.advance(50.0)
            remaining = agent._pause_eligible_cpu_jobs(paused_handles)
            assert remaining == []
            assert len(paused_handles) == 1

            # Immediately reflected in live store & CLI status as scheduler-paused (not running+idle).
            live_p1 = store.get_job(job_rec.job_id)
            assert live_p1.state == JobState.RUNNING
            assert live_p1.phase == "paused"
            assert live_p1.paused_count == 1
            assert live_p1.paused_since == pytest.approx(clock.time(), abs=0.1)

            clock.advance(120.0)
            nodes = store.list_nodes()
            queues = store.list_queues()
            queues_map = {q.name: q for q in queues}
            etas_p1 = estimate_queue_etas([live_p1], queues_map, nodes, clock.time())
            status_p1 = _format_status_text(
                ClusterStatus(
                    nodes=nodes,
                    queues=queues,
                    jobs=[live_p1],
                    etas=etas_p1,
                    server_time=clock.time(),
                )
            )
            assert "paused" in status_p1
            assert "scheduler-paused (2m)" in status_p1
            assert "idle=" not in status_p1

            # 2. Resume -> live status returns to running and records prior paused time without false overrun.
            agent._resume_handles(paused_handles)
            live_resumed = store.get_job(job_rec.job_id)
            assert live_resumed.phase == "running"
            assert live_resumed.paused_since is None
            assert live_resumed.paused_sec == pytest.approx(120.0, abs=0.1)
            assert live_resumed.paused_count == 1
            etas_resumed = estimate_queue_etas([live_resumed], queues_map, nodes, clock.time())
            assert etas_resumed[job_rec.job_id]["overrun_sec"] == 0.0
            status_resumed = _format_status_text(
                ClusterStatus(
                    nodes=nodes,
                    queues=queues,
                    jobs=[live_resumed],
                    etas=etas_resumed,
                    server_time=clock.time(),
                )
            )
            assert "paused=2m" in status_resumed
            assert "overrun" not in status_resumed

            # 3. Run 30s -> scheduler pause #2 -> advance 400s to hit 600s wall deadline while paused.
            clock.advance(30.0)
            agent._pause_eligible_cpu_jobs(paused_handles)
            live_p2 = store.get_job(job_rec.job_id)
            assert live_p2.phase == "paused"
            assert live_p2.paused_count == 2
            status_p2 = _format_status_text(
                ClusterStatus(
                    nodes=nodes,
                    queues=queues,
                    jobs=[live_p2],
                    etas=estimate_queue_etas([live_p2], queues_map, nodes, clock.time() + 40.0),
                    server_time=clock.time() + 40.0,
                )
            )
            assert "scheduler-paused (40s)" in status_p2
            assert "pauses=2" in status_p2

            clock.advance(400.0)
            _wait_until(
                lambda: store.get_job(job_rec.job_id).state == JobState.TIMED_OUT,
                timeout=5.0,
                message="job did not finalize as timed_out during second pause",
            )

            final = store.get_job(job_rec.job_id)
            assert final.state == JobState.TIMED_OUT
            assert final.failure_reason == "timed_out"
            assert final.phase is None
            assert final.paused_since is None
            assert final.receipt is not None

            rec = JobReceipt.from_dict(final.receipt)
            assert rec.duration_sec == pytest.approx(600.0, abs=0.1)
            assert rec.paused_sec == pytest.approx(520.0, abs=0.1)
            assert rec.exec_duration_sec == pytest.approx(80.0, abs=0.1)
            assert rec.paused_count == 2
            assert rec.timed_out_while_paused is True
            assert rec.extra["paused_sec"] == pytest.approx(520.0, abs=0.1)
            assert rec.extra["exec_duration_sec"] == pytest.approx(80.0, abs=0.1)
            assert rec.extra["timed_out_while_paused"] is True

            receipt_txt = _format_receipt_text(final.receipt)
            assert "exec_duration_sec: 80.0" in receipt_txt
            assert "paused_sec: 520.0" in receipt_txt
            assert "paused_count: 2" in receipt_txt
            assert "timed_out_while_paused: True" in receipt_txt

            detail = _format_pause_timeout_detail(final)
            assert detail is not None
            assert "exec=80.0s" in detail
            assert "scheduler_paused=520.0s" in detail
            assert "2 pauses" in detail
            assert "timed out while paused" in detail
        finally:
            agent.shutdown(grace_sec=1.0)
    finally:
        store.close()














