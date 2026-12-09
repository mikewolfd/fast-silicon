"""CPU unit tests for fast-worker CLI (cli.py) and bounded bundle sync (sync.py).

Pure Python 3.12+ standard library + pytest only (zero MLX, numpy, or fast_shared).
Runs independently in worktree fw-2c using a mock CoordinatorClient implementing the
frozen fast_worker.protocol.CoordinatorClient contract.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any

import pytest

from fast_worker import cli, sync
from fast_worker.models import (
    PROFILE_PRESETS,
    BurdenState,
    CoreTier,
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
from fast_worker.protocol import (
    MAX_BUNDLE_BYTES,
    ClusterStatus,
    CoordinatorClient,
    LogChunk,
    NotFoundError,
)
from fast_worker.sync import (
    DEFAULT_BUNDLE_EXCLUDES,
    MAX_ARTIFACT_BYTES,
    MAX_BUNDLE_MEMBERS,
    MAX_UNCOMPRESSED_BYTES,
    BundleSecurityError,
    BundleTooLargeError,
    HttpBundleSyncer,
    LocalCwdSyncer,
    WorkspaceSyncer,
    pack_bundle,
    syncer_for_mode,
    unpack_bundle,
)

# ---------------------------------------------------------------------------
# Mock CoordinatorClient Implementing Frozen Protocol
# ---------------------------------------------------------------------------


class FakeCoordinatorClient:
    """In-memory mock implementing all CoordinatorClient methods needed by CLI & sync."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.jobs: dict[str, JobRecord] = {}
        self.nodes: dict[str, NodeRecord] = {}
        self.queues: dict[str, QueueConfig] = {
            "gpu": QueueConfig(name="gpu", max_concurrent=1),
            "cpu": QueueConfig(name="cpu", max_concurrent=4),
            "ane": QueueConfig(name="ane", max_concurrent=1),
        }
        self.bundles: dict[str, bytes] = {}
        self.artifacts: dict[tuple[str, str], bytes] = {}
        self.log_chunks: dict[str, list[LogChunk]] = {}
        self.rankings: list[dict[str, Any]] = []
        self.next_job_seq: int = 1
        self.submit_final_state: JobState = JobState.SUCCEEDED
        self.submit_exit_code: int | None = 0
        self.submit_artifact_ids: list[str] = []
        self.on_read_job_logs: Any | None = None

    def health(self) -> dict[str, Any]:
        self.calls.append(("health", {}))
        return {"ok": True, "service": "fast-worker", "api_version": "v1", "authenticated": True}

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        self.calls.append(
            (
                "status",
                {
                    "include_why": include_why,
                    "include_terminal": include_terminal,
                    "queue": queue,
                    "limit": limit,
                },
            )
        )
        jobs = list(self.jobs.values())
        if queue is not None:
            jobs = [j for j in jobs if j.queue == queue]
        return ClusterStatus(
            nodes=list(self.nodes.values()),
            queues=list(self.queues.values()),
            jobs=jobs[:limit],
            rankings=list(self.rankings) if include_why else [],
            server_time=1765290000.0,
        )

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        rec = NodeRecord(
            node_id=node_id,
            caps=caps,
            config=config or NodeConfig(),
            telemetry=telemetry or NodeTelemetry(),
        )
        self.nodes[node_id] = rec
        return rec

    def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        rec = self.nodes[node_id]
        rec.telemetry = telemetry
        return rec

    def list_nodes(self) -> list[NodeRecord]:
        self.calls.append(("list_nodes", {}))
        return list(self.nodes.values())

    def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
        self.calls.append(("update_node", {"node_id": node_id, "updates": dict(updates)}))
        if node_id not in self.nodes:
            self.nodes[node_id] = NodeRecord(node_id=node_id, caps=NodeCapabilities())
        rec = self.nodes[node_id]
        cfg_dict = rec.config.to_dict()
        for k, v in updates.items():
            if k == "status":
                rec.status = str(v)
            else:
                cfg_dict[k] = v
        rec.config = NodeConfig.from_dict(cfg_dict)
        return rec

    def list_queues(self) -> list[QueueConfig]:
        self.calls.append(("list_queues", {}))
        return list(self.queues.values())

    def upsert_queue(self, config: QueueConfig) -> QueueConfig:
        self.calls.append(("upsert_queue", {"config": config.to_dict()}))
        self.queues[config.name] = config
        return config

    def update_queue(self, name: str, updates: dict[str, Any]) -> QueueConfig:
        self.calls.append(("update_queue", {"name": name, "updates": dict(updates)}))
        cur = self.queues.get(name, QueueConfig(name=name)).to_dict()
        cur.update(updates)
        cfg = QueueConfig.from_dict(cur)
        self.queues[name] = cfg
        return cfg

    def submit_job(self, spec: JobSpec) -> JobRecord:
        self.calls.append(("submit_job", {"spec": spec}))
        jid = f"job-{self.next_job_seq:04d}"
        self.next_job_seq += 1
        rec = JobRecord(
            job_id=jid,
            spec=spec,
            state=self.submit_final_state,
            exit_code=self.submit_exit_code,
            artifact_ids=list(self.submit_artifact_ids),
        )
        self.jobs[jid] = rec
        return rec

    def list_jobs(
        self,
        *,
        state: str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        group: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        del state, queue, node_id, group, include_terminal
        return list(self.jobs.values())[:limit]

    def get_job(self, job_id: str) -> JobRecord:
        self.calls.append(("get_job", {"job_id": job_id}))
        if job_id not in self.jobs:
            raise NotFoundError(f"job {job_id!r} not found")
        return self.jobs[job_id]

    def tune_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord:
        self.calls.append(("tune_job", {"job_id": job_id, "updates": dict(updates)}))
        if job_id not in self.jobs:
            self.jobs[job_id] = JobRecord(job_id=job_id, spec=JobSpec(cmd=["true"]))
        rec = self.jobs[job_id]
        d = rec.spec.to_dict()
        d.update(updates)
        rec.spec = JobSpec.from_dict(d)
        return rec

    def cancel_job(self, job_id: str, *, reason: str | None = None) -> JobRecord:
        self.calls.append(("cancel_job", {"job_id": job_id, "reason": reason}))
        if job_id not in self.jobs:
            self.jobs[job_id] = JobRecord(job_id=job_id, spec=JobSpec(cmd=["true"]))
        rec = self.jobs[job_id]
        rec.cancel_requested = True
        rec.state = JobState.CANCELLED
        rec.failure_reason = reason or "cancelled"
        return rec

    def claim_job(self, node_id: str, *, lease_ttl_sec: float = 30.0, telemetry: Any = None) -> Any:
        raise NotImplementedError

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = 30.0,
    ) -> Any:
        raise NotImplementedError

    def release_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        reason: str = "external_flock_busy",
    ) -> JobRecord:
        raise NotImplementedError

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
        raise NotImplementedError

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        data: bytes | str,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = 65536,
        wait_ms: int = 0,
    ) -> LogChunk:
        self.calls.append(
            (
                "read_job_logs",
                {"job_id": job_id, "offset": offset, "limit": limit, "wait_ms": wait_ms},
            )
        )
        if self.on_read_job_logs is not None:
            return self.on_read_job_logs(job_id, offset=offset, limit=limit, wait_ms=wait_ms)
        queue = self.log_chunks.get(job_id)
        if queue:
            return queue.pop(0)
        return LogChunk(offset=offset, next_offset=offset, data="", eof=True)

    def upload_bundle(self, data: bytes, *, sha256: str | None = None) -> dict[str, Any]:
        digest = hashlib.sha256(data).hexdigest()
        if sha256 is not None:
            assert sha256 == digest
        self.calls.append(("upload_bundle", {"sha256": digest, "size_bytes": len(data)}))
        self.bundles[digest] = data
        return {"bundle_id": digest, "sha256": digest, "size_bytes": len(data)}

    def download_bundle(self, bundle_id: str) -> bytes:
        self.calls.append(("download_bundle", {"bundle_id": bundle_id}))
        if bundle_id not in self.bundles:
            raise NotFoundError(f"bundle {bundle_id!r} not found")
        return self.bundles[bundle_id]

    def upload_artifact(
        self,
        job_id: str,
        name: str,
        data: bytes,
        *,
        node_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "upload_artifact",
                {
                    "job_id": job_id,
                    "name": name,
                    "size_bytes": len(data),
                    "node_id": node_id,
                    "fencing_token": fencing_token,
                },
            )
        )
        self.artifacts[(job_id, name)] = data
        return {
            "job_id": job_id,
            "name": name,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def download_artifact(self, job_id: str, name: str) -> bytes:
        self.calls.append(("download_artifact", {"job_id": job_id, "name": name}))
        key = (job_id, name)
        if key not in self.artifacts:
            raise NotFoundError(f"artifact {name!r} not found for job {job_id!r}")
        return self.artifacts[key]


def _make_raw_tar_gz(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    """Build a raw tar.gz archive bypassing pack_bundle safety guards for security tests."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for ti, payload in members:
                if payload is not None:
                    tf.addfile(ti, io.BytesIO(payload))
                else:
                    tf.addfile(ti)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Forbidden --token Argv Security Check
# ---------------------------------------------------------------------------


def test_forbidden_token_argv_rejected_before_double_dash(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("connect must never be called when --token is rejected")

    monkeypatch.setattr(cli, "_connect_client", _boom)

    for bad_argv in (
        ["--token", "secret123", "status"],
        ["--token=secret123", "status"],
        ["serve", "--token", "secret123"],
        ["serve", "--token=secret123"],
        ["run", "--token", "secret123", "--", "echo", "hi"],
        ["submit", "--profile", "cpu", "--token=abc", "--", "echo", "hi"],
    ):
        rc = cli.main(bad_argv)
        captured = capsys.readouterr()
        assert rc == 2, f"expected exit 2 for {bad_argv}"
        assert "--token-file" in captured.err
        assert "FAST_WORKER_TOKEN" in captured.err
        assert not called


def test_token_arg_allowed_after_double_dash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--profile", "cpu", "--", "python", "app.py", "--token", "ok"])
    assert rc == 0
    submit_calls = [payload for name, payload in fake.calls if name == "submit_job"]
    assert len(submit_calls) == 1
    assert submit_calls[0]["spec"].cmd == ["python", "app.py", "--token", "ok"]

    rc2 = cli.main(["submit", "--", "my_script.py", "--token=ok", "--help"])
    assert rc2 == 0
    submit_calls = [payload for name, payload in fake.calls if name == "submit_job"]
    assert submit_calls[1]["spec"].cmd == ["my_script.py", "--token=ok", "--help"]


# ---------------------------------------------------------------------------
# 2. `run` Exit Code Propagation, Log Streaming, and Artifact Download
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("final_state", "remote_exit_code", "expected_rc"),
    [
        (JobState.SUCCEEDED, 0, 0),
        (JobState.FAILED, 42, 42),
        (JobState.FAILED, None, 1),
        (JobState.FAILED, 0, 1),
        (JobState.TIMED_OUT, None, 124),
        (JobState.CANCELLED, None, 130),
        (JobState.MEM_LIMIT_EXCEEDED, 137, 137),
        (JobState.MEM_LIMIT_EXCEEDED, None, 137),
        (JobState.LEASE_LOST, None, 75),
        (JobState.DEP_FAILED, None, 1),
    ],
)
def test_run_exit_code_mapping(
    final_state: JobState,
    remote_exit_code: int | None,
    expected_rc: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.submit_final_state = final_state
    fake.submit_exit_code = remote_exit_code
    fake.log_chunks["job-0001"] = [
        LogChunk(offset=0, next_offset=6, data="hello ", eof=False),
        LogChunk(offset=6, next_offset=12, data="world\n", eof=True),
    ]
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--profile", "cpu", "--", "echo", "hello world"])
    out = capsys.readouterr().out
    assert rc == expected_rc
    assert out == "hello world\n"


def test_run_downloads_artifacts_and_emits_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.SUCCEEDED
    fake.submit_exit_code = 0
    fake.submit_artifact_ids = ["artifacts.tar.gz"]

    # Pre-seed an artifact tarball for job-0001.
    art_src = tmp_path / "art_src"
    art_src.mkdir()
    (art_src / "metrics.json").write_text('{"tok_s": 123.4}\n', encoding="utf-8")
    art_tar, _ = pack_bundle(art_src)
    fake.artifacts[("job-0001", "artifacts.tar.gz")] = art_tar

    out_dir = tmp_path / "downloaded"
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(
        [
            "--json",
            "run",
            "--profile",
            "cpu",
            "--artifact",
            "metrics.json",
            "--artifact-out",
            str(out_dir),
            "--",
            "python",
            "eval.py",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 0
    assert payload["job"]["job_id"] == "job-0001"
    assert (out_dir / "metrics.json").read_text(encoding="utf-8") == '{"tok_s": 123.4}\n'


# ---------------------------------------------------------------------------
# 3. `run` Signal Handling (SIGINT / SIGTERM / --detach-on-interrupt)
# ---------------------------------------------------------------------------


def test_run_sigint_calls_cancel_job_and_exits_130(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.RUNNING
    sent_sig = False
    cancel_called_during_signal_handler = False

    orig_cancel = fake.cancel_job

    def _spy_cancel(job_id: str, *, reason: str | None = None) -> JobRecord:
        # Verify cancel_job is NOT invoked inside the signal handler frame.
        nonlocal cancel_called_during_signal_handler
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == "_handler":
                cancel_called_during_signal_handler = True
            frame = frame.f_back
        return orig_cancel(job_id, reason=reason)

    fake.cancel_job = _spy_cancel  # type: ignore[method-assign]

    def _mock_read(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        nonlocal sent_sig
        del job_id, limit, wait_ms
        if not sent_sig:
            sent_sig = True
            os.kill(os.getpid(), signal.SIGINT)
            return LogChunk(offset=offset, next_offset=offset + 4, data="run\n", eof=False)
        return LogChunk(offset=offset, next_offset=offset + 5, data="bye!\n", eof=True)

    fake.on_read_job_logs = _mock_read
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--profile", "cpu", "--", "sleep", "60"])
    captured = capsys.readouterr()
    assert rc == 130
    assert not cancel_called_during_signal_handler
    assert captured.out == "run\nbye!\n"
    cancels = [p for name, p in fake.calls if name == "cancel_job"]
    assert cancels == [{"job_id": "job-0001", "reason": "sigint"}]


def test_run_sigterm_calls_cancel_job_and_exits_143(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.RUNNING
    sent_sig = False

    def _mock_read(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        nonlocal sent_sig
        del job_id, limit, wait_ms
        if not sent_sig:
            sent_sig = True
            os.kill(os.getpid(), signal.SIGTERM)
            return LogChunk(offset=offset, next_offset=offset, data="", eof=False)
        return LogChunk(offset=offset, next_offset=offset, data="", eof=True)

    fake.on_read_job_logs = _mock_read
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--profile", "cpu", "--", "sleep", "60"])
    assert rc == 143
    cancels = [p for name, p in fake.calls if name == "cancel_job"]
    assert cancels == [{"job_id": "job-0001", "reason": "sigterm"}]


def test_run_detach_on_interrupt_skips_cancel_and_exits_130(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.RUNNING

    def _mock_read(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        del job_id, limit, wait_ms
        os.kill(os.getpid(), signal.SIGINT)
        return LogChunk(offset=offset, next_offset=offset, data="", eof=False)

    fake.on_read_job_logs = _mock_read
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--detach-on-interrupt", "--profile", "cpu", "--", "sleep", "60"])
    captured = capsys.readouterr()
    assert rc == 130
    assert "Detached from job job-0001" in captured.err
    assert [name for name, _ in fake.calls if name == "cancel_job"] == []


# ---------------------------------------------------------------------------
# 4. --profile Presets Match models.PROFILE_PRESETS & Local Pre-Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_enum", [Profile.BENCH, Profile.GPU, Profile.CPU, Profile.ANE])
def test_all_four_profiles_match_models_presets(
    profile_enum: Profile,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["submit", "--profile", profile_enum.value, "--", "python", "task.py"])
    assert rc == 0

    spec: JobSpec = fake.calls[-1][1]["spec"]
    expected = PROFILE_PRESETS[profile_enum]
    for field_name, expected_val in expected.items():
        actual_val = getattr(spec, field_name)
        assert actual_val == expected_val, (
            f"profile={profile_enum.value} field={field_name}: {actual_val!r} != {expected_val!r}"
        )


def test_profile_explicit_overrides_and_typed_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(
        [
            "submit",
            "--profile",
            "gpu",
            "--mem-gb",
            "24.5",
            "--priority",
            "-10",
            "--quiesce",
            "strict",
            "--cpu-cores",
            "4",
            "--pin-cores",
            "0-2,5",
            "--est-sec",
            "45",
            "--env",
            "FOO=bar=baz",
            "--require",
            "has_nax=true",
            "--require",
            "min_mem_gb=64.0",
            "--require",
            "min_p_cores=8",
            "--require",
            "tags=m5,lab",
            "--require",
            "tags=gpu",
            "--require",
            "has_weights=qwen4,gemma4",
            "--require",
            "os=darwin",
            "--prefer",
            "chip_family=M5",
            "--depends-on",
            "job-a,job-b",
            "--",
            "python",
            "train.py",
        ]
    )
    assert rc == 0
    spec: JobSpec = fake.calls[-1][1]["spec"]
    assert spec.queue == "gpu"
    assert spec.workload_class == WorkloadClass.GPU_DECODE
    assert spec.core_tier == CoreTier.PERF
    assert spec.mem_gb == 24.5
    assert spec.priority == -10
    assert spec.quiesce == QuiesceMode.STRICT
    assert spec.cpu_cores == 4
    assert spec.pin_cores == [0, 1, 2, 5]
    assert spec.est_sec == 45.0
    assert spec.env == {"FOO": "bar=baz"}
    assert spec.require == {
        "has_nax": True,
        "min_mem_gb": 64.0,
        "min_p_cores": 8,
        "tags": ["m5", "lab", "gpu"],
        "has_weights": ["qwen4", "gemma4"],
        "os": "darwin",
    }
    assert spec.prefer == {"chip_family": "M5"}
    assert spec.depends_on == ["job-a", "job-b"]


def test_profile_gpu_pausable_and_invalid_knobs_fail_locally_before_network(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _never_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("coordinator should never be contacted on invalid JobSpec")

    monkeypatch.setattr(cli, "_connect_client", _never_connect)

    for bad_cmd in (
        ["submit", "--profile", "gpu", "--pausable", "--", "python", "x.py"],
        ["run", "--profile", "bench", "--pausable", "--", "python", "x.py"],
        ["submit", "--profile", "cpu", "--est-sec", "nan", "--", "python", "x.py"],
        ["submit", "--profile", "cpu", "--mem-gb", "-2", "--", "python", "x.py"],
        ["submit", "--profile", "cpu", "--require", "has_nax=maybe", "--", "python", "x.py"],
        ["submit", "--profile", "cpu", "--artifact", "../secret", "--", "python", "x.py"],
        ["submit", "--profile", "cpu", "--"],
    ):
        rc = cli.main(bad_cmd)
        err = capsys.readouterr().err
        assert rc == 2, f"expected exit 2 for {bad_cmd}"
        assert "Error:" in err


def test_profile_cpu_pausable_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["submit", "--profile", "cpu", "--pausable", "--", "python", "prep.py"])
    assert rc == 0
    spec: JobSpec = fake.calls[-1][1]["spec"]
    assert spec.pausable is True
    assert spec.workload_class == WorkloadClass.CPU_COMPUTE


# ---------------------------------------------------------------------------
# 5. Operator Subcommands Against Mock CoordinatorClient
# ---------------------------------------------------------------------------


def test_operator_subcommands_against_mock_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.nodes["m5-node"] = NodeRecord(
        node_id="m5-node",
        caps=NodeCapabilities(os="darwin", arch="arm64", chip_family="M5", mem_gb=48.0, gpu_cores=40),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.2, thermal_state="nominal"),
    )
    fake.jobs["job-1"] = JobRecord(
        job_id="job-1",
        spec=JobSpec(cmd=["python", "bench.py"], queue="gpu", label="bench-1"),
        state=JobState.QUEUED,
    )
    fake.jobs["job-done"] = JobRecord(
        job_id="job-done",
        spec=JobSpec(cmd=["python", "ok.py"], queue="cpu"),
        state=JobState.SUCCEEDED,
        exit_code=0,
        receipt=JobReceipt(
            job_id="job-done",
            node_id="m5-node",
            queue="cpu",
            workload_class="cpu_compute",
            state="succeeded",
            exit_code=0,
            duration_sec=1.25,
            swap_delta_mib=0.0,
        ).to_dict(),
    )
    fake.rankings = [
        {"job_id": "job-1", "queue": "gpu", "summary": "prio=0 aged_est=120.0s; best_node=m5-node"}
    ]
    fake.log_chunks["job-1"] = [
        LogChunk(offset=0, next_offset=6, data="line1\n", eof=False),
        LogChunk(offset=6, next_offset=12, data="line2\n", eof=True),
    ]
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    # tune
    assert (
        cli.main(
            [
                "tune",
                "job-1",
                "--priority",
                "-5",
                "--est-sec",
                "30",
                "--queue",
                "gpu",
                "--max-jumps",
                "2",
                "--quiesce",
                "strict",
                "--require",
                "has_nax=true",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.startswith("tuned job job-1:")
    assert fake.calls[-1] == (
        "tune_job",
        {
            "job_id": "job-1",
            "updates": {
                "priority": -5,
                "est_sec": 30.0,
                "queue": "gpu",
                "max_jumps": 2,
                "quiesce": "strict",
                "require": {"has_nax": True},
            },
        },
    )

    # pause & resume
    assert cli.main(["pause", "gpu"]) == 0
    assert "paused" in capsys.readouterr().out
    assert fake.calls[-1] == ("update_queue", {"name": "gpu", "updates": {"paused": True}})

    assert cli.main(["resume", "gpu"]) == 0
    assert "resumed" in capsys.readouterr().out
    assert fake.calls[-1] == ("update_queue", {"name": "gpu", "updates": {"paused": False}})

    # drain & undrain (top-level and node alias)
    assert cli.main(["drain", "m5-node"]) == 0
    assert "draining" in capsys.readouterr().out
    assert fake.calls[-1] == ("update_node", {"node_id": "m5-node", "updates": {"drain": True}})

    assert cli.main(["node", "drain", "m5-node", "--undrain"]) == 0
    assert "undrained" in capsys.readouterr().out
    assert fake.calls[-1] == ("update_node", {"node_id": "m5-node", "updates": {"drain": False}})

    # nodes list & nodes set
    assert cli.main(["--json", "nodes"]) == 0
    nodes_json = json.loads(capsys.readouterr().out)
    assert nodes_json["nodes"][0]["node_id"] == "m5-node"

    assert (
        cli.main(
            [
                "nodes",
                "set",
                "m5-node",
                "--max-uma-fraction",
                "0.72",
                "--swap-delta-halt-mib",
                "32",
                "--thermal-backpressure-level",
                "fair",
                "--cltm-clamp-threshold",
                "0.10",
                "--max-log-mib",
                "40",
                "--tag",
                "m5",
                "--tag",
                "bench",
                "--json",
            ]
        )
        == 0
    )
    updated_node = json.loads(capsys.readouterr().out)
    assert updated_node["config"]["max_uma_fraction"] == 0.72
    assert updated_node["config"]["tags"] == ["m5", "bench"]

    # queues list & queues set (via alias `queue`)
    assert cli.main(["queues", "--json"]) == 0
    queues_json = json.loads(capsys.readouterr().out)
    assert len(queues_json["queues"]) >= 3

    assert (
        cli.main(
            [
                "queue",
                "set",
                "gpu",
                "--max-concurrent",
                "2",
                "--aging-half-life-sec",
                "300",
                "--bopf-max-jumps",
                "6",
                "--coexec-cpu-during-gpu-decode",
                "1",
                "--coexec-cpu-during-gpu-prefill",
                "3",
                "--coexec-ane-light-during-gpu",
                "1",
                "--paused",
            ]
        )
        == 0
    )
    assert "updated queue gpu:" in capsys.readouterr().out
    assert fake.calls[-1] == (
        "update_queue",
        {
            "name": "gpu",
            "updates": {
                "paused": True,
                "max_concurrent": 2,
                "aging_half_life_sec": 300.0,
                "bopf_max_jumps": 6,
                "coexec_cpu_during_gpu_decode": 1,
                "coexec_cpu_during_gpu_prefill": 3,
                "coexec_ane_light_during_gpu": 1,
            },
        },
    )

    # cancel
    assert cli.main(["cancel", "job-1", "--reason", "operator_stop"]) == 0
    assert "state=cancelled" in capsys.readouterr().out
    assert fake.calls[-1] == ("cancel_job", {"job_id": "job-1", "reason": "operator_stop"})

    # logs (non-follow drains available chunks)
    assert cli.main(["logs", "job-1"]) == 0
    assert capsys.readouterr().out == "line1\nline2\n"

    # receipt (present -> 0, absent -> 1)
    assert cli.main(["receipt", "job-done", "--json"]) == 0
    receipt_json = json.loads(capsys.readouterr().out)
    assert receipt_json["schema_version"] == "fast-worker.receipt.v1"
    assert receipt_json["duration_sec"] == 1.25

    assert cli.main(["receipt", "job-1"]) == 1
    assert "No receipt available" in capsys.readouterr().err

    # status --why & watch --once
    assert cli.main(["status", "--why"]) == 0
    st_out = capsys.readouterr().out
    assert "m5-node" in st_out
    assert "Scheduler Rankings (--why):" in st_out

    assert cli.main(["watch", "--once", "--json"]) == 0
    w_json = json.loads(capsys.readouterr().out)
    assert w_json["running"] is True

    # install-service --print (launchd & systemd) + --output
    token_file = tmp_path / "tok"
    token_file.write_text("secret\n", encoding="utf-8")

    assert (
        cli.main(
            [
                "install-service",
                "--platform",
                "launchd",
                "--role",
                "up",
                "--state-dir",
                str(tmp_path / "st"),
                "--token-file",
                str(token_file),
                "--print",
            ]
        )
        == 0
    )
    plist_xml = capsys.readouterr().out
    parsed_plist = plistlib.loads(plist_xml.encode("utf-8"))
    assert parsed_plist["ProcessType"] == "Interactive"
    assert "--token" not in parsed_plist["ProgramArguments"]
    assert "--token-file" in parsed_plist["ProgramArguments"]

    assert (
        cli.main(
            [
                "install-service",
                "--platform",
                "systemd",
                "--role",
                "agent",
                "--coordinator",
                "http://127.0.0.1:7842",
                "--print",
            ]
        )
        == 0
    )
    unit_text = capsys.readouterr().out
    assert "KillMode=mixed" in unit_text
    assert "OOMScoreAdjust=-" not in unit_text
    assert "--token " not in unit_text

    out_unit = tmp_path / "service" / "fw.service"
    assert (
        cli.main(
            [
                "install-service",
                "--platform",
                "systemd",
                "--role",
                "serve",
                "--output",
                str(out_unit),
            ]
        )
        == 0
    )
    assert out_unit.is_file()


# ---------------------------------------------------------------------------
# 6. Strictly Read-Only `status --state-dir <empty_tmp>`
# ---------------------------------------------------------------------------


def test_status_strictly_read_only_on_empty_state_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.delenv("FAST_WORKER_STATE_DIR", raising=False)

    empty_dir = tmp_path / "empty_state"
    empty_dir.mkdir()

    rc = cli.main(["status", "--state-dir", str(empty_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "not running" in out
    assert list(empty_dir.iterdir()) == []

    rc_json = cli.main(["--json", "status", "--state-dir", str(empty_dir)])
    payload = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert payload["running"] is False
    assert payload["nodes"] == []
    assert payload["jobs"] == []
    assert list(empty_dir.iterdir()) == []

    # Non-existent state_dir must NOT even be created.
    missing_dir = tmp_path / "does_not_exist"
    rc_missing = cli.main(["status", "--state-dir", str(missing_dir)])
    assert rc_missing == 0
    assert not missing_dir.exists()


# ---------------------------------------------------------------------------
# 7. sync.py: Excludes, Determinism, Size Caps, Tar Security, Artifact Containment
# ---------------------------------------------------------------------------


def test_sync_exports_protocol_and_factory() -> None:
    assert MAX_ARTIFACT_BYTES == MAX_BUNDLE_BYTES == 20 * 1024 * 1024
    assert MAX_UNCOMPRESSED_BYTES == 200 * 1024 * 1024
    assert MAX_BUNDLE_MEMBERS == 10_000
    assert ".git" in DEFAULT_BUNDLE_EXCLUDES
    assert ".venv" in DEFAULT_BUNDLE_EXCLUDES
    assert "scratch" in DEFAULT_BUNDLE_EXCLUDES
    assert "*.safetensors" in DEFAULT_BUNDLE_EXCLUDES
    assert "*.parquet" in DEFAULT_BUNDLE_EXCLUDES

    local_s = syncer_for_mode("none")
    bundle_s = syncer_for_mode("bundle")
    assert isinstance(local_s, LocalCwdSyncer)
    assert isinstance(bundle_s, HttpBundleSyncer)
    assert isinstance(local_s, WorkspaceSyncer)
    assert isinstance(bundle_s, WorkspaceSyncer)


def test_http_bundle_syncer_excludes_determinism_and_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "workspace"
    src.mkdir()
    (src / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (src / "run.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(src / "run.sh", 0o755)
    (src / "pkg").mkdir()
    (src / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")

    # Excluded directories & weight/data files:
    for dname in (".git", ".venv", "scratch", "__pycache__", "node_modules", ".fs-wt"):
        d = src / dname
        d.mkdir()
        (d / "ignored.txt").write_text("skip me\n", encoding="utf-8")
    (src / "weights.safetensors").write_bytes(b"BIG" * 100)
    (src / "data.parquet").write_bytes(b"PAR1" * 100)
    (src / "model.gguf").write_bytes(b"GGUF" * 100)
    (src / ".DS_Store").write_bytes(b"\x00\x00")

    # Deterministic SHA-256 across invocations and mtime changes:
    data1, sha1 = pack_bundle(src)
    os.utime(src / "app.py", (1000000, 1000000))
    data2, sha2 = pack_bundle(src)
    assert sha1 == sha2
    assert data1 == data2

    # Full prepare_submit -> materialize_for_job -> collect_artifacts -> download_artifacts -> cleanup
    fake = FakeCoordinatorClient()
    syncer = HttpBundleSyncer()
    bundle_id = syncer.prepare_submit(src, fake)
    assert bundle_id == sha1

    job = JobRecord(
        job_id="job-sync-1",
        spec=JobSpec(
            cmd=["python", "app.py"],
            sync_mode="bundle",
            bundle_id=bundle_id,
            artifacts=["out/*.json"],
        ),
        fencing_token=3,
    )
    work_root = tmp_path / "work_root"
    workdir = syncer.materialize_for_job(job, fake, work_root)

    assert (workdir / "app.py").read_text(encoding="utf-8") == "print('hi')\n"
    assert (workdir / "pkg" / "mod.py").read_text(encoding="utf-8") == "X = 1\n"
    assert os.access(workdir / "run.sh", os.X_OK)
    for excluded in (
        ".git",
        ".venv",
        "scratch",
        "__pycache__",
        "node_modules",
        ".fs-wt",
        "weights.safetensors",
        "data.parquet",
        "model.gguf",
        ".DS_Store",
    ):
        assert not (workdir / excluded).exists(), f"{excluded} must be excluded from bundle"

    # Produce output artifacts inside workdir, collect, and download into a fresh directory.
    (workdir / "out").mkdir()
    (workdir / "out" / "result.json").write_text('{"ok": true}\n', encoding="utf-8")
    uploaded = syncer.collect_artifacts(
        job, workdir, fake, node_id="node-1", fencing_token=3
    )
    assert uploaded == ["artifacts.tar.gz"]

    job.artifact_ids = uploaded
    dl_dir = tmp_path / "dl"
    paths = syncer.download_artifacts(job, dl_dir, fake)
    assert (dl_dir / "out" / "result.json").read_text(encoding="utf-8") == '{"ok": true}\n'
    assert len(paths) == 1

    # Ephemeral workdir is deleted by HttpBundleSyncer.cleanup_workdir.
    syncer.cleanup_workdir(job, workdir)
    assert not workdir.exists()

    # LocalCwdSyncer.cleanup_workdir NEVER deletes user's source directory.
    local_syncer = LocalCwdSyncer()
    local_syncer.cleanup_workdir(job, src)
    assert src.exists()


def test_cli_submit_bundle_mode_uploads_and_sets_bundle_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "main.py").write_text("print(42)\n", encoding="utf-8")

    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(
        [
            "submit",
            "--profile",
            "cpu",
            "--sync",
            "bundle",
            "--cwd",
            str(proj),
            "--",
            "python",
            "main.py",
        ]
    )
    assert rc == 0
    upload_calls = [p for name, p in fake.calls if name == "upload_bundle"]
    assert len(upload_calls) == 1
    spec: JobSpec = [p["spec"] for name, p in fake.calls if name == "submit_job"][0]
    assert spec.sync_mode == "bundle"
    assert spec.bundle_id == upload_calls[0]["sha256"]


def test_sync_rejects_oversize_over_20_mib(tmp_path: Path) -> None:
    src = tmp_path / "huge"
    src.mkdir()
    # 20.5 MiB of incompressible random bytes exceeds the hard 20 MiB compressed cap.
    (src / "blob.dat").write_bytes(os.urandom(MAX_BUNDLE_BYTES + 512 * 1024))

    with pytest.raises(BundleTooLargeError):
        pack_bundle(src)

    # Also verify unpack_bundle rejects > 20 MiB compressed payload directly.
    with pytest.raises(BundleTooLargeError):
        unpack_bundle(b"\x00" * (MAX_BUNDLE_BYTES + 1), tmp_path / "dest")


def test_sync_rejects_tar_slip_absolute_path_symlink_escape_and_devices(tmp_path: Path) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()

    # 1. Tar-slip ../escape
    ti_slip = tarfile.TarInfo(name="../escape.txt")
    ti_slip.size = 4
    slip_tar = _make_raw_tar_gz([(ti_slip, b"evil")])
    with pytest.raises(BundleSecurityError):
        unpack_bundle(slip_tar, dest)
    assert not (tmp_path / "escape.txt").exists()

    # 2. Absolute path /tmp/evil.txt
    ti_abs = tarfile.TarInfo(name="/tmp/fast_worker_evil.txt")
    ti_abs.size = 4
    abs_tar = _make_raw_tar_gz([(ti_abs, b"evil")])
    with pytest.raises(BundleSecurityError):
        unpack_bundle(abs_tar, dest)

    # 3. Relative symlink escaping dest (sub/link -> ../../outside)
    ti_sym = tarfile.TarInfo(name="sub/escape_link")
    ti_sym.type = tarfile.SYMTYPE
    ti_sym.linkname = "../../outside"
    sym_tar = _make_raw_tar_gz([(ti_sym, None)])
    with pytest.raises(BundleSecurityError):
        unpack_bundle(sym_tar, dest)

    # 4. Absolute symlink target (/etc/hosts)
    ti_abs_sym = tarfile.TarInfo(name="abs_link")
    ti_abs_sym.type = tarfile.SYMTYPE
    ti_abs_sym.linkname = "/etc/hosts"
    abs_sym_tar = _make_raw_tar_gz([(ti_abs_sym, None)])
    with pytest.raises(BundleSecurityError):
        unpack_bundle(abs_sym_tar, dest)

    # 5. FIFO special file
    ti_fifo = tarfile.TarInfo(name="pipe")
    ti_fifo.type = tarfile.FIFOTYPE
    fifo_tar = _make_raw_tar_gz([(ti_fifo, None)])
    with pytest.raises(BundleSecurityError):
        unpack_bundle(fifo_tar, dest)


def test_sync_rejects_gzip_tar_bomb_over_200_mib(tmp_path: Path) -> None:
    # Build a highly compressible tar.gz with a single 205 MiB zero-filled member (~200 KiB compressed).
    bomb_size = MAX_UNCOMPRESSED_BYTES + 5 * 1024 * 1024
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=1, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            ti = tarfile.TarInfo(name="bomb.dat")
            ti.size = bomb_size
            # Write header + zero stream in chunks so test memory stays tiny.
            class _ZeroReader(io.RawIOBase):
                def __init__(self, remaining: int) -> None:
                    self._rem = remaining

                def readable(self) -> bool:
                    return True

                def read(self, size: int = -1) -> bytes:
                    if self._rem <= 0:
                        return b""
                    n = self._rem if (size is None or size < 0) else min(size, self._rem)
                    self._rem -= n
                    return b"\x00" * n

            tf.addfile(ti, _ZeroReader(bomb_size))

    bomb_bytes = buf.getvalue()
    assert len(bomb_bytes) < MAX_BUNDLE_BYTES  # small compressed payload!

    dest = tmp_path / "bomb_dest"
    with pytest.raises(BundleTooLargeError):
        unpack_bundle(bomb_bytes, dest)
    assert not (dest / "bomb.dat").exists()


def test_sync_rejects_artifact_glob_traversal_and_escaping_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret\n", encoding="utf-8")

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "escape.txt").symlink_to(outside)

    fake = FakeCoordinatorClient()
    syncer = HttpBundleSyncer()

    # 1. Explicit ../ traversal glob
    job_dotdot = JobRecord(
        job_id="job-art-1",
        spec=JobSpec(cmd=["true"], artifacts=["../secret.txt"]),
        fencing_token=1,
    )
    with pytest.raises(BundleSecurityError):
        syncer.collect_artifacts(job_dotdot, workdir, fake, node_id="n1", fencing_token=1)

    # 2. Absolute artifact glob
    job_abs = JobRecord(
        job_id="job-art-2",
        spec=JobSpec(cmd=["true"], artifacts=[str(outside)]),
        fencing_token=1,
    )
    with pytest.raises(BundleSecurityError):
        syncer.collect_artifacts(job_abs, workdir, fake, node_id="n1", fencing_token=1)

    # 3. Relative glob matching an in-tree symlink pointing outside workdir
    job_sym = JobRecord(
        job_id="job-art-3",
        spec=JobSpec(cmd=["true"], artifacts=["*.txt"]),
        fencing_token=1,
    )
    with pytest.raises(BundleSecurityError):
        syncer.collect_artifacts(job_sym, workdir, fake, node_id="n1", fencing_token=1)


def test_sync_member_limit_hardlink_escape_and_safe_symlink(tmp_path: Path) -> None:
    # Member count limit on pack_bundle
    many = tmp_path / "many"
    many.mkdir()
    for i in range(6):
        (many / f"f{i}.txt").write_text(str(i), encoding="utf-8")
    with pytest.raises(BundleTooLargeError):
        pack_bundle(many, max_members=5)

    # Member count limit on unpack_bundle
    ok_data, _ = pack_bundle(many, max_members=10)
    with pytest.raises(BundleTooLargeError):
        unpack_bundle(ok_data, tmp_path / "many_out", max_members=5)

    # Hardlink escape rejected
    ti_lnk = tarfile.TarInfo(name="bad_hardlink")
    ti_lnk.type = tarfile.LNKTYPE
    ti_lnk.linkname = "../outside.txt"
    lnk_tar = _make_raw_tar_gz([(ti_lnk, None)])
    with pytest.raises(BundleSecurityError):
        unpack_bundle(lnk_tar, tmp_path / "lnk_out")

    # Safe relative in-tree symlink round-trips cleanly; escaping symlink is skipped during pack
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("nope", encoding="utf-8")
    sym_src = tmp_path / "sym_src"
    sym_src.mkdir()
    (sym_src / "target.txt").write_text("ok\n", encoding="utf-8")
    (sym_src / "good_link.txt").symlink_to("target.txt")
    (sym_src / "bad_link.txt").symlink_to(outside_file)

    packed, _ = pack_bundle(sym_src)
    sym_dst = tmp_path / "sym_dst"
    unpack_bundle(packed, sym_dst)
    assert (sym_dst / "good_link.txt").is_symlink()
    assert (sym_dst / "good_link.txt").read_text(encoding="utf-8") == "ok\n"
    assert not (sym_dst / "bad_link.txt").exists()


def test_up_serve_agent_wiring_and_shutdown_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    events: list[str] = []

    class _FakeCoordConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeCoordServer:
        def __init__(self, config: _FakeCoordConfig) -> None:
            self.config = config
            self.url = "http://127.0.0.1:7842"
            self.port = 7842
            self.token = "tok-test"
            self.instance_id = "inst-1"

        def start(self) -> None:
            events.append("server.start")

        def shutdown(self) -> None:
            events.append("server.shutdown")

    class _FakeAgentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeWorkerAgent:
        def __init__(self, client: Any, config: _FakeAgentConfig) -> None:
            self.client = client
            self.config = config
            self.node_id = config.kwargs.get("node_id") or "test-node"

        def start(self) -> None:
            events.append("agent.start")
            os.kill(os.getpid(), signal.SIGINT)

        def shutdown(self, *, grace_sec: float | None = None) -> None:
            events.append(f"agent.shutdown:{grace_sec}")

    class _FakeHttpClient:
        def __init__(self, base_url: str, token: str) -> None:
            self.base_url = base_url
            self.token = token

    fake_coord_mod = types.ModuleType("fast_worker.coordinator")
    fake_coord_mod.CoordinatorConfig = _FakeCoordConfig  # type: ignore[attr-defined]
    fake_coord_mod.CoordinatorServer = _FakeCoordServer  # type: ignore[attr-defined]

    fake_agent_mod = types.ModuleType("fast_worker.agent")
    fake_agent_mod.AgentConfig = _FakeAgentConfig  # type: ignore[attr-defined]
    fake_agent_mod.WorkerAgent = _FakeWorkerAgent  # type: ignore[attr-defined]

    fake_client_mod = types.ModuleType("fast_worker.client")
    fake_client_mod.HttpCoordinatorClient = _FakeHttpClient  # type: ignore[attr-defined]
    fake_client_mod.resolve_state_dir = lambda p=None: Path(os.path.realpath(p or tmp_path))  # type: ignore[attr-defined]
    fake_client_mod.load_token = lambda *, token_file=None, env=None: (None, None)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "fast_worker.coordinator", fake_coord_mod)
    monkeypatch.setitem(sys.modules, "fast_worker.agent", fake_agent_mod)
    monkeypatch.setitem(sys.modules, "fast_worker.client", fake_client_mod)

    rc = cli.main(
        [
            "up",
            "--state-dir",
            str(tmp_path / "st"),
            "--node-id",
            "m5-box",
            "--no-legacy-lock",
            "--drain-grace-sec",
            "12.5",
            "--json",
        ]
    )
    assert rc == 0
    # Agent MUST shut down cleanly BEFORE coordinator shuts down!
    assert events == [
        "server.start",
        "agent.start",
        "agent.shutdown:12.5",
        "server.shutdown",
    ]


def test_logs_follow_and_empty_update_validation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.log_chunks["job-f"] = [
        LogChunk(offset=0, next_offset=4, data="one\n", eof=False),
        LogChunk(offset=4, next_offset=8, data="two\n", eof=True),
    ]
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    assert cli.main(["logs", "job-f", "-f"]) == 0
    assert capsys.readouterr().out == "one\ntwo\n"
    read_calls = [p for name, p in fake.calls if name == "read_job_logs"]
    assert read_calls[0]["wait_ms"] == 1000
    assert read_calls[1]["offset"] == 4

    # Empty set/tune updates fail with exit code 2.
    assert cli.main(["tune", "job-f"]) == 2
    assert cli.main(["nodes", "set", "n1"]) == 2
    assert cli.main(["queues", "set", "gpu"]) == 2


# ---------------------------------------------------------------------------
# 8. Subprocess `--help` Cold Start Speed & Zero Forbidden Imports
# ---------------------------------------------------------------------------


def test_cli_help_cold_start_and_zero_forbidden_imports(tmp_path: Path) -> None:
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_src
    env.pop("FAST_WORKER_URL", None)

    # Verify in-process --help is < 60 ms and pulls zero MLX / fast_shared / numpy.
    probe_script = "\n".join(
        [
            "import contextlib, io, sys, time",
            "t0 = time.perf_counter()",
            "import fast_worker.cli as c",
            "buf = io.StringIO()",
            "with contextlib.redirect_stdout(buf):",
            "    rc = c.main(['--help'])",
            "dt_ms = (time.perf_counter() - t0) * 1000.0",
            "assert rc == 0",
            "assert 'fast-worker' in buf.getvalue()",
            "assert 'argparse' not in sys.modules",
            "import fast_worker.sync",
            "for bad in ('mlx', 'fast_shared', 'numpy'):",
            "    assert bad not in sys.modules, f'forbidden import: {bad}'",
            "print(f'{dt_ms:.2f}')",
        ]
    )
    res_check = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    in_proc_ms = float(res_check.stdout.strip())
    assert in_proc_ms < 60.0, f"in-process cli import + --help took {in_proc_ms:.2f} ms"

    # Measure subprocess cold start (best of 3 to smooth transient host CPU jitter).
    timings_ms: list[float] = []
    stdout_text = ""
    for _ in range(3):
        s0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "fast_worker.cli", "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        timings_ms.append((time.perf_counter() - s0) * 1000.0)
        stdout_text = proc.stdout

    assert min(timings_ms) < 150.0, f"subprocess --help too slow: {timings_ms}"
    for subcmd in ("up", "serve", "agent", "submit", "run", "status", "tune", "install-service"):
        assert subcmd in stdout_text

    # Also verify subprocess `status --state-dir <empty>` creates zero files and exits 0.
    empty_state = tmp_path / "subproc_empty_state"
    empty_state.mkdir()
    st_proc = subprocess.run(
        [sys.executable, "-m", "fast_worker.cli", "status", "--state-dir", str(empty_state)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert st_proc.returncode == 0
    assert list(empty_state.iterdir()) == []

    # Also ensure neither cli nor sync pulled forbidden modules into current test process.
    assert isinstance(FakeCoordinatorClient(), CoordinatorClient)
    assert "mlx" not in sys.modules
    assert "fast_shared" not in sys.modules
    assert "numpy" not in sys.modules
    assert sync is not None
