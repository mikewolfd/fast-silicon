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
    ACTIVE_JOB_STATES,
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
    AuthError,
    ClusterStatus,
    ConflictError,
    CoordinatorClient,
    FastWorkerError,
    GcResult,
    LogChunk,
    NotFoundError,
    SubmitJobResult,
    ValidationError,
)
from fast_worker.store import _TUNABLE_JOB_FIELDS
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
    _BoundedDecompressStream,
    _DECOMPRESS_CHUNK_BYTES,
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
        self.etas: dict[str, dict[str, float]] = {}
        self.server_time: float = 1765290000.0
        self.gc_result: GcResult | None = None
        self.next_job_seq: int = 1
        self.submit_final_state: JobState = JobState.SUCCEEDED
        self.submit_exit_code: int | None = 0
        self.submit_artifact_ids: list[str] = []
        self.on_read_job_logs: Any | None = None
        self.on_get_job: Any | None = None

    def health(self) -> dict[str, Any]:
        self.calls.append(("health", {}))
        return {"ok": True, "service": "fast-worker", "api_version": "v1", "authenticated": True}

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        self.calls.append(
            (
                "status",
                {
                    "include_why": include_why,
                    "include_terminal": include_terminal,
                    "queue": queue,
                    "tag": tag,
                    "limit": limit,
                },
            )
        )
        jobs = list(self.jobs.values())
        if queue is not None:
            jobs = [j for j in jobs if j.queue == queue]
        if tag is not None:
            cleaned = tag.strip()
            jobs = [j for j in jobs if cleaned in j.tags]
        return ClusterStatus(
            nodes=list(self.nodes.values()),
            queues=list(self.queues.values()),
            jobs=jobs[:limit],
            rankings=list(self.rankings) if include_why else [],
            server_time=self.server_time,
            etas={jid: dict(vals) for jid, vals in self.etas.items()},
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

    def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
        if spec.dedupe_key is not None:
            for existing in self.jobs.values():
                if (
                    existing.dedupe_key == spec.dedupe_key
                    and existing.state in ACTIVE_JOB_STATES
                ):
                    self.calls.append(("submit_job", {"spec": spec, "deduped": True}))
                    return SubmitJobResult(job=existing, deduped=True)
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
        self.calls.append(
            (
                "list_jobs",
                {
                    "state": state,
                    "queue": queue,
                    "node_id": node_id,
                    "group": group,
                    "tag": tag,
                    "include_terminal": include_terminal,
                    "limit": limit,
                },
            )
        )
        jobs = list(self.jobs.values())
        if state is not None:
            jobs = [j for j in jobs if str(j.state) == str(state)]
        elif not include_terminal:
            jobs = [j for j in jobs if j.state in ACTIVE_JOB_STATES]
        if queue is not None:
            jobs = [j for j in jobs if j.queue == queue]
        if node_id is not None:
            jobs = [j for j in jobs if j.node_id == node_id]
        if group is not None:
            jobs = [j for j in jobs if j.group == group]
        if tag is not None:
            cleaned = tag.strip()
            jobs = [j for j in jobs if cleaned in j.tags]
        return jobs[:limit]

    def get_job(self, job_id: str) -> JobRecord:
        self.calls.append(("get_job", {"job_id": job_id}))
        if self.on_get_job is not None:
            return self.on_get_job(job_id)
        if job_id not in self.jobs:
            raise NotFoundError(f"job {job_id!r} not found")
        return self.jobs[job_id]

    def tune_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord:
        self.calls.append(("tune_job", {"job_id": job_id, "updates": dict(updates)}))
        unknown = set(updates) - _TUNABLE_JOB_FIELDS
        if unknown:
            raise ValidationError(f"unsupported tune fields: {sorted(unknown)}")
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
        last_output_at: float | None = None,
        last_log_line: str | None = None,
    ) -> Any:
        del job_id, node_id, fencing_token, lease_ttl_sec, last_output_at, last_log_line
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

    def gc(
        self,
        *,
        older_than_sec: float = 7.0 * 86400.0,
        dry_run: bool = False,
    ) -> GcResult:
        self.calls.append(
            ("gc", {"older_than_sec": older_than_sec, "dry_run": dry_run})
        )
        if self.gc_result is not None:
            return self.gc_result
        return GcResult(
            dry_run=dry_run,
            older_than_sec=older_than_sec,
            pruned_jobs=0,
            pruned_job_ids=[],
            removed_files=0,
            freed_bytes=0,
        )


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
        (JobState.FAILED, -9, 137),
        (JobState.FAILED, -15, 143),
        (JobState.FAILED, -200, 255),
        (JobState.FAILED, 256, 1),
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


@pytest.mark.parametrize(
    "profile_enum",
    [
        Profile.BENCH,
        Profile.GPU,
        Profile.CPU,
        Profile.ANE,
        Profile.MEM_HEAVY,
        Profile.EXPRESS,
    ],
)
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
    expected_auto = "est_sec" not in expected
    assert spec.est_sec_auto is expected_auto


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
    for subcmd in ("up", "serve", "agent", "submit", "run", "wait", "status", "tune", "gc", "install-service"):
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


# ---------------------------------------------------------------------------
# 9. Regression Tests for Blind Code Review Findings (P0-1 through P2-9)
# ---------------------------------------------------------------------------


def test_sync_p0_1_forward_referenced_chained_symlinks_case_collisions_and_hardlinks(
    tmp_path: Path,
) -> None:
    # 1a. Exact forward-referenced chained symlink attack (CVE-2025-4138):
    #     Member 1: steal_hosts -> d/up/../../etc/hosts
    #     Member 2: d/up -> ../..
    t1 = tarfile.TarInfo(name="steal_hosts")
    t1.type = tarfile.SYMTYPE
    t1.linkname = "d/up/../../etc/hosts"
    t2 = tarfile.TarInfo(name="d/up")
    t2.type = tarfile.SYMTYPE
    t2.linkname = "../.."
    tar_chain_exact = _make_raw_tar_gz([(t1, None), (t2, None)])
    dest1 = tmp_path / "dest_chain_exact"
    with pytest.raises(BundleSecurityError):
        unpack_bundle(tar_chain_exact, dest1)
    assert not dest1.exists()

    # 1b. Sneakier forward-referenced chained symlink where NEITHER member alone escapes lexically:
    #     Member 1: steal_hosts -> d/up/../../etc/hosts (lexically 'etc/hosts')
    #     Member 2: d/up -> ..                          (lexically '.')
    t1b = tarfile.TarInfo(name="steal_hosts")
    t1b.type = tarfile.SYMTYPE
    t1b.linkname = "d/up/../../etc/hosts"
    t2b = tarfile.TarInfo(name="d/up")
    t2b.type = tarfile.SYMTYPE
    t2b.linkname = ".."
    tar_chain_sneaky = _make_raw_tar_gz([(t1b, None), (t2b, None)])
    dest1b = tmp_path / "dest_chain_sneaky"
    with pytest.raises(BundleSecurityError):
        unpack_bundle(tar_chain_sneaky, dest1b)
    assert not dest1b.exists()

    # 1c. Symlink cycle rejected (max 40 hops) with zero files written.
    cyc1 = tarfile.TarInfo(name="a")
    cyc1.type = tarfile.SYMTYPE
    cyc1.linkname = "b"
    cyc2 = tarfile.TarInfo(name="b")
    cyc2.type = tarfile.SYMTYPE
    cyc2.linkname = "a"
    tar_cycle = _make_raw_tar_gz([(cyc1, None), (cyc2, None)])
    dest_cyc = tmp_path / "dest_cycle"
    with pytest.raises(BundleSecurityError):
        unpack_bundle(tar_cycle, dest_cyc)
    assert not dest_cyc.exists()

    # 2. Case-insensitive APFS symlink collision (Esc vs esc/file) in BOTH member orders.
    sym_upper = tarfile.TarInfo(name="Esc")
    sym_upper.type = tarfile.SYMTYPE
    sym_upper.linkname = "real"
    file_lower = tarfile.TarInfo(name="esc/file.txt")
    file_lower.size = 4
    for label, members in (
        ("sym_first", [(sym_upper, None), (file_lower, b"pwn!")]),
        ("file_first", [(file_lower, b"pwn!"), (sym_upper, None)]),
    ):
        dest_ci = tmp_path / f"dest_ci_{label}"
        with pytest.raises(BundleSecurityError):
            unpack_bundle(_make_raw_tar_gz(members), dest_ci)
        assert not dest_ci.exists()

    # 3. Hardlink through symlink & hardlink directly to symlink (case-insensitive & order-independent).
    hl_through = tarfile.TarInfo(name="stolen")
    hl_through.type = tarfile.LNKTYPE
    hl_through.linkname = "esc/file.txt"
    dest_hl1 = tmp_path / "dest_hl_through"
    with pytest.raises(BundleSecurityError):
        unpack_bundle(_make_raw_tar_gz([(hl_through, None), (sym_upper, None)]), dest_hl1)
    assert not dest_hl1.exists()

    hl_direct = tarfile.TarInfo(name="stolen_sym")
    hl_direct.type = tarfile.LNKTYPE
    hl_direct.linkname = "esc"
    dest_hl2 = tmp_path / "dest_hl_direct"
    with pytest.raises(BundleSecurityError):
        unpack_bundle(_make_raw_tar_gz([(hl_direct, None), (sym_upper, None)]), dest_hl2)
    assert not dest_hl2.exists()

    # 4. Defense-in-depth post-extraction check catches pre-existing on-disk symlink escape.
    dest_did = tmp_path / "dest_defense_in_depth"
    (dest_did / "d").mkdir(parents=True)
    (dest_did / "d" / "up").symlink_to("../..")
    t_only = tarfile.TarInfo(name="steal_existing")
    t_only.type = tarfile.SYMTYPE
    t_only.linkname = "d/up/etc/hosts"
    with pytest.raises(BundleSecurityError):
        unpack_bundle(_make_raw_tar_gz([(t_only, None)]), dest_did)
    assert not (dest_did / "steal_existing").is_symlink()

    # 5. Valid in-tree chained symlink still extracts cleanly.
    f_real = tarfile.TarInfo(name="real.txt")
    f_real.size = 3
    s_inner = tarfile.TarInfo(name="sub/link1")
    s_inner.type = tarfile.SYMTYPE
    s_inner.linkname = "../real.txt"
    s_outer = tarfile.TarInfo(name="link2")
    s_outer.type = tarfile.SYMTYPE
    s_outer.linkname = "sub/link1"
    dest_ok = tmp_path / "dest_valid_chain"
    unpack_bundle(_make_raw_tar_gz([(s_outer, None), (s_inner, None), (f_real, b"ok\n")]), dest_ok)
    assert (dest_ok / "link2").read_text(encoding="utf-8") == "ok\n"


def test_sync_p1_2_cleanup_workdir_safety_and_materialize_cleanup(tmp_path: Path) -> None:
    syncer = HttpBundleSyncer()

    # 1. Refuses to delete when job.sync_mode != "bundle" (even if basename matches job_token).
    user_dir = tmp_path / "job-none_7"
    user_dir.mkdir()
    (user_dir / "keep.txt").write_text("safe", encoding="utf-8")
    job_none = JobRecord(
        job_id="job-none",
        spec=JobSpec(cmd=["true"], sync_mode="none", cwd=str(user_dir)),
        fencing_token=7,
    )
    syncer.cleanup_workdir(job_none, user_dir)
    assert (user_dir / "keep.txt").exists()

    # 2. Refuses to delete user's job.cwd even if sync_mode == "bundle" and basename matches.
    cwd_dir = tmp_path / "job-cwd_4"
    cwd_dir.mkdir()
    (cwd_dir / "user_code.py").write_text("x = 1", encoding="utf-8")
    job_cwd = JobRecord(
        job_id="job-cwd",
        spec=JobSpec(cmd=["true"], sync_mode="bundle", cwd=str(cwd_dir)),
        fencing_token=4,
    )
    syncer.cleanup_workdir(job_cwd, cwd_dir)
    assert (cwd_dir / "user_code.py").exists()

    # 3. Refuses to delete symlinked target (neither symlink nor referenced directory).
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    (real_target / "important.txt").write_text("do not delete", encoding="utf-8")
    sym_wd = tmp_path / "job-sym_2"
    sym_wd.symlink_to(real_target)
    job_sym = JobRecord(
        job_id="job-sym",
        spec=JobSpec(cmd=["true"], sync_mode="bundle"),
        fencing_token=2,
    )
    syncer.cleanup_workdir(job_sym, sym_wd)
    assert sym_wd.is_symlink()
    assert (real_target / "important.txt").exists()

    # 4. Refuses arbitrary untracked directory whose basename does not match <job_id>_<token>.
    other_dir = tmp_path / "arbitrary_project_dir"
    other_dir.mkdir()
    (other_dir / "data.txt").write_text("keep", encoding="utf-8")
    syncer.cleanup_workdir(job_sym, other_dir)
    assert (other_dir / "data.txt").exists()

    # 5. materialize_for_job verifies SHA-256 BEFORE creating workdir on disk.
    fake = FakeCoordinatorClient()
    bad_sha = "a" * 64
    fake.bundles[bad_sha] = b"corrupted-not-matching-sha"
    work_root = tmp_path / "work_root_sha"
    job_bad = JobRecord(
        job_id="job-badsha",
        spec=JobSpec(cmd=["true"], sync_mode="bundle", bundle_id=bad_sha),
        fencing_token=9,
    )
    with pytest.raises(BundleSecurityError, match="SHA-256 mismatch"):
        syncer.materialize_for_job(job_bad, fake, work_root)
    assert not (work_root / "job-badsha_9").exists()

    # 6. materialize_for_job refuses to materialize over a pre-existing symlinked workdir.
    src = tmp_path / "good_src"
    src.mkdir()
    (src / "hi.txt").write_text("hi", encoding="utf-8")
    good_bundle_id = syncer.prepare_submit(src, fake)
    assert good_bundle_id is not None
    work_root2 = tmp_path / "work_root_sym"
    work_root2.mkdir()
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "marker.txt").write_text("intact", encoding="utf-8")
    (work_root2 / "job-pre_1").symlink_to(outside)
    job_pre = JobRecord(
        job_id="job-pre",
        spec=JobSpec(cmd=["true"], sync_mode="bundle", bundle_id=good_bundle_id),
        fencing_token=1,
    )
    with pytest.raises(BundleSecurityError, match="symlink"):
        syncer.materialize_for_job(job_pre, fake, work_root2)
    assert (outside / "marker.txt").read_text(encoding="utf-8") == "intact"


def test_sync_p1_3_non_tar_artifact_download_rejects_symlink_and_writes_atomically(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("untouched-secret\n", encoding="utf-8")

    dest_dir = tmp_path / "dl_dest"
    dest_dir.mkdir()
    (dest_dir / "report.txt").symlink_to(outside)

    fake = FakeCoordinatorClient()
    fake.artifacts[("job-art", "report.txt")] = b"malicious-overwrite\n"
    fake.artifacts[("job-art", "clean.txt")] = b"clean-content\n"

    syncer = HttpBundleSyncer()
    job_sym = JobRecord(
        job_id="job-art",
        spec=JobSpec(cmd=["true"]),
        artifact_ids=["report.txt"],
    )
    with pytest.raises(BundleSecurityError, match="symlink"):
        syncer.download_artifacts(job_sym, dest_dir, fake)

    assert outside.read_text(encoding="utf-8") == "untouched-secret\n"
    assert (dest_dir / "report.txt").is_symlink()
    assert not any(p.name.endswith(".tmp") for p in dest_dir.iterdir())

    # Normal non-tar artifact succeeds atomically and leaves no temp files.
    job_ok = JobRecord(
        job_id="job-art",
        spec=JobSpec(cmd=["true"]),
        artifact_ids=["clean.txt"],
    )
    written = syncer.download_artifacts(job_ok, dest_dir, fake)
    assert len(written) == 1
    assert (dest_dir / "clean.txt").read_bytes() == b"clean-content\n"
    assert not any(p.name.endswith(".tmp") for p in dest_dir.iterdir())


def test_cli_p1_4_install_service_preserves_venv_python_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / "python"
    venv_py.symlink_to(sys.executable)
    expected_py = str(Path(os.path.realpath(venv_bin)) / "python")

    # 1. Explicit --python pointing to venv symlink.
    rc = cli.main(
        [
            "install-service",
            "--platform",
            "launchd",
            "--role",
            "up",
            "--state-dir",
            str(tmp_path / "st"),
            "--python",
            str(venv_py),
            "--print",
        ]
    )
    assert rc == 0
    plist = plistlib.loads(capsys.readouterr().out.encode("utf-8"))
    assert plist["ProgramArguments"][0] == expected_py
    assert plist["ProgramArguments"][0].endswith("/venv/bin/python")

    # 2. Default sys.executable pointing to venv symlink (no --python flag).
    monkeypatch.setattr(sys, "executable", str(venv_py))
    rc2 = cli.main(
        [
            "install-service",
            "--platform",
            "systemd",
            "--role",
            "serve",
            "--state-dir",
            str(tmp_path / "st"),
            "--print",
        ]
    )
    assert rc2 == 0
    unit_text = capsys.readouterr().out
    assert f"ExecStart={expected_py} " in unit_text


def test_cli_p1_5_tune_flags_strictly_match_store_tunable_fields(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.jobs["job-t"] = JobRecord(job_id="job-t", spec=JobSpec(cmd=["true"]))
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(
        [
            "tune",
            "job-t",
            "--priority",
            "-3",
            "--est-sec",
            "90",
            "--max-wait-sec",
            "600",
            "--max-strict-wait-sec",
            "1800",
            "--max-jumps",
            "5",
            "--queue",
            "cpu",
            "--quiesce",
            "soft",
            "--core-tier",
            "perf",
            "--require",
            "has_nax=true",
            "--prefer",
            "chip_family=M5",
            "--timeout-sec",
            "1200",
            "--rerun-on-contention",
            "2",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    tune_updates = fake.calls[-1][1]["updates"]
    assert set(tune_updates.keys()) == _TUNABLE_JOB_FIELDS

    # Removed non-tunable flags must fail argparse with exit code 2.
    for removed_flag in (
        ["tune", "job-t", "--mem-gb", "16"],
        ["tune", "job-t", "--cpu-cores", "4"],
        ["tune", "job-t", "--label", "nope"],
    ):
        assert cli.main(removed_flag) == 2
        _ = capsys.readouterr()


def test_cli_p1_6_run_transient_retry_fail_fast_exhaustion_and_zero_wait_sleep(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class CoordinatorUnreachableError(FastWorkerError):
        status_code = 503
        error_code = "coordinator_unreachable"

    # Speed up backoff waits while recording every wait timeout.
    wait_calls: list[float | None] = []
    import threading

    orig_wait = threading.Event.wait

    def _spy_wait(self: threading.Event, timeout: float | None = None) -> bool:
        wait_calls.append(timeout)
        return orig_wait(self, timeout=0.0)

    monkeypatch.setattr(threading.Event, "wait", _spy_wait)

    # 1. Transient retry recovery (3 failures -> 4th call succeeds).
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.SUCCEEDED
    fake.submit_exit_code = 0
    attempts = 0

    def _flaky_read(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        nonlocal attempts
        del job_id, limit, wait_ms
        attempts += 1
        if attempts == 1:
            raise CoordinatorUnreachableError("transient unreachable")
        if attempts == 2:
            raise FastWorkerError("gateway error", status_code=502)
        if attempts == 3:
            raise ConnectionResetError("connection reset")
        return LogChunk(offset=offset, next_offset=offset + 3, data="ok\n", eof=True)

    fake.on_read_job_logs = _flaky_read
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--profile", "cpu", "--", "echo", "ok"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == "ok\n"
    assert attempts == 4
    assert wait_calls == [0.25, 0.5, 1.0]

    # 2. Fail-fast on 401 / 404 / 409 / 400 (zero retries!).
    for exc_factory, expected_rc in (
        (lambda: AuthError("bad token"), 1),
        (lambda: NotFoundError("missing job"), 1),
        (lambda: ConflictError("conflict"), 1),
        (lambda: ValidationError("bad req"), 2),
    ):
        wait_calls.clear()
        fake_ff = FakeCoordinatorClient()
        ff_attempts = 0

        def _fail_once(
            job_id: str,
            *,
            offset: int = 0,
            limit: int = 65536,
            wait_ms: int = 0,
            _factory: Any = exc_factory,
        ) -> LogChunk:
            nonlocal ff_attempts
            del job_id, offset, limit, wait_ms
            ff_attempts += 1
            raise _factory()

        fake_ff.on_read_job_logs = _fail_once
        monkeypatch.setattr(cli, "_connect_client", lambda *_a, _c=fake_ff, **_k: _c)
        assert cli.main(["run", "--profile", "cpu", "--", "echo", "x"]) == expected_rc
        _ = capsys.readouterr()
        assert ff_attempts == 1
        assert wait_calls == []

    # 3. Retry exhaustion after 5 consecutive transient failures prints job_id and reattach hint.
    wait_calls.clear()
    fake_ex = FakeCoordinatorClient()
    ex_attempts = 0

    def _always_timeout(
        job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0
    ) -> LogChunk:
        nonlocal ex_attempts
        del job_id, offset, limit, wait_ms
        ex_attempts += 1
        raise TimeoutError("coordinator timed out")

    fake_ex.on_read_job_logs = _always_timeout
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake_ex)

    rc_ex = cli.main(["run", "--profile", "cpu", "--", "echo", "hang"])
    err_ex = capsys.readouterr().err
    assert rc_ex == 1
    assert ex_attempts == 5
    assert wait_calls == [0.25, 0.5, 1.0, 2.0]
    assert "job-0001" in err_ex
    assert "fast-worker logs -f job-0001" in err_ex

    # 4. --log-wait-ms 0 / negative clamps to 0 and sleeps 0.05s on idle poll (both run and logs -f).
    wait_calls.clear()
    fake_z = FakeCoordinatorClient()
    fake_z.log_chunks["job-0001"] = [
        LogChunk(offset=0, next_offset=0, data="", eof=False),
        LogChunk(offset=0, next_offset=3, data="hi\n", eof=True),
    ]
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake_z)
    assert cli.main(["run", "--log-wait-ms", "-5", "--profile", "cpu", "--", "echo", "hi"]) == 0
    _ = capsys.readouterr()
    read_calls_z = [p for name, p in fake_z.calls if name == "read_job_logs"]
    assert read_calls_z[0]["wait_ms"] == 0
    assert 0.05 in wait_calls

    wait_calls.clear()
    fake_lf = FakeCoordinatorClient()
    fake_lf.log_chunks["job-lf"] = [
        LogChunk(offset=0, next_offset=0, data="", eof=False),
        LogChunk(offset=0, next_offset=4, data="log\n", eof=True),
    ]
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake_lf)
    assert cli.main(["logs", "job-lf", "-f", "--wait-ms", "0"]) == 0
    assert capsys.readouterr().out == "log\n"
    assert 0.05 in wait_calls

    # 5. main() catches raw TimeoutError / OSError cleanly without unhandled traceback.
    def _boom_os(*_a: Any, **_k: Any) -> Any:
        raise TimeoutError("socket timed out")

    monkeypatch.setattr(cli, "_connect_client", _boom_os)
    rc_os = cli.main(["status"])
    err_os = capsys.readouterr().err
    assert rc_os == 1
    assert "Error: socket timed out" in err_os


def test_sync_p2_7_bounded_decompress_stream_caps_preread_size() -> None:
    requested_sizes: list[int | None] = []

    class _SpyStream(io.RawIOBase):
        def __init__(self, payload: bytes) -> None:
            self._buf = io.BytesIO(payload)

        def readable(self) -> bool:
            return True

        def read(self, size: int | None = -1) -> bytes:
            requested_sizes.append(size)
            return self._buf.read(-1 if size is None else size)

    # 1. Explicit oversized read(size) is capped to remaining + 1 BEFORE calling inner.read.
    spy = _SpyStream(b"x" * 200)
    bounded = _BoundedDecompressStream(spy, max_bytes=100)  # type: ignore[arg-type]
    assert bounded.read(60) == b"x" * 60
    assert requested_sizes[-1] == 60
    with pytest.raises(BundleTooLargeError):
        bounded.read(10_000_000)
    assert requested_sizes[-1] == 41  # remaining (40) + 1, NEVER 10_000_000!

    # 2. read(-1) / read(None) reads in bounded chunks and stops at max_bytes + 1.
    requested_sizes.clear()
    big_limit = _DECOMPRESS_CHUNK_BYTES + 128
    spy2 = _SpyStream(b"y" * (big_limit + 50_000))
    bounded2 = _BoundedDecompressStream(spy2, max_bytes=big_limit)  # type: ignore[arg-type]
    with pytest.raises(BundleTooLargeError):
        bounded2.read(-1)
    assert all(sz is not None and sz <= _DECOMPRESS_CHUNK_BYTES for sz in requested_sizes)
    assert bounded2.total_read == big_limit + 1


def test_cli_p2_8_up_wildcard_loopback_rewrite_and_try_finally_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    assert cli._rewrite_wildcard_loopback_url("http://0.0.0.0:7842") == "http://127.0.0.1:7842"
    assert cli._rewrite_wildcard_loopback_url("http://[::]:7842") == "http://[::1]:7842"
    assert cli._rewrite_wildcard_loopback_url("http://127.0.0.1:7842") == "http://127.0.0.1:7842"
    assert cli._rewrite_wildcard_loopback_url("http://10.0.0.5:7842") == "http://10.0.0.5:7842"

    # 1. Wildcard server.url (0.0.0.0 and [::]) is rewritten to loopback for embedded WorkerAgent.
    for server_url, expected_agent_url in (
        ("http://0.0.0.0:7842", "http://127.0.0.1:7842"),
        ("http://[::]:7842", "http://[::1]:7842"),
    ):
        seen_client_urls: list[str] = []

        class _FakeCoordCfg:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _FakeCoordSrv:
            def __init__(self, _cfg: Any) -> None:
                self.url = server_url
                self.port = 7842
                self.token = "tok"
                self.instance_id = "inst"

            def start(self) -> None:
                pass

            def shutdown(self) -> None:
                pass

        class _FakeAgentCfg:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _FakeAgent:
            def __init__(self, client: Any, _cfg: Any) -> None:
                self.client = client
                self.node_id = "n1"

            def start(self) -> None:
                os.kill(os.getpid(), signal.SIGINT)

            def shutdown(self, *, grace_sec: float | None = None) -> None:
                del grace_sec

        class _FakeClient:
            def __init__(self, base_url: str, token: str) -> None:
                seen_client_urls.append(base_url)
                self.base_url = base_url
                self.token = token

        coord_mod = types.ModuleType("fast_worker.coordinator")
        coord_mod.CoordinatorConfig = _FakeCoordCfg  # type: ignore[attr-defined]
        coord_mod.CoordinatorServer = _FakeCoordSrv  # type: ignore[attr-defined]
        agent_mod = types.ModuleType("fast_worker.agent")
        agent_mod.AgentConfig = _FakeAgentCfg  # type: ignore[attr-defined]
        agent_mod.WorkerAgent = _FakeAgent  # type: ignore[attr-defined]
        client_mod = types.ModuleType("fast_worker.client")
        client_mod.HttpCoordinatorClient = _FakeClient  # type: ignore[attr-defined]
        client_mod.resolve_state_dir = lambda p=None: Path(os.path.realpath(p or tmp_path))  # type: ignore[attr-defined]
        client_mod.load_token = lambda *, token_file=None, env=None: (None, None)  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "fast_worker.coordinator", coord_mod)
        monkeypatch.setitem(sys.modules, "fast_worker.agent", agent_mod)
        monkeypatch.setitem(sys.modules, "fast_worker.client", client_mod)

        assert cli.main(["up", "--state-dir", str(tmp_path / "st")]) == 0
        assert seen_client_urls == [expected_agent_url]

    # 2. If WorkerAgent construction fails after server.start(), server.shutdown() MUST still run.
    events: list[str] = []

    class _FakeCoordCfg2:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeCoordSrv2:
        def __init__(self, _cfg: Any) -> None:
            self.url = "http://127.0.0.1:7842"
            self.port = 7842
            self.token = "tok"
            self.instance_id = "inst"

        def start(self) -> None:
            events.append("server.start")

        def shutdown(self) -> None:
            events.append("server.shutdown")

    class _FakeAgentCfg2:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _ExplodingAgent:
        def __init__(self, _client: Any, _cfg: Any) -> None:
            raise FastWorkerError("agent init failed")

    class _FakeClient2:
        def __init__(self, base_url: str, token: str) -> None:
            self.base_url = base_url
            self.token = token

    coord_mod2 = types.ModuleType("fast_worker.coordinator")
    coord_mod2.CoordinatorConfig = _FakeCoordCfg2  # type: ignore[attr-defined]
    coord_mod2.CoordinatorServer = _FakeCoordSrv2  # type: ignore[attr-defined]
    agent_mod2 = types.ModuleType("fast_worker.agent")
    agent_mod2.AgentConfig = _FakeAgentCfg2  # type: ignore[attr-defined]
    agent_mod2.WorkerAgent = _ExplodingAgent  # type: ignore[attr-defined]
    client_mod2 = types.ModuleType("fast_worker.client")
    client_mod2.HttpCoordinatorClient = _FakeClient2  # type: ignore[attr-defined]
    client_mod2.resolve_state_dir = lambda p=None: Path(os.path.realpath(p or tmp_path))  # type: ignore[attr-defined]
    client_mod2.load_token = lambda *, token_file=None, env=None: (None, None)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "fast_worker.coordinator", coord_mod2)
    monkeypatch.setitem(sys.modules, "fast_worker.agent", agent_mod2)
    monkeypatch.setitem(sys.modules, "fast_worker.client", client_mod2)

    assert cli.main(["up", "--state-dir", str(tmp_path / "st")]) == 1
    assert events == ["server.start", "server.shutdown"]


# ---------------------------------------------------------------------------
# 10. Iteration CLI Tests: Profiles, Flags, Dedupe, Wait, GC, Status ETAs/Live
# ---------------------------------------------------------------------------


def test_cli_new_job_flags_profiles_autocal_and_dedupe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.QUEUED
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    # 1. All new submit flags wired into JobSpec cleanly (explicit --est-sec -> est_sec_auto=False).
    rc = cli.main(
        [
            "submit",
            "--profile",
            "mem-heavy",
            "--tag",
            "eval",
            "--tag",
            "nightly",
            "--dedupe-key",
            "build-key-1",
            "--unbounded",
            "--stall-timeout-sec",
            "180",
            "--preflight",
            "git status --short",
            "--min-free-swap-mb",
            "3072",
            "--cow-overlay",
            "--artifact-sync-mode",
            "rsync",
            "--est-sec",
            "45",
            "--json",
            "--",
            "cargo",
            "build",
        ]
    )
    assert rc == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["deduped"] is False
    first_id = out1["job_id"]
    spec: JobSpec = fake.calls[-1][1]["spec"]
    assert spec.queue == "mem"
    assert spec.workload_class == WorkloadClass.MEM_HEAVY
    assert spec.tags == ("eval", "nightly")
    assert spec.dedupe_key == "build-key-1"
    assert spec.unbounded is True
    assert spec.stall_timeout_sec == 180.0
    assert spec.preflight_cmd == "git status --short"
    assert spec.min_free_swap_mb == 3072.0
    assert spec.cow_overlay is True
    assert spec.artifact_sync_mode == "rsync"
    assert spec.est_sec == 45.0
    assert spec.est_sec_auto is False

    # 2. Idempotent submit with same --dedupe-key reuses active job (JSON and text output).
    rc_dup_json = cli.main(
        [
            "submit",
            "--profile",
            "mem-heavy",
            "--dedupe-key",
            "build-key-1",
            "--json",
            "--",
            "cargo",
            "build",
        ]
    )
    assert rc_dup_json == 0
    out_dup = json.loads(capsys.readouterr().out)
    assert out_dup["deduped"] is True
    assert out_dup["job_id"] == first_id

    rc_dup_text = cli.main(
        [
            "submit",
            "--profile",
            "mem-heavy",
            "--dedupe-key",
            "build-key-1",
            "--",
            "cargo",
            "build",
        ]
    )
    assert rc_dup_text == 0
    captured_dup = capsys.readouterr()
    assert captured_dup.out.strip() == first_id
    assert "deduped" in captured_dup.err.lower()

    # 3. Express profile preserves explicit est_sec=20.0 preset (est_sec_auto=False);
    #    other profiles without preset est_sec still default to est_sec_auto=True.
    rc_exp = cli.main(["submit", "--profile", "express", "--", "pytest", "gpu_smoke.py"])
    assert rc_exp == 0
    _ = capsys.readouterr()
    exp_spec: JobSpec = fake.calls[-1][1]["spec"]
    assert exp_spec.queue == "gpu"
    assert exp_spec.est_sec == 20.0
    assert exp_spec.timeout_sec == 60.0
    assert exp_spec.est_sec_auto is False

    rc_cpu_auto = cli.main(["submit", "--profile", "cpu", "--", "pytest", "cpu_smoke.py"])
    assert rc_cpu_auto == 0
    _ = capsys.readouterr()
    cpu_auto_spec: JobSpec = fake.calls[-1][1]["spec"]
    assert cpu_auto_spec.est_sec_auto is True

    # 3b. Deduped `run --json` attaches to active job and sets deduped=True.
    fake.log_chunks[first_id] = [LogChunk(offset=0, next_offset=3, data="ok\n", eof=True)]
    fake.jobs[first_id].state = JobState.RUNNING

    def _finish_on_get(jid: str) -> JobRecord:
        rec = fake.jobs[jid]
        if jid == first_id:
            rec.state = JobState.SUCCEEDED
            rec.exit_code = 0
        return rec

    fake.on_get_job = _finish_on_get
    rc_run_dup = cli.main(
        [
            "--json",
            "run",
            "--profile",
            "mem-heavy",
            "--dedupe-key",
            "build-key-1",
            "--",
            "cargo",
            "build",
        ]
    )
    assert rc_run_dup == 0
    run_dup_out = json.loads(capsys.readouterr().out)
    assert run_dup_out["deduped"] is True
    assert run_dup_out["job"]["job_id"] == first_id
    fake.on_get_job = None

    # 4. --profile mem-heavy --pausable rejected locally before network.
    monkeypatch.setattr(
        cli,
        "_connect_client",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should fail locally")),
    )
    assert cli.main(["submit", "--profile", "mem-heavy", "--pausable", "--", "true"]) == 2
    _ = capsys.readouterr()


def test_cli_wait_by_id_tag_json_exit_codes_timeout_and_sigint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Validation: wait without job_id or --tag fails locally with exit 2.
    monkeypatch.setattr(
        cli,
        "_connect_client",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must validate locally")),
    )
    assert cli.main(["wait"]) == 2
    assert "wait requires" in capsys.readouterr().err

    # 2. Single job wait transitions QUEUED -> SUCCEEDED and returns receipt in --json.
    fake = FakeCoordinatorClient()
    receipt_1 = JobReceipt(
        job_id="j-ok",
        node_id="m4-node",
        state="succeeded",
        exit_code=0,
        duration_sec=2.5,
        git_head="deadbeef",
        git_dirty=False,
        valid_row61=True,
    ).to_dict()
    fake.jobs["j-ok"] = JobRecord(
        job_id="j-ok",
        spec=JobSpec(cmd=["python", "eval.py"], tags=("batch-1",)),
        state=JobState.QUEUED,
    )
    poll_count = 0

    def _progress_get_job(jid: str) -> JobRecord:
        nonlocal poll_count
        poll_count += 1
        rec = fake.jobs[jid]
        if jid == "j-ok" and poll_count >= 2:
            rec.state = JobState.SUCCEEDED
            rec.exit_code = 0
            rec.receipt = receipt_1
        return rec

    fake.on_get_job = _progress_get_job
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc_single = cli.main(["wait", "j-ok", "--poll-interval", "0.01", "--json"])
    assert rc_single == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 0
    assert payload["timed_out"] is False
    assert payload["job"]["job_id"] == "j-ok"
    assert payload["receipt"]["valid_row61"] is True
    assert payload["receipts"]["j-ok"]["git_head"] == "deadbeef"
    assert len(payload["jobs"]) == 1

    # 3. Multi-job wait by --tag propagates first non-zero exit_code; missing tag returns 1.
    fake.on_get_job = None
    fake.jobs["j-fail"] = JobRecord(
        job_id="j-fail",
        spec=JobSpec(cmd=["python", "bad.py"], tags=("batch-1",)),
        state=JobState.FAILED,
        exit_code=7,
    )
    fake.jobs["j-cancel"] = JobRecord(
        job_id="j-cancel",
        spec=JobSpec(cmd=["python", "stop.py"], tags=("batch-cancel",)),
        state=JobState.CANCELLED,
        exit_code=None,
    )
    rc_tag_fail = cli.main(["wait", "--tag", "batch-1", "--json"])
    assert rc_tag_fail == 7
    multi = json.loads(capsys.readouterr().out)
    assert multi["exit_code"] == 7
    assert "job" not in multi
    assert {j["job_id"] for j in multi["jobs"]} == {"j-ok", "j-fail"}

    rc_cancel = cli.main(["wait", "--tag", "batch-cancel"])
    assert rc_cancel == 1
    _ = capsys.readouterr()

    rc_missing_tag = cli.main(["wait", "--tag", "no-such-tag"])
    assert rc_missing_tag == 1
    _ = capsys.readouterr()

    # 4. Wait timeout returns 124 without cancelling remote job.
    fake.jobs["j-slow"] = JobRecord(
        job_id="j-slow",
        spec=JobSpec(cmd=["sleep", "60"]),
        state=JobState.RUNNING,
    )
    rc_to = cli.main(
        ["wait", "j-slow", "--timeout-sec", "0.04", "--poll-interval", "0.01", "--json"]
    )
    assert rc_to == 124
    to_payload = json.loads(capsys.readouterr().out)
    assert to_payload["timed_out"] is True
    assert to_payload["exit_code"] == 124
    assert [name for name, _ in fake.calls if name == "cancel_job"] == []

    # 5. SIGINT during wait exits 130 cleanly WITHOUT cancelling remote jobs.
    sig_calls = 0

    def _sigint_on_second_poll(jid: str) -> JobRecord:
        nonlocal sig_calls
        sig_calls += 1
        if sig_calls == 2:
            os.kill(os.getpid(), signal.SIGINT)
        return fake.jobs[jid]

    fake.on_get_job = _sigint_on_second_poll
    rc_sig = cli.main(["wait", "j-slow", "--poll-interval", "0.01"])
    captured_sig = capsys.readouterr()
    assert rc_sig == 130
    assert "left running" in captured_sig.err
    assert [name for name, _ in fake.calls if name == "cancel_job"] == []


def test_cli_gc_and_parse_duration_spec(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.parse_duration_spec("7d") == pytest.approx(7.0 * 86400.0)
    assert cli.parse_duration_spec("24h") == pytest.approx(86400.0)
    assert cli.parse_duration_spec("30m") == pytest.approx(1800.0)
    assert cli.parse_duration_spec("3600s") == pytest.approx(3600.0)
    assert cli.parse_duration_spec("2w") == pytest.approx(2.0 * 604800.0)
    assert cli.parse_duration_spec("86400") == pytest.approx(86400.0)
    assert cli.parse_duration_spec("1.5h") == pytest.approx(5400.0)
    assert cli.parse_duration_spec("0") == 0.0
    assert cli.parse_duration_spec("0s") == 0.0

    for bad in ("", "   ", "-5d", "-1", "nan", "inf", "10y", "10ms", "abc", "d"):
        with pytest.raises(ValidationError):
            cli.parse_duration_spec(bad)

    fake = FakeCoordinatorClient()
    fake.gc_result = GcResult(
        dry_run=True,
        older_than_sec=86400.0,
        pruned_jobs=3,
        pruned_job_ids=["j1", "j2", "j3"],
        removed_files=5,
        freed_bytes=2 * 1024 * 1024,
    )
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc_dry = cli.main(["gc", "--older-than", "24h", "--dry-run", "--json"])
    assert rc_dry == 0
    gc_json = json.loads(capsys.readouterr().out)
    assert gc_json["dry_run"] is True
    assert gc_json["pruned_jobs"] == 3
    assert fake.calls[-1] == ("gc", {"older_than_sec": 86400.0, "dry_run": True})

    fake.gc_result = GcResult(
        dry_run=False,
        older_than_sec=7.0 * 86400.0,
        pruned_jobs=2,
        pruned_job_ids=["j1", "j2"],
        removed_files=4,
        freed_bytes=1048576,
    )
    rc_default = cli.main(["gc"])
    assert rc_default == 0
    gc_text = capsys.readouterr().out
    assert "pruned_jobs=2" in gc_text
    assert "removed_files=4" in gc_text
    assert fake.calls[-1] == ("gc", {"older_than_sec": 7.0 * 86400.0, "dry_run": False})

    # Invalid --older-than fails locally with exit 2 before contacting coordinator.
    monkeypatch.setattr(
        cli,
        "_connect_client",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must fail locally")),
    )
    assert cli.main(["gc", "--older-than", "bogus"]) == 2
    _ = capsys.readouterr()

    # Unreachable local coordinator returns exit 1 cleanly (auto_start=False).
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: None)
    assert cli.main(["gc"]) == 1
    assert "not running" in capsys.readouterr().err


def test_cli_status_etas_overrun_liveness_flock_holder_nodes_swap_and_receipt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeCoordinatorClient()
    fake.server_time = 2000.0
    fake.nodes["m4-pro"] = NodeRecord(
        node_id="m4-pro",
        caps=NodeCapabilities(chip_family="M4 Pro", mem_gb=48.0, gpu_cores=20),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            external_flock_held=True,
            external_flock_holder="pid=12345 cmd=python3",
        ),
    )
    fake.jobs["j-run"] = JobRecord(
        job_id="j-run",
        spec=JobSpec(cmd=["python", "train.py"], queue="gpu", tags=("eval",), est_sec=60.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=1900.0,
        last_output_at=1988.0,
        last_log_line="epoch 4 loss=0.312 " + ("x" * 60),
    )
    fake.jobs["j-run-ok"] = JobRecord(
        job_id="j-run-ok",
        spec=JobSpec(cmd=["python", "eval2.py"], queue="cpu", tags=("eval",), est_sec=60.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=1970.0,
    )
    fake.jobs["j-queued"] = JobRecord(
        job_id="j-queued",
        spec=JobSpec(cmd=["python", "next.py"], queue="gpu", tags=("eval",), est_sec=240.0),
        state=JobState.QUEUED,
    )
    fake.jobs["j-other"] = JobRecord(
        job_id="j-other",
        spec=JobSpec(cmd=["python", "other.py"], queue="cpu", tags=("other",)),
        state=JobState.QUEUED,
    )
    fake.jobs["j-done"] = JobRecord(
        job_id="j-done",
        spec=JobSpec(cmd=["python", "bench.py"], queue="gpu"),
        state=JobState.SUCCEEDED,
        exit_code=0,
        receipt=JobReceipt(
            job_id="j-done",
            node_id="m4-pro",
            state="succeeded",
            exit_code=0,
            duration_sec=10.5,
            git_head="abc123def456",
            git_dirty=True,
            valid_row61=False,
        ).to_dict(),
    )
    fake.etas = {
        "j-run": {"start_eta_sec": 0.0, "done_eta_sec": 0.0, "overrun_sec": 40.0},
        "j-run-ok": {"start_eta_sec": 0.0, "done_eta_sec": 30.0, "overrun_sec": 0.0},
        "j-queued": {"start_eta_sec": 12.0, "done_eta_sec": 252.0, "overrun_sec": 0.0},
    }
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    # status --why --tag eval: filters jobs, displays ETA/overrun/idle/last + external_flock_holder!
    rc = cli.main(["status", "--why", "--tag", "eval"])
    assert rc == 0
    out = capsys.readouterr().out
    assert fake.calls[-1][0] == "status"
    assert fake.calls[-1][1]["tag"] == "eval"
    assert "j-run" in out
    assert "j-run-ok" in out
    assert "j-queued" in out
    assert "j-other" not in out
    assert "overrun (+40s)" in out
    assert "rem~+30s" in out
    assert "idle=12s" in out
    assert 'last="epoch 4 loss=0.312 ' in out
    assert "start~+12s / done~+4.2m" in out
    assert "external_flock_held=true" in out
    assert "external_flock_holder=pid=12345 cmd=python3" in out

    # nodes set --min-free-swap-mb
    rc_node = cli.main(["nodes", "set", "m4-pro", "--min-free-swap-mb", "2048", "--json"])
    assert rc_node == 0
    node_payload = json.loads(capsys.readouterr().out)
    assert node_payload["config"]["min_free_swap_mb"] == 2048.0
    assert fake.calls[-1] == (
        "update_node",
        {"node_id": "m4-pro", "updates": {"min_free_swap_mb": 2048.0}},
    )

    # receipt text includes git_head, git_dirty, and valid_row61
    rc_rec = cli.main(["receipt", "j-done"])
    assert rc_rec == 0
    rec_out = capsys.readouterr().out
    assert "git_head: abc123def456" in rec_out
    assert "git_dirty: True" in rec_out
    assert "valid_row61: False" in rec_out


# ---------------------------------------------------------------------------
# 10. Regression Tests for Blind Code Review Fixes (Sync, CoW, CLI)
# ---------------------------------------------------------------------------


def test_sync_openrsync_real_local_nested_paths_and_security_hardening(tmp_path: Path) -> None:
    """Blind review P0: real local /usr/bin/rsync compat (no --protect-args crash), nested paths, host/path validation, atomic staging."""
    import shutil as _shutil
    from fast_worker.sync import (
        BundleSecurityError,
        build_artifact_sha256_manifest,
        pull_artifacts_rsync,
        verify_sha256_manifest,
    )

    # 1. Real local rsync execution via a fake-ssh shim testing the EXACT flags pull_artifacts_rsync generates.
    rsync_bin = _shutil.which("rsync")
    assert rsync_bin is not None, "rsync must be installed to verify local rsync compat"

    src_root = tmp_path / "remote_work"
    (src_root / "sub" / "a").mkdir(parents=True)
    (src_root / "sub" / "b").mkdir(parents=True)
    (src_root / "sub" / "a" / "model.safetensors").write_bytes(b"weights-A-1111")
    (src_root / "sub" / "b" / "model.safetensors").write_bytes(b"weights-B-2222")
    # Place an escaping symlink inside remote dir; --no-links must skip it cleanly!
    os.symlink("/etc/hosts", src_root / "sub" / "a" / "evil_link")

    manifest = build_artifact_sha256_manifest(src_root, ["sub/**/*.safetensors"])
    assert set(manifest.keys()) == {
        "sub/a/model.safetensors",
        "sub/b/model.safetensors",
    }

    ssh_shim = tmp_path / "local_ssh_shim.sh"
    ssh_shim.write_text("#!/bin/sh\nshift\nexec \"$@\"\n", encoding="utf-8")
    ssh_shim.chmod(0o755)

    captured_cmds: list[list[str]] = []

    def _real_local_rsync_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        patched = list(cmd)
        if patched[0] == "rsync":
            patched[0] = rsync_bin
            if "-e" in patched:
                e_idx = patched.index("-e")
                patched[e_idx + 1] = str(ssh_shim)
        return subprocess.run(patched, **kwargs)

    # 1a. Pull individual nested files (same basename in two subdirs!) with auto-inferred common root.
    dest_nested = tmp_path / "dest_nested"
    res_nested = pull_artifacts_rsync(
        "localhost",
        [
            f"{src_root}/sub/a/model.safetensors",
            f"{src_root}/sub/b/model.safetensors",
        ],
        dest_nested,
        expected_sha256=manifest,
        runner=_real_local_rsync_runner,
    )
    assert res_nested["ok"] is True
    assert res_nested["verified"] is True
    assert res_nested["sha256"] == manifest
    assert (dest_nested / "sub" / "a" / "model.safetensors").read_bytes() == b"weights-A-1111"
    assert (dest_nested / "sub" / "b" / "model.safetensors").read_bytes() == b"weights-B-2222"
    assert verify_sha256_manifest(dest_nested, manifest) == manifest
    assert not any(p.name.startswith(".dest_nested.fw-stage-") for p in tmp_path.iterdir())

    # 1b. Pull directory containing an escaping symlink -> real rsync with --no-links skips symlink cleanly!
    dest_dir_pull = tmp_path / "dest_dir_pull"
    res_dir = pull_artifacts_rsync(
        "localhost",
        [f"{src_root}/"],
        dest_dir_pull,
        expected_sha256=manifest,
        runner=_real_local_rsync_runner,
    )
    assert res_dir["ok"] is True
    assert not (dest_dir_pull / "sub" / "a" / "evil_link").exists()
    assert not (dest_dir_pull / "sub" / "a" / "evil_link").is_symlink()

    # 1c. Pull with explicit remote_root and relative remote_paths.
    dest_root_arg = tmp_path / "dest_root_arg"
    res_root_arg = pull_artifacts_rsync(
        "localhost",
        ["sub/a/model.safetensors", "sub/b/model.safetensors"],
        dest_root_arg,
        remote_root=str(src_root),
        expected_sha256=manifest,
        runner=_real_local_rsync_runner,
    )
    assert res_root_arg["ok"] is True
    assert res_root_arg["sha256"] == manifest

    # 2. Strict user@host & remote_path validation blocks SSH option injection, daemon :: downgrade, shell metachars.
    never_called: list[list[str]] = []

    def _never_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        never_called.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    bad_hosts = [
        "user@-Fevil.cfg",
        "-oProxyCommand=evil",
        "attacker:",
        "user@attacker:",
        "user@host::module",
        "a@b@c",
        "@host",
        "user@",
        "-user@host",
        "[not-an-ipv6]",
        "[fe80::1%eth0]",
        "bad host",
    ]
    for bad_host in bad_hosts:
        with pytest.raises(BundleSecurityError, match="remote_host|'@'"):
            pull_artifacts_rsync(
                bad_host,
                ["/var/tmp/fw/ok.bin"],
                tmp_path / "dest_bad_host",
                runner=_never_run,
            )

    bad_paths = [
        "/var/tmp/with space.bin",
        "/var/tmp/a;rm",
        "/var/tmp/$(id)",
        "/var/tmp/`id`",
        "/var/tmp/'quote'",
        '/var/tmp/"dquote"',
        "/var/tmp/a|b",
        "/var/tmp/a&b",
        "/var/tmp/*.bin",
        "/var/tmp/a?.bin",
        "-e/evil",
        "/var/tmp/../escape",
    ]
    for bad_path in bad_paths:
        with pytest.raises(BundleSecurityError):
            pull_artifacts_rsync(
                "worker@10.0.0.12",
                [bad_path],
                tmp_path / "dest_bad_path",
                runner=_never_run,
            )
    assert never_called == []

    # Valid bracketed IPv6 host passes validation.
    dest_ipv6 = tmp_path / "dest_ipv6"
    res_v6 = pull_artifacts_rsync(
        "worker@[2001:db8::1]",
        ["/var/tmp/fw/ok.bin"],
        dest_ipv6,
        expected_sha256={"ok.bin": hashlib.sha256(b"v6").hexdigest()},
        runner=lambda cmd, **kw: (
            (Path(cmd[-1]) / "ok.bin").write_bytes(b"v6"),
            subprocess.CompletedProcess(cmd, 0, "", ""),
        )[1],
    )
    assert res_v6["ok"] is True

    # 3. Atomic staging: symlink dropped into staging dir OR SHA-256 mismatch NEVER pollutes dest_root & cleans stage dir!
    dest_pre = tmp_path / "dest_pre"
    dest_pre.mkdir()
    (dest_pre / "existing.txt").write_text("safe-original", encoding="utf-8")

    def _drop_symlink_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        os.symlink("/etc/passwd", Path(cmd[-1]) / "sneaky")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(BundleSecurityError, match="symlink"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/sneaky"],
            dest_pre,
            runner=_drop_symlink_runner,
        )
    assert not (dest_pre / "sneaky").exists()
    assert not (dest_pre / "sneaky").is_symlink()
    assert (dest_pre / "existing.txt").read_text(encoding="utf-8") == "safe-original"
    assert not any(p.name.startswith(".dest_pre.fw-stage-") for p in tmp_path.iterdir())


def test_cow_overlay_rejects_escape_a_escape_b_and_post_clone_tamper(tmp_path: Path) -> None:
    """Blind review P0: overlay_cow_artifacts blocks Escape A (abs symlink inside base_repo), Escape B (depth-shifted relative), and post-clone escapes."""
    from fast_worker.sync import BundleSecurityError, overlay_cow_artifacts

    # Escape A: absolute symlink inside artifacts/ pointing to <base_repo>/secret.txt (inside base_repo!).
    base_a = tmp_path / "base_a"
    (base_a / "packages" / "pkg-a" / "artifacts").mkdir(parents=True)
    secret_a = base_a / "secret.txt"
    secret_a.write_text("repo-secret-a", encoding="utf-8")
    os.symlink(str(secret_a.resolve()), base_a / "packages" / "pkg-a" / "artifacts" / "abs_leak.txt")
    target_a = tmp_path / "target_a"
    target_a.mkdir()
    with pytest.raises(BundleSecurityError, match="absolute symlink"):
        overlay_cow_artifacts(base_a, target_a)
    assert not (target_a / "packages" / "pkg-a" / "artifacts").exists()

    # Escape B1: relative symlink inside artifacts/ escaping artifacts/ to <base_repo>/secret.txt.
    base_b1 = tmp_path / "base_b1"
    (base_b1 / "packages" / "pkg-b" / "artifacts").mkdir(parents=True)
    (base_b1 / "secret.txt").write_text("repo-secret-b1", encoding="utf-8")
    os.symlink("../../../secret.txt", base_b1 / "packages" / "pkg-b" / "artifacts" / "rel_leak.txt")
    target_b1 = tmp_path / "target_b1"
    target_b1.mkdir()
    with pytest.raises(BundleSecurityError, match="escapes tree root"):
        overlay_cow_artifacts(base_b1, target_b1)
    assert not (target_b1 / "packages" / "pkg-b" / "artifacts").exists()

    # Escape B2: depth-shifted source symlink (packages/pkg-c/artifacts -> ../../deep/nested/dir/artifacts)
    # where relative symlink ../../../../secret.txt stays inside base_repo at depth 4,
    # but would escape ABOVE target_dir at depth 3!
    base_b2 = tmp_path / "base_b2"
    deep_art = base_b2 / "deep" / "nested" / "dir" / "artifacts"
    deep_art.mkdir(parents=True)
    (base_b2 / "secret.txt").write_text("repo-secret-b2", encoding="utf-8")
    os.symlink("../../../../secret.txt", deep_art / "depth_escape.txt")
    (base_b2 / "packages" / "pkg-c").mkdir(parents=True)
    os.symlink(str(deep_art), base_b2 / "packages" / "pkg-c" / "artifacts")
    target_b2 = tmp_path / "target_b2"
    target_b2.mkdir()
    with pytest.raises(BundleSecurityError, match="escapes tree root"):
        overlay_cow_artifacts(base_b2, target_b2)
    assert not (target_b2 / "packages" / "pkg-c" / "artifacts").exists()

    # Post-clone audit: even if clone runner plants an escaping symlink into dst_dir,
    # post-clone containment check rejects it AND removes partial dst_dir!
    base_clean = tmp_path / "base_clean"
    (base_clean / "packages" / "pkg-d" / "artifacts").mkdir(parents=True)
    (base_clean / "packages" / "pkg-d" / "artifacts" / "ok.bin").write_bytes(b"ok")
    target_post = tmp_path / "target_post"
    target_post.mkdir()

    def _tampering_cp_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        dst = Path(cmd[-1])
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "ok.bin").write_bytes(b"ok")
        os.symlink("/etc/hosts", dst / "planted_abs_link")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(BundleSecurityError, match="absolute symlink"):
        overlay_cow_artifacts(base_clean, target_post, runner=_tampering_cp_runner)
    assert not (target_post / "packages" / "pkg-d" / "artifacts").exists()

    # Valid relative symlink strictly inside artifacts/ still clones cleanly!
    base_ok = tmp_path / "base_ok"
    art_ok = base_ok / "packages" / "pkg-ok" / "artifacts"
    art_ok.mkdir(parents=True)
    (art_ok / "v1.bin").write_bytes(b"v1-payload")
    os.symlink("v1.bin", art_ok / "latest.bin")
    target_ok = tmp_path / "target_ok"
    target_ok.mkdir()
    cloned = overlay_cow_artifacts(base_ok, target_ok)
    assert cloned == ["packages/pkg-ok/artifacts"]
    assert (target_ok / "packages" / "pkg-ok" / "artifacts" / "latest.bin").read_bytes() == b"v1-payload"


def test_cli_run_rsync_artifact_mode_skips_http_download_and_exits_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Blind review P1: run --artifact ... --artifact-sync-mode rsync skips HTTP 404 download and exits 0."""
    fake = FakeCoordinatorClient()
    fake.submit_final_state = JobState.SUCCEEDED
    fake.submit_final_exit_code = 0

    def _fail_http_download(job_id: str, name: str) -> bytes:
        raise AssertionError(f"HTTP download_artifact must NOT be called in rsync mode ({job_id}, {name})")

    fake.download_artifact = _fail_http_download  # type: ignore[method-assign]
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    sha = hashlib.sha256(b"big-weights").hexdigest()
    orig_get = fake.get_job

    def _get_with_rsync_receipt(job_id: str) -> JobRecord:
        rec = orig_get(job_id)
        rec.artifact_ids = ["big.safetensors"]
        rec.receipt = JobReceipt(
            job_id=job_id,
            node_id="m5-node",
            state="succeeded",
            exit_code=0,
            artifact_names=["big.safetensors"],
            extra={
                "artifact_sync_mode": "rsync",
                "artifact_root": str(tmp_path / "remote_wd"),
                "artifact_sha256": {"big.safetensors": sha},
            },
        ).to_dict()
        return rec

    fake.get_job = _get_with_rsync_receipt  # type: ignore[method-assign]

    # 1. Text mode: exits 0 cleanly and prints concise note pointing to artifact_root / artifact_sha256.
    rc_text = cli.main(
        [
            "run",
            "--artifact",
            "*.safetensors",
            "--artifact-sync-mode",
            "rsync",
            "--",
            "python",
            "train.py",
        ]
    )
    assert rc_text == 0
    cap_text = capsys.readouterr()
    assert "artifact_sync_mode=rsync" in cap_text.err
    assert "artifact_root" in cap_text.err
    assert "artifact_sha256" in cap_text.err

    # 2. JSON mode: exits 0 cleanly and emits rsync artifact metadata without calling HTTP download.
    rc_json = cli.main(
        [
            "--json",
            "run",
            "--artifact",
            "*.safetensors",
            "--artifact-sync-mode",
            "rsync",
            "--",
            "python",
            "train.py",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 0
    assert payload["artifact_sync_mode"] == "rsync"
    assert payload["artifact_root"] == str(tmp_path / "remote_wd")
    assert payload["artifact_sha256"] == {"big.safetensors": sha}


def test_cli_base_repo_dir_wiring_up_agent_env_and_install_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Blind review P1: --base-repo-dir (and FAST_WORKER_BASE_REPO_DIR fallback) wired into up, agent, and install-service."""
    import types

    repo_dir = tmp_path / "my_repo"
    repo_dir.mkdir()
    expected_repo = Path(os.path.realpath(repo_dir))

    captured_agent_cfgs: list[dict[str, Any]] = []

    class _FakeCoordConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeCoordServer:
        def __init__(self, config: _FakeCoordConfig) -> None:
            self.url = "http://127.0.0.1:7842"
            self.port = 7842
            self.token = "tok"
            self.instance_id = "inst-cow"

        def start(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class _FakeAgentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            captured_agent_cfgs.append(dict(kwargs))

    class _FakeWorkerAgent:
        def __init__(self, client: Any, config: _FakeAgentConfig) -> None:
            self.node_id = "cow-node"

        def start(self) -> None:
            os.kill(os.getpid(), signal.SIGINT)

        def shutdown(self, *, grace_sec: float | None = None) -> None:
            pass

    fake_coord_mod = types.ModuleType("fast_worker.coordinator")
    fake_coord_mod.CoordinatorConfig = _FakeCoordConfig  # type: ignore[attr-defined]
    fake_coord_mod.CoordinatorServer = _FakeCoordServer  # type: ignore[attr-defined]

    fake_agent_mod = types.ModuleType("fast_worker.agent")
    fake_agent_mod.AgentConfig = _FakeAgentConfig  # type: ignore[attr-defined]
    fake_agent_mod.WorkerAgent = _FakeWorkerAgent  # type: ignore[attr-defined]

    fake_client_mod = types.ModuleType("fast_worker.client")
    fake_client_mod.HttpCoordinatorClient = lambda u, t: FakeCoordinatorClient()  # type: ignore[attr-defined]
    fake_client_mod.resolve_state_dir = lambda p=None: Path(os.path.realpath(p or tmp_path))  # type: ignore[attr-defined]
    fake_client_mod.load_token = lambda *, token_file=None, env=None: (None, None)  # type: ignore[attr-defined]
    fake_client_mod.connect_or_autostart = lambda **_k: FakeCoordinatorClient()  # type: ignore[attr-defined]

    # 0. `install-service` forwards --base-repo-dir into launchd plist and systemd unit (using real agent module).
    monkeypatch.delenv("FAST_WORKER_BASE_REPO_DIR", raising=False)
    rc_ld = cli.main(
        [
            "install-service",
            "--platform",
            "launchd",
            "--role",
            "up",
            "--state-dir",
            str(tmp_path / "st_svc"),
            "--base-repo-dir",
            str(repo_dir),
            "--print",
        ]
    )
    assert rc_ld == 0
    plist = plistlib.loads(capsys.readouterr().out.encode("utf-8"))
    pargs = plist["ProgramArguments"]
    idx = pargs.index("--base-repo-dir")
    assert pargs[idx + 1] == str(expected_repo)

    rc_sd = cli.main(
        [
            "install-service",
            "--platform",
            "systemd",
            "--role",
            "agent",
            "--coordinator",
            "http://127.0.0.1:7842",
            "--state-dir",
            str(tmp_path / "st_svc"),
            "--base-repo-dir",
            str(repo_dir),
            "--print",
        ]
    )
    assert rc_sd == 0
    unit_out = capsys.readouterr().out
    assert f"--base-repo-dir {expected_repo}" in unit_out

    monkeypatch.setitem(sys.modules, "fast_worker.coordinator", fake_coord_mod)
    monkeypatch.setitem(sys.modules, "fast_worker.agent", fake_agent_mod)
    monkeypatch.setitem(sys.modules, "fast_worker.client", fake_client_mod)

    # 1. Explicit --base-repo-dir on `up`.
    monkeypatch.delenv("FAST_WORKER_BASE_REPO_DIR", raising=False)
    rc_up = cli.main(["up", "--state-dir", str(tmp_path / "st_up"), "--base-repo-dir", str(repo_dir)])
    assert rc_up == 0
    _ = capsys.readouterr()
    assert captured_agent_cfgs[-1]["base_repo_dir"] == expected_repo

    # 2. FAST_WORKER_BASE_REPO_DIR env fallback on `agent`.
    monkeypatch.setenv("FAST_WORKER_BASE_REPO_DIR", str(repo_dir))
    rc_ag = cli.main(
        ["agent", "--coordinator", "http://127.0.0.1:7842", "--state-dir", str(tmp_path / "st_ag")]
    )
    assert rc_ag == 0
    _ = capsys.readouterr()
    assert captured_agent_cfgs[-1]["base_repo_dir"] == expected_repo


def test_cli_wait_exit_code_parity_and_interrupted_json_field(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Blind review P1: wait returns 124 on TIMED_OUT (even exit_code=-15), 137 on MEM_LIMIT_EXCEEDED (even exit_code=-9/-15), and emits interrupted=False."""
    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    fake.jobs["j-to-sigterm"] = JobRecord(
        job_id="j-to-sigterm",
        spec=JobSpec(cmd=["sleep", "60"]),
        state=JobState.TIMED_OUT,
        exit_code=-15,
    )
    rc_to = cli.main(["wait", "j-to-sigterm", "--json"])
    assert rc_to == 124
    p_to = json.loads(capsys.readouterr().out)
    assert p_to["exit_code"] == 124
    assert p_to["interrupted"] is False
    assert p_to["timed_out"] is False

    fake.jobs["j-oom-sigkill"] = JobRecord(
        job_id="j-oom-sigkill",
        spec=JobSpec(cmd=["python", "oom.py"]),
        state=JobState.MEM_LIMIT_EXCEEDED,
        exit_code=-9,
    )
    rc_oom9 = cli.main(["wait", "j-oom-sigkill", "--json"])
    assert rc_oom9 == 137
    p_oom9 = json.loads(capsys.readouterr().out)
    assert p_oom9["exit_code"] == 137
    assert p_oom9["interrupted"] is False

    fake.jobs["j-oom-sigterm"] = JobRecord(
        job_id="j-oom-sigterm",
        spec=JobSpec(cmd=["python", "oom2.py"]),
        state=JobState.MEM_LIMIT_EXCEEDED,
        exit_code=-15,
    )
    rc_oom15 = cli.main(["wait", "j-oom-sigterm", "--json"])
    assert rc_oom15 == 137
    p_oom15 = json.loads(capsys.readouterr().out)
    assert p_oom15["exit_code"] == 137
    assert p_oom15["interrupted"] is False

    # Wait timeout JSON also includes interrupted=False.
    fake.jobs["j-running"] = JobRecord(
        job_id="j-running",
        spec=JobSpec(cmd=["sleep", "60"]),
        state=JobState.RUNNING,
    )
    rc_wait_to = cli.main(["wait", "j-running", "--timeout-sec", "0.02", "--poll-interval", "0.01", "--json"])
    assert rc_wait_to == 124
    p_wait_to = json.loads(capsys.readouterr().out)
    assert p_wait_to["timed_out"] is True
    assert p_wait_to["interrupted"] is False
    assert p_wait_to["exit_code"] == 124


def test_local_sync_none_auto_pins_to_local_node_and_opt_outs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-u6zf: local --sync none submits pin to local node_id unless --any-node/--require/--sync bundle/--url."""
    state_dir = tmp_path / "fw_state"
    state_dir.mkdir(parents=True)
    (state_dir / "daemon.json").write_text(
        json.dumps({"version": "1", "url": "http://127.0.0.1:7842", "node_id": "m4pro-48g-local1"}),
        encoding="utf-8",
    )

    submitted_specs: list[JobSpec] = []

    class _CaptureClient(FakeCoordinatorClient):
        def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
            submitted_specs.append(spec)
            return super().submit_job_result(spec)

    fake = _CaptureClient()
    monkeypatch.delenv("FAST_WORKER_URL", raising=False)
    monkeypatch.setattr(cli, "_connect_client", lambda args, auto_start=False: fake)

    # 1. Default local submit (--sync none, no --require) -> auto-pins to local node_id!
    rc = cli.main(["submit", "--state-dir", str(state_dir), "--", "echo", "local"])
    assert rc == 0
    _ = capsys.readouterr()
    assert submitted_specs[-1].require == {"node_id": "m4pro-48g-local1"}

    # 2. Explicit --any-node -> stays unpinned!
    rc = cli.main(["submit", "--state-dir", str(state_dir), "--any-node", "--", "echo", "any"])
    assert rc == 0
    _ = capsys.readouterr()
    assert submitted_specs[-1].require == {}

    # 3. Explicit --require has_nax=true -> keeps caller selector without forcing local node_id!
    rc = cli.main(
        ["submit", "--state-dir", str(state_dir), "--require", "has_nax=true", "--", "echo", "m5"]
    )
    assert rc == 0
    _ = capsys.readouterr()
    assert submitted_specs[-1].require == {"has_nax": True}

    # 4. Explicit remote --url -> stays unpinned!
    rc = cli.main(
        [
            "submit",
            "--state-dir",
            str(state_dir),
            "--url",
            "http://192.168.1.20:7842",
            "--",
            "echo",
            "remote",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    assert submitted_specs[-1].require == {}

    # 5. --sync bundle -> stays unpinned so remote nodes can claim the synced bundle!
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    (work_dir / "run.py").write_text("print('hi')\n", encoding="utf-8")
    rc = cli.main(
        [
            "submit",
            "--state-dir",
            str(state_dir),
            "--sync",
            "bundle",
            "--cwd",
            str(work_dir),
            "--",
            "python3",
            "run.py",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    assert submitted_specs[-1].sync_mode == "bundle"
    assert submitted_specs[-1].require == {}


def test_bundle_extra_includes_scratch_security_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --include force-includes scratch/ files/dirs safely while preserving exclusions and security."""
    from fast_worker import cli
    from fast_worker.models import JobRecord, JobState, NodeCapabilities, NodeRecord, NodeTelemetry
    from fast_worker.protocol import ClusterStatus, ValidationError
    from fast_worker.sync import BundleSecurityError, pack_bundle, unpack_bundle

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "lib.py").write_text("VALUE = 42\n", encoding="utf-8")
    (repo / "scratch" / "probe_a" / "__pycache__").mkdir(parents=True)
    (repo / "scratch" / "probe_a" / "run.py").write_text("print('probe_a')\n", encoding="utf-8")
    (repo / "scratch" / "probe_a" / "tiny.npy").write_bytes(b"NPYDATA")
    (repo / "scratch" / "probe_a" / "weights.safetensors").write_bytes(b"BIGWEIGHTS")
    (repo / "scratch" / "probe_a" / "__pycache__" / "run.pyc").write_bytes(b"PYC")
    (repo / "scratch" / "other").mkdir(parents=True)
    (repo / "scratch" / "other" / "ignored.py").write_text("nope\n", encoding="utf-8")

    # 1. Default bundle excludes scratch/ completely.
    raw_default, _ = pack_bundle(repo)
    out_default = tmp_path / "out_default"
    unpack_bundle(raw_default, out_default)
    assert (out_default / "pkg" / "lib.py").exists()
    assert not (out_default / "scratch").exists()

    # 2. extra_includes adds scratch/probe_a (skipping __pycache__/safetensors/npy in dir walk)
    #    PLUS explicit single-file tiny.npy and deduplicated pkg/lib.py.
    raw_inc, _ = pack_bundle(
        repo,
        extra_includes=("scratch/probe_a", "scratch/probe_a/tiny.npy", "pkg/lib.py"),
    )
    out_inc = tmp_path / "out_inc"
    unpack_bundle(raw_inc, out_inc)
    assert (out_inc / "pkg" / "lib.py").read_text(encoding="utf-8") == "VALUE = 42\n"
    assert (out_inc / "scratch" / "probe_a" / "run.py").read_text(encoding="utf-8") == "print('probe_a')\n"
    assert (out_inc / "scratch" / "probe_a" / "tiny.npy").read_bytes() == b"NPYDATA"
    assert not (out_inc / "scratch" / "probe_a" / "weights.safetensors").exists()
    assert not (out_inc / "scratch" / "probe_a" / "__pycache__").exists()
    assert not (out_inc / "scratch" / "other").exists()

    # 3. Security & validation checks: traversal, absolute path, missing path, escaping symlink.
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=("../outside",))
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=("/etc/hosts",))
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=(".",))
    with pytest.raises(ValidationError):
        pack_bundle(repo, extra_includes=("scratch/does_not_exist.py",))

    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    os.symlink(str(outside), repo / "scratch" / "escape_dir")
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=("scratch/escape_dir/secret.txt",))
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=("scratch/escape_dir",))

    # 4. CLI: --include without --sync bundle fails fast locally without connecting.
    connect_calls = 0

    def _fail_if_connected(*_a: Any, **_kw: Any) -> Any:
        nonlocal connect_calls
        connect_calls += 1
        raise AssertionError("should not connect on invalid --include with --sync none")

    monkeypatch.setattr(cli, "_connect_client", _fail_if_connected)
    rc_bad = cli.main(["submit", "--include", "scratch/probe_a", "--", "echo", "hi"])
    assert rc_bad != 0
    assert connect_calls == 0
    assert "--include requires --sync bundle" in capsys.readouterr().err

    # 5. CLI: --sync bundle --include packs & uploads the included scratch script,
    #    and status --why displays external_contender_summary.
    uploaded_bundles: list[bytes] = []

    class _FakeBundleClient:
        def upload_bundle(self, data: bytes, *, sha256: str | None = None) -> dict[str, Any]:
            uploaded_bundles.append(data)
            return {"bundle_id": sha256 or "bnd-1"}

        def submit_job(self, spec: Any) -> JobRecord:
            return JobRecord(
                job_id="job-inc-1",
                spec=spec,
                state=JobState.QUEUED,
                created_at=10.0,
                enqueued_at=10.0,
            )

        def status(self, **_kw: Any) -> ClusterStatus:
            return ClusterStatus(
                nodes=[
                    NodeRecord(
                        node_id="m4-pro",
                        caps=NodeCapabilities(os="darwin", arch="arm64", chip_family="m4", mem_gb=48.0),
                        telemetry=NodeTelemetry(
                            external_contenders=1,
                            external_contender_summary="window_server(pid=394,85%)",
                        ),
                    )
                ],
                queues=[],
                jobs=[],
                rankings=[],
            )

        def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
            rec = NodeRecord(node_id=node_id, caps=NodeCapabilities())
            rec.config.window_server_block_cpu_pct = float(
                updates["window_server_block_cpu_pct"]
            )
            return rec

    fake_client = _FakeBundleClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_kw: fake_client)
    rc_ok = cli.main(
        [
            "submit",
            "--sync",
            "bundle",
            "--include",
            "scratch/probe_a",
            "--cwd",
            str(repo),
            "--",
            "python3",
            "scratch/probe_a/run.py",
        ]
    )
    assert rc_ok == 0
    _ = capsys.readouterr()
    assert len(uploaded_bundles) == 1
    out_cli = tmp_path / "out_cli"
    unpack_bundle(uploaded_bundles[0], out_cli)
    assert (out_cli / "scratch" / "probe_a" / "run.py").exists()
    assert (out_cli / "pkg" / "lib.py").exists()

    rc_st = cli.main(["status", "--why"])
    assert rc_st == 0
    st_out = capsys.readouterr().out
    assert "external_contenders=1 (window_server(pid=394,85%))" in st_out

    rc_ns = cli.main(
        ["nodes", "set", "m4-pro", "--window-server-block-cpu-pct", "35", "--json"]
    )
    assert rc_ns == 0
    assert json.loads(capsys.readouterr().out)["config"]["window_server_block_cpu_pct"] == 35.0


def test_install_service_launchd_lan_privacy_warning_fs_jnfe(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-jnfe: launchd agent targeting RFC1918 or .local emits Local Network Privacy note on stderr; Tailscale/loopback/systemd stay silent."""
    from fast_worker import cli

    # 1. RFC1918 LAN IP on launchd agent -> warns on stderr, stdout stays valid plist XML.
    rc1 = cli.main(
        [
            "install-service",
            "--role",
            "agent",
            "--platform",
            "launchd",
            "--print",
            "--coordinator",
            "http://192.168.1.20:7842",
        ]
    )
    assert rc1 == 0
    c1 = capsys.readouterr()
    assert "<plist" in c1.out
    assert "Local Network Privacy" in c1.err
    assert "Errno 65" in c1.err

    # 2. mDNS .local host on launchd agent -> warns on stderr.
    rc2 = cli.main(
        [
            "install-service",
            "--role",
            "agent",
            "--platform",
            "launchd",
            "--print",
            "--coordinator",
            "http://example-mac.local:7842",
        ]
    )
    assert rc2 == 0
    assert "Local Network Privacy" in capsys.readouterr().err

    # 3. Tailscale CGNAT (100.64.0.0/10), loopback, and systemd -> no warning!
    for argv in (
        ["install-service", "--role", "agent", "--platform", "launchd", "--print", "--coordinator", "http://100.88.12.34:7842"],
        ["install-service", "--role", "agent", "--platform", "launchd", "--print", "--coordinator", "http://127.0.0.1:7842"],
        ["install-service", "--role", "agent", "--platform", "systemd", "--print", "--coordinator", "http://192.168.1.20:7842"],
    ):
        assert cli.main(argv) == 0
        assert "Local Network Privacy" not in capsys.readouterr().err


def test_status_why_surfaces_mediaanalysisd_and_os_daemon_notice_fs_fvof() -> None:
    """fs-fvof: status --why shows mediaanalysisd basename and explicit OS-daemon operator notice."""
    from fast_worker import cli
    from fast_worker.models import NodeCapabilities, NodeRecord, NodeTelemetry
    from fast_worker.protocol import ClusterStatus

    st_os_daemon = ClusterStatus(
        nodes=[
            NodeRecord(
                node_id="m4-pro",
                caps=NodeCapabilities(os="darwin", arch="arm64", chip_family="m4", mem_gb=48.0),
                telemetry=NodeTelemetry(
                    external_contenders=1,
                    external_contender_summary="os_indexing_or_backup:mediaanalysisd(pid=43666,171%)",
                ),
            )
        ],
        queues=[],
        jobs=[],
        rankings=[],
    )
    rendered = cli._format_status_text(st_os_daemon, include_why=True)
    assert "os_indexing_or_backup:mediaanalysisd(pid=43666,171%)" in rendered
    assert "note=os_background_daemon_blocking_strict_bench" in rendered
    assert "tune <job_id> --quiesce soft" in rendered

    st_compute = ClusterStatus(
        nodes=[
            NodeRecord(
                node_id="m4-pro",
                caps=NodeCapabilities(os="darwin", arch="arm64", chip_family="m4", mem_gb=48.0),
                telemetry=NodeTelemetry(
                    external_contenders=1,
                    external_contender_summary="compute_worker:python3.13(pid=27533,19%)",
                ),
            )
        ],
        queues=[],
        jobs=[],
        rankings=[],
    )
    rendered_compute = cli._format_status_text(st_compute, include_why=True)
    assert "compute_worker:python3.13(pid=27533,19%)" in rendered_compute
    assert "os_background_daemon_blocking_strict_bench" not in rendered_compute

    st_agx_only = ClusterStatus(
        nodes=[
            NodeRecord(
                node_id="m4-pro",
                caps=NodeCapabilities(os="darwin", arch="arm64", chip_family="m4", mem_gb=48.0),
                telemetry=NodeTelemetry(
                    burden_state="contended_external",
                    active_gpu_slots=0,
                    agx_util_pct=31.0,
                    external_contenders=0,
                    external_contender_summary=None,
                ),
            )
        ],
        queues=[],
        jobs=[],
        rankings=[],
    )
    rendered_agx = cli._format_status_text(st_agx_only, include_why=True)
    assert "m4-pro: external_agx_util=31.0%" in rendered_agx


def test_nodes_set_ide_helper_block_cpu_pct_fs_rjg3(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-rjg3: CLI nodes set --ide-helper-block-cpu-pct forwards update to coordinator."""
    from fast_worker import cli
    from fast_worker.models import NodeCapabilities, NodeRecord

    seen: dict[str, Any] = {}

    class _FakeNodeClient:
        def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
            seen["node_id"] = node_id
            seen["updates"] = dict(updates)
            rec = NodeRecord(node_id=node_id, caps=NodeCapabilities())
            rec.config.ide_helper_block_cpu_pct = float(updates["ide_helper_block_cpu_pct"])
            return rec

    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_kw: _FakeNodeClient())
    rc = cli.main(["nodes", "set", "m4-pro", "--ide-helper-block-cpu-pct", "45", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert seen == {"node_id": "m4-pro", "updates": {"ide_helper_block_cpu_pct": 45.0}}
    assert payload["config"]["ide_helper_block_cpu_pct"] == 45.0


def test_cli_bench_quiesce_soft_and_env_help_documentation_fs_p3jc(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-p3jc: CLI forwards --profile bench --quiesce soft as gpu_decode, forwards --env, and documents env propagation."""
    from fast_worker import cli
    from fast_worker.models import QuiesceMode, WorkloadClass

    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(
        [
            "submit",
            "--profile",
            "bench",
            "--quiesce",
            "soft",
            "-e",
            "PYTHONPATH=packages/fast-shared/src:packages/fast-worker/src",
            "--",
            "python",
            "probe.py",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert len(fake.jobs) == 1
    submitted_spec = next(iter(fake.jobs.values())).spec
    assert submitted_spec.workload_class == WorkloadClass.GPU_DECODE
    assert submitted_spec.quiesce == QuiesceMode.SOFT
    assert submitted_spec.env == {"PYTHONPATH": "packages/fast-shared/src:packages/fast-worker/src"}

    # Verify CLI --help clearly documents daemon env propagation and --profile bench --quiesce soft.
    assert cli.main(["run", "--help"]) == 0
    help_text = capsys.readouterr().out
    assert "PYTHONPATH" in help_text
    assert "/usr/bin/env" in help_text
    assert "gpu_decode" in help_text


def test_strict_bench_quiescing_phase_and_probe_rejection_visibility_fs_392p(
    tmp_path: Path,
) -> None:
    """fs-392p: strict probe renders STATE=quiescing without fake rem~+ ETA, and rejection surfaces failure_reason + last-probe time."""
    from fast_worker import cli
    from fast_worker.models import (
        BurdenState,
        JobSpec,
        JobState,
        NodeCapabilities,
        NodeTelemetry,
        Profile,
    )
    from fast_worker.store import StateStore

    store = StateStore(tmp_path / "fs_392p.db")
    try:
        store.register_node(
            "m4-pro",
            NodeCapabilities(os="darwin", arch="arm64", chip_family="m4", mem_gb=48.0, gpu_cores=20),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                est_sec=240.0,
                label="strict-probe-demo",
            ),
            job_id="job-probe-1",
            now=100.0,
        )

        # 1. Claimed strict job enters phase="quiescing" -> status shows 'quiescing' + probe elapsed, NOT 'running' or rem~+ ETA.
        claim = store.claim_next_job("m4-pro", now=110.0)
        assert claim.job is not None
        assert claim.job.state == JobState.RUNNING
        assert claim.job.phase == "quiescing"

        st_probe = store.build_cluster_status(include_why=True, now=122.0)
        text_probe = cli._format_status_text(st_probe, include_why=True)
        job_line_probe = next(
            ln for ln in text_probe.splitlines() if "job-probe-1" in ln
        )
        assert "quiescing" in job_line_probe
        assert "quiescence probe (12s)" in job_line_probe
        assert "rem~" not in job_line_probe

        # 2. Strict probe fails -> release_claim records failure_reason + last_probe_at; both table and --why surface them.
        released = store.release_claim(
            "job-probe-1",
            "m4-pro",
            claim.job.fencing_token,
            reason="strict_quiescence_contended",
            now=140.0,
        )
        assert released.state == JobState.QUEUED
        assert released.attempts == 0
        assert released.started_at is None
        assert released.phase is None
        assert released.failure_reason == "strict_quiescence_contended"
        assert released.last_probe_at == 140.0

        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=36.0,
                agx_util_pct=34.0,
            ),
            now=185.0,
        )
        st_rej = store.build_cluster_status(include_why=True, now=185.0)
        text_rej = cli._format_status_text(st_rej, include_why=True)
        matching_lines = [ln for ln in text_rej.splitlines() if "job-probe-1" in ln]
        assert len(matching_lines) == 2  # Jobs table row + Scheduler Rankings (--why) row
        jobs_row, why_row = matching_lines[0], matching_lines[1]
        assert "queued" in jobs_row
        assert "last_probe=strict_quiescence_contended (45s ago)" in jobs_row
        assert "last_probe=strict_quiescence_contended (45s ago)" in why_row

        # 3. Once probe succeeds and agent reports phase="running", status flips to 'running' + real rem~+ ETA.
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0, agx_util_pct=0.0),
            now=200.0,
        )
        claim2 = store.claim_next_job("m4-pro", now=200.0)
        assert claim2.job is not None and claim2.job.phase == "quiescing"
        store.renew_lease(
            "job-probe-1",
            "m4-pro",
            claim2.job.fencing_token,
            now=215.0,
            phase="running",
        )
        st_run = store.build_cluster_status(include_why=False, now=225.0)
        text_run = cli._format_status_text(st_run, include_why=False)
        run_line = next(ln for ln in text_run.splitlines() if "job-probe-1" in ln)
        assert "running" in run_line
        assert "quiescing" not in run_line
        assert "rem~+" in run_line
    finally:
        store.close()


def test_cli_max_strict_wait_sec_flags_submit_tune_and_nodes_set_fs_y6o7(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-y6o7: CLI forwards --max-strict-wait-sec on submit, tune, and nodes set (including --clear-max-strict-wait-sec)."""
    from fast_worker import cli
    from fast_worker.models import NodeCapabilities, NodeRecord

    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    # 1. submit --profile bench --max-strict-wait-sec 1800
    rc_sub = cli.main(
        ["submit", "--profile", "bench", "--max-strict-wait-sec", "1800", "--", "python", "b.py"]
    )
    assert rc_sub == 0
    capsys.readouterr()
    sub_job = next(iter(fake.jobs.values()))
    assert sub_job.spec.max_strict_wait_sec == 1800.0

    # 2. tune <job_id> --max-strict-wait-sec 600
    tuned_calls: list[tuple[str, dict[str, Any]]] = []
    orig_tune = getattr(fake, "tune_job", None)

    def _rec_tune(jid: str, updates: dict[str, Any]) -> Any:
        tuned_calls.append((jid, dict(updates)))
        if callable(orig_tune):
            return orig_tune(jid, updates)
        return sub_job

    fake.tune_job = _rec_tune  # type: ignore[method-assign]
    rc_tune = cli.main(["tune", sub_job.job_id, "--max-strict-wait-sec", "600"])
    assert rc_tune == 0
    capsys.readouterr()
    assert tuned_calls[-1] == (sub_job.job_id, {"max_strict_wait_sec": 600.0})

    # 3. nodes set --max-strict-wait-sec 1200 and --clear-max-strict-wait-sec
    node_updates: list[dict[str, Any]] = []

    def _rec_update_node(node_id: str, updates: dict[str, Any]) -> NodeRecord:
        node_updates.append(dict(updates))
        rec = NodeRecord(node_id=node_id, caps=NodeCapabilities())
        rec.config.max_strict_wait_sec = updates.get("max_strict_wait_sec")
        return rec

    fake.update_node = _rec_update_node  # type: ignore[method-assign]
    assert cli.main(["nodes", "set", "m4-pro", "--max-strict-wait-sec", "1200", "--json"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert node_updates[-1] == {"max_strict_wait_sec": 1200.0}
    assert out1["config"]["max_strict_wait_sec"] == 1200.0

    assert cli.main(["nodes", "set", "m4-pro", "--clear-max-strict-wait-sec", "--json"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert node_updates[-1] == {"max_strict_wait_sec": None}
    assert out2["config"]["max_strict_wait_sec"] is None


def test_cli_midrun_contention_flags_and_status_why_visibility_fs_k8ad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-k8ad: --rerun-on-contention CLI flags and 'contended mid-run' visibility in status & status --why."""
    from fast_worker import cli
    from fast_worker.models import (
        BurdenState,
        JobReceipt,
        JobSpec,
        JobState,
        NodeCapabilities,
        NodeTelemetry,
        Profile,
    )
    from fast_worker.store import StateStore

    # 1. CLI flag forwarding on submit, tune, and queues set.
    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc_sub = cli.main(
        ["submit", "--profile", "bench", "--rerun-on-contention", "2", "--", "python", "b.py"]
    )
    assert rc_sub == 0
    capsys.readouterr()
    sub_job = next(iter(fake.jobs.values()))
    assert sub_job.spec.rerun_on_contention == 2

    rc_q = cli.main(["queues", "set", "gpu", "--rerun-on-contention", "1", "--json"])
    assert rc_q == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["default_rerun_on_contention"] == 1

    # 2. status & status --why show 'contended mid-run' for running AND finished strict jobs.
    store = StateStore(tmp_path / "k8ad_cli.db")
    try:
        store.register_node(
            "m4-pro",
            NodeCapabilities(
                os="darwin",
                arch="arm64",
                chip_family="M4 Pro",
                mem_gb=48.0,
                cpu_cores=14,
                perf_cores=10,
                eff_cores=4,
                gpu_cores=20,
                ane_cores=16,
            ),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench_live.py"], quiesce="strict", est_sec=120.0),
            job_id="bench-live",
            now=100.0,
        )
        claim = store.claim_next_job("m4-pro", now=101.0)
        assert claim.job is not None
        store.renew_lease(
            "bench-live",
            "m4-pro",
            claim.job.fencing_token,
            now=110.0,
            phase="running",
            contended_midrun=True,
        )
        st_running = store.build_cluster_status(include_why=True, now=115.0)
        txt_running = cli._format_status_text(st_running, include_why=True)
        run_lines = [ln for ln in txt_running.splitlines() if "bench-live" in ln]
        assert any("running" in ln and "contended mid-run" in ln for ln in run_lines)
        assert "Strict Contention (--why):" in txt_running

        bad_receipt = JobReceipt(
            job_id="bench-live",
            node_id="m4-pro",
            state="succeeded",
            exit_code=0,
            quiesce_mode="strict",
            quiescence_contenders_start=0,
            agx_util_start_pct=0.5,
            swap_delta_mib=0.0,
            valid_row61=False,
            extra={
                "midrun_contended": True,
                "invalid_reason": "midrun_contention:os_indexing_or_backup",
                "contender_samples": [
                    {
                        "t_sec": 4.0,
                        "phase": "during",
                        "tick_index": 2,
                        "contender_count": 1,
                        "contenders": ["os_indexing_or_backup:mediaanalysisd(300%)"],
                        "categories": ["os_indexing_or_backup"],
                    },
                    {
                        "t_sec": 6.0,
                        "phase": "during",
                        "tick_index": 3,
                        "contender_count": 1,
                        "contenders": ["os_indexing_or_backup:mediaanalysisd(310%)"],
                        "categories": ["os_indexing_or_backup"],
                    },
                ],
                "during_total_ticks": 10,
                "during_contended_ticks": 2,
                "during_max_consec_contended": 2,
            },
        )
        store.complete_job(
            "bench-live",
            "m4-pro",
            claim.job.fencing_token,
            JobState.SUCCEEDED,
            exit_code=0,
            receipt=bad_receipt,
            now=130.0,
        )
        st_done = store.build_cluster_status(include_why=True, include_terminal=True, now=135.0)
        txt_done = cli._format_status_text(st_done, include_why=True)
        done_lines = [ln for ln in txt_done.splitlines() if "bench-live" in ln]
        assert any(
            "succeeded" in ln and "contended mid-run (midrun_contention:os_indexing_or_backup)" in ln
            for ln in done_lines
        )
        assert "Strict Contention (--why):" in txt_done
    finally:
        store.close()


def test_cli_tune_relax_require_to_prefer_fs_akyv(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-akyv: fast-worker tune --relax-require and --relax-node-pin move require -> prefer."""
    from fast_worker import cli

    fake = FakeCoordinatorClient()
    fake.jobs["job-pin"] = JobRecord(
        job_id="job-pin",
        spec=JobSpec(
            cmd=["python", "bench.py"],
            require={"node_id": "m4-pro", "gpu_family": "Apple9"},
            prefer={},
        ),
    )
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["tune", "job-pin", "--relax-require", "node_id", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["spec"]["require"] == {"gpu_family": "Apple9"}
    assert out["spec"]["prefer"] == {"node_id": "m4-pro"}

    # --relax-node-pin handles hostname / node / node_id pins in one flag.
    fake.jobs["job-pin2"] = JobRecord(
        job_id="job-pin2",
        spec=JobSpec(cmd=["python", "bench.py"], require={"hostname": "m4-pro"}),
    )
    rc2 = cli.main(["tune", "job-pin2", "--relax-node-pin", "--json"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["spec"]["require"] == {}
    assert out2["spec"]["prefer"] == {"hostname": "m4-pro"}


def test_cli_external_lock_banner_status_why_and_nodes_why_fs_u41c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-u41c: status --why holder age/ownership formatting, blocked_by_external_lock banner threshold, and nodes why <node>."""
    from fast_worker import cli
    from fast_worker.models import (
        BurdenState,
        NodeCapabilities,
        NodeConfig,
        NodeRecord,
        NodeTelemetry,
    )
    from fast_worker.store import StateStore

    store = StateStore(tmp_path / "u41c_cli.db")
    try:
        # 1. Under warn threshold (1200s < 1800s): NO blocked_by_external_lock banner, but status --why still shows age/ownership.
        store.register_node(
            "m5-base",
            NodeCapabilities(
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
            config=NodeConfig(external_lock_warn_sec=1800.0, legacy_gpu_lock_path="/tmp/m5_gpu_validation.lock"),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=16.0,
                agx_util_pct=91.0,
                external_flock_held=True,
                external_flock_holder="pid=56578 cmd=python3.12",
                external_flock_holder_first_seen_at=1000.0,
                external_flock_holder_age_sec=1200.0,
                external_flock_holder_cwd="eval-proj",
                external_flock_holder_ownership="external",
            ),
            now=2200.0,
        )
        st_under = store.build_cluster_status(include_why=True, now=2200.0)
        txt_under = cli._format_status_text(st_under, include_why=True)
        assert "blocked_by_external_lock" not in txt_under
        assert "external lock held for 20m by python3.12 (external) cwd=eval-proj" in txt_under

        # 2. Above warn threshold (3h12m = 11520s >= 1800s): banner SHOWN and status --why shows '3h12m'.
        store.heartbeat_node(
            "m5-base",
            NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=16.0,
                agx_util_pct=91.0,
                external_flock_held=True,
                external_flock_holder="pid=56578 cmd=python3.12",
                external_flock_holder_first_seen_at=1000.0,
                external_flock_holder_age_sec=11520.0,
                external_flock_holder_cwd="fast-silicon",
                external_flock_holder_ownership="orphaned fast-worker child",
            ),
            now=12520.0,
        )
        st_over = store.build_cluster_status(include_why=True, now=12520.0)
        txt_over = cli._format_status_text(st_over, include_why=True)
        assert "blocked_by_external_lock" in txt_over
        assert "external lock held for 3h12m by python3.12 (orphaned fast-worker child) cwd=fast-silicon" in txt_over

        # 3. fast-worker nodes why <node> prints full holder details (text + JSON) & nodes set --external-lock-warn-sec works.
        fake = FakeCoordinatorClient()
        node_rec = store.get_node("m5-base")
        fake.list_nodes = lambda: [node_rec]  # type: ignore[method-assign]
        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

        assert cli.main(["nodes", "why", "m5-base"]) == 0
        why_txt = capsys.readouterr().out
        assert "external lock held for 3h12m by python3.12 (orphaned fast-worker child)" in why_txt
        assert "holder_cwd_basename: fast-silicon" in why_txt
        assert "never auto-kills external processes" in why_txt

        assert cli.main(["nodes", "why", "m5-base", "--json"]) == 0
        why_json = json.loads(capsys.readouterr().out)
        assert why_json["blocked_by_external_lock"] is True
        assert why_json["external_flock_holder_age_sec"] == 11520.0
        assert why_json["external_flock_holder_ownership"] == "orphaned fast-worker child"
        assert why_json["external_flock_holder_cwd"] == "fast-silicon"

        captured_updates: list[dict[str, Any]] = []
        fake.update_node = lambda nid, upd: (  # type: ignore[method-assign]
            captured_updates.append(dict(upd))
            or NodeRecord(node_id=nid, caps=NodeCapabilities(), config=NodeConfig(external_lock_warn_sec=float(upd["external_lock_warn_sec"])))
        )
        assert cli.main(["nodes", "set", "m5-base", "--external-lock-warn-sec", "900", "--json"]) == 0
        set_json = json.loads(capsys.readouterr().out)
        assert captured_updates[-1] == {"external_lock_warn_sec": 900.0}
        assert set_json["config"]["external_lock_warn_sec"] == 900.0
    finally:
        store.close()


def test_cli_code_fingerprint_warning_and_restart_reexec_fs_bj2o(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-bj2o: CLI shows/hides stale-daemon warning accurately, renders CODE column, and serve re-execs after restart --when-idle preserving queued jobs."""
    import threading
    import time

    from fast_worker import cli
    from fast_worker.client import HttpCoordinatorClient
    from fast_worker.models import (
        BurdenState,
        JobSpec,
        JobState,
        NodeCapabilities,
        NodeRecord,
        NodeTelemetry,
        Profile,
        compute_code_fingerprint,
    )
    from fast_worker.protocol import ClusterStatus

    live_fp = compute_code_fingerprint()
    old_fp = "0.1.0+deadbeef0000"

    # 1. Matching fingerprint -> NO warning; Nodes table includes CODE column.
    fake = FakeCoordinatorClient()
    node_match = NodeRecord(
        node_id="m4-pro",
        caps=NodeCapabilities(chip_family="M4 Pro", code_fingerprint=live_fp),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
        status="online",
    )
    fake.status = lambda **_kw: ClusterStatus(  # type: ignore[method-assign]
        nodes=[node_match],
        queues=[],
        jobs=[],
        server_time=100.0,
        coordinator_code_fingerprint=live_fp,
    )
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    assert cli.main(["status"]) == 0
    cap_match = capsys.readouterr()
    assert "CODE" in cap_match.out
    assert live_fp.split("+")[1][:8] in cap_match.out
    assert "daemon running older fast-worker code" not in cap_match.err

    # 2. Mismatched coordinator/node fingerprint -> single-line warning on stderr.
    node_old = NodeRecord(
        node_id="m5-base",
        caps=NodeCapabilities(chip_family="M5", code_fingerprint=old_fp),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0),
        status="online",
    )
    fake.status = lambda **_kw: ClusterStatus(  # type: ignore[method-assign]
        nodes=[node_old],
        queues=[],
        jobs=[],
        server_time=100.0,
        coordinator_code_fingerprint=old_fp,
    )
    assert cli.main(["status"]) == 0
    cap_old = capsys.readouterr()
    assert "deadbeef" in cap_old.out
    assert "daemon running older fast-worker code" in cap_old.err
    assert "fast-worker restart --when-idle" in cap_old.err
    assert len(cap_old.err.strip().splitlines()) == 1

    # 3. End-to-end _cmd_serve + CLI 'restart --when-idle': waits for a running job, re-execs via stubbed _reexec_process, queued job survives!
    monkeypatch.undo()
    reexec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        cli,
        "_reexec_process",
        lambda exe, argv, env: reexec_calls.append((exe, list(argv), dict(env))),
    )
    state_dir = tmp_path / "serve_restart"
    serve_rc: list[int] = []

    def _run_serve() -> None:
        rc = cli.main(
            [
                "serve",
                "--state-dir",
                str(state_dir),
                "--bind",
                "127.0.0.1",
                "--port",
                "0",
            ]
        )
        serve_rc.append(rc)

    t_serve = threading.Thread(target=_run_serve, daemon=True)
    t_serve.start()

    # Wait for daemon.json to appear.
    daemon_json = state_dir / "daemon.json"
    deadline = time.monotonic() + 5.0
    while not daemon_json.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert daemon_json.exists()
    info = json.loads(daemon_json.read_text(encoding="utf-8"))
    tok = Path(info["token_path"]).read_text(encoding="utf-8").strip()
    http_client = HttpCoordinatorClient(info["url"], tok)

    # Register fake worker, submit running job + queued job.
    http_client.register_node(
        "m4-pro",
        NodeCapabilities(chip_family="M4 Pro", gpu_cores=20, mem_gb=48.0, code_fingerprint=live_fp),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
    )
    j_run = http_client.submit_job(JobSpec.from_profile(Profile.GPU, ["python", "active.py"]))
    j_queued = http_client.submit_job(JobSpec.from_profile(Profile.GPU, ["python", "queued.py"]))
    claim = http_client.claim_job("m4-pro", lease_ttl_sec=60.0)
    assert claim.job is not None and claim.job.job_id == j_run.job_id

    # Invoke CLI 'restart --when-idle' in background thread while j_run is running.
    restart_rc: list[int] = []

    def _run_restart_cli() -> None:
        restart_rc.append(
            cli.main(
                [
                    "restart",
                    "--when-idle",
                    "--timeout",
                    "5",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                ]
            )
        )

    t_cli = threading.Thread(target=_run_restart_cli, daemon=True)
    t_cli.start()

    # Give restart CLI a brief moment to enter draining wait; must NOT have re-execed yet!
    time.sleep(0.15)
    assert reexec_calls == []
    assert t_serve.is_alive()

    # Finish running job -> CLI restart succeeds and serve cleanly shuts down & calls _reexec_process!
    http_client.complete_job(
        j_run.job_id,
        "m4-pro",
        claim.job.fencing_token,
        state=JobState.SUCCEEDED,
        exit_code=0,
    )
    t_cli.join(timeout=5.0)
    t_serve.join(timeout=5.0)
    assert restart_rc == [0]
    assert serve_rc == [0]
    assert len(reexec_calls) == 1

    # Verify queued job survived in queue.db!
    from fast_worker.store import StateStore

    store_check = StateStore(state_dir / "queue.db")
    try:
        surviving = store_check.get_job(j_queued.job_id)
        assert surviving.state == JobState.QUEUED
        assert surviving.spec.cmd == ["python", "queued.py"]
    finally:
        store_check.close()


def test_cli_owner_identity_owners_set_and_manual_preempt_fs_yard(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-yard: --owner & env default, OWNER column in status, owners set/list, and manual preempt --requeue with confirmation & audit note."""
    from fast_worker import cli
    from fast_worker.models import JobState, OwnerConfig
    from fast_worker.protocol import ClusterStatus

    fake = FakeCoordinatorClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    # 1. Default owner from FAST_WORKER_OWNER env var (sanitized), plus --preemptible flag.
    monkeypatch.setenv("FAST_WORKER_OWNER", "agent@mybox.local")
    assert cli.main(["submit", "--profile", "gpu", "--preemptible", "--", "python", "train.py"]) == 0
    capsys.readouterr()
    j1 = next(iter(fake.jobs.values()))
    assert j1.spec.owner == "agent"
    assert j1.spec.preemptible is True

    # Explicit --owner overrides env var and appears in status Jobs OWNER column.
    assert cli.main(["submit", "--profile", "gpu", "--owner", "conv-42", "--", "python", "probe.py"]) == 0
    capsys.readouterr()
    j2 = [j for j in fake.jobs.values() if j.job_id != j1.job_id][0]
    assert j2.spec.owner == "conv-42"

    fake.status = lambda **_kw: ClusterStatus(nodes=[], queues=[], jobs=[j1, j2], server_time=100.0)  # type: ignore[method-assign]
    assert cli.main(["status"]) == 0
    st_out = capsys.readouterr().out
    assert "OWNER" in st_out
    assert "conv-42" in st_out

    # 2. owners set & owners list CLI.
    owners_db: dict[str, OwnerConfig] = {}

    def _upd_owner(owner: str, updates: dict[str, Any]) -> OwnerConfig:
        cur = owners_db.get(owner, OwnerConfig(owner=owner))
        if "priority_offset" in updates:
            cur.priority_offset = int(updates["priority_offset"])
        if "weight" in updates:
            cur.weight = float(updates["weight"])
        owners_db[owner] = cur
        return cur

    fake.update_owner = _upd_owner  # type: ignore[method-assign]
    fake.list_owners = lambda: list(owners_db.values())  # type: ignore[method-assign]

    assert cli.main(["owners", "set", "conv-42", "--priority-offset", "-5", "--weight", "2.5", "--json"]) == 0
    o_json = json.loads(capsys.readouterr().out)
    assert o_json["owner"] == "conv-42"
    assert o_json["priority_offset"] == -5
    assert o_json["weight"] == 2.5

    assert cli.main(["owners", "list"]) == 0
    ol_out = capsys.readouterr().out
    assert "conv-42" in ol_out and "-5" in ol_out and "2.5" in ol_out

    # 3. manual preempt --requeue requires --yes in non-interactive mode and records audit note.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert cli.main(["preempt", j1.job_id, "--requeue"]) == 2
    assert "--yes" in capsys.readouterr().err

    preempt_calls: list[tuple[str, bool, str | None]] = []

    def _preempt(jid: str, *, requeue: bool = True, reason: str | None = None) -> JobRecord:
        preempt_calls.append((jid, requeue, reason))
        rec = fake.jobs[jid]
        rec.state = JobState.RUNNING
        rec.preempt_requested = True
        rec.preempted_by = reason
        return rec

    fake.preempt_job = _preempt  # type: ignore[method-assign]
    assert (
        cli.main(
            [
                "preempt",
                j1.job_id,
                "--requeue",
                "--yes",
                "--note",
                "urgent interactive probe",
                "--json",
            ]
        )
        == 0
    )
    p_json = json.loads(capsys.readouterr().out)
    assert preempt_calls == [(j1.job_id, True, "preempted_by:operator (urgent interactive probe)")]
    assert p_json["preempt_requested"] is True
    assert p_json["preempted_by"] == "preempted_by:operator (urgent interactive probe)"


def test_cli_status_renders_pending_restart_when_idle_banner_fs_d0qz() -> None:
    """fs-d0qz: _format_status_text renders a clear banner during restart drain and omits it once clear."""
    from fast_worker.protocol import ClusterStatus

    st_pending = ClusterStatus(
        nodes=[],
        queues=[],
        jobs=[],
        rankings=[
            {
                "job_id": "job-q1",
                "queue": "cpu",
                "summary": (
                    "prio=0 aged_est=60.0s (est=60s, waited=10s, jumps=0/4); "
                    "paused=coordinator_draining_for_restart(waiting_on=job-run1, timeout_rem=120s) "
                    "(would_admit=m5-node, score=100.0)"
                ),
            }
        ],
        server_time=1000.0,
        pending_restart_when_idle=True,
        restart_remaining_timeout_sec=120.5,
        restart_waiting_job_ids=["job-run1"],
    )
    rt = ClusterStatus.from_dict(st_pending.to_dict())
    assert rt.pending_restart_when_idle is True
    assert rt.restart_remaining_timeout_sec == pytest.approx(120.5)
    assert rt.restart_waiting_job_ids == ["job-run1"]

    txt_pending = cli._format_status_text(rt, include_why=True)
    assert "Coordinator Notice: pending restart --when-idle" in txt_pending
    assert "new dispatches paused" in txt_pending
    assert "job-run1" in txt_pending
    assert "120.5s" in txt_pending
    assert "coordinator_draining_for_restart" in txt_pending

    st_clear = ClusterStatus(
        nodes=[],
        queues=[],
        jobs=[],
        rankings=[
            {
                "job_id": "job-q1",
                "queue": "cpu",
                "summary": "prio=0 aged_est=60.0s (est=60s, waited=10s, jumps=0/4); best_node=m5-node (score=100.0)",
            }
        ],
        server_time=1010.0,
        pending_restart_when_idle=False,
    )
    txt_clear = cli._format_status_text(st_clear, include_why=True)
    assert "pending restart --when-idle" not in txt_clear
    assert "best_node=m5-node" in txt_clear


def test_bundle_default_excludes_gitignore_and_bundle_include_override_fs_k3cv(
    tmp_path: Path,
) -> None:
    """fs-k3cv: artifacts/.pytest_cache/.mypy_cache and .gitignore entries are excluded by default and overridable via --bundle-include."""
    assert "artifacts" in DEFAULT_BUNDLE_EXCLUDES
    assert ".pytest_cache" in DEFAULT_BUNDLE_EXCLUDES
    assert ".mypy_cache" in DEFAULT_BUNDLE_EXCLUDES

    src = tmp_path / "repo"
    src.mkdir()
    (src / ".gitignore").write_text(
        "# comment\n"
        "local_out/\n"
        "!local_out/keep.txt\n"
        "*.log\n",
        encoding="utf-8",
    )
    (src / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (src / "debug.log").write_text("verbose log\n", encoding="utf-8")
    for dname, fname in (
        ("artifacts", "report.json"),
        (".pytest_cache", "lastfailed"),
        (".mypy_cache", "state.json"),
        ("local_out", "dump.txt"),
    ):
        d = src / dname
        d.mkdir()
        (d / fname).write_text("generated\n", encoding="utf-8")
    (src / "local_out" / "keep.txt").write_text("negated keep\n", encoding="utf-8")
    (src / "artifacts" / "secret.json").write_text("do not pack\n", encoding="utf-8")
    (src / "artifacts" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (src / ".venv").mkdir()
    (src / ".venv" / "site.py").write_text("venv\n", encoding="utf-8")

    # 1. Default bundle excludes artifacts/, .pytest_cache/, .mypy_cache/, local_out/dump.txt, *.log,
    #    while keeping main.py and respecting .gitignore negation (!local_out/keep.txt).
    data_def, _ = pack_bundle(src)
    out_def = tmp_path / "out_def"
    unpack_bundle(data_def, out_def)
    assert (out_def / "main.py").exists()
    assert (out_def / "local_out" / "keep.txt").exists()
    assert not (out_def / "artifacts").exists()
    assert not (out_def / ".pytest_cache").exists()
    assert not (out_def / ".mypy_cache").exists()
    assert not (out_def / "local_out" / "dump.txt").exists()
    assert not (out_def / "debug.log").exists()
    assert not (out_def / ".venv").exists()

    # 2. Broad --bundle-include '*.py' must NOT pull in artifacts/ or .venv/ Python files.
    data_py, _ = pack_bundle(src, include_globs=("*.py",))
    out_py = tmp_path / "out_py"
    unpack_bundle(data_py, out_py)
    assert (out_py / "main.py").exists()
    assert not (out_py / "artifacts" / "helper.py").exists()
    assert not (out_py / ".venv" / "site.py").exists()

    # 3. Explicit --bundle-include overrides default & .gitignore exclusions (and explicit --bundle-exclude still wins).
    data_inc, _ = pack_bundle(
        src,
        include_globs=("main.py", "artifacts/**", ".pytest_cache/**", "local_out/dump.txt"),
        exclude_globs=("artifacts/secret.json",),
    )
    out_inc = tmp_path / "out_inc"
    unpack_bundle(data_inc, out_inc)
    assert (out_inc / "main.py").exists()
    assert (out_inc / "artifacts" / "report.json").exists()
    assert (out_inc / "artifacts" / "helper.py").exists()
    assert not (out_inc / "artifacts" / "secret.json").exists()
    assert (out_inc / ".pytest_cache" / "lastfailed").exists()
    assert (out_inc / "local_out" / "dump.txt").exists()


def test_bundle_oversize_reports_top3_offenders_and_exclude_hint_fs_k3cv(
    tmp_path: Path,
) -> None:
    """fs-k3cv: uncompressed and compressed BundleTooLargeError list top-3 offending dirs/files and --bundle-exclude hint."""
    src_uncomp = tmp_path / "oversize_uncomp"
    src_uncomp.mkdir()
    (src_uncomp / "zeta_huge").mkdir()
    (src_uncomp / "zeta_huge" / "a.txt").write_bytes(b"A" * 50_000)
    (src_uncomp / "alpha_big").mkdir()
    (src_uncomp / "alpha_big" / "b.txt").write_bytes(b"B" * 30_000)
    (src_uncomp / "mid_file.txt").write_bytes(b"C" * 15_000)
    (src_uncomp / "tiny_dir").mkdir()
    (src_uncomp / "tiny_dir" / "d.txt").write_bytes(b"D" * 1_000)

    # Notice zeta_huge/ sorts LAST alphabetically; full-walk accounting must still rank it #1!
    with pytest.raises(BundleTooLargeError) as exc_uncomp:
        pack_bundle(src_uncomp, max_uncompressed_bytes=40_000)
    msg_u = str(exc_uncomp.value)
    assert "top offenders:" in msg_u
    top_u = msg_u.split("top offenders:", 1)[1]
    assert "zeta_huge/" in top_u and "50000 B" in top_u
    assert "alpha_big/" in top_u and "30000 B" in top_u
    assert "mid_file.txt" in top_u and "15000 B" in top_u
    assert "tiny_dir/" not in top_u
    assert top_u.index("zeta_huge/") < top_u.index("alpha_big/") < top_u.index("mid_file.txt")
    assert "--bundle-exclude 'zeta_huge/'" in msg_u

    # Compressed cap exceeded with incompressible payloads across 4 buckets.
    src_comp = tmp_path / "oversize_comp"
    src_comp.mkdir()
    (src_comp / "research").mkdir()
    (src_comp / "research" / "blob1.dat").write_bytes(os.urandom(12_000))
    (src_comp / "datasets").mkdir()
    (src_comp / "datasets" / "blob2.dat").write_bytes(os.urandom(8_000))
    (src_comp / "weights.dat").write_bytes(os.urandom(4_000))
    (src_comp / "small_dir").mkdir()
    (src_comp / "small_dir" / "s.dat").write_bytes(os.urandom(500))

    with pytest.raises(BundleTooLargeError) as exc_comp:
        pack_bundle(src_comp, max_compressed_bytes=10_000)
    msg_c = str(exc_comp.value)
    assert "top offenders:" in msg_c
    assert "research/" in msg_c and "12000 B" in msg_c
    assert "datasets/" in msg_c and "8000 B" in msg_c
    assert "weights.dat" in msg_c and "4000 B" in msg_c
    assert "small_dir/" not in msg_c
    assert "--bundle-exclude 'research/'" in msg_c


def test_cli_run_and_wait_fail_loud_diagnostics_fs_sm9y(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify _cmd_run prints stderr diagnostic on non-child-exit failure and _cmd_wait shows failure_reason (fs-sm9y)."""
    fake = FakeCoordinatorClient()

    # 1. _cmd_run with pre-launch launch_error (exit_code=None) prints [fast-worker] diagnostic to stderr.
    def _submit_launch_err(spec: JobSpec) -> JobRecord:
        rec = JobRecord(
            job_id="j-launch-err",
            spec=spec,
            state=JobState.FAILED,
            exit_code=None,
            node_id="m5-node",
            failure_reason="launch_error:FileNotFoundError:[Errno 2] No such file or directory: '/no/such/bin'",
        )
        fake.jobs[rec.job_id] = rec
        return rec

    monkeypatch.setattr(fake, "submit_job", _submit_launch_err)
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)

    rc = cli.main(["run", "--no-logs", "--", "/no/such/bin"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "[fast-worker]" in captured.err
    assert "j-launch-err" in captured.err
    assert "launch_error:FileNotFoundError" in captured.err

    # 2. _cmd_run on normal non-zero child exit does NOT emit spurious non-child-exit stderr line.
    def _submit_child_rc2(spec: JobSpec) -> JobRecord:
        rec = JobRecord(
            job_id="j-child-rc2",
            spec=spec,
            state=JobState.FAILED,
            exit_code=2,
            node_id="m5-node",
            failure_reason="exit_code:2",
        )
        fake.jobs[rec.job_id] = rec
        return rec

    monkeypatch.setattr(fake, "submit_job", _submit_child_rc2)
    rc2 = cli.main(["run", "--no-logs", "--", "false"])
    captured2 = capsys.readouterr()
    assert rc2 == 2
    assert "j-child-rc2" not in captured2.err

    # 3. _cmd_wait prints failure_reason in stdout table AND stderr summary for failed jobs.
    fake.jobs["j-sync-err"] = JobRecord(
        job_id="j-sync-err",
        spec=JobSpec(cmd=[".venv/bin/python", "run.py"]),
        state=JobState.FAILED,
        exit_code=None,
        node_id="m5-node",
        failure_reason="sync_error:BundleSecurityError:bundle SHA-256 mismatch",
    )
    rc_wait = cli.main(["wait", "j-sync-err", "--poll-interval", "0.01"])
    cap_wait = capsys.readouterr()
    assert rc_wait == 1
    assert "REASON" in cap_wait.out
    assert "sync_error:BundleSecurityError" in cap_wait.out
    assert "[fast-worker]" in cap_wait.err
    assert "sync_error:BundleSecurityError" in cap_wait.err


def test_resolve_bundle_execution_python_modes_and_env_fs_sm9y(tmp_path: Path) -> None:
    """Verify resolve_bundle_execution across all python_mode variants and no-op guards (fs-sm9y)."""
    from fast_worker.sync import resolve_bundle_execution

    base_repo = tmp_path / "base_repo"
    (base_repo / ".venv" / "bin").mkdir(parents=True)
    venv_py = base_repo / ".venv" / "bin" / "python"
    venv_py.symlink_to(sys.executable)
    (base_repo / "artifacts").mkdir()

    workdir = tmp_path / "bundle_wd"
    pkg_a_src = workdir / "packages" / "pkg-a" / "src"
    pkg_b_src = workdir / "packages" / "pkg-b" / "src"
    pkg_a_src.mkdir(parents=True)
    pkg_b_src.mkdir(parents=True)

    # 1. auto: resolves missing .venv/bin/python to base_repo/.venv/bin/python (preserving symlink!),
    #    prepends sorted packages/*/src to PYTHONPATH, and defaults FAST_ARTIFACTS_ROOT.
    cmd_auto, env_auto = resolve_bundle_execution(
        [".venv/bin/python", "-m", "pytest"],
        {"PYTHONPATH": "/existing/path"},
        workdir=workdir,
        sync_mode="bundle",
        python_mode="auto",
        base_repo_dir=base_repo,
    )
    assert cmd_auto == [str(venv_py), "-m", "pytest"]
    assert env_auto["PYTHONPATH"].split(os.pathsep) == [
        str(pkg_a_src),
        str(pkg_b_src),
        "/existing/path",
    ]
    assert env_auto["FAST_ARTIFACTS_ROOT"] == str(base_repo / "artifacts")

    # 2. Explicit FAST_ARTIFACTS_ROOT is never clobbered.
    _, env_keep_art = resolve_bundle_execution(
        [".venv/bin/python", "x.py"],
        {"FAST_ARTIFACTS_ROOT": "/custom/artifacts"},
        workdir=workdir,
        sync_mode="bundle",
        python_mode="auto",
        base_repo_dir=base_repo,
    )
    assert env_keep_art["FAST_ARTIFACTS_ROOT"] == "/custom/artifacts"

    # 3. auto without base_repo_dir falls back to sys.executable (current_python).
    cmd_fb, _ = resolve_bundle_execution(
        [".venv/bin/python", "x.py"],
        {},
        workdir=workdir,
        sync_mode="bundle",
        python_mode="auto",
        base_repo_dir=None,
        current_python=sys.executable,
    )
    assert cmd_fb == [sys.executable, "x.py"]

    # 4. inherit prefers current_python over base_repo/.venv/bin/python.
    cmd_inh, _ = resolve_bundle_execution(
        [".venv/bin/python", "x.py"],
        {},
        workdir=workdir,
        sync_mode="bundle",
        python_mode="inherit",
        base_repo_dir=base_repo,
        current_python=sys.executable,
    )
    assert cmd_inh == [sys.executable, "x.py"]

    # 5. python_mode='none' and sync_mode='none' preserve raw argv & env completely unchanged.
    raw_cmd = [".venv/bin/python", "x.py"]
    raw_env = {"FOO": "bar"}
    assert resolve_bundle_execution(
        raw_cmd, raw_env, workdir=workdir, sync_mode="bundle", python_mode="none", base_repo_dir=base_repo
    ) == (raw_cmd, raw_env)
    assert resolve_bundle_execution(
        raw_cmd, raw_env, workdir=workdir, sync_mode="none", python_mode="auto", base_repo_dir=base_repo
    ) == (raw_cmd, raw_env)


def test_headroom_bench_external_agx_conditional_eta_and_recovery_fs_5f9q(tmp_path: Path) -> None:
    """fs-5f9q: sustained external GPU use with zero named contenders marks start ETA conditional and explains the 5% threshold."""
    from fast_worker import cli
    from fast_worker.models import (
        BurdenState,
        JobSpec,
        JobState,
        NodeCapabilities,
        NodeTelemetry,
        Profile,
        QuiesceMode,
    )
    from fast_worker.protocol import ClusterStatus
    from fast_worker.store import StateStore

    m4_caps = NodeCapabilities(
        os="Darwin",
        arch="arm64",
        chip_family="M4 Pro",
        gpu_family="Apple9",
        mem_gb=48.0,
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        gpu_cores=20,
        ane_cores=16,
    )
    m5_caps = NodeCapabilities(
        os="Darwin",
        arch="arm64",
        chip_family="M5",
        gpu_family="Apple10",
        mem_gb=24.0,
        cpu_cores=10,
        perf_cores=4,
        eff_cores=6,
        gpu_cores=10,
        ane_cores=16,
    )

    store = StateStore(tmp_path / "fs_5f9q.db")
    try:
        # Sample 1: sustained 25% total GPU use, zero named contenders, no managed GPU job running.
        store.register_node(
            "m4-pro",
            m4_caps,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=32.0,
                idle_cpu_cores=12.0,
                active_gpu_slots=0,
                agx_util_pct=25.0,
                external_contenders=0,
                external_contender_summary=None,
                sampled_at=100.0,
            ),
            now=100.0,
        )
        bench_spec = JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            est_sec=120.0,
            label="headroom-bench",
        )
        assert bench_spec.quiesce == QuiesceMode.HEADROOM
        store.submit_job(bench_spec, job_id="bench-1", now=100.0)

        # Admission is genuinely blocked on external GPU activity above the 5% threshold.
        assert store.claim_next_job("m4-pro", now=101.0).job is None

        st_busy = store.build_cluster_status(include_why=True, now=105.0)
        rt_busy = ClusterStatus.from_dict(st_busy.to_dict())
        assert rt_busy.etas["bench-1"] == {
            "start_eta_sec": 0.0,
            "done_eta_sec": 120.0,
            "overrun_sec": 0.0,
            "external_agx_util_pct": 25.0,
            "external_agx_threshold_pct": 5.0,
        }

        rendered_plain = cli._format_status_text(rt_busy, include_why=False)
        assert "start~? (waiting for GPU<5%, now 25.0%) / run~2m" in rendered_plain
        assert "start~+0s" not in rendered_plain

        rendered_why = cli._format_status_text(rt_busy, include_why=True)
        assert "start~? (waiting for GPU<5%, now 25.0%) / run~2m" in rendered_why
        assert (
            "m4-pro: external_agx_util=25.0% "
            "(total GPU use >=5% threshold, no named external contender)"
        ) in rendered_why
        assert "external_agx_busy(25.0%>=5.0%)" in rendered_why

        # A second queued headroom benchmark behind bench-1 preserves its conditional queue offset.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench2.py"],
                est_sec=180.0,
                label="headroom-bench-2",
            ),
            job_id="bench-2",
            now=106.0,
        )
        st_two = store.build_cluster_status(include_why=False, now=107.0)
        rendered_two = cli._format_status_text(st_two, include_why=False)
        assert "start~? (waiting for GPU<5%, now 25.0%) / run~2m" in rendered_two
        assert "start~? (+2m after GPU<5%, now 25.0%) / run~3m" in rendered_two
        store.cancel_job("bench-2", now=108.0)

        # A strict benchmark also gets conditional ETA when blocked on external GPU use.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict.py"],
                quiesce="strict",
                est_sec=90.0,
                priority=-1,
                label="strict-bench",
            ),
            job_id="bench-strict",
            now=109.0,
        )
        st_strict = store.build_cluster_status(include_why=False, now=110.0)
        assert st_strict.etas["bench-strict"]["external_agx_util_pct"] == 25.0
        assert st_strict.etas["bench-strict"]["external_agx_threshold_pct"] == 5.0
        assert (
            "start~? (waiting for GPU<5%, now 25.0%) / run~1.5m"
            in cli._format_status_text(st_strict, include_why=False)
        )
        store.cancel_job("bench-strict", now=111.0)

        # Adding an idle M5 node unblocks unpinned bench-1 (ordinary ETA), while an M4-pinned
        # headroom benchmark stays conditional because all capable nodes are above 5% GPU use.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench_m4.py"],
                est_sec=60.0,
                require={"chip": "M4 Pro"},
                label="m4-pinned-bench",
            ),
            job_id="bench-m4",
            now=112.0,
        )
        store.register_node(
            "m5-base",
            m5_caps,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=18.0,
                idle_cpu_cores=8.0,
                active_gpu_slots=0,
                agx_util_pct=1.0,
                external_contenders=0,
                sampled_at=113.0,
            ),
            now=113.0,
        )
        st_multi = store.build_cluster_status(include_why=False, now=114.0)
        assert "external_agx_util_pct" not in st_multi.etas["bench-1"]
        assert st_multi.etas["bench-m4"]["external_agx_util_pct"] == 25.0
        assert st_multi.etas["bench-m4"]["external_agx_threshold_pct"] == 5.0
        store.cancel_job("bench-m4", now=115.0)
        store.update_node_config("m5-base", {"drain": True}, now=116.0)

        # Sample 2: GPU utilization drops below the 5% threshold -> restores ordinary queue estimate.
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=32.0,
                idle_cpu_cores=12.0,
                active_gpu_slots=0,
                agx_util_pct=2.0,
                external_contenders=0,
                external_contender_summary=None,
                sampled_at=120.0,
            ),
            now=120.0,
        )
        st_clear = store.build_cluster_status(include_why=True, now=121.0)
        assert st_clear.etas["bench-1"] == {
            "start_eta_sec": 0.0,
            "done_eta_sec": 120.0,
            "overrun_sec": 0.0,
        }
        rendered_clear = cli._format_status_text(st_clear, include_why=True)
        assert "start~+0s / done~+2m" in rendered_clear
        assert "start~?" not in rendered_clear
        assert "external_agx_util=" not in rendered_clear
        assert "best_node=m4-pro" in rendered_clear

        # Claiming bench-1 starts it cleanly; once a managed GPU job is running (even at 85% GPU),
        # a newly queued headroom benchmark shows the ordinary managed queue ETA, not external GPU wait.
        claimed = store.claim_next_job("m4-pro", now=122.0)
        assert claimed.job is not None and claimed.job.job_id == "bench-1"
        assert claimed.job.state == JobState.RUNNING
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=24.0,
                idle_cpu_cores=10.0,
                active_jobs=1,
                active_gpu_slots=1,
                agx_util_pct=85.0,
                external_contenders=0,
                sampled_at=142.0,
            ),
            now=142.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench_after.py"],
                est_sec=60.0,
                label="bench-after-managed",
            ),
            job_id="bench-after",
            now=142.0,
        )
        st_managed = store.build_cluster_status(include_why=False, now=142.0)
        assert st_managed.etas["bench-after"] == {
            "start_eta_sec": 100.0,
            "done_eta_sec": 160.0,
            "overrun_sec": 0.0,
        }
        rendered_managed = cli._format_status_text(st_managed, include_why=False)
        assert "start~+1.7m / done~+2.7m" in rendered_managed
        assert "start~?" not in rendered_managed
    finally:
        store.close()

















