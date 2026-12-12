"""Durable batch bridge against an authenticated loopback coordinator, no hardware."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_shared.batch_worker import (
    RecoveryPending, WorkerRecovery, cancel_recovered, child_identity, cleanup_worker,
)
from fast_shared.worker_bridge import BatchChunkTarget, FastWorkerBatchExecutor
from fast_worker.agent import _ActiveJob
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.models import NodeCapabilities


class Recorder:
    def __init__(self, log):
        with open(log, "a") as handle:
            handle.write("load\n")

    def generate_batch(self, prompts):
        return SimpleNamespace(items=[SimpleNamespace(text=p) for p in prompts])


@pytest.fixture
def case(tmp_path):
    with CoordinatorServer(CoordinatorConfig(state_dir=tmp_path, port=0)) as server:
        server.set_local_node_id("node")
        http = HttpCoordinatorClient(server.url, server.token)
        http.register_node("node", NodeCapabilities())
        client = Mock(wraps=http, base_url=http.base_url)
        executor = FastWorkerBatchExecutor(
            client_override=client, state_dir=tmp_path, poll_interval_sec=0.02,
        )
        records = []
        recovery = WorkerRecovery(
            lambda: dict(records[-1]) if records else None, Mock(side_effect=records.append),
            threading.Event(), int(time.time()) + 60,
        )
        log = tmp_path / "loads"
        target = BatchChunkTarget(f"{__name__}:Recorder", {"log": str(log)}, profile="cpu", approx_ram_gb=1)
        cancel = threading.Event()

        def run():
            return executor.run_chunk(
                batch_id="batch1", model_id="m1", target=target, work_dir=tmp_path,
                chunk_payload={"kind": "chat", "factory": target.factory,
                               "factory_kwargs": target.factory_kwargs, "prompts": ["ok"]},
                cancel_event=cancel, recovery=recovery,
            )

        yield SimpleNamespace(**locals())


def _claim(c):
    job = c.http.claim_job("node").job
    assert job and job.cmd[0] == (".venv/bin/python" if job.spec.bundle_id else sys.executable)
    return job


def _finish(c, job):
    env = dict(os.environ, FAST_WORKER_JOB_ID=job.job_id, FAST_WORKER_NODE_ID=job.node_id,
               PYTHONPATH=str(Path(__file__).parent))
    env.pop("FAST_WORKER_FENCING_TOKEN", None)  # Legacy worker
    subprocess.run(job.cmd, env=env, check=True, timeout=25)
    c.http.complete_job(job.job_id, job.node_id, job.fencing_token, state="succeeded", exit_code=0)


def test_lost_reply_completed_before_lookup_and_reopen(case):
    c = case

    def lost(spec):
        assert c.records[-1]["phase"] == "submitting"
        assert spec.dedupe_key == c.records[-1]["tag"] and len(spec.dedupe_key) <= 64
        c.http.submit_job_result(spec)
        _finish(c, _claim(c))
        raise ConnectionError

    c.client.submit_job_result.side_effect = lost
    assert c.run()["items"][0]["text"] == "ok"
    state = c.recovery.load()
    c.client.list_jobs.assert_called_once_with(tag=state["tag"], include_terminal=True, limit=2)
    assert state["phase"] == "terminal" and state["lease_token"] == 1
    assert state["deduplicated"] is None
    c.http.gc(older_than_sec=0.0)
    assert c.run()["items"][0]["text"] == "ok"
    assert c.log.read_text() == "load\n"
    assert Path(state["input"]).exists() and Path(state["output"]).exists()
    cleanup_worker(state)
    cleanup_worker(state)
    assert not Path(state["input"]).exists() and not Path(state["output"]).exists()


def _interrupt(c):
    def accepted(spec):
        result = c.http.submit_job_result(spec)
        c.recovery.shutdown.set()
        return result

    c.client.submit_job_result.side_effect = accepted
    with pytest.raises(RecoveryPending):
        c.run()
    c.recovery.shutdown.clear()
    state = c.recovery.load()
    assert state["phase"] == "attached" and state["deduplicated"] is False
    c.client.cancel_job.assert_not_called()
    cleanup_worker(state)
    assert state["bundle_id"] if state["remote"] else Path(state["input"]).exists()
    return state


def test_active_reattach_cancel_waits_for_exit(case):
    c = case
    state = _interrupt(c)
    job = _claim(c)
    checks = []

    def poll(jid):
        current = c.http.get_job(jid)
        if current.cancel_requested and current.state == "running":
            checks.append(jid)
            assert c.recovery.load()["phase"] == "attached"
            assert Path(state["input"]).exists()
            c.http.complete_job(jid, "node", job.fencing_token, state="cancelled")
        return current

    c.client.get_job.side_effect = poll
    cancel_recovered(c.executor, c.recovery)
    assert checks == [job.job_id]
    assert c.recovery.load()["status"] == "cancelled"
    assert c.client.submit_job_result.call_count == c.client.cancel_job.call_count == 1


def test_queued_cancellation_without_execution(case):
    c = case
    _interrupt(c)
    c.cancel.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        c.run()
    assert c.recovery.load()["status"] == "cancelled" and not c.log.exists()


@pytest.mark.parametrize("scenario", ["pruned", "ambiguous", "mismatch"])
def test_unresolved_submission_never_replays_or_cleans(case, scenario):
    c = case

    def lost(spec):
        job = c.http.submit_job(spec)
        if scenario == "pruned":
            c.http.cancel_job(job.job_id)
            c.http.gc(older_than_sec=0.0)
        elif scenario == "ambiguous":
            c.http.cancel_job(job.job_id)
            c.http.submit_job(spec)
        else:
            job.spec.cmd[0] = "wrong"
            c.client.list_jobs.return_value = [job]
        raise ConnectionError

    c.client.submit_job_result.side_effect = lost
    for _ in range(2):
        with pytest.raises(RecoveryPending):
            c.run()
        state = c.recovery.load()
        cleanup_worker(state)
        assert state["phase"] == "submitting" and Path(state["input"]).exists()
    assert c.client.submit_job_result.call_count == 1


@pytest.mark.parametrize("scenario", ["lease_lost", "reclaim", "missing", "stale"])
def test_reject_uncertain_artifacts(case, scenario):
    c = case
    state = _interrupt(c)
    job = _claim(c)
    if scenario == "lease_lost":
        c.http.complete_job(job.job_id, "node", job.fencing_token, state="lease_lost")
        with pytest.raises(RecoveryPending):
            c.run()
        assert c.recovery.load()["phase"] == "attached"
        return
    if scenario == "reclaim":
        c.http.release_job(job.job_id, "node", job.fencing_token)
        job = _claim(c)
        assert job.attempts == 1 and job.fencing_token == 3
    if scenario == "stale":
        Path(state["output"]).write_text(json.dumps({"_worker": {"job_id": "other"}}))
    c.http.complete_job(job.job_id, "node", job.fencing_token, state="succeeded")
    with pytest.raises(RuntimeError, match="unique lease|missing|identity"):
        c.run()
    assert c.recovery.load()["phase"] == "terminal"
    assert c.client.submit_job_result.call_count == 1


def test_no_implicit_remote_upload_and_deadline_before_model(case):
    c = case
    c.server.set_local_node_id(None)
    with pytest.raises(RuntimeError, match="placement"):
        c.run()
    c.client.upload_bundle.assert_not_called()
    c.client.submit_job_result.assert_not_called()
    with pytest.raises(TimeoutError):
        child_identity({"_worker": {"deadline": time.time() - 1}})


def test_remote_download_interrupted_then_reopened_locally(case):
    c = case
    c.executor._is_remote_override = True
    state = _interrupt(c)
    job = _claim(c)
    assert job.spec.bundle_id and job.spec.sync_mode == "bundle"
    identity = {k: state[k] for k in ("tag", "deadline", "payload_sha256", "job_id")}
    data = json.dumps({"_worker": {**identity, "node_id": "node"}, "kind": "chat"}).encode()
    c.http.upload_artifact(job.job_id, "chunk_out.json", data, node_id="node", fencing_token=job.fencing_token)
    c.http.complete_job(job.job_id, "node", job.fencing_token, state="succeeded")
    c.client.download_artifact.side_effect = ConnectionError
    with pytest.raises(RecoveryPending):
        c.run()
    assert c.recovery.load()["phase"] == "attached"
    c.client.download_artifact.side_effect = None
    assert c.run() == {"kind": "chat"}
    c.http.gc(older_than_sec=0.0)
    assert c.run() == {"kind": "chat"}
    assert c.client.submit_job_result.call_count == c.client.upload_bundle.call_count == 1
    assert c.client.download_artifact.call_count == 2


def test_failure_to_save_job_id_uses_lookup_without_replay(case):
    c = case

    def accept_then_fail(spec):
        result = c.http.submit_job_result(spec)
        c.recovery.save.side_effect = OSError("full")
        return result

    c.client.submit_job_result.side_effect = accept_then_fail
    with pytest.raises(RecoveryPending):
        c.run()
    state = c.recovery.load()
    assert state["phase"] == "submitting" and state["job_id"] is None
    c.recovery.save.side_effect = c.records.append
    cancel_recovered(c.executor, c.recovery)
    assert c.recovery.load()["status"] == "cancelled"
    assert c.client.submit_job_result.call_count == c.client.list_jobs.call_count == 1


def test_operator_requeue_cannot_run_model_twice(case):
    c = case
    state = _interrupt(c)

    def run_claim(job):
        job.spec.env["FAST_WORKER_FENCING_TOKEN"] = "1"  # An override cannot bypass the active claim.
        env = {**os.environ, **_ActiveJob(job, job.fencing_token).child_env(job.node_id),
               "PYTHONPATH": str(Path(__file__).parent)}
        return subprocess.run(job.cmd, env=env, capture_output=True, text=True, timeout=25)

    first = _claim(c)
    assert not first.spec.preemptible
    assert run_claim(first).returncode == 0
    assert c.http.preempt_job(first.job_id, requeue=True).preempt_requested
    c.http.release_job(first.job_id, "node", first.fencing_token, reason="preempted_by:operator")
    second = _claim(c)
    assert second.fencing_token == 3 and second.attempts == 1
    refused = run_claim(second)
    assert refused.returncode != 0 and "reclaimed batch job" in refused.stderr
    assert c.log.read_text() == "load\n" and Path(state["output"]).exists()
    c.http.complete_job(second.job_id, "node", second.fencing_token, state="failed", exit_code=refused.returncode)
    with pytest.raises(RuntimeError, match="failed"):
        c.run()
    assert c.recovery.load()["lease_token"] == 3


@pytest.mark.parametrize("prior", [None, "batch_timeout", "batch_cancelled"])
def test_downtime_after_completion_does_not_count_toward_worker_timeout(case, prior):
    c = case
    _interrupt(c)
    job = _claim(c)
    _finish(c, job)
    timeout = time.time()
    assert c.http.get_job(job.job_id).finished_at < timeout < c.recovery.deadline
    c.records[-1].update(timeout_at=timeout, cancel_reason=prior)
    if prior:
        with pytest.raises(RuntimeError, match=prior):
            c.run()
    else:
        assert c.run()["items"][0]["text"] == "ok"
    assert c.log.read_text() == "load\n"
    c.client.cancel_job.assert_not_called()


@pytest.mark.parametrize("refusal", ["not_found", "unauthorized"])
def test_proven_submission_refusal_is_terminal(case, refusal):
    c = case
    if refusal == "not_found":
        c.executor._is_remote_override = True
        # A successful upload acknowledgement followed by a pruned bundle.
        c.client.upload_bundle.side_effect = lambda data, sha256: {"bundle_id": sha256}
    else:
        c.client.submit_job_result.side_effect = HttpCoordinatorClient(c.http.base_url, "invalid").submit_job_result
    for _ in range(2):
        with pytest.raises(RuntimeError, match=refusal):
            c.run()
    assert c.recovery.load()["phase"] == "terminal"
    c.client.list_jobs.assert_not_called()
    assert c.client.submit_job_result.call_count == 1 and not c.http.list_jobs()


def test_shutdown_during_poll_does_not_cancel_or_publish(case):
    c = case
    _interrupt(c)
    job = _claim(c)
    _finish(c, job)

    def stop(jid):
        c.recovery.shutdown.set()
        return c.http.get_job(jid)

    c.client.get_job.side_effect = stop
    with pytest.raises(RecoveryPending):
        c.run()
    assert c.recovery.load()["phase"] == "attached"
    c.client.cancel_job.assert_not_called()
    c.recovery.shutdown.clear()
    c.client.get_job.side_effect = None
    assert c.run()["items"][0]["text"] == "ok"


def test_legacy_worker_can_start_local_input_only_once(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.delenv("FAST_WORKER_FENCING_TOKEN", raising=False)
    monkeypatch.setenv("FAST_WORKER_JOB_ID", "test")
    monkeypatch.setenv("FAST_WORKER_NODE_ID", "local")
    ident = dict(tag="legacy", deadline=time.time() + 60, payload_sha256=hashlib.sha256(b"{}").hexdigest())
    source = tmp_path / "fw_chunk_in_legacy.json"
    assert child_identity({"_worker": ident}, source)["job_id"] == "test"
    with pytest.raises(RuntimeError, match="reclaimed"):
        child_identity({"_worker": ident}, source)
    with pytest.raises(RuntimeError, match="lease tokens"):
        child_identity({"_worker": ident}, tmp_path / "chunk_in.json")
    cleanup_worker(dict(phase="terminal", input=str(source), output="unused", tag="legacy"))
    assert not source.with_suffix(".started").exists()


@pytest.mark.parametrize("cancel", [True, False])
def test_priority_tune_does_not_break_recovery(case, cancel):
    c = case
    state = _interrupt(c)
    c.http.tune_job(state["job_id"], {"priority": -5})
    if cancel:
        cancel_recovered(c.executor, c.recovery)
        assert c.recovery.load()["status"] == "cancelled" and not c.log.exists()
    else:
        _finish(c, _claim(c))
        assert c.run()["items"][0]["text"] == "ok"
    assert c.client.submit_job_result.call_count == 1


@pytest.mark.parametrize("legacy", [True, False])
def test_release_before_launch_permits_one_execution(case, legacy):
    c = case
    state = _interrupt(c)
    first = _claim(c)
    c.http.release_job(first.job_id, "node", first.fencing_token, reason="external_flock_busy")
    job = _claim(c)
    assert job.fencing_token == 3
    if legacy:
        _finish(c, job)
    else:
        env = {**os.environ, **_ActiveJob(job, job.fencing_token).child_env(job.node_id),
               "PYTHONPATH": str(Path(__file__).parent)}
        subprocess.run(job.cmd, env=env, check=True, timeout=25)
        assert json.loads(Path(state["output"]).read_bytes())["_worker"]["lease_token"] == job.fencing_token
        c.http.complete_job(job.job_id, job.node_id, job.fencing_token, state="succeeded")
    assert c.run()["items"][0]["text"] == "ok"
    assert c.run()["items"][0]["text"] == "ok"
    assert c.log.read_text() == "load\n"


def test_no_upload_to_implicit_remote_coordinator(case):
    c = case
    c.executor._client_override = None
    c.executor.resolve_client = Mock(return_value=(c.client, True))
    with pytest.raises(RuntimeError, match="unapproved"):
        c.run()
    c.client.upload_bundle.assert_not_called()
    c.client.submit_job_result.assert_not_called()


@pytest.mark.parametrize("complete", [True, False])
def test_changed_execution_policy_cancels_or_discards_identifiable_job(case, complete):
    c = case
    job_id = _interrupt(c)["job_id"]
    c.http.tune_job(job_id, {"timeout_sec": 123})
    if complete:
        _finish(c, _claim(c))
    with pytest.raises(RuntimeError, match="worker_policy_changed"):
        c.run()
    assert c.http.get_job(job_id).state == ("succeeded" if complete else "cancelled")
    assert c.recovery.load()["phase"] == "terminal"
