"""One journalled worker submission per batch group, owned by a single writer.

Only 'prepared' permits submission. Once 'submitting' is durable, an absent
worker record could mean either a lost request or a garbage-collected success.
Neither permits replay. Keep local files until their rows have committed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, TYPE_CHECKING
import uuid

from fast_shared.idle_evict import _json_safe

if TYPE_CHECKING:
    from fast_shared.worker_bridge import BatchChunkTarget, FastWorkerBatchExecutor


class RecoveryPending(Exception):
    """Suspend this group without publishing errors, retrying inference or cleaning files."""


@dataclass(frozen=True)
class WorkerRecovery:
    load: Callable[[], dict | None]
    save: Callable[[dict], None]
    shutdown: threading.Event
    deadline: int
    destination_sha256: str | None = None

    def checkpoint(self, state: dict, **updates: Any) -> None:
        updated = {**state, **updates}
        if updated != state:
            _recoverable(self.save, updated)
            state.update(updated)


def _recoverable(call: Callable, *args: Any, **kwargs: Any) -> Any:
    try:
        return call(*args, **kwargs)
    except RecoveryPending:
        raise
    except Exception as exc:
        raise RecoveryPending("worker or journal unavailable") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def child_identity(payload: dict, input_path: Path | None = None) -> dict | None:
    """Check the exact request and absolute deadline before importing the model."""
    identity = payload.pop("_worker", None)
    if identity is None:
        return None
    # A manual requeue can bypass a job's non-preemptible policy.
    token = os.environ.get("FAST_WORKER_FENCING_TOKEN")
    if token not in (None, "1") and os.environ.get("FAST_WORKER_FIRST_ATTEMPT") != "1":
        raise RuntimeError("refusing to execute a reclaimed batch job")
    if time.time() >= identity["deadline"]:
        raise TimeoutError("batch expired before model load")
    if _digest(payload) != identity["payload_sha256"]:
        raise ValueError("batch worker input changed")
    # Local inputs survive all claims, even across process death. Bundle
    # scratch changes on each claim and requires a fence from the agent.
    if input_path is not None and input_path.name == f"fw_chunk_in_{identity['tag']}.json":
        try:
            input_path.with_suffix(".started").touch(mode=0o600, exist_ok=False)
        except FileExistsError as exc:
            raise RuntimeError("refusing to execute a reclaimed batch job") from exc
    elif token is None:
        raise RuntimeError("portable durable work requires a worker with lease tokens")
    if token is not None:
        identity["lease_token"] = int(token)
    return {**identity, "job_id": os.environ["FAST_WORKER_JOB_ID"],
            "node_id": os.environ["FAST_WORKER_NODE_ID"]}


def cleanup_worker(state: dict | None) -> None:
    """Called by the journal owner after publication, including cancellation."""
    if state and state["phase"] == "terminal":
        for key, prefix in (("input", "in"), ("output", "out")):
            path = Path(state[key])
            if path.name == f"fw_chunk_{prefix}_{state['tag']}.json":
                path.unlink(missing_ok=True)
                if key == "input":
                    path.with_suffix(".started").unlink(missing_ok=True)


def _write(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def _identity(state: dict) -> dict:
    return {k: state[k] for k in ("tag", "deadline", "payload_sha256")}


def destination_digest(executor: FastWorkerBatchExecutor) -> str:
    return _digest(executor.destination())


def _execution_digest(spec: Any, *, identity_only: bool = False) -> str:
    # These queue-order fields may change after submission. Keep placement,
    # command, environment, inputs, resource limits and retry policy pinned.
    fields = spec.to_dict()
    for key in ("priority", "est_sec", "max_wait_sec", "max_strict_wait_sec", "max_jumps", "queue"):
        fields.pop(key, None)
    if identity_only:
        # An operator can change policy on a queued job. We still need to
        # recognize the original job to cancel it, even after a lost reply.
        for key in ("require", "prefer", "core_tier", "quiesce", "workload_class",
                    "timeout_sec", "rerun_on_contention"):
            fields.pop(key, None)
    return _digest(fields)


def _prepare(
    executor: FastWorkerBatchExecutor, recovery: WorkerRecovery, state: dict,
    client: Any, remote: bool, batch_id: str, model_id: str, target: BatchChunkTarget,
    payload: dict, work_dir: Path, cancel: threading.Event,
) -> Any:
    require = dict(target.require or {})
    if remote and (executor.destination() != (client.base_url.rstrip("/"), True)
                   or (recovery.destination_sha256 and destination_digest(executor) != recovery.destination_sha256)):
        raise RuntimeError("unapproved remote batch worker placement")
    if not remote and not executor._pin_local_node(client, require):
        raise RuntimeError("cannot confirm local batch worker placement")
    if not state:
        tag = uuid.uuid4().hex
        recovery.checkpoint(
            state, phase="prepared", tag=tag, deadline=recovery.deadline,
            coordinator=client.base_url, remote=remote, payload_sha256=_digest(payload),
            input=str(work_dir.absolute() / f"fw_chunk_in_{tag}.json"),
            output=str(work_dir.absolute() / f"fw_chunk_out_{tag}.json"),
            job_id=None, deduplicated=None, node_id=None, lease_token=0,
        )
    tag = state["tag"]
    payload["_worker"] = _identity(state)
    work_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    bundle_id = None
    if remote:
        archive, digest = executor._build_chunk_bundle_bytes(payload)
        bundle_id = client.upload_bundle(archive, sha256=digest)["bundle_id"]
        if bundle_id != digest:
            raise RuntimeError("batch upload bundle digest mismatch")
    else:
        if executor.before_local_submit_hook:
            executor.before_local_submit_hook(model_id, float(target.approx_ram_gb))
        _write(Path(state["input"]), json.dumps(payload, ensure_ascii=False).encode())
    spec = executor._chunk_spec(
        batch_id, model_id, target, require, bundle_id, Path(state["input"]), Path(state["output"]),
        tags=["full-silicon-batch", tag], dedupe_key=tag, retries=0,
        retry_on_lease_loss=False, rerun_on_contention=0, preemptible=False,
    )
    if recovery.shutdown.is_set():
        raise RecoveryPending("gateway shutting down")
    if cancel.is_set() or time.time() >= recovery.deadline:
        raise RuntimeError("batch cancelled or expired before submission")
    recovery.checkpoint(state, phase="submitting", spec_sha256=_execution_digest(spec),
                        identity_sha256=_execution_digest(spec, identity_only=True),
                        timeout_at=time.time() + executor.job_timeout_sec, bundle_id=bundle_id)
    return spec


def _verify(state: dict, job: Any) -> None:
    if (not job.job_id or state["job_id"] not in (None, job.job_id)
            or job.fencing_token < state["lease_token"]
            or (job.fencing_token == state["lease_token"] and job.node_id != state["node_id"])
            or _execution_digest(job.spec, identity_only=True) != state["identity_sha256"]):
        raise RecoveryPending("worker job identity mismatch")


def _attach(client: Any, recovery: WorkerRecovery, state: dict, spec: Any) -> None:
    from fast_worker.client import PayloadTooLargeError
    from fast_worker.protocol import AuthError, NotFoundError

    result = None
    if spec is not None:
        try:
            result = client.submit_job_result(spec)
        except (AuthError, NotFoundError, PayloadTooLargeError) as exc:
            # Only the submit call proves refusal. A 404 during lookup can
            # mean a completed job was pruned. Response parsing can also
            # raise ValidationError after acceptance, so it stays ambiguous.
            recovery.checkpoint(state, phase="terminal", status="failed", refusal=exc.error_code)
            return
        except Exception:
            # A lost reply is indistinguishable from a completed submission.
            pass
    if result is None:
        matches = client.list_jobs(tag=state["tag"], include_terminal=True, limit=2)
        if len(matches) != 1:
            raise RecoveryPending("worker submission cannot be uniquely identified")
        job = matches[0]
    else:
        job = result.job
    _verify(state, job)
    recovery.checkpoint(state, phase="attached", job_id=job.job_id,
                        node_id=job.node_id, lease_token=job.fencing_token,
                        deduplicated=result.deduped if result else None)


def _poll(
    client: Any, recovery: WorkerRecovery, state: dict, interval: float,
    cancel: threading.Event | None, submitted: Callable[[str], None] | None = None,
    spec: Any = None,
) -> dict | None:
    from fast_worker.models import TERMINAL_JOB_STATES
    from fast_worker.protocol import NotFoundError

    if state["phase"] == "submitting":
        _attach(client, recovery, state, spec)
        if state["phase"] == "terminal":
            return None
    if state["phase"] != "attached":
        raise RecoveryPending("unknown batch worker phase")
    job_id = state["job_id"]
    if submitted:
        submitted(job_id)
    sent = False
    while not recovery.shutdown.is_set():
        job = client.get_job(job_id)
        _verify(state, job)
        if recovery.shutdown.is_set():
            raise RecoveryPending("gateway shutting down")
        reason = state.get("cancel_reason")
        if not reason and _execution_digest(job.spec) != state["spec_sha256"]:
            reason = "worker_policy_changed"
        now = time.time()
        # Downtime after completion does not count against the worker timeout.
        finished = job.finished_at if job.state in TERMINAL_JOB_STATES else None
        if not reason:
            if cancel is None or cancel.is_set():
                reason = "batch_cancelled"
            elif now >= state["deadline"] or (finished if finished is not None else now) >= state["timeout_at"]:
                reason = "batch_timeout"
        recovery.checkpoint(state, status=str(job.state), lease_token=job.fencing_token,
                            node_id=job.node_id, cancel_reason=reason)
        if job.state == "lease_lost":
            # Reaping a lease does not establish that its process group exited.
            raise RecoveryPending("worker teardown unconfirmed after lease loss")
        if job.state in TERMINAL_JOB_STATES:
            break
        if reason and not sent:
            client.cancel_job(job_id, reason=reason)
            sent = True
        recovery.shutdown.wait(interval)
    else:
        raise RecoveryPending("gateway shutting down")

    digest = result = error = None
    if not reason and job.state == "succeeded" and job.fencing_token > 0 and job.node_id:
        path = Path(state["output"])
        try:
            if state["remote"]:
                data = client.download_artifact(job_id, "chunk_out.json")
                _write(path, data)
            else:
                data = path.read_bytes()
            result = _decode(state, data)
            digest = hashlib.sha256(data).hexdigest()
        except (FileNotFoundError, NotFoundError):
            error = "worker output missing"
        except ValueError:
            error = "worker output identity mismatch"
    if recovery.shutdown.is_set():
        raise RecoveryPending("gateway shutting down")
    recovery.checkpoint(state, phase="terminal", output_sha256=digest, artifact_error=error)
    return result


def _decode(state: dict, data: bytes) -> dict:
    result = json.loads(data)
    expected = {**_identity(state), "job_id": state["job_id"], "node_id": state["node_id"]}
    proof = result.pop("_worker", None) if isinstance(result, dict) else None
    if isinstance(proof, dict) and "lease_token" in proof:
        expected["lease_token"] = state["lease_token"]
    elif state["lease_token"] != 1:
        # Older local agents have no fence in the child. Only one execution
        # can have created the private marker for this input.
        if state["remote"] or not Path(state["input"]).with_suffix(".started").is_file():
            raise ValueError("worker output lacks launch proof")
    if proof != expected:
        raise ValueError("worker output identity mismatch")
    return result


def _result(state: dict) -> dict:
    if state.get("refusal"):
        raise RuntimeError(f"worker submission refused: {state['refusal']}")
    if state.get("cancel_reason") or state["status"] != "succeeded":
        raise RuntimeError(f"worker batch ended with {state.get('cancel_reason') or state['status']}")
    if state["lease_token"] <= 0 or not state["node_id"]:
        raise RuntimeError("cannot bind worker output to a unique lease")
    if state.get("artifact_error"):
        raise RuntimeError(state["artifact_error"])
    data = Path(state["output"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != state["output_sha256"]:
        raise RuntimeError("worker output changed")
    return _decode(state, data)


def _client(executor: FastWorkerBatchExecutor, state: dict) -> tuple[Any, bool]:
    client, remote = executor.resolve_client()
    if client is None or (state and (state["coordinator"], state["remote"]) != (client.base_url, remote)):
        raise RecoveryPending("original batch worker coordinator unavailable")
    return client, remote


def cancel_recovered(executor: FastWorkerBatchExecutor, recovery: WorkerRecovery) -> None:
    """Cancel by journal identity alone. A request to cancel is not proof of exit."""
    state = _recoverable(recovery.load)
    if not state or state["phase"] == "terminal":
        return
    if state["phase"] == "prepared":
        recovery.checkpoint(state, phase="terminal", status="cancelled")
        return
    client, _ = _recoverable(_client, executor, state)
    _recoverable(_poll, client, recovery, state, executor.poll_interval_sec, None)


def run_recoverable(
    executor: FastWorkerBatchExecutor, recovery: WorkerRecovery,
    batch_id: str, model_id: str, target: BatchChunkTarget,
    chunk_payload: Mapping[str, Any], work_dir: Path, cancel: threading.Event,
    submitted: Callable[[str], None] | None,
) -> dict:
    state = _recoverable(recovery.load) or {}
    if recovery.shutdown.is_set():
        raise RecoveryPending("gateway shutting down")
    payload = _json_safe(chunk_payload)
    if state and (state["payload_sha256"] != _digest(payload) or state["deadline"] != recovery.deadline):
        raise RecoveryPending("journalled worker request has changed")
    if state.get("phase") == "terminal":
        return _result(state)
    if cancel.is_set() or time.time() >= recovery.deadline:
        cancel_recovered(executor, recovery)
        raise RuntimeError("batch cancelled or expired")
    client, remote = _recoverable(_client, executor, state)
    spec = None
    if not state or state["phase"] == "prepared":
        try:
            spec = _prepare(executor, recovery, state, client, remote, batch_id, model_id,
                            target, payload, work_dir, cancel)
        except RecoveryPending:
            raise
        except Exception:
            if state:
                recovery.checkpoint(state, phase="terminal", status="failed")
            raise
    result = _recoverable(_poll, client, recovery, state, executor.poll_interval_sec, cancel, submitted, spec)
    return result if result is not None else _result(state)
