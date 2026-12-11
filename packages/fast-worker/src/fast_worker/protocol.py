"""Frozen HTTP/JSON wire protocol, error hierarchy, and CoordinatorClient contract.

Wave 2 streams (coordinator, client, agent, cli, sync) bind directly against the
routes, payload dataclasses, error types, and CoordinatorClient Protocol frozen here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Protocol, runtime_checkable

from .models import (
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    OwnerConfig,
    QueueConfig,
    sanitize_log_line,
)

# ---------------------------------------------------------------------------
# Frozen Transport Constants
# ---------------------------------------------------------------------------

API_VERSION = "v1"
API_PREFIX = "/v1"

HEADER_AUTHORIZATION = "Authorization"
HEADER_CONTENT_TYPE = "Content-Type"
CONTENT_TYPE_JSON = "application/json"
CONTENT_TYPE_OCTET_STREAM = "application/octet-stream"

DEFAULT_COORDINATOR_HOST = "127.0.0.1"
DEFAULT_COORDINATOR_PORT = 7842
DEFAULT_LEASE_TTL_SEC = 30.0
DEFAULT_HEARTBEAT_INTERVAL_SEC = 5.0
MAX_BUNDLE_BYTES = 20 * 1024 * 1024
MAX_LOG_READ_LIMIT = 65536
DEFAULT_LOG_WAIT_MS = 1000

# ---------------------------------------------------------------------------
# Frozen Route Templates (all under /v1/...)
# ---------------------------------------------------------------------------

ROUTE_HEALTH = "/v1/health"
ROUTE_HEALTHZ = "/healthz"
ROUTE_STATUS = "/v1/status"
ROUTE_GC = "/v1/gc"
ROUTE_RESTART = "/v1/restart"

ROUTE_NODES = "/v1/nodes"
ROUTE_NODES_REGISTER = "/v1/nodes/register"
ROUTE_NODE = "/v1/nodes/{node_id}"
ROUTE_NODE_HEARTBEAT = "/v1/nodes/{node_id}/heartbeat"

ROUTE_QUEUES = "/v1/queues"
ROUTE_QUEUE = "/v1/queues/{name}"
ROUTE_OWNERS = "/v1/owners"
ROUTE_OWNER = "/v1/owners/{owner}"

ROUTE_JOBS = "/v1/jobs"
ROUTE_JOB = "/v1/jobs/{job_id}"
ROUTE_JOB_CANCEL = "/v1/jobs/{job_id}/cancel"
ROUTE_JOB_PREEMPT = "/v1/jobs/{job_id}/preempt"
ROUTE_JOBS_CLAIM = "/v1/jobs/claim"
ROUTE_JOB_HEARTBEAT = "/v1/jobs/{job_id}/heartbeat"
ROUTE_JOB_RELEASE = "/v1/jobs/{job_id}/release"
ROUTE_JOB_COMPLETE = "/v1/jobs/{job_id}/complete"

ROUTE_JOB_LOGS = "/v1/jobs/{job_id}/logs"

ROUTE_BUNDLES = "/v1/bundles"
ROUTE_BUNDLE = "/v1/bundles/{bundle_id}"

ROUTE_JOB_ARTIFACTS = "/v1/jobs/{job_id}/artifacts"
ROUTE_JOB_ARTIFACT = "/v1/jobs/{job_id}/artifacts/{name}"


def _q(segment: str) -> str:
    from urllib.parse import quote

    return quote(str(segment), safe="")


def node_path(node_id: str) -> str:
    return f"/v1/nodes/{_q(node_id)}"


def node_heartbeat_path(node_id: str) -> str:
    return f"/v1/nodes/{_q(node_id)}/heartbeat"


def queue_path(name: str) -> str:
    return f"/v1/queues/{_q(name)}"


def owner_path(owner: str) -> str:
    return f"/v1/owners/{_q(owner)}"


def job_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}"


def job_cancel_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/cancel"


def job_preempt_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/preempt"


def job_heartbeat_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/heartbeat"


def job_release_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/release"


def job_complete_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/complete"


def job_logs_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/logs"


def bundle_path(bundle_id: str) -> str:
    return f"/v1/bundles/{_q(bundle_id)}"


def job_artifacts_path(job_id: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/artifacts"


def job_artifact_path(job_id: str, name: str) -> str:
    return f"/v1/jobs/{_q(job_id)}/artifacts/{_q(name)}"


# ---------------------------------------------------------------------------
# Typed Error Hierarchy
# ---------------------------------------------------------------------------


class FastWorkerError(Exception):
    """Base error for all fast-worker coordinator, client, and store failures."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details: dict[str, Any] = dict(details) if details else {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.error_code,
            "message": str(self),
        }
        if self.details:
            payload["details"] = dict(self.details)
        return payload


class ValidationError(FastWorkerError, ValueError):
    """Invalid request payload, job specification, or tuning parameter (HTTP 400)."""

    status_code: int = 400
    error_code: str = "validation_error"


class AuthError(FastWorkerError):
    """Missing or invalid bearer authentication token (HTTP 401)."""

    status_code: int = 401
    error_code: str = "unauthorized"


class NotFoundError(FastWorkerError):
    """Requested job, node, queue, bundle, or artifact was not found (HTTP 404)."""

    status_code: int = 404
    error_code: str = "not_found"


class ConflictError(FastWorkerError):
    """State conflict preventing the requested mutation (HTTP 409)."""

    status_code: int = 409
    error_code: str = "conflict"


class FencingAbortError(ConflictError):
    """Stale fencing token, lease expiry, or node mismatch (HTTP 409 abort=True).

    Agents receiving this error MUST immediately terminate the local process group
    for the job via ``os.killpg`` before releasing any locks.
    """

    status_code: int = 409
    error_code: str = "fencing_abort"

    def __init__(
        self,
        reason: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.abort: bool = True
        self.reason: str = reason
        super().__init__(reason, details=details)

    def to_payload(self) -> dict[str, Any]:
        payload = super().to_payload()
        payload["abort"] = True
        payload["reason"] = self.reason
        return payload


def error_from_http(
    status_code: int,
    payload: Mapping[str, Any] | None = None,
    fallback_message: str = "",
) -> FastWorkerError:
    """Reconstruct a typed FastWorkerError from an HTTP status and JSON body."""
    body = dict(payload) if isinstance(payload, Mapping) else {}
    message = str(body.get("message") or body.get("reason") or fallback_message or f"HTTP {status_code}")
    details = body.get("details") if isinstance(body.get("details"), dict) else None

    if status_code == 400:
        return ValidationError(message, details=details)
    if status_code == 401:
        return AuthError(message, details=details)
    if status_code == 404:
        return NotFoundError(message, details=details)
    if status_code == 409:
        if body.get("abort") is True or body.get("error") == "fencing_abort":
            return FencingAbortError(str(body.get("reason") or message), details=details)
        return ConflictError(message, details=details)
    return FastWorkerError(
        message,
        status_code=status_code,
        error_code=str(body.get("error") or "http_error"),
        details=details,
    )


# ---------------------------------------------------------------------------
# Wire Payload Dataclasses
# ---------------------------------------------------------------------------


def _wire_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValidationError(f"{field_name} must be a boolean, got {value!r}")


def _wire_float(
    value: Any,
    field_name: str,
    *,
    allow_none: bool = False,
) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValidationError(f"{field_name} must be a finite number, got None")
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} must be a finite number, got boolean {value!r}")
    try:
        res = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a valid number, got {value!r}") from exc
    if not math.isfinite(res):
        raise ValidationError(f"{field_name} must be a finite number, got {value!r}")
    return res


def _wire_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{field_name} must be an integer, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValidationError(f"{field_name} must be an integer, got {value!r}")
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a valid integer, got {value!r}") from exc


def build_submit_payload(spec: JobSpec) -> dict[str, Any]:
    """Serialize a JobSpec into the ``POST /v1/jobs`` wire payload."""
    spec.validate()
    return spec.to_dict()


@dataclass
class SubmitJobResult:
    """Response wrapper for ``POST /v1/jobs`` supporting idempotent dedupe metadata."""

    job: JobRecord
    deduped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job": self.job.to_dict(),
            "deduped": bool(self.deduped),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SubmitJobResult:
        if not isinstance(data, Mapping):
            raise ValidationError("SubmitJobResult payload must be a mapping")
        if "job" in data and isinstance(data["job"], (Mapping, JobRecord)):
            raw_job = data["job"]
            job = (
                raw_job
                if isinstance(raw_job, JobRecord)
                else JobRecord.from_dict(raw_job)
            )
            deduped = _wire_bool(data.get("deduped", False), "deduped")
            return cls(job=job, deduped=deduped)
        # Backward-compatible flattened JobRecord payload.
        job = JobRecord.from_dict(data)
        deduped = _wire_bool(data.get("deduped", False), "deduped")
        return cls(job=job, deduped=deduped)


@dataclass
class JobHeartbeatPayload:
    """Request payload for ``POST /v1/jobs/{job_id}/heartbeat`` with live liveness fields."""

    node_id: str
    fencing_token: int
    lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC
    last_output_at: float | None = None
    last_log_line: str | None = None
    phase: str | None = None
    contended_midrun: bool | None = None
    paused_since: float | None = None
    paused_sec: float | None = None
    paused_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "node_id": self.node_id,
            "fencing_token": int(self.fencing_token),
            "lease_ttl_sec": float(self.lease_ttl_sec),
        }
        if self.last_output_at is not None:
            payload["last_output_at"] = float(self.last_output_at)
        if self.last_log_line is not None:
            payload["last_log_line"] = sanitize_log_line(self.last_log_line)
        if self.phase is not None:
            payload["phase"] = str(self.phase)
        if self.contended_midrun is not None:
            payload["contended_midrun"] = bool(self.contended_midrun)
        if self.paused_since is not None:
            payload["paused_since"] = float(self.paused_since)
        if self.paused_sec is not None:
            payload["paused_sec"] = float(self.paused_sec)
        if self.paused_count is not None:
            payload["paused_count"] = int(self.paused_count)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobHeartbeatPayload:
        if not isinstance(data, Mapping):
            raise ValidationError("JobHeartbeatPayload payload must be a mapping")
        node_id = data.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValidationError("node_id must be a non-empty string")
        fencing_token = _wire_int(data.get("fencing_token"), "fencing_token")
        lease_ttl_sec = _wire_float(
            data.get("lease_ttl_sec", DEFAULT_LEASE_TTL_SEC), "lease_ttl_sec"
        )
        assert lease_ttl_sec is not None
        if lease_ttl_sec <= 0.0:
            raise ValidationError("lease_ttl_sec must be > 0")
        last_output_at = _wire_float(
            data.get("last_output_at"), "last_output_at", allow_none=True
        )
        raw_line = data.get("last_log_line")
        if raw_line is not None and not isinstance(raw_line, str):
            raise ValidationError("last_log_line must be a string or None")
        raw_phase = data.get("phase")
        if raw_phase is not None and not isinstance(raw_phase, str):
            raise ValidationError("phase must be a string or None")
        raw_contended = data.get("contended_midrun")
        if raw_contended is not None and not isinstance(raw_contended, bool):
            raise ValidationError("contended_midrun must be a boolean or None")
        paused_since = _wire_float(
            data.get("paused_since"), "paused_since", allow_none=True
        )
        paused_sec = _wire_float(
            data.get("paused_sec"), "paused_sec", allow_none=True
        )
        raw_paused_count = data.get("paused_count")
        paused_count = (
            _wire_int(raw_paused_count, "paused_count")
            if raw_paused_count is not None
            else None
        )
        return cls(
            node_id=node_id,
            fencing_token=fencing_token,
            lease_ttl_sec=lease_ttl_sec,
            last_output_at=last_output_at,
            last_log_line=sanitize_log_line(raw_line),
            phase=raw_phase.strip() if isinstance(raw_phase, str) and raw_phase.strip() else None,
            contended_midrun=raw_contended,
            paused_since=paused_since,
            paused_sec=max(0.0, paused_sec) if paused_sec is not None else None,
            paused_count=max(0, paused_count) if paused_count is not None else None,
        )


@dataclass
class GcRequest:
    """Request payload for ``POST /v1/gc``."""

    older_than_sec: float = 7.0 * 86400.0
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "older_than_sec": float(self.older_than_sec),
            "dry_run": bool(self.dry_run),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GcRequest:
        if not isinstance(data, Mapping):
            raise ValidationError("GcRequest payload must be a mapping")
        older_than_sec = _wire_float(
            data.get("older_than_sec", 7.0 * 86400.0), "older_than_sec"
        )
        assert older_than_sec is not None
        if older_than_sec < 0.0:
            raise ValidationError("older_than_sec must be >= 0")
        dry_run = _wire_bool(data.get("dry_run", False), "dry_run")
        return cls(older_than_sec=older_than_sec, dry_run=dry_run)


@dataclass
class GcResult:
    """Response payload for ``POST /v1/gc``."""

    dry_run: bool = False
    older_than_sec: float = 0.0
    pruned_jobs: int = 0
    pruned_job_ids: list[str] = field(default_factory=list)
    removed_files: int = 0
    freed_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": bool(self.dry_run),
            "older_than_sec": float(self.older_than_sec),
            "pruned_jobs": int(self.pruned_jobs),
            "pruned_job_ids": list(self.pruned_job_ids),
            "removed_files": int(self.removed_files),
            "freed_bytes": int(self.freed_bytes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GcResult:
        if not isinstance(data, Mapping):
            raise ValidationError("GcResult payload must be a mapping")
        dry_run = _wire_bool(data.get("dry_run", False), "dry_run")
        older_than_sec = _wire_float(data.get("older_than_sec", 0.0), "older_than_sec")
        assert older_than_sec is not None
        pruned_jobs = _wire_int(data.get("pruned_jobs", 0), "pruned_jobs")
        raw_ids = data.get("pruned_job_ids", [])
        if not isinstance(raw_ids, (list, tuple)) or not all(
            isinstance(item, str) for item in raw_ids
        ):
            raise ValidationError("pruned_job_ids must be a list of strings")
        removed_files = _wire_int(data.get("removed_files", 0), "removed_files")
        freed_bytes = _wire_int(data.get("freed_bytes", 0), "freed_bytes")
        return cls(
            dry_run=dry_run,
            older_than_sec=older_than_sec,
            pruned_jobs=pruned_jobs,
            pruned_job_ids=list(raw_ids),
            removed_files=removed_files,
            freed_bytes=freed_bytes,
        )


@dataclass
class ClaimResult:
    """Response payload for ``POST /v1/jobs/claim`` and ``StateStore.claim_next_job``."""

    job: JobRecord | None = None
    needs_strict_drain: bool = False
    reserved_job_id: str | None = None
    retry_after_sec: float = 1.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "job": self.job.to_dict() if self.job is not None else None,
            "needs_strict_drain": bool(self.needs_strict_drain),
            "reserved_job_id": self.reserved_job_id,
            "retry_after_sec": float(self.retry_after_sec),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClaimResult:
        if not isinstance(data, Mapping):
            raise ValidationError("ClaimResult payload must be a mapping")
        raw_job = data.get("job")
        if raw_job is None:
            job = None
        elif isinstance(raw_job, JobRecord):
            job = raw_job
        elif isinstance(raw_job, Mapping):
            job = JobRecord.from_dict(raw_job)
        else:
            raise ValidationError("ClaimResult.job must be a mapping or None")
        retry_after = _wire_float(data.get("retry_after_sec", 1.0), "retry_after_sec")
        assert retry_after is not None
        return cls(
            job=job,
            needs_strict_drain=_wire_bool(
                data.get("needs_strict_drain", False), "needs_strict_drain"
            ),
            reserved_job_id=data.get("reserved_job_id"),
            retry_after_sec=retry_after,
            reason=str(data.get("reason", "")),
        )


@dataclass
class LeaseHeartbeatResult:
    """Response payload for ``POST /v1/jobs/{job_id}/heartbeat``."""

    abort: bool = False
    cancel_requested: bool = False
    preempt_requested: bool = False
    preempted_by: str | None = None
    lease_expires_at: float | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "abort": bool(self.abort),
            "cancel_requested": bool(self.cancel_requested),
            "preempt_requested": bool(self.preempt_requested),
            "lease_expires_at": (
                float(self.lease_expires_at)
                if self.lease_expires_at is not None
                else None
            ),
            "reason": self.reason,
        }
        if self.preempted_by is not None:
            payload["preempted_by"] = str(self.preempted_by)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseHeartbeatResult:
        if not isinstance(data, Mapping):
            raise ValidationError("LeaseHeartbeatResult payload must be a mapping")
        raw_pb = data.get("preempted_by")
        return cls(
            abort=_wire_bool(data.get("abort", False), "abort"),
            cancel_requested=_wire_bool(
                data.get("cancel_requested", False), "cancel_requested"
            ),
            preempt_requested=_wire_bool(
                data.get("preempt_requested", False), "preempt_requested"
            ),
            preempted_by=str(raw_pb) if isinstance(raw_pb, str) and raw_pb.strip() else None,
            lease_expires_at=_wire_float(
                data.get("lease_expires_at"), "lease_expires_at", allow_none=True
            ),
            reason=str(data.get("reason", "")),
        )


@dataclass
class LogChunk:
    """Response payload for ``GET /v1/jobs/{job_id}/logs?offset=...``."""

    offset: int = 0
    next_offset: int = 0
    data: str = ""
    eof: bool = False
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset": int(self.offset),
            "next_offset": int(self.next_offset),
            "data": self.data,
            "eof": bool(self.eof),
            "truncated": bool(self.truncated),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogChunk:
        if not isinstance(data, Mapping):
            raise ValidationError("LogChunk payload must be a mapping")
        return cls(
            offset=_wire_int(data.get("offset", 0), "offset"),
            next_offset=_wire_int(data.get("next_offset", 0), "next_offset"),
            data=str(data.get("data", "")),
            eof=_wire_bool(data.get("eof", False), "eof"),
            truncated=_wire_bool(data.get("truncated", False), "truncated"),
        )


@dataclass
class ClusterStatus:
    """Read-only cluster summary returned by ``GET /v1/status``."""

    nodes: list[NodeRecord] = field(default_factory=list)
    queues: list[QueueConfig] = field(default_factory=list)
    jobs: list[JobRecord] = field(default_factory=list)
    rankings: list[dict[str, Any]] = field(default_factory=list)
    server_time: float = 0.0
    etas: dict[str, dict[str, float]] = field(default_factory=dict)
    coordinator_code_fingerprint: str | None = None
    pending_restart_when_idle: bool = False
    restart_remaining_timeout_sec: float | None = None
    restart_waiting_job_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "nodes": [n.to_dict() for n in self.nodes],
            "queues": [q.to_dict() for q in self.queues],
            "jobs": [j.to_dict() for j in self.jobs],
            "rankings": [dict(r) for r in self.rankings],
            "server_time": float(self.server_time),
            "etas": {
                str(jid): {str(k): float(v) for k, v in vals.items()}
                for jid, vals in self.etas.items()
            },
            "pending_restart_when_idle": bool(self.pending_restart_when_idle),
            "restart_remaining_timeout_sec": (
                round(float(self.restart_remaining_timeout_sec), 3)
                if self.restart_remaining_timeout_sec is not None
                else None
            ),
            "restart_waiting_job_ids": [str(jid) for jid in self.restart_waiting_job_ids],
        }
        if self.coordinator_code_fingerprint is not None:
            payload["coordinator_code_fingerprint"] = str(self.coordinator_code_fingerprint)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClusterStatus:
        if not isinstance(data, Mapping):
            raise ValidationError("ClusterStatus payload must be a mapping")
        raw_nodes = data.get("nodes", [])
        raw_queues = data.get("queues", [])
        raw_jobs = data.get("jobs", [])
        raw_rankings = data.get("rankings", [])
        raw_etas = data.get("etas", {})
        if not isinstance(raw_nodes, (list, tuple)):
            raise ValidationError("ClusterStatus.nodes must be a list")
        if not isinstance(raw_queues, (list, tuple)):
            raise ValidationError("ClusterStatus.queues must be a list")
        if not isinstance(raw_jobs, (list, tuple)):
            raise ValidationError("ClusterStatus.jobs must be a list")
        if not isinstance(raw_rankings, (list, tuple)):
            raise ValidationError("ClusterStatus.rankings must be a list")
        if raw_etas is None:
            raw_etas = {}
        if not isinstance(raw_etas, Mapping):
            raise ValidationError("ClusterStatus.etas must be a mapping")
        etas: dict[str, dict[str, float]] = {}
        for jid, entry in raw_etas.items():
            if not isinstance(jid, str) or not isinstance(entry, Mapping):
                raise ValidationError("ClusterStatus.etas entries must map job_id to metric dict")
            parsed_entry: dict[str, float] = {}
            for metric_k, metric_v in entry.items():
                val = _wire_float(metric_v, f"etas[{jid!r}][{metric_k!r}]")
                assert val is not None
                parsed_entry[str(metric_k)] = val
            etas[jid] = parsed_entry
        rankings: list[dict[str, Any]] = []
        for r in raw_rankings:
            if not isinstance(r, Mapping):
                raise ValidationError("ClusterStatus.rankings entries must be mappings")
            rankings.append(dict(r))
        server_time = _wire_float(data.get("server_time", 0.0), "server_time")
        assert server_time is not None
        raw_fp = data.get("coordinator_code_fingerprint")
        coord_fp = str(raw_fp).strip() if isinstance(raw_fp, str) and raw_fp.strip() else None
        raw_pending_restart = data.get("pending_restart_when_idle", False)
        if not isinstance(raw_pending_restart, bool):
            raise ValidationError("ClusterStatus.pending_restart_when_idle must be a boolean")
        restart_rem = _wire_float(
            data.get("restart_remaining_timeout_sec"),
            "restart_remaining_timeout_sec",
            allow_none=True,
        )
        raw_waiting_ids = data.get("restart_waiting_job_ids", [])
        if raw_waiting_ids is None:
            raw_waiting_ids = []
        if not isinstance(raw_waiting_ids, (list, tuple)):
            raise ValidationError("ClusterStatus.restart_waiting_job_ids must be a list")
        waiting_ids = [str(x).strip() for x in raw_waiting_ids if isinstance(x, str) and x.strip()]
        return cls(
            nodes=[
                n if isinstance(n, NodeRecord) else NodeRecord.from_dict(n)
                for n in raw_nodes
            ],
            queues=[
                q if isinstance(q, QueueConfig) else QueueConfig.from_dict(q)
                for q in raw_queues
            ],
            jobs=[
                j if isinstance(j, JobRecord) else JobRecord.from_dict(j)
                for j in raw_jobs
            ],
            rankings=rankings,
            server_time=server_time,
            etas=etas,
            coordinator_code_fingerprint=coord_fp,
            pending_restart_when_idle=raw_pending_restart,
            restart_remaining_timeout_sec=restart_rem,
            restart_waiting_job_ids=waiting_ids,
        )


# ---------------------------------------------------------------------------
# Frozen Client Protocol (Implemented by HttpCoordinatorClient & Test Mocks)
# ---------------------------------------------------------------------------


@runtime_checkable
class CoordinatorClient(Protocol):
    """Frozen client interface shared by agent.py (2B), cli.py (2C), and client.py (2A)."""

    def health(self) -> dict[str, Any]:
        """GET /v1/health."""
        ...

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        """GET /v1/status (strictly read-only)."""
        ...

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        """POST /v1/nodes/register."""
        ...

    def heartbeat_node(
        self,
        node_id: str,
        telemetry: NodeTelemetry,
    ) -> NodeRecord:
        """POST /v1/nodes/{node_id}/heartbeat."""
        ...

    def list_nodes(self) -> list[NodeRecord]:
        """GET /v1/nodes."""
        ...

    def update_node(
        self,
        node_id: str,
        updates: dict[str, Any],
    ) -> NodeRecord:
        """PATCH /v1/nodes/{node_id}."""
        ...

    def list_queues(self) -> list[QueueConfig]:
        """GET /v1/queues."""
        ...

    def upsert_queue(self, config: QueueConfig) -> QueueConfig:
        """PUT /v1/queues/{name}."""
        ...

    def update_queue(
        self,
        name: str,
        updates: dict[str, Any],
    ) -> QueueConfig:
        """PATCH /v1/queues/{name}."""
        ...

    def submit_job(self, spec: JobSpec) -> JobRecord:
        """POST /v1/jobs."""
        ...

    def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
        """POST /v1/jobs returning job record and idempotent dedupe metadata."""
        ...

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
        """GET /v1/jobs (strictly read-only)."""
        ...

    def get_job(self, job_id: str) -> JobRecord:
        """GET /v1/jobs/{job_id}."""
        ...

    def tune_job(
        self,
        job_id: str,
        updates: dict[str, Any],
    ) -> JobRecord:
        """PATCH /v1/jobs/{job_id}."""
        ...

    def cancel_job(
        self,
        job_id: str,
        *,
        reason: str | None = None,
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/cancel."""
        ...

    def claim_job(
        self,
        node_id: str,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        telemetry: NodeTelemetry | None = None,
    ) -> ClaimResult:
        """POST /v1/jobs/claim."""
        ...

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
        paused_since: float | None = None,
        paused_sec: float | None = None,
        paused_count: int | None = None,
    ) -> LeaseHeartbeatResult:
        """POST /v1/jobs/{job_id}/heartbeat."""
        ...

    def release_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        reason: str = "external_flock_busy",
    ) -> JobRecord:
        """POST /v1/jobs/{job_id}/release."""
        ...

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
        """POST /v1/jobs/{job_id}/complete."""
        ...

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        data: bytes | str,
    ) -> dict[str, Any]:
        """POST /v1/jobs/{job_id}/logs."""
        ...

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = MAX_LOG_READ_LIMIT,
        wait_ms: int = 0,
    ) -> LogChunk:
        """GET /v1/jobs/{job_id}/logs?offset=...&limit=...&wait_ms=..."""
        ...

    def upload_bundle(
        self,
        data: bytes,
        *,
        sha256: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/bundles (bounded <= 20 MiB tar.gz)."""
        ...

    def download_bundle(self, bundle_id: str) -> bytes:
        """GET /v1/bundles/{bundle_id}."""
        ...

    def upload_artifact(
        self,
        job_id: str,
        name: str,
        data: bytes,
        *,
        node_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        """POST /v1/jobs/{job_id}/artifacts."""
        ...

    def download_artifact(self, job_id: str, name: str) -> bytes:
        """GET /v1/jobs/{job_id}/artifacts/{name}."""
        ...

    def gc(
        self,
        *,
        older_than_sec: float = 7.0 * 86400.0,
        dry_run: bool = False,
    ) -> GcResult:
        """POST /v1/gc."""
        ...
