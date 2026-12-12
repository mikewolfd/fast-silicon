"""Thread-safe SQLite WAL state store for fast-worker coordinator.

Uses per-thread sqlite3 connections (isolation_level=None) for lock-free concurrent
WAL reads and a single RLock serializing all BEGIN IMMEDIATE write transactions with
bounded transient SQLITE_BUSY retry.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import uuid
import weakref

from .models import (
    ACTIVE_JOB_STATES,
    CPU_WORKLOAD_CLASSES,
    FAILED_JOB_STATES,
    TERMINAL_JOB_STATES,
    VALID_NODE_STATUSES,
    CoreTier,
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
    QuiesceMode,
    WorkloadClass,
    evaluate_midrun_contention,
    sanitize_log_line,
    sanitize_owner,
)
from .protocol import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    ClusterStatus,
    ConflictError,
    FencingAbortError,
    NotFoundError,
    ValidationError,
)
from .scheduler import BoPFAgedSJFPolicy, SchedulingPolicy, estimate_queue_etas

_TUNABLE_JOB_FIELDS: frozenset[str] = frozenset(
    {
        "priority",
        "est_sec",
        "max_wait_sec",
        "max_strict_wait_sec",
        "max_jumps",
        "queue",
        "quiesce",
        "core_tier",
        "require",
        "prefer",
        "timeout_sec",
        "rerun_on_contention",
    }
)

_UPDATABLE_NODE_FIELDS: frozenset[str] = frozenset(
    {
        "drain",
        "max_uma_fraction",
        "swap_delta_halt_mib",
        "min_free_swap_mb",
        "thermal_backpressure_level",
        "cltm_clamp_threshold",
        "window_server_block_cpu_pct",
        "browser_block_cpu_pct",
        "ide_helper_block_cpu_pct",
        "max_strict_wait_sec",
        "external_lock_warn_sec",
        "legacy_gpu_lock_path",
        "evict_server_urls",
        "max_log_mib",
        "tags",
        "status",
    }
)

_UPDATABLE_QUEUE_FIELDS: frozenset[str] = frozenset(
    {
        "paused",
        "max_concurrent",
        "aging_half_life_sec",
        "bopf_max_jumps",
        "default_quiesce",
        "default_core_tier",
        "coexec_cpu_during_gpu_decode",
        "coexec_cpu_during_gpu_prefill",
        "coexec_ane_light_during_gpu",
        "default_rerun_on_contention",
        "preempt_priority_margin",
    }
)

_UPDATABLE_OWNER_FIELDS: frozenset[str] = frozenset(
    {
        "priority_offset",
        "weight",
    }
)

_RETRIABLE_COMPLETE_STATES: frozenset[JobState] = frozenset(
    {
        JobState.FAILED,
        JobState.TIMED_OUT,
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'online',
    caps_json TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    registered_at REAL NOT NULL,
    last_heartbeat_at REAL NOT NULL,
    reserved_strict_job_id TEXT
);

CREATE TABLE IF NOT EXISTS queues (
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
    default_rerun_on_contention INTEGER NOT NULL DEFAULT 0,
    preempt_priority_margin INTEGER NOT NULL DEFAULT 5,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS owners (
    owner TEXT PRIMARY KEY,
    priority_offset INTEGER NOT NULL DEFAULT 0,
    weight REAL NOT NULL DEFAULT 1.0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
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
    artifact_ids_json TEXT NOT NULL DEFAULT '[]',
    dedupe_key TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    last_output_at REAL,
    last_log_line TEXT,
    phase TEXT,
    paused_since REAL,
    paused_sec REAL NOT NULL DEFAULT 0.0,
    paused_count INTEGER NOT NULL DEFAULT 0,
    last_probe_at REAL,
    contended_midrun INTEGER NOT NULL DEFAULT 0,
    prior_receipts_json TEXT NOT NULL DEFAULT '[]',
    owner TEXT NOT NULL DEFAULT '',
    preemptible INTEGER NOT NULL DEFAULT 0,
    preempt_requested INTEGER NOT NULL DEFAULT 0,
    preempted_by TEXT
);

CREATE TABLE IF NOT EXISTS job_deps (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    dep_job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    PRIMARY KEY (job_id, dep_job_id)
);

CREATE TABLE IF NOT EXISTS bundles (
    bundle_id TEXT PRIMARY KEY,
    sha256 TEXT,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_state_queue
    ON jobs(state, queue, priority, enqueued_at);
CREATE INDEX IF NOT EXISTS idx_jobs_node_state
    ON jobs(node_id, state);
CREATE INDEX IF NOT EXISTS idx_jobs_lease
    ON jobs(state, lease_expires_at);
CREATE INDEX IF NOT EXISTS idx_jobs_finished
    ON jobs(finished_at);
CREATE INDEX IF NOT EXISTS idx_job_deps_dep
    ON job_deps(dep_job_id);
"""


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _close_quietly(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except sqlite3.Error:
        pass


class _ThreadConn:
    """Weak-referenceable holder closing its SQLite connection on GC or explicit close()."""

    __slots__ = ("conn", "_finalizer", "__weakref__")

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn: sqlite3.Connection = conn
        self._finalizer = weakref.finalize(self, _close_quietly, conn)

    @property
    def alive(self) -> bool:
        return self._finalizer.alive

    def close(self) -> None:
        self._finalizer()


def _validate_lease_ttl(lease_ttl_sec: Any) -> float:
    if isinstance(lease_ttl_sec, bool) or not isinstance(lease_ttl_sec, (int, float)):
        raise ValidationError("lease_ttl_sec must be a finite number > 0")
    ttl = float(lease_ttl_sec)
    if not math.isfinite(ttl) or ttl <= 0.0:
        raise ValidationError("lease_ttl_sec must be a finite number > 0")
    return ttl


def _validate_optional_finite_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field_name} must be a finite number or None")
    res = float(value)
    if not math.isfinite(res):
        raise ValidationError(f"{field_name} must be a finite number or None")
    return res


def _median_float(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _is_safe_path_segment(segment: str) -> bool:
    return (
        bool(segment)
        and segment not in (".", "..")
        and "/" not in segment
        and "\\" not in segment
        and "\x00" not in segment
    )


def _is_safe_within(path: Path, root_resolved: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return resolved != root_resolved and resolved.is_relative_to(root_resolved)


def _canonical_db_path(db_path: str | Path) -> str:
    raw = str(db_path)
    if raw == ":memory:":
        return raw
    p = Path(raw).expanduser()
    parent_real = Path(os.path.realpath(str(p.parent)))
    parent_real.mkdir(parents=True, exist_ok=True)
    return os.path.realpath(str(parent_real / p.name))


class StateStore:
    """SQLite WAL state store for jobs, queues, nodes, leases, DAGs, and disk GC."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path: str = _canonical_db_path(db_path)
        self._is_memory: bool = self.db_path == ":memory:"
        self._lock = threading.RLock()
        self._local = threading.local()
        self._connections: weakref.WeakSet[_ThreadConn] = weakref.WeakSet()
        self._shared_mem_conn: _ThreadConn | None = None
        self._tx_depth: int = 0
        self._closed: bool = False
        self._init_database()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for holder in list(self._connections):
                holder.close()
            self._connections.clear()
            if self._shared_mem_conn is not None:
                self._shared_mem_conn.close()
                self._shared_mem_conn = None
            if hasattr(self._local, "holder"):
                delattr(self._local, "holder")

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _get_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("StateStore is closed")
        if self._is_memory:
            with self._lock:
                if self._closed:
                    raise RuntimeError("StateStore is closed")
                if self._shared_mem_conn is None or not self._shared_mem_conn.alive:
                    holder = _ThreadConn(self._open_connection())
                    self._shared_mem_conn = holder
                    self._connections.add(holder)
                return self._shared_mem_conn.conn
        holder: _ThreadConn | None = getattr(self._local, "holder", None)
        if holder is None or not holder.alive:
            conn = self._open_connection()
            new_holder = _ThreadConn(conn)
            with self._lock:
                if self._closed:
                    new_holder.close()
                    raise RuntimeError("StateStore is closed")
                self._connections.add(new_holder)
                self._local.holder = new_holder
            return conn
        return holder.conn

    def _init_database(self) -> None:
        with self._lock:
            conn = self._get_conn()
            for attempt in range(12):
                try:
                    if not self._is_memory:
                        conn.execute("PRAGMA journal_mode=WAL;")
                    conn.executescript(_SCHEMA_SQL)
                    break
                except sqlite3.OperationalError as exc:
                    if _is_busy_error(exc) and attempt + 1 < 12:
                        time.sleep(min(0.05, 0.004 * (attempt + 1)))
                        continue
                    raise

            now = time.time()
            defaults = [
                QueueConfig(
                    name="gpu",
                    max_concurrent=1,
                    default_quiesce=QuiesceMode.SOFT,
                    default_core_tier=CoreTier.PERF,
                    updated_at=now,
                ),
                QueueConfig(
                    name="cpu",
                    max_concurrent=4,
                    default_quiesce=QuiesceMode.NONE,
                    default_core_tier=CoreTier.AUTO,
                    updated_at=now,
                ),
                QueueConfig(
                    name="ane",
                    max_concurrent=1,
                    default_quiesce=QuiesceMode.NONE,
                    default_core_tier=CoreTier.AUTO,
                    updated_at=now,
                ),
                QueueConfig(
                    name="mem",
                    max_concurrent=1,
                    aging_half_life_sec=600.0,
                    bopf_max_jumps=4,
                    default_quiesce=QuiesceMode.NONE,
                    default_core_tier=CoreTier.AUTO,
                    coexec_cpu_during_gpu_decode=0,
                    coexec_cpu_during_gpu_prefill=2,
                    coexec_ane_light_during_gpu=1,
                    updated_at=now,
                ),
            ]
            # Idempotent schema migration + default queue seeding inside a single
            # BEGIN IMMEDIATE transaction so concurrent openers never collide.
            with self._write_tx() as tx:
                existing_cols = {
                    str(r["name"])
                    for r in tx.execute("PRAGMA table_info(jobs);").fetchall()
                }
                for col_name, col_ddl in (
                    ("dedupe_key", "TEXT"),
                    ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
                    ("last_output_at", "REAL"),
                    ("last_log_line", "TEXT"),
                    ("phase", "TEXT"),
                    ("paused_since", "REAL"),
                    ("paused_sec", "REAL NOT NULL DEFAULT 0.0"),
                    ("paused_count", "INTEGER NOT NULL DEFAULT 0"),
                    ("last_probe_at", "REAL"),
                    ("contended_midrun", "INTEGER NOT NULL DEFAULT 0"),
                    ("prior_receipts_json", "TEXT NOT NULL DEFAULT '[]'"),
                    ("owner", "TEXT NOT NULL DEFAULT ''"),
                    ("preemptible", "INTEGER NOT NULL DEFAULT 0"),
                    ("preempt_requested", "INTEGER NOT NULL DEFAULT 0"),
                    ("preempted_by", "TEXT"),
                ):
                    if col_name not in existing_cols:
                        try:
                            tx.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_ddl};")
                        except sqlite3.OperationalError as exc:
                            if "duplicate column name" not in str(exc).lower():
                                raise
                existing_queue_cols = {
                    str(r["name"])
                    for r in tx.execute("PRAGMA table_info(queues);").fetchall()
                }
                for col_name, col_ddl in (
                    ("default_rerun_on_contention", "INTEGER NOT NULL DEFAULT 0"),
                    ("preempt_priority_margin", "INTEGER NOT NULL DEFAULT 5"),
                ):
                    if col_name not in existing_queue_cols:
                        try:
                            tx.execute(f"ALTER TABLE queues ADD COLUMN {col_name} {col_ddl};")
                        except sqlite3.OperationalError as exc:
                            if "duplicate column name" not in str(exc).lower():
                                raise
                tx.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_dedupe_key ON jobs(dedupe_key);"
                )
                for q in defaults:
                    tx.execute(
                        """
                        INSERT OR IGNORE INTO queues (
                            name, paused, max_concurrent, aging_half_life_sec,
                            bopf_max_jumps, default_quiesce, default_core_tier,
                            coexec_cpu_during_gpu_decode, coexec_cpu_during_gpu_prefill,
                            coexec_ane_light_during_gpu, default_rerun_on_contention,
                            preempt_priority_margin, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            q.name,
                            int(q.paused),
                            q.max_concurrent,
                            q.aging_half_life_sec,
                            q.bopf_max_jumps,
                            str(q.default_quiesce),
                            str(q.default_core_tier),
                            q.coexec_cpu_during_gpu_decode,
                            q.coexec_cpu_during_gpu_prefill,
                            q.coexec_ane_light_during_gpu,
                            int(q.default_rerun_on_contention),
                            int(q.preempt_priority_margin),
                            q.updated_at,
                        ),
                    )

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._get_conn()
            outermost = self._tx_depth == 0
            if outermost:
                max_attempts = 12
                for attempt in range(max_attempts):
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        break
                    except sqlite3.OperationalError as exc:
                        if _is_busy_error(exc) and attempt + 1 < max_attempts:
                            time.sleep(min(0.05, 0.004 * (attempt + 1)))
                            continue
                        raise
            self._tx_depth += 1
            try:
                yield conn
            except BaseException:
                self._tx_depth -= 1
                if outermost:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise
            else:
                self._tx_depth -= 1
                if outermost:
                    max_commit_attempts = 12
                    for attempt in range(max_commit_attempts):
                        try:
                            conn.execute("COMMIT;")
                            break
                        except sqlite3.OperationalError as exc:
                            if _is_busy_error(exc) and attempt + 1 < max_commit_attempts:
                                time.sleep(min(0.05, 0.004 * (attempt + 1)))
                                continue
                            try:
                                conn.execute("ROLLBACK;")
                            except sqlite3.Error:
                                pass
                            raise
                        except BaseException:
                            try:
                                conn.execute("ROLLBACK;")
                            except sqlite3.Error:
                                pass
                            raise

    def _read_execute(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
    ) -> list[sqlite3.Row]:
        max_attempts = 8
        for attempt in range(max_attempts):
            try:
                if self._is_memory:
                    with self._lock:
                        return self._get_conn().execute(sql, params).fetchall()
                return self._get_conn().execute(sql, params).fetchall()
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < max_attempts:
                    time.sleep(min(0.04, 0.003 * (attempt + 1)))
                    continue
                raise
        return []  # pragma: no cover

    # ------------------------------------------------------------------
    # Row Deserializers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> NodeRecord:
        return NodeRecord(
            node_id=str(row["node_id"]),
            caps=NodeCapabilities.from_dict(json.loads(row["caps_json"])),
            telemetry=NodeTelemetry.from_dict(json.loads(row["telemetry_json"])),
            config=NodeConfig.from_dict(json.loads(row["config_json"])),
            status=str(row["status"]),
            registered_at=float(row["registered_at"]),
            last_heartbeat_at=float(row["last_heartbeat_at"]),
            reserved_strict_job_id=row["reserved_strict_job_id"],
        )

    @staticmethod
    def _row_to_queue(row: sqlite3.Row) -> QueueConfig:
        row_keys = set(row.keys())
        raw_rerun = (
            row["default_rerun_on_contention"]
            if "default_rerun_on_contention" in row_keys and row["default_rerun_on_contention"] is not None
            else 0
        )
        raw_margin = (
            row["preempt_priority_margin"]
            if "preempt_priority_margin" in row_keys and row["preempt_priority_margin"] is not None
            else 5
        )
        return QueueConfig(
            name=str(row["name"]),
            paused=bool(row["paused"]),
            max_concurrent=int(row["max_concurrent"]),
            aging_half_life_sec=float(row["aging_half_life_sec"]),
            bopf_max_jumps=int(row["bopf_max_jumps"]),
            default_quiesce=QuiesceMode(str(row["default_quiesce"])),
            default_core_tier=CoreTier(str(row["default_core_tier"])),
            coexec_cpu_during_gpu_decode=int(row["coexec_cpu_during_gpu_decode"]),
            coexec_cpu_during_gpu_prefill=int(row["coexec_cpu_during_gpu_prefill"]),
            coexec_ane_light_during_gpu=int(row["coexec_ane_light_during_gpu"]),
            default_rerun_on_contention=int(raw_rerun),
            preempt_priority_margin=int(raw_margin),
            updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _row_to_owner(row: sqlite3.Row) -> OwnerConfig:
        return OwnerConfig(
            owner=str(row["owner"]),
            priority_offset=int(row["priority_offset"]),
            weight=float(row["weight"]),
            updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        spec = JobSpec.from_dict(json.loads(row["spec_json"]))
        receipt = json.loads(row["receipt_json"]) if row["receipt_json"] else None
        artifact_ids = json.loads(row["artifact_ids_json"]) if row["artifact_ids_json"] else []
        row_keys = set(row.keys())
        raw_last_output = row["last_output_at"] if "last_output_at" in row_keys else None
        raw_last_line = row["last_log_line"] if "last_log_line" in row_keys else None
        raw_phase = row["phase"] if "phase" in row_keys else None
        raw_paused_since = row["paused_since"] if "paused_since" in row_keys else None
        raw_paused_sec = row["paused_sec"] if "paused_sec" in row_keys else None
        raw_paused_count = row["paused_count"] if "paused_count" in row_keys else None
        raw_last_probe = row["last_probe_at"] if "last_probe_at" in row_keys else None
        raw_contended = (
            bool(row["contended_midrun"])
            if "contended_midrun" in row_keys and row["contended_midrun"] is not None
            else False
        )
        raw_prior_json = (
            row["prior_receipts_json"]
            if "prior_receipts_json" in row_keys and row["prior_receipts_json"]
            else "[]"
        )
        try:
            parsed_prior = json.loads(raw_prior_json)
            prior_receipts = (
                [dict(r) for r in parsed_prior if isinstance(r, Mapping)]
                if isinstance(parsed_prior, list)
                else []
            )
        except (TypeError, ValueError):
            prior_receipts = []
        raw_preempt_req = (
            bool(row["preempt_requested"])
            if "preempt_requested" in row_keys and row["preempt_requested"] is not None
            else False
        )
        raw_preempted_by = row["preempted_by"] if "preempted_by" in row_keys else None
        return JobRecord(
            job_id=str(row["job_id"]),
            spec=spec,
            state=JobState(str(row["state"])),
            created_at=float(row["created_at"]),
            enqueued_at=float(row["enqueued_at"]),
            started_at=float(row["started_at"]) if row["started_at"] is not None else None,
            finished_at=float(row["finished_at"]) if row["finished_at"] is not None else None,
            not_before=float(row["not_before"]) if row["not_before"] is not None else None,
            node_id=row["node_id"],
            fencing_token=int(row["fencing_token"]),
            lease_expires_at=(
                float(row["lease_expires_at"]) if row["lease_expires_at"] is not None else None
            ),
            cancel_requested=bool(row["cancel_requested"]),
            attempts=int(row["attempts"]),
            jumps_suffered=int(row["jumps_suffered"]),
            exit_code=row["exit_code"],
            failure_reason=row["failure_reason"],
            receipt=receipt,
            artifact_ids=list(artifact_ids),
            last_output_at=(
                float(raw_last_output) if raw_last_output is not None else None
            ),
            last_log_line=str(raw_last_line) if raw_last_line is not None else None,
            phase=str(raw_phase) if raw_phase is not None else None,
            paused_since=(
                float(raw_paused_since) if raw_paused_since is not None else None
            ),
            paused_sec=max(0.0, float(raw_paused_sec)) if raw_paused_sec is not None else 0.0,
            paused_count=max(0, int(raw_paused_count)) if raw_paused_count is not None else 0,
            last_probe_at=(
                float(raw_last_probe) if raw_last_probe is not None else None
            ),
            contended_midrun=raw_contended,
            prior_receipts=prior_receipts,
            preempt_requested=raw_preempt_req,
            preempted_by=str(raw_preempted_by) if raw_preempted_by is not None else None,
        )

    # ------------------------------------------------------------------
    # Node Operations
    # ------------------------------------------------------------------

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
        now: float | None = None,
    ) -> NodeRecord:
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValidationError("node_id must be a non-empty string")
        ts = float(now if now is not None else time.time())
        if config is not None:
            config.validate()

        with self._write_tx() as tx:
            existing_row = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if existing_row is not None:
                existing = self._row_to_node(existing_row)
                final_cfg = config if config is not None else existing.config
                final_tel = telemetry if telemetry is not None else existing.telemetry
                registered_at = existing.registered_at
                reserved_id = existing.reserved_strict_job_id
            else:
                final_cfg = config if config is not None else NodeConfig()
                final_cfg.validate()
                final_tel = telemetry if telemetry is not None else NodeTelemetry()
                registered_at = ts
                reserved_id = None

            tx.execute(
                """
                INSERT INTO nodes (
                    node_id, status, caps_json, telemetry_json, config_json,
                    registered_at, last_heartbeat_at, reserved_strict_job_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    status = excluded.status,
                    caps_json = excluded.caps_json,
                    telemetry_json = excluded.telemetry_json,
                    config_json = excluded.config_json,
                    last_heartbeat_at = excluded.last_heartbeat_at,
                    reserved_strict_job_id = excluded.reserved_strict_job_id
                """,
                (
                    node_id,
                    "online",
                    json.dumps(caps.to_dict(), sort_keys=True),
                    json.dumps(final_tel.to_dict(), sort_keys=True),
                    json.dumps(final_cfg.to_dict(), sort_keys=True),
                    registered_at,
                    ts,
                    reserved_id,
                ),
            )
            row = tx.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            assert row is not None
            return self._row_to_node(row)

    def heartbeat_node(
        self,
        node_id: str,
        telemetry: NodeTelemetry,
        *,
        now: float | None = None,
    ) -> NodeRecord:
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            existing = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if existing is None:
                raise NotFoundError(f"node {node_id!r} not found")
            tx.execute(
                """
                UPDATE nodes
                SET telemetry_json = ?, last_heartbeat_at = ?, status = 'online'
                WHERE node_id = ?
                """,
                (json.dumps(telemetry.to_dict(), sort_keys=True), ts, node_id),
            )
            row = tx.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            assert row is not None
            return self._row_to_node(row)

    def update_node_config(
        self,
        node_id: str,
        updates: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> NodeRecord:
        del now
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _UPDATABLE_NODE_FIELDS
        if unknown:
            raise ValidationError(f"unsupported node config fields: {sorted(unknown)}")

        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"node {node_id!r} not found")
            node = self._row_to_node(row)

            new_status = node.status
            cfg_dict = node.config.to_dict()
            for key, val in updates.items():
                if key == "status":
                    if not isinstance(val, str) or val not in VALID_NODE_STATUSES:
                        raise ValidationError(f"invalid node status {val!r}")
                    new_status = val
                else:
                    cfg_dict[key] = val

            new_cfg = NodeConfig.from_dict(cfg_dict)
            new_cfg.validate()
            tx.execute(
                "UPDATE nodes SET config_json = ?, status = ? WHERE node_id = ?",
                (json.dumps(new_cfg.to_dict(), sort_keys=True), new_status, node_id),
            )
            updated = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_node(updated)

    def list_nodes(
        self,
        *,
        stale_after_sec: float | None = None,
        now: float | None = None,
    ) -> list[NodeRecord]:
        rows = self._read_execute("SELECT * FROM nodes ORDER BY node_id ASC")
        nodes = [self._row_to_node(r) for r in rows]
        if stale_after_sec is not None:
            ts = float(now if now is not None else time.time())
            for n in nodes:
                if n.status == "online" and (ts - n.last_heartbeat_at) > stale_after_sec:
                    n.status = "stale"
        return nodes

    def get_node(self, node_id: str) -> NodeRecord:
        rows = self._read_execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,))
        if not rows:
            raise NotFoundError(f"node {node_id!r} not found")
        return self._row_to_node(rows[0])

    # ------------------------------------------------------------------
    # Queue Operations
    # ------------------------------------------------------------------

    def upsert_queue(
        self,
        config: QueueConfig,
        *,
        now: float | None = None,
    ) -> QueueConfig:
        config.validate()
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO queues (
                    name, paused, max_concurrent, aging_half_life_sec,
                    bopf_max_jumps, default_quiesce, default_core_tier,
                    coexec_cpu_during_gpu_decode, coexec_cpu_during_gpu_prefill,
                    coexec_ane_light_during_gpu, default_rerun_on_contention,
                    preempt_priority_margin, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    paused = excluded.paused,
                    max_concurrent = excluded.max_concurrent,
                    aging_half_life_sec = excluded.aging_half_life_sec,
                    bopf_max_jumps = excluded.bopf_max_jumps,
                    default_quiesce = excluded.default_quiesce,
                    default_core_tier = excluded.default_core_tier,
                    coexec_cpu_during_gpu_decode = excluded.coexec_cpu_during_gpu_decode,
                    coexec_cpu_during_gpu_prefill = excluded.coexec_cpu_during_gpu_prefill,
                    coexec_ane_light_during_gpu = excluded.coexec_ane_light_during_gpu,
                    default_rerun_on_contention = excluded.default_rerun_on_contention,
                    preempt_priority_margin = excluded.preempt_priority_margin,
                    updated_at = excluded.updated_at
                """,
                (
                    config.name,
                    int(config.paused),
                    config.max_concurrent,
                    float(config.aging_half_life_sec),
                    int(config.bopf_max_jumps),
                    str(config.default_quiesce),
                    str(config.default_core_tier),
                    int(config.coexec_cpu_during_gpu_decode),
                    int(config.coexec_cpu_during_gpu_prefill),
                    int(config.coexec_ane_light_during_gpu),
                    int(config.default_rerun_on_contention),
                    int(config.preempt_priority_margin),
                    ts,
                ),
            )
            row = tx.execute("SELECT * FROM queues WHERE name = ?", (config.name,)).fetchone()
            assert row is not None
            return self._row_to_queue(row)

    def update_queue(
        self,
        name: str,
        updates: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> QueueConfig:
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _UPDATABLE_QUEUE_FIELDS
        if unknown:
            raise ValidationError(f"unsupported queue fields: {sorted(unknown)}")
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM queues WHERE name = ?", (name,)).fetchone()
            if row is None:
                raise NotFoundError(f"queue {name!r} not found")
            current = self._row_to_queue(row).to_dict()
            current.update(updates)
            new_cfg = QueueConfig.from_dict(current)
            new_cfg.validate()
            return self.upsert_queue(new_cfg, now=ts)

    def list_queues(self) -> list[QueueConfig]:
        rows = self._read_execute("SELECT * FROM queues ORDER BY name ASC")
        return [self._row_to_queue(r) for r in rows]

    def get_queue(self, name: str) -> QueueConfig:
        rows = self._read_execute("SELECT * FROM queues WHERE name = ?", (name,))
        if not rows:
            raise NotFoundError(f"queue {name!r} not found")
        return self._row_to_queue(rows[0])

    # ------------------------------------------------------------------
    # Owner Priority & Fair-Share Operations (fs-yard)
    # ------------------------------------------------------------------

    def upsert_owner(
        self,
        config: OwnerConfig,
        *,
        now: float | None = None,
    ) -> OwnerConfig:
        config.validate()
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO owners (owner, priority_offset, weight, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(owner) DO UPDATE SET
                    priority_offset = excluded.priority_offset,
                    weight = excluded.weight,
                    updated_at = excluded.updated_at
                """,
                (config.owner, int(config.priority_offset), float(config.weight), ts),
            )
            row = tx.execute("SELECT * FROM owners WHERE owner = ?", (config.owner,)).fetchone()
            assert row is not None
            return self._row_to_owner(row)

    def update_owner(
        self,
        owner: str,
        updates: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> OwnerConfig:
        cleaned_owner = sanitize_owner(owner)
        if not cleaned_owner:
            raise ValidationError("owner must be a non-empty sanitized identifier")
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _UPDATABLE_OWNER_FIELDS
        if unknown:
            raise ValidationError(f"unsupported owner fields: {sorted(unknown)}")
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM owners WHERE owner = ?", (cleaned_owner,)).fetchone()
            current = (
                self._row_to_owner(row).to_dict()
                if row is not None
                else OwnerConfig(owner=cleaned_owner).to_dict()
            )
            current.update(updates)
            cfg = OwnerConfig.from_dict(current)
            return self.upsert_owner(cfg, now=ts)

    def list_owners(self) -> list[OwnerConfig]:
        rows = self._read_execute("SELECT * FROM owners ORDER BY owner ASC")
        return [self._row_to_owner(r) for r in rows]

    def get_owner(self, owner: str) -> OwnerConfig:
        cleaned_owner = sanitize_owner(owner)
        rows = self._read_execute("SELECT * FROM owners WHERE owner = ?", (cleaned_owner,))
        if not rows:
            raise NotFoundError(f"owner {owner!r} not found")
        return self._row_to_owner(rows[0])

    @staticmethod
    def _compute_owner_usage_locked(
        conn: sqlite3.Connection,
        now: float,
        window_sec: float = 3600.0,
    ) -> dict[str, float]:
        """Compute recent executed + active runtime seconds per owner for weighted fair-share."""
        cutoff = float(now) - max(60.0, float(window_sec))
        rows = conn.execute(
            """
            SELECT owner, state, started_at, finished_at
            FROM jobs
            WHERE owner != ''
              AND started_at IS NOT NULL
              AND (state = ? OR (finished_at IS NOT NULL AND finished_at >= ?))
            """,
            (str(JobState.RUNNING), cutoff),
        ).fetchall()
        usage: dict[str, float] = {}
        for r in rows:
            ow = str(r["owner"] or "").strip()
            if not ow:
                continue
            start_ts = float(r["started_at"])
            end_ts = float(r["finished_at"]) if r["finished_at"] is not None else float(now)
            eff_start = max(start_ts, cutoff)
            dur = max(0.0, end_ts - eff_start)
            usage[ow] = usage.get(ow, 0.0) + dur
        return usage

    # ------------------------------------------------------------------
    # Job Lifecycle, Leasing, Fencing, BoPF Jumps, DAG Propagation
    # ------------------------------------------------------------------

    def _ensure_queue_exists_locked(
        self,
        tx: sqlite3.Connection,
        queue_name: str,
        workload_class: Any,
        now: float,
    ) -> None:
        default_conc = 4 if workload_class in CPU_WORKLOAD_CLASSES else 1
        tx.execute(
            """
            INSERT OR IGNORE INTO queues (
                name, paused, max_concurrent, aging_half_life_sec,
                bopf_max_jumps, default_quiesce, default_core_tier,
                coexec_cpu_during_gpu_decode, coexec_cpu_during_gpu_prefill,
                coexec_ane_light_during_gpu, default_rerun_on_contention,
                preempt_priority_margin, updated_at
            ) VALUES (?, 0, ?, 600.0, 4, 'none', 'auto', 0, 2, 1, 0, 5, ?)
            """,
            (queue_name, default_conc, now),
        )

    @staticmethod
    def _estimate_duration_from_rows(
        rows: list[sqlite3.Row],
        label: str | None,
        chip_family: str | None = None,
        limit: int = 10,
    ) -> float | None:
        if not isinstance(label, str) or not label.strip():
            return None
        target_label = label.strip()
        target_chip = (
            chip_family.strip().lower()
            if isinstance(chip_family, str) and chip_family.strip()
            else None
        )
        sample_limit = max(1, int(limit))
        chip_samples: list[float] = []
        all_samples: list[float] = []

        for row in rows:
            try:
                spec_d = json.loads(row["spec_json"])
            except (TypeError, ValueError):
                continue
            if not isinstance(spec_d, dict):
                continue
            raw_label = spec_d.get("label")
            if not isinstance(raw_label, str) or raw_label.strip() != target_label:
                continue
            started = row["started_at"]
            finished = row["finished_at"]
            if started is None or finished is None:
                continue
            dur = float(finished) - float(started)
            if not math.isfinite(dur) or dur < 0.0:
                continue
            clamped = min(86400.0, max(1.0, dur))
            if len(all_samples) < sample_limit:
                all_samples.append(clamped)
            if target_chip is not None and len(chip_samples) < sample_limit:
                caps_raw = row["caps_json"]
                if caps_raw:
                    try:
                        caps_d = json.loads(caps_raw)
                        raw_chip = (
                            caps_d.get("chip_family") if isinstance(caps_d, dict) else None
                        )
                        row_chip = raw_chip.strip().lower() if isinstance(raw_chip, str) else ""
                    except (TypeError, ValueError):
                        row_chip = ""
                    if row_chip == target_chip:
                        chip_samples.append(clamped)
            if len(all_samples) >= sample_limit and (
                target_chip is None or len(chip_samples) >= sample_limit
            ):
                break

        if target_chip is not None and len(chip_samples) >= 2:
            chosen = chip_samples
        elif all_samples:
            chosen = all_samples
        else:
            return None
        med = _median_float(chosen)
        return round(min(86400.0, max(1.0, med)), 3)

    def estimate_duration_from_history(
        self,
        label: str | None,
        chip_family: str | None = None,
        limit: int = 10,
    ) -> float | None:
        """Estimate job runtime from recent succeeded jobs with matching ``label``.

        Prefers samples executed on ``chip_family`` when at least 2 matching samples
        exist; otherwise falls back to recent succeeded runs across any chip. Returns
        median ``(finished_at - started_at)`` clamped to ``[1.0, 86400.0]`` or ``None``.
        """
        if not isinstance(label, str) or not label.strip():
            return None
        target_label = label.strip()
        rows = self._read_execute(
            """
            SELECT j.spec_json, j.started_at, j.finished_at, n.caps_json
            FROM jobs j
            LEFT JOIN nodes n ON n.node_id = j.node_id
            WHERE j.state = ?
              AND j.started_at IS NOT NULL
              AND j.finished_at IS NOT NULL
              AND json_extract(j.spec_json, '$.label') = ?
            ORDER BY j.finished_at DESC, j.job_id DESC
            LIMIT 200
            """,
            (str(JobState.SUCCEEDED), target_label),
        )
        return self._estimate_duration_from_rows(
            rows, target_label, chip_family=chip_family, limit=limit
        )

    def submit_job_with_dedupe(
        self,
        spec: JobSpec,
        *,
        job_id: str | None = None,
        now: float | None = None,
    ) -> tuple[JobRecord, bool]:
        """Submit a job with optional idempotent ``dedupe_key`` matching and ``est_sec_auto``.

        Returns ``(job, was_deduped)``. When ``spec.dedupe_key`` matches an active
        (``pending``, ``queued``, or ``running``) job, returns ``(existing_job, True)``
        without inserting a duplicate row.
        """
        spec.validate()
        ts = float(now if now is not None else time.time())
        jid = job_id if job_id is not None else f"job-{uuid.uuid4().hex[:12]}"
        if not isinstance(jid, str) or not jid.strip():
            raise ValidationError("job_id must be a non-empty string")

        # Deduplicate dependencies preserving order.
        unique_deps = list(dict.fromkeys(spec.depends_on))
        if jid in unique_deps:
            raise ValidationError("job cannot depend on itself")

        with self._write_tx() as tx:
            if spec.dedupe_key is not None:
                active_placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
                dup_row = tx.execute(
                    f"""
                    SELECT * FROM jobs
                    WHERE dedupe_key = ? AND state IN ({active_placeholders})
                    ORDER BY created_at DESC, job_id DESC
                    LIMIT 1
                    """,
                    (spec.dedupe_key, *(str(s) for s in ACTIVE_JOB_STATES)),
                ).fetchone()
                if dup_row is not None:
                    return self._row_to_job(dup_row), True

            existing = tx.execute("SELECT 1 FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            if existing is not None:
                raise ConflictError(f"job {jid!r} already exists")

            self._ensure_queue_exists_locked(tx, spec.queue, spec.workload_class, ts)

            initial_state = JobState.QUEUED
            finished_at: float | None = None
            failure_reason: str | None = None

            if unique_deps:
                placeholders = ",".join("?" for _ in unique_deps)
                dep_rows = tx.execute(
                    f"SELECT job_id, state FROM jobs WHERE job_id IN ({placeholders})",
                    tuple(unique_deps),
                ).fetchall()
                dep_states = {str(r["job_id"]): JobState(str(r["state"])) for r in dep_rows}
                missing = [d for d in unique_deps if d not in dep_states]
                if missing:
                    raise NotFoundError(f"dependency job(s) not found: {missing}")

                failed_dep = next(
                    ((d, dep_states[d]) for d in unique_deps if dep_states[d] in FAILED_JOB_STATES),
                    None,
                )
                all_succeeded = all(dep_states[d] == JobState.SUCCEEDED for d in unique_deps)
                all_terminal = all(dep_states[d] in TERMINAL_JOB_STATES for d in unique_deps)

                if all_succeeded:
                    initial_state = JobState.QUEUED
                elif failed_dep is not None and spec.on_dep_fail == "cancel":
                    initial_state = JobState.DEP_FAILED
                    finished_at = ts
                    failure_reason = (
                        f"dependency {failed_dep[0]} ended in {failed_dep[1].value}"
                    )
                elif all_terminal and spec.on_dep_fail in ("run", "continue"):
                    initial_state = JobState.QUEUED
                else:
                    initial_state = JobState.PENDING

            spec_to_store = JobSpec.from_dict(spec.to_dict())
            spec_to_store.depends_on = unique_deps

            if spec_to_store.est_sec_auto and spec_to_store.label.strip():
                target_label = spec_to_store.label.strip()
                raw_chip = (
                    spec_to_store.require.get("chip_family")
                    or spec_to_store.require.get("chip")
                )
                if not isinstance(raw_chip, str):
                    raw_chip = (
                        spec_to_store.prefer.get("chip_family")
                        or spec_to_store.prefer.get("chip")
                    )
                chip_hint = raw_chip if isinstance(raw_chip, str) else None
                hist_rows = tx.execute(
                    """
                    SELECT j.spec_json, j.started_at, j.finished_at, n.caps_json
                    FROM jobs j
                    LEFT JOIN nodes n ON n.node_id = j.node_id
                    WHERE j.state = ?
                      AND j.started_at IS NOT NULL
                      AND j.finished_at IS NOT NULL
                      AND json_extract(j.spec_json, '$.label') = ?
                    ORDER BY j.finished_at DESC, j.job_id DESC
                    LIMIT 200
                    """,
                    (str(JobState.SUCCEEDED), target_label),
                ).fetchall()
                calibrated = self._estimate_duration_from_rows(
                    hist_rows, target_label, chip_family=chip_hint
                )
                if calibrated is not None:
                    orig_default_max_wait = max(
                        1800.0, 3.0 * max(1.0, float(spec_to_store.est_sec))
                    )
                    spec_to_store.est_sec = calibrated
                    if (
                        spec_to_store.max_wait_sec is None
                        or abs(float(spec_to_store.max_wait_sec) - orig_default_max_wait)
                        < 1e-9
                    ):
                        spec_to_store.max_wait_sec = max(1800.0, 3.0 * calibrated)

            tx.execute(
                """
                INSERT INTO jobs (
                    job_id, queue, state, priority, est_sec, max_wait_sec, max_jumps,
                    workload_class, spec_json, created_at, enqueued_at, started_at,
                    finished_at, not_before, node_id, fencing_token, lease_expires_at,
                    cancel_requested, attempts, jumps_suffered, exit_code,
                    failure_reason, receipt_json, artifact_ids_json,
                    dedupe_key, tags_json, last_output_at, last_log_line,
                    owner, preemptible
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, NULL,
                    ?, NULL, NULL, 0, NULL,
                    0, 0, 0, NULL,
                    ?, NULL, '[]',
                    ?, ?, NULL, NULL,
                    ?, ?
                )
                """,
                (
                    jid,
                    spec_to_store.queue,
                    str(initial_state),
                    int(spec_to_store.priority),
                    float(spec_to_store.est_sec),
                    float(spec_to_store.effective_max_wait_sec),
                    int(spec_to_store.max_jumps),
                    str(spec_to_store.workload_class),
                    json.dumps(spec_to_store.to_dict(), sort_keys=True),
                    ts,
                    ts,
                    finished_at,
                    failure_reason,
                    spec_to_store.dedupe_key,
                    json.dumps(list(spec_to_store.tags)),
                    spec_to_store.owner,
                    int(bool(spec_to_store.preemptible)),
                ),
            )
            for dep_id in unique_deps:
                tx.execute(
                    "INSERT INTO job_deps (job_id, dep_job_id) VALUES (?, ?)",
                    (jid, dep_id),
                )
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            assert row is not None
            return self._row_to_job(row), False

    def submit_job(
        self,
        spec: JobSpec,
        *,
        job_id: str | None = None,
        now: float | None = None,
    ) -> JobRecord:
        job, _ = self.submit_job_with_dedupe(spec, job_id=job_id, now=now)
        return job

    def claim_next_job(
        self,
        node_id: str,
        now: float | None = None,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        policy: SchedulingPolicy | None = None,
        *,
        telemetry: NodeTelemetry | None = None,
    ) -> ClaimResult:
        ttl_sec = _validate_lease_ttl(lease_ttl_sec)
        ts = float(now if now is not None else time.time())
        sched: SchedulingPolicy = policy if policy is not None else BoPFAgedSJFPolicy()

        with self._write_tx() as tx:
            node_row = tx.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if node_row is None:
                raise NotFoundError(f"node {node_id!r} not found")
            node = self._row_to_node(node_row)

            if telemetry is not None:
                node.telemetry = telemetry
                node.last_heartbeat_at = ts
                node.status = "online"
                tx.execute(
                    """
                    UPDATE nodes
                    SET telemetry_json = ?, last_heartbeat_at = ?, status = 'online'
                    WHERE node_id = ?
                    """,
                    (json.dumps(telemetry.to_dict(), sort_keys=True), ts, node_id),
                )

            # Clear stale strict reservation if that job is no longer queued/ready now.
            if node.reserved_strict_job_id is not None:
                res_row = tx.execute(
                    "SELECT state, not_before FROM jobs WHERE job_id = ?",
                    (node.reserved_strict_job_id,),
                ).fetchone()
                is_stale = (
                    res_row is None
                    or str(res_row["state"]) != str(JobState.QUEUED)
                    or (
                        res_row["not_before"] is not None
                        and float(res_row["not_before"]) > ts
                    )
                )
                if is_stale:
                    node.reserved_strict_job_id = None
                    tx.execute(
                        "UPDATE nodes SET reserved_strict_job_id = NULL WHERE node_id = ?",
                        (node_id,),
                    )

            queue_rows = tx.execute("SELECT * FROM queues").fetchall()
            queues = {str(r["name"]): self._row_to_queue(r) for r in queue_rows}

            owner_rows = tx.execute("SELECT * FROM owners").fetchall()
            owner_configs = {str(r["owner"]): self._row_to_owner(r) for r in owner_rows}
            owner_usage = self._compute_owner_usage_locked(tx, ts)

            active_rows = tx.execute(
                "SELECT * FROM jobs WHERE state = ?", (str(JobState.RUNNING),)
            ).fetchall()
            all_active = [self._row_to_job(r) for r in active_rows]
            active_on_node = [j for j in all_active if j.node_id == node_id]

            queued_rows = tx.execute(
                """
                SELECT * FROM jobs
                WHERE state = ? AND (not_before IS NULL OR not_before <= ?)
                ORDER BY priority ASC, enqueued_at ASC, job_id ASC
                """,
                (str(JobState.QUEUED), ts),
            ).fetchall()
            queued_jobs = [self._row_to_job(r) for r in queued_rows]

            def _run_select() -> Any:
                if isinstance(sched, BoPFAgedSJFPolicy):
                    return sched.select_next_job(
                        node,
                        queues,
                        queued_jobs,
                        active_on_node,
                        all_active,
                        ts,
                        owner_configs=owner_configs,
                        owner_usage_sec=owner_usage,
                    )
                return sched.select_next_job(
                    node,
                    queues,
                    queued_jobs,
                    active_on_node,
                    all_active,
                    ts,
                )

            selection = _run_select()

            # If a strict reservation is held yet the reserved job can neither be admitted
            # nor still needs strict drain (e.g. its queue was paused or node state changed),
            # clear the stale reservation and re-run selection once so eligible jobs proceed.
            if (
                node.reserved_strict_job_id is not None
                and selection.selected_job is None
                and not selection.needs_strict_drain
            ):
                node.reserved_strict_job_id = None
                tx.execute(
                    "UPDATE nodes SET reserved_strict_job_id = NULL WHERE node_id = ?",
                    (node_id,),
                )
                selection = _run_select()

            # Automatic safe preemption (fs-yard): if no job could be admitted directly,
            # check whether a higher-priority waiter outranks a running --preemptible
            # non-strict job on this node by >= queue.preempt_priority_margin.
            if (
                selection.selected_job is None
                and active_on_node
                and queued_jobs
                and isinstance(sched, BoPFAgedSJFPolicy)
            ):
                preempt_pair = sched.find_preemption_victim(
                    node,
                    queues,
                    queued_jobs,
                    active_on_node,
                    ts,
                    owner_configs=owner_configs,
                    owner_usage_sec=owner_usage,
                )
                if preempt_pair is not None:
                    victim, contender = preempt_pair
                    tx.execute(
                        """
                        UPDATE jobs
                        SET preempt_requested = 1, preempted_by = ?
                        WHERE job_id = ? AND state = ? AND preempt_requested = 0
                        """,
                        (contender.job_id, victim.job_id, str(JobState.RUNNING)),
                    )

            if selection.needs_strict_drain and selection.reserved_job is not None:
                tx.execute(
                    "UPDATE nodes SET reserved_strict_job_id = ? WHERE node_id = ?",
                    (selection.reserved_job.job_id, node_id),
                )
                return ClaimResult(
                    job=None,
                    needs_strict_drain=True,
                    reserved_job_id=selection.reserved_job.job_id,
                    retry_after_sec=0.5,
                    reason=selection.reason,
                )

            if selection.selected_job is None:
                return ClaimResult(
                    job=None,
                    needs_strict_drain=False,
                    reason=selection.reason or "no_eligible_jobs",
                )

            claimed = selection.selected_job
            new_token = claimed.fencing_token + 1
            new_attempts = claimed.attempts + 1
            lease_expires = ts + ttl_sec
            is_strict_claim = (
                claimed.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                or claimed.quiesce == QuiesceMode.STRICT
            )
            initial_phase = "quiescing" if is_strict_claim else "running"

            tx.execute(
                """
                UPDATE jobs
                SET state = ?,
                    node_id = ?,
                    fencing_token = ?,
                    attempts = ?,
                    started_at = ?,
                    lease_expires_at = ?,
                    cancel_requested = 0,
                    failure_reason = NULL,
                    phase = ?,
                    paused_since = NULL,
                    paused_sec = 0.0,
                    paused_count = 0,
                    contended_midrun = 0,
                    preempt_requested = 0
                WHERE job_id = ? AND state = ?
                """,
                (
                    str(JobState.RUNNING),
                    node_id,
                    new_token,
                    new_attempts,
                    ts,
                    lease_expires,
                    initial_phase,
                    claimed.job_id,
                    str(JobState.QUEUED),
                ),
            )

            # Unconditionally clear any strict reservation referencing the claimed job
            # across all nodes (including sibling nodes).
            tx.execute(
                "UPDATE nodes SET reserved_strict_job_id = NULL WHERE reserved_strict_job_id = ?",
                (claimed.job_id,),
            )

            # Persist exact BoPF jumps_suffered for eligible older same-queue waiters.
            if selection.jumped_job_ids:
                tx.executemany(
                    """
                    UPDATE jobs
                    SET jumps_suffered = jumps_suffered + 1
                    WHERE job_id = ? AND state = ?
                    """,
                    [(jid, str(JobState.QUEUED)) for jid in selection.jumped_job_ids],
                )

            claimed_row = tx.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (claimed.job_id,)
            ).fetchone()
            assert claimed_row is not None
            return ClaimResult(
                job=self._row_to_job(claimed_row),
                needs_strict_drain=False,
                reason="claimed",
            )

    def verify_job_fencing(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        now: float | None = None,
    ) -> JobRecord:
        """Verify that (node_id, fencing_token) holds an active, unexpired lease."""
        ts = float(now if now is not None else time.time())
        rows = self._read_execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"job {job_id!r} not found")
        job = self._row_to_job(rows[0])
        self._assert_fencing(job, node_id, fencing_token, ts)
        return job

    @staticmethod
    def _assert_fencing(
        job: JobRecord,
        node_id: str,
        fencing_token: int,
        now: float,
        *,
        check_expiry: bool = True,
    ) -> None:
        if job.state != JobState.RUNNING:
            raise FencingAbortError(
                f"job {job.job_id} is no longer running (state={job.state.value})"
            )
        if job.node_id != node_id:
            raise FencingAbortError(
                f"node_id mismatch for job {job.job_id}: expected {job.node_id!r}, got {node_id!r}"
            )
        if job.fencing_token != fencing_token:
            raise FencingAbortError(
                f"stale fencing_token for job {job.job_id}: expected {job.fencing_token}, got {fencing_token}"
            )
        if check_expiry and job.lease_expires_at is not None and now > job.lease_expires_at:
            raise FencingAbortError(
                f"lease expired for job {job.job_id} at {job.lease_expires_at:.3f} (now={now:.3f})"
            )

    def update_job_liveness(
        self,
        job_id: str,
        fencing_token: int,
        *,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
    ) -> bool:
        """Persist live output timestamp and sanitized tail line for an active job lease."""
        parsed_out = _validate_optional_finite_float(last_output_at, "last_output_at")
        if last_log_line is not None and not isinstance(last_log_line, str):
            raise ValidationError("last_log_line must be a string or None")
        sanitized_line = sanitize_log_line(last_log_line)

        with self._write_tx() as tx:
            row = tx.execute(
                "SELECT state, fencing_token, last_output_at, last_log_line, phase FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if (
                row is None
                or str(row["state"]) != str(JobState.RUNNING)
                or int(row["fencing_token"]) != int(fencing_token)
            ):
                return False
            next_out = parsed_out if parsed_out is not None else row["last_output_at"]
            next_line = sanitized_line if sanitized_line else row["last_log_line"]
            next_phase = "running" if row["phase"] == "quiescing" else row["phase"]
            cur = tx.execute(
                """
                UPDATE jobs
                SET last_output_at = ?, last_log_line = ?, phase = ?
                WHERE job_id = ? AND state = ? AND fencing_token = ?
                """,
                (next_out, next_line, next_phase, job_id, str(JobState.RUNNING), int(fencing_token)),
            )
            return cur.rowcount > 0

    def renew_lease(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        now: float | None = None,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        *,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        contended_midrun: bool | None = None,
        paused_since: float | None = None,
        paused_sec: float | None = None,
        paused_count: int | None = None,
    ) -> dict[str, Any]:
        ttl_sec = _validate_lease_ttl(lease_ttl_sec)
        parsed_out = _validate_optional_finite_float(last_output_at, "last_output_at")
        parsed_paused_since = _validate_optional_finite_float(paused_since, "paused_since")
        parsed_paused_sec = _validate_optional_finite_float(paused_sec, "paused_sec")
        if parsed_paused_sec is not None and parsed_paused_sec < 0.0:
            raise ValidationError("paused_sec must be >= 0")
        parsed_paused_count: int | None = None
        if paused_count is not None:
            if isinstance(paused_count, bool) or not isinstance(paused_count, int):
                raise ValidationError("paused_count must be an integer or None")
            if paused_count < 0:
                raise ValidationError("paused_count must be >= 0")
            parsed_paused_count = int(paused_count)
        if last_log_line is not None and not isinstance(last_log_line, str):
            raise ValidationError("last_log_line must be a string or None")
        if phase is not None and not isinstance(phase, str):
            raise ValidationError("phase must be a string or None")
        if contended_midrun is not None and not isinstance(contended_midrun, bool):
            raise ValidationError("contended_midrun must be a boolean or None")
        sanitized_line = sanitize_log_line(last_log_line)
        cleaned_phase = phase.strip() if isinstance(phase, str) and phase.strip() else None
        ts = float(now if now is not None else time.time())

        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=True)

            new_expiry = ts + ttl_sec
            next_out = parsed_out if parsed_out is not None else job.last_output_at
            next_line = sanitized_line if sanitized_line else job.last_log_line
            next_phase = cleaned_phase if cleaned_phase is not None else job.phase
            next_started_at = (
                ts
                if (job.phase == "quiescing" and next_phase == "running")
                else job.started_at
            )
            next_contended = (
                True
                if contended_midrun is True
                else (False if contended_midrun is False else bool(job.contended_midrun))
            )
            if next_phase == "paused":
                next_paused_since = (
                    parsed_paused_since
                    if parsed_paused_since is not None
                    else (job.paused_since if job.paused_since is not None else ts)
                )
            else:
                next_paused_since = None
            next_paused_sec = (
                parsed_paused_sec if parsed_paused_sec is not None else float(job.paused_sec)
            )
            next_paused_count = (
                parsed_paused_count if parsed_paused_count is not None else int(job.paused_count)
            )
            tx.execute(
                """
                UPDATE jobs
                SET lease_expires_at = ?, last_output_at = ?, last_log_line = ?,
                    phase = ?, paused_since = ?, paused_sec = ?, paused_count = ?,
                    started_at = ?, contended_midrun = ?
                WHERE job_id = ?
                """,
                (
                    new_expiry,
                    next_out,
                    next_line,
                    next_phase,
                    next_paused_since,
                    next_paused_sec,
                    next_paused_count,
                    next_started_at,
                    int(next_contended),
                    job_id,
                ),
            )
            preempt_req = bool(job.preempt_requested)
            preempted_by = job.preempted_by
            # Also evaluate automatic preemption on heartbeat so running preemptible victims
            # observe higher-priority waiters promptly even between node claim polls.
            if (
                not preempt_req
                and not job.cancel_requested
                and job.preemptible
                and job.workload_class != WorkloadClass.EXCLUSIVE_BENCH
                and job.quiesce != QuiesceMode.STRICT
            ):
                node_row = tx.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if node_row is not None:
                    node_obj = self._row_to_node(node_row)
                    q_rows = tx.execute("SELECT * FROM queues").fetchall()
                    q_map = {str(r["name"]): self._row_to_queue(r) for r in q_rows}
                    o_rows = tx.execute("SELECT * FROM owners").fetchall()
                    o_map = {str(r["owner"]): self._row_to_owner(r) for r in o_rows}
                    o_usage = self._compute_owner_usage_locked(tx, ts)
                    act_rows = tx.execute(
                        "SELECT * FROM jobs WHERE state = ? AND node_id = ?",
                        (str(JobState.RUNNING), node_id),
                    ).fetchall()
                    act_on_node = [self._row_to_job(r) for r in act_rows]
                    q_job_rows = tx.execute(
                        "SELECT * FROM jobs WHERE state = ? AND (not_before IS NULL OR not_before <= ?)",
                        (str(JobState.QUEUED), ts),
                    ).fetchall()
                    q_jobs = [self._row_to_job(r) for r in q_job_rows]
                    pair = BoPFAgedSJFPolicy().find_preemption_victim(
                        node_obj,
                        q_map,
                        q_jobs,
                        act_on_node,
                        ts,
                        owner_configs=o_map,
                        owner_usage_sec=o_usage,
                    )
                    if pair is not None and pair[0].job_id == job_id:
                        preempt_req = True
                        preempted_by = pair[1].job_id
                        tx.execute(
                            "UPDATE jobs SET preempt_requested = 1, preempted_by = ? WHERE job_id = ?",
                            (preempted_by, job_id),
                        )
            result_hb: dict[str, Any] = {
                "abort": False,
                "cancel_requested": bool(job.cancel_requested),
                "lease_expires_at": new_expiry,
            }
            if preempt_req:
                result_hb["preempt_requested"] = True
                result_hb["preempted_by"] = preempted_by
            return result_hb

    def release_claim(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        reason: str = "external_flock_busy",
        now: float | None = None,
    ) -> JobRecord:
        """Requeue a claimed job without burning retries or consuming attempts.

        Used when an agent hits BlockingIOError on a non-blocking legacy flock so
        sibling nodes can claim the job immediately while the old fencing token
        remains permanently invalidated. If cancellation was already requested
        for the job, transitions directly to CANCELLED and cascades dependents
        instead of resurrecting it.
        """
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=False)

            next_token = job.fencing_token + 1
            if job.cancel_requested:
                final_reason = job.failure_reason or reason or "cancelled"
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        finished_at = ?,
                        lease_expires_at = NULL,
                        fencing_token = ?,
                        failure_reason = ?
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.CANCELLED),
                        ts,
                        next_token,
                        final_reason,
                        job_id,
                    ),
                )
                tx.execute(
                    "UPDATE nodes SET reserved_strict_job_id = NULL WHERE reserved_strict_job_id = ?",
                    (job_id,),
                )
                self._resolve_dependents_locked(tx, job_id, JobState.CANCELLED, ts)
            else:
                restored_attempts = max(0, job.attempts - 1)
                preempt_by_val = job.preempted_by
                if reason.startswith("preempted_by:") and not preempt_by_val:
                    preempt_by_val = reason.split(":", 1)[1].strip() or "operator"
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        started_at = NULL,
                        lease_expires_at = NULL,
                        attempts = ?,
                        fencing_token = ?,
                        failure_reason = ?,
                        last_output_at = NULL,
                        last_log_line = NULL,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = 0.0,
                        paused_count = 0,
                        last_probe_at = ?,
                        contended_midrun = 0,
                        preempt_requested = 0,
                        preempted_by = ?
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.QUEUED),
                        restored_attempts,
                        next_token,
                        reason,
                        ts,
                        preempt_by_val,
                        job_id,
                    ),
                )
                tx.execute(
                    "UPDATE nodes SET reserved_strict_job_id = NULL WHERE reserved_strict_job_id = ?",
                    (job_id,),
                )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def add_job_artifact(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        artifact_name: str,
        *,
        now: float | None = None,
    ) -> JobRecord:
        """Register an uploaded artifact name for an actively leased job."""
        if not isinstance(artifact_name, str) or not artifact_name.strip():
            raise ValidationError("artifact_name must be a non-empty string")
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=False)
            artifacts = list(job.artifact_ids)
            if artifact_name not in artifacts:
                artifacts.append(artifact_name)
            tx.execute(
                "UPDATE jobs SET artifact_ids_json = ? WHERE job_id = ?",
                (json.dumps(artifacts), job_id),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def _resolve_dependents_locked(
        self,
        tx: sqlite3.Connection,
        completed_job_id: str,
        completed_state: JobState,
        now: float,
    ) -> None:
        """Cascade DAG unlocks (pending -> queued) and failures (pending -> dep_failed)."""
        frontier: deque[tuple[str, JobState]] = deque([(completed_job_id, completed_state)])
        while frontier:
            parent_id, parent_state = frontier.popleft()
            child_rows = tx.execute(
                "SELECT job_id FROM job_deps WHERE dep_job_id = ?",
                (parent_id,),
            ).fetchall()
            for crow in child_rows:
                child_id = str(crow["job_id"])
                job_row = tx.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (child_id,)
                ).fetchone()
                if job_row is None or str(job_row["state"]) != str(JobState.PENDING):
                    continue
                child = self._row_to_job(job_row)

                all_dep_rows = tx.execute(
                    """
                    SELECT j.job_id, j.state
                    FROM job_deps d
                    JOIN jobs j ON j.job_id = d.dep_job_id
                    WHERE d.job_id = ?
                    """,
                    (child_id,),
                ).fetchall()
                dep_states = {str(r["job_id"]): JobState(str(r["state"])) for r in all_dep_rows}

                any_failed = any(st in FAILED_JOB_STATES for st in dep_states.values())
                all_succeeded = all(st == JobState.SUCCEEDED for st in dep_states.values())
                all_terminal = all(st in TERMINAL_JOB_STATES for st in dep_states.values())

                if any_failed and child.on_dep_fail == "cancel":
                    reason = f"dependency {parent_id} ended in {parent_state.value}"
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?, finished_at = ?, failure_reason = ?
                        WHERE job_id = ? AND state = ?
                        """,
                        (
                            str(JobState.DEP_FAILED),
                            now,
                            reason,
                            child_id,
                            str(JobState.PENDING),
                        ),
                    )
                    frontier.append((child_id, JobState.DEP_FAILED))
                elif all_succeeded or (
                    all_terminal and child.on_dep_fail in ("run", "continue")
                ):
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?, enqueued_at = ?
                        WHERE job_id = ? AND state = ?
                        """,
                        (
                            str(JobState.QUEUED),
                            now,
                            child_id,
                            str(JobState.PENDING),
                        ),
                    )

    def complete_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        state: JobState | str,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        receipt: dict[str, Any] | JobReceipt | None = None,
        now: float | None = None,
        *,
        artifact_ids: list[str] | None = None,
    ) -> JobRecord:
        try:
            final_state = state if isinstance(state, JobState) else JobState(str(state))
        except ValueError as exc:
            raise ValidationError(f"invalid completion state {state!r}") from exc
        if final_state not in TERMINAL_JOB_STATES:
            raise ValidationError(
                f"completion state must be terminal, got {final_state.value!r}"
            )

        ts = float(now if now is not None else time.time())
        receipt_dict: dict[str, Any] | None = (
            receipt.to_dict()
            if isinstance(receipt, JobReceipt)
            else (dict(receipt) if isinstance(receipt, Mapping) else None)
        )

        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            self._assert_fencing(job, node_id, fencing_token, ts, check_expiry=False)

            merged_artifacts = list(job.artifact_ids)
            if artifact_ids:
                for aid in artifact_ids:
                    if aid not in merged_artifacts:
                        merged_artifacts.append(aid)

            is_strict_job = (
                job.quiesce == QuiesceMode.STRICT
                or job.workload_class == WorkloadClass.EXCLUSIVE_BENCH
            )
            midrun_invalid = False
            midrun_reason: str | None = None
            if is_strict_job and receipt_dict is not None:
                raw_extra = receipt_dict.get("extra")
                extra_copy: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
                eval_invalid, eval_reason = evaluate_midrun_contention(receipt_dict)
                if eval_invalid:
                    midrun_invalid = True
                    midrun_reason = str(extra_copy.get("invalid_reason") or eval_reason or "midrun_contention:external")
                    extra_copy["midrun_contended"] = True
                    extra_copy["invalid_reason"] = midrun_reason
                    receipt_dict["extra"] = extra_copy
                    receipt_dict["valid_row61"] = False
                elif (
                    receipt_dict.get("valid_row61") is False
                    and (
                        extra_copy.get("midrun_contended") is True
                        or (
                            isinstance(extra_copy.get("invalid_reason"), str)
                            and str(extra_copy.get("invalid_reason")).startswith("midrun_contention:")
                        )
                    )
                ):
                    midrun_invalid = True
                    midrun_reason = str(extra_copy.get("invalid_reason") or "midrun_contention:external")

            queue_default_rerun = 0
            if is_strict_job:
                q_row = tx.execute(
                    "SELECT default_rerun_on_contention FROM queues WHERE name = ?",
                    (job.queue,),
                ).fetchone()
                if q_row is not None and q_row["default_rerun_on_contention"] is not None:
                    queue_default_rerun = max(0, int(q_row["default_rerun_on_contention"]))
            max_contention_reruns = max(int(job.rerun_on_contention), queue_default_rerun)
            prior_receipts = list(job.prior_receipts)

            can_rerun_contention = (
                final_state == JobState.SUCCEEDED
                and is_strict_job
                and midrun_invalid
                and not job.cancel_requested
                and len(prior_receipts) < max_contention_reruns
            )

            # Explicit retry policy: retry retriable failures while attempts <= retries.
            can_retry = (
                final_state in _RETRIABLE_COMPLETE_STATES
                and not job.cancel_requested
                and job.attempts <= job.retries
            )
            if can_rerun_contention and receipt_dict is not None:
                prior_receipts.append(dict(receipt_dict))
                receipt_json = json.dumps(receipt_dict, sort_keys=True)
                not_before = (
                    ts + float(job.retry_backoff_sec)
                    if job.retry_backoff_sec > 0.0
                    else None
                )
                next_token = job.fencing_token + 1
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        started_at = NULL,
                        lease_expires_at = NULL,
                        fencing_token = ?,
                        enqueued_at = ?,
                        not_before = ?,
                        jumps_suffered = 0,
                        exit_code = ?,
                        failure_reason = ?,
                        receipt_json = ?,
                        artifact_ids_json = ?,
                        last_output_at = NULL,
                        last_log_line = NULL,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = 0.0,
                        paused_count = 0,
                        last_probe_at = ?,
                        contended_midrun = 0,
                        prior_receipts_json = ?
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.QUEUED),
                        next_token,
                        ts,
                        not_before,
                        exit_code,
                        midrun_reason or "midrun_contention:external",
                        receipt_json,
                        json.dumps(merged_artifacts),
                        ts,
                        json.dumps(prior_receipts, sort_keys=True),
                        job_id,
                    ),
                )
            elif can_retry:
                receipt_json = (
                    json.dumps(receipt_dict, sort_keys=True) if receipt_dict is not None else None
                )
                not_before = (
                    ts + float(job.retry_backoff_sec)
                    if job.retry_backoff_sec > 0.0
                    else None
                )
                next_token = job.fencing_token + 1
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        node_id = NULL,
                        started_at = NULL,
                        lease_expires_at = NULL,
                        fencing_token = ?,
                        enqueued_at = ?,
                        not_before = ?,
                        jumps_suffered = 0,
                        exit_code = ?,
                        failure_reason = ?,
                        receipt_json = ?,
                        artifact_ids_json = ?,
                        last_output_at = NULL,
                        last_log_line = NULL,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = 0.0,
                        paused_count = 0,
                        contended_midrun = 0
                    WHERE job_id = ?
                    """,
                    (
                        str(JobState.QUEUED),
                        next_token,
                        ts,
                        not_before,
                        exit_code,
                        failure_reason,
                        receipt_json,
                        json.dumps(merged_artifacts),
                        job_id,
                    ),
                )
            else:
                if prior_receipts and receipt_dict is not None:
                    raw_extra = receipt_dict.get("extra")
                    extra_copy = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
                    extra_copy["prior_receipts"] = [dict(r) for r in prior_receipts]
                    receipt_dict["extra"] = extra_copy
                receipt_json = (
                    json.dumps(receipt_dict, sort_keys=True) if receipt_dict is not None else None
                )
                final_contended = bool(midrun_invalid)
                final_paused_sec = float(job.paused_sec)
                final_paused_count = int(job.paused_count)
                if isinstance(receipt_dict, Mapping):
                    raw_ps = receipt_dict.get("paused_sec")
                    if raw_ps is not None and not isinstance(raw_ps, bool):
                        try:
                            final_paused_sec = max(0.0, float(raw_ps))
                        except (TypeError, ValueError):
                            pass
                    raw_pc = receipt_dict.get("paused_count")
                    if raw_pc is not None and not isinstance(raw_pc, bool):
                        try:
                            final_paused_count = max(0, int(raw_pc))
                        except (TypeError, ValueError):
                            pass
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        finished_at = ?,
                        lease_expires_at = NULL,
                        exit_code = ?,
                        failure_reason = ?,
                        receipt_json = ?,
                        artifact_ids_json = ?,
                        phase = NULL,
                        paused_since = NULL,
                        paused_sec = ?,
                        paused_count = ?,
                        contended_midrun = ?,
                        prior_receipts_json = ?
                    WHERE job_id = ?
                    """,
                    (
                        str(final_state),
                        ts,
                        exit_code,
                        failure_reason,
                        receipt_json,
                        json.dumps(merged_artifacts),
                        final_paused_sec,
                        final_paused_count,
                        int(final_contended),
                        json.dumps(prior_receipts, sort_keys=True),
                        job_id,
                    ),
                )
                self._resolve_dependents_locked(tx, job_id, final_state, ts)

            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def reap_expired_leases(self, now: float | None = None) -> list[JobRecord]:
        """Expire stale running leases and requeue only idempotent opt-in jobs."""
        ts = float(now if now is not None else time.time())
        affected: list[JobRecord] = []

        with self._write_tx() as tx:
            rows = tx.execute(
                """
                SELECT * FROM jobs
                WHERE state = ? AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?
                ORDER BY lease_expires_at ASC
                """,
                (str(JobState.RUNNING), ts),
            ).fetchall()

            for row in rows:
                job = self._row_to_job(row)
                next_token = job.fencing_token + 1
                if job.retry_on_lease_loss and not job.cancel_requested and job.attempts <= job.retries:
                    not_before = (
                        ts + float(job.retry_backoff_sec)
                        if job.retry_backoff_sec > 0.0
                        else None
                    )
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?,
                            node_id = NULL,
                            started_at = NULL,
                            lease_expires_at = NULL,
                            fencing_token = ?,
                            enqueued_at = ?,
                            not_before = ?,
                            jumps_suffered = 0,
                            failure_reason = 'lease_expired_requeued',
                            last_output_at = NULL,
                            last_log_line = NULL,
                            phase = NULL,
                            paused_since = NULL,
                            paused_sec = 0.0,
                            paused_count = 0
                        WHERE job_id = ?
                        """,
                        (str(JobState.QUEUED), next_token, ts, not_before, job.job_id),
                    )
                else:
                    tx.execute(
                        """
                        UPDATE jobs
                        SET state = ?,
                            finished_at = ?,
                            lease_expires_at = NULL,
                            fencing_token = ?,
                            failure_reason = 'lease_expired',
                            phase = NULL,
                            paused_since = NULL
                        WHERE job_id = ?
                        """,
                        (str(JobState.LEASE_LOST), ts, next_token, job.job_id),
                    )
                    self._resolve_dependents_locked(tx, job.job_id, JobState.LEASE_LOST, ts)

                updated = tx.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job.job_id,)
                ).fetchone()
                if updated is not None:
                    affected.append(self._row_to_job(updated))

            # Clear any strict reservation whose job is no longer queued/ready now.
            tx.execute(
                """
                UPDATE nodes
                SET reserved_strict_job_id = NULL
                WHERE reserved_strict_job_id IS NOT NULL
                  AND reserved_strict_job_id NOT IN (
                      SELECT job_id FROM jobs
                      WHERE state = ? AND (not_before IS NULL OR not_before <= ?)
                  )
                """,
                (str(JobState.QUEUED), ts),
            )

        return affected

    def tune_job(
        self,
        job_id: str,
        updates: Mapping[str, Any],
        now: float | None = None,
        *,
        relax_require: Sequence[str] | None = None,
    ) -> JobRecord:
        """Live-update scheduling knobs for a queued or pending job.

        Optional ``relax_require`` moves listed selector keys (or ``"all"``) from
        ``require`` into ``prefer`` atomically inside the write transaction.
        """
        if not isinstance(updates, Mapping):
            raise ValidationError("updates must be a mapping")
        unknown = set(updates.keys()) - _TUNABLE_JOB_FIELDS
        if unknown:
            raise ValidationError(f"unsupported tune fields: {sorted(unknown)}")
        relax_keys = [str(k).strip() for k in (relax_require or ()) if str(k).strip()]
        if not updates and not relax_keys:
            return self.get_job(job_id)

        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            if job.state not in (JobState.QUEUED, JobState.PENDING):
                raise ConflictError(
                    f"cannot tune job {job_id!r} in state {job.state.value!r}"
                )

            spec_dict = job.spec.to_dict()
            for key, value in updates.items():
                spec_dict[key] = value
            if relax_keys:
                req_map = dict(spec_dict.get("require") or {})
                pref_map = dict(spec_dict.get("prefer") or {})
                target_keys = list(req_map.keys()) if "all" in relax_keys else relax_keys
                for rk in target_keys:
                    if rk in req_map:
                        val = req_map.pop(rk)
                        if rk not in pref_map:
                            pref_map[rk] = val
                spec_dict["require"] = req_map
                spec_dict["prefer"] = pref_map
            # fs-8yh1: Tuning --quiesce soft|none on an exclusive_bench job must relax
            # strict admission instead of staying forced-strict via workload_class.
            if (
                "quiesce" in updates
                and str(spec_dict.get("quiesce", "")).lower() in ("soft", "none", "headroom")
                and str(spec_dict.get("workload_class", "")).lower() == "exclusive_bench"
            ):
                spec_dict["workload_class"] = WorkloadClass.GPU_DECODE.value
            new_spec = JobSpec.from_dict(spec_dict)
            new_spec.validate()

            queue_changed = new_spec.queue != job.queue
            if queue_changed:
                self._ensure_queue_exists_locked(tx, new_spec.queue, new_spec.workload_class, ts)

            new_jumps = 0 if queue_changed else job.jumps_suffered

            tx.execute(
                """
                UPDATE jobs
                SET queue = ?,
                    priority = ?,
                    est_sec = ?,
                    max_wait_sec = ?,
                    max_jumps = ?,
                    workload_class = ?,
                    spec_json = ?,
                    jumps_suffered = ?
                WHERE job_id = ?
                """,
                (
                    new_spec.queue,
                    int(new_spec.priority),
                    float(new_spec.est_sec),
                    float(new_spec.effective_max_wait_sec),
                    int(new_spec.max_jumps),
                    new_spec.workload_class.value,
                    json.dumps(new_spec.to_dict(), sort_keys=True),
                    new_jumps,
                    job_id,
                ),
            )
            tx.execute(
                "UPDATE nodes SET reserved_strict_job_id = NULL WHERE reserved_strict_job_id = ?",
                (job_id,),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def preempt_job(
        self,
        job_id: str,
        *,
        requeue: bool = True,
        reason: str = "preempted_by:operator",
        now: float | None = None,
    ) -> JobRecord:
        """Explicit operator override to cooperatively preempt a running job (fs-yard)."""
        ts = float(now if now is not None else time.time())
        cleaned_reason = sanitize_log_line(reason, max_len=200) or "preempted_by:operator"
        if not requeue:
            return self.cancel_job(job_id, now=ts, reason=cleaned_reason)
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)
            if job.state != JobState.RUNNING:
                raise ConflictError(
                    f"cannot preempt job {job_id!r} in state {job.state.value!r}; job must be running"
                )
            tx.execute(
                """
                UPDATE jobs
                SET preempt_requested = 1,
                    preempted_by = ?,
                    failure_reason = ?
                WHERE job_id = ?
                """,
                (cleaned_reason, cleaned_reason, job_id),
            )
            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    def cancel_job(
        self,
        job_id: str,
        now: float | None = None,
        *,
        reason: str | None = None,
    ) -> JobRecord:
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            row = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            job = self._row_to_job(row)

            if job.state in (JobState.QUEUED, JobState.PENDING):
                tx.execute(
                    """
                    UPDATE jobs
                    SET state = ?,
                        finished_at = ?,
                        cancel_requested = 1,
                        failure_reason = ?
                    WHERE job_id = ?
                    """,
                    (str(JobState.CANCELLED), ts, reason or "cancelled", job_id),
                )
                tx.execute(
                    "UPDATE nodes SET reserved_strict_job_id = NULL WHERE reserved_strict_job_id = ?",
                    (job_id,),
                )
                self._resolve_dependents_locked(tx, job_id, JobState.CANCELLED, ts)
            elif job.state == JobState.RUNNING:
                tx.execute(
                    """
                    UPDATE jobs
                    SET cancel_requested = 1,
                        failure_reason = COALESCE(?, failure_reason, 'cancel_requested')
                    WHERE job_id = ?
                    """,
                    (reason, job_id),
                )

            updated = tx.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return self._row_to_job(updated)

    # ------------------------------------------------------------------
    # Read-Only Queries (Strictly Zero Mutations)
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> JobRecord:
        rows = self._read_execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"job {job_id!r} not found")
        return self._row_to_job(rows[0])

    def list_jobs(
        self,
        *,
        state: JobState | str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        group: str | None = None,
        tag: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if state is not None:
            clauses.append("state = ?")
            params.append(str(state))
        elif not include_terminal:
            placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
            clauses.append(f"state IN ({placeholders})")
            params.extend(str(s) for s in ACTIVE_JOB_STATES)
        if queue is not None:
            clauses.append("queue = ?")
            params.append(queue)
        if node_id is not None:
            clauses.append("node_id = ?")
            params.append(node_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM jobs {where} "
            "ORDER BY created_at DESC, job_id DESC"
        )
        needs_post_filter = (group is not None) or (tag is not None)
        if not needs_post_filter and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))

        rows = self._read_execute(sql, tuple(params))
        jobs = [self._row_to_job(r) for r in rows]
        if group is not None:
            jobs = [j for j in jobs if j.group == group]
        if tag is not None:
            cleaned_tag = tag.strip()
            jobs = [j for j in jobs if cleaned_tag in j.tags]
        if needs_post_filter and limit > 0:
            jobs = jobs[: int(limit)]
        return jobs

    def build_cluster_status(
        self,
        *,
        policy: SchedulingPolicy | None = None,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        limit: int = 100,
        now: float | None = None,
        pending_restart_when_idle: bool = False,
        restart_remaining_timeout_sec: float | None = None,
        restart_waiting_job_ids: Sequence[str] | None = None,
    ) -> ClusterStatus:
        """Strictly read-only cluster snapshot for ``GET /v1/status``."""
        ts = float(now if now is not None else time.time())
        sched = policy if policy is not None else BoPFAgedSJFPolicy()
        nodes = self.list_nodes()
        queues = self.list_queues()
        queue_map = {q.name: q for q in queues}
        jobs = self.list_jobs(
            queue=queue,
            tag=tag,
            include_terminal=include_terminal,
            limit=limit,
        )

        active_rows = self._read_execute(
            "SELECT * FROM jobs WHERE state = ?", (str(JobState.RUNNING),)
        )
        all_active_jobs = [self._row_to_job(r) for r in active_rows]
        if queue is not None:
            queued_rows = self._read_execute(
                "SELECT * FROM jobs WHERE state = ? AND queue = ?",
                (str(JobState.QUEUED), queue),
            )
            eta_active = [j for j in all_active_jobs if j.queue == queue]
        else:
            queued_rows = self._read_execute(
                "SELECT * FROM jobs WHERE state = ?",
                (str(JobState.QUEUED),),
            )
            eta_active = all_active_jobs
        queued_jobs = [self._row_to_job(r) for r in queued_rows]

        waiting_ids = (
            [str(jid) for jid in restart_waiting_job_ids]
            if restart_waiting_job_ids is not None
            else (
                sorted(j.job_id for j in all_active_jobs)
                if pending_restart_when_idle
                else []
            )
        )
        rankings: list[dict[str, Any]] = []
        if include_why:
            owner_configs = {o.owner: o for o in self.list_owners()}
            owner_usage = self._compute_owner_usage_locked(self._get_conn(), ts)
            if isinstance(sched, BoPFAgedSJFPolicy):
                rankings = sched.explain_ranking(
                    queued_jobs,
                    queue_map,
                    nodes,
                    all_active_jobs,
                    ts,
                    owner_configs=owner_configs,
                    owner_usage_sec=owner_usage,
                    coordinator_draining_for_restart=bool(pending_restart_when_idle),
                    restart_remaining_timeout_sec=restart_remaining_timeout_sec,
                    restart_waiting_job_ids=waiting_ids,
                )
            else:
                rankings = sched.explain_ranking(
                    queued_jobs,
                    queue_map,
                    nodes,
                    all_active_jobs,
                    ts,
                )

        etas = estimate_queue_etas(
            [*eta_active, *queued_jobs],
            queue_map,
            nodes,
            ts,
            policy=sched,
            all_active_jobs=all_active_jobs,
        )
        return ClusterStatus(
            nodes=nodes,
            queues=queues,
            jobs=jobs,
            rankings=rankings,
            server_time=ts,
            etas=etas,
            pending_restart_when_idle=bool(pending_restart_when_idle),
            restart_remaining_timeout_sec=(
                float(restart_remaining_timeout_sec)
                if (pending_restart_when_idle and restart_remaining_timeout_sec is not None)
                else None
            ),
            restart_waiting_job_ids=waiting_ids if pending_restart_when_idle else [],
        )

    # ------------------------------------------------------------------
    # Bundle Metadata & Soldered-SSD Disk GC (K11)
    # ------------------------------------------------------------------

    def record_bundle(
        self,
        bundle_id: str,
        sha256: str | None,
        size_bytes: int,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = float(now if now is not None else time.time())
        with self._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO bundles (bundle_id, sha256, size_bytes, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(bundle_id) DO UPDATE SET
                    sha256 = excluded.sha256,
                    size_bytes = excluded.size_bytes,
                    created_at = excluded.created_at
                """,
                (bundle_id, sha256, int(size_bytes), ts),
            )
        return {
            "bundle_id": bundle_id,
            "sha256": sha256,
            "size_bytes": int(size_bytes),
            "created_at": ts,
        }

    def get_bundle(self, bundle_id: str) -> dict[str, Any]:
        rows = self._read_execute(
            "SELECT bundle_id, sha256, size_bytes, created_at FROM bundles WHERE bundle_id = ?",
            (bundle_id,),
        )
        if not rows:
            raise NotFoundError(f"bundle {bundle_id!r} not found")
        r = rows[0]
        return {
            "bundle_id": str(r["bundle_id"]),
            "sha256": r["sha256"],
            "size_bytes": int(r["size_bytes"]),
            "created_at": float(r["created_at"]),
        }

    @staticmethod
    def _is_bundle_active_locked(tx: sqlite3.Connection, bundle_id: str) -> bool:
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        rows = tx.execute(
            f"SELECT spec_json FROM jobs WHERE state IN ({placeholders})",
            tuple(str(s) for s in ACTIVE_JOB_STATES),
        ).fetchall()
        for r in rows:
            try:
                spec_d = json.loads(r["spec_json"])
                if spec_d.get("bundle_id") == bundle_id:
                    return True
            except (ValueError, TypeError):
                continue
        return False

    def gc_completed_artifacts(
        self,
        storage_dir: str | Path,
        max_total_mib: float = 1024.0,
        retention_days: float = 14.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Prune completed job logs, artifacts, and unreferenced bundles (K11).

        Never deletes files belonging to active (pending, queued, running) jobs.
        Scans disk before querying SQLite, protects fresh unlinked entries under
        a 60s grace period, and re-verifies bundle liveness under the store lock
        immediately prior to deleting each bundle file + metadata row.
        """
        root = Path(storage_dir)
        if not root.exists():
            return {
                "deleted_items": 0,
                "deleted_paths": [],
                "freed_bytes": 0,
                "remaining_bytes": 0,
            }

        ts = float(now if now is not None else time.time())
        cutoff_ts = ts - max(0.0, float(retention_days)) * 86400.0
        max_bytes = int(max(0.0, float(max_total_mib)) * 1024 * 1024)
        unlinked_grace_sec = 60.0

        def _entry_size_and_mtime(p: Path) -> tuple[int, float]:
            if p.is_file() or p.is_symlink():
                try:
                    st = p.stat()
                    return st.st_size, st.st_mtime
                except OSError:
                    return 0, ts
            total = 0
            try:
                max_mtime = p.stat().st_mtime
            except OSError:
                max_mtime = ts
            for child in p.rglob("*"):
                try:
                    cst = child.stat()
                    if cst.st_mtime > max_mtime:
                        max_mtime = cst.st_mtime
                    if child.is_file():
                        total += cst.st_size
                except OSError:
                    pass
            return total, max_mtime

        def _item_id_from_name(name: str) -> str:
            for suffix in (".tar.gz", ".tgz", ".log", ".json", ".txt"):
                if name.endswith(suffix):
                    return name[: -len(suffix)]
            return name

        # 1. Scan disk entries FIRST (before querying SQLite) so concurrently
        #    created active jobs/bundles cannot appear in the scan unseen by DB.
        #    Tuple: (entry, kind, item_id, size_bytes, mtime)
        scanned: list[tuple[Path, str, str, int, float]] = []
        for kind in ("logs", "artifacts", "bundles"):
            subdir = root / kind
            if not subdir.is_dir():
                continue
            for entry in sorted(subdir.iterdir()):
                item_id = _item_id_from_name(entry.name)
                size, mtime = _entry_size_and_mtime(entry)
                scanned.append((entry, kind, item_id, size, mtime))

        # 2. Query SQLite active job IDs, referenced active bundle IDs, and timestamps.
        job_rows = self._read_execute(
            "SELECT job_id, state, finished_at, spec_json FROM jobs"
        )
        active_job_ids: set[str] = set()
        active_bundle_ids: set[str] = set()
        finished_times: dict[str, float] = {}
        for r in job_rows:
            jid = str(r["job_id"])
            st = JobState(str(r["state"]))
            if st in ACTIVE_JOB_STATES:
                active_job_ids.add(jid)
                try:
                    spec_d = json.loads(r["spec_json"])
                    bid = spec_d.get("bundle_id")
                    if isinstance(bid, str) and bid:
                        active_bundle_ids.add(bid)
                except (ValueError, TypeError):
                    pass
            elif r["finished_at"] is not None:
                finished_times[jid] = float(r["finished_at"])

        bundle_rows = self._read_execute("SELECT bundle_id, created_at FROM bundles")
        bundle_times = {str(r["bundle_id"]): float(r["created_at"]) for r in bundle_rows}

        # Tuple: (sort_ts, size_bytes, path, kind, item_id, observed_bundle_ts)
        deletable: list[tuple[float, int, Path, str, str, float | None]] = []
        protected_bytes = 0

        for entry, kind, item_id, size, mtime in scanned:
            if kind == "bundles":
                if item_id in active_bundle_ids:
                    protected_bytes += size
                    continue
                obs_bundle_ts = bundle_times.get(item_id)
                if obs_bundle_ts is None and (ts - mtime) < unlinked_grace_sec:
                    protected_bytes += size
                    continue
                sort_ts = obs_bundle_ts if obs_bundle_ts is not None else mtime
                deletable.append((sort_ts, size, entry, kind, item_id, obs_bundle_ts))
            else:
                if item_id in active_job_ids:
                    protected_bytes += size
                    continue
                finished_ts = finished_times.get(item_id)
                if finished_ts is None and (ts - mtime) < unlinked_grace_sec:
                    protected_bytes += size
                    continue
                sort_ts = finished_ts if finished_ts is not None else mtime
                deletable.append((sort_ts, size, entry, kind, item_id, None))

        deletable.sort(key=lambda item: (item[0], str(item[2])))
        total_bytes = protected_bytes + sum(item[1] for item in deletable)
        freed_bytes = 0
        deleted_paths: list[str] = []

        def _remove_entry(path: Path) -> bool:
            try:
                if path.is_dir() and not path.is_symlink():
                    import shutil

                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
                return True
            except OSError:
                return False

        def _delete_candidate(
            entry: Path,
            kind: str,
            item_id: str,
            observed_bundle_ts: float | None,
        ) -> bool:
            if kind == "bundles":
                # Re-verify bundle liveness and created_at under self._lock before
                # deleting the file and its DB metadata row atomically.
                with self._write_tx() as tx:
                    if self._is_bundle_active_locked(tx, item_id):
                        return False
                    b_row = tx.execute(
                        "SELECT created_at FROM bundles WHERE bundle_id = ?",
                        (item_id,),
                    ).fetchone()
                    if b_row is not None:
                        live_created = float(b_row["created_at"])
                        if observed_bundle_ts is None or live_created > observed_bundle_ts:
                            return False
                    if not _remove_entry(entry):
                        return False
                    tx.execute("DELETE FROM bundles WHERE bundle_id = ?", (item_id,))
                    return True
            return _remove_entry(entry)

        remaining_deletable: list[tuple[float, int, Path, str, str, float | None]] = []

        # Pass 1: Retention days expiry.
        for item in deletable:
            sort_ts, size, entry, kind, item_id, obs_bundle_ts = item
            if sort_ts < cutoff_ts:
                if _delete_candidate(entry, kind, item_id, obs_bundle_ts):
                    freed_bytes += size
                    total_bytes -= size
                    deleted_paths.append(str(entry))
            else:
                remaining_deletable.append(item)

        # Pass 2: Enforce global disk cap pruning oldest completed items first.
        for item in remaining_deletable:
            if total_bytes <= max_bytes:
                break
            _, size, entry, kind, item_id, obs_bundle_ts = item
            if _delete_candidate(entry, kind, item_id, obs_bundle_ts):
                freed_bytes += size
                total_bytes -= size
                deleted_paths.append(str(entry))

        return {
            "deleted_items": len(deleted_paths),
            "deleted_paths": deleted_paths,
            "freed_bytes": freed_bytes,
            "remaining_bytes": max(0, total_bytes),
        }

    def gc_terminal_jobs(
        self,
        older_than_sec: float,
        *,
        state_dir: Path | str | None = None,
        dry_run: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Prune old terminal job rows and their per-job state_dir files.

        Never touches active jobs (``pending``, ``queued``, ``running``) or terminal
        jobs that still have active dependents. File removal is strictly bounded inside
        ``state_dir`` via ``Path.resolve().is_relative_to(state_dir.resolve())``.
        """
        if isinstance(older_than_sec, bool) or not isinstance(older_than_sec, (int, float)):
            raise ValidationError("older_than_sec must be a finite number >= 0")
        age_sec = float(older_than_sec)
        if not math.isfinite(age_sec) or age_sec < 0.0:
            raise ValidationError("older_than_sec must be a finite number >= 0")
        if not isinstance(dry_run, bool):
            raise ValidationError("dry_run must be a boolean")

        ts = float(now if now is not None else time.time())
        cutoff = ts - age_sec
        bundle_cutoff = min(cutoff, ts - 60.0)
        active_states = tuple(str(s) for s in ACTIVE_JOB_STATES)
        terminal_states = tuple(str(s) for s in TERMINAL_JOB_STATES)
        active_ph = ",".join("?" for _ in active_states)
        term_ph = ",".join("?" for _ in terminal_states)

        def _extract_bundle_id(spec_json: Any) -> str | None:
            if not isinstance(spec_json, str):
                return None
            try:
                spec_d = json.loads(spec_json)
            except (TypeError, ValueError):
                return None
            bid = spec_d.get("bundle_id")
            return bid if isinstance(bid, str) and bid.strip() else None

        def _plan_candidates(
            fetch: Any,
        ) -> tuple[list[str], list[str]]:
            prot_rows = fetch(
                f"""
                SELECT DISTINCT d.dep_job_id
                FROM job_deps d
                JOIN jobs c ON c.job_id = d.job_id
                WHERE c.state IN ({active_ph})
                """,
                active_states,
            )
            protected_ids = {str(r["dep_job_id"]) for r in prot_rows}

            cand_rows = fetch(
                f"""
                SELECT job_id, spec_json
                FROM jobs
                WHERE state IN ({term_ph})
                  AND COALESCE(finished_at, enqueued_at, created_at) < ?
                ORDER BY COALESCE(finished_at, enqueued_at, created_at) ASC, job_id ASC
                """,
                (*terminal_states, cutoff),
            )
            pruned_ids: list[str] = []
            cand_bundles: set[str] = set()
            for r in cand_rows:
                jid = str(r["job_id"])
                if jid in protected_ids:
                    continue
                pruned_ids.append(jid)
                bid = _extract_bundle_id(r["spec_json"])
                if bid is not None:
                    cand_bundles.add(bid)

            orphan_bundles: list[str] = []
            if cand_bundles:
                pruned_set = set(pruned_ids)
                all_job_rows = fetch("SELECT job_id, spec_json FROM jobs", ())
                still_referenced: set[str] = set()
                for r in all_job_rows:
                    if str(r["job_id"]) in pruned_set:
                        continue
                    bid = _extract_bundle_id(r["spec_json"])
                    if bid is not None:
                        still_referenced.add(bid)
                unreferenced = sorted(cand_bundles - still_referenced)
                if unreferenced:
                    b_ph = ",".join("?" for _ in unreferenced)
                    b_rows = fetch(
                        f"SELECT bundle_id, created_at FROM bundles WHERE bundle_id IN ({b_ph})",
                        tuple(unreferenced),
                    )
                    bundle_created = {
                        str(r["bundle_id"]): float(r["created_at"]) for r in b_rows
                    }
                    orphan_bundles = [
                        bid
                        for bid in unreferenced
                        if (
                            bid not in bundle_created
                            or bundle_created[bid] < bundle_cutoff
                        )
                    ]

            return pruned_ids, orphan_bundles

        if dry_run:
            pruned_job_ids, orphan_bundle_ids = _plan_candidates(self._read_execute)
        else:
            with self._write_tx() as tx:
                pruned_job_ids, orphan_bundle_ids = _plan_candidates(
                    lambda sql, params: tx.execute(sql, params).fetchall()
                )
                if pruned_job_ids:
                    tx.executemany(
                        "DELETE FROM jobs WHERE job_id = ?",
                        [(jid,) for jid in pruned_job_ids],
                    )

        removed_files = 0
        freed_bytes = 0
        root_resolved: Path | None = None
        if state_dir is not None:
            root_path = Path(state_dir)
            if root_path.exists():
                root_resolved = root_path.resolve()

        if root_resolved is not None and pruned_job_ids:
            job_candidates: list[Path] = []
            for jid in pruned_job_ids:
                if not _is_safe_path_segment(jid):
                    continue
                job_candidates.append(root_resolved / "logs" / f"{jid}.log")
                job_candidates.append(root_resolved / "artifacts" / jid)

            for target in job_candidates:
                if not target.exists() and not target.is_symlink():
                    continue
                if not _is_safe_within(target, root_resolved):
                    continue

                if target.is_dir() and not target.is_symlink():
                    dir_files = 0
                    dir_bytes = 0
                    for child in target.rglob("*"):
                        if not _is_safe_within(child, root_resolved):
                            continue
                        if child.is_file() or child.is_symlink():
                            dir_files += 1
                            try:
                                if not child.is_symlink():
                                    dir_bytes += child.stat().st_size
                            except OSError:
                                pass
                    if dry_run:
                        removed_files += dir_files
                        freed_bytes += dir_bytes
                    else:
                        try:
                            import shutil

                            shutil.rmtree(target)
                            removed_files += dir_files
                            freed_bytes += dir_bytes
                        except OSError:
                            pass
                else:
                    file_bytes = 0
                    try:
                        if not target.is_symlink():
                            file_bytes = target.stat().st_size
                    except OSError:
                        pass
                    if dry_run:
                        removed_files += 1
                        freed_bytes += file_bytes
                    else:
                        try:
                            target.unlink(missing_ok=True)
                            removed_files += 1
                            freed_bytes += file_bytes
                        except OSError:
                            pass

        # Prune orphan bundles atomically under _write_tx() so concurrent
        # POST /v1/bundles + POST /v1/jobs can never lose an in-flight tarball.
        if orphan_bundle_ids:
            if dry_run:
                if root_resolved is not None:
                    for bid in orphan_bundle_ids:
                        if not _is_safe_path_segment(bid):
                            continue
                        for target in (
                            root_resolved / "bundles" / f"{bid}.tar.gz",
                            root_resolved / "bundles" / f"{bid}.tgz",
                        ):
                            if not target.exists() and not target.is_symlink():
                                continue
                            if not _is_safe_within(target, root_resolved):
                                continue
                            file_bytes = 0
                            try:
                                if not target.is_symlink():
                                    file_bytes = target.stat().st_size
                            except OSError:
                                pass
                            removed_files += 1
                            freed_bytes += file_bytes
            else:
                for bid in orphan_bundle_ids:
                    with self._write_tx() as tx:
                        if self._is_bundle_active_locked(tx, bid):
                            continue
                        b_row = tx.execute(
                            "SELECT created_at FROM bundles WHERE bundle_id = ?",
                            (bid,),
                        ).fetchone()
                        if b_row is not None and float(b_row["created_at"]) >= bundle_cutoff:
                            continue
                        if root_resolved is not None and _is_safe_path_segment(bid):
                            for target in (
                                root_resolved / "bundles" / f"{bid}.tar.gz",
                                root_resolved / "bundles" / f"{bid}.tgz",
                            ):
                                if not target.exists() and not target.is_symlink():
                                    continue
                                if not _is_safe_within(target, root_resolved):
                                    continue
                                file_bytes = 0
                                try:
                                    if not target.is_symlink():
                                        file_bytes = target.stat().st_size
                                except OSError:
                                    pass
                                try:
                                    target.unlink(missing_ok=True)
                                    removed_files += 1
                                    freed_bytes += file_bytes
                                except OSError:
                                    pass
                        tx.execute("DELETE FROM bundles WHERE bundle_id = ?", (bid,))

        return {
            "dry_run": dry_run,
            "older_than_sec": age_sec,
            "pruned_jobs": len(pruned_job_ids),
            "pruned_job_ids": pruned_job_ids,
            "removed_files": removed_files,
            "freed_bytes": freed_bytes,
        }
