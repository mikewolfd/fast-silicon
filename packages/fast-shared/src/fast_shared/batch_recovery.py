"""Checkpoint one serial dispatch at a time, preserving the original input ordinals."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import logging
import threading
import time

from .batch_journal import BatchJournal, BatchRecord, JournalError, RowResult
from .batch_worker import RecoveryPending, WorkerRecovery, cancel_recovered, cleanup_worker, destination_digest
from .responses_api import ResponseStore

PRIVATE_INPUT = "messages_input"
PRIVATE_RESULTS = "anthropic_batch_results"


def execution_identity(manager, items, *, embeddings=False):
    """Keep configuration secrets out of the journal and pin only referenced models."""
    models = {}
    for item in items:
        requested = (item.get("body") or item.get("params") or {}).get("model")
        name = requested if isinstance(requested, str) else None
        if name in models:
            continue
        resolve = manager._resolve_emb_target if embeddings else manager._resolve_chat_target
        mid, obj, _ = resolve(name)
        target = manager._resolve_chunk_target(mid, obj) if obj is not None else None
        engine = getattr(obj, "engine", obj)
        config = asdict(target) if target else None
        models[name] = [mid, config, type(engine).__module__, type(engine).__qualname__,
                        callable(getattr(engine, "generate_batch", None))]
    spec = [list(models.items()), manager.chat_batch_chunk_size, manager.embed_batch_texts,
            getattr(manager.fast_worker_executor, "mode", "local")]
    from .worker_bridge import FastWorkerBatchExecutor
    identity = {"schema": 1}
    if isinstance(manager.fast_worker_executor, FastWorkerBatchExecutor):
        identity["destination_sha256"] = destination_digest(manager.fast_worker_executor)
    raw = json.dumps(spec, sort_keys=True, default=str).encode()
    return {**identity, "config_sha256": hashlib.sha256(raw).hexdigest()}


def snapshot_previous(items, store):
    snapshots = {}
    for item in items:
        previous = item["body"].get("previous_response_id")
        if isinstance(previous, str) and store is not None and previous.strip() not in snapshots:
            key = previous.strip()
            turn = store.get(key)
            if turn:
                snapshots[key] = dict(conversation_messages=turn.conversation_messages,
                                      conversation_root_id=turn.conversation_root_id, model=turn.model)
    return snapshots


def publish_turn(store: ResponseStore, journal: BatchJournal, turn: dict) -> None:
    store.put(turn["response"]["id"], response=turn["response"], model=turn["model"],
              conversation_messages=turn["conversation_messages"],
              conversation_root_id=turn["conversation_root_id"], stored_at=turn["at"],
              forget=journal.forget_turn)


def cleanup_committed(state):
    try:
        cleanup_worker(state)
    except OSError:
        # Reopen retries cleanup from durable history. Publication has already committed.
        logging.getLogger(__name__).warning("Deferred batch artifact cleanup")


def pending_rows(job, items, results):
    """Keep an already submitted group first even if its first sibling finished."""
    active = job.progress.saved if job.progress else None
    members = active[0][0] if active else []
    for idx in members:
        if idx in results:
            raise JournalError("Active group contains a committed ordinal")
        yield idx, items[idx]
    reserved = set(members)
    for idx, item in enumerate(items):
        if idx not in results and idx not in reserved:
            yield idx, item


class Progress:
    """One gateway thread owns staging. Cancellation and row publication serialize in SQLite."""

    def __init__(self, journal: BatchJournal, record: BatchRecord, shutdown: threading.Event,
                 store: ResponseStore | None):
        self.journal = journal
        self.record = record
        self.shutdown = shutdown
        self.store = store
        self.turns = None
        if record.options.get("endpoint") == "/v1/responses":
            previous = record.options["previous"]
            self.turns = ResponseStore(max_entries=len(previous) + 128, ttl_sec=86400)
            for key, entry in previous.items():
                self.turns.put(key, response={}, **entry)
        self.members: list[int] = []
        self.staged: dict[int, RowResult] = {}
        self.saved = journal.dispatches(record.batch_id, active_only=True)
        self.state = self.saved[0][1] if self.saved else None
        self.recovery = WorkerRecovery(lambda: self.state, self.save, shutdown, record.expires_at,
                                       record.identity.get("destination_sha256"))

    def save(self, state: dict) -> None:
        members = self.saved[0][0] if self.saved else self.members
        self.journal.save_dispatch(self.record.batch_id, members, state)
        self.saved = [(members, state)]
        self.state = state

    def check(self):
        if self.shutdown.is_set() or time.time() >= self.record.expires_at:
            raise RecoveryPending("Batch paused or deadline reached")

    def before_fallback(self):
        self.check()
        if self.saved:
            raise JournalError("Cannot repeat submitted work on a local engine")

    def begin(self, members: list[int]) -> WorkerRecovery:
        self.check()
        if self.saved and self.saved[0][0] != members:
            raise JournalError("Cannot change a submitted group's membership")
        self.members = members
        return self.recovery

    def cancel(self, executor):
        if self.saved and self.state["phase"] != "terminal":
            if executor is None:
                raise RecoveryPending("Original worker unavailable")
            cancel_recovered(executor, self.recovery)

    def stage(self, idx: int, result: dict) -> list[RowResult]:
        self.check()
        response = None
        if self.turns and self.store is not None:
            body = result["response"]["body"]
            entry = self.turns.get(body.get("id")) if isinstance(body, dict) else None
            if entry:
                response = dict(response=entry.response, conversation_messages=entry.conversation_messages,
                                model=entry.model, conversation_root_id=entry.conversation_root_id, at=time.time())
        self.staged[idx] = RowResult(idx, result, response)
        expected = self.members or [idx]
        if not all(i in self.staged for i in expected):
            return []
        rows = [self.staged[i] for i in expected]
        state = self.state if self.members else None
        if state and state.get("phase") != "terminal":
            raise RecoveryPending("Worker has not confirmed teardown")
        self.journal.commit_rows(self.record.batch_id, rows, dispatch=state)
        self.staged.clear()
        self.members = []
        if state:
            self.state = None
            self.saved = []
            cleanup_committed(state)
        for row in rows:
            if row.response and self.store is not None:
                publish_turn(self.store, self.journal, row.response)
        return rows


def read_results(journal: BatchJournal, batch_id: str):
    start = 0
    while page := journal.rows(batch_id, start=start):
        for row in page:
            if row.result is not None:
                yield row.ordinal, row.result
        start = page[-1].ordinal + 1
