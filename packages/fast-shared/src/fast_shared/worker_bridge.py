"""Bridge between Full Silicon HTTP servers (`gateway.py`, `batch_api.py`) and `fast-worker`.

Provides two clean, decoupled integrations without breaking `fast-worker`'s pure-stdlib invariant:
1. `FastWorkerQuiescenceGuard`: strictly read-only guard invoked right before spawning a GPU
   worker subprocess. If `fast-worker` has reserved the node for a strict benchmark
   (`reserving_strict` / running `exclusive_bench` / active GPU flock), raises
   `CapacityExhaustedError` (HTTP `429 Retry-After`) instead of respawning mid-benchmark.
2. `FastWorkerBatchExecutor`: dispatches OpenAI `/v1/batches` and Anthropic `/v1/messages/batches`
   chunks as `fast-worker` GPU/ANE jobs (local loopback `sync_mode="none"` or multi-Mac remote
   `sync_mode="bundle"` + HTTP artifact download), with live cancellation propagation and
   `fast-worker status` observability.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Literal
from urllib.parse import urlsplit
import uuid

from fast_shared.idle_evict import (
    CapacityExhaustedError,
    SubprocessGenerationBatchResult,
    SubprocessGenerationItem,
    _json_safe,
)

BatchExecutorMode = Literal["local", "fast-worker", "auto"]

_DEFAULT_GPU_LOCK_PATHS: tuple[str, ...] = (
    "/tmp/m4_gpu_validation.lock",
    "/tmp/m5_gpu_validation.lock",
)
_STRICT_BURDEN_STATES: frozenset[str] = frozenset({"reserving_strict"})
_TERMINAL_JOB_STATES: frozenset[str] = frozenset(
    {"SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT", "LEASE_LOST", "MEM_LIMIT_EXCEEDED", "DEP_FAILED"}
)


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _try_connect_existing_fast_worker(
    *,
    coordinator_url: str | None = None,
    token_file: str | Path | None = None,
    state_dir: str | Path | None = None,
    timeout_sec: float = 1.5,
) -> tuple[Any | None, str | None]:
    """Connect strictly read-only to an already-running `fast-worker` coordinator (never auto-starts)."""
    try:
        from fast_worker.client import connect_or_autostart
    except Exception:
        return None, None

    eff_url = (coordinator_url or os.environ.get("FAST_WORKER_URL") or "").strip() or None
    eff_token_file = token_file or os.environ.get("FAST_WORKER_TOKEN_FILE") or None
    try:
        client = connect_or_autostart(
            url=eff_url,
            token_file=eff_token_file,
            state_dir=state_dir,
            auto_start=False,
            health_timeout_sec=timeout_sec,
        )
        if client is None:
            return None, eff_url
        return client, str(getattr(client, "base_url", eff_url or "http://127.0.0.1:7842"))
    except Exception:
        return None, eff_url


def _connect_or_autostart_fast_worker(
    *,
    coordinator_url: str | None = None,
    token_file: str | Path | None = None,
    state_dir: str | Path | None = None,
    timeout_sec: float = 15.0,
) -> tuple[Any, str]:
    """Connect to an explicit `fast-worker` coordinator or auto-start a local loopback daemon."""
    from fast_worker.client import connect_or_autostart

    eff_url = (coordinator_url or os.environ.get("FAST_WORKER_URL") or "").strip() or None
    eff_token_file = token_file or os.environ.get("FAST_WORKER_TOKEN_FILE") or None
    client = connect_or_autostart(
        url=eff_url,
        token_file=eff_token_file,
        state_dir=state_dir,
        auto_start=(eff_url is None),
        health_timeout_sec=min(5.0, float(timeout_sec)),
    )
    if client is None:
        raise RuntimeError("fast-worker coordinator unavailable")
    return client, str(getattr(client, "base_url", eff_url or "http://127.0.0.1:7842"))


def probe_legacy_gpu_flock_busy(lock_paths: Sequence[str] = _DEFAULT_GPU_LOCK_PATHS) -> str | None:
    """Non-blocking probe returning the lock filename if an external process holds a GPU flock.

    Never creates missing lock files and immediately releases any lock acquired during probing.
    """
    try:
        from fast_worker.legacy_lock import is_lock_busy
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker":
            raise
        from fast_shared.gpu_queue import is_legacy_lock_busy as is_lock_busy
    for path in lock_paths:
        try:
            if is_lock_busy(path):
                return Path(os.path.realpath(path)).name
        except OSError:
            continue
    return None


class FastWorkerQuiescenceGuard:
    """Read-only guard preventing GPU model respawns while `fast-worker` holds the GPU for strict benchmarks."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        coordinator_url: str | None = None,
        token_file: str | Path | None = None,
        state_dir: str | Path | None = None,
        block_on_any_gpu_job: bool = False,
        check_legacy_gpu_flock: bool = True,
        gpu_lock_paths: Sequence[str] = _DEFAULT_GPU_LOCK_PATHS,
        retry_after_sec: int = 5,
        cache_ttl_sec: float = 0.25,
        status_reader: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.coordinator_url = coordinator_url
        self.token_file = token_file
        self.state_dir = state_dir
        self.block_on_any_gpu_job = bool(block_on_any_gpu_job)
        self.check_legacy_gpu_flock = bool(check_legacy_gpu_flock)
        self.gpu_lock_paths = tuple(gpu_lock_paths)
        self.retry_after_sec = max(1, int(retry_after_sec))
        self.cache_ttl_sec = max(0.0, float(cache_ttl_sec))
        self._status_reader = status_reader
        self._lock = threading.Lock()
        self._last_check_mono: float = -1e9
        self._last_result: tuple[bool, str | None] = (False, None)

    def _read_cluster_status(self) -> Mapping[str, Any] | None:
        if self._status_reader is not None:
            return self._status_reader()
        client, _ = _try_connect_existing_fast_worker(
            coordinator_url=self.coordinator_url,
            token_file=self.token_file,
            state_dir=self.state_dir,
            timeout_sec=0.75,
        )
        if client is None:
            return None
        try:
            st = client.status(include_why=False, include_terminal=False)
            if hasattr(st, "to_dict"):
                return st.to_dict()
            if isinstance(st, Mapping):
                return st
        except Exception:
            return None
        return None

    def _inspect_status_busy(self, status_dict: Mapping[str, Any]) -> str | None:
        nodes = status_dict.get("nodes") or []
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            tel = node.get("telemetry")
            if isinstance(tel, Mapping):
                bstate = str(tel.get("burden_state") or "").strip().lower()
                if bstate in _STRICT_BURDEN_STATES:
                    return f"node {node.get('node_id', 'local')} in {bstate}"
        jobs = status_dict.get("jobs") or []
        for job in jobs:
            if not isinstance(job, Mapping):
                continue
            jstate = str(job.get("state") or "").strip().upper()
            if jstate not in ("RUNNING", "QUIESCING", "CLAIMED"):
                continue
            spec = job.get("spec") if isinstance(job.get("spec"), Mapping) else {}
            quiesce = str(spec.get("quiesce") or "").strip().lower()
            wclass = str(spec.get("workload_class") or "").strip().lower()
            queue_name = str(spec.get("queue") or "").strip().lower()
            if quiesce == "strict" or wclass == "exclusive_bench":
                return f"active strict fast-worker job {job.get('job_id', '?')}"
            if self.block_on_any_gpu_job and queue_name == "gpu":
                return f"active fast-worker GPU job {job.get('job_id', '?')}"
        return None

    def check_busy(self, *, bypass_cache: bool = False) -> tuple[bool, str | None]:
        if not self.enabled:
            return False, None
        now = time.monotonic()
        with self._lock:
            if not bypass_cache and self.cache_ttl_sec > 0.0 and (now - self._last_check_mono) < self.cache_ttl_sec:
                return self._last_result

        reason: str | None = None
        st = self._read_cluster_status()
        has_managed_non_strict_gpu = False
        if isinstance(st, Mapping):
            reason = self._inspect_status_busy(st)
            if reason is None:
                for job in st.get("jobs") or []:
                    if not isinstance(job, Mapping):
                        continue
                    jstate = str(job.get("state") or "").strip().upper()
                    spec = job.get("spec") if isinstance(job.get("spec"), Mapping) else {}
                    if jstate in ("RUNNING", "QUIESCING", "CLAIMED") and str(spec.get("queue") or "").lower() == "gpu":
                        has_managed_non_strict_gpu = True
                        break

        # Legacy GPU flock is held by all fast-worker GPU jobs too; only block on it when
        # `block_on_any_gpu_job=True` OR no non-strict managed fast-worker GPU job accounts for it.
        if reason is None and self.check_legacy_gpu_flock and (self.block_on_any_gpu_job or not has_managed_non_strict_gpu):
            lock_name = probe_legacy_gpu_flock_busy(self.gpu_lock_paths)
            if lock_name is not None:
                reason = f"GPU lock held ({lock_name})"

        result = (reason is not None, reason)
        with self._lock:
            self._last_check_mono = time.monotonic()
            self._last_result = result
        return result

    def assert_spawn_allowed(self, model_id: str, *, uses_gpu: bool = True) -> None:
        if not self.enabled or not uses_gpu:
            return
        busy, reason = self.check_busy()
        if busy:
            raise CapacityExhaustedError(
                f"Cannot load `{model_id}` while GPU is reserved by fast-worker ({reason}); retry shortly.",
                retry_after_sec=self.retry_after_sec,
                status_code=429,
            )


@dataclass(frozen=True)
class BatchChunkTarget:
    """Factory metadata allowing `FastWorkerBatchExecutor` to run a chunk inside a `fast-worker` job."""

    factory: str
    factory_kwargs: dict[str, Any]
    approx_ram_gb: float = 4.0
    profile: str = "gpu"
    require: dict[str, Any] | None = None


def extract_batch_chunk_target(
    engine_or_adapter: Any,
    *,
    approx_ram_gb: float = 4.0,
    profile: str = "gpu",
    require: Mapping[str, Any] | None = None,
) -> BatchChunkTarget | None:
    """Inspect a `SubprocessIdleEngineManager` (directly or behind an adapter) for a serializable factory."""
    candidates = [engine_or_adapter, getattr(engine_or_adapter, "engine", None)]
    for obj in candidates:
        if obj is None:
            continue
        fac = getattr(obj, "_factory", None)
        fkw = getattr(obj, "_factory_kwargs", None)
        if isinstance(fac, str) and ":" in fac:
            return BatchChunkTarget(
                factory=fac,
                factory_kwargs=dict(fkw) if isinstance(fkw, Mapping) else {},
                approx_ram_gb=float(approx_ram_gb),
                profile=str(profile),
                require=(dict(require) if require else None),
            )
    return None


class FastWorkerBatchExecutor:
    """Submits Full Silicon batch chunks to a `fast-worker` coordinator and collects typed outputs."""

    def __init__(
        self,
        *,
        mode: BatchExecutorMode = "auto",
        coordinator_url: str | None = None,
        token_file: str | Path | None = None,
        state_dir: str | Path | None = None,
        python_executable: str | None = None,
        remote_python_executable: str = ".venv/bin/python",
        poll_interval_sec: float = 0.2,
        job_timeout_sec: float = 3600.0,
        client_override: Any | None = None,
        is_remote_override: bool | None = None,
        before_local_submit_hook: Callable[[str, float], None] | None = None,
    ) -> None:
        if mode not in ("local", "fast-worker", "auto"):
            raise ValueError(f"Unsupported batch_executor mode {mode!r}; choose local|fast-worker|auto")
        self.mode: BatchExecutorMode = mode
        self.coordinator_url = coordinator_url
        self.token_file = token_file
        self.state_dir = state_dir
        self.python_executable = str(python_executable or sys.executable)
        self.remote_python_executable = str(remote_python_executable or ".venv/bin/python")
        self.poll_interval_sec = max(0.02, float(poll_interval_sec))
        self.job_timeout_sec = max(10.0, float(job_timeout_sec))
        self._client_override = client_override
        self._is_remote_override = is_remote_override
        self.before_local_submit_hook = before_local_submit_hook

    def resolve_client(self) -> tuple[Any | None, bool]:
        """Return `(client, is_remote)` or `(None, False)` when local execution should be used."""
        if self.mode == "local":
            return None, False
        if self._client_override is not None:
            is_rem = (
                bool(self._is_remote_override)
                if self._is_remote_override is not None
                else not _is_loopback_url(str(getattr(self._client_override, "base_url", "http://127.0.0.1:7842")))
            )
            return self._client_override, is_rem
        if self.mode == "auto":
            client, url = _try_connect_existing_fast_worker(
                coordinator_url=self.coordinator_url,
                token_file=self.token_file,
                state_dir=self.state_dir,
            )
            if client is None or url is None:
                return None, False
            return client, (not _is_loopback_url(url))
        client, url = _connect_or_autostart_fast_worker(
            coordinator_url=self.coordinator_url,
            token_file=self.token_file,
            state_dir=self.state_dir,
        )
        return client, (not _is_loopback_url(url))

    @staticmethod
    def _build_chunk_bundle_bytes(chunk_payload: Mapping[str, Any]) -> tuple[bytes, str]:
        raw_json = json.dumps(_json_safe(chunk_payload), ensure_ascii=False).encode("utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo(name="chunk_in.json")
            ti.size = len(raw_json)
            ti.mode = 0o600
            tf.addfile(ti, io.BytesIO(raw_json))
        archive_bytes = buf.getvalue()
        return archive_bytes, hashlib.sha256(archive_bytes).hexdigest()

    def run_chunk(
        self,
        *,
        batch_id: str,
        model_id: str,
        target: BatchChunkTarget,
        chunk_payload: Mapping[str, Any],
        work_dir: Path,
        cancel_event: threading.Event,
        on_job_submitted: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Submit one batch chunk to `fast-worker`, wait with cancel propagation, and return parsed output."""
        client, is_remote = self.resolve_client()
        if client is None:
            raise RuntimeError("fast-worker coordinator unavailable")

        from fast_worker.models import JobSpec

        chunk_token = uuid.uuid4().hex[:12]
        local_in_path: Path | None = None
        local_out_path: Path | None = None
        bundle_id: str | None = None

        require = dict(target.require or {})
        if not is_remote:
            # Local chunk files can only be opened by the gateway's own node.
            from fast_worker.client import read_daemon_info, resolve_state_dir

            info = read_daemon_info(resolve_state_dir(self.state_dir)) or {}
            node_id = info.get("node_id")
            if (
                node_id
                and info.get("instance_id")
                and info["instance_id"] == client.health().get("instance_id")
                and require.get("node_id", node_id) == node_id
            ):
                require["node_id"] = node_id
            else:
                is_remote = True  # Transfer the input and output via the coordinator.

        if is_remote:
            archive_bytes, sha = self._build_chunk_bundle_bytes(chunk_payload)
            up = client.upload_bundle(archive_bytes, sha256=sha)
            bundle_id = str(up["bundle_id"])
            cmd = [
                self.remote_python_executable,
                "-m",
                "fast_shared.worker_bridge",
                "--run-batch-chunk",
                "--input",
                "chunk_in.json",
                "--output",
                "chunk_out.json",
            ]
            sync_mode = "bundle"
            artifacts = ["chunk_out.json"]
        else:
            if self.before_local_submit_hook is not None:
                self.before_local_submit_hook(model_id, float(target.approx_ram_gb))
            work_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            local_in_path = work_dir / f"fw_chunk_in_{chunk_token}.json"
            local_out_path = work_dir / f"fw_chunk_out_{chunk_token}.json"
            fd = os.open(str(local_in_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(json.dumps(_json_safe(chunk_payload), ensure_ascii=False).encode("utf-8"))
            cmd = [
                self.python_executable,
                "-m",
                "fast_shared.worker_bridge",
                "--run-batch-chunk",
                "--input",
                str(local_in_path),
                "--output",
                str(local_out_path),
            ]
            sync_mode = "none"
            artifacts = []

        overrides: dict[str, Any] = {
            "label": f"batch:{batch_id}:{model_id}",
            "tags": ["full-silicon-batch", model_id],
            "mem_gb": max(1.0, float(target.approx_ram_gb)),
            "timeout_sec": float(self.job_timeout_sec),
            "sync_mode": sync_mode,
            "artifacts": artifacts,
            "artifact_sync_mode": "http",
        }
        if bundle_id is not None:
            overrides["bundle_id"] = bundle_id
        if require:
            overrides["require"] = require
        if target.profile == "gpu":
            # Avoid evicting the server while running its own batch job unless strict bench demands it
            overrides["quiesce"] = "none"

        try:
            spec = JobSpec.from_profile(target.profile, cmd, **overrides)
            rec = client.submit_job(spec)
            fw_job_id = str(rec.job_id)
            if on_job_submitted is not None:
                on_job_submitted(fw_job_id)

            deadline = time.monotonic() + self.job_timeout_sec
            while True:
                if cancel_event.is_set():
                    try:
                        client.cancel_job(fw_job_id, reason="batch_cancelled")
                    except Exception:
                        pass
                    raise RuntimeError(f"fast-worker batch job {fw_job_id} cancelled")

                cur = client.get_job(fw_job_id)
                st = str(cur.state.value if hasattr(cur.state, "value") else cur.state).upper()
                if st == "SUCCEEDED":
                    if is_remote:
                        raw_out = client.download_artifact(fw_job_id, "chunk_out.json")
                        return dict(json.loads(raw_out.decode("utf-8")))
                    assert local_out_path is not None
                    return dict(json.loads(local_out_path.read_text(encoding="utf-8")))
                if st in _TERMINAL_JOB_STATES:
                    err_msg = (
                        getattr(cur, "failure_reason", None)
                        or getattr(cur, "error", None)
                        or getattr(cur, "result_summary", None)
                        or (f"exit_code={getattr(cur, 'exit_code', None)}" if getattr(cur, "exit_code", None) is not None else f"state={st}")
                    )
                    raise RuntimeError(f"fast-worker batch job {fw_job_id} ended in {st}: {err_msg}")
                if time.monotonic() >= deadline:
                    try:
                        client.cancel_job(fw_job_id, reason="batch_timeout")
                    except Exception:
                        pass
                    raise TimeoutError(f"fast-worker batch job {fw_job_id} timed out after {self.job_timeout_sec}s")
                time.sleep(self.poll_interval_sec)
        finally:
            for p in (local_in_path, local_out_path):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass


def _import_factory(factory_spec: str) -> Callable[..., Any]:
    mod_name, qualname = factory_spec.split(":", 1)
    obj: Any = importlib.import_module(mod_name.strip())
    for attr in qualname.strip().split("."):
        obj = getattr(obj, attr)
    return obj


def _serialize_generation_item(it: Any) -> dict[str, Any]:
    return _json_safe(
        {
            "text": str(getattr(it, "text", "") or ""),
            "parsed": getattr(it, "parsed", None),
            "token_ids": list(getattr(it, "token_ids", []) or []),
            "prompt_tokens": int(getattr(it, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(it, "completion_tokens", 0) or 0),
            "valid_json": bool(getattr(it, "valid_json", False)),
            "valid_schema": bool(getattr(it, "valid_schema", True)),
            "finish_reason": str(getattr(it, "finish_reason", "stop") or "stop"),
            "reasoning": getattr(it, "reasoning", None),
            "tool_calls": getattr(it, "tool_calls", None),
            "ttft_ms": getattr(it, "ttft_ms", None),
        }
    )


def deserialize_batch_result(raw_out: Mapping[str, Any]) -> SubprocessGenerationBatchResult:
    """Reconstruct a `SubprocessGenerationBatchResult` from a `fast-worker` batch chunk output JSON."""
    items: list[SubprocessGenerationItem] = []
    for row in raw_out.get("items") or []:
        if not isinstance(row, Mapping):
            continue
        items.append(
            SubprocessGenerationItem(
                text=str(row.get("text") or ""),
                parsed=row.get("parsed"),
                token_ids=list(row.get("token_ids") or []),
                prompt_tokens=int(row.get("prompt_tokens", 0) or 0),
                completion_tokens=int(row.get("completion_tokens", 0) or 0),
                valid_json=bool(row.get("valid_json", False)),
                valid_schema=bool(row.get("valid_schema", True)),
                finish_reason=str(row.get("finish_reason") or "stop"),
                reasoning=row.get("reasoning"),
                tool_calls=row.get("tool_calls"),
                ttft_ms=row.get("ttft_ms"),
            )
        )
    stats = dict(raw_out.get("stats") or {})
    return SubprocessGenerationBatchResult(items=items, stats=stats)


def execute_batch_chunk_file(input_path: Path, output_path: Path) -> int:
    """Worker entrypoint executed inside a `fast-worker` job to process one batch chunk."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    kind = str(payload.get("kind") or "")
    factory_spec = str(payload.get("factory") or "")
    factory_kwargs = dict(payload.get("factory_kwargs") or {})
    model_name = payload.get("model_name")

    factory = _import_factory(factory_spec)
    engine = factory(**factory_kwargs)
    try:
        if kind == "embeddings":
            from fast_shared.server import run_embedding_request

            req = dict(payload.get("embed_req") or {})
            status, resp_payload = run_embedding_request(engine, req, model_name=model_name)
            out_obj: dict[str, Any] = {
                "kind": "embeddings",
                "status": int(status),
                "payload": _json_safe(resp_payload),
            }
        elif kind in ("chat", "completions"):
            from fast_shared.server import _filter_supported_kwargs, _fn_has_explicit_kwarg

            prompts = list(payload.get("prompts") or [])
            gen_kwargs = dict(payload.get("gen_kwargs") or {})
            gb_fn = getattr(engine, "generate_batch", None)
            raw_tools = gen_kwargs.get("tools")
            if isinstance(raw_tools, list) and raw_tools and not _fn_has_explicit_kwarg(gb_fn, "tools"):
                tool_block = "Available tools (JSON schema):\n" + json.dumps(raw_tools, ensure_ascii=False, sort_keys=True)
                injected: list[Any] = []
                for p in prompts:
                    if isinstance(p, list):
                        msgs = [dict(m) if isinstance(m, Mapping) else m for m in p]
                        if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
                            msgs[0]["content"] = (msgs[0]["content"] + "\n\n" + tool_block).strip()
                        else:
                            msgs.insert(0, {"role": "system", "content": tool_block})
                        injected.append(msgs)
                    else:
                        injected.append(p)
                prompts = injected
                gen_kwargs.pop("tools", None)
            if gb_fn is not None:
                gen_kwargs = _filter_supported_kwargs(gb_fn, gen_kwargs)
            res = engine.generate_batch(prompts, **gen_kwargs)
            out_obj = {
                "kind": kind,
                "items": [_serialize_generation_item(it) for it in res.items],
                "stats": _json_safe(dict(getattr(res, "stats", {}) or {})),
            }
        else:
            raise ValueError(f"Unsupported batch chunk kind: {kind!r}")
    finally:
        close_fn = getattr(engine, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(json.dumps(_json_safe(out_obj), ensure_ascii=False).encode("utf-8"))
    os.replace(tmp_path, output_path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full Silicon fast-worker batch chunk runner")
    parser.add_argument("--run-batch-chunk", action="store_true", required=True)
    parser.add_argument("--input", required=True, help="Input chunk spec JSON path")
    parser.add_argument("--output", required=True, help="Output chunk result JSON path")
    args = parser.parse_args(argv)
    return execute_batch_chunk_file(Path(args.input), Path(args.output))


__all__ = [
    "BatchChunkTarget",
    "BatchExecutorMode",
    "FastWorkerBatchExecutor",
    "FastWorkerQuiescenceGuard",
    "deserialize_batch_result",
    "execute_batch_chunk_file",
    "extract_batch_chunk_target",
    "main",
    "probe_legacy_gpu_flock_busy",
]


if __name__ == "__main__":
    raise SystemExit(main())
