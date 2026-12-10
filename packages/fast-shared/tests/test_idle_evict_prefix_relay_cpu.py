"""Pure-CPU unit & HTTP E2E tests for `fs-tzm2` Part B1 & Part B2:

Part B1 — Pre-evict `flush_to_disk()` continuity:
  - Worker shutdown calls `flush_to_disk()` BEFORE emitting `"bye"` / `engine.close()`,
    yielding 100.0% pinned prefix recovery across idle-evict respawn via real `PrefixDiskStore`
    (`F_NOCACHE` 16 KiB-aligned + CRC32 checksummed, 0 corruptions, 0 zombies, teardown < 150 ms).
  - Non-disk-backed trees pay 0 ms no-op overhead on shutdown (`< 150 ms` teardown).

Part B2 — Subprocess IPC pinning & session relay:
  - `SubprocessIdleEngineManager` exposes `prefix_tree` proxy discovered by
    `_collect_engine_prefix_trees` and `_collect_all_engine_prefix_trees`, plus direct
    `pin_tokens`, `pin_session`, `release_session`, `prefix_tree_stats`, `encode_prompts`.
  - End-to-end HTTP over `RollingChatHTTPServer` + `RollingOpenAIChatAdapter` (using
    `http.client.HTTPConnection`, never `urllib.request`) proves:
      * Anthropic `POST /v1/messages` (`cache_control` + `metadata.user_id`) pins & supersedes across IPC (both JSON and SSE).
      * OpenAI `POST /v1/chat/completions` (`prompt_cache_key` / `session_id`) pins & tags session across IPC (both JSON and SSE).
      * `DELETE /v1/sessions/{id}?evict=true` reclaims RAM/SSD/drafters across live worker IPC while preserving shared/pinned prefixes.
      * `DELETE /v1/sessions/{id}` and `GET /health` when worker is `UNLOADED` return cleanly WITHOUT spawning a cold worker (0 spurious spawns, PII-free `prefix_disk` stats).
  - `fast_shared.idle_evict` preserves zero eager MLX import (`mlx` blocked).
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest

from fast_shared.anthropic_api import _collect_engine_prefix_trees
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.rolling_server import RollingChatHTTPServer, RollingOpenAIChatAdapter
from fast_shared.server import _collect_all_engine_prefix_trees


_PREFIX_MOCK_ENGINE_SOURCE = '''
"""Pure-CPU mock engine with real PrefixTree + optional PrefixDiskStore & session drafters."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree


class _DeterministicWordTokenizer:
    """Deterministic pure-CPU tokenizer mapping words -> stable int32 token IDs."""

    def _tok_id(self, word: str) -> int:
        h = hashlib.sha256(word.encode("utf-8")).digest()
        return 100 + (int.from_bytes(h[:4], "little") % 500_000)

    def encode(self, text: str) -> list[int]:
        return [self._tok_id(w) for w in str(text).split()]

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> list[int] | str:
        _ = (add_generation_prompt, kwargs)
        parts: list[str] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            parts.append(f"<{role}> {content}")
        rendered = " ".join(parts)
        return self.encode(rendered) if tokenize else rendered


class PrefixMockWorkerEngine:
    def __init__(
        self,
        *,
        model_name: str = "mock-prefix-worker",
        chunk_tokens: int = 256,
        byte_budget: int = 32 << 20,
        prefix_disk_dir: str | None = None,
        min_disk_tokens: int = 1024,
        max_pinned_ratio: float = 0.50,
    ) -> None:
        self.model_name = str(model_name)
        self.ane_available = False
        self.default_mode = "gpu"
        self.tokenizer = _DeterministicWordTokenizer()
        self._session_drafters: dict[str, object] = {}
        self._disk_store: PrefixDiskStore | None = None
        if prefix_disk_dir:
            self._disk_store = PrefixDiskStore(
                Path(prefix_disk_dir),
                disk_byte_budget=64 << 20,
                min_disk_tokens=int(min_disk_tokens),
                admission_min_hits=2,
            )
        self.prefix_tree = PrefixTree(
            chunk_tokens=int(chunk_tokens),
            byte_budget=int(byte_budget),
            admission_min_hits=1,
            max_pinned_ratio=float(max_pinned_ratio),
            disk_store=self._disk_store,
        )

    def encode_prompts(
        self,
        prompts: Sequence[Any],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        tools: Any | None = None,
    ) -> list[list[int]]:
        _ = (system_prompt, enable_thinking, tools)
        out: list[list[int]] = []
        for p in prompts:
            if isinstance(p, list) and use_chat_template:
                ids = self.tokenizer.apply_chat_template(p, tokenize=True)
                assert isinstance(ids, list)
                out.append(ids)
            else:
                out.append(self.tokenizer.encode(str(p)))
        return out

    def _populate_and_match(self, token_ids: list[int], *, session_id: str | None = None) -> tuple[int, int]:
        pt = self.prefix_tree
        ct = pt.chunk_tokens
        n_chunks = len(token_ids) // ct
        if n_chunks <= 0:
            return 0, 0

        disk_hits_before = int(pt.disk_store.stats()["disk_hits"]) if pt.disk_store is not None else 0
        m = pt.match(token_ids, limit=n_chunks * ct, needs_snapshot=False)
        pt.record(m, restored=not m.is_empty)
        disk_hits_after = int(pt.disk_store.stats()["disk_hits"]) if pt.disk_store is not None else 0
        reused = int(m.reused_tokens)

        parent: str | None = None
        for c in range(n_chunks):
            seg = token_ids[c * ct : (c + 1) * ct]
            # Deterministic payload derived from chunk tokens so reload parity is verifiable
            val = float((seg[0] % 997) + c)
            arr = np.full((512,), val, dtype=np.float32)  # 2048 B per chunk
            k = pt.insert(
                parent=parent,
                tokens=seg,
                depth=c + 1,
                chunk=arr,
                session_id=session_id,
            )
            if k is None:
                break
            parent = k

        if session_id:
            self._session_drafters[str(session_id)] = {"active": True}

        # Verify restored chunk payload bit-exactness if match came from RAM or SSD
        if m.chunks:
            for c_idx, ch in enumerate(m.chunks):
                expected = float((token_ids[c_idx * ct] % 997) + c_idx)
                assert isinstance(ch, np.ndarray) and ch.shape == (512,)
                assert float(ch[0]) == expected and float(ch[-1]) == expected

        return reused, max(0, disk_hits_after - disk_hits_before)

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        if session_id is None:
            n = len(self._session_drafters)
            self._session_drafters.clear()
            return n
        return 1 if self._session_drafters.pop(str(session_id), None) is not None else 0

    def generate_batch(
        self,
        prompts: Sequence[Any],
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = kwargs
        encoded = self.encode_prompts(prompts)
        items = []
        total_reused = 0
        total_disk_hits = 0
        for tids in encoded:
            reused, dh = self._populate_and_match(tids, session_id=session_id)
            total_reused += reused
            total_disk_hits += dh
            items.append(
                SimpleNamespace(
                    text=f"ok:pid={os.getpid()}:reused={reused}:disk_hits={dh}",
                    token_ids=[1, 2, 3],
                    prompt_tokens=len(tids),
                    completion_tokens=3,
                    finish_reason="stop",
                    ttft_ms=1.0,
                )
            )
        return SimpleNamespace(
            items=items,
            stats={
                "worker_pid": os.getpid(),
                "reused_tokens": total_reused,
                "disk_hits_delta": total_disk_hits,
                "prefix_tree_stats": self.prefix_tree.stats(),
            },
        )

    def generate_chat_stream(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        _ = kwargs
        tids = self.encode_prompts([messages])[0]
        reused, dh = self._populate_and_match(tids, session_id=session_id)
        yield {
            "content": f"stream:pid={os.getpid()}:reused={reused}:",
            "prompt_tokens": len(tids),
            "completion_tokens": 1,
            "cache_read_input_tokens": reused,
        }
        yield {
            "content": f"dh={dh}",
            "prompt_tokens": len(tids),
            "completion_tokens": 2,
            "finish_reason": "stop",
        }

    def close(self) -> None:
        # Deliberately call ONLY prefix_tree.clear() (simulating an engine whose close()
        # does not flush, proving idle_evict.py pre-bye flush_to_disk() guarantees 100% survival!)
        self.prefix_tree.clear()
        self._session_drafters.clear()


def create_prefix_mock_engine(**kwargs: Any) -> PrefixMockWorkerEngine:
    return PrefixMockWorkerEngine(**kwargs)
'''


@pytest.fixture()
def prefix_mock_env(tmp_path: Path) -> tuple[str, dict[str, str]]:
    mod_file = tmp_path / "_mock_prefix_subproc_engine.py"
    mod_file.write_text(_PREFIX_MOCK_ENGINE_SOURCE, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)
    return "_mock_prefix_subproc_engine:create_prefix_mock_engine", env


def _pid_is_alive_or_zombie(pid: int) -> tuple[bool, bool]:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, False
    except PermissionError:
        return True, False
    try:
        out = subprocess.check_output(["ps", "-o", "stat=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        stat = out.strip()
        if not stat:
            return False, False
        return True, ("Z" in stat)
    except Exception:
        return False, False


def _wait_for_state(mgr: SubprocessIdleEngineManager, target: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while mgr.state != target and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mgr.state == target, f"Timed out waiting for state={target!r}; status={mgr.status()}"


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=15.0)
    try:
        hdrs: dict[str, str] = {}
        payload: bytes | None = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(payload))
        if headers:
            hdrs.update(headers)
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _make_words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}_{i}" for i in range(count))


# ---------------------------------------------------------------------------
# 1. Part B1: Pre-Evict flush_to_disk() -> 100% Pinned Prefix Recovery Across Respawn
# ---------------------------------------------------------------------------


def test_pre_evict_flush_to_disk_preserves_100pct_pinned_prefixes_across_idle_respawn(
    prefix_mock_env: tuple[str, dict[str, str]],
    tmp_path: Path,
) -> None:
    factory, env = prefix_mock_env
    disk_dir = tmp_path / "l2_disk_store"
    prompt_2048 = _make_words("agent_sys_tok", 2048)

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={
            "model_name": "mock-flush-llm",
            "chunk_tokens": 256,
            "byte_budget": 32 << 20,
            "prefix_disk_dir": str(disk_dir),
            "min_disk_tokens": 1024,
        },
        idle_unload_sec=0.25,
        env=env,
        watchdog_min_sleep_sec=0.01,
        register_atexit=False,
    ) as mgr:
        # Worker 1: populate 2048 tokens (8 chunks) in RAM and pin over IPC
        r1 = mgr.generate_batch([prompt_2048], session_id="agent-persist")
        pid1 = int(r1.stats["worker_pid"])
        assert r1.stats["reused_tokens"] == 0

        encoded = mgr.encode_prompts([prompt_2048])
        assert len(encoded) == 1 and len(encoded[0]) == 2048
        pin_out = mgr.pin_tokens(
            encoded[0],
            breakpoint_tokens=2048,
            cache_control={"type": "ephemeral", "ttl": "1h"},
            session_id="agent-persist",
        )
        assert pin_out.admitted is True
        st_before_evict = mgr.prefix_tree_stats()
        assert st_before_evict["pinned_keys_count"] == 1
        assert st_before_evict["disk_entries"] == 0  # Still RAM-only before idle eviction!

        # Wait for automatic idle-evict watchdog to flush_to_disk() and reap Worker 1
        _wait_for_state(mgr, "UNLOADED", timeout=5.0)
        assert mgr.evict_count == 1
        assert mgr.last_evict_flushed_segments >= 1
        evict_ms = float(mgr.status()["last_evict_sec"] or 0.0) * 1000.0
        assert evict_ms < 150.0, f"Worker teardown regressed > 150 ms: {evict_ms:.1f} ms"

        time.sleep(0.03)
        alive, zombie = _pid_is_alive_or_zombie(pid1)
        assert not alive and not zombie, f"Leaked/zombie worker pid={pid1}"

        # Confirm real .pfxd file written to disk passes full CRC32 verification
        pfxd_files = list(disk_dir.glob("*.pfxd"))
        assert len(pfxd_files) >= 1
        verify_store = PrefixDiskStore(disk_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024)
        assert verify_store.entry_count >= 1
        assert verify_store.stats()["disk_corruptions"] == 0

        # Worker 2 (fresh respawn, empty RAM PrefixTree): must recover 100.0% (2048/2048) from NVMe!
        r2 = mgr.generate_batch([prompt_2048], session_id="agent-persist")
        pid2 = int(r2.stats["worker_pid"])
        assert pid2 != pid1
        assert mgr.generation == 2
        assert r2.stats["reused_tokens"] == 2048, f"Expected 100% (2048/2048) recovery, got {r2.stats}"
        assert r2.stats["disk_hits_delta"] >= 1
        st_after = mgr.prefix_tree_stats()
        assert st_after["disk_corruptions"] == 0


def test_non_disk_worker_teardown_latency_under_150ms_zero_zombies(
    prefix_mock_env: tuple[str, dict[str, str]],
) -> None:
    factory, env = prefix_mock_env
    teardown_ms_list: list[float] = []
    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"model_name": "mock-nodisk", "chunk_tokens": 256, "prefix_disk_dir": None},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        for i in range(3):
            res = mgr.generate_batch([_make_words(f"fast_{i}", 300)])
            pid = int(res.stats["worker_pid"])
            t0 = time.perf_counter()
            assert mgr.evict_now() is True
            dt_ms = (time.perf_counter() - t0) * 1000.0
            teardown_ms_list.append(dt_ms)
            assert mgr.last_evict_flushed_segments == 0
            time.sleep(0.02)
            alive, zombie = _pid_is_alive_or_zombie(pid)
            assert not alive and not zombie
    assert max(teardown_ms_list) < 150.0, f"Teardown latency > 150 ms: {teardown_ms_list}"


# ---------------------------------------------------------------------------
# 2. Part B2: HTTP E2E — Anthropic cache_control, OpenAI prompt_cache_key & DELETE /v1/sessions
# ---------------------------------------------------------------------------


def test_http_e2e_anthropic_openai_pinning_and_delete_sessions_under_idle_unload(
    prefix_mock_env: tuple[str, dict[str, str]],
    tmp_path: Path,
) -> None:
    factory, env = prefix_mock_env
    disk_dir = tmp_path / "e2e_http_disk"

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={
            "model_name": "subproc-e2e-llm",
            "chunk_tokens": 128,
            "byte_budget": 32 << 20,
            "prefix_disk_dir": str(disk_dir),
            "min_disk_tokens": 1024,
        },
        idle_unload_sec=60.0,
        env=env,
        register_atexit=False,
    ) as mgr:
        # 1. Discovery contract (Probe 3.3 fixed!)
        assert hasattr(mgr, "prefix_tree")
        assert hasattr(mgr, "pin_tokens")
        assert hasattr(mgr, "pin_session")
        assert hasattr(mgr, "release_session")
        discovered = _collect_engine_prefix_trees(mgr)
        assert len(discovered) == 1 and discovered[0] is mgr.prefix_tree
        assert _collect_all_engine_prefix_trees(mgr) == [mgr.prefix_tree]

        adapter = RollingOpenAIChatAdapter(
            mgr,
            model_name="subproc-e2e-llm",
            min_free_mem_gib=0.0,
            include_agx_telemetry=False,
        )
        with RollingChatHTTPServer(
            adapter,
            host="127.0.0.1",
            port=0,
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
        ) as srv:
            # 2. Cold /health & DELETE /v1/sessions while UNLOADED must NOT spawn the worker!
            st_h0, _, raw_h0 = _http_req(srv.host, srv.port, "GET", "/health")
            assert st_h0 == 200
            h0 = json.loads(raw_h0)
            assert h0["lifecycle"]["state"] == "UNLOADED"
            assert h0["lifecycle"]["spawn_count"] == 0
            assert str(disk_dir) not in raw_h0  # Strictly PII/path-free!

            st_d0, _, raw_d0 = _http_req(srv.host, srv.port, "DELETE", "/v1/sessions/sess-cold?evict=true")
            assert st_d0 == 200
            d0 = json.loads(raw_d0)
            assert d0["released_entries"] == 0
            assert d0["reclaimed"] is False
            assert mgr.spawn_count == 0
            assert mgr.state == "UNLOADED"

            # 3. Anthropic POST /v1/messages (non-streaming) with cache_control + metadata.user_id
            sys_block = _make_words("shared_sys_tok", 260)
            user_t1 = _make_words("anth_turn1_tok", 260)
            user_t2 = _make_words("anth_turn2_branch_tok", 260)

            anth_req_1 = {
                "model": "subproc-e2e-llm",
                "max_tokens": 16,
                "metadata": {"user_id": "anth-agent-1"},
                "system": [
                    {
                        "type": "text",
                        "text": sys_block,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_t1,
                                "cache_control": {"type": "ephemeral", "ttl": "5m"},
                            }
                        ],
                    }
                ],
            }
            st_a1, _, raw_a1 = _http_req(srv.host, srv.port, "POST", "/v1/messages", anth_req_1)
            assert st_a1 == 200, raw_a1
            assert mgr.spawn_count == 1
            st_pt1 = mgr.prefix_tree_stats()
            assert st_pt1["pinned_keys_count"] == 2  # system:0 + message:0 both pinned across IPC!
            assert st_pt1["pin_admissions"] >= 2

            # Branch edit by same Anthropic session -> supersedes message:0 without demoting system:0!
            anth_req_2 = {
                "model": "subproc-e2e-llm",
                "max_tokens": 16,
                "stream": True,
                "metadata": {"user_id": "anth-agent-1"},
                "system": [
                    {
                        "type": "text",
                        "text": sys_block,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_t2,
                                "cache_control": {"type": "ephemeral", "ttl": "5m"},
                            }
                        ],
                    }
                ],
            }
            st_a2, _, raw_a2 = _http_req(srv.host, srv.port, "POST", "/v1/messages", anth_req_2)
            assert st_a2 == 200, raw_a2
            assert "event: message_stop" in raw_a2
            st_pt2 = mgr.prefix_tree_stats()
            assert st_pt2["pinned_keys_count"] == 2  # Still 2 keys (old turn1 superseded, system preserved!)
            assert st_pt2["pin_supersessions"] >= 1
            assert st_pt2["pin_demotions"] == 0

            # 4. OpenAI POST /v1/chat/completions with prompt_cache_key (non-stream + SSE stream)
            oai_sys = _make_words("oai_sys_tok", 260)
            oai_req_1 = {
                "model": "subproc-e2e-llm",
                "max_tokens": 16,
                "prompt_cache_key": "oai-agent-1",
                "messages": [
                    {"role": "system", "content": oai_sys},
                    {"role": "user", "content": _make_words("oai_u1", 140)},
                ],
            }
            st_o1, hdr_o1, raw_o1 = _http_req(srv.host, srv.port, "POST", "/v1/chat/completions", oai_req_1)
            assert st_o1 == 200, raw_o1
            assert "x-fastsilicon-prefix-hash" in hdr_o1
            st_pt3 = mgr.prefix_tree_stats()
            assert st_pt3["pinned_keys_count"] == 3  # +1 OpenAI system pin across IPC!

            # Streaming OpenAI request with explicit unpinned session_id (to test DELETE /v1/sessions)
            oai_dead_req = {
                "model": "subproc-e2e-llm",
                "max_tokens": 8,
                "stream": True,
                "session_id": "sess-ephemeral-dead",
                "messages": [
                    {"role": "user", "content": _make_words("ephemeral_dead_tok", 400)},
                ],
            }
            st_od, _, raw_od = _http_req(srv.host, srv.port, "POST", "/v1/chat/completions", oai_dead_req)
            assert st_od == 200, raw_od
            assert "data: [DONE]" in raw_od

            # 5. Live DELETE /v1/sessions/sess-ephemeral-dead?evict=true executes across worker IPC!
            st_del, _, raw_del = _http_req(
                srv.host, srv.port, "DELETE", "/v1/sessions/sess-ephemeral-dead?evict=true"
            )
            assert st_del == 200, raw_del
            j_del = json.loads(raw_del)
            assert j_del["trees_scanned"] == 1
            assert j_del["released_entries"] >= 3
            assert j_del["ram_bytes_reclaimed"] > 0
            assert j_del["drafters_cleared"] == 1
            assert j_del["pinned_entries_preserved"] >= 3
            assert j_del["reclaimed"] is True

            # 6. Evict worker -> verify /health & DELETE /v1/sessions do NOT respawn unloaded worker!
            st_ev, _, raw_ev = _http_req(srv.host, srv.port, "POST", "/v1/lifecycle/evict")
            assert st_ev == 200
            assert json.loads(raw_ev)["evicted"] is True
            assert mgr.state == "UNLOADED"
            spawns_after_evict = mgr.spawn_count

            st_h1, _, raw_h1 = _http_req(srv.host, srv.port, "GET", "/health")
            assert st_h1 == 200
            h1 = json.loads(raw_h1)
            assert h1["lifecycle"]["state"] == "UNLOADED"
            assert str(disk_dir) not in raw_h1
            assert mgr.spawn_count == spawns_after_evict

            st_d1, _, raw_d1 = _http_req(srv.host, srv.port, "DELETE", "/v1/sessions/oai-agent-1?evict=true")
            assert st_d1 == 200
            assert json.loads(raw_d1)["released_entries"] == 0
            assert mgr.spawn_count == spawns_after_evict
            assert mgr.state == "UNLOADED"


# ---------------------------------------------------------------------------
# 3. Zero-Eager-MLX Import & Pure-CPU Isolation Check for idle_evict.py
# ---------------------------------------------------------------------------


def test_idle_evict_zero_eager_mlx_import_cpu() -> None:
    code = (
        "import sys\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "import fast_shared.idle_evict as ie\n"
        "from fast_shared.anthropic_api import _collect_engine_prefix_trees\n"
        "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None\n"
        "mgr = ie.SubprocessIdleEngineManager('os.path:join', idle_unload_sec=None, preload=False, register_atexit=False)\n"
        "try:\n"
        "    assert len(_collect_engine_prefix_trees(mgr)) == 1\n"
        "    assert mgr.release_session('s1', evict=True) == 0\n"
        "    assert mgr.prefix_tree_stats() == {}\n"
        "    assert mgr.spawn_count == 0\n"
        "finally:\n"
        "    mgr.close()\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_configure_prefix_disk_forwarding_and_respawn_survival_cpu(
    prefix_mock_env: tuple[str, dict[str, str]],
    tmp_path: Path,
) -> None:
    """Passing `prefix_disk_dir` to `RollingChatHTTPServer` configures the worker's disk store across respawns."""
    factory, env = prefix_mock_env
    disk_dir = tmp_path / "forwarded_disk_store"
    prompt_2048 = _make_words("fwd_disk_tok", 2048)

    with SubprocessIdleEngineManager(
        factory,
        factory_kwargs={"model_name": "mock-fwd-disk", "chunk_tokens": 256, "prefix_disk_dir": None},
        idle_unload_sec=None,
        env=env,
        register_atexit=False,
    ) as mgr:
        adapter = RollingOpenAIChatAdapter(
            mgr,
            model_name="mock-fwd-disk",
            min_free_mem_gib=0.0,
            include_agx_telemetry=False,
        )
        with RollingChatHTTPServer(
            adapter,
            host="127.0.0.1",
            port=0,
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_mb=64,
        ) as srv:
            # Worker 1 spawns with --prefix-disk-dir mounted automatically!
            r1 = mgr.generate_batch([prompt_2048], session_id="fwd-sess")
            assert r1.stats["reused_tokens"] == 0
            enc = mgr.encode_prompts([prompt_2048])
            assert mgr.pin_tokens(enc[0], breakpoint_tokens=2048, cache_control={"type": "ephemeral"}).admitted

            # Evict Worker 1 -> flushes to disk_dir -> Respawn Worker 2 -> 100% hit!
            assert mgr.evict_now() is True
            assert mgr.last_evict_flushed_segments >= 1
            r2 = mgr.generate_batch([prompt_2048], session_id="fwd-sess")
            assert r2.stats["reused_tokens"] == 2048
            assert r2.stats["disk_hits_delta"] >= 1

            # /health exposes PII-free prefix_disk stats (no filesystem path!)
            st_h, _, raw_h = _http_req(srv.host, srv.port, "GET", "/health")
            assert st_h == 200
            h_json = json.loads(raw_h)
            assert h_json["prefix_disk"]["enabled"] is True
            assert h_json["prefix_disk"]["disk_hits"] >= 1
            assert str(disk_dir) not in raw_h


def test_flush_engine_prefix_trees_discovers_single_and_rolling_cache_trees_cpu() -> None:
    """Verify `_flush_engine_prefix_trees` flushes disk-backed trees and skips non-disk trees in 0 ms."""
    from types import SimpleNamespace
    from fast_shared.idle_evict import _flush_engine_prefix_trees

    calls: list[str] = []

    class _StubTree:
        def __init__(self, name: str, *, has_disk: bool) -> None:
            self.name = name
            self.disk_store = object() if has_disk else None

        def flush_to_disk(self) -> int:
            calls.append(self.name)
            return 2

    t_main = _StubTree("main_disk", has_disk=True)
    t_nodisk = _StubTree("nodisk", has_disk=False)
    t_roll = _StubTree("rolling_disk", has_disk=True)
    eng = SimpleNamespace(
        prefix_tree=t_main,
        _rolling_cache={
            (1, "k1"): SimpleNamespace(prefix_tree=t_nodisk),
            (2, "k2"): SimpleNamespace(prefix_tree=t_roll),
            (3, "dup"): SimpleNamespace(prefix_tree=t_main),
        },
    )
    flushed = _flush_engine_prefix_trees(eng)
    assert flushed == 4
    assert calls == ["main_disk", "rolling_disk"]


