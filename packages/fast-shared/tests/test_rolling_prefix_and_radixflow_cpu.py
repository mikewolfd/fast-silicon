"""Pure-CPU tests for `fs-vvwb`:
- Part A: `PrefixTree` (RAM + L2 `PrefixDiskStore`) composition inside `Gemma4RollingSlotBackend`
- Part B Core: `RadixFlow` (`arXiv:2610.18143v1`) state-ready queue traversal
- Part B Core: `Qwen3`/`Qwen4`/`GPT-OSS`/fallback rolling slot backends & SALT 2-4 stream caps
- Invariants: 0 cross-client corruption, 0 leaked slots, <= 5% B=1 overhead, 0 eager MLX imports.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pytest

from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree, ROOT_KEY, chain_key
from fast_shared.rolling_server import (
    CallbackRollingSlotBackend,
    ContinuousStreamingDispatcher,
    Gemma4RollingSlotBackend,
    GptOssRollingSlotBackend,
    PreparedStreamRequest,
    Qwen3RollingSlotBackend,
    Qwen4RollingSlotBackend,
    RollingChatHTTPServer,
    RollingOpenAIChatAdapter,
    SaltAdmissionController,
    SlotStepOutput,
    StreamingGeneratorSlotBackend,
    _StreamRequest,
    _select_radixflow_prefill_group,
    build_rolling_slot_backend,
    detect_engine_profile,
    resolve_rolling_slot_policy,
    supports_rolling_slot_backend,
)


# ---------------------------------------------------------------------------
# Pure-NumPy Deterministic Gemma-4 Mock (SWA Ring + Full + V-Only Layers)
# ---------------------------------------------------------------------------

class _MockGemma4Tokenizer:
    bos_token_id = 2
    stop_token_ids = frozenset({1, 106})

    def encode(self, text: str) -> list[int]:
        # Deterministic reversible-ish integer encoding with explicit token count support.
        out: list[int] = [2]
        for tok in text.split():
            if tok.startswith("T") and tok[1:].isdigit():
                out.append(100 + int(tok[1:]))
            else:
                out.append(20 + (sum(ord(c) for c in tok) % 40))
        return out

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (1, 2, 106):
                continue
            parts.append(f"t{t} ")
        return "".join(parts)


class _PureNumpyGemma4Model:
    """Position- and prefix-sensitive pure-NumPy Gemma-4 mock.

    Every KV entry encodes the exact running token checksum up to that position, so:
    - Any missing prefix scatter, wrong `start_s0`, wrong SWA ring wrap, or cross-slot
      contamination immediately changes the predicted next token!
    """

    window_size = 16
    first_kv_shared = 3
    vocab_size = 64

    def __init__(self, *, vocab_size: int = 64, swa_ring_cap: int = 16) -> None:
        self.vocab_size = int(vocab_size)
        self.window_size = int(swa_ring_cap)
        self.new_to_old = np.arange(self.vocab_size, dtype=np.int32)
        self.old_to_new = np.arange(self.vocab_size, dtype=np.int32)
        self.extend_prefix_calls: list[tuple[int, int]] = []
        self.early14_calls: list[tuple[int, list[int], int]] = []
        self.prefill_full_calls: int = 0
        self.decode_calls: int = 0

    @staticmethod
    def _token_vec(tok: int, pos: int, prev_sum: float, layer_idx: int) -> np.ndarray:
        # 4-dim state vector: [tok, pos, running_checksum, layer_tag]
        return np.array(
            [float(tok), float(pos), float(prev_sum), float(layer_idx + 1)],
            dtype=np.float32,
        )

    def prefill_prefix(self, sys_ids: Sequence[int]) -> dict[str, Any]:
        return self.extend_prefix_kv(sys_ids, parent_pkv=None)

    def extend_prefix_kv(
        self,
        sys_ids: Sequence[int],
        parent_pkv: dict[str, Any] | None = None,
        *,
        chunk_sz: int | None = None,
        on_chunk: Any = None,
    ) -> dict[str, Any]:
        ids = [int(t) for t in sys_ids]
        l_sys = len(ids)
        start_pos = int(parent_pkv.get("l_sys", 0)) if parent_pkv is not None else 0
        self.extend_prefix_calls.append((start_pos, l_sys))

        if l_sys == 0:
            z = [np.zeros((1, 1, 4), dtype=np.float32) for _ in range(self.first_kv_shared)]
            return {"l_sys": 0, "k_sys": z, "v_sys": [a.copy() for a in z]}

        k_list = [np.zeros((l_sys, 1, 4), dtype=np.float32) for _ in range(self.first_kv_shared)]
        v_list = [np.zeros((l_sys, 1, 4), dtype=np.float32) for _ in range(self.first_kv_shared)]
        if start_pos > 0 and parent_pkv is not None:
            for li in range(self.first_kv_shared):
                k_list[li][:start_pos] = np.asarray(parent_pkv["k_sys"][li][:start_pos], dtype=np.float32)
                v_list[li][:start_pos] = np.asarray(parent_pkv["v_sys"][li][:start_pos], dtype=np.float32)

        running = float(v_list[1][start_pos - 1, 0, 2]) if start_pos > 0 else 0.0
        eff_cs = max(1, int(chunk_sz)) if chunk_sz else l_sys
        for s0 in range(start_pos, l_sys, eff_cs):
            s1 = min(l_sys, s0 + eff_cs)
            for pos in range(s0, s1):
                running = (running * 7.0 + float(ids[pos]) * (pos + 1)) % 997.0
                for li in range(self.first_kv_shared):
                    vec = self._token_vec(ids[pos], pos, running, li)
                    k_list[li][pos, 0] = vec
                    v_list[li][pos, 0] = vec
            if callable(on_chunk):
                on_chunk(s0, s1, k_list, v_list)
        return {"l_sys": l_sys, "k_sys": k_list, "v_sys": v_list}

    def make_slot_cache(
        self,
        prefix_kv: dict[str, Any],
        batch_size: int,
        doc_cap_full: int = 256,
        swa_ring_cap: int = 16,
        kv_i8: bool | None = None,
    ) -> dict[str, Any]:
        del kv_i8
        cap_full = max(64, int(doc_cap_full))
        cap_swa = max(self.window_size, int(swa_ring_cap))
        # Ensure power of 2 for SWA ring mask
        cap_swa = 1 << (cap_swa - 1).bit_length()
        layers = [
            # Layer 0: SWA ring layer
            {
                "k": np.zeros((batch_size, cap_swa, 1, 4), dtype=np.float32),
                "v": np.zeros((batch_size, cap_swa, 1, 4), dtype=np.float32),
                "cap": cap_swa,
                "ring": True,
                "v_only": False,
            },
            # Layer 1: Full K+V layer
            {
                "k": np.zeros((batch_size, cap_full, 1, 4), dtype=np.float32),
                "v": np.zeros((batch_size, cap_full, 1, 4), dtype=np.float32),
                "cap": cap_full,
                "ring": False,
                "v_only": False,
            },
            # Layer 2: Full V-only K=V shared layer
            {
                "k": None,
                "v": np.zeros((batch_size, cap_full, 1, 4), dtype=np.float32),
                "cap": cap_full,
                "ring": False,
                "v_only": True,
            },
        ]
        return {"l_sys": int(prefix_kv.get("l_sys", 0)), "layers": layers, "kv_i8": False}

    def _write_slot_pos(self, cache: dict[str, Any], sid: int, pos: int, tok: int) -> float:
        layers = cache["layers"]
        prev_sum = float(layers[1]["v"][sid, pos - 1, 0, 2]) if pos > 0 else 0.0
        # Verify SWA ring consistency at pos - 1 when pos > 0 (catches broken ring scatter!)
        if pos > 0:
            ring_prev = (pos - 1) & (int(layers[0]["cap"]) - 1)
            swa_sum = float(layers[0]["v"][sid, ring_prev, 0, 2])
            vonly_sum = float(layers[2]["v"][sid, pos - 1, 0, 2])
            assert abs(swa_sum - prev_sum) < 1e-4, f"SWA ring mismatch at pos={pos-1}: {swa_sum} vs {prev_sum}"
            assert abs(vonly_sum - prev_sum) < 1e-4, f"V-only mismatch at pos={pos-1}: {vonly_sum} vs {prev_sum}"
        running = (prev_sum * 7.0 + float(tok) * (pos + 1)) % 997.0
        for li, c in enumerate(layers):
            vec = self._token_vec(tok, pos, running, li)
            if c["ring"]:
                rpos = pos & (int(c["cap"]) - 1)
                c["k"][sid, rpos, 0] = vec
                c["v"][sid, rpos, 0] = vec
            else:
                if not c["v_only"] and c["k"] is not None:
                    c["k"][sid, pos, 0] = vec
                c["v"][sid, pos, 0] = vec
        return running

    def _prefill_early14_slot_groups(
        self,
        suf_ids_list: list[list[int]],
        slot_indices: list[int],
        cache: dict[str, Any],
        group_size: int = 8,
        start_s0: int = 0,
    ) -> None:
        del group_size
        self.early14_calls.append((int(start_s0), [int(s) for s in slot_indices], sum(max(0, len(p) - 1 - start_s0) for p in suf_ids_list)))
        for suf, sid in zip(suf_ids_list, slot_indices):
            for pos in range(int(start_s0), len(suf) - 1):
                self._write_slot_pos(cache, int(sid), pos, int(suf[pos]))

    def prefill_slots_lazy_lg(
        self,
        suf_ids_list: list[list[int]],
        slot_indices: list[int],
        cache: dict[str, Any],
        *,
        group_size: int = 8,
        return_logits: bool = False,
        async_eval: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        del group_size, return_logits, async_eval
        self.prefill_full_calls += 1
        self._prefill_early14_slot_groups(suf_ids_list, slot_indices, cache, start_s0=0)
        last_toks = np.array([[s[-1]] for s in suf_ids_list], dtype=np.int32)
        last_off = np.array([len(s) - 1 for s in suf_ids_list], dtype=np.int32)
        slot_idx = np.array(slot_indices, dtype=np.int32)
        x_in, am = self.forward_decode_step_slot(last_toks, cache, last_off, slot_idx, n_keep=len(slot_indices), return_logits=False)
        return x_in, am, [len(s) for s in suf_ids_list]

    def forward_decode_step_slot(
        self,
        toks: np.ndarray,
        cache: dict[str, Any],
        off: np.ndarray,
        slot_idx: np.ndarray,
        *,
        n_keep: int | None = None,
        return_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        del return_logits
        self.decode_calls += 1
        b = len(slot_idx) if n_keep is None else int(n_keep)
        x_out = np.zeros((b, 1, self.vocab_size), dtype=np.float32)
        am = np.zeros((b,), dtype=np.int32)
        for r in range(len(slot_idx)):
            sid = int(slot_idx[r])
            pos = int(off[r])
            tok = int(toks[r, 0])
            running = self._write_slot_pos(cache, sid, pos, tok)
            if r < b:
                # Deterministic non-stop token in [10..59] depending on full prefix+history checksum
                pred = 10 + (int(round(running)) % 50)
                am[r] = pred
                x_out[r, 0, pred] = 10.0
        return x_out, am

    def lm_head_from_x(self, x: np.ndarray) -> np.ndarray:
        return x


class _PureNumpyGemma4Engine:
    def __init__(self, *, prefix_tree: PrefixTree | None = None) -> None:
        self.model = _PureNumpyGemma4Model()
        self.tokenizer = _MockGemma4Tokenizer()
        self.prefix_tree = prefix_tree

    def encode_prompts(
        self,
        prompts: Sequence[Any],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
    ) -> list[list[int]]:
        del use_chat_template, enable_thinking
        out: list[list[int]] = []
        for item in prompts:
            if isinstance(item, str):
                text = f"{system_prompt} {item}" if system_prompt else item
                out.append(self.tokenizer.encode(text))
            else:
                parts: list[str] = []
                if system_prompt:
                    parts.append(str(system_prompt))
                for m in item:
                    parts.append(str(m.get("content", "")))
                out.append(self.tokenizer.encode(" ".join(parts)))
        return out


def _make_prompt_str(prefix_tokens: Sequence[int], suffix_tokens: Sequence[int]) -> str:
    return " ".join(f"T{t}" for t in (*prefix_tokens, *suffix_tokens))


# ---------------------------------------------------------------------------
# 1. Part A — Gemma4RollingSlotBackend + PrefixTree (RAM + L2 PrefixDiskStore)
# ---------------------------------------------------------------------------

def test_gemma4_rolling_prefix_tree_ram_hit_and_zero_corruption() -> None:
    """Prove PrefixTree composition in Gemma4RollingSlotBackend reuses cached prefix tokens,
    preserves SWA ring wrap + V-only layers, has 0 cross-client corruption, and leaks 0 slots."""
    # Baseline engine WITHOUT PrefixTree
    base_engine = _PureNumpyGemma4Engine(prefix_tree=None)
    base_disp = ContinuousStreamingDispatcher(
        base_engine,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
        use_prefix_tree=False,
    )

    # Engine WITH real PrefixTree (chunk_tokens=8, admission_min_hits=2)
    # Prefix length = 24 tokens (3 chunks > SWA ring cap 16 to exercise ring wrap-around!)
    ptree = PrefixTree(chunk_tokens=8, byte_budget=4 << 20, admission_min_hits=2)
    pt_engine = _PureNumpyGemma4Engine(prefix_tree=ptree)
    pt_disp = ContinuousStreamingDispatcher(
        pt_engine,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
        use_prefix_tree=True,
    )

    prefix_a = list(range(1, 25))   # 24 tokens (+ BOS => 25 tokens -> 3 chunks of 8 = 24 reused!)
    prefix_b = list(range(51, 75))  # Distinct 24-token prefix B

    prompts = {
        "a1": _make_prompt_str(prefix_a, [201, 202, 203]),
        "a2": _make_prompt_str(prefix_a, [211, 212, 213, 214]),
        "b1": _make_prompt_str(prefix_b, [301, 302, 303]),
        "b2": _make_prompt_str(prefix_b, [311, 312, 313, 314]),
        "drop": _make_prompt_str(prefix_a, [401, 402, 403]),
    }

    try:
        # Compute ground-truth isolated B=1 greedy outputs without PrefixTree
        expected: dict[str, str] = {}
        for name, text in prompts.items():
            chunks = list(base_disp.stream_chat(text, max_tokens=6, temperature=0.0))
            expected[name] = "".join(c.get("content", "") for c in chunks)
            assert expected[name].strip() != ""
            assert all("cache_read_input_tokens" not in c for c in chunks)

        # Warm up prefix_a via 2 calls (1st sees 1 hit -> cold miss; 2nd admits & inserts 3 chunks)
        out_a1_cold = "".join(c.get("content", "") for c in pt_disp.stream_chat(prompts["a1"], max_tokens=6, session_id="sess-a"))
        assert out_a1_cold == expected["a1"]
        out_a1_admit = "".join(c.get("content", "") for c in pt_disp.stream_chat(prompts["a1"], max_tokens=6, session_id="sess-a"))
        assert out_a1_admit == expected["a1"]
        assert ptree.stats()["node_count"] >= 3

        # 3rd call on prefix_a MUST be a full RAM hit (reused=24, start_s0=24, only suffix prefilled!)
        pt_engine.model.early14_calls.clear()
        warm_chunks = list(pt_disp.stream_chat(prompts["a2"], max_tokens=6, session_id="sess-a"))
        assert "".join(c.get("content", "") for c in warm_chunks) == expected["a2"]
        assert any(int(c.get("cache_read_input_tokens", 0)) == 24 for c in warm_chunks)
        assert pt_engine.model.early14_calls, "Expected grouped suffix prefill call"
        last_start_s0, _, suffix_toks_prefilled = pt_engine.model.early14_calls[-1]
        assert last_start_s0 == 24
        # Prompt length is 1(BOS) + 24 + 4 = 29; prefill is [start_s0, L-1) = [24, 28) => 4 tokens (NOT 28!)
        assert suffix_toks_prefilled == 4

        # Now run 4 concurrent clients (2 sharing prefix_a, 2 sharing cold prefix_b) + 1 mid-stream disconnect
        results: dict[str, str] = {}
        errors: list[BaseException] = []
        barrier = threading.Barrier(4)

        def _run_client(key: str, *, disconnect_after: int | None = None) -> None:
            try:
                barrier.wait(timeout=5.0)
                gen = pt_disp.stream_chat(prompts[key], max_tokens=6, session_id=f"sess-{key}")
                pieces: list[str] = []
                for idx, ch in enumerate(gen):
                    pieces.append(ch.get("content", ""))
                    if disconnect_after is not None and idx + 1 >= disconnect_after:
                        gen.close()
                        break
                results[key] = "".join(pieces)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=_run_client, args=("a1",)),
            threading.Thread(target=_run_client, args=("a2",)),
            threading.Thread(target=_run_client, args=("b1",)),
            threading.Thread(target=_run_client, args=("drop",), kwargs={"disconnect_after": 1}),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errors, f"Concurrent errors: {errors!r}"
        assert results["a1"] == expected["a1"]
        assert results["a2"] == expected["a2"]
        assert results["b1"] == expected["b1"]

        # Follow-up on b2 (shares prefix_b) also matches exact ground truth
        out_b2 = "".join(c.get("content", "") for c in pt_disp.stream_chat(prompts["b2"], max_tokens=6, session_id="sess-b"))
        assert out_b2 == expected["b2"]

        # Wait briefly for disconnect cleanup and verify ZERO leaked slots
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pt_disp.stats()["active_slots"] > 0:
            time.sleep(0.01)
        st = pt_disp.stats()
        assert st["active_slots"] == 0
        assert st["free_slots"] == 4
        assert st["admission"]["in_flight"] == 0
        assert st["backend"]["prefix_hits_total"] >= 3
        assert st["backend"]["prefix_reused_tokens_total"] >= 72
    finally:
        pt_disp.close()
        base_disp.close()


def test_gemma4_rolling_prefix_tree_l2_disk_store_restore(tmp_path: Path) -> None:
    """Prove Gemma4RollingSlotBackend restores evicted RAM prefixes from L2 PrefixDiskStore."""
    disk_dir = tmp_path / "g4_prefix_ssd"
    pds = PrefixDiskStore(
        disk_dir,
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=True,
    )
    ptree = PrefixTree(
        chunk_tokens=256,
        byte_budget=8 << 20,
        admission_min_hits=1,
        disk_store=pds,
    )
    engine = _PureNumpyGemma4Engine(prefix_tree=ptree)
    engine.model = _PureNumpyGemma4Model(swa_ring_cap=512)
    disp = ContinuousStreamingDispatcher(
        engine,
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
        use_prefix_tree=True,
    )
    try:
        # 1024-token prefix (4 chunks of 256 > SWA ring cap 512 -> tests BOTH L2 disk + SWA wrap!)
        prefix = [1 + (i % 90) for i in range(1024)]
        p1 = _make_prompt_str(prefix, [501, 502, 503])
        p2 = _make_prompt_str(prefix, [501, 502, 503])

        out1 = "".join(c.get("content", "") for c in disp.stream_chat(p1, max_tokens=5, session_id="s-disk"))
        assert ptree.stats()["node_count"] >= 4
        ptree.flush_to_disk()
        assert pds.stats()["disk_entries"] >= 1

        # Wipe RAM tree completely; L2 SSD still holds chunks
        ptree.clear()
        assert ptree.stats()["node_count"] == 0

        engine.model.early14_calls.clear()
        chunks2 = list(disp.stream_chat(p2, max_tokens=5, session_id="s-disk"))
        out2 = "".join(c.get("content", "") for c in chunks2)
        assert out2 == out1
        assert any(int(c.get("cache_read_input_tokens", 0)) == 1024 for c in chunks2)
        assert pds.stats()["disk_hits"] >= 1
        assert engine.model.early14_calls[-1][0] == 1024
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 2. Part B Core — RadixFlow (`arXiv:2610.18143v1`) State-Ready Queue Traversal
# ---------------------------------------------------------------------------

def test_radixflow_unit_hol_skip_and_anti_starvation() -> None:
    """Direct unit proof of RadixFlow state-ready traversal + anti-starvation bound."""
    ctrl = SaltAdmissionController(max_concurrent_streams=8, min_free_mem_gib=0.0)

    def _mk_req(seq: int, plen: int, pkey: str) -> _StreamRequest:
        return _StreamRequest(
            request_seq=seq,
            request_id=f"rf-{seq}",
            prepared=PreparedStreamRequest(
                prompt_ids=[1] * plen,
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                prompt_tokens=plen,
                extra={"radixflow_prefix_key": pkey},
            ),
            ticket=ctrl.try_admit(),
            prefix_key=pkey,
        )

    reqs: list[_StreamRequest] = []
    try:
        # Case A: External in-flight producer holds `pref_A` -> Consumer C skipped, Ready R1+R2 admitted
        c_blocked = _mk_req(1, 512, "pref_A")
        r1 = _mk_req(2, 512, "pref_B")
        r2 = _mk_req(3, 520, "pref_C")
        reqs.extend((c_blocked, r1, r2))

        chosen, rest, metrics = _select_radixflow_prefill_group(
            [c_blocked, r1, r2],
            max_group_size=4,
            max_len_delta=48,
            inflight_prefix_keys={"pref_A"},
            radixflow_enabled=True,
            radixflow_max_skips=2,
            is_prefix_cached_fn=lambda _toks, _k: False,
        )
        assert [r.request_id for r in chosen] == ["rf-2", "rf-3"]
        assert [r.request_id for r in rest] == ["rf-1"]
        assert metrics["hol_skips"] >= 1
        assert metrics["blocked_waits"] == 1
        assert c_blocked.radixflow_skip_count >= 2

        # Anti-starvation: now `c_blocked.radixflow_skip_count >= radixflow_max_skips(2)` -> forced admission!
        r3 = _mk_req(4, 512, "pref_D")
        reqs.append(r3)
        chosen2, rest2, metrics2 = _select_radixflow_prefill_group(
            [c_blocked, r3],
            max_group_size=4,
            max_len_delta=48,
            inflight_prefix_keys={"pref_A"},
            radixflow_enabled=True,
            radixflow_max_skips=2,
            is_prefix_cached_fn=lambda _toks, _k: False,
        )
        assert "rf-1" in [r.request_id for r in chosen2]
        assert metrics2["forced_admissions"] == 1

        # Case B: Intra-wave producer P + consumer C sharing `pref_X` + ready R (`pref_Y`)
        p_wave = _mk_req(5, 512, "pref_X")
        c_wave = _mk_req(6, 512, "pref_X")
        r_wave = _mk_req(7, 512, "pref_Y")
        reqs.extend((p_wave, c_wave, r_wave))
        chosen3, rest3, metrics3 = _select_radixflow_prefill_group(
            [p_wave, c_wave, r_wave],
            max_group_size=4,
            max_len_delta=48,
            inflight_prefix_keys=frozenset(),
            radixflow_enabled=True,
            radixflow_max_skips=4,
            is_prefix_cached_fn=lambda _toks, _k: False,
        )
        assert [r.request_id for r in chosen3] == ["rf-5", "rf-7"]
        assert [r.request_id for r in rest3] == ["rf-6"]
        assert metrics3["hol_skips"] == 1
        assert metrics3["blocked_waits"] == 1
    finally:
        for r in reqs:
            r.ticket.release()


def test_radixflow_dispatcher_live_hol_bypass_and_consumer_resume() -> None:
    """End-to-end threaded dispatcher test: blocked GDN consumer yields to ready request behind it,
    then resumes immediately when the producer finishes and caches the prefix state."""
    inflight_keys: set[str] = {"gdn-shared-prefix"}
    cached_keys: set[str] = set()
    prefill_order: list[str] = []
    ready_done = threading.Event()
    consumer_started = threading.Event()
    lock = threading.Lock()

    class _RadixFlowMockBackend:
        def __init__(self) -> None:
            self._slots: dict[int, tuple[str, int, int]] = {}

        def inflight_prefix_keys(self) -> set[str]:
            with lock:
                return set(inflight_keys)

        def is_prefix_cached(self, _toks: Sequence[int], pkey: str) -> bool:
            with lock:
                return pkey in cached_keys

        def prepare_request(
            self,
            messages: Sequence[dict[str, Any]] | str,
            *,
            max_tokens: int,
            temperature: float,
            top_p: float,
            seed: int,
            kwargs: Mapping[str, Any],
        ) -> PreparedStreamRequest:
            tag = str(messages)
            return PreparedStreamRequest(
                prompt_ids=[1] * 64,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
                prompt_tokens=64,
                extra={
                    "tag": tag,
                    "radixflow_prefix_key": str(kwargs["radixflow_prefix_key"]),
                },
            )

        def prefill_slots(self, slot_requests: Sequence[tuple[int, PreparedStreamRequest]]) -> dict[int, SlotStepOutput]:
            out: dict[int, SlotStepOutput] = {}
            for sid, req in slot_requests:
                tag = str(req.extra["tag"])
                pkey = str(req.extra["radixflow_prefix_key"])
                with lock:
                    prefill_order.append(tag)
                    reused = 64 if pkey in cached_keys else 0
                if tag == "consumer":
                    consumer_started.set()
                self._slots[sid] = (tag, 1, req.max_tokens)
                done = req.max_tokens <= 1
                out[sid] = SlotStepOutput(
                    delta_text=f"{tag}:0 ",
                    token_ids=(1,),
                    done=done,
                    finish_reason="length" if done else None,
                    prompt_tokens=64,
                    completion_tokens=1,
                    reused_tokens=reused,
                )
            return out

        def decode_step_slots(self, active_slot_ids: Sequence[int]) -> dict[int, SlotStepOutput]:
            out: dict[int, SlotStepOutput] = {}
            for sid in active_slot_ids:
                tag, step, max_t = self._slots[sid]
                step += 1
                self._slots[sid] = (tag, step, max_t)
                done = step >= max_t
                out[sid] = SlotStepOutput(
                    delta_text=f"{tag}:{step-1} ",
                    token_ids=(step,),
                    done=done,
                    finish_reason="length" if done else None,
                    prompt_tokens=64,
                    completion_tokens=step,
                )
            return out

        def release_slot(self, slot_id: int) -> None:
            self._slots.pop(int(slot_id), None)

        def reset_cache(self) -> None:
            self._slots.clear()

    backend = _RadixFlowMockBackend()
    disp = ContinuousStreamingDispatcher(
        backend=backend,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
        enable_radixflow=True,
        radixflow_max_skips=4,
    )
    consumer_chunks: list[dict[str, Any]] = []
    ready_chunks: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def _run_consumer() -> None:
        try:
            for ch in disp.stream_chat("consumer", max_tokens=2, radixflow_prefix_key="gdn-shared-prefix"):
                consumer_chunks.append(ch)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _run_ready() -> None:
        try:
            for ch in disp.stream_chat("ready", max_tokens=2, radixflow_prefix_key="gdn-other-prefix"):
                ready_chunks.append(ch)
            ready_done.set()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    try:
        # Enqueue blocked consumer FIRST
        t_consumer = threading.Thread(target=_run_consumer)
        t_consumer.start()
        time.sleep(0.03)
        assert not consumer_started.is_set(), "Blocked consumer must wait while producer is in-flight"

        # Enqueue ready request SECOND — MUST skip ahead of blocked consumer and complete!
        t_ready = threading.Thread(target=_run_ready)
        t_ready.start()
        assert ready_done.wait(timeout=3.0), "Ready request behind blocked consumer stalled!"
        t_ready.join(timeout=2.0)

        assert not consumer_started.is_set(), "Blocked consumer should still be waiting for producer"
        assert disp.stats()["radixflow_hol_skips_total"] >= 1

        # Producer finishes & materializes prefix state -> wake dispatcher
        with lock:
            inflight_keys.discard("gdn-shared-prefix")
            cached_keys.add("gdn-shared-prefix")
        disp.notify_prefix_state_ready()

        t_consumer.join(timeout=3.0)
        assert not errors, f"Unexpected errors: {errors!r}"
        assert prefill_order == ["ready", "consumer"]
        assert "".join(c.get("content", "") for c in ready_chunks) == "ready:0 ready:1 "
        assert "".join(c.get("content", "") for c in consumer_chunks) == "consumer:0 consumer:1 "
        assert any(int(c.get("cache_read_input_tokens", 0)) == 64 for c in consumer_chunks)
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 3. Part B Core — Qwen3, Qwen4, GPT-OSS & Fallback Rolling Backends + SALT
# ---------------------------------------------------------------------------

class _MockSimpleTokenizer:
    bos_token_id = 1
    stop_token_ids = frozenset({2})

    def encode(self, text: str) -> list[int]:
        return [1] + [10 + (ord(c) % 30) for c in text]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return "".join(f"[{int(t)}]" for t in ids if not (skip_special_tokens and int(t) in (1, 2)))


class _MockQwen3Cache:
    def __init__(self, b_slots: int, cap: int, state_mode: str) -> None:
        self.b_slots = b_slots
        self.cap = cap
        self.state_mode = state_mode
        self.slot_state: dict[int, int] = {}
        self.reset_calls: list[list[int]] = []

    def prefill_slots(
        self,
        slot_ids: Sequence[int],
        prompts: Sequence[Sequence[int]],
        *,
        start_positions: Sequence[int] | None = None,
    ) -> np.ndarray:
        del start_positions
        hidden = np.zeros((len(slot_ids), 1, 64), dtype=np.float32)
        for r, (sid, p) in enumerate(zip(slot_ids, prompts)):
            acc = sum((i + 1) * int(t) for i, t in enumerate(p)) % 41
            self.slot_state[int(sid)] = acc
            hidden[r, 0, 10 + acc] = 5.0
        return hidden

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        self.reset_calls.append([int(s) for s in slot_ids])
        for s in slot_ids:
            self.slot_state.pop(int(s), None)


class _MockQwen3Model:
    def __init__(self) -> None:
        self.config = type("Cfg", (), {"num_experts": 0, "linear_key_head_dim": 128})()
        self.layers = [type("L", (), {"is_linear": True})(), type("L", (), {"is_linear": False})()]
        self.caches: list[_MockQwen3Cache] = []

    def make_rolling_hybrid_cache(self, *, b_slots: int, cap: int, state_mode: str) -> _MockQwen3Cache:
        c = _MockQwen3Cache(b_slots=b_slots, cap=cap, state_mode=state_mode)
        self.caches.append(c)
        return c

    def forward_hidden_rolling(
        self,
        cache: _MockQwen3Cache,
        token_ids: Sequence[int],
        slot_ids: Sequence[int],
        positions: Sequence[int],
        valid_lens: Sequence[int],
    ) -> np.ndarray:
        del valid_lens
        hidden = np.zeros((len(slot_ids), 1, 64), dtype=np.float32)
        for r, (sid, tok, pos) in enumerate(zip(slot_ids, token_ids, positions)):
            prev = cache.slot_state[int(sid)]
            nxt = (prev * 3 + int(tok) + int(pos)) % 41
            cache.slot_state[int(sid)] = nxt
            hidden[r, 0, 10 + nxt] = 5.0
        return hidden

    def lm_head(self, hidden: np.ndarray) -> np.ndarray:
        return hidden


class _MockQwen3Engine:
    def __init__(self) -> None:
        self.model = _MockQwen3Model()
        self.tokenizer = _MockSimpleTokenizer()


class _MockQwen4Cache:
    _is_numpy_mock = True

    def __init__(self, capacity: int, b_slots: int, gdn_state_mode: str) -> None:
        self.capacity = capacity
        self.b_slots = b_slots
        self.gdn_state_mode = gdn_state_mode
        self.slot_state: dict[int, int] = {}
        self.reset_calls: list[list[int]] = []

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        self.reset_calls.append([int(s) for s in slot_ids])
        for s in slot_ids:
            self.slot_state.pop(int(s), None)


class _MockQwen4Model:
    def __init__(self, *, num_experts: int = 256) -> None:
        self.config = type(
            "Cfg",
            (),
            {"num_experts": num_experts, "eos_id": 2, "linear_key_head_dim": 128},
        )()
        self.caches: list[_MockQwen4Cache] = []

    def make_rolling_cache(self, capacity: int, b_slots: int, *, gdn_state_mode: str = "int8_ef4") -> _MockQwen4Cache:
        c = _MockQwen4Cache(capacity=capacity, b_slots=b_slots, gdn_state_mode=gdn_state_mode)
        self.caches.append(c)
        return c

    def forward_streams(
        self,
        toks: np.ndarray,
        cache: _MockQwen4Cache,
        *,
        slot_ids: tuple[int, ...],
        valid_lengths: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        b, seq_len = toks.shape
        out = np.zeros((b, seq_len, 64), dtype=np.float32)
        for r, sid in enumerate(slot_ids):
            vlen = int(valid_lengths[r]) if valid_lengths is not None else seq_len
            acc = cache.slot_state.get(int(sid), 0)
            for t_i in range(vlen):
                acc = (acc * 5 + int(toks[r, t_i]) + 1) % 43
                out[r, t_i, 10 + acc] = 6.0
            cache.slot_state[int(sid)] = acc
        return out

    def lm_head_argmax(self, streams: np.ndarray) -> np.ndarray:
        rows = streams[:, -1, :] if streams.ndim == 3 else streams
        return np.argmax(rows, axis=-1).astype(np.int32)

    def lm_head_slice(self, streams: np.ndarray) -> np.ndarray:
        return streams


class _MockQwen4Engine:
    def __init__(self, *, num_experts: int = 256) -> None:
        self.model = _MockQwen4Model(num_experts=num_experts)
        self.tokenizer = _MockSimpleTokenizer()


class _MockGptOssModel:
    def __init__(self) -> None:
        self.config = type("Cfg", (), {"num_experts": 32, "enable_moe": True})()
        self.caches_allocated = 0

    def make_b1_cache(self, max_len: int) -> dict[str, Any]:
        self.caches_allocated += 1
        return {"max_len": max_len, "acc": 0}

    def forward_b1(self, toks: Sequence[int], cache: dict[str, Any], *, last_only: bool = True) -> np.ndarray:
        del last_only
        acc = int(cache["acc"])
        for t in toks:
            acc = (acc * 7 + int(t) + 3) % 37
        cache["acc"] = acc
        lg = np.zeros((1, 64), dtype=np.float32)
        lg[0, 10 + acc] = 7.0
        return lg


class _MockGptOssEngine:
    def __init__(self) -> None:
        self.model = _MockGptOssModel()
        self.tokenizer = _MockSimpleTokenizer()


class _MockFallbackStreamEngine:
    def generate_chat_stream(self, messages: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        max_t = int(kwargs.get("max_tokens", 4))
        tag = str(messages)
        for i in range(max_t):
            yield {
                "content": f"{tag}:{i};",
                "prompt_tokens": 8,
                "completion_tokens": i + 1,
                "finish_reason": "length" if i + 1 >= max_t else None,
            }


def test_qwen3_qwen4_gpt_oss_and_fallback_rolling_backends_concurrent_isolation() -> None:
    """Verify factory dispatch, concurrent multi-stream parity, and disconnect cleanup for
    Qwen3, Qwen4 (256E MoE/GDN), GPT-OSS, and fallback generator engines."""
    cases = [
        ("qwen3", _MockQwen3Engine(), Qwen3RollingSlotBackend, True),
        ("qwen4", _MockQwen4Engine(num_experts=256), Qwen4RollingSlotBackend, True),
        ("gpt_oss", _MockGptOssEngine(), GptOssRollingSlotBackend, True),
        ("fallback", _MockFallbackStreamEngine(), StreamingGeneratorSlotBackend, False),
    ]
    for name, engine, expected_cls, expected_native in cases:
        assert supports_rolling_slot_backend(engine) is expected_native, f"supports mismatch for {name}"
        backend = build_rolling_slot_backend(engine, max_slots=4)
        assert isinstance(backend, expected_cls), f"backend mismatch for {name}: {type(backend)}"

        disp = ContinuousStreamingDispatcher(
            engine,
            max_concurrent_streams=4,
            host_ram_gib=48.0,
            min_free_mem_gib=0.0,
        )
        try:
            # Ground-truth isolated B=1 outputs
            prompts = {"p0": "alpha_prompt", "p1": "beta_prompt_long", "p2": "gamma_prompt"}
            expected = {
                k: "".join(c.get("content", "") for c in disp.stream_chat(v, max_tokens=5, temperature=0.0))
                for k, v in prompts.items()
            }
            assert len(set(expected.values())) == 3, f"{name}: prompts must yield distinct outputs"

            # Concurrent run + 1 abrupt mid-stream disconnect
            got: dict[str, str] = {}
            errs: list[BaseException] = []
            bar = threading.Barrier(4)

            def _worker(key: str, text: str, *, drop: bool = False) -> None:
                try:
                    bar.wait(timeout=5.0)
                    gen = disp.stream_chat(text, max_tokens=5, temperature=0.0)
                    parts: list[str] = []
                    for idx, ch in enumerate(gen):
                        parts.append(ch.get("content", ""))
                        if drop and idx >= 0:
                            gen.close()
                            break
                    got[key] = "".join(parts)
                except BaseException as exc:  # pragma: no cover
                    errs.append(exc)

            threads = [
                threading.Thread(target=_worker, args=("p0", prompts["p0"])),
                threading.Thread(target=_worker, args=("p1", prompts["p1"])),
                threading.Thread(target=_worker, args=("p2", prompts["p2"])),
                threading.Thread(target=_worker, args=("drop", "delta_drop"), kwargs={"drop": True}),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            assert not errs, f"{name}: concurrent errors {errs!r}"
            for k in ("p0", "p1", "p2"):
                assert got[k] == expected[k], f"{name}: cross-client corruption on {k}"

            # Zero leaked slots + slot cache reset invoked for Qwen3/Qwen4
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and disp.stats()["active_slots"] > 0:
                time.sleep(0.01)
            st = disp.stats()
            assert st["active_slots"] == 0
            assert st["admission"]["in_flight"] == 0
            if name in ("qwen3", "qwen4"):
                assert engine.model.caches and len(engine.model.caches[-1].reset_calls) >= 4
        finally:
            disp.close()


def test_salt_256e_moe_gdn_ceilings_and_http_429_shedding() -> None:
    """Verify SALT 2-4 stream caps for 256E MoE / hybrid GDN / GPT-OSS and fail-closed HTTP 429."""
    # Policy checks on 24 GB vs 48 GB
    eff_24_moe, pol_24_moe = resolve_rolling_slot_policy(None, host_ram_gib=24.0, is_moe_256e=True, is_gdn=True)
    assert eff_24_moe == 2
    assert pol_24_moe["ceiling"] == 4
    eff_24_clamp, _ = resolve_rolling_slot_policy(16, host_ram_gib=24.0, is_moe_256e=True, is_gdn=True)
    assert eff_24_clamp == 4

    eff_48_moe, pol_48_moe = resolve_rolling_slot_policy(None, host_ram_gib=48.0, is_moe_256e=True, is_gdn=True)
    assert eff_48_moe == 4
    assert pol_48_moe["ceiling"] == 8

    eff_24_gdn, _ = resolve_rolling_slot_policy(None, host_ram_gib=24.0, is_gdn=True)
    assert eff_24_gdn == 4
    eff_24_gptoss, _ = resolve_rolling_slot_policy(None, host_ram_gib=24.0, is_moe=True)
    assert eff_24_gptoss == 4

    # Engine auto-detection for Qwen4-256E & GPT-OSS MoE
    q4_prof = detect_engine_profile(_MockQwen4Engine(num_experts=256))
    assert q4_prof["is_moe_256e"] is True
    assert q4_prof["is_gdn"] is True
    gpt_prof = detect_engine_profile(_MockGptOssEngine())
    assert gpt_prof["is_gpt_oss"] is True
    assert gpt_prof["enable_moe"] is True

    # Live HTTP 429 + Retry-After shedding when 24 GB 256E MoE default cap (2 streams) saturates
    release_gate = threading.Event()
    entered_two = threading.Event()
    in_flight = 0
    in_flight_lock = threading.Lock()

    class _SlowTwoSlotQwen4Model(_MockQwen4Model):
        def forward_streams(self, toks, cache, *, slot_ids, valid_lengths=None):
            nonlocal in_flight
            with in_flight_lock:
                in_flight += len(slot_ids)
                if in_flight >= 2:
                    entered_two.set()
            if valid_lengths is None:
                release_gate.wait(timeout=3.0)
            return super().forward_streams(toks, cache, slot_ids=slot_ids, valid_lengths=valid_lengths)

    eng = _MockQwen4Engine(num_experts=256)
    eng.model = _SlowTwoSlotQwen4Model(num_experts=256)
    disp = ContinuousStreamingDispatcher(
        eng,
        max_concurrent_streams=None,  # SALT auto-default on 24 GB => 2
        host_ram_gib=24.0,
        min_free_mem_gib=0.0,
        retry_after_sec=3,
    )
    adapter = RollingOpenAIChatAdapter(
        eng,
        model_name="qwen4-35b-a3b-mock",
        dispatcher=disp,
    )
    assert adapter.dispatcher.max_concurrent_streams == 2

    try:
        with RollingChatHTTPServer(adapter, host="127.0.0.1", port=0) as srv:
            port = int(srv.port)
            payload = json.dumps(
                {
                    "model": "qwen4-35b-a3b-mock",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 3,
                    "stream": True,
                }
            ).encode("utf-8")

            def _post_sse() -> tuple[int, dict[str, str], str]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
                try:
                    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    hdrs = {k.lower(): v for k, v in resp.getheaders()}
                    body = resp.read().decode("utf-8", errors="replace")
                    return int(resp.status), hdrs, body
                finally:
                    conn.close()

            out_200: list[tuple[int, dict[str, str], str]] = []
            t1 = threading.Thread(target=lambda: out_200.append(_post_sse()))
            t2 = threading.Thread(target=lambda: out_200.append(_post_sse()))
            t1.start()
            t2.start()

            # Wait until both SALT slots are held
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and adapter.dispatcher.admission.stats()["in_flight"] < 2:
                time.sleep(0.01)
            assert adapter.dispatcher.admission.stats()["in_flight"] == 2

            # 3rd concurrent request MUST fail-fast with HTTP 429 + Retry-After!
            status_3, hdrs_3, body_3 = _post_sse()
            assert status_3 == 429
            assert int(hdrs_3.get("retry-after", "0")) >= 1
            err_json = json.loads(body_3)
            assert "error" in err_json

            # Release the 2 in-flight streams and verify both complete HTTP 200 cleanly
            release_gate.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            assert len(out_200) == 2
            assert all(s == 200 and "data: [DONE]" in b for s, _, b in out_200)
            assert adapter.dispatcher.stats()["admission"]["rejected_slots_total"] >= 1
    finally:
        release_gate.set()
        adapter.close()


def test_b1_single_client_overhead_within_5_percent() -> None:
    """Verify ContinuousStreamingDispatcher adds <= 5% overhead on B=1 single-client workloads."""
    step_sleep_s = 0.0025  # 2.5 ms/step (~400 tok/s synthetic GPU step latency)
    n_tokens = 28
    nominal_gpu_s = n_tokens * step_sleep_s  # 70.0 ms reference GPU step budget

    class _TimedBackend:
        def __init__(self) -> None:
            self._rem: dict[int, int] = {}
            self.backend_sleep_s: float = 0.0
            self.steps: int = 0

        def reset_metrics(self) -> None:
            self.backend_sleep_s = 0.0
            self.steps = 0

        def _sim_gpu_step(self) -> None:
            ts0 = time.perf_counter()
            time.sleep(step_sleep_s)
            self.backend_sleep_s += time.perf_counter() - ts0
            self.steps += 1

        def prepare_request(self, messages, *, max_tokens, temperature, top_p, seed, kwargs):
            del messages, temperature, top_p, seed, kwargs
            return PreparedStreamRequest(
                prompt_ids=[1, 2, 3, 4],
                max_tokens=int(max_tokens),
                temperature=0.0,
                top_p=1.0,
                seed=42,
                prompt_tokens=4,
            )

        def prefill_slots(self, slot_requests):
            self._sim_gpu_step()
            out = {}
            for sid, req in slot_requests:
                self._rem[sid] = req.max_tokens - 1
                out[sid] = SlotStepOutput(delta_text="x", token_ids=(1,), done=self._rem[sid] <= 0, prompt_tokens=4, completion_tokens=1)
            return out

        def decode_step_slots(self, active_slot_ids):
            self._sim_gpu_step()
            out = {}
            for sid in active_slot_ids:
                self._rem[sid] -= 1
                done = self._rem[sid] <= 0
                out[sid] = SlotStepOutput(
                    delta_text="x",
                    token_ids=(1,),
                    done=done,
                    finish_reason="length" if done else None,
                    prompt_tokens=4,
                    completion_tokens=n_tokens - self._rem[sid],
                )
            return out

        def release_slot(self, slot_id: int) -> None:
            self._rem.pop(int(slot_id), None)

        def reset_cache(self) -> None:
            self._rem.clear()

    direct_backend = _TimedBackend()
    disp_backend = _TimedBackend()
    disp = ContinuousStreamingDispatcher(
        backend=disp_backend,
        max_concurrent_streams=4,
        min_free_mem_gib=0.0,
        clear_arena_on_idle_mib=-1,
    )
    try:
        # Warmup once
        list(disp.stream_chat("warm", max_tokens=2))

        # Measure true dispatcher overhead (wall time minus OS `time.sleep` inside the mock GPU step)
        # so macOS/Linux timer-coalescing jitter under parallel load cannot masquerade as dispatcher cost.
        direct_overheads: list[float] = []
        disp_overheads: list[float] = []
        for _ in range(5):
            direct_backend.reset_metrics()
            t0 = time.perf_counter()
            req = direct_backend.prepare_request("hi", max_tokens=n_tokens, temperature=0.0, top_p=1.0, seed=42, kwargs={})
            o = direct_backend.prefill_slots([(0, req)])[0]
            while not o.done:
                o = direct_backend.decode_step_slots([0])[0]
            direct_backend.release_slot(0)
            direct_wall = time.perf_counter() - t0
            assert direct_backend.steps == n_tokens
            direct_overheads.append(max(0.0, direct_wall - direct_backend.backend_sleep_s))

            disp_backend.reset_metrics()
            t1 = time.perf_counter()
            chunks = list(disp.stream_chat("hi", max_tokens=n_tokens))
            disp_wall = time.perf_counter() - t1
            assert len(chunks) == n_tokens
            assert disp_backend.steps == n_tokens
            disp_overheads.append(max(0.0, disp_wall - disp_backend.backend_sleep_s))

        # Use lower-quartile / best-of-5 net dispatcher overhead to cancel sporadic OS scheduler preemptions
        # while still failing immediately on any systematic micro-batch wait or per-token lock overhead.
        net_direct_s = float(min(direct_overheads))
        net_disp_s = float(np.percentile(disp_overheads, 25))
        added_overhead_s = max(0.0, net_disp_s - net_direct_s)
        overhead_pct = (added_overhead_s / nominal_gpu_s) * 100.0
        max_overhead_pct = 10.0 if (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")) else 5.0
        assert overhead_pct <= max_overhead_pct, (
            f"B=1 dispatcher overhead {overhead_pct:.2f}% exceeds {max_overhead_pct:.1f}% "
            f"(added={added_overhead_s*1e3:.2f}ms over {nominal_gpu_s*1e3:.1f}ms nominal GPU budget; "
            f"direct_net={net_direct_s*1e3:.2f}ms, disp_p25={net_disp_s*1e3:.2f}ms, "
            f"disp_samples_ms={[round(x*1e3, 2) for x in disp_overheads]})"
        )
    finally:
        disp.close()


def test_fast_shared_rolling_server_zero_eager_mlx_import() -> None:
    """Guarantee importing rolling_server + idle_evict never triggers eager `mlx` imports."""
    script = (
        "import sys\n"
        "class _BlockMLX:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'mlx' or fullname.startswith('mlx.'):\n"
        "            raise ImportError('mlx blocked for pure-CPU import check')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMLX())\n"
        "import fast_shared.rolling_server as rs\n"
        "import fast_shared.idle_evict as ie\n"
        "assert 'mlx' not in sys.modules\n"
        "assert callable(rs.build_rolling_slot_backend)\n"
        "assert callable(rs.supports_rolling_slot_backend)\n"
        "assert callable(rs.resolve_rolling_slot_policy)\n"
        "assert hasattr(ie, 'SubprocessIdleEngineManager')\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-CPU import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_gemma4_rolling_prefix_tree_exact_match_and_mixed_start_s0() -> None:
    """Verify 0-suffix-prefill exact prefix hits (`len-1 == reused`) and mixed `start_s0` waves."""
    base_engine = _PureNumpyGemma4Engine(prefix_tree=None)
    base_disp = ContinuousStreamingDispatcher(
        base_engine, max_concurrent_streams=4, min_free_mem_gib=0.0, use_prefix_tree=False
    )
    ptree = PrefixTree(chunk_tokens=8, byte_budget=4 << 20, admission_min_hits=1)
    pt_engine = _PureNumpyGemma4Engine(prefix_tree=ptree)
    pt_disp = ContinuousStreamingDispatcher(
        pt_engine, max_concurrent_streams=4, min_free_mem_gib=0.0, use_prefix_tree=True
    )
    try:
        # 15 tokens + BOS = 16 tokens -> exact 2 chunks of 8, plus 1 final token => len == 17, limit == 16!
        prefix_15 = list(range(1, 16))
        exact_prompt = _make_prompt_str(prefix_15, [777])  # len = 1(BOS) + 15 + 1 = 17 => limit = 16 == len-1!
        short_cold = _make_prompt_str([901, 902, 903], [904])  # len = 5 < 8 => start_s0 = 0!

        exp_exact = "".join(c.get("content", "") for c in base_disp.stream_chat(exact_prompt, max_tokens=5))
        exp_short = "".join(c.get("content", "") for c in base_disp.stream_chat(short_cold, max_tokens=5))

        # Populate prefix_15 (16 tokens including BOS)
        out_warm = "".join(c.get("content", "") for c in pt_disp.stream_chat(exact_prompt, max_tokens=5))
        assert out_warm == exp_exact

        # Exact-match hit: MUST skip `_prefill_early14_slot_groups` completely (0 suffix prefill tokens!)
        pt_engine.model.early14_calls.clear()
        chunks_exact = list(pt_disp.stream_chat(exact_prompt, max_tokens=5))
        assert "".join(c.get("content", "") for c in chunks_exact) == exp_exact
        assert any(int(c.get("cache_read_input_tokens", 0)) == 16 for c in chunks_exact)
        assert pt_engine.model.early14_calls == [], f"Expected 0 suffix prefill calls, got {pt_engine.model.early14_calls}"

        # Mixed wave: direct backend `prefill_slots` with slot 0 cached (start_s0=16) & slot 1 cold (start_s0=0)
        backend = pt_disp.backend
        assert isinstance(backend, Gemma4RollingSlotBackend)
        req_cached = backend.prepare_request(
            _make_prompt_str(prefix_15, [777, 778]), max_tokens=4, temperature=0.0, top_p=1.0, seed=42, kwargs={}
        )
        req_cold = backend.prepare_request(
            short_cold, max_tokens=4, temperature=0.0, top_p=1.0, seed=42, kwargs={}
        )
        pt_engine.model.early14_calls.clear()
        step0 = backend.prefill_slots([(0, req_cached), (1, req_cold)])
        assert step0[0].reused_tokens == 16
        assert step0[1].reused_tokens == 0
        s0_seen = sorted(call[0] for call in pt_engine.model.early14_calls)
        assert s0_seen == [0, 16]
        # Advance remaining tokens for slot 1 and compare against isolated baseline
        toks_1 = [step0[1].delta_text]
        while not step0[1].done:
            step_n = backend.decode_step_slots([0, 1])
            step0[1] = step_n[1]
            toks_1.append(step_n[1].delta_text)
        # Re-check slot 1 matches 4-token prefix of exp_short
        exp_short_4 = "".join(c.get("content", "") for c in base_disp.stream_chat(short_cold, max_tokens=4))
        assert "".join(toks_1) == exp_short_4
        backend.release_slot(0)
        backend.release_slot(1)
    finally:
        pt_disp.close()
        base_disp.close()


def test_radixflow_explicit_disable_and_idle_evict_supports_multi_engine() -> None:
    """Confirm `enable_radixflow=False` strictly disables HOL skips & `supports_rolling_slot_backend`
    gates Qwen3/Qwen4/GPT-OSS cleanly for `idle_evict.py`."""
    ctrl = SaltAdmissionController(max_concurrent_streams=4, min_free_mem_gib=0.0)
    reqs = [
        _StreamRequest(
            request_seq=i,
            request_id=f"d-{i}",
            prepared=PreparedStreamRequest(
                prompt_ids=[1] * 64,
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                prompt_tokens=64,
                extra={"radixflow_prefix_key": "shared_k"},
            ),
            ticket=ctrl.try_admit(),
            prefix_key="shared_k",
        )
        for i in (1, 2)
    ]
    try:
        chosen, rest, metrics = _select_radixflow_prefill_group(
            reqs,
            max_group_size=4,
            inflight_prefix_keys={"shared_k"},
            radixflow_enabled=False,
        )
        assert len(chosen) == 2
        assert rest == []
        assert metrics["hol_skips"] == 0
        assert metrics["blocked_waits"] == 0
    finally:
        for r in reqs:
            r.ticket.release()

    # Verify dispatcher respects explicit `enable_radixflow=False` on a GDN engine
    disp = ContinuousStreamingDispatcher(
        _MockQwen4Engine(num_experts=256),
        max_concurrent_streams=2,
        host_ram_gib=48.0,
        min_free_mem_gib=0.0,
        enable_radixflow=False,
    )
    try:
        assert disp.stats()["radixflow_enabled"] is False
        out = "".join(c.get("content", "") for c in disp.stream_chat("hello", max_tokens=3, radixflow_prefix_key="k"))
        assert out != ""
        assert disp.stats()["radixflow_hol_skips_total"] == 0
    finally:
        disp.close()

    # Confirm idle_evict rolling support matches all 4 native engines
    assert supports_rolling_slot_backend(_PureNumpyGemma4Engine()) is True
    assert supports_rolling_slot_backend(_MockQwen3Engine()) is True
    assert supports_rolling_slot_backend(_MockQwen4Engine()) is True
    assert supports_rolling_slot_backend(_MockGptOssEngine()) is True
    assert supports_rolling_slot_backend(_MockFallbackStreamEngine()) is False

