"""Pure-CPU unit tests for `fs-5d0p`:
- `B=1` `chunk_tokens`-aligned `lcp` eliminating redundant 1-token prefill passes
- Exact `PrefixTree` chunk insertion/reuse preservation (cold, warm, disk-backed, boundaries, `B>1`)
- Steady-state `B=1` synchronous `gc.collect()` / `mx.clear_cache()` gating with memory-pressure fallback
- `FastGemma4Engine.close()` calling `prefix_tree.flush_to_disk()` before `clear()`
"""

from __future__ import annotations

import gc
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

import fast_gemma4.engine as g4_engine_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree


class _RecordingPrefillModel:
    """Minimal pure-CPU mock of `FastGemma4Model` recording prefix & slot prefill invocations."""

    first_kv_shared = 2
    window_size = 512
    enable_moe = False
    kv_i8 = False
    kv_i8_mode = "explicit"
    hidden_size = 16
    num_layers = 4

    def __init__(self) -> None:
        self.prefill_prefix_calls: list[int] = []
        self.extend_prefix_calls: list[tuple[int, int, bool]] = []
        self.slot_prefill_lens: list[list[int]] = []
        self.slot_cache_caps: list[tuple[int, int, bool]] = []

    def prefill_prefix(self, sys_ids: Any) -> dict[str, Any]:
        ids = list(sys_ids)
        self.prefill_prefix_calls.append(len(ids))
        l_sys = len(ids)
        shape_n = max(l_sys, 16) if l_sys == 0 else l_sys
        k_sys = [mx.zeros((shape_n, 1, 4), dtype=mx.float32) for _ in range(self.first_kv_shared)]
        v_sys = [mx.zeros((shape_n, 1, 4), dtype=mx.float32) for _ in range(self.first_kv_shared)]
        return {"l_sys": l_sys, "k_sys": k_sys, "v_sys": v_sys}

    def extend_prefix_kv(
        self,
        sys_ids: Any,
        parent_pkv: dict[str, Any] | None = None,
        *,
        chunk_sz: int | None = None,
        on_chunk: Any = None,
    ) -> dict[str, Any]:
        ids = list(sys_ids)
        l_sys = len(ids)
        start_pos = 0 if parent_pkv is None else int(parent_pkv.get("l_sys", 0))
        self.extend_prefix_calls.append((start_pos, l_sys, on_chunk is not None))
        k_sys = [mx.ones((l_sys, 1, 4), dtype=mx.float32) for _ in range(self.first_kv_shared)]
        v_sys = [mx.ones((l_sys, 1, 4), dtype=mx.float32) for _ in range(self.first_kv_shared)]
        eff_ct = max(1, int(chunk_sz)) if chunk_sz else 128
        if on_chunk is not None:
            for s0 in range(start_pos, l_sys, eff_ct):
                s1 = min(l_sys, s0 + eff_ct)
                on_chunk(s0, s1, k_sys, v_sys)
        return {"l_sys": l_sys, "k_sys": k_sys, "v_sys": v_sys}

    def make_slot_cache(
        self,
        pkv: dict[str, Any],
        *,
        batch_size: int = 1,
        doc_cap_full: int = 128,
        swa_ring_cap: int = 512,
        kv_i8: bool = False,
        drain_slack: int = 0,
        kv_sketch_k: Any = None,
        kv_sketch_min_seq_len: Any = None,
    ) -> dict[str, Any]:
        self.slot_cache_caps.append((int(pkv["l_sys"]), int(doc_cap_full), bool(kv_i8)))
        return {
            "batch_size": int(batch_size),
            "l_sys": int(pkv["l_sys"]),
            "k_sys": pkv["k_sys"],
            "v_sys": pkv["v_sys"],
            "layers": [],
            "swa_cap": int(swa_ring_cap),
            "full_cap": int(doc_cap_full),
            "kv_i8": bool(kv_i8),
        }

    def prefill_slots_lazy_lg(
        self,
        suf_ids_list: list[list[int]],
        slot_indices: list[int],
        cache: dict[str, Any],
        *,
        group_size: int = 8,
        return_logits: bool = False,
        async_eval: bool = False,
    ) -> tuple[mx.array, mx.array, list[int]]:
        self.slot_prefill_lens.append([len(s) for s in suf_ids_list])
        l_sys = int(cache["l_sys"])
        K = len(suf_ids_list)
        next_offs = [l_sys + len(s) for s in suf_ids_list]
        return mx.zeros((K, 1, 16), dtype=mx.float32), mx.zeros((K,), dtype=mx.int32), next_offs

    def forward_verify_mtp_slot(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("mock decode monkeypatched")

    def forward_decode_step_slot(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("mock decode monkeypatched")


def _make_stub_engine(
    *,
    prompt_map: dict[str, list[int]],
    chunk_tokens: int = 128,
    enable_prefix_tree: bool = True,
    disk_store: PrefixDiskStore | None = None,
    is_low_ram: bool = False,
) -> tuple[FastGemma4Engine, _RecordingPrefillModel]:
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    model = _RecordingPrefillModel()
    eng.model = model
    eng.tokenizer = SimpleNamespace(
        bos_token_id=2,
        stop_token_ids=frozenset({1}),
        decode=lambda ids, skip_special_tokens=True: ",".join(str(int(t)) for t in ids),
    )
    eng._gpu_lock = threading.Lock()
    eng.default_mode = "gpu"
    eng.ane_available = False
    eng.default_max_b_slots = 64
    eng.mtp_drafter = None
    eng._mtp_drafter_auto = False
    eng._mtp_drafter_auto_attempted = True
    eng._kv_i8_requested = False
    eng._is_low_ram = is_low_ram
    eng._host_hw = None
    eng.silicon_policy = None
    eng.playbook_gate = None
    eng.default_playbook_id = None
    eng.proud_runtime = None
    eng.prefix_disk_store = disk_store
    eng.prefix_tree = (
        PrefixTree(
            chunk_tokens=chunk_tokens,
            byte_budget=64 * 1024 * 1024,
            admission_min_hits=1,
            disk_store=disk_store,
        )
        if enable_prefix_tree
        else None
    )
    eng._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
    eng._grammar_cache = {}
    eng._ane_workers = {}
    eng._ane_rings = {}
    eng._prefix_ane_tree_keys = {}
    eng._session_drafter_max_bytes = 256 * 1024
    eng._max_drafter_sessions = 4
    eng._session_drafters = {}  # type: ignore[assignment]
    eng._ephemeral_suffix_drafter = None

    def _encode_prompts(prompts: Any, **_kw: Any) -> list[list[int]]:
        return [list(prompt_map[str(p)]) for p in prompts]

    eng.encode_prompts = _encode_prompts  # type: ignore[method-assign]
    return eng, model


def _patch_b1_and_rolling_decoders(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_suffix_b1(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "gen_toks": [[42]],
            "decode_sec": 0.001,
            "tot_out_tok": 1,
            "ff_tokens": 0,
            "speculative_backend": "session_suffix_linear",
            "k0_steps": 1,
            "spec_verify_calls": 0,
            "suffix_memory_bytes": 64,
        }

    def _fake_rolling(_model: Any, _stop: Any, _gram: Any, pkv: dict[str, Any], suf_all: list[list[int]], **_kw: Any) -> dict[str, Any]:
        _model.slot_prefill_lens.append([len(s) for s in suf_all])
        return {
            "gen_toks": [[42] for _ in suf_all],
            "prefill_sec": 0.002,
            "decode_sec": 0.001,
            "tot_out_tok": len(suf_all),
            "ff_tokens": 0,
            "llm_steps": 1,
            "ff_early14_steps": 0,
            "mask_fallbacks": 0,
            "used_ane_ring": False,
        }

    monkeypatch.setattr(g4_engine_mod, "run_decode_session_suffix_b1", _fake_suffix_b1)
    monkeypatch.setattr(g4_engine_mod, "run_decode_rolling", _fake_rolling)


def test_b1_aligned_lcp_eliminates_warm_double_prefill_and_preserves_prefix_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn 0 (cold 1462 tok) caches 11 chunks (1408); Turn 1 (warm 1458 tok) hits 1408 with
    0 `extend_prefix_kv` calls and a single 50-tok `prefill_slots_lazy_lg` pass!
    """
    _patch_b1_and_rolling_decoders(monkeypatch)
    shared = list(range(100, 100 + 1408))
    turn0 = shared + list(range(5000, 5054))  # 1462 tokens (1408 + 54)
    turn1 = shared + list(range(6000, 6050))  # 1458 tokens (1408 + 50)
    eng, model = _make_stub_engine(prompt_map={"t0": turn0, "t1": turn1}, chunk_tokens=128)

    # Turn 0 (cold): lcp=1408 (aligned!), extends 0..1408 publishing all 11 chunks, slot prefill runs 54 tail tokens
    r0 = eng.generate_batch(["t0"], max_tokens=1, temperature=0.0)
    assert r0.stats["lcp"] == 1408
    assert r0.stats["prefix_cache_hit"] is False
    assert r0.stats["prefix_reused_tokens"] == 0
    assert eng.prefix_tree is not None and eng.prefix_tree.node_count == 11
    assert model.extend_prefix_calls == [(0, 1408, True)]
    assert model.slot_prefill_lens == [[54]]

    # Turn 1 (warm): lcp=1408 -> EXACT PrefixTree hit -> ZERO extend_prefix_kv call, single 50-tok slot prefill!
    r1 = eng.generate_batch(["t1"], max_tokens=1, temperature=0.0)
    assert r1.stats["lcp"] == 1408
    assert r1.stats["prefix_cache_hit"] is True
    assert r1.stats["prefix_reused_tokens"] == 1408
    assert "prefix_kv_sec" in r1.stats
    assert r1.stats["prefill_sec"] >= 0.0
    assert len(model.extend_prefix_calls) == 1  # Still only Turn 0's cold call — ZERO warm extend_prefix_kv!
    assert model.slot_prefill_lens == [[54], [50]]

    # Contrast with legacy `_align_b1_lcp=False`: proves legacy incurred redundant extend_prefix_kv + 1-tok slot prefill
    eng_old, model_old = _make_stub_engine(prompt_map={"t0": turn0, "t1": turn1}, chunk_tokens=128)
    eng_old._align_b1_lcp = False
    r0_old = eng_old.generate_batch(["t0"], max_tokens=1, temperature=0.0)
    r1_old = eng_old.generate_batch(["t1"], max_tokens=1, temperature=0.0)
    assert r0_old.stats["lcp"] == 1461
    assert r1_old.stats["lcp"] == 1457
    assert eng_old.prefix_tree is not None and eng_old.prefix_tree.node_count == 11  # Exact same cached chunk count!
    assert r1_old.stats["prefix_reused_tokens"] == r1.stats["prefix_reused_tokens"] == 1408
    assert model_old.extend_prefix_calls == [(0, 1461, True), (1408, 1457, False)]  # Redundant uncacheable Pass #1!
    assert model_old.slot_prefill_lens == [[1], [1]]  # Redundant 1-token Pass #2!


def test_b1_lcp_boundary_lengths_upfront_ff_prefix_disabled_and_b_gt_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_b1_and_rolling_decoders(monkeypatch)
    prompts = {
        "len1": [10],
        "len50": list(range(10, 60)),
        "len128": list(range(10, 138)),
        "len129": list(range(10, 139)),
        "len256": list(range(10, 266)),
        "b2_a": list(range(1000, 1190)) + list(range(2000, 2020)),
        "b2_b": list(range(1000, 1190)) + list(range(3000, 3030)),
    }
    eng, model = _make_stub_engine(prompt_map=prompts, chunk_tokens=128)

    # 1. len=1, 50, 128 (< or == ct) -> lcp=0, 0 extend_prefix_kv calls, single pass with full prompt
    for key, exp_suf in (("len1", 1), ("len50", 50), ("len128", 128)):
        res = eng.generate_batch([key], max_tokens=1, temperature=0.0)
        assert res.stats["lcp"] == 0
        assert model.slot_prefill_lens[-1] == [exp_suf]
    assert model.extend_prefix_calls == []

    # 2. len=129 (ct + 1) -> lcp=128, suf=1 (leaves >=1 token for LastTok!), caches chunk 1
    res129 = eng.generate_batch(["len129"], max_tokens=1, temperature=0.0)
    assert res129.stats["lcp"] == 128
    assert model.slot_prefill_lens[-1] == [1]
    assert model.extend_prefix_calls == [(0, 128, True)]

    # 3. len=256 (2 * ct, empty upfront) -> lcp=128 (reuses chunk 1!), suf=128, 0 redundant extend calls
    res256 = eng.generate_batch(["len256"], max_tokens=1, temperature=0.0)
    assert res256.stats["lcp"] == 128
    assert res256.stats["prefix_cache_hit"] is True
    assert res256.stats["prefix_reused_tokens"] == 128
    assert model.slot_prefill_lens[-1] == [128]
    assert len(model.extend_prefix_calls) == 1

    # 4. len=256 with non-empty upfront_ff -> lcp=256 (both chunks cached!), suf=[upfront_ff] (len=1)
    fake_gram = SimpleNamespace(
        upfront_ff=[999],
        validate_token_sequence=lambda _ids: True,
    )
    eng.get_grammar = lambda *_a, **_kw: fake_gram  # type: ignore[method-assign]
    res256_g = eng.generate_batch(["len256"], json_schema={"type": "object"}, max_tokens=1, temperature=0.0)
    assert res256_g.stats["lcp"] == 256
    assert model.slot_prefill_lens[-1] == [1]
    assert model.extend_prefix_calls[-1] == (128, 256, True)
    assert eng.prefix_tree is not None and eng.prefix_tree.node_count == 2

    # 5. B > 1 MUST preserve full unaligned shared lcp=190 (zero B>1 regression!)
    res_b2 = eng.generate_batch(["b2_a", "b2_b"], max_tokens=1, temperature=0.0, speculative=False)
    assert res_b2.stats["lcp"] == 190
    assert model.slot_prefill_lens[-1] == [20, 30]

    # 6. B=1 with prefix_tree disabled (prefix_cache=False) -> lcp=0, single full pass!
    eng_nocache, model_nocache = _make_stub_engine(
        prompt_map={"len256": prompts["len256"]},
        enable_prefix_tree=False,
    )
    res_nc = eng_nocache.generate_batch(["len256"], max_tokens=1, temperature=0.0)
    assert res_nc.stats["lcp"] == 0
    assert model_nocache.prefill_prefix_calls == [0]
    assert model_nocache.extend_prefix_calls == []
    assert model_nocache.slot_prefill_lens == [[256]]


def test_b1_aligned_lcp_with_prefix_disk_store_reload_and_close_flush(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `PrefixDiskStore` reload + aligned tail works on `B=1` AND `engine.close()` flushes
    RAM chains to `PrefixDiskStore` BEFORE clearing RAM!
    """
    _patch_b1_and_rolling_decoders(monkeypatch)
    disk = PrefixDiskStore(
        tmp_path / "gemma4_disk",
        disk_byte_budget=32 * 1024 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=True,
    )
    base_1024 = list(range(10, 10 + 1024))
    extra_256 = list(range(2000, 2000 + 256))
    p_cold = base_1024 + list(range(9000, 9050))  # 1074 -> lcp=1024, suf=50
    p_ext = base_1024 + extra_256 + list(range(9100, 9150))  # 1330 -> lcp=1280, suf=50

    # Engine 1 populates 1024-tok chain in RAM, then close() flushes to disk before clearing!
    eng1, model1 = _make_stub_engine(
        prompt_map={"cold": p_cold},
        chunk_tokens=256,
        disk_store=disk,
    )
    r1 = eng1.generate_batch(["cold"], max_tokens=1, temperature=0.0)
    assert r1.stats["lcp"] == 1024
    assert model1.slot_prefill_lens == [[50]]
    assert eng1.prefix_tree is not None and eng1.prefix_tree.node_count == 4
    assert disk.entry_count == 0  # Still in RAM only before close()

    call_order: list[str] = []
    orig_flush = eng1.prefix_tree.flush_to_disk
    orig_clear = eng1.prefix_tree.clear

    def _rec_flush() -> int:
        call_order.append("flush_to_disk")
        return orig_flush()

    def _rec_clear() -> int:
        call_order.append("clear")
        return orig_clear()

    eng1.prefix_tree.flush_to_disk = _rec_flush  # type: ignore[method-assign]
    eng1.prefix_tree.clear = _rec_clear  # type: ignore[method-assign]
    eng1.close()
    assert call_order == ["flush_to_disk", "clear"]
    assert disk.entry_count >= 1  # Persisted to L2 SSD before RAM clear!

    # Engine 2 starts with empty RAM + same disk store -> reloads 1024 from SSD!
    eng2, model2 = _make_stub_engine(
        prompt_map={"cold": p_cold, "ext": p_ext},
        chunk_tokens=256,
        disk_store=disk,
    )
    r2_hit = eng2.generate_batch(["cold"], max_tokens=1, temperature=0.0)
    assert r2_hit.stats["lcp"] == 1024
    assert r2_hit.stats["prefix_cache_hit"] is True
    assert r2_hit.stats["prefix_reused_tokens"] == 1024
    assert model2.extend_prefix_calls == []  # 100% SSD reload, ZERO extend_prefix_kv!
    assert model2.slot_prefill_lens == [[50]]

    # Extended prompt (1024 SSD + 256 new full chunk + 50 tail): extends ONLY 1024..1280, tail=50 once!
    r2_ext = eng2.generate_batch(["ext"], max_tokens=1, temperature=0.0)
    assert r2_ext.stats["lcp"] == 1280
    assert r2_ext.stats["prefix_cache_hit"] is True
    assert r2_ext.stats["prefix_reused_tokens"] == 1024
    assert model2.extend_prefix_calls == [(1024, 1280, True)]
    assert model2.slot_prefill_lens[-1] == [50]

    # close() stays fail-safe if flush_to_disk raises
    def _boom() -> int:
        raise OSError("disk read-only")

    eng2.prefix_tree.flush_to_disk = _boom  # type: ignore[method-assign]
    eng2.close()  # Must not raise!


def test_b1_wave_gc_and_clear_cache_gating_respects_memory_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify steady-state `B=1` decouples fast `mx.clear_cache()` from stop-the-world `gc.collect()`:
    - Low pressure (`<= 384 MiB` normal / `<= 192 MiB` low-RAM): 0 GC, 0 `clear_cache`
    - Moderate Metal cache (`> 384 MiB` normal / `> 192 MiB` low-RAM, below GC watermark): `mx.clear_cache()` ONLY, 0 GC
    - High GC watermark (`> min(10% host RAM, 2 GiB)` / `1 GiB` low-RAM), UMA pressure (`> 72%` host RAM),
      periodic cadence, long prompts (`>=4096`), `B>1`, or legacy `_gate_b1_wave_gc=False`: triggers `gc.collect()` + `mx.clear_cache()`.
    """
    _patch_b1_and_rolling_decoders(monkeypatch)
    gc_calls = 0
    clear_calls = 0
    fake_cache_bytes = [32 << 20]  # 32 MiB (low pressure)
    fake_active_bytes = [512 << 20]

    def _fake_gc() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return 0

    def _fake_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    monkeypatch.setattr(gc, "collect", _fake_gc)
    monkeypatch.setattr(mx, "clear_cache", _fake_clear)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: fake_cache_bytes[0])
    monkeypatch.setattr(mx, "get_active_memory", lambda: fake_active_bytes[0])

    prompts = {
        "short": list(range(10, 10 + 300)),
        "long": list(range(10, 10 + 4200)),
    }
    eng, _ = _make_stub_engine(prompt_map=prompts, chunk_tokens=128, is_low_ram=False)
    eng._host_ram_gib = 48.0

    # 1. Steady-state B=1 low pressure (speculative path AND rolling path): 0 GC, 0 clear_cache!
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    eng.generate_batch(["short"], max_tokens=16, temperature=0.7)  # rolling B=1
    assert gc_calls == 0
    assert clear_calls == 0

    # 2. Steady-state MLX cache at 256-300 MiB (<= 384 MiB) -> MLX self-bounds, 0 GC, 0 full-pool clear!
    fake_cache_bytes[0] = 300 << 20
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 0
    assert clear_calls == 0

    # 3. Elevated MLX cache (> 384 MiB, <= 2 GiB GC watermark) -> fast mx.clear_cache() ONLY, ZERO gc.collect()!
    fake_cache_bytes[0] = 420 << 20
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 0
    assert clear_calls == 1

    # 4. Low-RAM host Metal watermark (192 MiB): 220 MiB triggers mx.clear_cache() ONLY, ZERO gc.collect()!
    eng._is_low_ram = True
    eng._host_ram_gib = 16.0
    fake_cache_bytes[0] = 220 << 20
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 0
    assert clear_calls == 2

    # 5. Severe GC cache pressure (> min(10% host RAM, 1 GiB) on low-RAM = 1 GiB) -> triggers BOTH!
    fake_cache_bytes[0] = (1 << 30) + (64 << 20)
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 1
    assert clear_calls == 3

    # 5b. UMA pressure (> 72% of 16 GiB = 11.52 GiB) triggers BOTH GC & clear even when cache is tiny (32 MiB)!
    fake_cache_bytes[0] = 32 << 20
    fake_active_bytes[0] = 12 << 30
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 2
    assert clear_calls == 4
    fake_active_bytes[0] = 512 << 20

    # 6. Long prompt (>= 4096 tokens) on B=1 low cache pressure -> triggers BOTH!
    eng._is_low_ram = False
    eng._host_ram_gib = 48.0
    fake_cache_bytes[0] = 32 << 20
    eng.generate_batch(["long"], max_tokens=16, temperature=0.0)
    assert gc_calls == 3
    assert clear_calls == 5

    # 7. B > 1 -> always triggers GC!
    eng.generate_batch(["short", "short"], max_tokens=16, temperature=0.0, speculative=False)
    assert gc_calls == 4

    # 8. Periodic B=1 GC cadence reclaims cycles every `_b1_gc_period` steady-state waves
    eng._b1_gc_period = 3
    eng._b1_gc_skip_count = 0
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 4
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 5

    # 8b. P2-5: When `clear_mlx_on_small_batch=False`, `cache_bytes` is refreshed AFTER `gc.collect()`!
    # Simulate GC freeing cyclic MLX refs so cache jumps 32 MiB -> 420 MiB (> 384 MiB metal_watermark).
    fake_cache_bytes[0] = 32 << 20
    before_clear_gc_refresh = clear_calls
    orig_fake_gc = _fake_gc

    def _gc_bumps_cache() -> int:
        fake_cache_bytes[0] = 420 << 20
        return orig_fake_gc()

    monkeypatch.setattr(gc, "collect", _gc_bumps_cache)
    eng._b1_gc_period = 1
    eng._b1_gc_skip_count = 0
    eng._maybe_reclaim_wave_memory(
        batch_w=1, n_docs=1, cap_full=256, prompt_tokens=128, clear_mlx_on_small_batch=False
    )
    assert gc_calls == 6
    assert clear_calls == before_clear_gc_refresh + 1
    monkeypatch.setattr(gc, "collect", _fake_gc)
    fake_cache_bytes[0] = 32 << 20
    eng._b1_gc_period = 64

    # 8c. P2-5: `get_prefix_kv` fallback (`prefix_tree=None`) clears `_b1_slot_cache_buf` when `l_sys >= 512`
    eng_fb, _ = _make_stub_engine(prompt_map=prompts, chunk_tokens=128, is_low_ram=False)
    eng_fb.prefix_tree = None
    sentinel_buf: dict[str, Any] = {"batch_size": 1}
    eng_fb._b1_slot_cache_buf = sentinel_buf
    eng_fb.get_prefix_kv(list(range(1, 200)))
    assert eng_fb._b1_slot_cache_buf is sentinel_buf
    eng_fb.get_prefix_kv(list(range(1, 600)))
    assert eng_fb._b1_slot_cache_buf is None

    # 9. Legacy toggle `_gate_b1_wave_gc=False` restores per-turn B=1 GC + clear_cache for ABBA
    eng._gate_b1_wave_gc = False
    before_clear = clear_calls
    eng.generate_batch(["short"], max_tokens=16, temperature=0.0)
    assert gc_calls == 7
    assert clear_calls == before_clear + 1
