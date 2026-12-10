"""CPU unit tests for `fs-w7x0`: opt-in `PrefixDiskStore` L2 SSD persistence in `FastGemma4Engine`.

Verifies on real MLX mini Gemma-4 weights (`W=512`, `chunk_tokens=256`, `k_eq_v=False/True`):
- 0.0 ULP KV + greedy decode logit/token parity across full SSD spill & RAM clear reload (exact & partial LCP)
- Persistence-aware write-wear guard (unpinned Turn-1 `0 B` SSD write under both tight RAM & `"auto"`)
- Explicit `pin_prefix_session()` & `prefix_disk_pin_sessions=True` 1st-turn spill (including under `"auto"`)
- Unpinned 2nd-sighting spill on RAM eviction -> Turn-3 SSD reload
- Restart persistence across fresh engine instances sharing `prefix_disk_dir`
- Clean ANE worker/ring eviction coordination on disk spill (`0` spurious SSD reads/hits)
- Over-RAM-budget single prefix chain linked-segment spill & `0.0 ULP` reload
- Fail-closed CRC32 corruption recovery & `clear_prefix_cache(clear_disk=True)`
- Zero-overhead `prefix_disk_dir=None` fast path & `prefix_tree_stats()["prefix_disk"]` telemetry
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

import fast_gemma4.engine as eng_mod
import fast_gemma4.model as model_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_shared.prefix_disk import FILE_EXT, PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree

from test_prefix_tree_cpu import (
    _make_real_mini_model,
    _max_pkv_abs_diff,
    _ref_geglu_split,
    _ref_kv_only_norm_rope_ragged,
    _ref_q_norm_rope_ragged,
    _ref_qkv_packed_norm_rope,
    _ref_qkv_packed_norm_rope_ragged,
    _ref_sdpa_prefix_ragged,
)


@pytest.fixture
def cpu_gemma4_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind pure-MLX CPU equivalents of Metal-only norm/RoPE/GeGLU/SDPA helpers for CPU-only CI."""
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope", _ref_qkv_packed_norm_rope)
    monkeypatch.setattr(model_mod, "fused_kv_only_norm_rope_ragged", _ref_kv_only_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_qkv_packed_norm_rope_ragged", _ref_qkv_packed_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_q_norm_rope_ragged", _ref_q_norm_rope_ragged)
    monkeypatch.setattr(model_mod, "fused_geglu_split", _ref_geglu_split)
    monkeypatch.setattr(model_mod, "mqa8_sdpa_prefix_ragged", _ref_sdpa_prefix_ragged)


def _make_engine_with_disk(
    model: Any,
    *,
    chunk_tokens: int = 256,
    byte_budget: int = 16 << 20,
    admission_min_hits: int = 1,
    disk_dir: Path | None = None,
    disk_budget_bytes: int = 64 << 20,
    min_disk_tokens: int = 1024,
    disk_admission_min_hits: int = 2,
    pin_session: bool = False,
) -> FastGemma4Engine:
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = model
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.ane_available = False
    eng.max_prefix_cache = 4
    eng._gpu_lock = threading.Lock()
    eng.prefix_disk_store = (
        PrefixDiskStore(
            disk_dir,
            disk_byte_budget=disk_budget_bytes,
            min_disk_tokens=min_disk_tokens,
            admission_min_hits=disk_admission_min_hits,
            pin_session=pin_session,
        )
        if (disk_dir is not None and byte_budget > 0)
        else None
    )
    eng.prefix_tree = (
        PrefixTree(
            chunk_tokens=chunk_tokens,
            byte_budget=byte_budget,
            admission_min_hits=admission_min_hits,
            disk_store=eng.prefix_disk_store,
        )
        if byte_budget > 0
        else None
    )
    eng._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
    eng._ane_workers = OrderedDict()
    eng._ane_rings = OrderedDict()
    eng._prefix_ane_tree_keys = {}
    eng._prefix_eviction_callbacks = []
    return eng


@pytest.mark.parametrize("k_eq_v_global", [False, True])
def test_prefix_disk_zero_ulp_kv_and_greedy_decode_parity_cpu(
    cpu_gemma4_kernels: None,
    tmp_path: Path,
    k_eq_v_global: bool,
) -> None:
    """SSD reload matches cold prefill bit-for-bit (`0.0 ULP` KV & logits, exact tokens across SWA `W=512`)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(
            seed=20261209 + int(k_eq_v_global),
            window_size=512,
            k_eq_v_global=k_eq_v_global,
            vocab_size=128,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=16,
        )
        rng = np.random.default_rng(100 + int(k_eq_v_global))
        prefix_1024 = rng.integers(1, 120, size=1024).tolist()
        extra_256 = rng.integers(1, 120, size=256).tolist()
        suffix = rng.integers(1, 120, size=540).tolist()

        eng = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=16 << 20,
            admission_min_hits=1,
            disk_dir=tmp_path / f"parity_{int(k_eq_v_global)}",
            min_disk_tokens=1024,
            pin_session=True,
        )
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None

        pkv_cold = m.prefill_prefix(prefix_1024, chunk_sz=256)
        pkv_t1 = eng.get_prefix_kv(prefix_1024)
        assert _max_pkv_abs_diff(pkv_t1, pkv_cold) == 0.0
        assert eng.prefix_tree.flush_to_disk() == 1
        assert eng.prefix_disk_store.written_bytes > 0

        # Clear RAM PrefixTree (preserving SSD) to force 100% cold reload from SSD.
        eng.clear_prefix_cache()
        assert eng.prefix_tree.node_count == 0
        assert eng.prefix_tree.bytes_held == 0
        assert eng.prefix_disk_store.entry_count == 1

        pkv_ssd = eng.get_prefix_kv(prefix_1024)
        assert _max_pkv_abs_diff(pkv_ssd, pkv_cold) == 0.0
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 1024, "l_sys": 1024}
        assert eng.prefix_disk_store.disk_hits == 1

        # Partial-LCP hit from SSD + incremental extension of [1024:1280].
        pkv_ext_ssd = eng.get_prefix_kv(prefix_1024 + extra_256)
        pkv_ext_cold = m.prefill_prefix(prefix_1024 + extra_256, chunk_sz=256)
        assert _max_pkv_abs_diff(pkv_ext_ssd, pkv_ext_cold) == 0.0
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 1024, "l_sys": 1280}

        def _decode_8(pkv: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
            cache = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=640, swa_ring_cap=512)
            lg0, ob = m.prefill_suffix_batch([suffix], cache, group_size=1, apply_softcap=True)
            mx.eval(lg0, ob)
            lg_np = np.asarray(lg0.astype(mx.float32))
            toks = [int(np.argmax(lg_np[0, 0]))]
            for _ in range(7):
                lg = m.forward_step_ragged(mx.array([[toks[-1]]], dtype=mx.int32), cache, ob, apply_softcap=True)
                mx.eval(lg)
                ob = ob + 1
                toks.append(int(np.argmax(np.asarray(lg[0, 0].astype(mx.float32)))))
            return lg_np, toks

        lg_cold, toks_cold = _decode_8(pkv_cold)
        lg_ssd, toks_ssd = _decode_8(pkv_ssd)
        assert float(np.max(np.abs(lg_ssd - lg_cold))) == 0.0
        assert toks_ssd == toks_cold

        st = eng.prefix_tree_stats()
        assert "prefix_disk" in st
        assert st["prefix_disk"]["disk_hits"] >= 2
    finally:
        mx.set_default_device(prev_dev)


def test_prefix_disk_unpinned_turn1_zero_write_and_pin_session_cpu(
    cpu_gemma4_kernels: None,
    tmp_path: Path,
) -> None:
    """Unpinned Turn-1 sessions write `0 B` to SSD; Turn-2 sighting or `pin_prefix_session()` spills cleanly."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(
            seed=20261210,
            window_size=512,
            k_eq_v_global=False,
            vocab_size=128,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=16,
        )
        one_chunk_b = 256 * (16 + 16 + 16) * 2 * 2
        four_chunks_b = one_chunk_b * 4
        rng = np.random.default_rng(777)
        s_a = rng.integers(1, 120, size=1024).tolist()
        s_b = rng.integers(1, 120, size=1024).tolist()
        s_pin = rng.integers(1, 120, size=1024).tolist()

        # 1. Tight RAM (1 session = 4 chunks), unpinned -> Turn-1 eviction writes 0 B!
        eng = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=four_chunks_b,
            admission_min_hits=1,
            disk_dir=tmp_path / "wear_guard",
            min_disk_tokens=1024,
            disk_admission_min_hits=2,
            pin_session=False,
        )
        assert eng.prefix_disk_store is not None
        eng.get_prefix_kv(s_a, sightings=1)
        eng.get_prefix_kv(s_b, sightings=1)
        assert eng.prefix_disk_store.written_bytes == 0
        assert eng.prefix_disk_store.disk_admission_rejects >= 1

        # Turn 2 of s_a (sighting #2) -> eviction spills to SSD!
        eng.get_prefix_kv(s_a, sightings=1)
        eng.get_prefix_kv(s_b, sightings=1)
        assert eng.prefix_disk_store.written_bytes > 0

        # Turn 3 of s_a -> reloads from SSD with 0.0 ULP!
        pkv_a3 = eng.get_prefix_kv(s_a, sightings=1)
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 1024, "l_sys": 1024}
        assert eng.prefix_disk_store.disk_hits >= 1
        assert _max_pkv_abs_diff(pkv_a3, m.prefill_prefix(s_a, chunk_sz=256)) == 0.0

        # 2. Under auto 2-hit RAM admission, explicit `pin_prefix_session()` admits & spills on Turn 1!
        eng_auto = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=four_chunks_b * 2,
            admission_min_hits=2,
            disk_dir=tmp_path / "auto_pin",
            min_disk_tokens=1024,
            disk_admission_min_hits=2,
            pin_session=False,
        )
        assert eng_auto.prefix_tree is not None and eng_auto.prefix_disk_store is not None
        eng_auto.get_prefix_kv(s_a, sightings=1)
        assert eng_auto.prefix_tree.bytes_held == 0
        assert eng_auto.prefix_tree.flush_to_disk() == 0
        assert eng_auto.prefix_disk_store.written_bytes == 0

        assert eng_auto.pin_prefix_session(s_pin) is True
        eng_auto.get_prefix_kv(s_pin, sightings=1)
        assert eng_auto.prefix_tree.node_count == 4
        assert eng_auto.prefix_tree.flush_to_disk() == 1
        assert eng_auto.prefix_disk_store.written_bytes > 0
    finally:
        mx.set_default_device(prev_dev)


def test_prefix_disk_restart_persistence_and_over_ram_linked_spill_cpu(
    cpu_gemma4_kernels: None,
    tmp_path: Path,
) -> None:
    """Spilled prefixes survive engine restart and over-RAM-budget chains spill/reload as linked segments."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(
            seed=20261211,
            window_size=512,
            k_eq_v_global=False,
            vocab_size=128,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=16,
        )
        one_chunk_b = 256 * (16 + 16 + 16) * 2 * 2
        four_chunks_b = one_chunk_b * 4
        rng = np.random.default_rng(888)
        prefix_1536 = rng.integers(1, 120, size=1536).tolist()  # 6 chunks > 4-chunk RAM cap!
        pkv_cold = m.prefill_prefix(prefix_1536, chunk_sz=256)

        disk_dir = tmp_path / "restart_linked"
        eng1 = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=four_chunks_b,
            admission_min_hits=1,
            disk_dir=disk_dir,
            min_disk_tokens=1024,
            pin_session=True,
        )
        assert eng1.prefix_tree is not None and eng1.prefix_disk_store is not None
        pkv1 = eng1.get_prefix_kv(prefix_1536)
        assert _max_pkv_abs_diff(pkv1, pkv_cold) == 0.0
        assert eng1.prefix_tree.bytes_held <= four_chunks_b
        assert eng1.prefix_disk_store.entry_count == 1  # Seg 1 [1..4] spilled mid-prefill
        assert eng1.prefix_tree.flush_to_disk() == 1  # Seg 2 [5..6] flushed linked to Seg 1
        assert eng1.prefix_disk_store.entry_count == 2
        eng1.close()

        # Brand-new engine instance opening the same disk_dir reloads all 1,536 tokens bit-exact!
        eng2 = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=four_chunks_b,
            admission_min_hits=1,
            disk_dir=disk_dir,
            min_disk_tokens=1024,
            pin_session=False,
        )
        assert eng2.prefix_tree is not None and eng2.prefix_disk_store is not None
        assert eng2.prefix_tree.node_count == 0
        assert eng2.prefix_disk_store.entry_count == 2
        pkv2 = eng2.get_prefix_kv(prefix_1536)
        assert eng2._last_prefix_stats == {"hit": True, "reused_tokens": 1536, "l_sys": 1536}
        assert eng2.prefix_disk_store.disk_hits == 2
        assert _max_pkv_abs_diff(pkv2, pkv_cold) == 0.0
        eng2.close()
    finally:
        mx.set_default_device(prev_dev)


def test_prefix_disk_ane_eviction_coordination_and_zero_spurious_reads_cpu(
    cpu_gemma4_kernels: None,
    tmp_path: Path,
) -> None:
    """RAM eviction that spills to SSD prunes dependent ANE workers/rings with `0` spurious SSD reads."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(
            seed=20261212,
            window_size=512,
            k_eq_v_global=False,
            vocab_size=128,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=16,
        )
        one_chunk_b = 256 * (16 + 16 + 16) * 2 * 2
        four_chunks_b = one_chunk_b * 4
        rng = np.random.default_rng(999)
        key_a = tuple(rng.integers(1, 120, size=1024).tolist())
        key_b = tuple(rng.integers(1, 120, size=1024).tolist())

        eng = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=four_chunks_b,
            admission_min_hits=1,
            disk_dir=tmp_path / "ane_coord",
            min_disk_tokens=1024,
            pin_session=True,
        )
        assert eng.prefix_disk_store is not None
        evicted_log: list[tuple[tuple[int, ...], ...]] = []
        eng._prefix_eviction_callbacks.append(evicted_log.append)

        eng.get_prefix_kv(key_a)
        eng._ane_workers[key_a] = object()  # type: ignore[assignment]
        eng._ane_rings[key_a] = object()  # type: ignore[assignment]
        eng._track_ane_prefix_key(key_a)
        assert key_a in eng._prefix_ane_tree_keys
        assert eng.prefix_disk_store.disk_hits == 0
        assert eng.prefix_disk_store.read_bytes == 0

        # Inserting key_b evicts key_a from RAM (spilling key_a to SSD) and prunes ANE entries with 0 SSD reads!
        eng.get_prefix_kv(key_b)
        assert eng.prefix_disk_store.written_bytes > 0
        assert key_a not in eng._ane_workers
        assert key_a not in eng._ane_rings
        assert key_a not in eng._prefix_ane_tree_keys
        assert evicted_log == [(key_a,)]
        assert eng.prefix_disk_store.disk_hits == 0
        assert eng.prefix_disk_store.read_bytes == 0

        # Meanwhile key_a reloads cleanly from SSD on Turn 2!
        pkv_a = eng.get_prefix_kv(key_a)
        assert eng._last_prefix_stats == {"hit": True, "reused_tokens": 1024, "l_sys": 1024}
        assert eng.prefix_disk_store.disk_hits == 1
        assert _max_pkv_abs_diff(pkv_a, m.prefill_prefix(key_a, chunk_sz=256)) == 0.0
    finally:
        mx.set_default_device(prev_dev)


def test_prefix_disk_fail_closed_corruption_and_clear_disk_cpu(
    cpu_gemma4_kernels: None,
    tmp_path: Path,
) -> None:
    """Corrupted `.pfxd` payload fails closed, unlinks corrupt file, and recomputes bit-exact KV."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        m = _make_real_mini_model(
            seed=20261213,
            window_size=512,
            k_eq_v_global=False,
            vocab_size=128,
            hidden_size=32,
            swa_head_dim=16,
            full_head_dim=16,
        )
        rng = np.random.default_rng(555)
        prefix = rng.integers(1, 120, size=1024).tolist()
        disk_dir = tmp_path / "corrupt_test"
        eng = _make_engine_with_disk(
            m,
            chunk_tokens=256,
            byte_budget=16 << 20,
            admission_min_hits=1,
            disk_dir=disk_dir,
            min_disk_tokens=1024,
            pin_session=True,
        )
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
        pkv_ref = eng.get_prefix_kv(prefix)
        assert eng.prefix_tree.flush_to_disk() == 1
        eng.clear_prefix_cache()

        pfxd_files = list(disk_dir.glob(f"*{FILE_EXT}"))
        assert len(pfxd_files) == 1
        raw = bytearray(pfxd_files[0].read_bytes())
        raw[16384 + 64] ^= 0xFF
        pfxd_files[0].write_bytes(bytes(raw))

        pkv_rec = eng.get_prefix_kv(prefix)
        assert eng._last_prefix_stats["hit"] is False
        assert eng.prefix_disk_store.disk_corruptions >= 1
        assert _max_pkv_abs_diff(pkv_rec, pkv_ref) == 0.0

        assert eng.prefix_tree.flush_to_disk() == 1
        assert eng.prefix_disk_store.entry_count == 1
        eng.clear_prefix_cache(clear_disk=True)
        assert eng.prefix_disk_store.entry_count == 0
    finally:
        mx.set_default_device(prev_dev)


def test_engine_init_prefix_disk_modes_and_zero_overhead_none_cpu(tmp_path: Path) -> None:
    """Verify `FastGemma4Engine` opt-in `prefix_disk_dir` constructor wiring, disabled default, and stats."""

    class _DummyModel:
        hidden_size = 1536
        num_layers = 35
        n_kv_heads = 1
        first_kv_shared = 15
        enable_moe = False
        model_dir = Path("/nonexistent/e2b")
        tokenizer_json = Path("/nonexistent/tokenizer.json")
        kv_i8 = False

    class _DummyPaths:
        lib_ane_prefix = Path("/nonexistent/lib.dylib")

        def resolve_ane_bundle(self, *args: Any, **kwargs: Any) -> None:
            return None

    with (
        patch.object(eng_mod, "_host_ram_gib", return_value=48.0),
        patch.object(eng_mod, "resolve_paths", return_value=_DummyPaths()),
        patch.object(eng_mod, "FastGemma4Model", return_value=_DummyModel()),
        patch.object(eng_mod, "FastGemma4Tokenizer", return_value=object()),
    ):
        # Default `prefix_disk_dir=None` keeps L2 disk completely disabled.
        e_none = FastGemma4Engine(warmup=False, prefix_cache_mb="auto")
        assert e_none.prefix_disk_store is None
        assert e_none.prefix_tree is not None and e_none.prefix_tree.disk_store is None
        assert "prefix_disk" not in e_none.prefix_tree_stats()
        assert e_none.pin_prefix_session([1] * 256) is False
        e_none.close()

        # Opt-in `prefix_disk_dir` wires PrefixDiskStore + stats["prefix_disk"].
        e_on = FastGemma4Engine(
            warmup=False,
            prefix_cache_mb=64,
            prefix_disk_dir=tmp_path / "init_on",
            prefix_disk_budget_mb=512,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
        )
        assert e_on.prefix_disk_store is not None
        assert e_on.prefix_tree is not None and e_on.prefix_tree.disk_store is e_on.prefix_disk_store
        st = e_on.prefix_tree_stats()
        assert "prefix_disk" in st
        assert st["prefix_disk"]["disk_byte_budget"] == 512 << 20
        assert st["prefix_disk"]["min_disk_tokens"] == 1024
        assert st["prefix_disk"]["admission_min_hits"] == 2
        assert st["prefix_disk"]["pin_session"] is True
        assert e_on.pin_prefix_session([1] * 256) is True
        e_on.close()

        # Disabling prefix cache (`prefix_cache_mb=0`) also disables L2 disk cleanly.
        e_off = FastGemma4Engine(
            warmup=False,
            prefix_cache_mb=0,
            prefix_disk_dir=tmp_path / "init_off",
        )
        assert e_off.prefix_tree is None
        assert e_off.prefix_disk_store is None
        assert "prefix_disk" not in e_off.prefix_tree_stats()
        e_off.close()
