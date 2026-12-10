"""Pure-CPU unit tests for `fs-4v6l`: transient BF16 prefill + post-prefill release, per-layer Haar seeds, and linear Jensen beta plumbing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4.engine import (
    FastQwen4Engine,
    QSA_INDEXER_AUTO_MIN_CAPACITY,
    resolve_qsa_indexer_mode,
)
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel
from fast_qwen4 import qsa as qsa_mod
from fast_qwen4.qsa import BatchQSAKVCache, QSAKVCache, Qwen4SparseAttention
from fast_qwen4.rolling import FastQwen4RollingEngine, _SlotState
from fast_qwen4.vision import QWEN4_IMAGE_TOKEN_ID, qwen4_multimodal_prefill
from fast_shared.qsa_indexer_32b import QSAIndexer32BCache


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261210)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _tiny_qwen4_model(
    *,
    num_qsa_layers: int = 3,
    indexer_head_dim: int = 128,
    vocab_size: int = 128,
) -> tuple[Qwen4LanguageModel, SimpleNamespace]:
    layer_types: list[str] = []
    for _ in range(num_qsa_layers):
        layer_types.append("linear_attention")
        layer_types.append("full_attention")
    cfg = Qwen4Config(
        vocab_size=vocab_size,
        hidden_size=64,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        indexer_n_heads=4,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=16,
        indexer_compress_ratio=4,
        hc_count=1,
        hc_lowrank=16,
        ple_layer_ids=[],
        ngram_size=2,
    )
    model = Qwen4LanguageModel(cfg)
    tok = SimpleNamespace(eos_token_id=2, endoftext_id=1, mapped_vocab_size=vocab_size)
    return model, tok


def test_transient_bf16_defaults_contract_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Low-level caches & model factories default `transient_bf16_prefill=False` (0 B); `FastQwen4Engine` defaults `True`."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    c_b1 = QSAKVCache(128, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="rb2_112_32b")
    assert c_b1._drop_pooled_bf16 is True
    assert c_b1._transient_bf16_prefill is False
    assert c_b1.pooled_keys.shape == (1, 0, 128)
    assert int(c_b1.pooled_keys.nbytes) == 0

    c_batch = BatchQSAKVCache(1, 128, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="rb2_112_32b")
    assert c_batch._transient_bf16_prefill is False
    assert int(c_batch.pooled_keys.nbytes) == 0

    model, tok = _tiny_qwen4_model(num_qsa_layers=2)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]

    c_model = model.make_cache(128, indexer_mode="rb2_112_32b")
    c_roll = model.make_rolling_cache(128, 1, indexer_mode="rb2_112_32b")
    for li in qsa_indices:
        assert c_model.layers[li]._transient_bf16_prefill is False
        assert int(c_model.layers[li].pooled_keys.nbytes) == 0
        assert c_roll.layers[li]._transient_bf16_prefill is False
        assert int(c_roll.layers[li].pooled_keys.nbytes) == 0

    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_mode="rb2_112_32b") as eng:
        assert eng.indexer_transient_bf16_prefill is True
        c_eng = eng._make_b1_cache(128)
        for li in qsa_indices:
            assert c_eng.layers[li]._transient_bf16_prefill is True
            assert int(c_eng.layers[li].pooled_keys.nbytes) > 0


def test_transient_bf16_prefill_chunked_selection_release_and_decode_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked `t>1` prefill uses exact BF16 `pooled_keys` while `_indexer_32b` tracks causally; release frees to 0 B and decode runs `select_32b`."""
    # On raw CPU without patched backend gate, _drop_pooled_bf16 stays False and release is a safe no-op.
    c_raw_cpu = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert c_raw_cpu._drop_pooled_bf16 is False
    assert c_raw_cpu._transient_bf16_prefill is False
    assert c_raw_cpu.release_prefill_pooled_bf16() == 0
    assert c_raw_cpu.pooled_keys.shape == (1, 32, 128)

    # Enable the 32B Metal-drop lifecycle gate while executing purely on CPU via QSAIndexer32BCache's CPU codec.
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    cap = 256
    cache = BatchQSAKVCache(
        1,
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    cache_ref = BatchQSAKVCache(
        1,
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="bf16",
    )
    assert cache._drop_pooled_bf16 is True
    assert cache._transient_bf16_prefill is True
    assert cache.pooled_keys.shape == (1, cap // 4, 128)
    expected_pool_bytes = (cap // 4) * 128 * 2
    assert int(cache.pooled_keys.nbytes) == expected_pool_bytes
    assert cache._indexer_32b is not None
    cache._indexer_32b.cal_blocks = 16

    select_calls = 0
    select_32b_calls = 0
    ensure_calls = 0
    orig_select = layer.indexer.select
    orig_select_32b = layer.indexer.select_32b
    orig_ensure = cache._ensure_pooled_bf16

    def _spy_select(*args: Any, **kwargs: Any):
        nonlocal select_calls
        select_calls += 1
        return orig_select(*args, **kwargs)

    def _spy_select_32b(*args: Any, **kwargs: Any):
        nonlocal select_32b_calls
        select_32b_calls += 1
        return orig_select_32b(*args, **kwargs)

    def _spy_ensure(*args: Any, **kwargs: Any):
        nonlocal ensure_calls
        ensure_calls += 1
        return orig_ensure(*args, **kwargs)

    monkeypatch.setattr(layer.indexer, "select", _spy_select)
    monkeypatch.setattr(layer.indexer, "select_32b", _spy_select_32b)
    monkeypatch.setattr(cache, "_ensure_pooled_bf16", _spy_ensure)

    rng = np.random.default_rng(4201)
    # 3 prefill chunks of 40 tokens = 120 tokens (30 blocks > block_topk=16 and cal_blocks=16)
    for chunk_i in range(3):
        x_ch = mx.array(rng.standard_normal((1, 40, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        out_tr = layer(x_ch, cache=cache)
        out_bf = layer(x_ch, cache=cache_ref)
        mx.eval(out_tr, out_bf)  # guard: allow-eval
        assert np.array_equal(
            np.asarray(out_tr.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(out_bf.astype(mx.float32)),  # guard: allow-fp32
        ), f"chunk {chunk_i} transient BF16 prefill drifted from exact BF16"

    # Chunks 1 & 2 (tokens 40..120) crossed block_topk=16, so BF16 select ran while select_32b stayed at 0
    assert select_calls == 4  # 2 chunks x (cache + cache_ref)
    assert select_32b_calls == 0
    assert ensure_calls == 0
    assert cache.complete_counts == (30,)
    assert cache._indexer_32b.slot_n_blocks == [30]
    assert cache._indexer_32b.slot_calibrated == [True]
    assert cache._indexer_32b._keys_u64 is not None
    assert np.array_equal(
        np.asarray(cache.pooled_keys[0, :30].astype(mx.float32)),  # guard: allow-fp32
        np.asarray(cache_ref.pooled_keys[0, :30].astype(mx.float32)),  # guard: allow-fp32
    )

    # Release transient BF16 pooled_keys post-prefill -> 0 B persistent pooled_keys!
    freed = cache.release_prefill_pooled_bf16()
    assert freed == expected_pool_bytes
    assert cache.pooled_keys.shape == (1, 0, 128)
    assert int(cache.pooled_keys.nbytes) == 0
    assert cache._transient_bf16_prefill is False
    assert cache.active_indexer_nbytes() == 30 * 32
    assert cache.release_prefill_pooled_bf16() == 0  # idempotent

    # Decode 6 single-token steps (crossing mod-4 boundary 120 -> 126, 30 -> 31 blocks)
    select_calls_before_decode = select_calls
    for _ in range(6):
        x_dec = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        out_dec = layer(x_dec, cache=cache)
        mx.eval(out_dec)  # guard: allow-eval
        assert out_dec.shape == (1, 1, 128)
        assert bool(mx.all(mx.isfinite(out_dec)).item())
    assert select_calls == select_calls_before_decode
    assert select_32b_calls == 6
    assert ensure_calls == 0
    assert cache.pooled_keys.shape == (1, 0, 128)
    assert int(cache.pooled_keys.nbytes) == 0
    assert cache._indexer_32b.slot_n_blocks == [31]
    assert cache.active_indexer_nbytes() == 31 * 32

    # Opt-out transient_bf16_prefill=False keeps pooled_keys at 0 B from construction and uses select_32b during prefill
    cache_no_tr = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=False,
    )
    assert cache_no_tr._drop_pooled_bf16 is True
    assert cache_no_tr._transient_bf16_prefill is False
    assert cache_no_tr.pooled_keys.shape == (1, 0, 128)
    assert int(cache_no_tr.pooled_keys.nbytes) == 0
    assert cache_no_tr._indexer_32b is not None
    cache_no_tr._indexer_32b.cal_blocks = 16
    x_long = mx.array(rng.standard_normal((1, 80, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    _ = layer(x_long, cache=cache_no_tr)
    assert select_32b_calls == 7
    assert int(cache_no_tr.pooled_keys.nbytes) == 0

    # Multi-slot (b_slots >= 2) caches preserve immediate 0 B pooled_keys (8x rolling RAM reduction)
    cache_b4 = BatchQSAKVCache(
        4,
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert cache_b4._drop_pooled_bf16 is True
    assert cache_b4._transient_bf16_prefill is False
    assert cache_b4.pooled_keys.shape == (4, 0, 128)
    assert int(cache_b4.pooled_keys.nbytes) == 0


def test_transient_bf16_reset_lazy_realloc_and_snapshot_restore_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`reset()` re-arms lazily without realloc spike; calibrated & uncalibrated `snapshot_slot`/`restore_slot` round-trip with 0.0 drift."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    cap = 256
    cache = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        layer_idx=3,
        transient_bf16_prefill=True,
    )
    assert cache._indexer_32b is not None
    cache._indexer_32b.cal_blocks = 16

    rng = np.random.default_rng(7702)
    x_pre = mx.array(rng.standard_normal((1, 88, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    _ = layer(x_pre, cache=cache)
    assert cache.complete_counts == (22,)
    assert cache._indexer_32b.slot_calibrated == [True]
    assert cache._indexer_32b._keys_u64 is not None
    u64_ref = np.asarray(cache._indexer_32b._keys_u64[0, :22, :]).copy()
    pool_ref = np.asarray(cache.pooled_keys[0, :22].astype(mx.float32)).copy()  # guard: allow-fp32

    # 1. Pre-release snapshot preserves both exact BF16 pooled_keys and exact 32B keys_u64
    snap_pre = cache.snapshot_slot(0)
    assert snap_pre.pooled_keys.shape == (1, 22, 128)
    assert snap_pre.indexer_32b is not None and snap_pre.indexer_32b.calibrated

    # 2. Release -> post-release snapshot is compact 32B (0 B pooled_keys)
    assert cache.release_prefill_pooled_bf16() == (cap // 4) * 128 * 2
    snap_post = cache.snapshot_slot(0)
    assert snap_post.pooled_keys.shape == (1, 0, 128)
    assert int(snap_post.pooled_keys.nbytes) == 0
    assert snap_post.indexer_32b is not None and snap_post.indexer_32b.calibrated

    # 3. reset() re-arms _transient_bf16_prefill LAZILY (0 B pooled_keys until next append/restore!)
    cache.reset()
    assert cache.offsets == [0]
    assert cache._indexer_32b.slot_n_blocks == [0]
    assert cache._indexer_32b.slot_calibrated == [False]
    assert cache._transient_bf16_prefill is True
    assert cache.pooled_keys.shape == (1, 0, 128)
    assert int(cache.pooled_keys.nbytes) == 0

    # First append completing blocks lazily allocates pooled_keys and populates it alongside _indexer_32b
    _ = layer(x_pre[:1, :20, :], cache=cache)
    assert cache.pooled_keys.shape == (1, cap // 4, 128)
    assert cache.complete_counts == (5,)
    assert np.array_equal(
        np.asarray(cache.pooled_keys[0, :5].astype(mx.float32)),  # guard: allow-fp32
        pool_ref[:5],
    )

    # 4. Uncalibrated compact 32B snapshot (staged_k present) restores into pooled_keys and keeps _transient_bf16_prefill=True
    cache.release_prefill_pooled_bf16()
    snap_uncal = cache.snapshot_slot(0)
    assert snap_uncal.pooled_keys.shape == (1, 0, 128)
    assert snap_uncal.indexer_32b is not None
    assert not snap_uncal.indexer_32b.calibrated
    assert snap_uncal.indexer_32b.staged_k is not None and int(snap_uncal.indexer_32b.staged_k.shape[0]) == 5

    cache.reset()
    assert int(cache.pooled_keys.nbytes) == 0  # still lazy after reset
    cache.restore_slot(0, snap_uncal, indexer=layer.indexer)
    assert cache._transient_bf16_prefill is True
    assert cache.pooled_keys.shape == (1, cap // 4, 128)
    assert np.array_equal(
        np.asarray(cache.pooled_keys[0, :5].astype(mx.float32)),  # guard: allow-fp32
        pool_ref[:5],
    )
    assert cache._indexer_32b.slot_n_blocks == [5]
    assert not cache._indexer_32b.slot_calibrated[0]

    # 5. Restoring calibrated compact post-release snapshot drops pooled_keys cleanly (0 B, 0.0 u64 drift)
    cache.restore_slot(0, snap_post, indexer=layer.indexer)
    assert cache.offsets == [88]
    assert cache._transient_bf16_prefill is False
    assert cache.pooled_keys.shape == (1, 0, 128)
    assert int(cache.pooled_keys.nbytes) == 0
    assert cache._indexer_32b._keys_u64 is not None
    assert np.array_equal(np.asarray(cache._indexer_32b._keys_u64[0, :22, :]), u64_ref)

    # 6. Restoring pre-release snapshot into an ALREADY-released cache must NOT leak pooled_keys
    cache_rel = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        layer_idx=3,
        transient_bf16_prefill=True,
    )
    cache_rel.release_prefill_pooled_bf16()
    assert int(cache_rel.pooled_keys.nbytes) == 0
    cache_rel.restore_slot(0, snap_pre, indexer=layer.indexer)
    assert int(cache_rel.pooled_keys.nbytes) == 0
    assert cache_rel._transient_bf16_prefill is False
    assert cache_rel._indexer_32b is not None and cache_rel._indexer_32b._keys_u64 is not None
    assert np.array_equal(np.asarray(cache_rel._indexer_32b._keys_u64[0, :22, :]), u64_ref)

    # 7. Re-arm via reset() and restore pre-release snapshot -> lazily allocates exact BF16 pooled_keys + 32B keys_u64
    cache.reset()
    assert cache._transient_bf16_prefill is True
    assert int(cache.pooled_keys.nbytes) == 0
    cache.restore_slot(0, snap_pre, indexer=layer.indexer)
    assert cache._transient_bf16_prefill is True
    assert cache.pooled_keys.shape == (1, cap // 4, 128)
    assert np.array_equal(
        np.asarray(cache.pooled_keys[0, :22].astype(mx.float32)),  # guard: allow-fp32
        pool_ref,
    )
    assert np.array_equal(np.asarray(cache._indexer_32b._keys_u64[0, :22, :]), u64_ref)

    # 8. extract_b1_cache after release preserves layer_idx, seed, and 0 B pooled_keys
    cache.release_prefill_pooled_bf16()
    extracted = cache.extract_b1_cache(0, capacity=cap, indexer=layer.indexer)
    assert extracted.layer_idx == 3
    assert extracted._indexer_32b is not None
    assert extracted._indexer_32b.seed == 20261206 + 3 * 1009
    assert int(extracted.pooled_keys.nbytes) == 0
    assert extracted._indexer_32b._keys_u64 is not None
    assert np.array_equal(np.asarray(extracted._indexer_32b._keys_u64[0, :22, :]), u64_ref)


def test_release_prefill_pooled_bf16_safety_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`release_prefill_pooled_bf16()` must not drop BF16 `pooled_keys` on shared-prefix or M-RoPE fallback caches."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    rng = np.random.default_rng(5150)

    # 1. Shared-prefix attached -> release_prefill_pooled_bf16 returns 0 and keeps pooled_keys intact
    c_pfx_src = QSAKVCache(
        64, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="bf16"
    )
    x_pfx = mx.array(rng.standard_normal((1, 16, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    _ = layer(x_pfx, cache=c_pfx_src)
    pfx_snap = c_pfx_src.snapshot_slot(0)

    c_shared = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    c_shared.attach_shared_prefix(pfx_snap)
    assert c_shared.release_prefill_pooled_bf16() == 0
    assert c_shared.pooled_keys.shape == (1, 32, 128)
    assert c_shared._transient_bf16_prefill is True

    # 1b. Defense-in-depth (`fs-4v6l` R2 P1-1): fail closed if attaching shared prefix onto an unallocated 32B cache.
    c_32b_unalloc = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=False,
    )
    assert c_32b_unalloc._drop_pooled_bf16 is True
    assert int(c_32b_unalloc.pooled_keys.shape[1]) == 0
    with pytest.raises(ValueError, match="without materialized BF16 pooled_keys"):
        c_32b_unalloc.attach_shared_prefix(pfx_snap)
    assert c_32b_unalloc._shared_prefix is None

    c_32b_released = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert c_32b_released.release_prefill_pooled_bf16() > 0
    with pytest.raises(ValueError, match="without materialized BF16 pooled_keys"):
        c_32b_released.attach_shared_prefix(pfx_snap)
    assert c_32b_released._shared_prefix is None

    # 2. _indexer_32b_slot_pos_ok False (e.g., composed_jensen_32b M-RoPE fallback) -> release returns 0 & retains pooled_keys
    c_mrope = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        indexer_mode="composed_jensen_32b",
        transient_bf16_prefill=True,
    )
    pos_3d = mx.broadcast_to(mx.arange(16, dtype=mx.int32)[None, None, :], (3, 1, 16))
    _ = layer(x_pfx, cache=c_mrope, position_ids=pos_3d)
    assert c_mrope._indexer_32b_slot_pos_ok == [False]
    assert c_mrope.release_prefill_pooled_bf16() == 0
    assert c_mrope.pooled_keys.shape == (1, 32, 128)
    assert c_mrope._transient_bf16_prefill is True


def test_per_layer_deterministic_haar_seeds_cpu() -> None:
    """`layer_idx=0` keeps exact `seed=20261206`; layers `0..9` yield 10 distinct seeds & Haar matrices; negative seeds rejected."""
    with pytest.raises(ValueError, match="layer_idx"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", layer_idx=-1)
    with pytest.raises(ValueError, match="layer_idx"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", layer_idx=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", indexer_seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", indexer_seed=-1)

    rng = np.random.default_rng(1337)
    sample_k = mx.array(rng.standard_normal((16, 128)).astype(np.float32), dtype=mx.bfloat16)

    seeds: list[int] = []
    r_mats: list[np.ndarray] = []
    for li in range(10):
        c = QSAKVCache(64, indexer_mode="rb2_112_32b", layer_idx=li)
        assert c._indexer_32b is not None
        assert c._indexer_32b.seed == 20261206 + li * 1009
        seeds.append(c._indexer_32b.seed)
        c._indexer_32b.calibrate_slot_from_prefill(0, sample_k)
        assert c._indexer_32b.r_mat_f16_mx is not None
        r_np = np.asarray(c._indexer_32b.r_mat_f16_mx.astype(mx.float32))  # guard: allow-fp32
        err_orth = float(np.max(np.abs(r_np @ r_np.T - np.eye(128, dtype=np.float32))))
        assert err_orth < 2e-2
        r_mats.append(r_np)

    assert seeds[0] == 20261206
    assert len(set(seeds)) == 10
    for i in range(10):
        for j in range(i + 1, 10):
            diff = float(np.max(np.abs(r_mats[i] - r_mats[j])))
            assert diff > 0.1, f"Layers {i} and {j} unexpectedly produced matching Haar matrices"

    model, _ = _tiny_qwen4_model(num_qsa_layers=5)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]
    assert qsa_indices == [1, 3, 5, 7, 9]

    c_per_layer = model.make_cache(128, indexer_mode="rb2_112_32b")
    for li in qsa_indices:
        lc = c_per_layer.layers[li]
        assert isinstance(lc, BatchQSAKVCache)
        assert lc.layer_idx == li
        assert lc._indexer_32b is not None
        assert lc._indexer_32b.seed == 20261206 + li * 1009

    c_rolling = model.make_rolling_cache(128, 2, indexer_mode="rb2_112_32b")
    for li in qsa_indices:
        lc = c_rolling.layers[li]
        assert isinstance(lc, BatchQSAKVCache)
        assert lc.layer_idx == li
        assert lc._indexer_32b is not None
        assert lc._indexer_32b.seed == 20261206 + li * 1009

    c_shared = model.make_cache(128, indexer_mode="rb2_112_32b", indexer_seed=20261206)
    for li in qsa_indices:
        lc = c_shared.layers[li]
        assert isinstance(lc, BatchQSAKVCache)
        assert lc._indexer_32b is not None
        assert lc._indexer_32b.seed == 20261206


def test_indexer_jensen_beta_linear_plumbing_and_scoring_cpu() -> None:
    """`indexer_jensen_beta` (`0.0`, `0.15`, `0.25`) plumbs cleanly in `linear` mode and rejects killed `gauss` mode."""
    with pytest.raises(ValueError, match="only 'linear' is supported"):
        QSAIndexer32BCache(mode="rb2_112_32b", jensen_mode="gauss")  # type: ignore[arg-type]

    model, tok = _tiny_qwen4_model(num_qsa_layers=2)
    with pytest.raises(ValueError, match="non-negative integer"):
        FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_seed=-7)

    for beta_in, expected in ((None, 0.0), (0.0, 0.0), (0.15, 0.15), (0.25, 0.25)):
        with FastQwen4Engine(
            model=model,
            tokenizer=tok,
            load_mtp=False,
            indexer_mode="rb2_112_32b",
            indexer_jensen_beta=beta_in,
        ) as eng:
            cache = eng._make_b1_cache(128)
            for li, l in enumerate(model.layers):
                if l.is_linear:
                    continue
                lc = cache.layers[li]
                assert isinstance(lc, BatchQSAKVCache)
                assert lc._indexer_32b is not None
                assert lc._indexer_32b.jensen_mode == "linear"
                assert lc._indexer_32b.jensen_beta == pytest.approx(expected)

    rng = np.random.default_rng(909)
    k_blk = mx.array((rng.standard_normal((32, 128)) * 0.5 + 0.3).astype(np.float32), dtype=mx.bfloat16)
    q_in = mx.array((rng.standard_normal((1, 1, 4, 128)) * 0.5 + 0.2).astype(np.float32), dtype=mx.bfloat16)
    comp = mx.array([32], dtype=mx.int32)

    scores_by_beta: dict[float, np.ndarray] = {}
    for beta in (0.0, 0.15, 0.25):
        idx_c = QSAIndexer32BCache(
            mode="rb2_112_32b",
            jensen_beta=beta,
            jensen_mode="linear",
            cal_blocks=16,
            seed=20261206,
        )
        idx_c.append_blocks(k_blk)
        sc = idx_c.score_blocks(q_in, comp)
        mx.eval(sc)  # guard: allow-eval
        scores_by_beta[beta] = np.asarray(sc[0, 0])

    assert np.all(scores_by_beta[0.15] <= scores_by_beta[0.0] + 1e-6)
    assert np.all(scores_by_beta[0.25] <= scores_by_beta[0.15] + 1e-6)
    assert float(np.mean(scores_by_beta[0.0] - scores_by_beta[0.25])) > 1e-4


def test_engine_prefill_and_prefill_with_streams_release_pooled_bf16_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FastQwen4Engine._prefill` & `_prefill_with_streams` release transient BF16 `pooled_keys` across all QSA layers before decode."""
    assert QSA_INDEXER_AUTO_MIN_CAPACITY == 8192
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    model, tok = _tiny_qwen4_model(num_qsa_layers=2)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]
    prompt_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=False,
        prefill_chunk_size=6,
        indexer_mode="rb2_112_32b",
        indexer_jensen_beta=0.15,
        indexer_transient_bf16_prefill=True,
    ) as eng:
        cache = eng._make_b1_cache(64)
        for li in qsa_indices:
            lc = cache.layers[li]
            assert isinstance(lc, BatchQSAKVCache)
            assert lc._transient_bf16_prefill is True
            assert int(lc.pooled_keys.nbytes) > 0
            assert lc._indexer_32b is not None
            assert lc._indexer_32b.seed == 20261206 + li * 1009

        hidden = eng._prefill(prompt_ids, cache)
        mx.eval(hidden)  # guard: allow-eval
        for li in qsa_indices:
            lc = cache.layers[li]
            assert isinstance(lc, BatchQSAKVCache)
            assert lc._transient_bf16_prefill is False
            assert lc.pooled_keys.shape == (1, 0, 128)
            assert int(lc.pooled_keys.nbytes) == 0

        cache_mtp = eng._make_b1_cache(64)
        for li in qsa_indices:
            assert int(cache_mtp.layers[li].pooled_keys.nbytes) > 0

        warmed: list[int] = []

        class _StubMtpTracker:
            def warm_chunk(self, chunk_ids: list[int], _streams: mx.array, _pos: int) -> None:
                warmed.extend(chunk_ids)

        last_streams = eng._prefill_with_streams(prompt_ids, cache_mtp, _StubMtpTracker())
        mx.eval(last_streams)  # guard: allow-eval
        assert len(warmed) == len(prompt_ids) - 1
        for li in qsa_indices:
            lc = cache_mtp.layers[li]
            assert isinstance(lc, BatchQSAKVCache)
            assert lc._transient_bf16_prefill is False
            assert lc.pooled_keys.shape == (1, 0, 128)
            assert int(lc.pooled_keys.nbytes) == 0

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=False,
        indexer_mode="rb2_112_32b",
        indexer_seed=20261206,
        indexer_transient_bf16_prefill=False,
    ) as eng_ablate:
        cache_ab = eng_ablate._make_b1_cache(64)
        for li in qsa_indices:
            lc = cache_ab.layers[li]
            assert isinstance(lc, BatchQSAKVCache)
            assert lc._transient_bf16_prefill is False
            assert int(lc.pooled_keys.nbytes) == 0
            assert lc._indexer_32b is not None
            assert lc._indexer_32b.seed == 20261206


def test_post_release_exact_mtp_verify_and_trim_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (a): post-release `exact=True` MTP verify (`t=2..5`) + `trim()` stays on `select_32b` with 0 B `pooled_keys`."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    cache = QSAKVCache(
        256,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert cache._indexer_32b is not None
    cache._indexer_32b.cal_blocks = 16

    rng = np.random.default_rng(6001)
    x_pre = mx.array(rng.standard_normal((1, 80, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    _ = layer(x_pre, cache=cache)
    assert cache.release_prefill_pooled_bf16() > 0
    assert int(cache.pooled_keys.nbytes) == 0

    select_calls = 0
    select_32b_calls = 0
    ensure_calls = 0
    orig_select = layer.indexer.select
    orig_select_32b = layer.indexer.select_32b
    orig_ensure = cache._ensure_pooled_bf16

    def _spy_select(*a: Any, **kw: Any):
        nonlocal select_calls
        select_calls += 1
        return orig_select(*a, **kw)

    def _spy_select_32b(*a: Any, **kw: Any):
        nonlocal select_32b_calls
        select_32b_calls += 1
        return orig_select_32b(*a, **kw)

    def _spy_ensure(*a: Any, **kw: Any):
        nonlocal ensure_calls
        ensure_calls += 1
        return orig_ensure(*a, **kw)

    monkeypatch.setattr(layer.indexer, "select", _spy_select)
    monkeypatch.setattr(layer.indexer, "select_32b", _spy_select_32b)
    monkeypatch.setattr(cache, "_ensure_pooled_bf16", _spy_ensure)

    for t_ver, drop_n in ((2, 1), (3, 2), (5, 3)):
        off_before = cache.offsets[0]
        x_ver = mx.array(rng.standard_normal((1, t_ver, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        out_ver = layer(x_ver, cache=cache, exact=True)
        mx.eval(out_ver)  # guard: allow-eval
        assert out_ver.shape == (1, t_ver, 128)
        assert bool(mx.all(mx.isfinite(out_ver)).item())
        assert int(cache.pooled_keys.nbytes) == 0
        trimmed = cache.trim(drop_n)
        assert trimmed == drop_n
        assert cache.offsets[0] == off_before + t_ver - drop_n
        assert cache._indexer_32b.slot_n_blocks[0] == cache.complete_counts[0]
        assert int(cache.pooled_keys.nbytes) == 0

    # Follow with t=1 decode step to verify rolled-back 32B cache remains intact
    x_dec = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    out_dec = layer(x_dec, cache=cache)
    mx.eval(out_dec)  # guard: allow-eval
    assert bool(mx.all(mx.isfinite(out_dec)).item())
    assert select_calls == 0
    assert ensure_calls == 0
    assert select_32b_calls == (2 + 3 + 5 + 1)
    assert int(cache.pooled_keys.nbytes) == 0


def test_multimodal_prefill_releases_transient_pooled_bf16_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (b): `qwen4_multimodal_prefill` releases transient BF16 `pooled_keys` across all QSA layers."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    img_tok = int(QWEN4_IMAGE_TOKEN_ID)
    # Build tiny model with vocab large enough for img_tok, or pass custom image_token_id=100
    custom_img_tok = 100
    assert img_tok > 0
    model, tok = _tiny_qwen4_model(num_qsa_layers=2, vocab_size=128)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=False,
        indexer_mode="rb2_112_32b",
    ) as eng:
        cache = eng._make_b1_cache(64, mrope=True)
        for li in qsa_indices:
            assert cache.layers[li]._transient_bf16_prefill is True
            assert int(cache.layers[li].pooled_keys.nbytes) > 0

        prompt_ids = [10, 11, custom_img_tok, custom_img_tok, custom_img_tok, custom_img_tok, 12, 13, 14, 15, 16, 17]
        rng = np.random.default_rng(6002)
        v_emb = mx.array(rng.standard_normal((4, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        pos_3d = mx.broadcast_to(mx.arange(len(prompt_ids), dtype=mx.int32)[None, None, :], (3, 1, len(prompt_ids)))

        last_mixed = qwen4_multimodal_prefill(
            model,
            prompt_ids,
            v_emb,
            pos_3d,
            cache,
            image_token_id=custom_img_tok,
            chunk_size=6,
            use_fused_prefill=False,
        )
        mx.eval(last_mixed)  # guard: allow-eval
        assert last_mixed.shape == (1, 1, 64)
        for li in qsa_indices:
            lc = cache.layers[li]
            assert lc._transient_bf16_prefill is False
            assert lc.pooled_keys.shape == (1, 0, 128)
            assert int(lc.pooled_keys.nbytes) == 0


def test_rolling_prefill_window_b1_releases_transient_pooled_bf16_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (c): `FastQwen4RollingEngine._prefill_window` at `b_slots=1` releases transient BF16 `pooled_keys` and `_reset_slot_banks` stays lazy."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    model, tok = _tiny_qwen4_model(num_qsa_layers=2)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=False,
        prefill_chunk_size=6,
        indexer_mode="rb2_112_32b",
        prefix_cache_mb=0,
    ) as eng:
        sched = FastQwen4RollingEngine(eng, b_slots=1)
        cache = model.make_rolling_cache(
            64,
            1,
            gdn_state_mode="fp32",
            kv_mode="bf16",
            indexer_mode="rb2_112_32b",
            indexer_transient_bf16_prefill=eng.indexer_transient_bf16_prefill,
        )
        for li in qsa_indices:
            assert cache.layers[li]._transient_bf16_prefill is True
            assert int(cache.layers[li].pooled_keys.nbytes) > 0

        prompt_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        slot = _SlotState(
            slot_id=0,
            doc_index=0,
            phase="answer",
            remaining_tokens=4,
            rng=np.random.default_rng(1),
            stop_ids=frozenset({2}),
            think_close_id=None,
            helper=None,
            matcher=None,
            next_position=0,
        )
        stats: dict[str, Any] = {
            "prefill_waves": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prefix_reused_tokens": 0,
            "prefix_published": 0,
            "prefix_publish_rejected": 0,
        }
        sched._prefill_window(
            [slot],
            {0: prompt_ids},
            {0: 0},
            {0: []},
            {0: None},
            cache,
            stats,
        )
        assert stats["prefill_waves"] == 2
        for li in qsa_indices:
            lc = cache.layers[li]
            assert lc._transient_bf16_prefill is False
            assert lc.pooled_keys.shape == (1, 0, 128)
            assert int(lc.pooled_keys.nbytes) == 0

        # Resetting slot 0 (e.g., rolling MTP handoff / retire) must NOT eagerly reallocate pooled_keys!
        sched._reset_slot_banks(cache, 0)
        for li in qsa_indices:
            lc = cache.layers[li]
            assert lc._transient_bf16_prefill is True
            assert lc.pooled_keys.shape == (1, 0, 128)
            assert int(lc.pooled_keys.nbytes) == 0


def test_prefill_tail_1_mod_chunk_uses_bf16_before_release_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (d): `len(prompt) % prefill_chunk_size == 1` final 1-token prefill chunk uses exact BF16 before release (in both `_run_sparse` and `_call_fast_b1`)."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    cap = 256
    c_tr = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    c_bf = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="bf16",
    )
    assert c_tr._indexer_32b is not None
    c_tr._indexer_32b.cal_blocks = 16

    select_calls = 0
    select_32b_calls = 0
    ensure_calls = 0
    orig_select = layer.indexer.select
    orig_select_32b = layer.indexer.select_32b
    orig_ensure = c_tr._ensure_pooled_bf16

    def _spy_select(*a: Any, **kw: Any):
        nonlocal select_calls
        select_calls += 1
        return orig_select(*a, **kw)

    def _spy_select_32b(*a: Any, **kw: Any):
        nonlocal select_32b_calls
        select_32b_calls += 1
        return orig_select_32b(*a, **kw)

    def _spy_ensure(*a: Any, **kw: Any):
        nonlocal ensure_calls
        ensure_calls += 1
        return orig_ensure(*a, **kw)

    monkeypatch.setattr(layer.indexer, "select", _spy_select)
    monkeypatch.setattr(layer.indexer, "select_32b", _spy_select_32b)
    monkeypatch.setattr(c_tr, "_ensure_pooled_bf16", _spy_ensure)

    rng = np.random.default_rng(6004)
    # Prompt length 81 = 2 * 40 + 1 (chunk_size=40 -> tail chunk has t == 1, comp == 20 > block_topk == 16!)
    x_full = mx.array(rng.standard_normal((1, 81, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    for start in (0, 40, 80):
        stop = min(start + 40, 81)
        out_tr = layer(x_full[:, start:stop, :], cache=c_tr)
        out_bf = layer(x_full[:, start:stop, :], cache=c_bf)
        mx.eval(out_tr, out_bf)  # guard: allow-eval
        assert np.array_equal(
            np.asarray(out_tr.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(out_bf.astype(mx.float32)),  # guard: allow-fp32
        ), f"chunk [{start}:{stop}) drifted from exact BF16"

    assert select_32b_calls == 0
    assert select_calls == 4  # chunk [40:80) and tail [80:81) on both c_tr and c_bf
    assert ensure_calls == 0

    # Release post-prefill -> next t == 1 decode token immediately switches to select_32b
    assert c_tr.release_prefill_pooled_bf16() > 0
    x_dec = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    _ = layer(x_dec, cache=c_tr)
    assert select_32b_calls == 1
    assert ensure_calls == 0
    assert int(c_tr.pooled_keys.nbytes) == 0

    # Also exercise `_call_fast_b1` directly on CPU (float32 skips Metal-only b1.qsa_prep_b1/qsa_gate_b1 kernels)
    layer_b1 = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    c_fast = QSAKVCache(
        128,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.float32,  # guard: allow-fp32
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert c_fast._indexer_32b is not None
    c_fast._indexer_32b.cal_blocks = 16
    x_pre_b1 = mx.array(rng.standard_normal((1, 80, 128)).astype(np.float32) * 0.1, dtype=mx.float32)  # guard: allow-fp32
    _ = layer_b1(x_pre_b1, cache=c_fast)

    fb1_sel = 0
    fb1_sel32 = 0
    fb1_ens = 0
    orig_fb1_sel = layer_b1.indexer.select
    orig_fb1_sel32 = layer_b1.indexer.select_32b
    orig_fb1_ens = c_fast._ensure_pooled_bf16

    def _spy_fb1_sel(*a: Any, **kw: Any):
        nonlocal fb1_sel
        fb1_sel += 1
        return orig_fb1_sel(*a, **kw)

    def _spy_fb1_sel32(*a: Any, **kw: Any):
        nonlocal fb1_sel32
        fb1_sel32 += 1
        return orig_fb1_sel32(*a, **kw)

    def _spy_fb1_ens(*a: Any, **kw: Any):
        nonlocal fb1_ens
        fb1_ens += 1
        return orig_fb1_ens(*a, **kw)

    monkeypatch.setattr(layer_b1.indexer, "select", _spy_fb1_sel)
    monkeypatch.setattr(layer_b1.indexer, "select_32b", _spy_fb1_sel32)
    monkeypatch.setattr(c_fast, "_ensure_pooled_bf16", _spy_fb1_ens)

    x_t1 = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32) * 0.1, dtype=mx.float32)  # guard: allow-fp32
    # Pre-release 1-token tail via _call_fast_b1 uses exact pooled_keys directly (zero _ensure_pooled_bf16, zero select_32b)
    out_fb1_pre = layer_b1._call_fast_b1(x_t1, c_fast)
    mx.eval(out_fb1_pre)  # guard: allow-eval
    assert fb1_sel == 1 and fb1_sel32 == 0 and fb1_ens == 0

    # Post-release 1-token decode via _call_fast_b1 uses select_32b with 0 B pooled_keys
    assert c_fast.release_prefill_pooled_bf16() > 0
    out_fb1_post = layer_b1._call_fast_b1(x_t1, c_fast)
    mx.eval(out_fb1_post)  # guard: allow-eval
    assert fb1_sel == 1 and fb1_sel32 == 1 and fb1_ens == 0
    assert int(c_fast.pooled_keys.nbytes) == 0


def test_turn2_direct_t_gt_1_append_on_released_cache_without_reset_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (e): Turn-2 `t > 1` append directly onto a released cache (no `reset()`) stays on `select_32b` with 0 B `pooled_keys`."""
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    layer = Qwen4SparseAttention(
        hidden_size=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=16,
    )
    cache = QSAKVCache(
        256,
        n_kv_heads=2,
        head_dim=32,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        transient_bf16_prefill=True,
    )
    assert cache._indexer_32b is not None
    cache._indexer_32b.cal_blocks = 16

    rng = np.random.default_rng(6005)
    # Turn 1 prefill -> release -> 3 decode tokens
    x_t1 = mx.array(rng.standard_normal((1, 80, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    _ = layer(x_t1, cache=cache)
    assert cache.release_prefill_pooled_bf16() > 0
    for _ in range(3):
        x_d = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        _ = layer(x_d, cache=cache)
    assert cache.offsets == [83]
    assert cache._indexer_32b.slot_n_blocks == [20]
    assert int(cache.pooled_keys.nbytes) == 0

    select_calls = 0
    select_32b_calls = 0
    ensure_calls = 0
    orig_select = layer.indexer.select
    orig_select_32b = layer.indexer.select_32b
    orig_ensure = cache._ensure_pooled_bf16

    def _spy_select(*a: Any, **kw: Any):
        nonlocal select_calls
        select_calls += 1
        return orig_select(*a, **kw)

    def _spy_select_32b(*a: Any, **kw: Any):
        nonlocal select_32b_calls
        select_32b_calls += 1
        return orig_select_32b(*a, **kw)

    def _spy_ensure(*a: Any, **kw: Any):
        nonlocal ensure_calls
        ensure_calls += 1
        return orig_ensure(*a, **kw)

    monkeypatch.setattr(layer.indexer, "select", _spy_select)
    monkeypatch.setattr(layer.indexer, "select_32b", _spy_select_32b)
    monkeypatch.setattr(cache, "_ensure_pooled_bf16", _spy_ensure)

    # Turn 2: direct t=12 > 1 prompt chunk appended without reset()
    x_turn2 = mx.array(rng.standard_normal((1, 12, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    out_t2 = layer(x_turn2, cache=cache)
    mx.eval(out_t2)  # guard: allow-eval
    assert out_t2.shape == (1, 12, 128)
    assert bool(mx.all(mx.isfinite(out_t2)).item())
    assert select_calls == 0
    assert select_32b_calls == 1
    assert ensure_calls == 0
    assert cache.offsets == [95]
    assert cache.complete_counts == (23,)
    assert cache._indexer_32b.slot_n_blocks == [23]
    assert int(cache.pooled_keys.nbytes) == 0
    assert cache.active_indexer_nbytes() == 23 * 32


def test_qsa_indexer_auto_8k_promotion_boundaries_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Promoted `fs-4v6l` 8K threshold: `4096` stays `bf16`; `8192` & `16384` resolve to `rb2_112_32b` for `b_slots=1` and `bf16` for `b_slots>1`."""
    assert QSA_INDEXER_AUTO_MIN_CAPACITY == 8192
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    # Pure resolver boundaries across 4K / 8K-1 / 8K / 16K and b_slots=1 vs >1
    assert resolve_qsa_indexer_mode("auto", capacity=4096, b_slots=1) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=4096, b_slots=2) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=8191, b_slots=1) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=1) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=2) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=8192, b_slots=4) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=16384, b_slots=1) == "rb2_112_32b"
    assert resolve_qsa_indexer_mode("auto", capacity=16384, b_slots=2) == "bf16"
    assert resolve_qsa_indexer_mode("auto", capacity=16384, b_slots=4) == "bf16"

    model, tok = _tiny_qwen4_model(num_qsa_layers=2)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]

    with FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False) as eng:
        assert eng.indexer_mode == "auto"
        assert eng.indexer_transient_bf16_prefill is True
        assert eng.indexer_jensen_beta is None

        assert eng.resolve_indexer_mode(4096, b_slots=1) == "bf16"
        assert eng.resolve_indexer_mode(8192, b_slots=1) == "rb2_112_32b"
        assert eng.resolve_indexer_mode(8192, b_slots=2) == "bf16"
        assert eng.resolve_indexer_mode(8192, b_slots=4) == "bf16"
        assert eng.resolve_indexer_mode(16384, b_slots=1) == "rb2_112_32b"
        assert eng.resolve_indexer_mode(16384, b_slots=2) == "bf16"
        assert eng.resolve_indexer_mode(16384, b_slots=4) == "bf16"

        c_4k = eng._make_b1_cache(4096)
        for li in qsa_indices:
            lc = c_4k.layers[li]
            assert lc.indexer_mode == "bf16"
            assert lc._indexer_32b is None

        for cap in (8192, 16384):
            c_prom = eng._make_b1_cache(cap)
            for li in qsa_indices:
                lc = c_prom.layers[li]
                assert lc.indexer_mode == "rb2_112_32b"
                assert lc._transient_bf16_prefill is True
                assert int(lc.pooled_keys.nbytes) > 0
                assert lc._indexer_32b is not None
                assert lc._indexer_32b.jensen_beta == pytest.approx(0.0)
                assert lc._indexer_32b.seed == 20261206 + li * 1009


def test_ocr_images_batch_mixed_8k_wave_prefix_share_and_restore_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (`fs-4v6l` P1-1): `ocr_images_batch` with `pfx_cap >= 8192` keeps prefix cache BF16 so both `attach_shared_prefix` and mixed `< 8192` / `>= 8192` `restore_slot` waves succeed."""
    from PIL import Image
    import fast_shared.qwen35_vision as q35_vis
    from fast_qwen4 import vision as vision_mod
    from fast_qwen4.model import Qwen4Cache

    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)

    vis_start_id, vis_end_id, img_tok_id = 90, 91, 92
    monkeypatch.setattr(vision_mod, "QWEN4_VISION_START_ID", vis_start_id)
    monkeypatch.setattr(vision_mod, "QWEN4_VISION_END_ID", vis_end_id)
    monkeypatch.setattr(vision_mod, "QWEN4_IMAGE_TOKEN_ID", img_tok_id)

    orig_build_prompt = vision_mod.build_qwen4_multimodal_prompt
    orig_mm_prefill = vision_mod.qwen4_multimodal_prefill

    def _patched_build_prompt(*args: Any, **kwargs: Any) -> list[int]:
        kwargs.setdefault("vision_start_id", vis_start_id)
        kwargs.setdefault("vision_end_id", vis_end_id)
        kwargs.setdefault("image_token_id", img_tok_id)
        return orig_build_prompt(*args, **kwargs)

    def _patched_mm_prefill(*args: Any, **kwargs: Any):
        kwargs.setdefault("image_token_id", img_tok_id)
        kwargs.setdefault("use_fused_prefill", False)
        return orig_mm_prefill(*args, **kwargs)

    monkeypatch.setattr(vision_mod, "build_qwen4_multimodal_prompt", _patched_build_prompt)
    monkeypatch.setattr(vision_mod, "qwen4_multimodal_prefill", _patched_mm_prefill)

    def _stub_build_vision_inputs(pil_img: Any, **_kwargs: Any) -> SimpleNamespace:
        # Small image -> 16 vis tokens (cap < 8192); large image -> 180 vis tokens (cap >= 8192).
        grid = (1, 8, 8) if pil_img.size[0] <= 16 else (1, 20, 36)
        return SimpleNamespace(pixel_values=np.zeros((1,), dtype=np.float32), grid_thw=grid)

    monkeypatch.setattr(q35_vis, "build_qwen_vision_inputs", _stub_build_vision_inputs)

    rng = np.random.default_rng(20261211)

    class _StubVision:
        cfg = SimpleNamespace(patch_size=16, spatial_merge_size=2)
        spatial_merge_size = 2

        def __call__(self, _px: mx.array, grid_list: list[tuple[int, int, int]]) -> mx.array:
            _, gh, gw = grid_list[0]
            n_vis = (gh // 2) * (gw // 2)
            return mx.array(rng.standard_normal((n_vis, 64)).astype(np.float32) * 0.1, dtype=mx.bfloat16)

    class _StubTokenizer:
        eos_token_id = 2
        endoftext_id = 1
        mapped_vocab_size = 128

        def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
            if text == "<|im_start|>":
                return [10]
            if text == "<|im_end|>":
                return [11]
            if text == "user\n":
                return [12, 13]
            if text == "\n":
                return [14]
            if text.startswith("assistant\n"):
                return [15, 16, 17]
            # Encode prompt body deterministically as `len(text)` tokens in [20..79].
            return [20 + (i % 60) for i in range(len(text))]

        def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
            return "ok"

    model, _ = _tiny_qwen4_model(num_qsa_layers=2, indexer_head_dim=128, vocab_size=128)
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]
    img_small = Image.new("RGB", (16, 16), color=(10, 20, 30))
    img_large = Image.new("RGB", (32, 32), color=(40, 50, 60))

    orig_make_cache = model.make_cache
    orig_attach = Qwen4Cache.attach_shared_prefix
    orig_restore = Qwen4Cache.restore_slot
    orig_ensure_pooled = BatchQSAKVCache._ensure_pooled_bf16

    # Case 1 (unaligned pfx_len=41 > index_tail_ring=32, transient=True): both pages use restore_slot cleanly.
    # Case 2 (aligned pfx_len=40 > index_tail_ring=32, transient=True): <8K uses attach_shared_prefix; >=8K uses restore_slot + 0 B post-prefill release (active select_32b).
    # Case 3 (aligned pfx_len=40 > index_tail_ring=32, transient=False): <8K uses attach_shared_prefix; >=8K uses restore_slot with 0 B pooled_keys throughout & 0 _ensure_pooled_bf16 calls.
    for prompt_body, expect_small_share, transient_prefill in (
        ("p" * 36, False, True),
        ("p" * 35, True, True),
        ("p" * 35, True, False),
    ):
        expected_pfx_len = 5 + len(prompt_body)  # im_start(1) + user_hdr(2) + body + nl(1) + vision_start(1)
        assert expected_pfx_len > 32  # exceeds QSA index_tail_ring=32 to guard against tail-ring eviction crash

        alloc_log: list[tuple[int, str, Any]] = []
        attach_events: list[tuple[int, int]] = []
        restore_events: list[tuple[str, bool, int]] = []
        ensure_pooled_32b_calls = 0
        ensure_pooled_reconstruct_calls = 0

        def _spy_make_cache(capacity: int, *args: Any, **kwargs: Any):
            c = orig_make_cache(capacity, *args, **kwargs)
            alloc_log.append((int(capacity), str(kwargs.get("indexer_mode", "bf16")), c))
            return c

        def _spy_attach(self_cache: Qwen4Cache, snapshot: dict[str, Any], **kwargs: Any) -> int:
            for li in qsa_indices:
                qs = snapshot["qsa"][li]
                assert int(qs.pooled_keys.shape[1]) == expected_pfx_len // 4
            attach_events.append((int(self_cache.layers[qsa_indices[0]].cap), expected_pfx_len))
            return orig_attach(self_cache, snapshot, **kwargs)

        def _spy_restore(self_cache: Qwen4Cache, slot_id: int, snapshot: dict[str, Any], **kwargs: Any) -> None:
            for li in qsa_indices:
                qs = snapshot["qsa"][li]
                assert int(qs.pooled_keys.shape[1]) == expected_pfx_len // 4
            orig_restore(self_cache, slot_id, snapshot, **kwargs)
            lc0 = self_cache.layers[qsa_indices[0]]
            restore_events.append((str(lc0.indexer_mode), bool(lc0._transient_bf16_prefill), int(lc0.pooled_keys.nbytes)))

        def _spy_ensure_pooled(self_qsa: BatchQSAKVCache, *args: Any, **kwargs: Any):
            nonlocal ensure_pooled_32b_calls, ensure_pooled_reconstruct_calls
            if self_qsa.indexer_mode != "bf16":
                ensure_pooled_32b_calls += 1
            if int(self_qsa.pooled_keys.shape[1]) < self_qsa.cap // self_qsa.compress_ratio:
                ensure_pooled_reconstruct_calls += 1
            return orig_ensure_pooled(self_qsa, *args, **kwargs)

        monkeypatch.setattr(model, "make_cache", _spy_make_cache)
        monkeypatch.setattr(Qwen4Cache, "attach_shared_prefix", _spy_attach)
        monkeypatch.setattr(Qwen4Cache, "restore_slot", _spy_restore)
        monkeypatch.setattr(BatchQSAKVCache, "_ensure_pooled_bf16", _spy_ensure_pooled)

        with FastQwen4Engine(
            model=model,
            tokenizer=_StubTokenizer(),
            vision_model=_StubVision(),
            load_mtp=False,
            indexer_mode="auto",
            indexer_transient_bf16_prefill=transient_prefill,
            prefill_chunk_size=64,
        ) as eng:
            monkeypatch.setattr(eng, "_choose", lambda *a, **kw: (2, None))
            items = eng.ocr_images_batch(
                [img_small, img_large],
                prompt=prompt_body,
                max_tokens=8050,
                batch_size=2,
                prompt_first=True,
            )

        assert len(items) == 2
        assert all(it.finish_reason == "stop" for it in items)
        assert ensure_pooled_32b_calls == 0
        assert ensure_pooled_reconstruct_calls == 0

        # First allocation is the ephemeral prefix-only cache: explicit exact BF16 sized to pfx_len.
        assert len(alloc_log) == 3
        pfx_alloc_cap, pfx_alloc_mode, _ = alloc_log[0]
        assert pfx_alloc_cap == expected_pfx_len
        assert pfx_alloc_mode == "bf16"

        # Mixed wave: small page stays < 8192 (`bf16`), large page promotes >= 8192 (`rb2_112_32b`).
        small_cap, small_mode, small_cache = alloc_log[1]
        large_cap, large_mode, large_cache = alloc_log[2]
        assert small_cap < 8192 and small_mode == "bf16"
        assert large_cap >= 8192 and large_mode == "rb2_112_32b"

        if expect_small_share:
            # < 8192 page keeps zero-copy attach_shared_prefix; >= 8192 page uses restore_slot so 32B decode stays active.
            assert len(attach_events) == 1
            assert len(restore_events) == 1
            assert restore_events[0][0] == "rb2_112_32b"
            assert restore_events[0][1] is transient_prefill
            assert (restore_events[0][2] > 0) is transient_prefill
            for li in qsa_indices:
                assert small_cache.layers[li]._shared_prefix is not None
                assert large_cache.layers[li]._shared_prefix is None
        else:
            assert len(attach_events) == 0
            assert len(restore_events) == 2
            assert restore_events[0][0] == "bf16"
            assert restore_events[1][0] == "rb2_112_32b"
            assert restore_events[1][1] is True
            assert restore_events[1][2] > 0

        # Post-prefill on >= 8192 restored page always holds 0 B pooled_keys & active 32B indexer.
        for li in qsa_indices:
            lc = large_cache.layers[li]
            assert lc._shared_prefix is None
            assert lc._transient_bf16_prefill is False
            assert lc.pooled_keys.shape == (1, 0, 128)
            assert int(lc.pooled_keys.nbytes) == 0
            assert lc._indexer_32b is not None
            assert lc._indexer_32b.slot_n_blocks == [lc.complete_counts[0]]

        # Verify subsequent 1-token decode step on >= 8192 page actively invokes select_32b with 0 B pooled_keys.
        select_32b_calls = 0
        qsa_layer0 = model.layers[qsa_indices[0]].self_attn
        orig_select_32b = qsa_layer0.indexer.select_32b

        def _spy_select_32b(*args: Any, **kwargs: Any):
            nonlocal select_32b_calls
            select_32b_calls += 1
            return orig_select_32b(*args, **kwargs)

        monkeypatch.setattr(qsa_layer0.indexer, "select_32b", _spy_select_32b)
        next_pos = int(large_cache.layers[qsa_indices[0]].offsets[0])
        pos_dec = mx.array([[[next_pos]], [[next_pos]], [[next_pos]]], dtype=mx.int32)
        out_dec = model.forward_hidden(
            mx.array([[20]], dtype=mx.int32), cache=large_cache, position_ids=pos_dec
        )
        mx.eval(out_dec)  # guard: allow-eval
        assert select_32b_calls == 1
        assert ensure_pooled_32b_calls == 0
        assert ensure_pooled_reconstruct_calls == 0
        assert int(large_cache.layers[qsa_indices[0]].pooled_keys.nbytes) == 0
        monkeypatch.setattr(qsa_layer0.indexer, "select_32b", orig_select_32b)

    # Multi-token decode regression: `ocr_images_batch` must slice `[:, -1, :]` and call `forward_hidden` (not `.forward`).
    monkeypatch.setattr(Qwen4Cache, "attach_shared_prefix", orig_attach)
    monkeypatch.setattr(Qwen4Cache, "restore_slot", orig_restore)
    seen_shapes: list[tuple[int, ...]] = []
    with FastQwen4Engine(
        model=model,
        tokenizer=_StubTokenizer(),
        vision_model=_StubVision(),
        load_mtp=False,
        indexer_mode="bf16",
        prefill_chunk_size=64,
    ) as eng:
        def _fake_choose(hidden_vec: mx.array, emitted: list[int], *_a: Any, **_kw: Any) -> tuple[int, None]:
            seen_shapes.append(tuple(int(d) for d in hidden_vec.shape))
            return (2 if len(emitted) >= 3 else 25 + len(emitted), None)

        monkeypatch.setattr(eng, "_choose", _fake_choose)
        mt_items = eng.ocr_images_batch(
            [img_small, img_large],
            prompt="p" * 16,
            max_tokens=5,
            batch_size=2,
            prompt_first=True,
        )
    assert len(mt_items) == 2
    assert all(it.token_ids == [25, 26, 27] and it.finish_reason == "stop" for it in mt_items)
    assert seen_shapes and all(len(s) == 2 and s[0] == 1 for s in seen_shapes)


