"""Pure-CPU unit tests for `fs-4v6l`: transient BF16 prefill + post-prefill release, per-layer Haar seeds, and linear Jensen beta plumbing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4.engine import FastQwen4Engine, QSA_INDEXER_AUTO_MIN_CAPACITY
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel
from fast_qwen4 import qsa as qsa_mod
from fast_qwen4.qsa import BatchQSAKVCache, QSAKVCache, Qwen4SparseAttention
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
) -> tuple[Qwen4LanguageModel, SimpleNamespace]:
    layer_types: list[str] = []
    for _ in range(num_qsa_layers):
        layer_types.append("linear_attention")
        layer_types.append("full_attention")
    cfg = Qwen4Config(
        vocab_size=128,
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
    tok = SimpleNamespace(eos_token_id=2, endoftext_id=1, mapped_vocab_size=128)
    return model, tok


def test_transient_bf16_prefill_chunked_selection_release_and_decode_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked `t>1` prefill uses exact BF16 `pooled_keys` while `_indexer_32b` tracks causally; release frees to 0 B and decode runs `select_32b`."""
    # On raw CPU without patched backend gate, _drop_pooled_bf16 stays False and release is a safe no-op.
    c_raw_cpu = QSAKVCache(128, n_kv_heads=2, head_dim=32, index_head_dim=128, indexer_mode="rb2_112_32b")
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

    # Post-release t > 1 call (e.g., two-pass bridge) stays on select_32b without re-allocating pooled_keys
    x_bridge = mx.array(rng.standard_normal((1, 4, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    out_bridge = layer(x_bridge, cache=cache)
    mx.eval(out_bridge)  # guard: allow-eval
    assert select_32b_calls == 7
    assert ensure_calls == 0
    assert cache.pooled_keys.shape == (1, 0, 128)
    assert int(cache.pooled_keys.nbytes) == 0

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
    assert select_32b_calls == 8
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


def test_transient_bf16_reset_and_snapshot_restore_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`reset()` re-arms transient BF16 prefill; `snapshot_slot`/`restore_slot` round-trips with 0.0 `keys_u64` drift and 0 BF16 leak."""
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

    # 3. reset() clears offsets/32B blocks and re-arms transient BF16 prefill for the next request
    cache.reset()
    assert cache.offsets == [0]
    assert cache._indexer_32b.slot_n_blocks == [0]
    assert cache._indexer_32b.slot_calibrated == [False]
    assert cache._transient_bf16_prefill is True
    assert cache.pooled_keys.shape == (1, cap // 4, 128)

    # 4. Restoring compact post-release snapshot into a freshly re-armed cache drops pooled_keys cleanly (no error, no leak, 0.0 u64 drift)
    cache.restore_slot(0, snap_post, indexer=layer.indexer)
    assert cache.offsets == [88]
    assert cache._transient_bf16_prefill is False
    assert cache.pooled_keys.shape == (1, 0, 128)
    assert int(cache.pooled_keys.nbytes) == 0
    assert cache._indexer_32b._keys_u64 is not None
    assert np.array_equal(np.asarray(cache._indexer_32b._keys_u64[0, :22, :]), u64_ref)

    # 5. Restoring pre-release snapshot into an ALREADY-released cache must NOT leak pooled_keys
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

    # 6. Re-arm via reset() and restore pre-release snapshot -> exact BF16 pooled_keys AND 32B keys_u64 preserved
    cache.reset()
    assert cache._transient_bf16_prefill is True
    cache.restore_slot(0, snap_pre, indexer=layer.indexer)
    assert cache._transient_bf16_prefill is True
    assert cache.pooled_keys.shape == (1, cap // 4, 128)
    assert np.array_equal(
        np.asarray(cache.pooled_keys[0, :22].astype(mx.float32)),  # guard: allow-fp32
        pool_ref,
    )
    assert np.array_equal(np.asarray(cache._indexer_32b._keys_u64[0, :22, :]), u64_ref)

    # 7. extract_b1_cache after release preserves layer_idx, seed, and 0 B pooled_keys
    cache.release_prefill_pooled_bf16()
    extracted = cache.extract_b1_cache(0, capacity=cap, indexer=layer.indexer)
    assert extracted.layer_idx == 3
    assert extracted._indexer_32b is not None
    assert extracted._indexer_32b.seed == 20261206 + 3 * 1009
    assert int(extracted.pooled_keys.nbytes) == 0
    assert extracted._indexer_32b._keys_u64 is not None
    assert np.array_equal(np.asarray(extracted._indexer_32b._keys_u64[0, :22, :]), u64_ref)


def test_per_layer_deterministic_haar_seeds_cpu() -> None:
    """`layer_idx=0` keeps exact `seed=20261206`; layers `0..9` yield 10 distinct seeds & Haar matrices; explicit override forces shared seed."""
    with pytest.raises(ValueError, match="layer_idx"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", layer_idx=-1)
    with pytest.raises(ValueError, match="layer_idx"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", layer_idx=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="indexer_seed"):
        QSAKVCache(64, indexer_mode="rb2_112_32b", indexer_seed=False)  # type: ignore[arg-type]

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
        # Verify orthogonality R @ R.T ≈ I
        err_orth = float(np.max(np.abs(r_np @ r_np.T - np.eye(128, dtype=np.float32))))
        assert err_orth < 2e-2
        r_mats.append(r_np)

    assert seeds[0] == 20261206
    assert len(set(seeds)) == 10
    for i in range(10):
        for j in range(i + 1, 10):
            diff = float(np.max(np.abs(r_mats[i] - r_mats[j])))
            assert diff > 0.1, f"Layers {i} and {j} unexpectedly produced matching Haar matrices"

    # Model-level make_cache & make_rolling_cache wire per-layer seeds and honor explicit shared-seed override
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
    with pytest.raises(ValueError, match="indexer_seed"):
        FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_seed=True)  # type: ignore[arg-type]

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

    # Verify monotonic linear Jensen debiasing across beta=0.0, 0.15, 0.25 on pure-CPU scorer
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
    assert QSA_INDEXER_AUTO_MIN_CAPACITY == 32768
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

        # Same post-prefill release guarantee for `_prefill_with_streams` (MTP prefill path)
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

    # Engine ablation override: indexer_transient_bf16_prefill=False + shared indexer_seed=20261206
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
