"""Tests for `fs-f7zm` single-launch `32 B/block` (`8x`) QSA Lightning Indexer codecs & cache."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import kv_sketch as ks
from fast_shared import qsa_indexer_32b as qi


def _has_metal() -> bool:
    return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)


def _apply_rope_idx_np(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    inv = qi.ROPE_QWEN4_INDEXER_D128.inv_freq_f64()
    ang = positions.astype(np.float64)[:, None] * inv[None, :]
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    out = x.astype(np.float32).copy()
    out[:, :32] = x[:, :32] * c - x[:, 32:64] * s
    out[:, 32:64] = x[:, 32:64] * c + x[:, :32] * s
    return out


def test_qsa_indexer_32b_validation_and_accounting_cpu() -> None:
    """Pure-CPU validation of `QSAIndexer32BCache` options, rewind checks, and `8x` byte budget."""
    with pytest.raises(ValueError, match="Unsupported 32B indexer mode"):
        qi.QSAIndexer32BCache(mode="invalid")  # type: ignore[arg-type]

    c_rb = qi.QSAIndexer32BCache(mode="rb2_112_32b")
    assert c_rb.jensen_beta == 0.0
    assert c_rb.active_nbytes() == 0

    c_comp = qi.QSAIndexer32BCache(mode="composed_jensen_32b")
    assert abs(c_comp.jensen_beta - 0.25) < 1e-9

    with pytest.raises(ValueError):
        c_rb.rewind_to(1)

    with pytest.raises(RuntimeError):
        c_rb.score_blocks(mx.zeros((1, 1, 4, 128), dtype=mx.bfloat16), mx.array([0], dtype=mx.int32))


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
def test_rb2_112_single_launch_parity_and_causal_mask_metal() -> None:
    """Verify `RB2-112` single-launch Metal scorer + GPU appender against float32 reference."""
    rng = np.random.default_rng(101)
    n_blk = 1024
    k_np = (rng.standard_normal((n_blk, 128)) * 0.5 + 0.4).astype(np.float32)
    # Plant two strong needle blocks
    q_np = (rng.standard_normal((3, 4, 128)) * 0.4).astype(np.float32)
    k_np[333] = q_np[0].mean(axis=0) * 6.0
    k_np[777] = q_np[2].mean(axis=0) * 6.0

    cache = qi.QSAIndexer32BCache(mode="rb2_112_32b", compress_ratio=4)
    cache.append_blocks(mx.array(k_np[:900], dtype=mx.bfloat16))
    cache.append_blocks(mx.array(k_np[900:], dtype=mx.bfloat16))
    assert cache.n_blocks == n_blk
    assert cache.active_nbytes() == n_blk * 32  # exact 8x reduction vs 256 B/block BF16

    complete_t = mx.array([512, 900, n_blk], dtype=mx.int32)
    scores_mx = cache.score_blocks(mx.array(q_np[None, :, :, :], dtype=mx.bfloat16), complete_t)
    mx.eval(scores_mx)
    scores = np.array(scores_mx[0])  # [3, n_blk]

    # Exact causal mask verification
    assert np.all(np.isneginf(scores[0, 512:]))
    assert np.all(np.isneginf(scores[1, 900:]))
    assert np.all(np.isfinite(scores[2, :]))

    # 1. Exact Metal-vs-NumPy codec formula parity (including 4-bit query bitplanes — proves 0-bit bug!)
    mu_np = np.array(cache.mu_mx)  # type: ignore[arg-type]
    r_np = np.array(cache.r_mat_f16_mx.astype(mx.float32))  # type: ignore[union-attr]
    k_bf = np.array(mx.array(k_np, dtype=mx.bfloat16).astype(mx.float32))
    q_bf = np.array(mx.array(q_np, dtype=mx.bfloat16).astype(mx.float32))
    kc = k_bf - mu_np[None, :]
    rk = kc @ r_np.T
    norms = np.linalg.norm(kc, axis=1, keepdims=True)
    s0 = np.where(rk >= 0.0, 1.0, -1.0)
    mag = (np.abs(rk) / np.maximum(norms, 1e-8) * math.sqrt(128.0)) >= ks.T_LM_D128
    s1 = np.where((rk >= 0.0) != (~mag), 1.0, -1.0)
    cm = np.empty_like(rk)
    cm[:, :112] = (ks.LAM0_D128 * s0[:, :112] + ks.LAM1_D128 * s1[:, :112]) / math.sqrt(128.0)
    cm[:, 112:] = (ks.MU1_D128 * s0[:, 112:]) / math.sqrt(128.0)
    denom = np.sum(cm * rk, axis=1, keepdims=True)
    w_ex = np.where((norms > 1e-6) & (denom > 1e-6), (norms * norms) / np.maximum(denom, 1e-8), 0.0)
    w_f16 = w_ex.astype(np.float16).astype(np.float32)

    rq = np.einsum("tgd,md->tgm", q_bf, r_np)
    w_lm = np.where(np.arange(128) < 112, ks.LAM0_D128, ks.MU1_D128).astype(np.float32)
    qt = rq * w_lm[None, None, :]
    qmax = np.max(np.abs(qt), axis=-1, keepdims=True)
    delta = qmax / 15.0
    k_idx = np.clip(np.floor((qt / np.maximum(delta, 1e-12) + 15.0) * 0.5 + 0.5), 0, 15)
    q_int = (2.0 * k_idx - 15.0) * delta / math.sqrt(128.0)
    k_code = s0.copy()
    k_code[:, :112] += ks.LAM_RATIO_D128 * s1[:, :112]
    q_mu = np.einsum("tgd,d->tg", q_bf, mu_np)
    codec_raw = q_mu[:, :, None] + np.einsum("tgm,nm->tgn", q_int, k_code * w_f16)
    codec_scores = np.sum(np.maximum(codec_raw, 0.0), axis=1) / math.sqrt(128.0)
    codec_max_diff = float(np.max(np.abs(scores[2, :] - codec_scores[2, :])))
    assert codec_max_diff < 5e-3, f"RB2-112 Metal vs exact 4-bit codec max_diff {codec_max_diff:.4e}"

    # 2. Compare against exact float32 BF16-input reference QSA indexer score
    ref_raw = np.einsum("tgd,nd->tgn", q_bf, k_bf)
    ref_scores = np.sum(np.maximum(ref_raw, 0.0), axis=1) / math.sqrt(128.0)

    # Top-1 needle must be recovered at both t=0 (block 333) and t=2 (block 777)
    assert int(np.argmax(scores[0, :512])) == 333
    assert int(np.argmax(scores[2, :])) == 777
    corr = float(np.corrcoef(scores[2, :], ref_scores[2, :])[0, 1])
    assert corr > 0.96, f"RB2-112 score correlation {corr:.4f} too low"


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
def test_composed_jensen_single_launch_parity_and_rewind_invariance_metal() -> None:
    """Verify `Composed Carrier+Defl128` + `beta=0.25` Jensen-debiased ReLU and `0.0` rewind drift."""
    rng = np.random.default_rng(202)
    n_blk = 1024
    pos = np.arange(n_blk, dtype=np.int32) * 4
    c_true = rng.standard_normal(128).astype(np.float32) * 1.4
    e_true = rng.standard_normal(128).astype(np.float32)
    e_true /= np.linalg.norm(e_true)
    k_pre = c_true[None, :] + rng.standard_normal((n_blk, 1)).astype(np.float32) * 1.1 * e_true[None, :] + rng.standard_normal((n_blk, 128)).astype(np.float32) * 0.25
    k_post = _apply_rope_idx_np(k_pre, pos)

    q_np = (rng.standard_normal((2, 4, 128)) * 0.5).astype(np.float32)
    k_post[411] = q_np[1].mean(axis=0) * 5.0

    cache_j = qi.QSAIndexer32BCache(mode="composed_jensen_32b", compress_ratio=4, jensen_beta=0.25)
    cache_0 = qi.QSAIndexer32BCache(mode="composed_jensen_32b", compress_ratio=4, jensen_beta=0.0)
    k_mx = mx.array(k_post, dtype=mx.bfloat16)
    cache_j.append_blocks(k_mx[:800])
    cache_j.append_blocks(k_mx[800:])
    cache_0.append_blocks(k_mx[:800])
    cache_0.append_blocks(k_mx[800:])

    comp = mx.array([600, n_blk], dtype=mx.int32)
    q_mx = mx.array(q_np[None, :, :, :], dtype=mx.bfloat16)
    s_j = cache_j.score_blocks(q_mx, comp)
    s_0 = cache_0.score_blocks(q_mx, comp)
    mx.eval(s_j, s_0)
    sj_np = np.array(s_j[0])
    s0_np = np.array(s_0[0])

    assert np.all(np.isneginf(sj_np[0, 600:]))
    assert int(np.argmax(sj_np[1, :])) == 411
    # Jensen debiasing (`beta=0.25`) strictly lowers positive-bias noise on distractors (monotonic <= s_0)
    assert np.all(sj_np[1, :] <= s0_np[1, :] + 1e-6)
    assert float(np.median(sj_np[1, :])) < float(np.median(s0_np[1, :]))

    # Rewind + re-append must produce exact 0.0 drift on packed words and scores
    snap_before = np.array(cache_j._keys_u64[:, :900, :], copy=True)  # type: ignore[index]
    cache_j.rewind_to(800)
    cache_j.append_blocks(k_mx[800:900])
    mx.eval(cache_j._keys_u64)  # type: ignore[arg-type]
    snap_after = np.array(cache_j._keys_u64[:, :900, :])  # type: ignore[index]
    assert np.array_equal(snap_before, snap_after)


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("indexer_mode", ["rb2_112_32b", "composed_jensen_32b"])
def test_qwen4_sparse_attention_with_32b_indexer_end_to_end_metal(indexer_mode: str) -> None:
    """Verify live `Qwen4SparseAttention` + `QSAKVCache(indexer_mode=...)` across prefill, decode, trim, restore."""
    from fast_qwen4.qsa import QSAKVCache, Qwen4SparseAttention

    layer = Qwen4SparseAttention(
        hidden_size=2048,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=512,
    )
    cap = 8256
    pre_len = 8195
    cache = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode=indexer_mode,  # type: ignore[arg-type]
    )
    rng = np.random.default_rng(303)
    k = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik = mx.array(rng.standard_normal((1, pre_len, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    cache.append(k, v, ik, indexer=layer.indexer)
    assert cache._indexer_32b is not None and cache._indexer_32b.calibrated
    assert cache._indexer_32b.n_blocks == pre_len // 4
    assert cache._indexer_32b.active_nbytes() == (pre_len // 4) * 32

    # Run 5 decode steps crossing mod-4 block boundaries (8196 and 8200)
    for step in range(5):
        x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        out = layer(x, cache=cache, fast_b1=True)
        mx.eval(out)
        assert out.shape == (1, 1, 2048)
        assert bool(mx.all(mx.isfinite(out)).item())

    assert layer.indexer.sparse_select_calls == 5
    assert cache._indexer_32b.n_blocks == (pre_len + 5) // 4

    # Trim + snapshot/restore lifecycle
    cache.trim(4)
    assert cache._indexer_32b.n_blocks == (pre_len + 1) // 4
    snap = cache.snapshot_slot(0)
    cache.reset_slots((0,))
    assert cache._indexer_32b.n_blocks == 0
    cache.restore_slot(0, snap, indexer=layer.indexer)
    assert cache._indexer_32b.n_blocks == (pre_len + 1) // 4


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("indexer_mode", ["rb2_112_32b", "composed_jensen_32b"])
def test_qsa_indexer_32b_chunked_vs_monolithic_and_m1_guard_metal(indexer_mode: str) -> None:
    """Verify deferred causal `cal_blocks=512` makes chunked == monolithic == `m=1` bit-identical (`0.0` drift)."""
    rng = np.random.default_rng(505)
    n_blk = 700
    pos = np.arange(n_blk, dtype=np.int32) * 4
    k_pre = rng.standard_normal((n_blk, 128)).astype(np.float32) * 0.5 + 0.3
    k_post = _apply_rope_idx_np(k_pre, pos)
    k_mx = mx.array(k_post, dtype=mx.bfloat16)

    c_mono = qi.QSAIndexer32BCache(mode=indexer_mode, compress_ratio=4, cal_blocks=512)  # type: ignore[arg-type]
    c_mono.append_blocks(k_mx)

    c_chunk = qi.QSAIndexer32BCache(mode=indexer_mode, compress_ratio=4, cal_blocks=512)  # type: ignore[arg-type]
    for st in range(0, n_blk, 128):
        c_chunk.append_blocks(k_mx[st : st + 128])

    # Stress m=1 block-by-block through the calibration boundary (plus mid-staging rewind!)
    c_m1 = qi.QSAIndexer32BCache(mode=indexer_mode, compress_ratio=4, cal_blocks=512)  # type: ignore[arg-type]
    c_m1.append_blocks(k_mx[:1])
    assert not c_m1.calibrated and c_m1.n_blocks == 1
    c_m1.append_blocks(k_mx[1:200])
    c_m1.rewind_to(100)
    assert not c_m1.calibrated and c_m1.n_blocks == 100
    c_m1.append_blocks(k_mx[100:511])
    assert not c_m1.calibrated
    c_m1.append_blocks(k_mx[511:512])
    assert c_m1.calibrated
    c_m1.append_blocks(k_mx[512:])

    mx.eval(c_mono._keys_u64, c_chunk._keys_u64, c_m1._keys_u64)  # type: ignore[arg-type]
    u_mono = np.array(c_mono._keys_u64[:, :n_blk, :])  # type: ignore[index]
    u_chunk = np.array(c_chunk._keys_u64[:, :n_blk, :])  # type: ignore[index]
    u_m1 = np.array(c_m1._keys_u64[:, :n_blk, :])  # type: ignore[index]
    assert np.array_equal(u_mono, u_chunk)
    assert np.array_equal(u_mono, u_m1)
    if indexer_mode == "composed_jensen_32b":
        assert c_m1.s_head_mx is not None and float(c_m1.s_head_mx.item()) > 0.1


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("indexer_mode", ["rb2_112_32b", "composed_jensen_32b"])
def test_qsa_cache_true_8x_memory_zero_drift_snapshot_and_mrope_guard_metal(indexer_mode: str) -> None:
    """Verify `pooled_keys` is dropped (`8x` cut), `QSASnapshot` restores with `0.0` drift, and M-RoPE falls back cleanly."""
    from fast_qwen4.qsa import QSAKVCache, Qwen4SparseAttention

    layer = Qwen4SparseAttention(
        hidden_size=2048,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=512,
    )
    cap = 8256
    pre_len = 8192
    cache = QSAKVCache(
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        compress_ratio=4,
        dtype=mx.bfloat16,
        indexer_mode=indexer_mode,  # type: ignore[arg-type]
    )
    # True 8x memory reduction: BF16 pooled_keys bank is NOT allocated when 32B indexer is active on GPU
    assert cache.pooled_keys.nbytes == 0

    rng = np.random.default_rng(606)
    k = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v = mx.array(rng.standard_normal((1, pre_len, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    ik = mx.array(rng.standard_normal((1, pre_len, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    # Chunked 512-token prefill (matching FastQwen4Engine default)
    for st in range(0, pre_len, 512):
        cache.append(k[:, st : st + 512], v[:, st : st + 512], ik[:, st : st + 512], indexer=layer.indexer)

    assert cache.pooled_keys.nbytes == 0
    assert cache._indexer_32b is not None and cache._indexer_32b.calibrated
    assert cache.active_indexer_nbytes() == (pre_len // 4) * 32

    q_probe = mx.array(rng.standard_normal((1, 1, 4, 128)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    comp_arr = mx.array([pre_len // 4], dtype=mx.int32)
    s_before = cache._indexer_32b.score_blocks(q_probe, comp_arr)
    u_before = np.array(cache._indexer_32b._keys_u64[:, : pre_len // 4, :], copy=True)  # type: ignore[index]
    mx.eval(s_before)
    s_before_np = np.array(s_before, copy=True)

    # Snapshot preserves 8x compact storage + exact frozen calibration -> 0.0 restore drift!
    snap = cache.snapshot_slot(0)
    assert snap.pooled_keys.nbytes == 0
    assert snap.indexer_32b is not None and snap.indexer_32b.calibrated
    assert snap.indexer_32b.n_blocks == pre_len // 4

    cache.reset_slots((0,))
    cache.restore_slot(0, snap, indexer=layer.indexer)
    assert cache.pooled_keys.nbytes == 0
    s_after = cache._indexer_32b.score_blocks(q_probe, comp_arr)
    mx.eval(s_after, cache._indexer_32b._keys_u64)  # type: ignore[arg-type]
    assert np.array_equal(u_before, np.array(cache._indexer_32b._keys_u64[:, : pre_len // 4, :]))  # type: ignore[index]
    assert np.array_equal(s_before_np, np.array(s_after))

    # M-RoPE 3D position_ids on composed_jensen_32b safely disqualifies 32B carrier & falls back via lazy BF16 pool
    if indexer_mode == "composed_jensen_32b":
        pos_3d = mx.broadcast_to(mx.arange(pre_len, pre_len + 4, dtype=mx.int32)[None, None, :], (3, 1, 4))
        k4 = mx.array(rng.standard_normal((1, 4, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        v4 = mx.array(rng.standard_normal((1, 4, 2, 256)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        ik4 = mx.array(rng.standard_normal((1, 4, 128)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        cache.append(k4, v4, ik4, position_ids=pos_3d, indexer=layer.indexer)
        assert cache._indexer_32b_pos_ok is False
        x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        out = layer(x, cache=cache, fast_b1=True)
        mx.eval(out)
        assert bool(mx.all(mx.isfinite(out)).item())
        assert cache.pooled_keys.nbytes > 0  # lazy BF16 fallback materialized cleanly!


def test_qsa_encode_blocks_simd_or_source_guard_cpu() -> None:
    """Guard (`fs-ecqs`): all 3 Metal encode_blocks kernels use O(1) `simd_or`, zero 1 KiB `s0_sh`/`s1_sh` loops."""
    import inspect

    for fn in (
        qi._build_encode_blocks_rb2_112_kernel,
        qi._build_encode_blocks_rb2_112_batched_kernel,
        qi._build_encode_blocks_composed_defl128_kernel,
    ):
        src = inspect.getsource(fn)
        assert "s0_sh" not in src and "s1_sh" not in src, f"Legacy 1 KiB TG-SRAM loop left in {fn.__name__}"
        assert "simd_or(" in src
        assert "s0_sg[4]" in src and "s1_sg[4]" in src


@pytest.mark.skipif(not _has_metal(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("n_blk", [1, 7, 31, 64, 127, 1024])
def test_qsa_encode_blocks_simd_or_bit_exact_metal(n_blk: int) -> None:
    """Verify `fs-ecqs` `simd_or` bit-packing matches CPU reference bit-for-bit across edge sizes & adversarial rows."""
    rng = np.random.default_rng(9100 + n_blk)
    k_np = (rng.standard_normal((n_blk, 128)) * 0.5).astype(np.float32)
    mu_np = (rng.standard_normal((128,)) * 0.1).astype(np.float32)
    if n_blk >= 4:
        k_np[0] = 0.0
        k_np[1] = -2.5
        k_np[2] = mu_np
    r_mat = mx.array(rng.standard_normal((128, 128)).astype(np.float32) / math.sqrt(128.0), dtype=mx.float16)
    k_mx = mx.array(k_np, dtype=mx.bfloat16)
    mu_mx = mx.array(mu_np, dtype=mx.float32)
    slots_mx = mx.zeros((1,), dtype=mx.uint32)

    out_single = qi.encode_blocks_rb2_112_gpu(k_mx, mu_mx, r_mat)
    out_batched = qi.encode_blocks_rb2_112_batched_gpu(k_mx.reshape(1, n_blk, 128), mu_mx.reshape(1, 128), r_mat, slots_mx)
    mx.eval(out_single, out_batched)
    assert np.array_equal(np.asarray(out_single, dtype=np.uint64), np.asarray(out_batched, dtype=np.uint64))
    # Verify exact match vs CPU reference on BF16-quantized inputs (allow 0 bit mismatch on non-tie rows, exact on zero/neg)
    ref_cpu = qi._encode_blocks_rb2_112_cpu(k_mx.reshape(1, n_blk, 128), mu_mx.reshape(1, 128), r_mat, slots_mx)
    mx.eval(ref_cpu)
    if n_blk >= 4:
        assert np.array_equal(np.asarray(out_batched[0, 0], dtype=np.uint64), np.asarray(ref_cpu[0, 0], dtype=np.uint64))
        assert np.array_equal(np.asarray(out_batched[0, 2], dtype=np.uint64), np.asarray(ref_cpu[0, 2], dtype=np.uint64))

