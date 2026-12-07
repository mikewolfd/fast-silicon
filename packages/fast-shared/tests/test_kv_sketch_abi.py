"""ABI & invariant tests for `fast_shared.kv_sketch` (`fs-yuek`, `fs-ka8h`, `fs-am7h`, `fs-f7zm [S2]`)."""

from __future__ import annotations

import math
import os

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import kv_sketch as ks


def _ref_sparse_sdpa_np(
    q: np.ndarray,
    k_4d: np.ndarray,
    v_4d: np.ndarray,
    surv: np.ndarray,
    *,
    layout: str,
    slot_id: int,
) -> np.ndarray:
    h_q, d = q.shape
    h_kv = k_4d.shape[2] if layout == "th" else k_4d.shape[1]
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(float(d))
    out = np.zeros((h_q, d), dtype=np.float64)
    for qh in range(h_q):
        kvh = qh // gqa
        sh = 0 if surv.shape[0] == 1 else (qh if surv.shape[0] == h_q else kvh)
        idxs = surv[sh]
        valid = idxs >= 0
        if not np.any(valid):
            continue
        v_idx = idxs[valid]
        if layout == "th":
            ks_v = k_4d[slot_id, v_idx, kvh, :].astype(np.float64)
            vs_v = v_4d[slot_id, v_idx, kvh, :].astype(np.float64)
        else:
            ks_v = k_4d[slot_id, kvh, v_idx, :].astype(np.float64)
            vs_v = v_4d[slot_id, kvh, v_idx, :].astype(np.float64)
        logits = (ks_v @ q[qh].astype(np.float64)) * scale
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        out[qh] = probs @ vs_v
    return out.astype(np.float32)


def test_solve_query_weighted_e0_star_beats_fixed_axes_cpu() -> None:
    """Pure-CPU test for `fs-f7zm [S2]` query-weighted optimal deflation axis."""
    rng = np.random.default_rng(7)
    d = 128
    # Construct misaligned Sigma_Q and Sigma_K where fixed PC1_K is orthogonal to queries!
    u_q = np.zeros(d, dtype=np.float64)
    u_q[0] = 1.0
    u_k = np.zeros(d, dtype=np.float64)
    u_k[1] = 1.0
    u_shared = np.zeros(d, dtype=np.float64)
    u_shared[2] = 1.0

    q = rng.standard_normal((512, d)) * 0.25 + rng.standard_normal((512, 1)) * 2.5 * u_q + rng.standard_normal((512, 1)) * 2.0 * u_shared
    k = rng.standard_normal((1024, d)) * 0.25 + rng.standard_normal((1024, 1)) * 2.6 * u_k + rng.standard_normal((1024, 1)) * 2.0 * u_shared
    mu_hint = u_k.astype(np.float32)

    e_star = ks.solve_query_weighted_e0_star(q.astype(np.float32), k.astype(np.float32), mu_hint=mu_hint)
    assert e_star.shape == (d,) and abs(float(np.linalg.norm(e_star)) - 1.0) < 1e-5

    sq = (q.T @ q) / len(q)
    sk = (k.T @ k) / len(k)

    def j_val(v: np.ndarray) -> float:
        v64 = v.astype(np.float64)
        return float((np.trace(sq) - v64 @ sq @ v64) * (np.trace(sk) - v64 @ sk @ v64))

    assert abs(float(e_star[2])) > 0.98, f"Expected solver to lock onto shared axis u_shared, got {e_star[:4]}"
    assert j_val(e_star) < j_val(u_k)
    assert j_val(e_star) < j_val(u_q)


def test_rope_profile_llama31_wavelength_scaling_cpu() -> None:
    inv = ks.ROPE_LLAMA31_D128.inv_freq_f64()
    assert inv.shape == (64,)
    assert np.all(np.isfinite(inv)) and np.all(np.diff(inv) < 0)
    # High-freq pair 0 unchanged (1.0); low-freq pair 63 scaled down by factor 8.0
    assert abs(inv[0] - 1.0) < 1e-12
    raw_last = 1.0 / (500_000.0 ** (126.0 / 128.0))
    assert abs(inv[63] - raw_last / 8.0) < 1e-12
    assert 18 <= ks.ROPE_LLAMA31_D128.default_p_split(1) <= 30


def test_kill_switch_env_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    assert ks.zero_copy_gather_disabled() is True
    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "0")
    assert ks.zero_copy_gather_disabled() is False


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_sparse_gather_4d_layouts_and_qsa_blocks_metal() -> None:
    rng = np.random.default_rng(101)
    # 1. Generic TH/HT 4D gather across D=128/256, multi-slot, -1 masked tail & all-masked row
    for layout, d, h_q, h_kv, b_slots, slot_id, surv_rows, top_k in [
        ("th", 256, 16, 2, 2, 1, 1, 512),
        ("ht", 256, 16, 4, 2, 1, 4, 512),
        ("ht", 128, 32, 8, 2, 0, 8, 256),
    ]:
        l_cap = 2048
        q_np = rng.standard_normal((h_q, d)).astype(np.float32) * 0.5
        shape = (b_slots, l_cap, h_kv, d) if layout == "th" else (b_slots, h_kv, l_cap, d)
        k_np = rng.standard_normal(shape).astype(np.float32) * 0.5
        v_np = rng.standard_normal(shape).astype(np.float32) * 0.5
        surv_np = rng.integers(0, l_cap, size=(surv_rows, top_k), dtype=np.int32)
        surv_np[:, -19:] = -1
        if surv_rows > 1:
            surv_np[-1, :] = -1

        q_mx = mx.array(q_np, dtype=mx.bfloat16)
        k_mx = mx.array(k_np, dtype=mx.bfloat16)
        v_mx = mx.array(v_np, dtype=mx.bfloat16)
        s_mx = mx.array(surv_np, dtype=mx.int32)
        assert ks.can_use_sparse_gather_4d(q_mx, k_mx, v_mx, s_mx, layout=layout)
        got_mx = ks.sparse_gather_sdpa_4d_metal(q_mx, k_mx, v_mx, s_mx, layout=layout, slot_id=slot_id, num_splits=4)
        mx.eval(got_mx)
        got = np.array(got_mx.astype(mx.float32))
        ref = _ref_sparse_sdpa_np(
            np.array(q_mx.astype(mx.float32)),
            np.array(k_mx.astype(mx.float32)),
            np.array(v_mx.astype(mx.float32)),
            surv_np,
            layout=layout,
            slot_id=slot_id,
        )
        assert float(np.max(np.abs(got - ref))) <= 1.2e-2

    # 2. Block-native QSA 4D gather across key_len%4 in 0..3, multi-slot & left padding!
    b_slots, l_cap, h_q, h_kv, d = 2, 4096, 16, 2, 256
    q_mx = mx.array(rng.standard_normal((h_q, d)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    k_mx = mx.array(rng.standard_normal((b_slots, l_cap, h_kv, d)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    v_mx = mx.array(rng.standard_normal((b_slots, l_cap, h_kv, d)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    for pad_off in (0, 7):
        for rem in (0, 1, 2, 3):
            complete = 600
            tail_start = pad_off + complete * 4
            key_len = tail_start + rem
            blks = rng.choice(complete, size=(512,), replace=False).astype(np.int32)
            blks[-5:] = -1  # invalid block sentinel
            got_mx = ks.sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                q_mx,
                k_mx,
                v_mx,
                mx.array(blks, dtype=mx.int32),
                tail_start=tail_start,
                key_len=key_len,
                ratio=4,
                slot_id=1,
                pad_offset=pad_off,
                num_splits=8,
            )
            mx.eval(got_mx)
            valid_toks = [pad_off + int(b) * 4 + r for b in blks if b >= 0 for r in range(4)]
            valid_toks.extend(range(tail_start, key_len))
            surv_ref = np.array([valid_toks], dtype=np.int32)
            ref = _ref_sparse_sdpa_np(
                np.array(q_mx.astype(mx.float32)),
                np.array(k_mx.astype(mx.float32)),
                np.array(v_mx.astype(mx.float32)),
                surv_ref,
                layout="th",
                slot_id=1,
            )
            assert float(np.max(np.abs(np.array(got_mx.astype(mx.float32)) - ref))) <= 1.2e-2


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_sketch_cache_hist11_needle_and_dynamic_invariance_metal() -> None:
    rng = np.random.default_rng(202)
    h_q, h_kv, d, l_pref, l_total = 16, 4, 256, 2048, 16387
    c_true = rng.standard_normal((h_kv, d)).astype(np.float32) * 1.5
    k_pre = c_true[:, None, :] + rng.standard_normal((h_kv, l_total, d)).astype(np.float32) * 0.4
    cache = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512)
    pos_all = np.arange(l_total, dtype=np.uint32)
    inv = ks.ROPE_QWEN35_D256.inv_freq_f64()
    ang = pos_all.astype(np.float64)[:, None] * inv[None, :]
    c_t, s_t = np.cos(ang).astype(np.float32)[None, :, :], np.sin(ang).astype(np.float32)[None, :, :]
    k_post = k_pre.copy()
    k_post[:, :, :32] = k_pre[:, :, :32] * c_t - k_pre[:, :, 32:64] * s_t
    k_post[:, :, 32:64] = k_pre[:, :, 32:64] * c_t + k_pre[:, :, :32] * s_t

    q_needle = rng.standard_normal((h_q, d)).astype(np.float32)
    q_needle /= np.linalg.norm(q_needle, axis=1, keepdims=True)
    needle_start, needle_len = 7700, 64
    for h in range(h_kv):
        k_post[h, needle_start : needle_start + needle_len, :] += 14.0 * q_needle[h * 4][None, :]

    cache.append_prefill(k_pre[:, :l_pref, :], k_post[:, :l_pref, :], q_prefill_np=q_needle[:, None, :])
    snap = cache.prefix_snapshot()
    cache.append_decode(k_post[:, l_pref:, :])
    assert cache.active_nbytes() == h_kv * l_total * 32

    q_mx = mx.array(q_needle, dtype=mx.float32)
    surv = np.array(cache.shortlist(q_mx, k_total=512))
    needle_set = set(range(needle_start, needle_start + needle_len))
    for h in range(h_kv):
        assert needle_set.issubset(set(surv[h].tolist()))

    # Prefix restore + speculative rollback bit-exact keys_u64
    cache2 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512)
    cache2.prefix_restore(snap)
    cache2.append_decode(k_post[:, l_pref:, :])
    cache2.append_decode(rng.standard_normal((h_kv, 64, d)).astype(np.float32))
    cache2.rewind_to(l_total)
    mx.eval(cache._keys_u64, cache2._keys_u64)
    assert np.array_equal(
        np.array(cache._keys_u64[:, :l_total, :]),
        np.array(cache2._keys_u64[:, :l_total, :]),
    )


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_llama64_full_rope_spectral_split_parity_metal() -> None:
    """Verify `fs-am7h` 64-pair full-RoPE `spectral_split` matches FP64 trig <= 2e-5 at odd L=16387."""
    rng = np.random.default_rng(303)
    h_q, h_kv, l_len = 16, 4, 16387
    q_2d = rng.standard_normal((h_q, 128)).astype(np.float32)
    mus = rng.standard_normal((h_kv, 128)).astype(np.float32) * 0.2
    e0s = rng.standard_normal((h_kv, 128)).astype(np.float32)
    e0s /= np.linalg.norm(e0s, axis=1, keepdims=True)
    s_heads = np.full((h_kv,), 0.25, dtype=np.float32)
    r_eff = rng.standard_normal((h_kv, 127, 128)).astype(np.float32) * 0.08
    c_pre = rng.standard_normal((h_kv, 128)).astype(np.float32) * 0.5
    keys_u64 = mx.zeros((h_kv, l_len, 4), dtype=mx.uint64)

    qp, qm, qab = ks.q_composed_defl128_llama64_prep_metal(
        mx.array(q_2d), mx.array(mus), mx.array(e0s), mx.array(s_heads),
        mx.array(r_eff, dtype=mx.float16), mx.array(c_pre),
    )
    got_mx = ks.score_composed_defl128_llama64_metal(qp, qm, qab, keys_u64, start_idx=16, out_len=l_len - 144, pos_offset=16)
    pos_mx = mx.arange(16, l_len - 128, dtype=mx.uint32)
    got_pos = ks.score_composed_defl128_llama64_metal(
        qp, qm, qab, keys_u64, start_idx=16, out_len=l_len - 144, pos_offset=16, positions=pos_mx
    )
    mx.eval(got_mx, got_pos)
    diff = float(np.max(np.abs(np.array(got_mx) - np.array(got_pos))))
    assert diff <= 2e-5, f"64-pair spectral_split vs exact positions drift {diff:.3e} > 2e-5"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_encode_keys_defl240_gpu_matches_numpy_and_shortlist_metal() -> None:
    """Verify zero-CPU-sync `encode_keys_defl240_32b_gpu` & `append_decode_mx` match CPU encoder and rewind cleanly."""
    rng = np.random.default_rng(404)
    h_kv, h_q, d = 2, 8, 256
    l_pref, l_dec = 1024, 131
    l_tot = l_pref + l_dec

    c_pre = rng.standard_normal((h_kv, d)).astype(np.float32) * 1.4
    e_true = rng.standard_normal((h_kv, d)).astype(np.float32)
    e_true /= np.linalg.norm(e_true, axis=1, keepdims=True)
    k_pre = (
        c_pre[:, None, :]
        + rng.standard_normal((h_kv, l_tot, 1)).astype(np.float32) * 0.8 * e_true[:, None, :]
        + rng.standard_normal((h_kv, l_tot, d)).astype(np.float32) * 0.25
    )

    cache_cpu = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512)
    k_post = cache_cpu._apply_rope_np(c_pre, np.arange(l_tot, dtype=np.uint32)) + (k_pre - c_pre[:, None, :])
    k_bf16 = np.array(mx.array(k_post, dtype=mx.bfloat16).astype(mx.float32))

    # Calibrate CPU & GPU caches identically on prefill, then append decode via CPU vs zero-sync GPU
    cache_gpu = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512)
    cache_cpu.append_prefill(None, k_bf16[:, :l_pref, :])
    cache_gpu.append_prefill_mx(mx.array(k_post[:, :l_pref, :], dtype=mx.bfloat16))
    cache_cpu.append_decode(k_bf16[:, l_pref:, :])
    cache_gpu.append_decode_mx(mx.array(k_post[:, l_pref:, :], dtype=mx.bfloat16))
    mx.eval(cache_cpu._keys_u64, cache_gpu._keys_u64)  # type: ignore[arg-type]

    u_cpu = np.array(cache_cpu._keys_u64[:, :l_tot, :])  # type: ignore[index]
    u_gpu = np.array(cache_gpu._keys_u64[:, :l_tot, :])  # type: ignore[index]

    # Compare decoded sign-bit Hamming agreement and FP8 (a_j, w_j) LUT values
    mask48 = np.uint64(0x0000FFFFFFFFFFFF)
    bit_diffs = 0
    for w_i in range(4):
        xor_w = (u_cpu[:, :, w_i] ^ u_gpu[:, :, w_i]) & (mask48 if w_i == 3 else np.uint64(0xFFFFFFFFFFFFFFFF))
        bit_diffs += int(sum(int(v).bit_count() for v in xor_w.ravel()))
    bit_err_rate = bit_diffs / float(h_kv * l_tot * 240)
    assert bit_err_rate < 5e-4, f"GPU vs CPU Defl240 sign-bit error rate {bit_err_rate:.4e} >= 5e-4"

    a_cpu = ks.FP8_E4M3_LUT[(u_cpu[:, :, 3] >> np.uint64(48)) & np.uint64(0xFF)]
    a_gpu = ks.FP8_E4M3_LUT[(u_gpu[:, :, 3] >> np.uint64(48)) & np.uint64(0xFF)]
    w_cpu = ks.UFP8_E4M4_LUT[(u_cpu[:, :, 3] >> np.uint64(56)) & np.uint64(0xFF)]
    w_gpu = ks.UFP8_E4M4_LUT[(u_gpu[:, :, 3] >> np.uint64(56)) & np.uint64(0xFF)]
    assert float(np.max(np.abs(a_cpu - a_gpu))) / max(float(np.max(np.abs(a_cpu))), 1.0) < 0.05
    assert float(np.max(np.abs(w_cpu - w_gpu))) / max(float(np.max(np.abs(w_cpu))), 1.0) < 0.05

    # GPU rewind + re-append is bit-for-bit identical (0.0 drift)
    snap_before = u_gpu.copy()
    cache_gpu.rewind_to(l_pref)
    cache_gpu.append_decode_mx(mx.array(k_post[:, l_pref:, :], dtype=mx.bfloat16))
    mx.eval(cache_gpu._keys_u64)  # type: ignore[arg-type]
    assert np.array_equal(snap_before, np.array(cache_gpu._keys_u64[:, :l_tot, :]))  # type: ignore[index]

    # Shortlist parity on random query
    q_mx = mx.array(rng.standard_normal((h_q, d)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    s_cpu = np.array(cache_cpu.shortlist(q_mx, k_total=512))
    s_gpu = np.array(cache_gpu.shortlist(q_mx, k_total=512))
    for h in range(h_kv):
        overlap = len(set(s_cpu[h].tolist()) & set(s_gpu[h].tolist())) / 512.0
        assert overlap > 0.99, f"GPU vs CPU shortlist overlap {overlap:.4f} <= 0.99"


def test_fast_shared_lazy_exports_kv_sketch_and_qsa_indexer_32b_cpu() -> None:
    """Verify `fast_shared` top-level lazy exports cover `.kv_sketch` and `.qsa_indexer_32b` (`fs-fh2r`)."""
    import fast_shared
    from fast_shared import qsa_indexer_32b as qi

    expected_ks = (
        "RoPEProfile",
        "ROPE_QWEN35_D256",
        "ROPE_QWEN4_D256",
        "ROPE_LLAMA31_D128",
        "SketchKVCache",
        "encode_keys_defl240_32b_gpu",
        "encode_keys_defl240_32b_np",
        "hist11_exact_shortlist_defl240",
        "solve_query_weighted_e0_star",
        "can_use_qsa_zero_copy_block_gather",
        "can_use_qsa_zero_copy_block_gather_batched",
        "sparse_gather_sdpa_4d_metal",
        "sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal",
        "sparse_gather_sdpa_4d_th_qsa_blocks_metal",
        "splitk_reduce_metal",
    )
    expected_qi = (
        "IndexerMode32B",
        "QSAIndexer32BCache",
        "QSAIndexer32BSnapshot",
        "ROPE_QWEN4_INDEXER_D128",
        "encode_blocks_rb2_112_gpu",
        "encode_blocks_composed_defl128_gpu",
        "indexer_rb2_112_single_launch_metal",
        "indexer_composed_single_launch_metal",
    )
    all_set = set(fast_shared.__all__)
    for sym in expected_ks:
        assert sym in all_set
        assert getattr(fast_shared, sym) is getattr(ks, sym)
    for sym in expected_qi:
        assert sym in all_set
        assert getattr(fast_shared, sym) is getattr(qi, sym)


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
@pytest.mark.parametrize("gqa_ratio", [2, 4, 8])
def test_hist11_float4_soa_gqa_variants_and_zero_sync_decode_metal(
    monkeypatch: pytest.MonkeyPatch, gqa_ratio: int
) -> None:
    """Verify `float4` SoA (`GQA=4,8`) & fallback (`GQA=2`) `Hist11Exact` match exact `positions` and do 0 `np.array()` syncs on decode."""
    rng = np.random.default_rng(505 + gqa_ratio)
    h_kv, d = 2, 256
    h_q = h_kv * gqa_ratio
    l_pref, l_dec = 1024, 3075  # total odd L = 4099
    l_tot = l_pref + l_dec

    c_pre = rng.standard_normal((h_kv, d)).astype(np.float32) * 1.2
    k_pre = c_pre[:, None, :] + rng.standard_normal((h_kv, l_tot, d)).astype(np.float32) * 0.35
    cache = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512)
    k_post = cache._apply_rope_np(c_pre, np.arange(l_tot, dtype=np.uint32)) + (k_pre - c_pre[:, None, :])

    q_np = rng.standard_normal((h_q, d)).astype(np.float32)
    q_np /= np.linalg.norm(q_np, axis=1, keepdims=True)
    # Plant distinct needles across different heads inside each GQA group to stress GQA max-reduction
    needles = [1500, 2701]
    for h in range(h_kv):
        k_post[h, needles[0], :] += 12.0 * q_np[h * gqa_ratio]
        k_post[h, needles[1], :] += 12.0 * q_np[(h + 1) * gqa_ratio - 1]

    cache.append_prefill_mx(mx.array(k_post[:, :l_pref, :], dtype=mx.bfloat16))
    cache.append_decode_mx(mx.array(k_post[:, l_pref : l_tot - 1, :], dtype=mx.bfloat16))

    # Assert strictly ZERO np.array() GPU->CPU syncs on decode append!
    k_last_mx = mx.array(k_post[:, l_tot - 1 : l_tot, :], dtype=mx.bfloat16)
    mx.eval(k_last_mx)
    orig_np_array = np.array

    def _forbid_np_array(*args: object, **kwargs: object) -> object:
        raise AssertionError("np.array() must not be called during GPU decode append")

    monkeypatch.setattr(np, "array", _forbid_np_array)
    try:
        cache.append_decode_mx(k_last_mx)
    finally:
        monkeypatch.setattr(np, "array", orig_np_array)

    q_mx = mx.array(q_np, dtype=mx.bfloat16)
    surv_split = cache.shortlist(q_mx, k_total=512)
    pos_mid = mx.arange(cache.n_sinks, l_tot - cache.n_local, dtype=mx.uint32)
    assert cache._keys_u64 is not None and cache.mus_mx is not None and cache.e0s_mx is not None
    assert cache.s_heads_mx is not None and cache.r_eff_f16_mx is not None and cache.c_pre_mx is not None
    surv_pos = ks.hist11_exact_shortlist_defl240(
        q_mx,
        cache.mus_mx,
        cache.e0s_mx,
        cache.s_heads_mx,
        cache.r_eff_f16_mx,
        cache.c_pre_mx,
        cache._keys_u64,
        seq_len=l_tot,
        k_total=512,
        n_sinks=cache.n_sinks,
        n_local=cache.n_local,
        profile=cache.profile,
        positions=pos_mid,
    )
    mx.eval(surv_split, surv_pos)
    s_split = np.array(surv_split)
    s_pos = np.array(surv_pos)
    assert s_split.shape == (h_kv, 512)
    for h in range(h_kv):
        set_split = set(s_split[h].tolist())
        set_pos = set(s_pos[h].tolist())
        for needle in needles:
            assert needle in set_split, f"Needle {needle} missing for GQA={gqa_ratio}, kv_h={h}"
        overlap = len(set_split & set_pos) / 512.0
        assert overlap >= 0.996, f"spectral_split float4 vs positions overlap {overlap:.4f} < 0.996 (GQA={gqa_ratio})"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_sketch_cache_deferred_causal_chunk_invariance_and_e0star_metal() -> None:
    """Verify `SketchKVCache(cal_tokens=2048).append_mx` gives `0.0` chunked==monolithic drift + `[S2]` `e0*`."""
    rng = np.random.default_rng(707)
    h_kv, h_q, d = 2, 8, 256
    l_tot = 2560
    c_pre = rng.standard_normal((h_kv, d)).astype(np.float32) * 1.2
    k_pre = c_pre[:, None, :] + rng.standard_normal((h_kv, l_tot, d)).astype(np.float32) * 0.35
    # Align queries strongly along axis 100 so query-weighted e0* diverges cleanly from naive mu_hat
    q_np = rng.standard_normal((h_q, l_tot, d)).astype(np.float32) * 0.2
    q_np[:, :, 100] += 3.0

    ref_cache = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512, cal_tokens=2048)
    k_post = ref_cache._apply_rope_np(c_pre, np.arange(l_tot, dtype=np.uint32)) + (k_pre - c_pre[:, None, :])
    k_mx = mx.array(k_post, dtype=mx.bfloat16)
    q_mx = mx.array(q_np, dtype=mx.bfloat16)

    # 1. Monolithic prefill (2560 tokens, capped strictly at causal [:2048])
    ref_cache.append_mx(k_mx, q_prefill_mx=q_mx)
    assert ref_cache.calibrated and ref_cache.offset == l_tot

    # 2. Chunked 512-token prefill
    c512 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512, cal_tokens=2048)
    for st in range(0, l_tot, 512):
        c512.append_mx(k_mx[:, st : st + 512, :], q_prefill_mx=q_mx[:, st : st + 512, :])
    assert c512.calibrated and c512.offset == l_tot

    # 3. Chunked 256-token prefill with mid-staging rewind
    c256 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, profile=ks.ROPE_QWEN35_D256, k_total=512, cal_tokens=2048)
    c256.append_mx(k_mx[:, :1024, :], q_prefill_mx=q_mx[:, :1024, :])
    assert not c256.calibrated and c256.offset == 1024
    c256.rewind_to(512)
    assert not c256.calibrated and c256.offset == 512
    for st in range(512, l_tot, 256):
        c256.append_mx(k_mx[:, st : st + 256, :], q_prefill_mx=q_mx[:, st : st + 256, :])
    assert c256.calibrated and c256.offset == l_tot

    mx.eval(ref_cache._keys_u64, c512._keys_u64, c256._keys_u64)  # type: ignore[arg-type]
    u_ref = np.array(ref_cache._keys_u64[:, :l_tot, :])  # type: ignore[index]
    assert np.array_equal(u_ref, np.array(c512._keys_u64[:, :l_tot, :]))  # type: ignore[index]
    assert np.array_equal(u_ref, np.array(c256._keys_u64[:, :l_tot, :]))  # type: ignore[index]
    # Verify [S2] query-weighted e0* locked onto query-aligned dim 100
    assert c512.e0s_np is not None
    assert float(np.mean(np.abs(c512.e0s_np[:, 100]))) > 0.70


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_batched_and_quantized_qsa_4d_zero_copy_gather_chaos_metal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-gsl7` batched (`B=4`) `BF16`/`Q8 g64`/`Q4-QuaRot g64` 4D QSA gather under chaos padding."""
    from fast_shared.kv_quant import get_hadamard_bank

    rng = np.random.default_rng(777)
    b_slots, cap, h_q, h_kv, d, n_blk, ratio = 4, 2400, 16, 2, 256, 512, 4
    slot_list = [3, 1, 0, 2]
    pad_list = [0, 7, 13, 3]
    rem_list = [0, 1, 2, 3]
    lens_list = [pad_list[i] + 2200 + rem_list[i] for i in range(4)]
    tails_list = [pad_list[i] + ((lens_list[i] - pad_list[i]) // ratio) * ratio for i in range(4)]

    q_mx = mx.array(rng.standard_normal((4, h_q, d)).astype(np.float32) * 0.35, dtype=mx.bfloat16)
    k_mx = mx.array(rng.standard_normal((b_slots, cap, h_kv, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    v_mx = mx.array(rng.standard_normal((b_slots, cap, h_kv, d)).astype(np.float32) * 0.25, dtype=mx.bfloat16)

    blks_np = np.empty((4, n_blk), dtype=np.int32)
    for b in range(4):
        comp = (lens_list[b] - pad_list[b]) // ratio
        picks = rng.choice(comp, size=n_blk, replace=False).astype(np.int32)
        if b == 2:
            picks[-17:] = -1
        blks_np[b] = picks

    blks_mx = mx.array(blks_np, dtype=mx.int32)
    s_mx = mx.array(slot_list, dtype=mx.int32)
    p_mx = mx.array(pad_list, dtype=mx.int32)
    ts_mx = mx.array(tails_list, dtype=mx.int32)
    kl_mx = mx.array(lens_list, dtype=mx.int32)

    def _ref(q_in: mx.array, k_in: mx.array, v_in: mx.array) -> np.ndarray:
        q_np = np.array(q_in.astype(mx.float32))  # guard: allow-fp32
        k_np = np.array(k_in.astype(mx.float32))  # guard: allow-fp32
        v_np = np.array(v_in.astype(mx.float32))  # guard: allow-fp32
        out = np.zeros((4, h_q, d), dtype=np.float32)
        gqa = h_q // h_kv
        sc = 1.0 / math.sqrt(float(d))
        for b in range(4):
            s = slot_list[b]
            pad = pad_list[b]
            toks = []
            for blk in blks_np[b]:
                if int(blk) >= 0:
                    toks.extend(range(pad + int(blk) * ratio, pad + (int(blk) + 1) * ratio))
            toks.extend(range(tails_list[b], lens_list[b]))
            idx = np.array(toks, dtype=np.int32)
            for qh in range(h_q):
                kh = qh // gqa
                logits = (k_np[s, idx, kh, :] @ q_np[b, qh, :]) * sc
                logits -= np.max(logits)
                w = np.exp(logits)
                w /= np.sum(w)
                out[b, qh] = w @ v_np[s, idx, kh, :]
        return out

    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)
    assert ks.can_use_qsa_zero_copy_block_gather_batched(q_mx, k_mx, v_mx, blks_mx, ratio=ratio)
    out_bf = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q_mx, k_mx, v_mx, blks_mx, s_mx, p_mx, ts_mx, kl_mx, bits=16, ratio=ratio
    )
    mx.eval(out_bf)  # guard: allow-eval
    assert float(np.max(np.abs(np.array(out_bf.astype(mx.float32)) - _ref(q_mx, k_mx, v_mx)))) <= 1.5e-2  # guard: allow-fp32

    k_q8 = tuple(mx.quantize(k_mx, group_size=64, bits=8))
    v_q8 = tuple(mx.quantize(v_mx, group_size=64, bits=8))
    assert ks.can_use_qsa_zero_copy_block_gather_batched(q_mx, k_q8, v_q8, blks_mx, ratio=ratio, group_size=64)
    assert not ks.can_use_qsa_zero_copy_block_gather_batched(q_mx, k_q8, v_q8, blks_mx, ratio=ratio, group_size=32)
    out_q8 = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q_mx, k_q8, v_q8, blks_mx, s_mx, p_mx, ts_mx, kl_mx, ratio=ratio
    )
    k_q8_dq = mx.dequantize(*k_q8, group_size=64, bits=8, dtype=mx.bfloat16)
    v_q8_dq = mx.dequantize(*v_q8, group_size=64, bits=8, dtype=mx.bfloat16)
    mx.eval(out_q8, k_q8_dq, v_q8_dq)  # guard: allow-eval
    assert float(np.max(np.abs(np.array(out_q8.astype(mx.float32)) - _ref(q_mx, k_q8_dq, v_q8_dq)))) <= 1.5e-2  # guard: allow-fp32

    bank = get_hadamard_bank(256)
    k_q4 = tuple(mx.quantize(bank.transform(k_mx, inverse=False), group_size=64, bits=4))
    v_q4 = tuple(mx.quantize(bank.transform(v_mx, inverse=False), group_size=64, bits=4))
    assert ks.can_use_qsa_zero_copy_block_gather_batched(q_mx, k_q4, v_q4, blks_mx, ratio=ratio, group_size=64)
    out_q4 = ks.sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
        q_mx, k_q4, v_q4, blks_mx, s_mx, p_mx, ts_mx, kl_mx, ratio=ratio, use_quarot=True
    )
    q_rot = bank.transform(q_mx, inverse=False)
    k_q4_dq = mx.dequantize(*k_q4, group_size=64, bits=4, dtype=mx.bfloat16)
    v_q4_dq = mx.dequantize(*v_q4, group_size=64, bits=4, dtype=mx.bfloat16)
    mx.eval(out_q4, q_rot, k_q4_dq, v_q4_dq)  # guard: allow-eval
    ref_q4 = np.array(bank.transform(mx.array(_ref(q_rot, k_q4_dq, v_q4_dq), dtype=mx.bfloat16), inverse=True).astype(mx.float32))  # guard: allow-fp32
    assert float(np.max(np.abs(np.array(out_q4.astype(mx.float32)) - ref_q4))) <= 2.0e-2  # guard: allow-fp32

    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    assert not ks.can_use_qsa_zero_copy_block_gather_batched(q_mx, k_mx, v_mx, blks_mx, ratio=ratio)


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Requires Apple Silicon Metal GPU",
)
def test_sparse_gather_sdpa_4d_quant_ht_parity_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `fs-i7h3`: zero-copy 4D Split-K `layout='ht'` quantized gather (`Q8` & `Q4-QuaRot`, `-1` masks)."""
    from fast_shared.kv_quant import get_hadamard_bank  # noqa: PLC0415

    rng = np.random.default_rng(808)
    h_q, h_kv, l_len, l_cap, d = 16, 4, 16387, 16640, 256
    bank = get_hadamard_bank(d)
    monkeypatch.delenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", raising=False)

    surv_np = np.stack([rng.choice(l_len, size=512, replace=False).astype(np.int32) for _ in range(h_kv)], axis=0)
    surv_np[:, -19:] = -1
    surv_mx = mx.array(surv_np, dtype=mx.int32)

    for bits, use_quarot, tol in ((8, False, 1.5e-2), (4, True, 2.0e-2)):
        q_raw = mx.array((rng.standard_normal((1, h_q, 1, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        k_raw = mx.array((rng.standard_normal((1, h_kv, l_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        v_raw = mx.array((rng.standard_normal((1, h_kv, l_len, d)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        if use_quarot:
            q_in = bank.transform(q_raw, inverse=False)
            k_in = bank.transform(k_raw, inverse=False)
            v_in = bank.transform(v_raw, inverse=False)
        else:
            q_in, k_in, v_in = q_raw, k_raw, v_raw

        k_pad = mx.concatenate([k_in, mx.zeros((1, h_kv, l_cap - l_len, d), dtype=mx.bfloat16)], axis=2)
        v_pad = mx.concatenate([v_in, mx.zeros((1, h_kv, l_cap - l_len, d), dtype=mx.bfloat16)], axis=2)
        k_q = tuple(mx.quantize(k_pad, group_size=64, bits=bits))
        v_q = tuple(mx.quantize(v_pad, group_size=64, bits=bits))
        q_2d = mx.contiguous(q_in[0, :, 0, :])

        assert ks.can_use_sparse_gather_4d_quant_ht(q_2d, k_q, v_q, surv_mx, bits=bits, group_size=64)
        assert not ks.can_use_sparse_gather_4d_quant_ht(q_2d, k_q, v_q, surv_mx, bits=bits, group_size=32)

        got = ks.sparse_gather_sdpa_4d_quant_ht_metal(q_2d, k_q, v_q, surv_mx, bits=bits, slot_id=0, num_splits=4)
        k_dq = mx.dequantize(*k_q, group_size=64, bits=bits, dtype=mx.bfloat16)
        v_dq = mx.dequantize(*v_q, group_size=64, bits=bits, dtype=mx.bfloat16)
        mx.eval(got, k_dq, v_dq, q_2d)  # guard: allow-eval

        q_np = np.array(q_2d.astype(mx.float32))  # guard: allow-fp32
        k_np = np.array(k_dq[0].astype(mx.float32))  # guard: allow-fp32
        v_np = np.array(v_dq[0].astype(mx.float32))  # guard: allow-fp32
        ref = np.empty((h_q, d), dtype=np.float32)
        sc = 1.0 / math.sqrt(float(d))
        for qh in range(h_q):
            kvh = qh // (h_q // h_kv)
            valid = surv_np[kvh][surv_np[kvh] >= 0]
            logits = (k_np[kvh, valid] @ q_np[qh]) * sc
            logits -= np.max(logits)
            w = np.exp(logits)
            w /= np.sum(w)
            ref[qh] = w @ v_np[kvh, valid]

        got_eval = bank.transform(got, inverse=True) if use_quarot else got
        ref_eval = bank.transform(mx.array(ref, dtype=mx.bfloat16), inverse=True) if use_quarot else mx.array(ref, dtype=mx.bfloat16)
        mx.eval(got_eval, ref_eval)  # guard: allow-eval
        diff = float(mx.max(mx.abs(got_eval.astype(mx.float32) - ref_eval.astype(mx.float32))).item())  # guard: allow-fp32
        assert diff <= tol, f"Quantized HT 4D gather bits={bits} diff {diff:.4e} > {tol}"

    monkeypatch.setenv("FAST_SILICON_DISABLE_ZERO_COPY_GATHER", "1")
    assert not ks.can_use_sparse_gather_4d_quant_ht(q_2d, k_q, v_q, surv_mx, bits=4, group_size=64)
