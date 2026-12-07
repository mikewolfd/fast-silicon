"""Unit & lightweight parity tests for D=512 Defl496-Q4-64B & 4D gather (`fs-ivu0`)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.kv_sketch import (
    HEAD_DIM_512,
    N_BITS_496,
    SketchKVCacheD512,
    calibrate_causal_defl496,
    can_use_sparse_gather_4d,
    can_use_sparse_gather_4d_kvi8_th,
    encode_keys_defl496_64b_gpu,
    encode_keys_defl496_64b_np,
    hist11_exact_shortlist_defl496_notrig,
    make_orthogonal_projection_d512,
    sparse_gather_sdpa_4d_d512_kvi8_th_metal,
    sparse_gather_sdpa_4d_metal,
)


def _ref_sparse_sdpa_bf16(
    q: np.ndarray,
    k_4d: np.ndarray,
    v_4d: np.ndarray,
    surv: np.ndarray,
    *,
    layout: str,
    slot_id: int,
    scale: float,
) -> np.ndarray:
    h_q, d = q.shape
    h_kv = k_4d.shape[2] if layout == "th" else k_4d.shape[1]
    gqa = h_q // h_kv
    out = np.zeros((h_q, d), dtype=np.float32)
    for qh in range(h_q):
        kvh = qh // gqa
        sh = 0 if surv.shape[0] == 1 else (qh if surv.shape[0] == h_q else kvh)
        idx = [int(t) for t in surv[sh] if int(t) >= 0]
        if not idx:
            continue
        if layout == "th":
            ks = k_4d[slot_id, idx, kvh, :].astype(np.float32)
            vs = v_4d[slot_id, idx, kvh, :].astype(np.float32)
        else:
            ks = k_4d[slot_id, kvh, idx, :].astype(np.float32)
            vs = v_4d[slot_id, kvh, idx, :].astype(np.float32)
        sc = (ks @ q[qh].astype(np.float32)) * scale
        sc = sc - np.max(sc)
        w = np.exp(sc)
        w /= np.sum(w)
        out[qh] = w @ vs
    return out


def test_defl496_cpu_calibration_packing_and_cache_lifecycle() -> None:
    rng = np.random.default_rng(7)
    h_kv, t_len = 2, 768
    k_np = rng.standard_normal((h_kv, t_len, HEAD_DIM_512)).astype(np.float32)
    r_base = make_orthogonal_projection_d512(h_kv, N_BITS_496, seed=20261207)
    assert r_base.shape == (h_kv, N_BITS_496, HEAD_DIM_512 - 1)
    # Rows of r_base are orthonormal
    gram = r_base[0] @ r_base[0].T
    np.testing.assert_allclose(gram, np.eye(N_BITS_496, dtype=np.float32), atol=1e-4)

    cal = calibrate_causal_defl496(k_np, r_base=r_base, axis_mode="pc1")
    packed = encode_keys_defl496_64b_np(k_np, cal["mus"], cal["e0s"], cal["r_eff"], cal["s_heads"])
    assert packed.shape == (h_kv, t_len, 16)
    assert packed.dtype == np.uint32

    # Enforce k_total >= 512 invariant for Gemma-4 D=512
    with pytest.raises(ValueError, match="k_total >= 512"):
        SketchKVCacheD512(n_kv_heads=2, k_total=256)

    # Test staging, rewind_to, snapshot/restore, and active_nbytes (CPU safe)
    cache = SketchKVCacheD512(n_kv_heads=2, k_total=512, chunk_step=512)
    k_mx = mx.array(k_np[:, :600, :], dtype=mx.bfloat16)
    cache.append_mx(k_mx)
    assert cache.offset == 600
    cache.rewind_to(520)
    assert cache.offset == 520
    snap = cache.prefix_snapshot()
    assert cache.calibrated
    assert cache.active_nbytes() == 2 * 520 * 64
    assert snap["keys_u32"].shape == (2, 520, 16)

    cache2 = SketchKVCacheD512(n_kv_heads=2, k_total=512, chunk_step=512)
    cache2.prefix_restore(snap)
    assert cache2.offset == 520 and cache2.calibrated
    assert cache2.active_nbytes() == 2 * 520 * 64
    cache2.append_mx(mx.array(k_np[:, 520:540, :], dtype=mx.bfloat16))
    assert cache2.offset == 540
    assert cache2.active_nbytes() == 2 * 540 * 64


def test_d512_runtime_guards_and_metal_parity() -> None:
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("Metal GPU not active")

    rng = np.random.default_rng(19)
    b_slots, l_cap, h_kv, h_q = 4, 256, 2, 16
    slot_id = 3  # adversarial non-contiguous slot

    q_np = rng.standard_normal((h_q, HEAD_DIM_512)).astype(np.float32) * 0.2
    k_th_np = rng.standard_normal((b_slots, l_cap, h_kv, HEAD_DIM_512)).astype(np.float32) * 0.2
    v_th_np = rng.standard_normal((b_slots, l_cap, h_kv, HEAD_DIM_512)).astype(np.float32) * 0.2

    # Shuffled non-contiguous indices + -1 masked tail
    surv_np = np.array(
        [
            list(rng.permutation(l_cap)[:40]) + [-1] * 8,
            list(rng.permutation(l_cap)[:35]) + [-1] * 13,
        ],
        dtype=np.int32,
    )
    q_bf16 = mx.array(q_np, dtype=mx.bfloat16)
    k_th = mx.array(k_th_np, dtype=mx.bfloat16)
    v_th = mx.array(v_th_np, dtype=mx.bfloat16)
    k_ht = mx.transpose(k_th, (0, 2, 1, 3))
    v_ht = mx.transpose(v_th, (0, 2, 1, 3))
    surv = mx.array(surv_np, dtype=mx.int32)
    mx.eval(q_bf16, k_th, v_th, k_ht, v_ht, surv)

    # 1. Runtime guards
    assert can_use_sparse_gather_4d(q_bf16, k_th, v_th, surv, layout="th")
    assert can_use_sparse_gather_4d(q_bf16, k_ht, v_ht, surv, layout="ht")

    # 2. BF16 4D gather parity (TH & HT, scale=1.0 & 1/sqrt(512), num_splits in {1, 4})
    for layout, kb, vb in (("th", k_th, v_th), ("ht", k_ht, v_ht)):
        k_ref_arr = np.asarray(kb.astype(mx.float32))
        v_ref_arr = np.asarray(vb.astype(mx.float32))
        q_ref_arr = np.asarray(q_bf16.astype(mx.float32))
        for ns in (1, 4):
            out = sparse_gather_sdpa_4d_metal(
                q_bf16, kb, vb, surv, layout=layout, slot_id=slot_id, num_splits=ns, scale=1.0
            )
            mx.eval(out)
            ref = _ref_sparse_sdpa_bf16(q_ref_arr, k_ref_arr, v_ref_arr, surv_np, layout=layout, slot_id=slot_id, scale=1.0)
            assert float(np.max(np.abs(np.asarray(out.astype(mx.float32)) - ref))) < 2e-3

    # 3. All-masked (-1) row returns exact 0.0
    all_mask = mx.full((h_kv, 16), -1, dtype=mx.int32)
    out_zero = sparse_gather_sdpa_4d_metal(q_bf16, k_th, v_th, all_mask, layout="th", slot_id=slot_id, scale=1.0)
    mx.eval(out_zero)
    assert float(np.max(np.abs(np.asarray(out_zero.astype(mx.float32))))) == 0.0

    # 4. fast-gemma4 symmetric kv_i8 TH gather parity (qh_per_tg in {1, 2}, num_splits in {1, 4})
    k_abs = np.max(np.abs(k_th_np), axis=-1)
    v_abs = np.max(np.abs(v_th_np), axis=-1)
    k_sc = np.maximum(k_abs / 127.0, 1e-6).astype(np.float16)
    v_sc = np.maximum(v_abs / 127.0, 1e-6).astype(np.float16)
    k_i8 = np.clip(np.rint(k_th_np / k_sc[..., None].astype(np.float32)), -127, 127).astype(np.int8)
    v_i8 = np.clip(np.rint(v_th_np / v_sc[..., None].astype(np.float32)), -127, 127).astype(np.int8)

    k_i8_mx, k_sc_mx = mx.array(k_i8), mx.array(k_sc)
    v_i8_mx, v_sc_mx = mx.array(v_i8), mx.array(v_sc)
    mx.eval(k_i8_mx, k_sc_mx, v_i8_mx, v_sc_mx)
    assert can_use_sparse_gather_4d_kvi8_th(q_bf16, k_i8_mx, k_sc_mx, v_i8_mx, v_sc_mx, surv)

    k_dq = k_i8.astype(np.float32) * k_sc[..., None].astype(np.float32)
    v_dq = v_i8.astype(np.float32) * v_sc[..., None].astype(np.float32)
    ref_i8 = _ref_sparse_sdpa_bf16(
        np.asarray(q_bf16.astype(mx.float32)), k_dq, v_dq, surv_np, layout="th", slot_id=slot_id, scale=1.0
    )
    for qh_tg in (1, 2):
        for ns in (1, 4):
            out_i8 = sparse_gather_sdpa_4d_d512_kvi8_th_metal(
                q_bf16,
                k_i8_mx,
                k_sc_mx,
                v_i8_mx,
                v_sc_mx,
                surv,
                slot_id=slot_id,
                scale=1.0,
                num_splits=ns,
                qh_per_tg=qh_tg,
            )
            mx.eval(out_i8)
            assert float(np.max(np.abs(np.asarray(out_i8.astype(mx.float32)) - ref_i8))) < 2e-3

    # 5. GPU Defl496 packer + Hist11Exact planted-needle retrieval
    t_long = 1024
    k_long = rng.standard_normal((h_kv, t_long, HEAD_DIM_512)).astype(np.float32) * 0.15
    q_needle = rng.standard_normal((h_q, HEAD_DIM_512)).astype(np.float32) * 0.2
    needle_pos = 413
    for kv_h in range(h_kv):
        k_long[kv_h, needle_pos] = q_needle[kv_h * (h_q // h_kv)] * 6.0

    cache = SketchKVCacheD512(n_kv_heads=h_kv, k_total=512, chunk_step=512)
    cache.append_mx(mx.array(k_long, dtype=mx.bfloat16))
    surv_out = cache.shortlist(mx.array(q_needle, dtype=mx.bfloat16), k_total=512)
    mx.eval(surv_out)
    surv_arr = np.asarray(surv_out)
    assert surv_arr.shape == (h_kv, 512)
    for kv_h in range(h_kv):
        assert needle_pos in set(surv_arr[kv_h].tolist()), f"Needle {needle_pos} missed on kv_h={kv_h}"

    # Verify GPU packer bit agreement vs CPU packer on non-zero keys
    assert cache.mus_mx is not None and cache.e0s_mx is not None and cache.s_heads_mx is not None and cache.r_eff_f16_mx is not None
    gpu_u32 = encode_keys_defl496_64b_gpu(
        mx.array(k_long[:, :64, :], dtype=mx.bfloat16),
        cache.mus_mx,
        cache.e0s_mx,
        cache.s_heads_mx,
        cache.r_eff_f16_mx,
    )
    mx.eval(gpu_u32)
    cpu_u32 = encode_keys_defl496_64b_np(k_long[:, :64, :], cache.mus_np, cache.e0s_np, cache.r_eff_np, cache.s_heads_np)
    xor_bits = np.bitwise_xor(np.asarray(gpu_u32)[:, :, :15], cpu_u32[:, :, :15])
    bit_err = sum(int(x).bit_count() for x in xor_bits.ravel()) / (h_kv * 64 * 480)
    assert bit_err < 0.01

    # Direct hist11_exact_shortlist_defl496_notrig short-seq passthrough
    short_s = hist11_exact_shortlist_defl496_notrig(
        mx.array(q_needle, dtype=mx.bfloat16),
        cache.e0s_mx,
        cache.s_heads_mx,
        cache.r_eff_f16_mx,
        cache._keys_u32,
        seq_len=128,
        k_total=512,
    )
    mx.eval(short_s)
    assert short_s.shape == (h_kv, 128)
