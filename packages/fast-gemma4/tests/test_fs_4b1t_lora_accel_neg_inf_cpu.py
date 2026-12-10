"""Pure-CPU regression tests for `fs-4b1t` exact `-inf` attention masks in `fast-gemma4` `lora_accel`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_gemma4.lora_accel import (
    MASK_NEG_VAL,
    build_packed_attention_masks,
    build_segmented_attention_plans,
    build_shared_prefix_suffix_masks,
)


def test_lora_accel_mask_neg_val_is_exact_neg_inf() -> None:
    assert np.isneginf(MASK_NEG_VAL)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
def test_lora_accel_all_mask_builders_zero_leakage_and_vjp_finite_cpu(
    dtype: mx.Dtype, logit_mag: float
) -> None:
    """Verify packed, segmented SWA, and shared-prefix masks use exact `-inf`, zero leakage, and finite VJP."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. build_packed_attention_masks: 2 real segments + trailing pad segment (-1).
        seg = mx.array([[0, 0, 0, 1, 1, 1, -1, -1]], dtype=mx.int32)
        packed = build_packed_attention_masks(seg, window_size=2, dtype=dtype)
        for kind in ("full_attention", "sliding_attention"):
            m = packed[kind]
            assert m.dtype == dtype and m.shape == (1, 1, 8, 8)
            m_np = np.asarray(m.astype(mx.float32))
            assert np.all((m_np == 0.0) | np.isneginf(m_np))
            assert np.all(np.any(m_np == 0.0, axis=-1))

        # Large-logit SDPA + VJP check (hd=64 for MLX CPU SDPA VJP support).
        hd = 64
        q_np = np.zeros((1, 1, 8, hd), dtype=np.float32)
        k_np = np.zeros((1, 1, 8, hd), dtype=np.float32)
        v_np = np.full((1, 1, 8, hd), 999.0, dtype=np.float32)
        q_np[0, 0, :, 0] = 1.0
        # Query 3 (first token of seg 1) only sees key 3; poison seg 0 (0..2), future seg 1 (4..5), and pad (6..7).
        k_np[0, 0, [0, 1, 2, 4, 5, 6, 7], 0] = logit_mag
        v_np[0, 0, 3, :] = 6.0
        q, k, v = mx.array(q_np, dtype=dtype), mx.array(k_np, dtype=dtype), mx.array(v_np, dtype=dtype)

        for kind in ("full_attention", "sliding_attention"):
            mask = packed[kind]
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)

            def _loss(qq: mx.array, kk: mx.array, vv: mx.array) -> mx.array:
                return mx.sum(
                    mx.fast.scaled_dot_product_attention(qq, kk, vv, scale=1.0, mask=mask).astype(mx.float32)
                )

            gq, gk, gv = mx.grad(_loss, argnums=(0, 1, 2))(q, k, v)
            mx.eval(out, gq, gk, gv)
            out_np = np.asarray(out.astype(mx.float32))
            assert np.isfinite(out_np).all()
            np.testing.assert_allclose(out_np[0, 0, 3, :], 6.0, atol=0.0, rtol=0.0)
            for g in (gq, gk, gv):
                assert np.isfinite(np.asarray(g.astype(mx.float32))).all()

        # 2. build_segmented_attention_plans (SWA segment exceeding window_size emits exact -inf array mask).
        plans = build_segmented_attention_plans(
            segment_spans=[(0, 5, 4)], total_tokens=6, sys_len=4, window_size=3, dtype=dtype
        )
        swa_m = plans["sliding_attention"].segment_masks[0]
        assert isinstance(swa_m, mx.array) and swa_m.dtype == dtype
        swa_np = np.asarray(swa_m.astype(mx.float32))
        assert np.all((swa_np == 0.0) | np.isneginf(swa_np))
        assert np.all(np.any(swa_np == 0.0, axis=-1))

        # Large-logit SDPA + finite VJP check on build_segmented_attention_plans SWA mask.
        q_seg_len, k_seg_len = int(swa_m.shape[-2]), int(swa_m.shape[-1])
        q_seg = mx.array(np.tile([1.0] + [0.0] * (hd - 1), (1, 1, q_seg_len, 1)).astype(np.float32), dtype=dtype)
        k_seg_np = np.zeros((1, 1, k_seg_len, hd), dtype=np.float32)
        v_seg_np = np.full((1, 1, k_seg_len, hd), 4.5, dtype=np.float32)
        masked_seg_k = np.isneginf(swa_np[0, 0, -1, :])
        assert masked_seg_k.any()
        k_seg_np[0, 0, masked_seg_k, 0] = logit_mag
        v_seg_np[0, 0, masked_seg_k, :] = 999.0
        k_seg, v_seg = mx.array(k_seg_np, dtype=dtype), mx.array(v_seg_np, dtype=dtype)
        out_seg = mx.fast.scaled_dot_product_attention(q_seg, k_seg, v_seg, scale=1.0, mask=swa_m)

        def _loss_seg(qq: mx.array, kk: mx.array, vv: mx.array) -> mx.array:
            return mx.sum(
                mx.fast.scaled_dot_product_attention(qq, kk, vv, scale=1.0, mask=swa_m).astype(mx.float32)
            )

        gq_seg, gk_seg, gv_seg = mx.grad(_loss_seg, argnums=(0, 1, 2))(q_seg, k_seg, v_seg)
        mx.eval(out_seg, gq_seg, gk_seg, gv_seg)
        out_seg_np = np.asarray(out_seg.astype(mx.float32))
        assert np.isfinite(out_seg_np).all()
        np.testing.assert_allclose(out_seg_np[0, 0, -1, :], 4.5, atol=0.0, rtol=0.0)
        for g in (gq_seg, gk_seg, gv_seg):
            assert np.isfinite(np.asarray(g.astype(mx.float32))).all()

        # 3. build_shared_prefix_suffix_masks (prefix + 2 suffix segments + pad rows).
        suf_seg = mx.array([[0, 0, 1, 1, -1, -1]], dtype=mx.int32)
        suf_pos = mx.array([[4, 5, 4, 5, 0, 0]], dtype=mx.int32)
        shared_m = build_shared_prefix_suffix_masks(
            sys_len=4, suffix_segment_ids=suf_seg, suffix_position_ids=suf_pos, window_size=3, dtype=dtype
        )
        for kind in ("full_attention", "sliding_attention"):
            sm = shared_m[kind]
            assert sm.dtype == dtype
            sm_np = np.asarray(sm.astype(mx.float32))
            assert np.all((sm_np == 0.0) | np.isneginf(sm_np))
            assert np.all(np.any(sm_np == 0.0, axis=-1))

        # Large-logit SDPA + finite VJP check on shared_prefix full_attention AND sliding_attention masks.
        qs = mx.array(np.tile([1.0] + [0.0] * (hd - 1), (1, 1, 6, 1)).astype(np.float32), dtype=dtype)
        for kind in ("full_attention", "sliding_attention"):
            sm = shared_m[kind]
            sm_np = np.asarray(sm.astype(mx.float32))
            k_len = int(sm.shape[-1])
            ks_np = np.zeros((1, 1, k_len, hd), dtype=np.float32)
            vs_np = np.full((1, 1, k_len, hd), 3.5, dtype=np.float32)
            masked_sh_k = np.isneginf(sm_np[0, 0, 2, :])
            assert masked_sh_k.any()
            ks_np[0, 0, masked_sh_k, 0] = logit_mag
            vs_np[0, 0, masked_sh_k, :] = 999.0
            ks, vs = mx.array(ks_np, dtype=dtype), mx.array(vs_np, dtype=dtype)
            out_sh = mx.fast.scaled_dot_product_attention(qs, ks, vs, scale=1.0, mask=sm)

            def _loss_sh(qq: mx.array, kk: mx.array, vv: mx.array, _mask: mx.array = sm) -> mx.array:
                return mx.sum(
                    mx.fast.scaled_dot_product_attention(qq, kk, vv, scale=1.0, mask=_mask).astype(mx.float32)
                )

            gq_sh, gk_sh, gv_sh = mx.grad(_loss_sh, argnums=(0, 1, 2))(qs, ks, vs)
            mx.eval(out_sh, gq_sh, gk_sh, gv_sh)
            out_sh_np = np.asarray(out_sh.astype(mx.float32))
            assert np.isfinite(out_sh_np).all()
            np.testing.assert_allclose(out_sh_np[0, 0, 2, :], 3.5, atol=0.0, rtol=0.0)
            for g in (gq_sh, gk_sh, gv_sh):
                assert np.isfinite(np.asarray(g.astype(mx.float32))).all()
    finally:
        mx.set_default_device(prev_dev)
