"""Pure-CPU regression tests for `fs-4b1t` exact `-inf` attention masks in `fast-decision-models`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_decision_models.kev_mlx import _build_branch_attn_mask, _build_state_attn_mask
from fast_decision_models.laya_hetero import _build_laya_packed_batch_tensors, _pack_laya_segments


@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
def test_laya_packed_masks_exact_neg_inf_zero_leakage_and_pad_nan_safety_cpu(logit_mag: float) -> None:
    """Verify Laya full/SWA masks use exact BF16 `-inf`, zero cross-doc/pad leakage, and 0 NaNs on pad rows."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        items = [
            {"ids": [10, 11, 12, 13, 14], "markers": [1, 3], "qtype": 0, "k": 2},
            {"ids": [20, 21, 22, 23], "markers": [1, 2], "qtype": 1, "k": 2},
            {"ids": [30, 31, 32], "markers": [1], "qtype": 2, "k": 1},
        ]
        lanes = _pack_laya_segments(items, [0, 1, 2], lane_cap=16)
        assert len(lanes) == 1
        _ids, _pos, _qt, full_m, swa_m, _meta = _build_laya_packed_batch_tensors(
            mx, np, items, lanes, pad_id=0, local_half_win=1
        )
        assert full_m.dtype == mx.bfloat16 and swa_m.dtype == mx.bfloat16
        full_np = np.asarray(full_m.astype(mx.float32))
        swa_np = np.asarray(swa_m.astype(mx.float32))
        assert full_np.shape == (1, 1, 32, 32) and swa_np.shape == (1, 1, 32, 32)

        # Every masked entry is exact -inf (never finite -1e4 / -1e9), and every query row has >= 1 unmasked key.
        assert np.all((full_np == 0.0) | np.isneginf(full_np))
        assert np.all((swa_np == 0.0) | np.isneginf(swa_np))
        assert np.all(np.any(full_np == 0.0, axis=-1))
        assert np.all(np.any(swa_np == 0.0, axis=-1))

        # Real token 0 (seg 0) cannot see seg 1 (pos 5..8), seg 2 (pos 9..11), or pad tokens (pos 12..31).
        assert np.all(np.isneginf(full_np[0, 0, 0, 5:]))
        assert np.all(full_np[0, 0, 0, :5] == 0.0)
        # SWA with local_half_win=1: pos 0 in seg 0 only sees pos 0..1.
        assert np.all(swa_np[0, 0, 0, :2] == 0.0)
        assert np.all(np.isneginf(swa_np[0, 0, 0, 2:]))
        # Padded query rows (12..31) self-attend exclusively on diagonal (0.0) and mask all other keys (-inf).
        for pad_q in range(12, 32):
            assert float(full_np[0, 0, pad_q, pad_q]) == 0.0
            assert float(swa_np[0, 0, pad_q, pad_q]) == 0.0
            other_cols = [k for k in range(32) if k != pad_q]
            assert np.all(np.isneginf(full_np[0, 0, pad_q, other_cols]))
            assert np.all(np.isneginf(swa_np[0, 0, pad_q, other_cols]))

        # Large-logit SDPA test in BOTH BF16 and FP16: masked keys carry +logit_mag score and V=999.0.
        hd = 16
        for dt in (mx.bfloat16, mx.float16):
            q_np = np.zeros((1, 1, 32, hd), dtype=np.float32)
            k_np = np.zeros((1, 1, 32, hd), dtype=np.float32)
            v_np = np.full((1, 1, 32, hd), 999.0, dtype=np.float32)
            q_np[0, 0, :, 0] = 1.0
            # Segment 0 (0..4): unmasked keys get modest score 0.0 and V=2.0; seg 1/2/pad get huge +logit_mag & V=999.0.
            k_np[0, 0, 5:, 0] = logit_mag
            v_np[0, 0, :5, :] = 2.0
            # For SWA test on pos 0 (sees 0..1): make pos 2..4 inside seg 0 also carry huge +logit_mag & V=777.0.
            k_np_swa = k_np.copy()
            v_np_swa = v_np.copy()
            k_np_swa[0, 0, 2:, 0] = logit_mag
            v_np_swa[0, 0, :2, :] = 3.0
            v_np_swa[0, 0, 2:5, :] = 777.0

            q = mx.array(q_np, dtype=dt)
            k = mx.array(k_np, dtype=dt)
            v = mx.array(v_np, dtype=dt)
            out_full = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=full_m.astype(dt))
            out_swa = mx.fast.scaled_dot_product_attention(
                q, mx.array(k_np_swa, dtype=dt), mx.array(v_np_swa, dtype=dt), scale=1.0, mask=swa_m.astype(dt)
            )
            mx.eval(out_full, out_swa)
            full_o = np.asarray(out_full.astype(mx.float32))
            swa_o = np.asarray(out_swa.astype(mx.float32))
            assert np.isfinite(full_o).all(), f"NaN/Inf in Laya full SDPA ({dt})"
            assert np.isfinite(swa_o).all(), f"NaN/Inf in Laya SWA SDPA ({dt})"
            np.testing.assert_allclose(full_o[0, 0, :5, :], 2.0, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(swa_o[0, 0, 0, :], 3.0, atol=0.0, rtol=0.0)

        # Edge case: local_half_win=0 still exposes self token and produces zero NaNs/Infs.
        _, _, _, _, swa0, _ = _build_laya_packed_batch_tensors(
            mx, np, items, lanes, pad_id=0, local_half_win=0
        )
        swa0_np = np.asarray(swa0.astype(mx.float32))
        assert np.all(np.any(swa0_np == 0.0, axis=-1))
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("act_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
def test_kev_state_and_branch_masks_exact_neg_inf_and_edge_cases_cpu(
    act_dtype: mx.Dtype, logit_mag: float
) -> None:
    """Verify Kev state & branch masks give exact 0.0 masked weight under huge logits and 0 NaNs on all-pad rows."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        s_max = 8
        pad_lens = [0, 3, s_max]  # Row 2 is 100% padded!
        m_st = _build_state_attn_mask(mx, pad_lens, s_max, act_dtype)
        assert m_st.dtype == act_dtype and m_st.shape == (3, 1, s_max, s_max)
        m_st_np = np.asarray(m_st.astype(mx.float32))
        assert np.all((m_st_np == 0.0) | np.isneginf(m_st_np))
        assert np.all(np.any(m_st_np == 0.0, axis=-1))

        hd = 16
        q_np = np.zeros((3, 1, s_max, hd), dtype=np.float32)
        k_np = np.zeros((3, 1, s_max, hd), dtype=np.float32)
        v_np = np.full((3, 1, s_max, hd), 4.0, dtype=np.float32)
        q_np[:, :, :, 0] = 1.0
        # Row 1 (pad=3): poison padded prefix keys 0..2 AND future keys 4..7 with +logit_mag and V=888.0.
        k_np[1, 0, :3, 0] = logit_mag
        k_np[1, 0, 4:, 0] = logit_mag
        v_np[1, 0, :3, :] = 888.0
        v_np[1, 0, 4:, :] = 888.0
        v_np[1, 0, 3, :] = 5.0

        out_st = mx.fast.scaled_dot_product_attention(
            mx.array(q_np, dtype=act_dtype),
            mx.array(k_np, dtype=act_dtype),
            mx.array(v_np, dtype=act_dtype),
            scale=1.0,
            mask=m_st,
        )
        mx.eval(out_st)
        out_st_np = np.asarray(out_st.astype(mx.float32))
        assert np.isfinite(out_st_np).all()
        # Query 3 in row 1 only sees key 3 -> exact 5.0 (zero bleed from padded prefix or future keys!).
        np.testing.assert_allclose(out_st_np[1, 0, 3, :], 5.0, atol=0.0, rtol=0.0)

        # Branch mask: include normal pads AND pathological owner_pad > s_max edge case.
        max_br = 4
        owner_pads = [0, 4, s_max, s_max + 2]
        m_br = _build_branch_attn_mask(mx, owner_pads, s_max, max_br, act_dtype)
        assert m_br.dtype == act_dtype and m_br.shape == (4, 1, max_br, s_max + max_br)
        m_br_np = np.asarray(m_br.astype(mx.float32))
        assert np.all((m_br_np == 0.0) | np.isneginf(m_br_np))
        assert np.all(np.any(m_br_np == 0.0, axis=-1))

        qb = np.zeros((4, 1, max_br, hd), dtype=np.float32)
        kb = np.zeros((4, 1, s_max + max_br, hd), dtype=np.float32)
        vb = np.full((4, 1, s_max + max_br, hd), 7.0, dtype=np.float32)
        qb[:, :, :, 0] = 1.0
        # Row 1 (owner_pad=4): poison masked prefix 0..3 and future branch keys s_max+1..end.
        kb[1, 0, :4, 0] = logit_mag
        kb[1, 0, s_max + 1 :, 0] = logit_mag
        vb[1, 0, :4, :] = 999.0
        vb[1, 0, s_max + 1 :, :] = 999.0
        out_br = mx.fast.scaled_dot_product_attention(
            mx.array(qb, dtype=act_dtype),
            mx.array(kb, dtype=act_dtype),
            mx.array(vb, dtype=act_dtype),
            scale=1.0,
            mask=m_br,
        )
        mx.eval(out_br)
        out_br_np = np.asarray(out_br.astype(mx.float32))
        assert np.isfinite(out_br_np).all()
        # Branch query 0 in row 1 only sees keys 4..s_max (all V=7.0) -> exact 7.0, zero leakage!
        np.testing.assert_allclose(out_br_np[1, 0, 0, :], 7.0, atol=0.0, rtol=0.0)
    finally:
        mx.set_default_device(prev_dev)
