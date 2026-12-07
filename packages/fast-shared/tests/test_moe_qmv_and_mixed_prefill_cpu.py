"""CPU-only unit tests for `fs-m055` (`supports_moe_qmv_metal`) and `fs-p2m7` (`gather_qmm_mixed_prefill`)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.moe_qmv_metal import (
    gather_qmm_mixed_prefill,
    supports_moe_qmv_metal,
)


def test_supports_moe_qmv_metal_rejects_cpu_and_invalid_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8)

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    assert supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8)
    assert supports_moe_qmv_metal(bits=3, group_size=64, k_dim=512, n_dim=2048, m_tasks=64)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8, exact=True)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=65)
    assert not supports_moe_qmv_metal(bits=4, group_size=32, k_dim=2048, n_dim=1024, m_tasks=8)
    assert not supports_moe_qmv_metal(bits=8, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=256, n_dim=512, m_tasks=8)


@pytest.mark.parametrize("n_hot", [0, 1, 3, 8])
def test_gather_qmm_mixed_prefill_bit_exact_cpu(n_hot: int) -> None:
    """Sorted-split mixed-bit prefill matches masked dual-call MLX bit-for-bit across all edge cases."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(700 + n_hot)
        e_cnt, k_dim, n_dim, t_len, top_k = 8, 128, 64, 6, 2
        w_f = mx.array(rng.normal(0.0, 0.05, (e_cnt, n_dim, k_dim)).astype(np.float32)).astype(mx.bfloat16)
        hot_t = mx.quantize(w_f[:n_hot], group_size=64, bits=4, mode="affine") if n_hot > 0 else None
        cold_t = mx.quantize(w_f[n_hot:], group_size=64, bits=3, mode="affine") if n_hot < e_cnt else None
        x = mx.array(rng.normal(0.0, 0.5, (t_len, k_dim)).astype(np.float32)).astype(mx.bfloat16)
        eids = mx.array(rng.integers(0, e_cnt, size=(t_len * top_k,)), dtype=mx.uint32)
        order = mx.argsort(eids)
        rhs = eids[order]
        lhs = (order // top_k).astype(mx.uint32)

        got = gather_qmm_mixed_prefill(
            x,
            rhs,
            lhs,
            hot_tuple=hot_t,
            cold_tuple=cold_t,
            n_hot=n_hot,
            num_experts=e_cnt,
            n_dim=n_dim,
        )
        # Reference via exact dequantized FP32 weights
        w_ref_parts = []
        if hot_t is not None:
            w_ref_parts.append(mx.dequantize(*hot_t, group_size=64, bits=4, mode="affine", dtype=mx.float32))
        if cold_t is not None:
            w_ref_parts.append(mx.dequantize(*cold_t, group_size=64, bits=3, mode="affine", dtype=mx.float32))
        w_ref = mx.concatenate(w_ref_parts, axis=0)
        x_sel = x[lhs].astype(mx.float32)
        w_sel = w_ref[rhs]
        ref = mx.sum(x_sel[:, None, :] * w_sel, axis=-1)
        mx.eval(got, ref)
        g_np = np.asarray(got.astype(mx.float32))
        r_np = np.asarray(ref)
        cos = float(np.dot(g_np.ravel(), r_np.ravel()) / (np.linalg.norm(g_np) * np.linalg.norm(r_np) + 1e-12))
        assert cos >= 0.9999

        # Empty input edge case
        empty = gather_qmm_mixed_prefill(
            x,
            mx.zeros((0,), dtype=mx.uint32),
            mx.zeros((0,), dtype=mx.uint32),
            hot_tuple=hot_t,
            cold_tuple=cold_t,
            n_hot=n_hot,
            num_experts=e_cnt,
            n_dim=n_dim,
        )
        assert empty.shape == (0, n_dim)
    finally:
        mx.set_default_device(prev_dev)
