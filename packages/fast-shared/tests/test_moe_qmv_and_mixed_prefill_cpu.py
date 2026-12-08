"""CPU-only unit tests for `fs-m055`, `fs-p2m7`, and `fs-e3hc` (`moe_qmv_metal` & `gather_qmm_mixed_prefill`)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.moe_qmv_metal as mqm
from fast_shared.moe_qmv_metal import (
    DEFAULT_MOE_QMV_MAX_M,
    compute_mixed_prefill_split,
    gather_qmm_mixed_prefill,
    moe_qmv_mixed_switch_glu,
    supports_moe_qmv_metal,
)


def test_supports_moe_qmv_metal_rejects_cpu_and_invalid_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8)

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    assert DEFAULT_MOE_QMV_MAX_M >= 256
    # Qwen4-35B (K%512==0) and Gemma-4 26B-A4B (K%64==0: K=2816, I=704, 2*I=1408) + B=16..32 (M=128..256)
    assert supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8)
    assert supports_moe_qmv_metal(bits=3, group_size=64, k_dim=512, n_dim=2048, m_tasks=64)
    assert supports_moe_qmv_metal(bits=(4, 3), group_size=64, k_dim=2816, n_dim=1408, m_tasks=128)
    assert supports_moe_qmv_metal(bits=(4, 3), group_size=64, k_dim=704, n_dim=2816, m_tasks=DEFAULT_MOE_QMV_MAX_M)
    assert supports_moe_qmv_metal(bits=4, group_size=64, k_dim=256, n_dim=512, m_tasks=8)
    assert supports_moe_qmv_metal(bits=3, group_size=64, k_dim=64, n_dim=64, m_tasks=1)

    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8, exact=True)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=2048, n_dim=1024, m_tasks=DEFAULT_MOE_QMV_MAX_M + 1)
    assert not supports_moe_qmv_metal(bits=4, group_size=32, k_dim=2048, n_dim=1024, m_tasks=8)
    assert not supports_moe_qmv_metal(bits=8, group_size=64, k_dim=2048, n_dim=1024, m_tasks=8)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=96, n_dim=512, m_tasks=8)
    assert not supports_moe_qmv_metal(bits=4, group_size=64, k_dim=704, n_dim=700, m_tasks=8)


def test_moe_qmv_msl_codegen_zero_tail_for_k512_and_zero_sram_for_k64_cpu() -> None:
    """Verify K%512==0 emits zero tail branch and K%64==0 preserves 0-B SRAM / 0-barrier invariant."""
    for loop_src in (
        mqm._q4_loop_block(4, 0),
        mqm._q3_loop_block("eid", 4, 0),
        mqm._q4_gate_up_loop_block(4, 0),
        mqm._q3_gate_up_loop_block("eid", 4, 0),
    ):
        assert "TAIL_LANES" not in loop_src
        assert "for (uint it = 0u; it < ITERS; ++it)" in loop_src
        assert "threadgroup " not in loop_src
        assert "threadgroup_barrier" not in loop_src

    # Gemma-4 26B-A4B (K=2816 -> iters=5, rem=256; I=704 -> iters=1, rem=192) & sub-512 (K=64 -> iters=0, rem=64)
    for iters, rem_k in ((5, 256), (1, 192), (0, 64)):
        for loop_src in (
            mqm._q4_loop_block(iters, rem_k),
            mqm._q3_loop_block("eid - n_hot", iters, rem_k),
            mqm._q4_gate_up_loop_block(iters, rem_k),
            mqm._q3_gate_up_loop_block("eid - n_hot", iters, rem_k),
        ):
            assert "if (sl < TAIL_LANES)" in loop_src
            assert ("for (uint it = 0u; it < ITERS; ++it)" in loop_src) == (iters > 0)
            assert "threadgroup " not in loop_src
            assert "threadgroup_barrier" not in loop_src


@pytest.mark.parametrize("n_hot", [0, 1, 3, 8])
def test_gather_qmm_mixed_prefill_bit_exact_and_hoisted_split_cpu(
    n_hot: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sorted-split mixed-bit prefill matches reference AND hoisted `split=` eliminates duplicate host syncs."""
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
        # Hoisted split matches bit-for-bit (0.0 max diff) and performs ZERO mx.sum host syncs inside gather_qmm_mixed_prefill!
        hoisted = compute_mixed_prefill_split(rhs, n_hot)
        sum_calls = 0
        orig_sum = mx.sum

        def _spy_sum(*args, **kwargs):
            nonlocal sum_calls
            sum_calls += 1
            return orig_sum(*args, **kwargs)

        monkeypatch.setattr(mx, "sum", _spy_sum)
        got_hoisted = gather_qmm_mixed_prefill(
            x,
            rhs,
            lhs,
            hot_tuple=hot_t,
            cold_tuple=cold_t,
            n_hot=n_hot,
            num_experts=e_cnt,
            n_dim=n_dim,
            split=hoisted,
        )
        monkeypatch.setattr(mx, "sum", orig_sum)
        assert sum_calls == 0, f"Hoisted split still triggered {sum_calls} mx.sum syncs!"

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
        mx.eval(got, got_hoisted, ref)
        g_np = np.asarray(got.astype(mx.float32))
        gh_np = np.asarray(got_hoisted.astype(mx.float32))
        r_np = np.asarray(ref)
        assert float(np.max(np.abs(g_np - gh_np))) == 0.0
        cos = float(np.dot(g_np.ravel(), r_np.ravel()) / (np.linalg.norm(g_np) * np.linalg.norm(r_np) + 1e-12))
        assert cos >= 0.9999

        # Validation of invalid split bounds on mixed branch
        if 0 < n_hot < e_cnt:
            for bad_split in (-1, t_len * top_k + 1, True):
                with pytest.raises(ValueError, match="split"):
                    gather_qmm_mixed_prefill(
                        x,
                        rhs,
                        lhs,
                        hot_tuple=hot_t,
                        cold_tuple=cold_t,
                        n_hot=n_hot,
                        num_experts=e_cnt,
                        n_dim=n_dim,
                        split=bad_split,  # type: ignore[arg-type]
                    )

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
        assert compute_mixed_prefill_split(mx.zeros((0,), dtype=mx.uint32), n_hot) == 0
    finally:
        mx.set_default_device(prev_dev)


def test_switch_glu_mixed_prefill_fallback_hoists_single_split_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_switch_glu_mixed_prefill_fallback` computes the split ONCE across gate_up + down (2x sync cut)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(2026)
        e_cnt, k_dim, interm_dim, batch, top_k, n_hot = 8, 128, 64, 4, 2, 3
        w_gu = mx.array((rng.standard_normal((e_cnt, 2 * interm_dim, k_dim)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
        w_dn = mx.array((rng.standard_normal((e_cnt, k_dim, interm_dim)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
        gu4 = mx.quantize(w_gu[:n_hot], group_size=64, bits=4, mode="affine")
        gu3 = mx.quantize(w_gu[n_hot:], group_size=64, bits=3, mode="affine")
        dn4 = mx.quantize(w_dn[:n_hot], group_size=64, bits=4, mode="affine")
        dn3 = mx.quantize(w_dn[n_hot:], group_size=64, bits=3, mode="affine")
        x = mx.array((rng.standard_normal((batch, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        experts = mx.array([[0, 7], [2, 5], [1, 4], [6, 3]], dtype=mx.uint32)

        sum_calls = 0
        orig_sum = mx.sum

        def _spy_sum(*args, **kwargs):
            nonlocal sum_calls
            sum_calls += 1
            return orig_sum(*args, **kwargs)

        monkeypatch.setattr(mx, "sum", _spy_sum)
        out = moe_qmv_mixed_switch_glu(
            x,
            *gu4,
            *gu3,
            *dn4,
            *dn3,
            experts,
            n_hot=n_hot,
            k_dim=k_dim,
            interm_dim=interm_dim,
            act="geglu",
        )
        mx.eval(out)
        assert out.shape == (batch, top_k, k_dim)
        assert sum_calls == 1, f"Expected exactly 1 hoisted split sync across gate_up+down, got {sum_calls}"
    finally:
        mx.set_default_device(prev_dev)
