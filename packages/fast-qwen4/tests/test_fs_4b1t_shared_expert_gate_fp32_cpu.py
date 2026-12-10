"""Pure-CPU regression tests for `fs-4b1t` `fast-qwen4` fallback `shared_expert_gate` FP32 promotion."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_qwen4.model import Qwen4Config, Qwen4SparseMoeBlock


def _mini_cfg(*, hidden_size: int = 64, num_experts: int = 8, top_k: int = 4) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=hidden_size,
        vocab_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hc_lowrank=16,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )


@pytest.mark.parametrize("act_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_qwen4_fallback_shared_expert_gate_fp32_parity_and_batch_invariance_cpu(
    act_dtype: mx.Dtype, use_bias: bool
) -> None:
    """Verify fallback `shared_expert_gate` across `components_sorted`, `components(exact=False/True)` matches FP32 oracle with 0.0 ULP B=1 vs B=16 invariance."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        h = 64
        cfg = _mini_cfg(hidden_size=h)
        moe_f32 = Qwen4SparseMoeBlock(cfg, fp32_router=True)
        moe_bf16 = Qwen4SparseMoeBlock(cfg, fp32_router=False)
        moe_f32.apply(lambda w: w.astype(act_dtype))

        # Craft well-conditioned BF16/FP16 inputs & weights whose dot products land around ~[-1.5, +1.5],
        # where BF16 output rounding before sigmoid causes ~1e-3 drift while FP32 promotion matches FP64 < 1e-6.
        rng = np.random.default_rng(4201)
        w_np = rng.normal(0.0, 0.25, size=(1, h)).astype(np.float32)
        w_mx = mx.array(w_np, dtype=act_dtype)
        b_mx = mx.array([0.375], dtype=act_dtype) if use_bias else None

        for blk in (moe_f32, moe_bf16):
            blk.shared_expert_gate = nn.Linear(h, 1, bias=use_bias)
            blk.shared_expert_gate.weight = w_mx
            if use_bias:
                blk.shared_expert_gate.bias = b_mx
        moe_bf16.update(moe_f32.parameters())

        x_np = rng.normal(0.0, 0.6, size=(16, h)).astype(np.float32)
        x_b16 = mx.array(x_np, dtype=act_dtype)

        # FP64 oracle from exact quantized inputs/weights
        x_f64 = np.asarray(x_b16.astype(mx.float32), dtype=np.float64)
        w_f64 = np.asarray(w_mx.astype(mx.float32), dtype=np.float64)
        raw_f64 = x_f64 @ w_f64.T + (float(np.asarray(b_mx.astype(mx.float32))[0]) if b_mx is not None else 0.0)
        ref_sig_f64 = 1.0 / (1.0 + np.exp(-raw_f64))

        _, _, _, _, sg_sorted = moe_f32.components_sorted(x_b16)
        _, _, _, sg_comp = moe_f32.components(x_b16, exact=False)
        _, _, _, sg_exact = moe_f32.components(x_b16[None, :, :], exact=True)
        mx.eval(sg_sorted, sg_comp, sg_exact)

        assert sg_sorted.dtype == mx.float32
        assert sg_comp.dtype == mx.float32
        assert sg_exact.dtype == mx.float32

        # Exact 0.0 ULP uint32 invariance across all three fallback paths!
        u_sorted = np.asarray(sg_sorted).view(np.uint32)
        u_comp = np.asarray(sg_comp).view(np.uint32)
        u_exact = np.asarray(sg_exact).view(np.uint32)
        np.testing.assert_array_equal(u_sorted, u_comp)
        np.testing.assert_array_equal(u_sorted, u_exact)

        # Exact 0.0 ULP B=1 vs B=16 batch invariance!
        b1_sgs = []
        for i in range(16):
            _, _, _, sg_i = moe_f32.components(x_b16[i : i + 1])
            b1_sgs.append(sg_i)
        sg_b1 = mx.concatenate(b1_sgs, axis=0)
        mx.eval(sg_b1)
        np.testing.assert_array_equal(np.asarray(sg_b1).view(np.uint32), u_comp)

        # Matches FP64 oracle within < 1e-6!
        err_fp32 = float(np.max(np.abs(np.asarray(sg_comp, dtype=np.float64) - ref_sig_f64)))
        assert err_fp32 < 1e-6

        # In BF16, confirm both the old BF16-before-sigmoid fallback and fp32_router=False exhibit BF16 sigmoid drift!
        if act_dtype == mx.bfloat16:
            old_raw_bf16 = moe_f32.shared_expert_gate(x_b16)
            old_sig_f32 = mx.sigmoid(old_raw_bf16.astype(mx.float32))
            _, _, _, sg_legacy = moe_bf16.components(x_b16)
            mx.eval(old_sig_f32, sg_legacy)
            assert sg_legacy.dtype == mx.bfloat16
            err_old_bf16_pre = float(np.max(np.abs(np.asarray(old_sig_f32, dtype=np.float64) - ref_sig_f64)))
            err_bf16_legacy = float(np.max(np.abs(np.asarray(sg_legacy.astype(mx.float32), dtype=np.float64) - ref_sig_f64)))
            assert err_old_bf16_pre > 3e-4, f"Expected pre-fix BF16 matmul drift, got {err_old_bf16_pre}"
            assert err_old_bf16_pre > 100.0 * max(err_fp32, 1e-7)
            assert err_bf16_legacy > 5e-4, f"Expected legacy BF16 sigmoid drift, got {err_bf16_legacy}"
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("bits", [4, 8])
def test_qwen4_fallback_shared_expert_gate_quantized_pre_and_post_pack_parity_cpu(bits: int) -> None:
    """Verify quantized `shared_expert_gate` uses exact FP32 dequant + hoisted router with 0.0 ULP pre/post-pack parity."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        h = 64
        cfg = _mini_cfg(hidden_size=h)
        moe = Qwen4SparseMoeBlock(cfg, fp32_router=True)
        moe.apply(lambda w: w.astype(mx.bfloat16))

        rng = np.random.default_rng(77 + bits)
        w_raw = mx.array(rng.normal(0.0, 0.2, size=(1, h)).astype(np.float32), dtype=mx.bfloat16)
        wq, sc, bi = mx.quantize(w_raw, group_size=64, bits=bits, mode="affine")
        q_sg = nn.QuantizedLinear(h, 1, bias=False, group_size=64, bits=bits, mode="affine")
        q_sg.weight, q_sg.scales, q_sg.biases = wq, sc, bi
        moe.shared_expert_gate = q_sg

        x = mx.array(rng.normal(0.0, 0.5, size=(6, h)).astype(np.float32), dtype=mx.bfloat16)

        w_deq_f32 = mx.dequantize(wq, sc, bi, group_size=64, bits=bits, mode="affine", dtype=mx.float32)
        ref_raw = np.asarray(x.astype(mx.float32), dtype=np.float64) @ np.asarray(w_deq_f32, dtype=np.float64).T
        ref_sig = 1.0 / (1.0 + np.exp(-ref_raw))

        _, _, _, sg_pre = moe.components(x)
        _, _, _, _, sg_pre_sorted = moe.components_sorted(x)
        _, _, _, sg_pre_exact = moe.components(x[None, :, :], exact=True)
        mx.eval(sg_pre, sg_pre_sorted, sg_pre_exact)

        moe.pack()
        _, _, _, sg_post = moe.components(x)
        _, _, _, _, sg_post_sorted = moe.components_sorted(x)
        _, _, _, sg_post_exact = moe.components(x[None, :, :], exact=True)
        mx.eval(sg_post, sg_post_sorted, sg_post_exact)

        for arr in (sg_pre, sg_pre_sorted, sg_pre_exact, sg_post, sg_post_sorted, sg_post_exact):
            assert arr.dtype == mx.float32
            np.testing.assert_array_equal(np.asarray(arr).view(np.uint32), np.asarray(sg_pre).view(np.uint32))
            assert float(np.max(np.abs(np.asarray(arr, dtype=np.float64) - ref_sig))) < 1e-6
    finally:
        mx.set_default_device(prev_dev)


def test_qwen4_shared_expert_gate_exact_type_guard_preserves_subclasses_and_t0_cpu() -> None:
    """Verify exact `type(...) is` guards never bypass `_SubLinear` / `_SubQuantizedLinear` overrides, and T=0 is safe."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        h = 64
        cfg = _mini_cfg(hidden_size=h)
        x = mx.ones((4, h), dtype=mx.bfloat16) * mx.array(0.25, dtype=mx.bfloat16)

        class _SubLinear(nn.Linear):
            def __init__(self, in_dims: int, out_dims: int) -> None:
                super().__init__(in_dims, out_dims, bias=False)
                self.calls = 0

            def __call__(self, inp: mx.array) -> mx.array:
                self.calls += 1
                return super().__call__(inp) + mx.array(2.5, dtype=inp.dtype)

        moe_lin = Qwen4SparseMoeBlock(cfg, fp32_router=True)
        moe_lin.apply(lambda w: w.astype(mx.bfloat16))
        sub_lin = _SubLinear(h, 1)
        sub_lin.weight = mx.zeros((1, h), dtype=mx.bfloat16)
        moe_lin.shared_expert_gate = sub_lin
        assert moe_lin._fast_sg_weight() is None

        _, _, _, sg_c = moe_lin.components(x, exact=False)
        _, _, _, _, sg_s = moe_lin.components_sorted(x)
        _, _, _, sg_e = moe_lin.components(x[None, :, :], exact=True)
        mx.eval(sg_c, sg_s, sg_e)
        # components(exact=False): +1 call, components_sorted: +1 call, components(exact=True, M=4): +4 row calls!
        assert sub_lin.calls == 6
        exp_val = float(1.0 / (1.0 + np.exp(-2.5)))
        for arr in (sg_c, sg_s, sg_e):
            assert arr.dtype == mx.float32
            np.testing.assert_allclose(np.asarray(arr), exp_val, atol=1e-5)

        class _SubQuantizedLinear(nn.QuantizedLinear):
            def __init__(self, in_dims: int, out_dims: int) -> None:
                super().__init__(in_dims, out_dims, bias=False, group_size=64, bits=8, mode="affine")
                self.calls = 0

            def __call__(self, inp: mx.array) -> mx.array:
                self.calls += 1
                return super().__call__(inp) + mx.array(-1.5, dtype=inp.dtype)

        moe_q = Qwen4SparseMoeBlock(cfg, fp32_router=True)
        moe_q.apply(lambda w: w.astype(mx.bfloat16))
        wq, sc, bi = mx.quantize(mx.zeros((1, h), dtype=mx.bfloat16), group_size=64, bits=8, mode="affine")
        sub_q = _SubQuantizedLinear(h, 1)
        sub_q.weight, sub_q.scales, sub_q.biases = wq, sc, bi
        moe_q.shared_expert_gate = sub_q
        moe_q.pack()
        assert moe_q._sg_w_bf16 is None
        assert moe_q._fast_sg_weight() is None

        _, _, _, sg_qc = moe_q.components(x, exact=False)
        _, _, _, sg_qe = moe_q.components(x[None, :, :], exact=True)
        mx.eval(sg_qc, sg_qe)
        assert sub_q.calls == 5
        exp_q = float(1.0 / (1.0 + np.exp(1.5)))
        for arr in (sg_qc, sg_qe):
            assert arr.dtype == mx.float32
            np.testing.assert_allclose(np.asarray(arr), exp_q, atol=1e-5)

        # Empty T=0 edge case for _project_shared_expert_gate_fp32.
        moe_plain = Qwen4SparseMoeBlock(cfg, fp32_router=True)
        moe_plain.apply(lambda w: w.astype(mx.bfloat16))
        x_empty = mx.zeros((0, h), dtype=mx.bfloat16)
        sg_empty = moe_plain._project_shared_expert_gate_fp32(x_empty)
        mx.eval(sg_empty)
        assert sg_empty.shape == (0, 1) and sg_empty.dtype == mx.float32
    finally:
        mx.set_default_device(prev_dev)


def test_qwen4_pack_sg_w_bf16_cache_identity_and_invalidation_cpu() -> None:
    """Verify `_fast_sg_weight()` never returns stale `_sg_w_bf16` after replacement/`update()` and `pack()` clears it."""
    from mlx.utils import tree_flatten

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        h = 64
        cfg = _mini_cfg(hidden_size=h)
        moe = Qwen4SparseMoeBlock(cfg, fp32_router=True)
        moe.apply(lambda w: w.astype(mx.bfloat16))

        def _make_q(val: float, *, bias: bool = False) -> nn.QuantizedLinear:
            w = mx.full((1, h), val, dtype=mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=64, bits=8, mode="affine")
            ql = nn.QuantizedLinear(h, 1, bias=bias, group_size=64, bits=8, mode="affine")
            ql.weight, ql.scales, ql.biases = wq, sc, bi
            if bias:
                ql.bias = mx.array([0.5], dtype=mx.bfloat16)
            return ql

        q1 = _make_q(0.25)
        moe.shared_expert_gate = q1
        moe.pack()
        assert moe._sg_w_bf16 is not None and moe._sg_w_bf16_key is not None
        assert moe._fast_sg_weight() is moe._sg_w_bf16
        param_keys = {k for k, _ in tree_flatten(moe.parameters())}
        assert "_sg_w_bf16" not in param_keys and "_sg_w_bf16_key" not in param_keys

        # (a1) Replacing shared_expert_gate with a new QuantizedLinear q2 MUST NOT return stale q1 cache!
        q2 = _make_q(-0.5)
        moe.shared_expert_gate = q2
        assert moe._fast_sg_weight() is None
        moe.pack()
        assert moe._fast_sg_weight() is moe._sg_w_bf16
        np.testing.assert_allclose(np.asarray(moe._sg_w_bf16.astype(mx.float32)), -0.5, atol=2e-2)

        # (a2) Mutating q2 tensors via moe.update(...) MUST invalidate the cached sidecar identity!
        q3 = _make_q(0.75)
        moe.update({"shared_expert_gate": {"weight": q3.weight, "scales": q3.scales, "biases": q3.biases}})
        assert moe._fast_sg_weight() is None

        # (b) Re-calling pack() after replacing with nn.Linear, biased QuantizedLinear, or subclass clears cache + key.
        class _SubQ(nn.QuantizedLinear):
            pass

        sub_q = _SubQ(h, 1, bias=False, group_size=64, bits=8, mode="affine")
        sub_q.weight, sub_q.scales, sub_q.biases = q1.weight, q1.scales, q1.biases

        for replacement, expect_fast_w in (
            (nn.Linear(h, 1, bias=False), True),
            (_make_q(0.1, bias=True), False),
            (sub_q, False),
        ):
            # Prime cache first
            moe.shared_expert_gate = _make_q(0.25)
            moe.pack()
            assert moe._sg_w_bf16 is not None and moe._sg_w_bf16_key is not None
            # Swap and re-pack: must clear private sidecar & key to None
            moe.shared_expert_gate = replacement
            moe.pack()
            assert moe._sg_w_bf16 is None and moe._sg_w_bf16_key is None
            if expect_fast_w:
                assert moe._fast_sg_weight() is replacement.weight
            else:
                assert moe._fast_sg_weight() is None
    finally:
        mx.set_default_device(prev_dev)
