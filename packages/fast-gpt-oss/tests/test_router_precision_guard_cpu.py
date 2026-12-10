"""Pure-CPU tests for `fast-gpt-oss` MoE router precision guard (`fs-8n7v`, zero GPU)."""

from __future__ import annotations

import warnings

import mlx.core as mx
import numpy as np
import pytest

from fast_gpt_oss.model import (
    FastGptOssModel,
    pack_gpt_oss_layer_tensors,
)


def _make_layer_weights(*, quantize_router: bool) -> dict[str, np.ndarray]:
    h, q_dim, kv_dim, d_ff, n_exp = 256, 512, 64, 256, 8
    w: dict[str, np.ndarray] = {
        "model.layers.0.input_layernorm.weight": np.ones(h, dtype=np.float16),
        "model.layers.0.post_attention_layernorm.weight": np.ones(h, dtype=np.float16),
        "model.layers.0.self_attn.sinks": np.zeros(8, dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": np.ones((q_dim, 32), dtype=np.uint32),
        "model.layers.0.self_attn.q_proj.scales": np.ones((q_dim, 4), dtype=np.float16),
        "model.layers.0.self_attn.q_proj.biases": np.zeros((q_dim, 4), dtype=np.float16),
        "model.layers.0.self_attn.q_proj.bias": np.zeros(q_dim, dtype=np.float16),
        "model.layers.0.self_attn.k_proj.weight": np.ones((kv_dim, 32), dtype=np.uint32),
        "model.layers.0.self_attn.k_proj.scales": np.ones((kv_dim, 4), dtype=np.float16),
        "model.layers.0.self_attn.k_proj.biases": np.zeros((kv_dim, 4), dtype=np.float16),
        "model.layers.0.self_attn.k_proj.bias": np.zeros(kv_dim, dtype=np.float16),
        "model.layers.0.self_attn.v_proj.weight": np.ones((kv_dim, 32), dtype=np.uint32),
        "model.layers.0.self_attn.v_proj.scales": np.ones((kv_dim, 4), dtype=np.float16),
        "model.layers.0.self_attn.v_proj.biases": np.zeros((kv_dim, 4), dtype=np.float16),
        "model.layers.0.self_attn.v_proj.bias": np.zeros(kv_dim, dtype=np.float16),
        "model.layers.0.self_attn.o_proj.weight": np.ones((h, 64), dtype=np.uint32),
        "model.layers.0.self_attn.o_proj.scales": np.ones((h, 8), dtype=np.float16),
        "model.layers.0.self_attn.o_proj.biases": np.zeros((h, 8), dtype=np.float16),
        "model.layers.0.self_attn.o_proj.bias": np.zeros(h, dtype=np.float16),
        "model.layers.0.mlp.router.bias": np.zeros(n_exp, dtype=np.float16),
        "model.layers.0.mlp.experts.gate_proj.weight": np.ones((n_exp, d_ff, 8, 4), dtype=np.uint32),
        "model.layers.0.mlp.experts.gate_proj.scales": np.full((n_exp, d_ff, 8), 127, dtype=np.uint8),
        "model.layers.0.mlp.experts.gate_proj.bias": np.zeros((n_exp, d_ff), dtype=np.float16),
        "model.layers.0.mlp.experts.up_proj.weight": np.ones((n_exp, d_ff, 8, 4), dtype=np.uint32),
        "model.layers.0.mlp.experts.up_proj.scales": np.full((n_exp, d_ff, 8), 127, dtype=np.uint8),
        "model.layers.0.mlp.experts.up_proj.bias": np.zeros((n_exp, d_ff), dtype=np.float16),
        "model.layers.0.mlp.experts.down_proj.weight": np.ones((n_exp, d_ff, 8, 4), dtype=np.uint32),
        "model.layers.0.mlp.experts.down_proj.scales": np.full((n_exp, d_ff, 8), 127, dtype=np.uint8),
        "model.layers.0.mlp.experts.down_proj.bias": np.zeros((n_exp, d_ff), dtype=np.float16),
    }
    if quantize_router:
        w["model.layers.0.mlp.router.weight"] = np.ones((n_exp, 64), dtype=np.uint32)
        w["model.layers.0.mlp.router.scales"] = np.ones((n_exp, 4), dtype=np.float16)
        w["model.layers.0.mlp.router.biases"] = np.zeros((n_exp, 4), dtype=np.float16)
    else:
        w["model.layers.0.mlp.router.weight"] = np.ones((n_exp, h), dtype=np.float16)
    return w


def test_pack_layer_unquantized_router_emits_zero_warnings_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", raising=False)
    monkeypatch.delenv("FAST_SILICON_STRICT_ROUTER_DTYPE", raising=False)
    w = _make_layer_weights(quantize_router=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        packed = pack_gpt_oss_layer_tensors(
            w, 0, "sliding_attention", 256, 512, allow_quantized_router=False
        )
    assert len(rec) == 0
    assert packed["r_quant"] is False
    assert "r_w_f32" not in packed
    assert packed["r_w"].dtype == np.float16


def test_pack_layer_quantized_router_warns_and_strict_raises_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", raising=False)
    monkeypatch.delenv("FAST_SILICON_STRICT_ROUTER_DTYPE", raising=False)
    w = _make_layer_weights(quantize_router=True)

    # 1. Default allow_quantized_router=True -> explicit UserWarning explaining 3 dB/bit router tie-cliff
    with pytest.warns(UserWarning, match=r"3 dB/bit router tie-cliff.*dead-ends-registry\.md:L39"):
        packed = pack_gpt_oss_layer_tensors(w, 0, "sliding_attention", 256, 512)
    assert packed["r_quant"] is True
    assert packed["r_bits"] == 8
    assert packed["_r_quant_checked"] is True

    # 2. Explicit strict allow_quantized_router=False -> ValueError
    with pytest.raises(ValueError, match=r"3 dB/bit router tie-cliff"):
        pack_gpt_oss_layer_tensors(
            w, 0, "sliding_attention", 256, 512, allow_quantized_router=False
        )

    # 3. Env var FAST_SILICON_STRICT_ROUTER_DTYPE=1 -> ValueError even when allow_quantized_router=True
    monkeypatch.setenv("FAST_SILICON_STRICT_ROUTER_DTYPE", "1")
    with pytest.raises(ValueError, match=r"3 dB/bit router tie-cliff"):
        pack_gpt_oss_layer_tensors(w, 0, "sliding_attention", 256, 512)

    # 4. Env var FAST_SILICON_ALLOW_QUANTIZED_ROUTER=1 silences warning (when allow_quantized_router=True),
    #    but explicit allow_quantized_router=False still fails closed!
    monkeypatch.setenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", "1")
    with warnings.catch_warnings(record=True) as rec_ok:
        warnings.simplefilter("always")
        pack_gpt_oss_layer_tensors(w, 0, "sliding_attention", 256, 512)
    assert len(rec_ok) == 0

    with pytest.raises(ValueError, match=r"3 dB/bit router tie-cliff"):
        pack_gpt_oss_layer_tensors(
            w, 0, "sliding_attention", 256, 512, allow_quantized_router=False
        )


def test_route_f32_direct_quantized_router_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct `_route_f32` calls on unchecked quantized router dicts warn once or raise when strict (CPU-only)."""
    monkeypatch.delenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", raising=False)
    monkeypatch.delenv("FAST_SILICON_STRICT_ROUTER_DTYPE", raising=False)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(7)
        h_dim, n_exp = 64, 8
        rw_f32 = mx.array(rng.normal(0.0, 0.05, (n_exp, h_dim)).astype(np.float32))
        rq_w, rq_s, rq_b = mx.quantize(rw_f32, group_size=64, bits=8, mode="affine")
        mx.eval(rq_w, rq_s, rq_b)

        stub = object.__new__(FastGptOssModel)
        stub._kernels = None
        stub.H = h_dim
        stub.eps = 1e-5
        stub.num_local_experts = n_exp
        stub.allow_quantized_router = True
        stub._route_c = lambda rl: (
            mx.argpartition(rl, kth=-4, axis=-1)[..., -4:],
            mx.softmax(
                mx.take_along_axis(rl, mx.argpartition(rl, kth=-4, axis=-1)[..., -4:], axis=-1),
                axis=-1,
            ),
        )

        ld_q = {
            "pa_ln": mx.ones((h_dim,), dtype=mx.bfloat16),
            "r_quant": True,
            "r_w": rq_w,
            "r_s": rq_s,
            "r_b": rq_b,
            "r_gs": 64,
            "r_bits": 8,
            "r_bias": mx.zeros((n_exp,), dtype=mx.float16),
            "r_bias_f32": mx.zeros((n_exp,), dtype=mx.float32),
        }
        h_in = mx.array(rng.normal(0.0, 0.1, (1, 2, h_dim)).astype(np.float32), dtype=mx.bfloat16)

        # First call warns once and sets _r_quant_checked=True
        with pytest.warns(UserWarning, match=r"3 dB/bit router tie-cliff"):
            pn, inds, scores = stub._route_f32(h_in, ld_q)
            mx.eval(pn, inds, scores)
        assert ld_q["_r_quant_checked"] is True

        # Second call does NOT re-warn
        with warnings.catch_warnings(record=True) as rec2:
            warnings.simplefilter("always")
            pn2, inds2, scores2 = stub._route_f32(h_in, ld_q)
            mx.eval(pn2, inds2, scores2)
        assert len(rec2) == 0

        # Strict allow_quantized_router=False raises ValueError on unchecked quantized router
        stub.allow_quantized_router = False
        ld_q_strict = dict(ld_q)
        ld_q_strict.pop("_r_quant_checked", None)
        with pytest.raises(ValueError, match=r"3 dB/bit router tie-cliff"):
            stub._route_f32(h_in, ld_q_strict)
    finally:
        mx.set_default_device(prev_dev)


def test_pack_layer_no_r_w_f32_and_exact_neg_inf_swa_mask_cpu() -> None:
    """Verify dead `r_w_f32` copy is absent, BF16 router weight is preserved, and SWA mask uses exact `-inf`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        w_np = _make_layer_weights(quantize_router=False)
        w_mx: dict[str, mx.array] = {}
        for k, v in w_np.items():
            if k == "model.layers.0.mlp.router.weight":
                w_mx[k] = mx.array(v.astype(np.float32), dtype=mx.bfloat16)
            elif v.dtype == np.float16:
                w_mx[k] = mx.array(v, dtype=mx.float16)
            else:
                w_mx[k] = mx.array(v)
        packed = pack_gpt_oss_layer_tensors(
            w_mx,
            0,
            "sliding_attention",
            256,
            512,
            f16_dtype=mx.float16,
            f32_dtype=mx.float32,
            bf16_dtype=mx.bfloat16,
            allow_quantized_router=False,
        )
        assert "r_w_f32" not in packed
        assert packed["r_w"].dtype == mx.bfloat16

        # `_route_f32` reads BF16 `r_w` directly via `moe_gate_logits_fp32` without `r_w_f32`
        stub = object.__new__(FastGptOssModel)
        stub._kernels = None
        stub.H = 256
        stub.eps = 1e-5
        stub.num_local_experts = 8
        stub.swa = 4
        stub.scale = 64**-0.5
        stub._is_m5_nax_moe = True
        stub.allow_quantized_router = False
        stub._route_c = lambda rl: (
            mx.argpartition(rl, kth=-4, axis=-1)[..., -4:],
            mx.softmax(
                mx.take_along_axis(rl, mx.argpartition(rl, kth=-4, axis=-1)[..., -4:], axis=-1),
                axis=-1,
            ),
        )
        h_in = mx.ones((2, 256), dtype=mx.bfloat16) * 0.25
        pn, inds, scores = stub._route_f32(h_in, packed)
        mx.eval(pn, inds, scores)
        assert scores.dtype == mx.float32
        assert np.all(np.isfinite(np.asarray(scores)))

        # `_make_swa_additive_mask`: 'causal' for kv_len <= swa, exact 0.0 / -inf for kv_len > swa
        assert stub._make_swa_additive_mask(4, 4, mx.float16) == "causal"
        for dt in (mx.float16, mx.bfloat16):
            mask = stub._make_swa_additive_mask(3, 8, dt)
            mx.eval(mask)
            assert mask.dtype == dt
            m_np = np.asarray(mask.astype(mx.float32))
            assert m_np.shape == (3, 8)
            # Every row has at least one unmasked 0.0 entry; all masked entries are exact -inf (never -40000.0).
            assert np.all(np.any(m_np == 0.0, axis=-1))
            masked_vals = m_np[m_np != 0.0]
            assert masked_vals.size > 0 and np.all(np.isneginf(masked_vals))

            # Verify SDPA with exact -inf SWA mask and sinks produces zero NaNs!
            rng = np.random.default_rng(123)
            q = mx.array(rng.normal(0.0, 0.2, (1, 4, 3, 64)).astype(np.float32), dtype=dt)
            k = mx.array(rng.normal(0.0, 0.2, (1, 1, 8, 64)).astype(np.float32), dtype=dt)
            v = mx.array(rng.normal(0.0, 0.2, (1, 1, 8, 64)).astype(np.float32), dtype=dt)
            sinks = mx.zeros((4,), dtype=dt)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=stub.scale, mask=mask, sinks=sinks)
            mx.eval(out)
            out_np = np.asarray(out.astype(mx.float32))
            assert np.all(np.isfinite(out_np))
    finally:
        mx.set_default_device(prev_dev)
