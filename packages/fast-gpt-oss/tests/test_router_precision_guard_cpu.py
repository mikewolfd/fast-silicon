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
    assert packed["r_w_f32"] is not None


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
