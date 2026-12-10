"""Pure-CPU unit tests for fs-qybv stateless FlashSDPA + RK3 ODE mid-stack looping in FastQwen3Model."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.model as q3_model
from fast_qwen3.model import FastQwen3Model, Qwen3Config


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev_dev)


def _build_tiny_hybrid_model(*, num_layers: int = 8, head_dim: int = 256, seed: int = 17) -> FastQwen3Model:
    """Build a minimal 8-layer Qwen3.5 hybrid (3 GDN + 1 FullAttn x 2) with D=256 to exercise SDPA guards."""
    rng = np.random.default_rng(seed)
    hidden = 64
    inter = 96
    vocab = 128
    n_q = 2
    n_kv = 1
    gdn_k_h = 2
    gdn_v_h = 2
    gdn_dk = 16
    gdn_dv = 16
    conv_k = 4
    layer_types = ["linear_attention" if (i % 4) != 3 else "full_attention" for i in range(num_layers)]

    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=num_layers,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        tie_word_embeddings=True,
        attention_bias=False,
        layer_types=layer_types,
        linear_conv_kernel_dim=conv_k,
        linear_key_head_dim=gdn_dk,
        linear_value_head_dim=gdn_dv,
        linear_num_key_heads=gdn_k_h,
        linear_num_value_heads=gdn_v_h,
    )

    def _w(shape: tuple[int, ...], scale: float = 0.08) -> mx.array:
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32), dtype=mx.bfloat16)

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": _w((vocab, hidden), 0.2),
        "model.norm.weight": mx.ones((hidden,), dtype=mx.bfloat16),
    }
    key_dim = gdn_k_h * gdn_dk
    val_dim = gdn_v_h * gdn_dv
    conv_dim = 2 * key_dim + val_dim

    for i in range(num_layers):
        px = f"model.layers.{i}"
        weights[f"{px}.input_layernorm.weight"] = mx.ones((hidden,), dtype=mx.bfloat16)
        weights[f"{px}.post_attention_layernorm.weight"] = mx.ones((hidden,), dtype=mx.bfloat16)
        weights[f"{px}.mlp.gate_proj.weight"] = _w((inter, hidden))
        weights[f"{px}.mlp.up_proj.weight"] = _w((inter, hidden))
        weights[f"{px}.mlp.down_proj.weight"] = _w((hidden, inter))
        if layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            weights[f"{gpx}.in_proj_qkv.weight"] = _w((conv_dim, hidden))
            weights[f"{gpx}.in_proj_z.weight"] = _w((val_dim, hidden))
            weights[f"{gpx}.in_proj_b.weight"] = _w((gdn_v_h, hidden))
            weights[f"{gpx}.in_proj_a.weight"] = _w((gdn_v_h, hidden))
            weights[f"{gpx}.out_proj.weight"] = _w((hidden, val_dim))
            weights[f"{gpx}.conv1d.weight"] = _w((conv_dim, conv_k, 1))
            weights[f"{gpx}.dt_bias"] = mx.zeros((gdn_v_h,), dtype=mx.float32)
            weights[f"{gpx}.A_log"] = mx.zeros((gdn_v_h,), dtype=mx.float32)
            weights[f"{gpx}.norm.weight"] = mx.ones((gdn_dv,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            q_dim = n_q * head_dim
            kv_dim = n_kv * head_dim
            weights[f"{apx}.q_proj.weight"] = _w((2 * q_dim, hidden))
            weights[f"{apx}.k_proj.weight"] = _w((kv_dim, hidden))
            weights[f"{apx}.v_proj.weight"] = _w((kv_dim, hidden))
            weights[f"{apx}.o_proj.weight"] = _w((hidden, q_dim))
            weights[f"{apx}.q_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
            weights[f"{apx}.k_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)

    model = FastQwen3Model(cfg, weights, enable_fusion=False, enable_mpp_linear=False)
    return model


def test_stateless_rk3_bypasses_safe_training_sdpa_and_matches_k1_identity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stateless_flash_sdpa=True bypasses safe_training_sdpa on D=256 and matches K=1 identity."""
    model = _build_tiny_hybrid_model(num_layers=8, head_dim=256)
    inp = mx.array([[3, 17, 42, 7, 19, 88]], dtype=mx.int32)

    safe_sdpa_calls = 0
    orig_safe_sdpa = q3_model.safe_training_sdpa

    def _counting_safe_sdpa(*args: Any, **kwargs: Any) -> mx.array:
        nonlocal safe_sdpa_calls
        safe_sdpa_calls += 1
        return orig_safe_sdpa(*args, **kwargs)

    monkeypatch.setattr(q3_model, "safe_training_sdpa", _counting_safe_sdpa)

    # 1. Default uncached forward_hidden STILL uses safe_training_sdpa on D=256 (training VJP guard preserved).
    h_train = model.forward_hidden(inp, None, exact_order=False)
    mx.eval(h_train)
    assert safe_sdpa_calls == 2  # layers 3 and 7 are full_attention

    # 2. Stateless RK3 hook MUST bypass safe_training_sdpa (0 calls!) and match K=1 identity.
    safe_sdpa_calls = 0
    h_rk1 = model.forward_hidden_stateless_rk3(
        inp, start_layer=4, end_layer=7, k_steps=1, beta=1.0, exact_order=False
    )
    mx.eval(h_rk1)
    assert safe_sdpa_calls == 0

    diff_k1 = float(mx.max(mx.abs(h_train.astype(mx.float32) - h_rk1.astype(mx.float32))).item())
    assert diff_k1 <= 0.05  # 1-ULP BF16 flash vs FP32 materialized safe_training_sdpa

    # On D=64 (where both paths call mx.fast.scaled_dot_product_attention), K=1 beta=1.0 is 0.0 ULP exact!
    m64 = _build_tiny_hybrid_model(num_layers=8, head_dim=64)
    h64_ref = m64.forward_hidden(inp, None, exact_order=False)
    h64_rk1 = m64.forward_hidden_stateless_rk3(
        inp, start_layer=4, end_layer=7, k_steps=1, beta=1.0, exact_order=False
    )
    mx.eval(h64_ref, h64_rk1)
    assert float(mx.max(mx.abs(h64_ref.astype(mx.float32) - h64_rk1.astype(mx.float32))).item()) == 0.0

    # 3. Single-token sequence (s_len == 1) works cleanly with mask=None fast path.
    h_s1 = model.forward_hidden_stateless_rk3(
        mx.array([[5]], dtype=mx.int32), start_layer=4, end_layer=7, k_steps=3, beta=0.0
    )
    mx.eval(h_s1)
    assert h_s1.shape == (1, 1, 64)
    assert bool(mx.all(mx.isfinite(h_s1)).item())


def test_stateless_flash_sdpa_apple10_cpu_safety_and_two_regime_gpu_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1 regression: force_fused=True is disabled on mx.cpu (Apple10/M5) and two-regime/dtype gated on GPU."""
    monkeypatch.setattr(q3_model, "detect_apple10_d256_force_fused", lambda: True)
    model = _build_tiny_hybrid_model(num_layers=8, head_dim=256)
    attn = model.layers[3].self_attn
    assert attn._use_apple10_force_fused is True

    sdpa_records: list[dict[str, Any]] = []
    orig_sdpa = mx.fast.scaled_dot_product_attention

    def _spy_sdpa(q: mx.array, k: mx.array, v: mx.array, **kwargs: Any) -> mx.array:
        sdpa_records.append(
            {
                "s_len": int(q.shape[2]),
                "dtype": q.dtype,
                "force_fused": bool(kwargs.get("force_fused", False)),
                "mask": kwargs.get("mask"),
            }
        )
        # Always delegate safely to CPU SDPA without force_fused so the mocked-GPU test executes on CPU.
        clean_kw = {kk: vv for kk, vv in kwargs.items() if kk != "force_fused"}
        return orig_sdpa(q, k, v, **clean_kw)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)

    # 1. Under mx.cpu with detect_apple10_d256_force_fused() == True: MUST NOT crash and force_fused MUST be False.
    inp_cpu = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    h_cpu = model.forward_hidden_stateless_rk3(inp_cpu, start_layer=4, end_layer=7, k_steps=2, beta=0.0)
    mx.eval(h_cpu)
    assert len(sdpa_records) == 3  # layer 3 (1x) + layer 7 (2x)
    assert all(rec["force_fused"] is False for rec in sdpa_records)

    # 2. Under mocked GPU device (gqa = num_q_heads // num_kv_heads = 2):
    #    - s_len=16 (16*2 = 32 <= 32, bf16) -> force_fused=True
    #    - s_len=32 (32*2 = 64 > 32 and < 128, bf16) -> force_fused=False (mid-band excluded)
    #    - s_len=128 (s_len >= 128, bf16) -> force_fused=True
    #    - s_len=16 (fp32) -> force_fused=False (FP32 excluded)
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))

    for s_len, dtype, exp_ff in (
        (16, mx.bfloat16, True),
        (32, mx.bfloat16, False),
        (128, mx.bfloat16, True),
        (16, mx.float32, False),
    ):
        sdpa_records.clear()
        x = mx.zeros((1, s_len, 64), dtype=dtype)
        # Ensure q dtype matches `dtype` by passing FP32 weights only when testing FP32 exclusion,
        # or directly verifying q.dtype produced by q_norm.
        if dtype == mx.float32:
            orig_qn = attn.q_norm
            monkeypatch.setattr(attn, "q_norm", lambda t: t.astype(mx.float32))
            try:
                out = attn(x, None, attn_mask="causal", stateless_flash_sdpa=True)
                mx.eval(out)
            finally:
                monkeypatch.setattr(attn, "q_norm", orig_qn)
        else:
            out = attn(x, None, attn_mask="causal", stateless_flash_sdpa=True)
            mx.eval(out)
        assert len(sdpa_records) == 1
        assert sdpa_records[0]["s_len"] == s_len
        assert sdpa_records[0]["dtype"] == dtype
        assert sdpa_records[0]["force_fused"] is exp_ff


def test_stateless_rk3_exact_ode_math_loop_counts_and_keep_from_col_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact 0.0-ULP Algorithm-3 ODE stepping, per-layer call counts, beta blending, and keep_from_col."""
    model = _build_tiny_hybrid_model(num_layers=8, head_dim=64)
    inp = mx.array([[1, 5, 9, 12, 24]], dtype=mx.int32)

    counts = [0] * len(model.layers)
    layer_id_map = {id(layer): idx for idx, layer in enumerate(model.layers)}
    orig_cls_call = q3_model.Qwen3DecoderBlock.__call__

    h = model.embed_tokens(inp)
    for i in range(4):
        h = orig_cls_call(model.layers[i], h, None, attn_mask="causal", exact_order=False, stateless_flash_sdpa=True)
    h0 = h

    def _win(x: mx.array) -> mx.array:
        for i in range(4, 8):
            x = orig_cls_call(model.layers[i], x, None, attn_mask="causal", exact_order=False, stateless_flash_sdpa=True)
        return x

    x_tilde = _win(h0)
    step = 1.0 / 3.0
    h_cur = (h0.astype(mx.float32) + step * (x_tilde.astype(mx.float32) - h0.astype(mx.float32))).astype(h0.dtype)
    for _ in range(2):
        g_h = _win(h_cur)
        h_cur = (h_cur.astype(mx.float32) + step * (g_h.astype(mx.float32) - h_cur.astype(mx.float32))).astype(
            h0.dtype
        )
    ref_b0 = model.norm(h_cur)
    ref_b05 = model.norm((0.5 * x_tilde.astype(mx.float32) + 0.5 * h_cur.astype(mx.float32)).astype(h0.dtype))
    mx.eval(ref_b0, ref_b05)

    def _counting_call(self_blk: Any, *args: Any, **kwargs: Any) -> mx.array:
        idx = layer_id_map.get(id(self_blk))
        if idx is not None:
            counts[idx] += 1
        return orig_cls_call(self_blk, *args, **kwargs)

    monkeypatch.setattr(q3_model.Qwen3DecoderBlock, "__call__", _counting_call)

    got_b0 = model.forward_hidden_stateless_rk3(inp, start_layer=4, end_layer=7, k_steps=3, beta=0.0)
    got_b0_last = model.forward_hidden_stateless_rk3(
        inp, start_layer=4, end_layer=7, k_steps=3, beta=0.0, keep_from_col=4
    )
    mx.eval(got_b0, got_b0_last)

    assert counts == [2, 2, 2, 2, 6, 6, 6, 6]
    assert float(mx.max(mx.abs(ref_b0.astype(mx.float32) - got_b0.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(got_b0[:, -1:, :].astype(mx.float32) - got_b0_last.astype(mx.float32))).item()) == 0.0

    got_b05 = model.forward_hidden_stateless_rk3(inp, start_layer=4, end_layer=7, k_steps=3, beta=0.5)
    mx.eval(got_b05)
    assert float(mx.max(mx.abs(ref_b05.astype(mx.float32) - got_b05.astype(mx.float32))).item()) == 0.0


def test_stateless_rk3_validation_preforward_failfast_and_exception_safe_reset_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate pre-forward bounds/type checks (0 block calls on bad args) and exception-safe ContextVar reset."""
    model = _build_tiny_hybrid_model(num_layers=8, head_dim=64)
    inp = mx.array([[1, 2, 3]], dtype=mx.int32)

    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "1")
    h = model.forward_hidden_stateless_rk3(inp, start_layer=2, end_layer=5, k_steps=2, beta=0.0)
    mx.eval(h)
    assert os.environ.get("FAST_QWEN3_USE_GDN_METAL") == "1"
    assert q3_model._GDN_FORCE_NATIVE.get() is False

    # Spy decoder blocks to ensure ALL validation failures fail fast BEFORE executing any layer!
    block_calls = 0
    orig_cls_call = q3_model.Qwen3DecoderBlock.__call__

    def _spy_block(self_blk: Any, *args: Any, **kwargs: Any) -> mx.array:
        nonlocal block_calls
        block_calls += 1
        return orig_cls_call(self_blk, *args, **kwargs)

    monkeypatch.setattr(q3_model.Qwen3DecoderBlock, "__call__", _spy_block)

    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({"input_ids": inp, "start_layer": -1, "end_layer": 3}, "start_layer"),
        ({"input_ids": inp, "start_layer": 6, "end_layer": 4}, "start_layer"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 8}, "start_layer"),
        ({"input_ids": inp, "start_layer": 1.5, "end_layer": 3}, "integers"),
        ({"input_ids": inp, "start_layer": 1, "end_layer": 3.5}, "integers"),
        ({"input_ids": inp, "start_layer": True, "end_layer": 3}, "integers"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "k_steps": 0}, "k_steps"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "k_steps": 2.5}, "k_steps"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "k_steps": True}, "k_steps"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "beta": -0.1}, "beta"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "beta": 1.5}, "beta"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "beta": float("nan")}, "beta"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "beta": float("inf")}, "beta"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "beta": True}, "beta"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "keep_from_col": -1}, "keep_from_col"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "keep_from_col": 3}, "keep_from_col"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "keep_from_col": True}, "keep_from_col"),
        ({"input_ids": inp, "start_layer": 0, "end_layer": 3, "keep_from_col": 1.5}, "keep_from_col"),
        ({"input_ids": mx.zeros((1, 0), dtype=mx.int32), "start_layer": 0, "end_layer": 3}, "non-empty"),
        ({"input_ids": None, "inputs_embeds": mx.zeros((1, 0, 64), dtype=mx.bfloat16), "start_layer": 0, "end_layer": 3}, "non-empty"),
        ({"input_ids": None, "inputs_embeds": mx.zeros((3, 64), dtype=mx.bfloat16), "start_layer": 0, "end_layer": 3}, "3D"),
        ({"input_ids": None, "start_layer": 0, "end_layer": 3}, "Either input_ids or inputs_embeds"),
    ]
    for kwargs, match_s in bad_cases:
        with pytest.raises(ValueError, match=match_s):
            model.forward_hidden_stateless_rk3(**kwargs)
    assert block_calls == 0

    # Exception-safe _GDN_FORCE_NATIVE.reset(tok): ContextVar resets cleanly if a layer throws mid-forward!
    def _boom_block(self_blk: Any, *args: Any, **kwargs: Any) -> mx.array:
        assert q3_model._GDN_FORCE_NATIVE.get() is True
        raise RuntimeError("injected layer failure")

    monkeypatch.setattr(q3_model.Qwen3DecoderBlock, "__call__", _boom_block)
    with pytest.raises(RuntimeError, match="injected layer failure"):
        model.forward_hidden_stateless_rk3(inp, start_layer=2, end_layer=5, k_steps=2, beta=0.0)
    assert q3_model._GDN_FORCE_NATIVE.get() is False
