"""Pure-CPU regression tests for untied `lm_head` `>= 8-bit` runtime quantization clamp (`fs-8n7v`)."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_qwen3 import FastQwen3Model, Qwen3Config


def _tiny_dense_cfg(*, tie_word_embeddings: bool, vocab_size: int = 128) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_word_embeddings,
        full_attention_interval=1,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=0,
    )


def _make_bf16_weights(cfg: Qwen3Config, *, seed: int = 17) -> dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return mx.ones((dim,), dtype=mx.bfloat16)

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = r_w(v, h)

    px = "model.layers.0"
    w[f"{px}.input_layernorm.weight"] = r_n(h)
    w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
    apx = f"{px}.self_attn"
    w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
    w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
    w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
    w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
    w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
    w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
    mpx = f"{px}.mlp"
    w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
    w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
    w[f"{mpx}.down_proj.weight"] = r_w(h, inter)
    mx.eval(*w.values())
    return w


def test_untied_lm_head_clamps_runtime_quantize_bits_to_8bit_cpu() -> None:
    """`quantize_bf16_bits < 8` clamps untied `lm_head` and `embed_tokens` to 8-bit while keeping trunk low-bit."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _tiny_dense_cfg(tie_word_embeddings=False, vocab_size=128)
        weights = _make_bf16_weights(cfg, seed=19)

        for req_bits in (4, 3):
            model = FastQwen3Model(
                cfg,
                weights,
                enable_fusion=False,
                quantize_bf16_bits=req_bits,
                quantize_group_size=64,
                enable_mpp_linear=False,
            )
            assert isinstance(model.embed_tokens, nn.QuantizedEmbedding)
            assert model.embed_tokens.bits == 8
            assert isinstance(model.lm_head, nn.QuantizedLinear)
            assert model.lm_head.bits == 8

            # Verify trunk projections still receive the requested lower bitwidth
            trunk_o = model.layers[0].self_attn.o_proj
            trunk_down = model.layers[0].mlp.down_proj
            assert isinstance(trunk_o, nn.QuantizedLinear)
            assert trunk_o.bits == req_bits
            assert isinstance(trunk_down, nn.QuantizedLinear)
            assert trunk_down.bits == req_bits

            h = mx.ones((1, 2, cfg.hidden_size), dtype=mx.bfloat16)
            logits = model.project_logits(h)
            mx.eval(logits)
            assert logits.shape == (1, 2, cfg.vocab_size)
            assert bool(mx.all(mx.isfinite(logits)).item())
    finally:
        mx.set_default_device(prev_dev)


def test_untied_lm_head_vocab_remap_and_unquantized_none_cpu() -> None:
    """Vocab-remapped untied `lm_head` + `_cold_lm_head` both stay >= 8-bit, and `None` stays BF16 `nn.Linear`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _tiny_dense_cfg(tie_word_embeddings=False, vocab_size=128)
        weights = _make_bf16_weights(cfg, seed=23)
        remap = SimpleNamespace(vocab_size=64, new_to_old=np.arange(64, dtype=np.int32))

        model_q = FastQwen3Model(
            cfg,
            weights,
            vocab_remap=remap,
            enable_fusion=False,
            quantize_bf16_bits=4,
            quantize_group_size=64,
            enable_mpp_linear=False,
        )
        assert isinstance(model_q.embed_tokens, nn.QuantizedEmbedding)
        assert model_q.embed_tokens.bits == 8
        assert isinstance(model_q.lm_head, nn.QuantizedLinear)
        assert model_q.lm_head.bits == 8
        assert model_q.lm_head.weight.shape[0] == 64
        assert isinstance(model_q._cold_lm_head, nn.QuantizedLinear)
        assert model_q._cold_lm_head.bits == 8

        model_bf16 = FastQwen3Model(
            cfg,
            weights,
            enable_fusion=False,
            quantize_bf16_bits=None,
            enable_mpp_linear=False,
        )
        assert isinstance(model_bf16.embed_tokens, nn.Embedding)
        assert isinstance(model_bf16.lm_head, nn.Linear)
    finally:
        mx.set_default_device(prev_dev)


def test_tied_word_embeddings_unaffected_and_clamped_to_8bit_cpu() -> None:
    """`tie_word_embeddings=True` keeps `lm_head=None` and clamps tied `embed_tokens` to 8-bit."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _tiny_dense_cfg(tie_word_embeddings=True, vocab_size=128)
        weights = _make_bf16_weights(cfg, seed=29)

        model = FastQwen3Model(
            cfg,
            weights,
            enable_fusion=False,
            quantize_bf16_bits=4,
            quantize_group_size=64,
            enable_mpp_linear=False,
        )
        assert model.lm_head is None
        assert isinstance(model.embed_tokens, nn.QuantizedEmbedding)
        assert model.embed_tokens.bits == 8

        h = mx.ones((1, 2, cfg.hidden_size), dtype=mx.bfloat16)
        logits = model.project_logits(h)
        mx.eval(logits)
        assert logits.shape == (1, 2, cfg.vocab_size)
        assert bool(mx.all(mx.isfinite(logits)).item())
    finally:
        mx.set_default_device(prev_dev)
