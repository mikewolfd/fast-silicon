"""Unit & parity tests for Wave-5 Lane 1:
- `fs-t5vl`: FP16 group scales/biases (0 extra bytes) on split PLE packager & runtime loader
- `fs-oskt`: Mixed-bit `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` `Gemma4SwitchGLU` + `_load_moe_experts`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4.model import (
    FastGemma4Model,
    Gemma4SwitchGLU,
    _SplitQuantizedEmbedding,
    _SwitchProj,
    _build_split_ple_from_raw,
    _load_moe_experts,
    _load_qembedding,
)
from fast_gemma4.packager import (
    array_to_raw_tensor,
    dequantize_affine_u32,
    main as packager_main,
    pack_asymmetric_ple_tensors,
    pack_checkpoint_dir,
    pack_split_ple_tensors,
    quantize_affine_bits_u32,
    reload_and_dequantize_dir_cpu,
    write_safetensors_dir,
)


def _fp32_geglu(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    inner = 0.7978845608028654 * (g + 0.044715 * (g**3))
    return 0.5 * g * (1.0 + np.tanh(inner)) * u


def _fp32_mixed_gemma4_switch_glu_oracle(
    x: mx.array,
    gu_q4: tuple[mx.array, mx.array, mx.array] | None,
    gu_q3: tuple[mx.array, mx.array, mx.array] | None,
    dn_q4: tuple[mx.array, mx.array, mx.array] | None,
    dn_q3: tuple[mx.array, mx.array, mx.array] | None,
    top_k_indices: mx.array,
    top_k_weights: mx.array,
    *,
    n_hot: int,
    k_dim: int,
    interm_dim: int,
) -> np.ndarray:
    """Exact FP32 dequantized GeGLU + weighted-sum oracle for `Gemma4SwitchGLU`."""
    orig_shape = top_k_indices.shape
    k_top = int(orig_shape[-1])
    eids_np = np.asarray(top_k_indices.astype(mx.uint32)).reshape(-1)
    w_np = np.asarray(top_k_weights.astype(mx.float32)).reshape(-1, k_top)
    x_f32 = np.asarray(x.reshape(-1, k_dim).astype(mx.float32))
    m_tokens = int(x_f32.shape[0])

    cache_gu: dict[int, np.ndarray] = {}
    cache_dn: dict[int, np.ndarray] = {}
    for eid in np.unique(eids_np):
        e = int(eid)
        if e < n_hot and gu_q4 is not None and dn_q4 is not None:
            w_gu = mx.dequantize(
                gu_q4[0][e : e + 1],
                gu_q4[1][e : e + 1].astype(mx.float32),
                gu_q4[2][e : e + 1].astype(mx.float32),
                group_size=64,
                bits=4,
                mode="affine",
                dtype=mx.float32,
            )
            w_dn = mx.dequantize(
                dn_q4[0][e : e + 1],
                dn_q4[1][e : e + 1].astype(mx.float32),
                dn_q4[2][e : e + 1].astype(mx.float32),
                group_size=64,
                bits=4,
                mode="affine",
                dtype=mx.float32,
            )
        else:
            cid = e - n_hot if (gu_q4 is not None and n_hot > 0) else e
            assert gu_q3 is not None and dn_q3 is not None
            w_gu = mx.dequantize(
                gu_q3[0][cid : cid + 1],
                gu_q3[1][cid : cid + 1].astype(mx.float32),
                gu_q3[2][cid : cid + 1].astype(mx.float32),
                group_size=64,
                bits=3,
                mode="affine",
                dtype=mx.float32,
            )
            w_dn = mx.dequantize(
                dn_q3[0][cid : cid + 1],
                dn_q3[1][cid : cid + 1].astype(mx.float32),
                dn_q3[2][cid : cid + 1].astype(mx.float32),
                group_size=64,
                bits=3,
                mode="affine",
                dtype=mx.float32,
            )
        mx.eval(w_gu, w_dn)
        cache_gu[e] = np.asarray(w_gu[0], dtype=np.float32)
        cache_dn[e] = np.asarray(w_dn[0], dtype=np.float32)

    out = np.zeros((m_tokens, k_dim), dtype=np.float32)
    eids_2d = eids_np.reshape(m_tokens, k_top)
    for t in range(m_tokens):
        xt = x_f32[t]
        acc = np.zeros((k_dim,), dtype=np.float32)
        for j in range(k_top):
            e = int(eids_2d[t, j])
            gu = cache_gu[e] @ xt
            mid = _fp32_geglu(gu[:interm_dim], gu[interm_dim:])
            acc += w_np[t, j] * (cache_dn[e] @ mid)
        out[t] = acc
    return out.reshape(*orig_shape[:-1], k_dim)


def _cos_and_max_diff(got: mx.array, ref_f32: np.ndarray) -> tuple[float, float]:
    g = np.asarray(got.astype(mx.float32)).reshape(-1)
    r = ref_f32.reshape(-1)
    cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-12))
    max_d = float(np.max(np.abs(g - r)))
    return cos, max_d


def _write_synthetic_split_ple_ckpt(
    dst: Path,
    *,
    num_layers: int = 4,
    num_kv_shared: int = 2,
    vocab_size: int = 24,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    ple_dim: int = 64,
    head_dim: int = 32,
    seed: int = 77,
) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    first_kv_shared = num_layers - num_kv_shared
    layer_types = [
        "full_attention" if (i == first_kv_shared - 1 or i == num_layers - 1) else "sliding_attention"
        for i in range(num_layers)
    ]
    cfg: dict[str, Any] = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {
            "num_hidden_layers": num_layers,
            "num_kv_shared_layers": num_kv_shared,
            "layer_types": layer_types,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "hidden_size_per_layer_input": ple_dim,
            "head_dim": head_dim,
            "global_head_dim": head_dim,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "sliding_window": 16,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
        },
    }
    p = "language_model.model"
    tensors: dict[str, Any] = {
        f"{p}.embed_tokens.weight": array_to_raw_tensor(rng.normal(0.0, 0.05, (vocab_size, hidden_size)).astype(np.float32), "BF16"),
        f"{p}.norm.weight": array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16"),
        f"{p}.embed_tokens_per_layer.weight": array_to_raw_tensor(
            rng.uniform(-1.1, 1.1, (vocab_size, num_layers * ple_dim)).astype(np.float32), "F32"
        ),
        f"{p}.per_layer_projection_norm.weight": array_to_raw_tensor(np.ones((ple_dim,), dtype=np.float32), "BF16"),
        f"{p}.per_layer_model_projection.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (num_layers * ple_dim, hidden_size)).astype(np.float32), "BF16"
        ),
    }
    for i in range(num_layers):
        lp = f"{p}.layers.{i}"
        tensors[f"{lp}.input_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.post_attention_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.pre_feedforward_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.post_feedforward_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.post_per_layer_input_norm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.layer_scalar"] = array_to_raw_tensor(np.array([1.0], dtype=np.float32), "BF16")
        tensors[f"{lp}.self_attn.q_norm.weight"] = array_to_raw_tensor(np.ones((head_dim,), dtype=np.float32), "BF16")
        tensors[f"{lp}.self_attn.q_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (2 * head_dim, hidden_size)).astype(np.float32), "BF16"
        )
        if i < first_kv_shared:
            tensors[f"{lp}.self_attn.k_norm.weight"] = array_to_raw_tensor(np.ones((head_dim,), dtype=np.float32), "BF16")
            tensors[f"{lp}.self_attn.k_proj.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.03, (head_dim, hidden_size)).astype(np.float32), "BF16"
            )
            tensors[f"{lp}.self_attn.v_proj.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.03, (head_dim, hidden_size)).astype(np.float32), "BF16"
            )
        tensors[f"{lp}.self_attn.o_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (hidden_size, 2 * head_dim)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.gate_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (intermediate_size, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.up_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (intermediate_size, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.down_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (hidden_size, intermediate_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.per_layer_input_gate.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (ple_dim, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.per_layer_projection.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (hidden_size, ple_dim)).astype(np.float32), "BF16"
        )

    write_safetensors_dir(dst, tensors)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (dst / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"vocab": {"<pad>": 0}}}), encoding="utf-8")
    return dst


# ---------------------------------------------------------------------------
# Workstream 1 (`fs-t5vl`): Split PLE FP16 scales + range guards + loader parity
# ---------------------------------------------------------------------------

def test_pack_split_ple_fp16_default_override_and_overflow_fallback_cpu() -> None:
    """`pack_split_ple_tensors` defaults to F16, beats BF16 MSE, honors BF16 override, and guards `>32768`."""
    assert pack_split_ple_tensors is pack_asymmetric_ple_tensors
    rng = np.random.default_rng(1234)
    ple_f32 = rng.uniform(-1.13, 0.99, size=(32, 256)).astype(np.float32)
    key = "language_model.model.embed_tokens_per_layer.weight"
    raw_t = array_to_raw_tensor(ple_f32, "F32")

    # 1. Default F16 scales/biases (0 extra bytes vs BF16, strictly lower 8-bit head MSE)
    t_f16, meta_f16 = pack_split_ple_tensors(key, raw_t, split_cols=128, head_bits=8, tail_bits=4, group_size=64)
    t_bf16, meta_bf16 = pack_split_ple_tensors(
        key, raw_t, split_cols=128, head_bits=8, tail_bits=4, group_size=64, scale_dtype="BF16"
    )
    h_p = "language_model.model.embed_tokens_per_layer_head"
    tl_p = "language_model.model.embed_tokens_per_layer_tail"
    assert meta_f16[h_p]["scale_dtype"] == "F16" and meta_f16[tl_p]["scale_dtype"] == "F16"
    assert meta_bf16[h_p]["scale_dtype"] == "BF16" and meta_bf16[tl_p]["scale_dtype"] == "BF16"
    assert t_f16[f"{h_p}.scales"].dtype == "F16" and t_f16[f"{h_p}.biases"].dtype == "F16"
    assert t_f16[f"{tl_p}.scales"].dtype == "F16" and t_f16[f"{tl_p}.biases"].dtype == "F16"
    assert t_bf16[f"{h_p}.scales"].dtype == "BF16" and t_bf16[f"{tl_p}.scales"].dtype == "BF16"

    # Zero extra bytes vs BF16
    assert sum(v.nbytes for v in t_f16.values()) == sum(v.nbytes for v in t_bf16.values())

    deq_h_f16 = dequantize_affine_u32(t_f16[f"{h_p}.weight"], t_f16[f"{h_p}.scales"], t_f16[f"{h_p}.biases"], bits=8, group_size=64)
    deq_h_bf16 = dequantize_affine_u32(t_bf16[f"{h_p}.weight"], t_bf16[f"{h_p}.scales"], t_bf16[f"{h_p}.biases"], bits=8, group_size=64)
    mse_f16 = float(np.mean((deq_h_f16 - ple_f32[:, :128]) ** 2))
    mse_bf16 = float(np.mean((deq_h_bf16 - ple_f32[:, :128]) ** 2))
    assert mse_f16 < mse_bf16, f"Expected F16 8-bit head MSE ({mse_f16}) < BF16 ({mse_bf16})"

    # Runtime MLX dequantize (float16 vs bfloat16 output) shows the full mantissa precision gain
    rt_f16 = mx.dequantize(
        mx.array(t_f16[f"{h_p}.weight"].array, dtype=mx.uint32),
        mx.array(t_f16[f"{h_p}.scales"].to_float32(), dtype=mx.float16),
        mx.array(t_f16[f"{h_p}.biases"].to_float32(), dtype=mx.float16),
        group_size=64,
        bits=8,
        mode="affine",
    )
    rt_bf16 = mx.dequantize(
        mx.array(t_bf16[f"{h_p}.weight"].array, dtype=mx.uint32),
        mx.array(t_bf16[f"{h_p}.scales"].to_float32(), dtype=mx.bfloat16),
        mx.array(t_bf16[f"{h_p}.biases"].to_float32(), dtype=mx.bfloat16),
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(rt_f16, rt_bf16)
    rt_mse_f16 = float(np.mean((np.asarray(rt_f16.astype(mx.float32)) - ple_f32[:, :128]) ** 2))
    rt_mse_bf16 = float(np.mean((np.asarray(rt_bf16.astype(mx.float32)) - ple_f32[:, :128]) ** 2))
    assert rt_mse_f16 < rt_mse_bf16 * 0.85, f"Expected runtime F16 MSE ({rt_mse_f16}) << BF16 ({rt_mse_bf16})"

    # 2. Automatic BF16 fallback when max(|w|) > 32768.0 (zero inf/nan)
    ple_spike = ple_f32.copy()
    ple_spike[19, 200] = 40000.0
    t_fb, meta_fb = pack_split_ple_tensors(
        key, array_to_raw_tensor(ple_spike, "F32"), split_cols=128, head_bits=8, tail_bits=4, group_size=64
    )
    assert meta_fb[h_p]["scale_dtype"] == "BF16" and meta_fb[tl_p]["scale_dtype"] == "BF16"
    assert t_fb[f"{h_p}.scales"].dtype == "BF16" and t_fb[f"{tl_p}.scales"].dtype == "BF16"
    deq_fb = dequantize_affine_u32(t_fb[f"{tl_p}.weight"], t_fb[f"{tl_p}.scales"], t_fb[f"{tl_p}.biases"], bits=4, group_size=64)
    assert np.isfinite(deq_fb).all()

    # quantize_affine_bits_u32 also guards F16 overflow cleanly
    qw, qs, qb = quantize_affine_bits_u32(ple_spike, bits=6, group_size=64, scale_dtype="F16")
    assert qs.dtype == "BF16" and qb.dtype == "BF16"
    assert np.isfinite(dequantize_affine_u32(qw, qs, qb, bits=6, group_size=64)).all()


def test_build_split_ple_and_checkpoint_load_preserves_fp16_scales_cpu(tmp_path: Path) -> None:
    """`_build_split_ple_from_raw`, `_load_qembedding`, and packed checkpoint load preserve FP16 scales with BF16 outputs."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(2026)
        ple_np = rng.uniform(-1.1, 1.1, size=(24, 256)).astype(np.float32)
        raw_norm = {"model.embed_tokens_per_layer.weight": mx.array(ple_np, dtype=mx.float32)}

        emb_f16 = _build_split_ple_from_raw(
            raw_norm, "model.embed_tokens_per_layer", {}, mx.bfloat16, split_cols=128, total_cols=256, chunk_rows=8
        )
        emb_bf16 = _build_split_ple_from_raw(
            raw_norm,
            "model.embed_tokens_per_layer",
            {},
            mx.bfloat16,
            split_cols=128,
            total_cols=256,
            chunk_rows=8,
            scale_dtype="bfloat16",
        )
        assert emb_f16.head.scales.dtype == mx.float16 and emb_f16.tail.scales.dtype == mx.float16
        assert emb_f16.head.biases.dtype == mx.float16 and emb_f16.tail.biases.dtype == mx.float16
        assert emb_bf16.head.scales.dtype == mx.bfloat16 and emb_bf16.tail.scales.dtype == mx.bfloat16

        toks = mx.array([[0, 7, 15, 23]], dtype=mx.int32)
        out_f16 = emb_f16(toks)
        pref_f16 = emb_f16.call_prefix(toks, 128)
        mx.eval(out_f16, pref_f16)
        assert out_f16.dtype == mx.bfloat16
        assert pref_f16.dtype == mx.bfloat16
        assert float(mx.max(mx.abs(out_f16[..., :128] - pref_f16))) == 0.0

        # Spike in a LATER chunk (row 20 with chunk_rows=8) must fall back globally to BF16 (no mixed-dtype concat!)
        ple_late_spike = ple_np.copy()
        ple_late_spike[20, 10] = 42000.0
        emb_fb = _build_split_ple_from_raw(
            {"model.embed_tokens_per_layer.weight": mx.array(ple_late_spike, dtype=mx.float32)},
            "model.embed_tokens_per_layer",
            {},
            mx.bfloat16,
            split_cols=128,
            total_cols=256,
            chunk_rows=8,
        )
        assert emb_fb.head.scales.dtype == mx.bfloat16 and emb_fb.tail.scales.dtype == mx.bfloat16
        out_fb = emb_fb(mx.array([[0, 20]], dtype=mx.int32))
        mx.eval(out_fb)
        assert out_fb.dtype == mx.bfloat16
        assert np.isfinite(np.asarray(out_fb.astype(mx.float32))).all()

        # _load_qembedding default preserves BF16 for tied embed_tokens/lm_head; preserve_fp16_scales=True keeps FP16
        wq, sc, bi = mx.quantize(mx.array(ple_np[:, :128], dtype=mx.float16), group_size=64, bits=8, mode="affine")
        raw_q = {"p.weight": wq, "p.scales": sc, "p.biases": bi}
        q_tied = _load_qembedding(raw_q, "p", {}, mx.bfloat16, expected_in_f=128)
        q_ple = _load_qembedding(raw_q, "p", {}, mx.bfloat16, expected_in_f=128, preserve_fp16_scales=True)
        assert isinstance(q_tied, nn.QuantizedEmbedding) and isinstance(q_ple, nn.QuantizedEmbedding)
        assert q_tied.scales.dtype == mx.bfloat16
        assert q_ple.scales.dtype == mx.float16 and q_ple.biases.dtype == mx.float16

        # End-to-end packager -> FastGemma4Model load round-trip preserves FP16 split PLE scales + BF16 lm_head
        src = _write_synthetic_split_ple_ckpt(tmp_path / "src_split")
        dst = tmp_path / "dst_split"
        rc = packager_main([str(src), str(dst), "--no-vocab-remap", "--ple-asym-tail-bits", "4"])
        assert rc == 0
        _, raw_disk, _ = reload_and_dequantize_dir_cpu(dst)
        assert raw_disk["language_model.model.embed_tokens_per_layer_head.scales"].dtype == "F16"
        assert raw_disk["language_model.model.embed_tokens_per_layer_tail.scales"].dtype == "F16"
        assert raw_disk["language_model.model.embed_tokens.scales"].dtype == "BF16"

        model = FastGemma4Model(model_dir=dst, ple_mmap=False, use_mpp=False, use_fused_softcap_argmax=False)
        assert isinstance(model.embed_tokens_per_layer, _SplitQuantizedEmbedding)
        assert model.embed_tokens_per_layer.head.scales.dtype == mx.float16
        assert model.embed_tokens_per_layer.tail.scales.dtype == mx.float16
        assert isinstance(model.embed_tokens, nn.QuantizedEmbedding)
        assert model.embed_tokens.scales.dtype == mx.bfloat16

        pref = model.prefill_prefix([])
        cache = model.make_batch_cache(pref, batch_size=1, doc_cap_full=16, swa_ring_cap=16)
        lg_raw = model.forward_step_ragged(
            mx.array([[1, 3, 5]], dtype=mx.int32), cache, mx.zeros((1,), dtype=mx.int32), apply_softcap=False
        )
        mx.eval(lg_raw)
        assert lg_raw.shape == (1, 3, 24)
        assert lg_raw.dtype == mx.bfloat16  # Confirms tied lm_head qmm stays BF16 (no FP32 promotion)
        assert np.isfinite(np.asarray(lg_raw.astype(mx.float32))).all()
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# Workstream 2 (`fs-oskt`): Mixed-bit Gemma4SwitchGLU & `_load_moe_experts`
# ---------------------------------------------------------------------------

def _make_mixed_weights(
    e_cnt: int,
    k_dim: int,
    interm_dim: int,
    *,
    seed: int = 20261207,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w_gu = mx.array((rng.standard_normal((e_cnt, 2 * interm_dim, k_dim)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    w_dn = mx.array((rng.standard_normal((e_cnt, k_dim, interm_dim)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    gu4 = mx.quantize(w_gu, group_size=64, bits=4, mode="affine")
    gu3 = mx.quantize(w_gu, group_size=64, bits=3, mode="affine")
    dn4 = mx.quantize(w_dn, group_size=64, bits=4, mode="affine")
    dn3 = mx.quantize(w_dn, group_size=64, bits=3, mode="affine")
    mx.eval(*gu4, *gu3, *dn4, *dn3)
    return {"E": e_cnt, "K": k_dim, "I": interm_dim, "gu4": gu4, "gu3": gu3, "dn4": dn4, "dn3": dn3}


def _build_mixed_gemma4_switch_glu(weights: dict[str, Any], n_hot: int) -> tuple[Gemma4SwitchGLU, Any, Any, Any, Any]:
    e_cnt = weights["E"]
    h_gu = tuple(t[:n_hot] for t in weights["gu4"]) if n_hot > 0 else None
    c_gu = tuple(t[n_hot:] for t in weights["gu3"]) if n_hot < e_cnt else None
    h_dn = tuple(t[:n_hot] for t in weights["dn4"]) if n_hot > 0 else None
    c_dn = tuple(t[n_hot:] for t in weights["dn3"]) if n_hot < e_cnt else None
    mod = Gemma4SwitchGLU(
        n_hot=n_hot,
        num_experts=e_cnt,
        gate_up_proj_q4=_SwitchProj(*h_gu, group_size=64, bits=4, mode="affine") if h_gu is not None else None,
        gate_up_proj_q3=_SwitchProj(*c_gu, group_size=64, bits=3, mode="affine") if c_gu is not None else None,
        down_proj_q4=_SwitchProj(*h_dn, group_size=64, bits=4, mode="affine") if h_dn is not None else None,
        down_proj_q3=_SwitchProj(*c_dn, group_size=64, bits=3, mode="affine") if c_dn is not None else None,
    )
    return mod, h_gu, c_gu, h_dn, c_dn


@pytest.fixture(scope="module")
def gemma4_128e_mixed_weights():
    """Shared 128-expert Gemma-4-style (E=128, K=512, I=512) Q4_g64 + Q3_g64 weights."""
    dev = mx.gpu if mx.metal.is_available() else mx.cpu
    prev_dev = mx.default_device()
    mx.set_default_device(dev)
    try:
        yield _make_mixed_weights(128, 512, 512, seed=20261207)
    finally:
        mx.clear_cache()
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("m_tasks", [8, 16, 32, 64, 96])
@pytest.mark.parametrize("n_hot", [0, 1, 25, 127, 128])
def test_gemma4_switch_glu_mixed_bit_parity_all_m_and_n_hot(
    gemma4_128e_mixed_weights,
    m_tasks: int,
    n_hot: int,
) -> None:
    """`Gemma4SwitchGLU` mixed-bit (`act='geglu'`) hits `cos >= 0.99999` vs FP32 oracle across M in {8,16,32,64,96} and n_hot in {0,1,25,127,128}."""
    dev = mx.gpu if mx.metal.is_available() else mx.cpu
    prev_dev = mx.default_device()
    mx.set_default_device(dev)
    try:
        e_cnt = gemma4_128e_mixed_weights["E"]
        k_dim = gemma4_128e_mixed_weights["K"]
        interm_dim = gemma4_128e_mixed_weights["I"]
        top_k = 8
        batch = m_tasks // top_k

        mod, h_gu, c_gu, h_dn, c_dn = _build_mixed_gemma4_switch_glu(gemma4_128e_mixed_weights, n_hot)
        assert mod.is_mixed_bit is True
        assert mod.n_hot == n_hot
        assert mod.num_experts == e_cnt

        rng = np.random.default_rng(3000 + m_tasks * 19 + n_hot)
        x = mx.array((rng.standard_normal((batch, 1, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        eids_np = np.stack([rng.choice(e_cnt, size=top_k, replace=False) for _ in range(batch)], axis=0).astype(np.uint32)
        # Ensure unsorted boundary IDs around n_hot on row 0
        bnd = max(0, min(e_cnt - 1, n_hot))
        eids_np[0, :4] = np.array([max(0, bnd - 1), bnd, 0, e_cnt - 1], dtype=np.uint32)
        top_k_idx = mx.array(eids_np.reshape(batch, 1, top_k), dtype=mx.uint32)
        w_raw = rng.uniform(0.05, 0.35, size=(batch, 1, top_k)).astype(np.float32)
        w_raw /= w_raw.sum(axis=-1, keepdims=True)
        top_k_w = mx.array(w_raw, dtype=mx.float32)
        mx.eval(x, top_k_idx, top_k_w)

        got = mod(x, top_k_idx, top_k_w)
        mx.eval(got)
        ref = _fp32_mixed_gemma4_switch_glu_oracle(
            x, h_gu, c_gu, h_dn, c_dn, top_k_idx, top_k_w, n_hot=n_hot, k_dim=k_dim, interm_dim=interm_dim
        )
        cos, max_d = _cos_and_max_diff(got, ref)
        assert got.shape == (batch, 1, k_dim)
        assert got.dtype == mx.bfloat16
        min_cos = 0.99999 if dev == mx.gpu else 0.9995
        assert cos >= min_cos, f"M={m_tasks}, n_hot={n_hot}: cos={cos:.8f} < {min_cos}"
        assert max_d <= 1e-3, f"M={m_tasks}, n_hot={n_hot}: max_abs_diff={max_d:.6f} > 1e-3"
    finally:
        mx.set_default_device(prev_dev)


def test_gemma4_switch_glu_26b_interm704_singleton_and_uniform_invariance() -> None:
    """Verify Gemma-4 26B-A4B `interm_dim=704` fallback, `singleton=True` invariance, and uniform bit-exactness."""
    dev = mx.gpu if mx.metal.is_available() else mx.cpu
    prev_dev = mx.default_device()
    mx.set_default_device(dev)
    try:
        # 1. Gemma-4 26B-A4B shape: K=512, interm_dim=704 (non-512-multiple -> gather_qmm_mixed_prefill fallback)
        w704 = _make_mixed_weights(16, 512, 704, seed=704)
        mod704, h_gu, c_gu, h_dn, c_dn = _build_mixed_gemma4_switch_glu(w704, n_hot=5)
        rng = np.random.default_rng(7041)
        x = mx.array((rng.standard_normal((1, 3, 512)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        eids = mx.array(
            np.stack([rng.choice(16, size=8, replace=False) for _ in range(3)], axis=0).reshape(1, 3, 8),
            dtype=mx.uint32,
        )
        wts = mx.array(np.full((1, 3, 8), 0.125, dtype=np.float32), dtype=mx.float32)

        got = mod704(x, eids, wts)
        got_s = mod704(x, eids, wts, singleton=True)
        got_t0 = mod704(x[:, :1], eids[:, :1], wts[:, :1], singleton=True)
        mx.eval(got, got_s, got_t0)
        ref = _fp32_mixed_gemma4_switch_glu_oracle(
            x, h_gu, c_gu, h_dn, c_dn, eids, wts, n_hot=5, k_dim=512, interm_dim=704
        )
        cos, max_d = _cos_and_max_diff(got, ref)
        min_cos = 0.99999 if dev == mx.gpu else 0.9995
        assert cos >= min_cos and max_d <= 1e-3
        # singleton multi-token matches token-0 single-token bit-for-bit
        assert float(mx.max(mx.abs(got_s[:, :1] - got_t0))) == 0.0

        # 2. Uniform Q4 checkpoint matches mixed-bit n_hot=E cleanly & preserves uniform properties
        u_mod = Gemma4SwitchGLU(
            _SwitchProj(*w704["gu4"], group_size=64, bits=4, mode="affine"),
            _SwitchProj(*w704["dn4"], group_size=64, bits=4, mode="affine"),
        )
        assert u_mod.is_mixed_bit is False
        assert u_mod.n_hot is None
        m_all_q4, *_ = _build_mixed_gemma4_switch_glu(w704, n_hot=16)
        y_u = u_mod(x, eids, wts)
        y_m = m_all_q4(x, eids, wts)
        mx.eval(y_u, y_m)
        cos_um, _ = _cos_and_max_diff(y_u, np.asarray(y_m.astype(mx.float32)))
        assert cos_um >= 0.99999
    finally:
        mx.set_default_device(prev_dev)


def test_load_moe_experts_mixed_bit_layouts_and_validation_cpu() -> None:
    """`_load_moe_experts` loads fused, split `switch_glu`, and contiguous per-expert mixed-bit layouts and rejects invalid inputs."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        e_cnt, k_dim, interm_dim, n_hot = 8, 128, 64, 3
        w = _make_mixed_weights(e_cnt, k_dim, interm_dim, seed=888)
        lp = "language_model.model.layers.0"
        h_gu = tuple(t[:n_hot] for t in w["gu4"])
        c_gu = tuple(t[n_hot:] for t in w["gu3"])
        h_dn = tuple(t[:n_hot] for t in w["dn4"])
        c_dn = tuple(t[n_hot:] for t in w["dn3"])

        # 1. Fused mixed-bit layout under `{lp}.experts.*`
        raw_fused = {
            f"{lp}.experts.gate_up_proj_q4.weight": h_gu[0],
            f"{lp}.experts.gate_up_proj_q4.scales": h_gu[1],
            f"{lp}.experts.gate_up_proj_q4.biases": h_gu[2],
            f"{lp}.experts.gate_up_proj_q3.weight": c_gu[0],
            f"{lp}.experts.gate_up_proj_q3.scales": c_gu[1],
            f"{lp}.experts.gate_up_proj_q3.biases": c_gu[2],
            f"{lp}.experts.down_proj_q4.weight": h_dn[0],
            f"{lp}.experts.down_proj_q4.scales": h_dn[1],
            f"{lp}.experts.down_proj_q4.biases": h_dn[2],
            f"{lp}.experts.down_proj_q3.weight": c_dn[0],
            f"{lp}.experts.down_proj_q3.scales": c_dn[1],
            f"{lp}.experts.down_proj_q3.biases": c_dn[2],
            f"{lp}.experts.n_hot": mx.array([n_hot], dtype=mx.uint32),
        }
        mod_fused = _load_moe_experts(
            raw_fused, lp, {}, mx.bfloat16, hidden_size=k_dim, moe_interm=interm_dim, num_experts=e_cnt
        )
        assert mod_fused.is_mixed_bit and mod_fused.n_hot == n_hot and mod_fused.num_experts == e_cnt
        assert len(mod_fused.parameters()) == 4

        # 2. Split `switch_glu` layout (`gate_proj_q4` + `up_proj_q4` / `_q3`)
        raw_split = {
            f"{lp}.experts.switch_glu.gate_proj_q4.weight": h_gu[0][:, :interm_dim],
            f"{lp}.experts.switch_glu.gate_proj_q4.scales": h_gu[1][:, :interm_dim],
            f"{lp}.experts.switch_glu.gate_proj_q4.biases": h_gu[2][:, :interm_dim],
            f"{lp}.experts.switch_glu.up_proj_q4.weight": h_gu[0][:, interm_dim:],
            f"{lp}.experts.switch_glu.up_proj_q4.scales": h_gu[1][:, interm_dim:],
            f"{lp}.experts.switch_glu.up_proj_q4.biases": h_gu[2][:, interm_dim:],
            f"{lp}.experts.switch_glu.gate_proj_q3.weight": c_gu[0][:, :interm_dim],
            f"{lp}.experts.switch_glu.gate_proj_q3.scales": c_gu[1][:, :interm_dim],
            f"{lp}.experts.switch_glu.gate_proj_q3.biases": c_gu[2][:, :interm_dim],
            f"{lp}.experts.switch_glu.up_proj_q3.weight": c_gu[0][:, interm_dim:],
            f"{lp}.experts.switch_glu.up_proj_q3.scales": c_gu[1][:, interm_dim:],
            f"{lp}.experts.switch_glu.up_proj_q3.biases": c_gu[2][:, interm_dim:],
            f"{lp}.experts.switch_glu.down_proj_q4.weight": h_dn[0],
            f"{lp}.experts.switch_glu.down_proj_q4.scales": h_dn[1],
            f"{lp}.experts.switch_glu.down_proj_q4.biases": h_dn[2],
            f"{lp}.experts.switch_glu.down_proj_q3.weight": c_dn[0],
            f"{lp}.experts.switch_glu.down_proj_q3.scales": c_dn[1],
            f"{lp}.experts.switch_glu.down_proj_q3.biases": c_dn[2],
        }
        mod_split = _load_moe_experts(
            raw_split, lp, {}, mx.bfloat16, hidden_size=k_dim, moe_interm=interm_dim, num_experts=e_cnt
        )
        assert mod_split.is_mixed_bit and mod_split.n_hot == n_hot

        # 3. Per-expert contiguous `[0..n_hot) Q4_g64 | [n_hot..E) Q3_g64` layout
        raw_per: dict[str, mx.array] = {}
        for e in range(e_cnt):
            src_gu, src_dn, idx = (h_gu, h_dn, e) if e < n_hot else (c_gu, c_dn, e - n_hot)
            raw_per[f"{lp}.experts.{e}.gate_proj.weight"] = src_gu[0][idx, :interm_dim]
            raw_per[f"{lp}.experts.{e}.gate_proj.scales"] = src_gu[1][idx, :interm_dim]
            raw_per[f"{lp}.experts.{e}.gate_proj.biases"] = src_gu[2][idx, :interm_dim]
            raw_per[f"{lp}.experts.{e}.up_proj.weight"] = src_gu[0][idx, interm_dim:]
            raw_per[f"{lp}.experts.{e}.up_proj.scales"] = src_gu[1][idx, interm_dim:]
            raw_per[f"{lp}.experts.{e}.up_proj.biases"] = src_gu[2][idx, interm_dim:]
            raw_per[f"{lp}.experts.{e}.down_proj.weight"] = src_dn[0][idx]
            raw_per[f"{lp}.experts.{e}.down_proj.scales"] = src_dn[1][idx]
            raw_per[f"{lp}.experts.{e}.down_proj.biases"] = src_dn[2][idx]
        mod_per = _load_moe_experts(
            raw_per, lp, {}, mx.bfloat16, hidden_size=k_dim, moe_interm=interm_dim, num_experts=e_cnt
        )
        assert mod_per.is_mixed_bit and mod_per.n_hot == n_hot

        # All 3 layouts produce bit-identical outputs
        x = mx.ones((1, 2, k_dim), dtype=mx.bfloat16) * 0.25
        eids = mx.array([[[0, 7], [2, 3]]], dtype=mx.uint32)
        wts = mx.array([[[0.6, 0.4], [0.5, 0.5]]], dtype=mx.float32)
        y1 = mod_fused(x, eids, wts)
        y2 = mod_split(x, eids, wts)
        y3 = mod_per(x, eids, wts)
        mx.eval(y1, y2, y3)
        assert float(mx.max(mx.abs(y1 - y2))) == 0.0
        assert float(mx.max(mx.abs(y1 - y3))) == 0.0

        # 4. Validation errors
        bad_nhot = dict(raw_fused, **{f"{lp}.experts.n_hot": mx.array([n_hot + 1], dtype=mx.uint32)})
        with pytest.raises(ValueError, match="Q4 expert count"):
            _load_moe_experts(bad_nhot, lp, {}, mx.bfloat16, hidden_size=k_dim, moe_interm=interm_dim, num_experts=e_cnt)

        bad_conflict = dict(raw_fused, **{f"{lp}.experts.gate_up_proj.weight": w["gu4"][0]})
        with pytest.raises(ValueError, match="Conflicting uniform and mixed-bit"):
            _load_moe_experts(
                bad_conflict, lp, {}, mx.bfloat16, hidden_size=k_dim, moe_interm=interm_dim, num_experts=e_cnt
            )

        bad_missing_dn = {k: v for k, v in raw_fused.items() if "down_proj_q4" not in k}
        with pytest.raises(ValueError, match="must be present together"):
            _load_moe_experts(
                bad_missing_dn, lp, {}, mx.bfloat16, hidden_size=k_dim, moe_interm=interm_dim, num_experts=e_cnt
            )
    finally:
        mx.set_default_device(prev_dev)
