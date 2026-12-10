"""Pure-synthetic / zero-checkpoint tests for `fast-qwen3` kernels, fusion, MoE, LoRA, and GDN rollback."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from fast_qwen3 import (
    FastQwen3Engine,
    FastQwen3Model,
    FastQwen3Server,
    FastQwen3Tokenizer,
    Qwen3Config,
    Qwen3MtpDrafter,
    QwenDoubleQuantError,
    SpecBucketedLinearGroup,
    dequantize_gdn_state_int8,
    inject_reasoning_prefix_property,
    merge_lora_weights_safe,
    permute_q_proj_rows_to_q_gate,
    quantize_gdn_state_int8,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
    split_lcp_ids,
    validate_thinking_budget,
    verify_draft_sequence_b1,
)
from fast_qwen3.kernels import detect_rmsnorm_add_one, split_linear_q_proj_to_q_gate
from fast_qwen3.model import inspect_safetensor_header_keys, normalize_qwen3_weight_key


def _make_tiny_byte_tokenizer(tmp_path: Path) -> FastQwen3Tokenizer:
    """Create a deterministic self-contained ByteLevel `BPE` `Tokenizer` (`0` network/cache deps)."""
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    specials = [
        AddedToken("<|endoftext|>", special=True),
        AddedToken("<|im_start|>", special=True),
        AddedToken("<|im_end|>", special=True),
        AddedToken("<think>", special=True),
        AddedToken("</think>", special=True),
    ]
    while len(vocab) + len(specials) < 320:
        specials.append(AddedToken(f"<|extra_{len(specials)}|>", special=True))
    tok.add_special_tokens(specials)

    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return FastQwen3Tokenizer(tok_path, full_vocab_size=tok.get_vocab_size(with_added_tokens=True))


def _make_synthetic_qwen3_weights(
    cfg: Qwen3Config,
    *,
    seed: int = 11,
    zero_centered_norms: bool = False,
    include_mtp: bool = True,
) -> dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim
    norm_base = 0.0 if zero_centered_norms else 1.0

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.full((dim,), norm_base, dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = r_w(v, h)

    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)

        if cfg.is_moe:
            mpx = f"{px}.mlp"
            ne = cfg.num_experts
            mi = cfg.moe_intermediate_size
            si = cfg.shared_expert_intermediate_size
            w[f"{mpx}.gate.weight"] = r_w(ne, h)
            w[f"{mpx}.shared_expert_gate.weight"] = r_w(1, h)
            w[f"{mpx}.shared_expert.gate_proj.weight"] = r_w(si, h)
            w[f"{mpx}.shared_expert.up_proj.weight"] = r_w(si, h)
            w[f"{mpx}.shared_expert.down_proj.weight"] = r_w(h, si)
            w[f"{mpx}.experts.gate_up_proj"] = (mx.random.normal((ne, 2 * mi, h)) * 0.03).astype(mx.bfloat16)
            w[f"{mpx}.experts.down_proj"] = (mx.random.normal((ne, h, mi)) * 0.03).astype(mx.bfloat16)
        else:
            mpx = f"{px}.mlp"
            w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
            w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
            w[f"{mpx}.down_proj.weight"] = r_w(h, inter)

    if include_mtp:
        w["mtp.pre_fc_norm_embedding.weight"] = r_n(h)
        w["mtp.pre_fc_norm_hidden.weight"] = r_n(h)
        w["mtp.fc.weight"] = r_w(h, 2 * h)
        w["mtp.norm.weight"] = r_n(h)
        mp = "mtp.layers.0"
        w[f"{mp}.input_layernorm.weight"] = r_n(h)
        w[f"{mp}.post_attention_layernorm.weight"] = r_n(h)
        w[f"{mp}.self_attn.q_proj.weight"] = r_w(2 * q_dim, h)
        w[f"{mp}.self_attn.k_proj.weight"] = r_w(kv_dim, h)
        w[f"{mp}.self_attn.v_proj.weight"] = r_w(kv_dim, h)
        w[f"{mp}.self_attn.o_proj.weight"] = r_w(h, q_dim)
        w[f"{mp}.self_attn.q_norm.weight"] = r_n(cfg.head_dim)
        w[f"{mp}.self_attn.k_norm.weight"] = r_n(cfg.head_dim)
        if cfg.is_moe:
            ne = cfg.num_experts
            mi = cfg.moe_intermediate_size
            si = cfg.shared_expert_intermediate_size
            w[f"{mp}.mlp.gate.weight"] = r_w(ne, h)
            w[f"{mp}.mlp.shared_expert_gate.weight"] = r_w(1, h)
            w[f"{mp}.mlp.shared_expert.gate_proj.weight"] = r_w(si, h)
            w[f"{mp}.mlp.shared_expert.up_proj.weight"] = r_w(si, h)
            w[f"{mp}.mlp.shared_expert.down_proj.weight"] = r_w(h, si)
            w[f"{mp}.mlp.experts.gate_up_proj"] = (mx.random.normal((ne, 2 * mi, h)) * 0.03).astype(mx.bfloat16)
            w[f"{mp}.mlp.experts.down_proj"] = (mx.random.normal((ne, h, mi)) * 0.03).astype(mx.bfloat16)
        else:
            w[f"{mp}.mlp.gate_proj.weight"] = r_w(inter, h)
            w[f"{mp}.mlp.up_proj.weight"] = r_w(inter, h)
            w[f"{mp}.mlp.down_proj.weight"] = r_w(h, inter)

    mx.eval(*w.values())
    return w


def _small_dense_cfg(vocab_size: int = 320, *, tie: bool = True) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=vocab_size,
        tie_word_embeddings=tie,
        full_attention_interval=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=1,
    )


def test_thinking_budget_valley_guard_and_schema_prefix() -> None:
    assert validate_thinking_budget(0, enable_thinking=False) == 0
    assert validate_thinking_budget(None, enable_thinking=True) == 384
    assert validate_thinking_budget(512, enable_thinking=True) == 512
    with pytest.raises(ValueError, match="truncated-thinking valley"):
        validate_thinking_budget(128, enable_thinking=True)
    assert validate_thinking_budget(64, enable_thinking=True, allow_short_thinking_budget=True) == 64

    sch = {
        "type": "object",
        "properties": {"entity": {"type": "string"}},
        "required": ["entity"],
        "additionalProperties": False,
    }
    augmented = inject_reasoning_prefix_property(sch, field_name="_reasoning", max_length=256)
    assert list(augmented["properties"].keys()) == ["_reasoning", "entity"]
    assert augmented["required"] == ["_reasoning", "entity"]


def test_non_contiguous_optiq_spec_bucketing_zero_ulp_and_lora() -> None:
    """Verify `0.0`-ULP equivalence on non-contiguous `(4, 8, 4, 4)` GDN & `[Q|Gate]` split + dynamic LoRA."""
    mx.random.seed(17)
    in_dims = 128

    def q_lin(out_d: int, bits: int) -> nn.QuantizedLinear:
        w = (mx.random.normal((out_d, in_dims)) * 0.05).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=bits)
        lin = nn.QuantizedLinear(in_dims, out_d, bias=False, group_size=64, bits=bits)
        lin.weight, lin.scales, lin.biases = wq, sc, bi
        return lin

    # Non-contiguous (4, 8, 4, 4) bit pattern observed on real Qwen3.5-4B-OptiQ-4bit layers!
    l_qkv = q_lin(192, 4)
    l_z = q_lin(128, 8)
    l_b = q_lin(16, 4)
    l_a = q_lin(16, 4)

    fused = SpecBucketedLinearGroup([("qkv", l_qkv), ("z", l_z), ("b", l_b), ("a", l_a)], enable_fusion=True)
    unfused = SpecBucketedLinearGroup([("qkv", l_qkv), ("z", l_z), ("b", l_b), ("a", l_a)], enable_fusion=False)
    assert fused.num_gemms == 2  # 4-bit {qkv, b, a} + 8-bit {z}

    x = mx.random.normal((2, 3, in_dims)).astype(mx.bfloat16)
    yf = fused(x)
    yu = unfused(x)
    mx.eval(*yf.values(), *yu.values())
    for k in ("qkv", "z", "b", "a"):
        diff = float(mx.max(mx.abs(yf[k].astype(mx.float32) - yu[k].astype(mx.float32))).item())
        assert diff == 0.0, f"Expected 0.0 ULP on {k}, got {diff}"

    # Verify [Q|Gate] split + (4, 4, 8) Self-Attention spec-bucketing + dynamic LoRA (B_Q / B_Gate)
    n_heads, hd = 2, 64
    l_q_inter = q_lin(2 * n_heads * hd, 4)
    l_k = q_lin(hd, 4)
    l_v = q_lin(hd, 8)
    lq, lg = split_linear_q_proj_to_q_gate(l_q_inter, n_heads, hd)
    attn_grp = SpecBucketedLinearGroup([("q", lq), ("k", l_k), ("v", l_v), ("gate", lg)], enable_fusion=True)
    assert attn_grp.num_gemms == 2  # 4-bit {q, k, gate} + 8-bit {v}

    la_q = (mx.random.normal((8, in_dims)) * 0.05).astype(mx.bfloat16)
    lb_q = (mx.random.normal((2 * n_heads * hd, 8)) * 0.05).astype(mx.bfloat16)
    bq, bg = permute_q_proj_rows_to_q_gate(lb_q, n_heads, hd)
    attn_grp.set_lora_slices([("q", la_q, bq, 2.0), ("gate", la_q, bg, 2.0)])

    out_grp = attn_grp(x)
    raw_q_inter = l_q_inter(x) + (mx.matmul(mx.matmul(x, la_q.T), lb_q.T) * 2.0).astype(mx.bfloat16)
    rq_split = raw_q_inter.reshape(2, 3, n_heads, 2, hd)
    ref_q = rq_split[:, :, :, 0, :].reshape(2, 3, n_heads * hd)
    ref_g = rq_split[:, :, :, 1, :].reshape(2, 3, n_heads * hd)
    mx.eval(out_grp["q"], out_grp["gate"], ref_q, ref_g)
    assert float(mx.max(mx.abs(out_grp["q"].astype(mx.float32) - ref_q.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(out_grp["gate"].astype(mx.float32) - ref_g.astype(mx.float32))).item()) == 0.0


def test_double_4bit_quant_guard_and_bf16_optiq_merge() -> None:
    mx.random.seed(23)
    w_bf16 = (mx.random.normal((64, 128)) * 0.05).astype(mx.bfloat16)
    wq4, sc4, bi4 = mx.quantize(w_bf16, group_size=64, bits=4)
    la = (mx.random.normal((8, 128)) * 0.02).astype(mx.bfloat16)
    lb = (mx.random.normal((64, 8)) * 0.02).astype(mx.bfloat16)

    # 2-pass dequant(4b) -> merge -> requant(4b) MUST raise QwenDoubleQuantError
    with pytest.raises(QwenDoubleQuantError, match="grid-snap"):
        merge_lora_weights_safe(
            {"l.weight": wq4, "l.scales": sc4, "l.biases": bi4},
            {"l": (la, lb, 2.0)},
        )

    # 1-pass BF16 -> OptiQ 8-bit / 4-bit merge succeeds cleanly
    merged = merge_lora_weights_safe(
        {"l.weight": w_bf16},
        {"l": (la, lb, 2.0)},
        target_bit_schedule={"l": 8},
        group_size=64,
    )
    assert "l.scales" in merged and int(merged["l.weight"].shape[-1]) == (128 * 8) // 32

    # Track F H3: selective 4-bit -> 8-bit promotion on LoRA-touched stems succeeds with high cosine parity
    # while leaving untouched 4-bit MLP weights in 4-bit and keeping 4-bit -> 4-bit strictly blocked.
    from fast_qwen3.kernels import build_8bit_touched_schedule

    w_mlp4, sc_mlp4, bi_mlp4 = mx.quantize((mx.random.normal((64, 128)) * 0.05).astype(mx.bfloat16), group_size=64, bits=4)
    base_mix = {
        "l.weight": wq4,
        "l.scales": sc4,
        "l.biases": bi4,
        "mlp.weight": w_mlp4,
        "mlp.scales": sc_mlp4,
        "mlp.biases": bi_mlp4,
    }
    sched = build_8bit_touched_schedule({"l": (la, lb, 2.0)})
    assert sched == {"l": 8}
    merged_m3 = merge_lora_weights_safe(
        base_mix,
        {"l": (la, lb, 2.0)},
        promote_4bit_to_8bit=True,
        group_size=64,
    )
    assert int(merged_m3["l.weight"].shape[-1]) == (128 * 8) // 32
    assert int(merged_m3["mlp.weight"].shape[-1]) == int(w_mlp4.shape[-1])  # Untouched MLP stays 4-bit
    x_probe = mx.random.normal((4, 128)).astype(mx.bfloat16)
    w4_dq = mx.dequantize(wq4, sc4, bi4, group_size=64, bits=4, dtype=mx.float32)
    ref_y = x_probe.astype(mx.float32) @ (w4_dq + (lb.astype(mx.float32) @ la.astype(mx.float32)) * 2.0).T
    w8_dq = mx.dequantize(merged_m3["l.weight"], merged_m3["l.scales"], merged_m3["l.biases"], group_size=64, bits=8, dtype=mx.float32)
    got_y = x_probe.astype(mx.float32) @ w8_dq.T
    mx.eval(ref_y, got_y)
    r_np = np.asarray(ref_y).reshape(-1)
    g_np = np.asarray(got_y).reshape(-1)
    cos = float(np.dot(r_np, g_np) / max(float(np.linalg.norm(r_np) * np.linalg.norm(g_np)), 1e-12))
    assert cos >= 0.999


def test_vlm_header_skip_and_rmsnorm_autodetect(tmp_path: Path) -> None:
    cfg = _small_dense_cfg()
    # Save a pure-vision shard + a VLM-wrapped text shard (`model.language_model.*`, zero-centered norms)
    raw_w = _make_synthetic_qwen3_weights(cfg, zero_centered_norms=True, include_mtp=True)
    vlm_w: dict[str, mx.array] = {}
    for k, v in raw_w.items():
        if k.startswith("model."):
            vlm_w["model.language_model." + k[len("model.") :]] = v
        else:
            vlm_w[k] = v

    vis_shard = tmp_path / "model-00001-of-00002.safetensors"
    txt_shard = tmp_path / "model-00002-of-00002.safetensors"
    mx.save_safetensors(str(vis_shard), {"model.visual.patch_embed.weight": mx.zeros((16, 16), dtype=mx.bfloat16)})
    mx.save_safetensors(str(txt_shard), vlm_w)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "vision_config": {"hidden_size": 16},
                "text_config": {
                    "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "vocab_size": cfg.vocab_size,
                    "tie_word_embeddings": True,
                    "full_attention_interval": 4,
                    "linear_num_value_heads": cfg.linear_num_value_heads,
                    "linear_num_key_heads": cfg.linear_num_key_heads,
                    "linear_key_head_dim": cfg.linear_key_head_dim,
                    "linear_value_head_dim": cfg.linear_value_head_dim,
                    "linear_conv_kernel_dim": 4,
                    "mtp_num_hidden_layers": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    vis_keys = inspect_safetensor_header_keys(vis_shard)
    assert all(normalize_qwen3_weight_key(k) is None for k in vis_keys)
    assert detect_rmsnorm_add_one(["model.language_model.norm.weight"], mx.zeros((32,))) is True
    assert detect_rmsnorm_add_one(["language_model.model.norm.weight"], mx.ones((32,))) is False

    model, mtp_w = FastQwen3Model.from_pretrained(tmp_path, quantize_bf16_bits=4)
    assert model.norm_add_one is True
    drafter = Qwen3MtpDrafter.from_mtp_weights(model, mtp_w)
    assert drafter is not None


def test_sparse_moe_fp32_router_and_int8_prefix_snapshot() -> None:
    moe_cfg = Qwen3Config(
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=320,
        tie_word_embeddings=False,
        full_attention_interval=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    w = _make_synthetic_qwen3_weights(moe_cfg, include_mtp=False)
    model = FastQwen3Model(moe_cfg, w, quantize_bf16_bits=4)
    cache = model.make_cache()
    logits = model(mx.array([[5, 6, 7, 8, 9]], dtype=mx.int32), cache)
    mx.eval(logits)
    assert logits.shape == (1, 5, 320)
    assert int(mx.sum(mx.isnan(logits)).item()) == 0

    # Verify Block-32 INT8 state_codec round-trip & HybridPrefixSnapshot restore
    st = mx.random.normal((1, 4, 32, 32)).astype(mx.float32) * 0.4
    codes, scales = quantize_gdn_state_int8(st)
    rec = dequantize_gdn_state_int8(codes, scales)
    mx.eval(codes, scales, rec)
    assert codes.dtype == mx.int8
    cos = float(
        (mx.sum(st * rec) / (mx.sqrt(mx.sum(st * st)) * mx.sqrt(mx.sum(rec * rec)))).item()
    )
    assert cos > 0.999

    snap = snapshot_hybrid_cache([5, 6, 7, 8, 9], cache, compress_gdn_int8=True)
    c_restored = restore_hybrid_cache(snap, batch_size=2)
    out2 = model(mx.array([[10, 11], [10, 11]], dtype=mx.int32), c_restored)
    mx.eval(out2)
    assert float(mx.max(mx.abs(out2[0].astype(mx.float32) - out2[1].astype(mx.float32))).item()) == 0.0


def test_exact_zero_gemm_gdn_speculative_rollback_all_positions() -> None:
    """Prove `verify_draft_sequence_b1` matches step-by-step `L_q=1` greedy decode at `j=0, 1, 2, K`."""
    cfg = _small_dense_cfg()
    w = _make_synthetic_qwen3_weights(cfg, include_mtp=False)
    model = FastQwen3Model(cfg, w)

    prompt = [4, 7, 11, 15, 19, 23]

    # Reference: pure L_q = 1 greedy autoregressive decode for 6 tokens
    ref_cache = model.make_cache()
    h0 = model.forward_hidden(mx.array([prompt], dtype=mx.int32), ref_cache)
    l0 = model.project_logits(h0[:, -1:, :])
    mx.eval(l0)
    ref_tokens = [int(np.argmax(np.asarray(l0[0, 0].astype(mx.float32))))]
    for _ in range(5):
        hi = model.forward_hidden(mx.array([[ref_tokens[-1]]], dtype=mx.int32), ref_cache)
        li = model.project_logits(hi)
        mx.eval(li)
        ref_tokens.append(int(np.argmax(np.asarray(li[0, 0].astype(mx.float32)))))

    # Test 4 rollback scenarios for draft length K = 3 starting after ref_tokens[0]:
    # j = 0 (first draft wrong), j = 1 (1 right, 2nd wrong), j = 2 (2 right, 3rd wrong), j = 3 (all 3 right!)
    gold_next_4 = ref_tokens[1:5]
    wrong_tok = (gold_next_4[0] + 17) % cfg.vocab_size
    scenarios = [
        ([wrong_tok, 99, 101], 0, 1),
        ([gold_next_4[0], (gold_next_4[1] + 13) % cfg.vocab_size, 101], 1, 2),
        ([gold_next_4[0], gold_next_4[1], (gold_next_4[2] + 19) % cfg.vocab_size], 2, 3),
        ([gold_next_4[0], gold_next_4[1], gold_next_4[2]], 3, 4),
    ]

    for drafts, expected_matched, expected_emitted_len in scenarios:
        cand_cache = model.make_cache()
        _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), cand_cache)
        emitted, _, n_matched = verify_draft_sequence_b1(
            model,
            cand_cache,
            ref_tokens[0],
            drafts,
            pick_token_fn=lambda _i, lg: int(np.argmax(lg)),
            stop_token_ids=frozenset({0, 2}),
        )
        assert n_matched == expected_matched
        assert len(emitted) == expected_emitted_len
        assert emitted == ref_tokens[1 : 1 + expected_emitted_len]

        # Advance 1 more step after rollback and verify logits match L_q = 1 reference cache!
        next_in = emitted[-1]
        h_cand = model.forward_hidden(mx.array([[next_in]], dtype=mx.int32), cand_cache)
        l_cand = model.project_logits(h_cand)
        mx.eval(l_cand)
        cand_after = int(np.argmax(np.asarray(l_cand[0, 0].astype(mx.float32))))
        assert cand_after == ref_tokens[1 + expected_emitted_len]


def test_engine_strict_json_left_pad_batch_and_http_server(tmp_path: Path) -> None:
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size)
    w = _make_synthetic_qwen3_weights(cfg, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)
    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False)

    schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["bill", "notice"]},
            "ok": {"type": "boolean"},
        },
        "required": ["kind", "ok"],
        "additionalProperties": False,
    }

    # 1. Single-item strict JSON + finish_reason="length" when max_tokens=2 is too small
    short_item = eng.generate(
        "Doc A",
        system_prompt="Return JSON.",
        json_schema=schema,
        max_tokens=2,
    )
    assert short_item.finish_reason == "length"

    full_item = eng.generate(
        "Doc A",
        system_prompt="Return JSON.",
        json_schema=schema,
        max_tokens=48,
        collect_telemetry=True,
    )
    assert full_item.valid_json is True
    assert full_item.valid_schema is True
    assert full_item.finish_reason == "stop"
    assert full_item.parsed["kind"] in ("bill", "notice")
    assert isinstance(full_item.parsed["ok"], bool)
    assert full_item.telemetry is not None

    # 2. Batched wave with shared LCP system prompt + unequal suffix lengths (`left-pad` invariance!)
    long_sys = "You are a deterministic structured extraction assistant for formal records. Always output valid JSON."
    prompts = ["Record 1", "Record number two with a much longer suffix payload for left padding"]
    b1_ref = eng.generate_batch(
        prompts,
        system_prompt=long_sys,
        json_schema=schema,
        max_tokens=48,
        batch_size=1,
        speculative=False,
    )
    batched = eng.generate_batch(
        prompts,
        system_prompt=long_sys,
        json_schema=schema,
        max_tokens=48,
        batch_size=2,
        speculative=False,
    )
    assert batched.stats["lcp_tokens"] >= 32
    assert all(it.valid_schema for it in batched.items)
    assert [it.parsed for it in batched.items] == [it.parsed for it in b1_ref.items]

    # 3. Speculative MTP B=1 greedy token-exact equivalence vs non-speculative greedy
    spec_on = eng.generate("Speculative test input", max_tokens=10, speculative=True)
    spec_off = eng.generate("Speculative test input", max_tokens=10, speculative=False)
    assert spec_on.token_ids == spec_off.token_ids

    # 4. OpenAI-compatible HTTP server smoke check
    with FastQwen3Server(eng, host="127.0.0.1", port=0) as srv:
        req_body = json.dumps(
            {
                "model": eng.model_name,
                "messages": [{"role": "user", "content": "Classify item"}],
                "max_tokens": 48,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "doc", "schema": schema},
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://{srv.host}:{srv.port}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        assert parsed["kind"] in ("bill", "notice")

    assert split_lcp_ids([[1, 2, 3], [1, 2, 4]], min_lcp=2) == ([1, 2], [[3], [4]])


def test_post_lcp_ragged_right_pad_conv_and_gdn_state_invariance() -> None:
    """Verify right-padded post-LCP suffixes (`len=1, 2, 24`) preserve exact `conv_state` + `rec_state` vs `B=1`."""
    cfg = _small_dense_cfg()
    w = _make_synthetic_qwen3_weights(cfg)
    model = FastQwen3Model(cfg, w)

    lcp = [10 + (i % 40) for i in range(36)]
    suf_list = [
        [77],  # len=1: conv_state must combine LCP[-2:] + suf[0]
        [88, 99],  # len=2: conv_state must combine LCP[-1:] + suf[:2]
        [20 + (i * 3) % 50 for i in range(24)],  # len=24: >= conv_k
    ]

    # Build LCP snapshot once (with raw GDN state to isolate padding math from INT8 snapshotting)
    c_lcp = model.make_cache(kv_step=128)
    _ = model.forward_hidden(mx.array([lcp], dtype=mx.int32), c_lcp)
    snap = snapshot_hybrid_cache(lcp, c_lcp, compress_gdn_int8=False)

    # Reference: 3 independent B=1 runs from restored LCP snapshot
    ref_caches = []
    ref_last_h = []
    for suf in suf_list:
        c1 = restore_hybrid_cache(snap, batch_size=1, kv_step=128)
        h1 = model.forward_hidden(mx.array([suf], dtype=mx.int32), c1)
        mx.eval(h1)
        ref_caches.append(c1)
        ref_last_h.append(np.asarray(h1[0, -1, :].astype(mx.float32)))

    # Batched right-padded run (`B=3`) with `valid_token_scale` + `valid_lengths`
    max_s = max(len(s) for s in suf_list)
    padded = [s + [0] * (max_s - len(s)) for s in suf_list]
    v2d = np.zeros((3, max_s, 1), dtype=np.float32)
    for idx, s in enumerate(suf_list):
        v2d[idx, : len(s), 0] = 1.0
    cb = restore_hybrid_cache(snap, batch_size=3, kv_step=128)
    hb = model.forward_hidden(
        mx.array(padded, dtype=mx.int32),
        cb,
        valid_token_scale=mx.array(v2d, dtype=mx.bfloat16),
        valid_lengths=mx.array([len(s) for s in suf_list], dtype=mx.int32),
        attn_mask="causal",
    )
    mx.eval(hb)

    for idx, s in enumerate(suf_list):
        got_h = np.asarray(hb[idx, len(s) - 1, :].astype(mx.float32))
        cos_h = float(np.dot(got_h, ref_last_h[idx]) / (np.linalg.norm(got_h) * np.linalg.norm(ref_last_h[idx]) + 1e-9))
        assert cos_h > 0.9999 and np.max(np.abs(got_h - ref_last_h[idx])) < 3e-2
        for l_i, (e_bat, e_ref) in enumerate(zip(cb, ref_caches[idx])):
            if hasattr(e_bat, "conv_state"):
                c_got = np.asarray(e_bat.conv_state[idx].astype(mx.float32))
                c_exp = np.asarray(e_ref.conv_state[0].astype(mx.float32))
                assert np.max(np.abs(c_got - c_exp)) < 2.5e-2, f"conv_state mismatch slot={idx} layer={l_i}"
                r_got = np.asarray(e_bat.rec_state[idx].astype(mx.float32))
                r_exp = np.asarray(e_ref.rec_state[0].astype(mx.float32))
                assert np.max(np.abs(r_got - r_exp)) < 2.5e-2, f"rec_state mismatch slot={idx} layer={l_i}"


def _stub_healthy_host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin host memory polls to a healthy snapshot so PrefixTree tests never flake on desktop pressure."""
    import fast_shared.runtime_lessons as rl_mod

    snap = rl_mod.HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=48 << 30,
        available_bytes=24 << 30,
        healthy_bytes=20 << 30,
        phys_footprint_bytes=256 << 20,
        compressed_bytes=0,
        file_backed_bytes=8 << 30,
        inactive_bytes=0,
        file_cache_minimum_bytes=4 << 30,
        free_pages=100,
        speculative_pages=0,
        external_pages=100,
        purgeable_pages=0,
        internal_pages=100,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level="normal",
        pressure_code=1,
        uma_fraction=256.0 / 49152.0,
        host_headroom_fraction=0.5,
        source="test_stub",
    )
    monkeypatch.setattr(rl_mod, "sample_host_memory", lambda *_a, **_kw: snap)


def test_prefix_tree_chunk_reuse_kv_i8_and_a4_v2_loop_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `256`-token `PrefixTree` reuse across distinct schemas, `kv_i8`, and `A4_v2` cycle breaker."""
    from fast_shared.grammar import compute_loop_breaker_penalties

    _stub_healthy_host_memory(monkeypatch)

    # 1. `A4_v2` consecutive p=1..8 cycle detector + 4-gram repeat detector
    cyc = [42, 43] * 6  # p=2 cycle repeated 6x (>= min_prior_hits=5)
    pens = compute_loop_breaker_penalties(cyc, window=96, min_prior_hits=5, base_penalty=8.0)
    assert 42 in pens and pens[42] >= 8.0

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size)
    w = _make_synthetic_qwen3_weights(cfg)
    model = FastQwen3Model(cfg, w)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        kv_i8=True,
    )
    assert eng.prefix_tree is not None

    schema_a = {
        "type": "object",
        "properties": {"tag": {"type": "string", "enum": ["alpha", "beta"]}},
        "required": ["tag"],
        "additionalProperties": False,
    }
    schema_b = {
        "type": "object",
        "properties": {"count": {"type": "integer", "enum": [1, 2]}},
        "required": ["count"],
        "additionalProperties": False,
    }

    # >300 byte tokens so `PrefixTree` (`chunk_tokens=256`) publishes 1 chunk on call 1 and reuses it on call 2!
    shared_doc = "Section 101: Statutory Extraction Payload. " * 9
    r1 = eng.generate(shared_doc + "Question A?", json_schema=schema_a, max_tokens=32)
    assert r1.valid_schema is True
    assert eng.prefix_tree.node_count >= 1
    assert eng.prefix_tree.snapshot_count >= 1

    r2 = eng.generate(shared_doc + "Question B?", json_schema=schema_b, max_tokens=32)
    assert r2.valid_schema is True
    assert eng.prefix_tree.hits >= 1
    assert eng.prefix_tree.reused_tokens >= 256

    # Heterogeneous per-doc schemas + multi-token FF resynchronization under `kv_i8=True`
    het = eng.generate_batch(
        [shared_doc + "Q1", shared_doc + "Longer Q2 suffix here", "Short Q3", "Another Q4 with extra words"],
        json_schemas=[schema_a, schema_b, schema_a, schema_b],
        max_tokens=32,
        batch_size=4,
    )
    assert len(het.items) == 4
    assert all(it.valid_schema for it in het.items)
    assert het.items[0].parsed["tag"] in ("alpha", "beta")
    assert het.items[1].parsed["count"] in (1, 2)
    eng.close()


def test_tied_vocab_remap_fallback_lora_r_ge_out_and_optiq_mtp(tmp_path: Path) -> None:
    """Verify tied `vocab_remap` slicing, `R3` LoRA `r>=out` orientation, and `optiq/mtp.safetensors` load."""
    from fast_qwen3 import QwenVocabRemapper
    from fast_qwen3.mtp_drafter import should_use_speculative_qwen

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, include_mtp=True)

    remap = QwenVocabRemapper(
        np.arange(0, 260, dtype=np.int32), full_vocab_size=tok.vocab_size
    )
    model = FastQwen3Model(cfg, w, vocab_remap=remap, enable_fusion=False)
    assert model.lm_head is not None and int(model.lm_head.weight.shape[0]) == remap.vocab_size
    assert model.has_full_vocab_fallback is True
    h = mx.random.normal((1, 2, cfg.hidden_size)).astype(mx.bfloat16)
    pruned_l = model.project_logits(h, full_vocab=False)
    full_l = model.project_logits(h, full_vocab=True)
    mx.eval(pruned_l, full_l)
    assert int(pruned_l.shape[-1]) == remap.vocab_size
    assert int(full_l.shape[-1]) == cfg.vocab_size

    # `R3` `in_proj_a`/`in_proj_b` where `r=8 >= out_features=4` in both PEFT and MLX conventions
    peft_path = tmp_path / "peft_r8.safetensors"
    mx.save_safetensors(
        str(peft_path),
        {
            "base_model.model.layers.0.linear_attn.in_proj_a.lora_A.weight": mx.random.normal((8, cfg.hidden_size)).astype(mx.bfloat16),
            "base_model.model.layers.0.linear_attn.in_proj_a.lora_B.weight": mx.random.normal((cfg.linear_num_value_heads, 8)).astype(mx.bfloat16),
        },
    )
    assert model.load_lora_adapter(peft_path) == 1

    mlx_path = tmp_path / "mlx_r8.safetensors"
    mx.save_safetensors(
        str(mlx_path),
        {
            "model.layers.0.linear_attn.in_proj_b.lora_a": mx.random.normal((cfg.hidden_size, 8)).astype(mx.bfloat16),
            "model.layers.0.linear_attn.in_proj_b.lora_b": mx.random.normal((8, cfg.linear_num_value_heads)).astype(mx.bfloat16),
        },
    )
    assert model.load_lora_adapter(mlx_path) == 1

    # On-disk `optiq/mtp.safetensors` auto-discovery & `enable_fusion` propagation + `is_moe` auto-gate
    mdir = tmp_path / "optiq_repo"
    (mdir / "optiq").mkdir(parents=True)
    tok.backend_tokenizer.save(str(mdir / "tokenizer.json"))
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_text",
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "vocab_size": cfg.vocab_size,
                "tie_word_embeddings": True,
                "linear_num_value_heads": cfg.linear_num_value_heads,
                "linear_num_key_heads": cfg.linear_num_key_heads,
                "linear_key_head_dim": cfg.linear_key_head_dim,
                "linear_value_head_dim": cfg.linear_value_head_dim,
                "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
                "mtp_num_hidden_layers": 1,
                "mtp_file": "optiq/mtp.safetensors",
            }
        ),
        encoding="utf-8",
    )
    base_only = {k: v for k, v in w.items() if not k.startswith("mtp.")}
    mtp_only = {k[len("mtp."):]: v for k, v in w.items() if k.startswith("mtp.")}
    mx.save_safetensors(str(mdir / "model.safetensors"), base_only)
    mx.save_safetensors(str(mdir / "optiq" / "mtp.safetensors"), mtp_only)

    from fast_qwen3.mtp_drafter import recommended_draft_k

    loaded_m, loaded_mtp = FastQwen3Model.from_pretrained(mdir, enable_fusion=False)
    drafter = Qwen3MtpDrafter.from_mtp_weights(loaded_m, loaded_mtp)
    assert drafter is not None
    assert loaded_m.enable_fusion is False
    assert recommended_draft_k(1, has_grammar=False) == 3
    assert recommended_draft_k(1, has_grammar=True) == 3
    assert should_use_speculative_qwen(1, 0.0, speculative=None, has_native_mtp=True, hidden_size=4096, is_moe=True) is False
    assert should_use_speculative_qwen(1, 0.0, speculative=None, has_native_mtp=True, hidden_size=4096, is_moe=False) is True

    # Bool `mtp_drafter=True/False` on FastQwen3Engine works cleanly without AttributeError
    (mdir / "tokenizer.json").write_text(
        tok.backend_tokenizer.to_str() if hasattr(tok, "backend_tokenizer") else (tmp_path / "tokenizer.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    eng_mtp_true = FastQwen3Engine(model_dir=mdir, mtp_drafter=True, warmup=False, prefix_cache_mb=0)
    assert eng_mtp_true.mtp_drafter is not None
    eng_mtp_true.close()
    eng_mtp_false = FastQwen3Engine(model_dir=mdir, mtp_drafter=False, warmup=False, prefix_cache_mb=0)
    assert eng_mtp_false.mtp_drafter is None
    eng_mtp_false.close()


def test_thinking_early_exit_mtp_long_parity_and_seed_determinism(tmp_path: Path) -> None:
    """Verify `<think>` `upfront_ff` stop exit, `>10`-tok MTP parity vs non-spec, and `seed=` determinism."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=False)
    w = _make_synthetic_qwen3_weights(cfg, seed=29, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    mtp_w = {k: v for k, v in w.items() if k.startswith("mtp.")}
    drafter = Qwen3MtpDrafter.from_mtp_weights(model, mtp_w)
    assert drafter is not None

    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False)
    # 1. Fixed constant schema where `upfront_ff` closes matcher immediately (`< max_tokens`) after thinking
    const_schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean", "const": True}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    res_think = eng.generate(
        "Emit fixed boolean.",
        json_schema=const_schema,
        max_tokens=64,
        enable_thinking=True,
        thinking_budget_tokens=4,
        allow_short_thinking_budget=True,
    )
    assert res_think.valid_schema is True
    assert res_think.parsed == {"ok": True}

    # 2. >10-token MTP decode parity against `speculative=False` (syncs `mtp_cache` via exact `acc_h`)
    r_nospec = eng.generate("Summarize technical notes.", max_tokens=20, speculative=False, temperature=0.0)
    r_spec = eng.generate("Summarize technical notes.", max_tokens=20, speculative=True, temperature=0.0)
    assert r_spec.token_ids == r_nospec.token_ids
    assert len(r_spec.token_ids) >= 12

    # 3. Deterministic `seed=` sampling parity (`generate` vs repeated `generate` / `generate_batch`)
    s1 = eng.generate("Pick sample tokens.", max_tokens=12, temperature=0.8, seed=1234, speculative=False)
    s2 = eng.generate("Pick sample tokens.", max_tokens=12, temperature=0.8, seed=1234, speculative=False)
    assert s1.token_ids == s2.token_ids
    b2 = eng.generate_batch(["Pick sample tokens.", "Other prompt."], max_tokens=12, temperature=0.8, seed=1234, batch_size=2)
    assert len(b2.items) == 2
    eng.close()


def test_prefix_tree_multi_chunk_wave_reuse_and_chunked_ragged_parity(tmp_path: Path) -> None:
    """Verify atomic multi-chunk `PrefixTree` (`kv_i8`, wave reuse) and `S > 256` chunked `B=1` vs `B=4` ragged parity."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=37, include_mtp=False)
    model = FastQwen3Model(cfg, w)

    prev_lim = mx.set_cache_limit(128 << 20)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        max_prefix_cache_entries=0,
        kv_i8=True,
        mlx_cache_limit_mb=64,
    )
    try:
        # 2+ full `256`-token chunks (`~600` byte tokens) so chunk 1 + chunk 2 publish atomically with `kv_i8`
        p_long = ("Statutory record section header. " * 20)
        b_ref = [eng.generate(p_long + sfx, max_tokens=10, temperature=0.0, speculative=False) for sfx in ("A", "Longer B suffix", "C!!", "Extra D words")]
        assert eng.prefix_tree is not None and eng.prefix_tree.snapshot_count >= 2

        # Force wave (`batch_size=4`) with `max_prefix_cache_entries=0` so `PrefixTree` feeds wave LCP directly!
        b_wave = eng.generate_batch(
            [p_long + sfx for sfx in ("A", "Longer B suffix", "C!!", "Extra D words")],
            max_tokens=10,
            temperature=0.0,
            batch_size=4,
            speculative=False,
        )
        assert [it.token_ids for it in b_wave.items] == [it.token_ids for it in b_ref]

        # Test ragged `S > 256` chunked wave prefill without `PrefixTree` interference
        eng2 = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_prefix_cache_entries=0, kv_i8=False)
        ragged_prompts = [
            "Alpha " * 55,
            "Beta words " * 40,
            "Gamma record " * 45,
            "Delta payload " * 60,
        ]
        r_single = [eng2.generate(p, max_tokens=8, temperature=0.0, speculative=False).token_ids for p in ragged_prompts]
        r_batch = [it.token_ids for it in eng2.generate_batch(ragged_prompts, max_tokens=8, temperature=0.0, batch_size=4).items]
        assert r_batch == r_single
        eng2.close()
    finally:
        eng.close()

        mx.set_cache_limit(prev_lim)


def test_mtp_independent_norm_autodetect_and_bytelevel_vocab_remap(tmp_path: Path) -> None:
    """Verify `detect_mtp_norm_add_one` handles raw MTP weights on folded OptiQ and `build_ascii_latin_subset` caps ByteLevel CJK."""
    from tokenizers import Tokenizer as HfTokenizer
    from fast_qwen3 import QwenVocabRemapper
    from fast_qwen3.mtp_drafter import detect_mtp_norm_add_one

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    # Main model folded (+1), raw zero-centered MTP weights (as in `9B-OptiQ` `optiq/mtp.safetensors`)
    main_w = _make_synthetic_qwen3_weights(cfg, seed=19, zero_centered_norms=False, include_mtp=False)
    mtp_raw_w = {
        k: v for k, v in _make_synthetic_qwen3_weights(cfg, seed=23, zero_centered_norms=True, include_mtp=True).items() if k.startswith("mtp.")
    }
    # Emulate negative raw pre_fc norms seen in HF Qwen3.5 MTP weights
    mtp_raw_w["mtp.pre_fc_norm_embedding.weight"] = mx.full((cfg.hidden_size,), -0.45, dtype=mx.bfloat16)
    mtp_raw_w["mtp.pre_fc_norm_hidden.weight"] = mx.full((cfg.hidden_size,), -0.25, dtype=mx.bfloat16)
    mtp_raw_w["mtp.norm.weight"] = mx.full((cfg.hidden_size,), 1.4, dtype=mx.bfloat16)

    folded_model = FastQwen3Model(cfg, main_w, norm_add_one=False, enable_fusion=False)
    assert detect_mtp_norm_add_one(mtp_raw_w, fallback=folded_model.norm_add_one) is True
    drafter_raw = Qwen3MtpDrafter.from_mtp_weights(folded_model, mtp_raw_w)
    assert drafter_raw is not None
    assert abs(float(mx.mean(drafter_raw.pre_fc_norm_embedding.weight.astype(mx.float32)).item()) - 0.55) < 0.05

    mtp_folded_w = {
        k: v for k, v in _make_synthetic_qwen3_weights(cfg, seed=29, zero_centered_norms=False, include_mtp=True).items() if k.startswith("mtp.")
    }
    assert detect_mtp_norm_add_one(mtp_folded_w, fallback=False) is False
    drafter_folded = Qwen3MtpDrafter.from_mtp_weights(folded_model, mtp_folded_w)
    assert drafter_folded is not None
    assert abs(float(mx.mean(drafter_folded.pre_fc_norm_embedding.weight.astype(mx.float32)).item()) - 1.0) < 0.08

    # ByteLevel tokenizer encodes CJK UTF-8 bytes as Latin-1 chars (< 0x0250); decoded check must filter CJK and honor target_size
    vocab = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok_bl = HfTokenizer(BPE(vocab=vocab, merges=[]))
    tok_bl.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok_bl.decoder = ByteLevelDecoder(add_prefix_space=False)
    # Add >300 ASCII tokens after a small prefix so CJK (`tid >= 275`) is outside `must_prefix` (`<= 256` for target_size=600)
    tok_bl.add_tokens(["hello", "world"])
    tok_bl.add_tokens([f"padtok{i}" for i in range(40)])
    tok_bl.add_tokens(["çļĦ", "ä¸Ń"])  # ByteLevel encodings of CJK '的' and '中'
    tok_bl.add_tokens([f"posttok{i}" for i in range(1100)])
    cjk_de = tok_bl.token_to_id("çļĦ")
    cjk_zh = tok_bl.token_to_id("ä¸Ń")
    ascii_hello = tok_bl.token_to_id("hello")
    assert cjk_de > 290 and tok_bl.decode([cjk_de]) == "的"

    remap_uncapped = QwenVocabRemapper.build_ascii_latin_subset(
        tok_bl, full_vocab_size=tok_bl.get_vocab_size(), target_size=None
    )
    # Use target_size=500 so must_prefix = 256; cjk_de (~298 >= 256) is checked cleanly and excluded
    remap_capped = QwenVocabRemapper.build_ascii_latin_subset(
        tok_bl, full_vocab_size=tok_bl.get_vocab_size(), target_size=500
    )
    assert remap_capped.vocab_size == 500
    assert ascii_hello in set(remap_capped.new_to_old.tolist())
    assert cjk_de not in set(remap_capped.new_to_old.tolist())
    assert cjk_zh not in set(remap_capped.new_to_old.tolist())
    assert remap_uncapped.vocab_size > 500


def test_fused_kv_q8_and_quarot_q4_with_prefix_tree_cpu(tmp_path: Path) -> None:
    """Verify `kv_i8='q8'` (`fused_quantized_sdpa`), `kv_i8='q4_quarot'` (`FWHT-64`), cross-mode snapshots, and `PrefixTree`."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=37, include_mtp=False)
    model = FastQwen3Model(cfg, weights, enable_fusion=True)

    ids = mx.array([[12, 19, 23, 31, 41, 47, 53, 59, 61, 67]], dtype=mx.int32)
    c_bf16 = model.make_cache(kv_i8="bf16")
    c_q8 = model.make_cache(kv_i8="q8")
    c_q4 = model.make_cache(kv_i8="q4_quarot")

    y_bf16 = model(ids[:, :8], cache=c_bf16)[:, -1, :].astype(mx.float32)
    y_q8 = model(ids[:, :8], cache=c_q8)[:, -1, :].astype(mx.float32)
    y_q4 = model(ids[:, :8], cache=c_q4)[:, -1, :].astype(mx.float32)
    mx.eval(y_bf16, y_q8, y_q4)

    def _cos(a: mx.array, b: mx.array) -> float:
        an = a / mx.maximum(mx.linalg.norm(a), 1e-8)
        bn = b / mx.maximum(mx.linalg.norm(b), 1e-8)
        return float(mx.sum(an * bn).item())

    assert _cos(y_bf16, y_q8) > 0.999
    assert _cos(y_bf16, y_q4) > 0.990

    snap_q8_8 = snapshot_hybrid_cache(ids[0, :8].tolist(), c_q8, compress_gdn_int8=False)
    snap_q4_8 = snapshot_hybrid_cache(ids[0, :8].tolist(), c_q4, compress_gdn_int8=False)

    # Decode step (`L=1`) exercises `qvm_split_k` / `qmv` strided slice path on non-compact grown cache!
    d_bf16 = model(ids[:, 8:9], cache=c_bf16)[:, -1, :].astype(mx.float32)
    d_q8 = model(ids[:, 8:9], cache=c_q8)[:, -1, :].astype(mx.float32)
    d_q4 = model(ids[:, 8:9], cache=c_q4)[:, -1, :].astype(mx.float32)
    mx.eval(d_bf16, d_q8, d_q4)
    assert _cos(d_bf16, d_q8) > 0.999
    assert _cos(d_bf16, d_q4) > 0.990

    # Rewind `GrowingKVCache` (`rewind_to(8)`) + restore GDN state matches exact pre-rewind decode logits (`0.0` ULP)!
    for cache_i, snap_8, ref_d, mode_k in ((c_q8, snap_q8_8, d_q8, "q8"), (c_q4, snap_q4_8, d_q4, "q4_quarot")):
        restored_8 = restore_hybrid_cache(snap_8, kv_i8=mode_k)
        for idx_l, lc in enumerate(cache_i):
            if hasattr(lc, "rewind_to"):
                lc.rewind_to(8)
            else:
                cache_i[idx_l] = restored_8[idx_l]
        d_replay = model(ids[:, 8:9], cache=cache_i)[:, -1, :].astype(mx.float32)
        mx.eval(d_replay)
        assert float(mx.max(mx.abs(d_replay - ref_d)).item()) == 0.0

    # Cross-mode snapshot (`bf16 -> q4_quarot` and `q4_quarot -> q8`) preserves coherent forward step
    snap_bf16 = snapshot_hybrid_cache(ids[0, :9].tolist(), c_bf16)
    c_restored_q4 = restore_hybrid_cache(snap_bf16, kv_i8="q4_quarot")
    step_from_snap = model(ids[:, 9:10], cache=c_restored_q4)[:, -1, :].astype(mx.float32)
    step_bf16_ref = model(ids[:, 9:10], cache=c_bf16)[:, -1, :].astype(mx.float32)
    mx.eval(step_from_snap, step_bf16_ref)
    assert _cos(step_bf16_ref, step_from_snap) > 0.990

    # Full `FastQwen3Engine` + `PrefixTree` chunked storage under `kv_i8="q8"` and `kv_i8="q4_quarot"`
    shared_prefix = "Shared extraction context block " * 10  # 320 byte-level tokens -> >= 1 256-token PrefixTree chunk!
    tree_bytes: dict[str, int] = {}
    for kv_mode in ("q8", "q4_quarot"):
        eng = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb=64,
            kv_i8=kv_mode,
        )
        try:
            r1 = eng.generate(shared_prefix + "Question Alpha?", max_tokens=6, temperature=0.0, speculative=False)
            r2 = eng.generate(shared_prefix + "Question Alpha?", max_tokens=6, temperature=0.0, speculative=False)
            assert r1.token_ids == r2.token_ids
            assert eng.prefix_tree is not None and eng.prefix_tree.node_count >= 1 and eng.prefix_tree.bytes_held > 0
            tree_bytes[kv_mode] = eng.prefix_tree.bytes_held
        finally:
            eng.close()
    assert tree_bytes["q4_quarot"] < tree_bytes["q8"]


def test_fast_qwen3_lazy_multimodal_generate_cpu(tmp_path: Path) -> None:
    """Verify lazy multimodal `generate(..., images=...)`, MRoPE expansion, JSON schema, and zero-ViT text isolation."""
    from PIL import Image, ImageDraw
    from tokenizers import Tokenizer as HfTokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from fast_shared.qwen35_vision import FastQwen35VisionModel, Qwen35VisionConfig

    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    bpe = HfTokenizer(BPE(vocab=vocab, merges=[]))
    bpe.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bpe.decoder = ByteLevelDecoder(add_prefix_space=False)
    specials = [
        AddedToken("<|endoftext|>", special=True),
        AddedToken("<|im_start|>", special=True),
        AddedToken("<|im_end|>", special=True),
        AddedToken("<think>", special=True),
        AddedToken("</think>", special=True),
        AddedToken("<|vision_start|>", special=True),
        AddedToken("<|image_pad|>", special=True),
        AddedToken("<|vision_end|>", special=True),
    ]
    bpe.add_special_tokens(specials)
    tok_p = tmp_path / "tok_vlm.json"
    bpe.save(str(tok_p))
    tok = FastQwen3Tokenizer(tok_p, full_vocab_size=bpe.get_vocab_size(with_added_tokens=True))

    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=41, include_mtp=False)
    model = FastQwen3Model(cfg, weights, enable_fusion=True)

    # 1. Text-only model_dir without vision_config raises clear ValueError on images, while text generate leaves _vision_model None
    text_only_dir = tmp_path / "text_only_ckpt"
    text_only_dir.mkdir()
    (text_only_dir / "config.json").write_text(json.dumps({"hidden_size": 128}), encoding="utf-8")
    model.model_dir = text_only_dir

    im = Image.new("RGB", (64, 64), (240, 240, 240))
    ImageDraw.Draw(im).rectangle([8, 8, 56, 56], fill=(20, 20, 20))

    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=8)
    try:
        r_txt = eng.generate("Hello", max_tokens=4, temperature=0.0, speculative=False)
        assert r_txt.completion_tokens >= 1
        assert eng._vision_model is None
        with pytest.raises(ValueError, match="vision_config"):
            eng.generate("Describe", images=[im], max_tokens=4, temperature=0.0)

        # 2. Inject synthetic tiny ViT (`out_hidden_size=128`) and verify multimodal prefill + MRoPE + JSON schema decode
        vcfg = Qwen35VisionConfig(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=128,
            num_position_embeddings=64,
        )
        tiny_vis = FastQwen35VisionModel(vcfg)
        mx.eval(tiny_vis.parameters())
        eng._vision_model = tiny_vis

        r_mm = eng.generate("Extract", images=[im], max_tokens=5, temperature=0.0, speculative=False)
        assert r_mm.prompt_tokens > r_txt.prompt_tokens
        assert r_mm.completion_tokens >= 1

        sch = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        r_json = eng.generate(
            "JSON",
            images=[im],
            json_schema=sch,
            max_tokens=16,
            temperature=0.0,
            speculative=False,
        )
        assert json.loads(r_json.text)["ok"] in (True, False)
    finally:
        eng.close()

        assert eng._vision_model is None


def test_qwen3_apple10_mpp_gating_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_qwen3 import should_use_qwen_mpp_linear

    monkeypatch.delenv("FAST_SILICON_QWEN3_MPP", raising=False)
    monkeypatch.delenv("FAST_SILICON_QWEN3_MPP_W8A8", raising=False)
    monkeypatch.delenv("FAST_SILICON_MPP_W8A8", raising=False)

    # Apple9 / M4 and earlier must stay disabled regardless of shape or batch length
    for bits in (4, 8):
        assert not should_use_qwen_mpp_linear(1024, 4096, 12288, bits=bits, apple10_nax=False, allow_w8a8=True)

    # Qwen3.5-4B/9B 4-bit shapes: reject M<128 (0.33x..0.90x slower on M5), accept M>=128; reject <8M MACs
    assert not should_use_qwen_mpp_linear(32, 2560, 9216, bits=4, apple10_nax=True)
    assert not should_use_qwen_mpp_linear(64, 4096, 12288, bits=4, apple10_nax=True)
    assert should_use_qwen_mpp_linear(128, 2560, 9216, bits=4, apple10_nax=True)
    assert should_use_qwen_mpp_linear(256, 9216, 2560, bits=4, apple10_nax=True)
    assert should_use_qwen_mpp_linear(128, 4096, 24576, bits=4, apple10_nax=True)
    assert not should_use_qwen_mpp_linear(512, 4096, 1024, bits=4, apple10_nax=True)

    # 8-bit defaults OFF without opt-in
    assert not should_use_qwen_mpp_linear(512, 12288, 4096, bits=8, apple10_nax=True)
    # 8-bit opt-in activates large >=8M @ M>=64 and medium OvisOCR2 (1024x7168, 3584x1024) @ M>=128
    assert should_use_qwen_mpp_linear(64, 12288, 4096, bits=8, apple10_nax=True, allow_w8a8=True)
    assert not should_use_qwen_mpp_linear(64, 1024, 7168, bits=8, apple10_nax=True, allow_w8a8=True)
    assert should_use_qwen_mpp_linear(128, 1024, 7168, bits=8, apple10_nax=True, allow_w8a8=True)
    assert not should_use_qwen_mpp_linear(64, 3584, 1024, bits=8, apple10_nax=True, allow_w8a8=True)
    assert should_use_qwen_mpp_linear(128, 3584, 1024, bits=8, apple10_nax=True, allow_w8a8=True)
    assert not should_use_qwen_mpp_linear(512, 1024, 1024, bits=8, apple10_nax=True, allow_w8a8=True)

    # Env overrides: FAST_SILICON_QWEN3_MPP_W8A8, "w4a8", and "0"
    monkeypatch.setenv("FAST_SILICON_QWEN3_MPP_W8A8", "1")
    assert should_use_qwen_mpp_linear(64, 12288, 4096, bits=8, apple10_nax=True)
    monkeypatch.setenv("FAST_SILICON_QWEN3_MPP", "w4a8")
    assert should_use_qwen_mpp_linear(128, 4096, 12288, bits=4, apple10_nax=True)
    assert not should_use_qwen_mpp_linear(128, 12288, 4096, bits=8, apple10_nax=True)
    monkeypatch.setenv("FAST_SILICON_QWEN3_MPP", "0")
    assert not should_use_qwen_mpp_linear(512, 4096, 12288, bits=4, apple10_nax=True)


def test_qwen3_mpp_estimate_pack_bytes_respects_packs_meta_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_qwen3._mpp_linear as mpp_mod
    from fast_qwen3._mpp_linear import QwenMppPackState

    k, n = 4096, 12288
    expected_meta = 4 * n * (k // 64)
    monkeypatch.setattr(mpp_mod._metal_mpp_int8, "PACKS_META_ONLY", True, raising=False)
    assert QwenMppPackState.estimate_pack_bytes(k, n, bits=8) == expected_meta
    assert QwenMppPackState.estimate_pack_bytes(k, n, bits=4) == expected_meta

    monkeypatch.setattr(mpp_mod._metal_mpp_int8, "PACKS_META_ONLY", False, raising=False)
    assert QwenMppPackState.estimate_pack_bytes(k, n, bits=8) == (k * n) + 2 * n * (k // 64)


def test_qwen3_mpp_shared_group_budget_shed_and_lora_grad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_qwen3._mpp_linear as mpp_mod

    # Deterministic host-independent fake MPP kernels executing exact affine qmm
    pack_calls = 0
    quant_calls = 0
    mpp_calls: list[tuple[int, bool]] = []

    def _fake_pack(wq: mx.array, sq: mx.array, bq: mx.array, *, bits: int, group_size: int = 64):
        nonlocal pack_calls
        pack_calls += 1
        return mx.zeros((wq.shape[0], int(sq.shape[-1]) * 64), dtype=mx.uint8), mx.zeros_like(sq)

    def _fake_quant(x: mx.array):
        nonlocal quant_calls
        quant_calls += 1
        m_i, k_i = int(x.shape[0]), int(x.shape[1])
        return mx.zeros((m_i, k_i), dtype=mx.int8), mx.ones((m_i, k_i // 64), dtype=mx.bfloat16)

    def _fake_mpp_linear(
        x: mx.array,
        wq: mx.array,
        sq: mx.array,
        bq: mx.array,
        *,
        bits: int,
        group_size: int = 64,
        mode: str = "affine",
        bias: mx.array | None = None,
        out_dtype: mx.Dtype | None = None,
        packed_weights=None,
        prequantized_x=None,
    ) -> mx.array:
        mpp_calls.append((int(bits), prequantized_x is not None))
        assert packed_weights is not None
        out = mx.quantized_matmul(
            x, wq, scales=sq, biases=bq, transpose=True, group_size=group_size, bits=bits, mode=mode
        )
        if bias is not None:
            out = out + bias
        return out.astype(out_dtype or x.dtype)

    monkeypatch.setattr(mpp_mod, "pack_affine_weights_for_mpp_i8", _fake_pack)
    monkeypatch.setattr(mpp_mod, "quantize_activations_i8_k64", _fake_quant)
    monkeypatch.setattr(mpp_mod, "mpp_quantized_linear", _fake_mpp_linear)

    # Build a 1-layer full-attention Qwen3 model sized so MLP meets >=8M MACs (1536 x 6144 = 9.44M)
    # with mixed 4-bit + 8-bit gate_up buckets -> tests shared prequantized_x + LoRA VJP!
    cfg = Qwen3Config(
        hidden_size=1536,
        intermediate_size=6144,
        num_hidden_layers=1,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=64,
        layer_types=["full_attention"],
        tie_word_embeddings=True,
    )
    rng = np.random.default_rng(7)

    def r_w(rows: int, cols: int) -> mx.array:
        return mx.array((rng.normal(scale=0.02, size=(rows, cols))).astype(np.float32), dtype=mx.bfloat16)

    def q_tens(prefix: str, rows: int, cols: int, bits: int, out_w: dict[str, mx.array]) -> None:
        wq, sq, bq = mx.quantize(r_w(rows, cols), group_size=64, bits=bits, mode="affine")
        out_w[f"{prefix}.weight"] = wq
        out_w[f"{prefix}.scales"] = sq
        out_w[f"{prefix}.biases"] = bq

    h, inter, v = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.input_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
    }
    q_tens("model.layers.0.self_attn.q_proj", 2 * 6 * 256, h, 4, w)
    q_tens("model.layers.0.self_attn.k_proj", 2 * 256, h, 8, w)
    q_tens("model.layers.0.self_attn.v_proj", 2 * 256, h, 8, w)
    q_tens("model.layers.0.self_attn.o_proj", h, 6 * 256, 4, w)
    w["model.layers.0.self_attn.q_norm.weight"] = mx.ones((256,), dtype=mx.bfloat16)
    w["model.layers.0.self_attn.k_norm.weight"] = mx.ones((256,), dtype=mx.bfloat16)
    q_tens("model.layers.0.mlp.gate_proj", inter, h, 4, w)
    q_tens("model.layers.0.mlp.up_proj", inter, h, 8, w)
    q_tens("model.layers.0.mlp.down_proj", h, inter, 4, w)
    mx.eval(*w.values())

    ref_model = FastQwen3Model(cfg, w, enable_fusion=True, enable_mpp_linear=False)
    mpp_model = FastQwen3Model(cfg, w, enable_fusion=True, enable_mpp_linear=True, mpp_w8a8=True, apple10_nax=True)
    # Tight enough to hold gate_proj (4b), up_proj (8b), and down_proj (4b) (~28.8 MB), tested below too
    assert len(mpp_model.layers[0].mlp.gate_up.buckets) == 2

    # 1. Decode / short sequence (L=32 < 64): zero MPP dispatches, zero pack calls
    x_short = mx.array([list(range(32))], dtype=mx.int32)
    y_short_mpp = mpp_model(x_short)
    y_short_ref = ref_model(x_short)
    mx.eval(y_short_mpp, y_short_ref)
    assert pack_calls == 0 and mpp_model.mpp_linear_stats()["w4_calls"] == 0

    # 2. Prefill L=128: triggers lazy pack, shared single quantize_activations_i8_k64 for both mixed gate_up buckets, exact parity
    x_long = mx.array([[i % 64 for i in range(128)]], dtype=mx.int32)
    y_long_mpp = mpp_model(x_long)
    y_long_ref = ref_model(x_long)
    mx.eval(y_long_mpp, y_long_ref)
    assert float(mx.max(mx.abs(y_long_mpp - y_long_ref)).item()) == 0.0
    st = mpp_model.mpp_linear_stats()
    assert st["packed_modules"] == 3  # gate_proj(4b) + up_proj(8b) + down_proj(4b)
    assert st["w4_calls"] == 2 and st["w8_calls"] == 1
    assert st["shared_quant_calls"] == 1 and quant_calls == 1
    assert any(b == 4 and shared for b, shared in mpp_calls)
    assert any(b == 8 and shared for b, shared in mpp_calls)

    # 3. Autograd + LoRA compatibility through MppQuantizedLinear & MppBucketedLinearGroup
    la = mx.ones((4, h), dtype=mx.bfloat16) * 0.01
    lb = mx.ones((inter, 4), dtype=mx.bfloat16) * 0.01
    mpp_model.apply_lora_tensors({"model.layers.0.mlp.gate_proj": (la, lb, 2.0)})
    embs = mpp_model.embed_tokens(x_long)

    def _loss(e: mx.array) -> mx.array:
        return mx.mean(mpp_model.forward_hidden(inputs_embeds=e) ** 2)

    loss_val, g_emb = mx.value_and_grad(_loss)(embs)
    mx.eval(loss_val, g_emb)
    assert float(mx.sum(mx.abs(g_emb)).item()) > 0.0

    # 4. Shed clears packed weights via engine._on_memory_shed & tight budget falls back cleanly
    tok = _make_tiny_byte_tokenizer(tmp_path)
    eng = FastQwen3Engine(model=mpp_model, tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        eng._on_memory_shed()
        assert mpp_model.mpp_linear_stats()["packed_modules"] == 0
        mpp_model._mpp_state.max_pack_bytes = 1024  # force budget skip
        y_fallback = mpp_model(x_long)
        mx.eval(y_fallback)
        assert mpp_model.mpp_linear_stats()["budget_skips"] >= 1
    finally:
        eng.close()


def test_compact_hybrid_cache_pack_waves_and_generate_batch_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `compact_hybrid_cache`, `pack_length_waves`, and batched `generate_batch(..., images=...)` parity."""
    from PIL import Image, ImageDraw
    from tokenizers import Tokenizer as HfTokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from fast_shared.qwen35_vision import FastQwen35VisionModel, Qwen35VisionConfig
    from fast_qwen3.model import DeltaSlotCache, GrowingKVCache, compact_hybrid_cache
    from fast_qwen3.multimodal_batch import pack_length_waves

    # 1. Cache row compaction slices BF16 KV, q4_quarot packed KV, and GDN DeltaSlotCache rows identically
    kv_bf16 = GrowingKVCache(step=16, kv_i8=False)
    kv_bf16.update_and_fetch(
        mx.arange(4, dtype=mx.float32)[:, None, None, None] * mx.ones((4, 2, 3, 8), dtype=mx.bfloat16),
        mx.ones((4, 2, 3, 8), dtype=mx.bfloat16),
    )
    kv_q4 = GrowingKVCache(step=16, kv_i8="q4_quarot", kv_bf16_window=True)
    kv_q4.update_and_fetch(
        (mx.arange(4, dtype=mx.float32)[:, None, None, None] + 1.0).astype(mx.bfloat16)
        * mx.ones((4, 2, 72, 64), dtype=mx.bfloat16),
        mx.ones((4, 2, 72, 64), dtype=mx.bfloat16),
    )
    gdn = DeltaSlotCache()
    gdn.conv_state = mx.arange(4, dtype=mx.float32)[:, None, None] * mx.ones((4, 3, 8), dtype=mx.bfloat16)
    gdn.rec_state = mx.arange(4, dtype=mx.float32)[:, None, None, None] * mx.ones((4, 2, 4, 4), dtype=mx.float32)

    cache_list = [gdn, kv_bf16, kv_q4]
    compact_hybrid_cache(cache_list, [1, 3])
    assert kv_q4._qcache is not None
    assert kv_q4._qcache.has_bf16_window
    assert kv_q4._qcache.k_sink is not None and kv_q4._qcache.k_hot is not None
    assert kv_q4._qcache.k_w is not None and kv_q4._qcache.k_s is not None and kv_q4._qcache.v_w is not None
    assert kv_bf16.keys is not None and kv_bf16.values is not None
    assert gdn.conv_state is not None and gdn.rec_state is not None
    mx.eval(
        gdn.conv_state,
        gdn.rec_state,
        kv_bf16.keys,
        kv_q4._qcache.k_sink,
        kv_q4._qcache.k_w,
        kv_q4._qcache.k_s,
        kv_q4._qcache.k_hot,
    )
    assert kv_bf16.keys.shape[0] == 2 and kv_bf16.values.shape[0] == 2
    assert float(kv_bf16.keys[0, 0, 0, 0].item()) == 1.0 and float(kv_bf16.keys[1, 0, 0, 0].item()) == 3.0
    assert kv_q4._qcache.k_sink.shape[0] == 2 and kv_q4._qcache.k_hot.shape[0] == 2
    assert kv_q4._qcache.k_w.shape[0] == 2 and kv_q4._qcache.k_s.shape[0] == 2 and kv_q4._qcache.v_w.shape[0] == 2
    k_dq, _ = kv_q4._qcache.fetch_dequantized()
    mx.eval(k_dq)
    assert abs(float(k_dq[0, 0, 0, 0].item()) - 2.0) < 0.25 and abs(float(k_dq[1, 0, 0, 0].item()) - 4.0) < 0.25
    assert abs(float(k_dq[0, 0, 10, 0].item()) - 2.0) < 0.25 and abs(float(k_dq[1, 0, 71, 0].item()) - 4.0) < 0.25
    assert gdn.conv_state.shape[0] == 2 and float(gdn.rec_state[1, 0, 0, 0].item()) == 3.0

    # 2. Wave packing handles out-of-order lengths, max_pad_ratio, and max_wave_tokens bounds
    waves = pack_length_waves([100, 120, 260, 140], lambda x: x, 4, max_pad_ratio=1.5, max_wave_tokens=1000)
    assert waves == [[100, 120], [260], [140]]

    # 3. Synthetic VLM + tiny ViT: batched generate_batch(..., images=...) matches B=1 generate(..., images=...)
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    bpe = HfTokenizer(BPE(vocab=vocab, merges=[]))
    bpe.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bpe.decoder = ByteLevelDecoder(add_prefix_space=False)
    bpe.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|vision_start|>", special=True),
            AddedToken("<|image_pad|>", special=True),
            AddedToken("<|vision_end|>", special=True),
        ]
    )
    tok_p = tmp_path / "tok_vlm_batch.json"
    bpe.save(str(tok_p))
    tok = FastQwen3Tokenizer(tok_p, full_vocab_size=bpe.get_vocab_size(with_added_tokens=True))

    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=43, include_mtp=False)
    model = FastQwen3Model(cfg, weights, enable_fusion=True)
    vcfg = Qwen35VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=128,
        num_position_embeddings=64,
    )
    tiny_vis = FastQwen35VisionModel(vcfg)
    mx.eval(tiny_vis.parameters())

    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=8)
    eng._vision_model = tiny_vis
    try:
        im_sq = Image.new("RGB", (64, 64), (240, 240, 240))
        ImageDraw.Draw(im_sq).rectangle([8, 8, 56, 56], fill=(20, 20, 20))
        im_tall = Image.new("RGB", (64, 128), (235, 235, 235))
        ImageDraw.Draw(im_tall).rectangle([10, 10, 54, 110], fill=(30, 60, 90))

        sch = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        prompts = ["Alpha item", "Beta tall image", "Gamma text-only", "Delta square"]
        imgs: list[Any] = [[im_sq], [im_tall], None, [im_sq]]
        ref = [
            eng.generate(
                p,
                images=(im_list if im_list else None),
                json_schema=sch,
                max_tokens=16,
                temperature=0.0,
                speculative=False,
            )
            for p, im_list in zip(prompts, imgs)
        ]
        bat = eng.generate_batch(
            prompts,
            images=imgs,
            json_schema=sch,
            max_tokens=16,
            temperature=0.0,
            batch_size=4,
            compact_active=True,
            max_pad_ratio=1.8,
        )
        assert len(bat.items) == 4
        assert "waves" in bat.stats and "compactions" in bat.stats
        for r_item, b_item in zip(ref, bat.items):
            assert b_item.text == r_item.text
            assert b_item.token_ids == r_item.token_ids
            assert b_item.valid_schema is True

        # 3b. Short multimodal waves (<=1024 tok) ignore max_pad_ratio=1.8 to avoid extra decode waves,
        #     while long waves (>1024 tok) still forward max_pad_ratio cleanly.
        from fast_qwen3 import multimodal_batch as mm_mod

        im_wide = Image.new("RGB", (256, 64), (225, 225, 225))
        bat_short = eng.generate_batch(
            ["Short", "Medium"],
            images=[[im_sq], [im_wide]],
            max_tokens=4,
            temperature=0.0,
            batch_size=4,
            max_pad_ratio=1.8,
        )
        assert bat_short.stats["waves"] == 1

        seen_ratios: list[float | None] = []
        real_pack = mm_mod.pack_length_waves

        def _spy_pack(*args: Any, **kwargs: Any):
            seen_ratios.append(kwargs.get("max_pad_ratio"))
            return real_pack(*args, **kwargs)

        monkeypatch.setattr(mm_mod, "pack_length_waves", _spy_pack)
        _ = eng.generate_batch(
            ["w " * 560, "tiny"],
            images=[[im_sq], [im_sq]],
            max_tokens=2,
            temperature=0.0,
            batch_size=4,
            max_pad_ratio=1.8,
        )
        assert seen_ratios[-1] == 1.8

        # 4. Text-only compact_active batched wave matches B=1 generate
        txt_prompts = ["Short?", "Somewhat longer prompt alpha beta gamma", "Med prompt", "Another prompt here"]
        txt_ref = [eng.generate(p, max_tokens=12, temperature=0.0, speculative=False) for p in txt_prompts]
        txt_bat = eng.generate_batch(txt_prompts, max_tokens=12, temperature=0.0, batch_size=4, compact_active=True)
        for r_item, b_item in zip(txt_ref, txt_bat.items):
            assert b_item.token_ids == r_item.token_ids
    finally:
        eng.close()


def test_engine_non_lcp_make_cache_batch_size_and_kv_mode_cutoff_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-CPU test (mocked model/`mx`) for Fix 1 (`make_cache(..., batch_size=b_sz)`) & Fix 2 (`_resolve_kv_i8`)."""
    import types
    import fast_qwen3.engine as engine_mod
    import fast_shared.hw_check as hw_check_mod

    tok = _make_tiny_byte_tokenizer(tmp_path)
    hidden_sz = 16
    vocab_sz = tok.vocab_size

    class _PureArray:
        def __init__(self, data: np.ndarray, dtype: str = "float32") -> None:
            self.data = np.asarray(data)
            self._dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape

        @property
        def size(self) -> int:
            return int(self.data.size)

        @property
        def ndim(self) -> int:
            return int(self.data.ndim)

        @property
        def dtype(self) -> str:
            return self._dtype

        def astype(self, dtype: str) -> "_PureArray":
            np_dt = np.int32 if dtype == "int32" else np.float32
            return _PureArray(self.data.astype(np_dt), dtype=dtype)

        def tolist(self) -> Any:
            return self.data.tolist()

        def item(self) -> Any:
            return self.data.item()

        def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
            arr = np.asarray(self.data, dtype=dtype)
            return arr.copy() if copy else arr

        def __getitem__(self, key: Any) -> "_PureArray":
            def _u(k: Any) -> Any:
                if isinstance(k, _PureArray):
                    return k.data
                if isinstance(k, tuple):
                    return tuple(_u(x) for x in k)
                return k

            return _PureArray(self.data[_u(key)], dtype=self._dtype)

        def __invert__(self) -> "_PureArray":
            return _PureArray(~self.data, dtype="bool")

        def __and__(self, other: Any) -> "_PureArray":
            rhs = other.data if isinstance(other, _PureArray) else other
            return _PureArray(self.data & rhs, dtype="bool")

        def __ge__(self, other: Any) -> "_PureArray":
            rhs = other.data if isinstance(other, _PureArray) else other
            return _PureArray(self.data >= rhs, dtype="bool")

        def __lt__(self, other: Any) -> "_PureArray":
            rhs = other.data if isinstance(other, _PureArray) else other
            return _PureArray(self.data < rhs, dtype="bool")

        def __le__(self, other: Any) -> "_PureArray":
            rhs = other.data if isinstance(other, _PureArray) else other
            return _PureArray(self.data <= rhs, dtype="bool")

    class _PureMx:
        bfloat16 = "bfloat16"
        float32 = "float32"
        int32 = "int32"

        def array(self, data: Any, dtype: str | None = None) -> _PureArray:
            arr = data.data if isinstance(data, _PureArray) else data
            np_dt = np.int32 if dtype == self.int32 else np.float32
            return _PureArray(np.array(arr, dtype=np_dt), dtype=dtype or self.float32)

        def full(self, shape: tuple[int, ...], val: Any, dtype: str | None = None) -> _PureArray:
            np_dt = np.int32 if dtype == self.int32 else np.float32
            return _PureArray(np.full(shape, val, dtype=np_dt), dtype=dtype or self.int32)

        def arange(self, n: int, dtype: str | None = None) -> _PureArray:
            return _PureArray(np.arange(n, dtype=np.int32), dtype=dtype or self.int32)

        def take(self, arr: _PureArray, idx: _PureArray, axis: int = 0) -> _PureArray:
            return _PureArray(np.take(arr.data, idx.data, axis=axis), dtype=arr.dtype)

        def take_along_axis(self, arr: _PureArray, idx: _PureArray, axis: int = 1) -> _PureArray:
            return _PureArray(np.take_along_axis(arr.data, idx.data, axis=axis), dtype=arr.dtype)

        def argmax(self, arr: _PureArray, axis: int = -1) -> _PureArray:
            return _PureArray(np.argmax(arr.data, axis=axis).astype(np.int32), dtype=self.int32)

        def isnan(self, arr: _PureArray) -> _PureArray:
            return _PureArray(np.isnan(arr.data), dtype="bool")

        def any(self, arr: _PureArray, axis: int | None = None) -> _PureArray:
            return _PureArray(np.asarray(np.any(arr.data, axis=axis)), dtype="bool")

        def where(self, cond: _PureArray, x: Any, y: Any) -> _PureArray:
            xv = x.data if isinstance(x, _PureArray) else x
            yv = y.data if isinstance(y, _PureArray) else y
            dt = x.dtype if isinstance(x, _PureArray) else (y.dtype if isinstance(y, _PureArray) else self.float32)
            return _PureArray(np.where(cond.data, xv, yv), dtype=dt)

        def eval(self, *args: Any) -> None:
            return None

        def clear_cache(self) -> None:
            return None

    fake_mx = _PureMx()
    monkeypatch.setattr(engine_mod, "mx", fake_mx)

    make_cache_calls: list[dict[str, Any]] = []
    eos_id = tok.eos_token_id

    class _StubModel:
        def __init__(self, *, head_dim: int = 128) -> None:
            self.cfg = types.SimpleNamespace(head_dim=head_dim, hidden_size=hidden_sz, is_moe=False)
            self.model_dir = None
            self.vocab_remap = None
            self.vocab_n = vocab_sz
            self.has_full_vocab_fallback = False

        def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1) -> list[dict[str, Any]]:
            make_cache_calls.append({"kv_step": kv_step, "kv_i8": kv_i8, "batch_size": batch_size})
            return [{"batch_size": batch_size, "kv_i8": kv_i8}]

        def precompute_rope_trig(self, pos_mx: _PureArray) -> tuple[_PureArray, _PureArray]:
            sh = (pos_mx.shape[0], 1, pos_mx.shape[1], 4)
            return _PureArray(np.zeros(sh, dtype=np.float32), "bfloat16"), _PureArray(np.zeros(sh, dtype=np.float32), "bfloat16")

        def forward_hidden(self, input_ids: _PureArray, cache: Any, **_kw: Any) -> _PureArray:
            b, s = input_ids.shape
            return _PureArray(np.zeros((b, s, hidden_sz), dtype=np.float32), dtype="bfloat16")

        def project_logits(self, h: _PureArray, full_vocab: bool = False) -> _PureArray:
            b, s, _ = h.shape
            lg = np.full((b, s, vocab_sz), -10.0, dtype=np.float32)
            lg[:, :, eos_id] = 10.0
            return _PureArray(lg, dtype="bfloat16")

    # 1. Verify Fix 2: _resolve_kv_i8 across Apple9 vs Apple10 and low RAM (24 GB) vs high RAM (48 GB)
    monkeypatch.setattr(hw_check_mod, "supports_apple10_nax", lambda: False)
    eng = FastQwen3Engine(model=_StubModel(head_dim=128), tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        assert eng._is_apple10 is False
        # Apple9, high RAM (48 GB)
        eng._is_low_ram = False
        assert eng._resolve_kv_i8(1, 512) == "bf16"
        assert eng._resolve_kv_i8(16, 512) == "bf16"
        assert eng._resolve_kv_i8(16, 4096) == "bf16"
        assert eng._resolve_kv_i8(32, 512) == "bf16"
        assert eng._resolve_kv_i8(64, 4096) == "bf16"
        assert eng._resolve_kv_i8(64, 8192) == "q4_quarot"
        assert eng._resolve_kv_i8(1, 16384) == "q4_quarot"
        assert eng._resolve_kv_i8(16, 32768) == "q4_quarot"

        # Apple9, low RAM (24 GB)
        eng._is_low_ram = True
        assert eng._resolve_kv_i8(16, 512) == "bf16"
        assert eng._resolve_kv_i8(32, 512) == "bf16"
        assert eng._resolve_kv_i8(64, 4096) == "q4_quarot"
        assert eng._resolve_kv_i8(1, 8192) == "q4_quarot"

        # Apple10 NAX, low RAM (24 GB Base M5): ctx cutoff raised to 16384 to preserve BF16 NAX flash-attn
        eng._is_apple10 = True
        eng._is_low_ram = True
        assert eng._resolve_kv_i8(16, 512) == "bf16"
        assert eng._resolve_kv_i8(32, 512) == "bf16"
        assert eng._resolve_kv_i8(64, 2048) == "bf16"
        assert eng._resolve_kv_i8(1, 8192) == "bf16"
        assert eng._resolve_kv_i8(64, 4096) == "q4_quarot"
        assert eng._resolve_kv_i8(1, 16384) == "q4_quarot"

        # Apple10 NAX, high RAM (48 GB M5 Pro): ctx cutoff raised to 32768
        eng._is_low_ram = False
        assert eng._resolve_kv_i8(32, 512) == "bf16"
        assert eng._resolve_kv_i8(64, 4096) == "bf16"
        assert eng._resolve_kv_i8(1, 16384) == "bf16"
        assert eng._resolve_kv_i8(64, 8192) == "q4_quarot"
        assert eng._resolve_kv_i8(1, 32768) == "q4_quarot"

        # Non-64-divisible head_dim falls back to q8 when pressure/ctx cutoff triggers
        eng.model.cfg.head_dim = 96
        assert eng._resolve_kv_i8(64, 8192) == "q8"
        assert eng._resolve_kv_i8(16, 512) == "bf16"

        # Explicit overrides remain intact
        eng.kv_i8_mode = False
        assert eng._resolve_kv_i8(64, 16384) == "bf16"
        eng.kv_i8_mode = True
        assert eng._resolve_kv_i8(1, 256) == "q8"
        eng.kv_i8_mode = "q4_quarot"
        assert eng._resolve_kv_i8(1, 256) == "q4_quarot"
        eng.kv_i8_mode = "auto"

        # 2. Verify Fix 1: non-LCP wave calls make_cache(..., batch_size=b_sz)
        eng.model.cfg.head_dim = 128
        eng._is_apple10 = False
        eng._is_low_ram = False
        res = eng.generate_batch(
            ["Alpha prompt one", "Beta prompt two", "Gamma prompt three", "Delta prompt four"],
            max_tokens=2,
            batch_size=4,
            temperature=0.0,
        )
        assert len(res.items) == 4
        assert make_cache_calls[-1]["batch_size"] == 4
        assert make_cache_calls[-1]["kv_i8"] == "bf16"
    finally:
        eng.close()

    # Verify supports_apple10_nax=True propagates into Engine.__init__
    monkeypatch.setattr(hw_check_mod, "supports_apple10_nax", lambda: True)
    eng_a10 = FastQwen3Engine(model=_StubModel(head_dim=128), tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        assert eng_a10._is_apple10 is True
    finally:
        eng_a10.close()


def test_engine_lazy_gpu_argmax_fallback_and_batch_stats_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-CPU test (mocked model/`mx`) for Fix 3 (lazy GPU argmax + selective FP32 fallback) & Fix 4 (stats)."""
    import types
    import fast_qwen3.engine as engine_mod
    import fast_shared.hw_check as hw_check_mod

    monkeypatch.setattr(hw_check_mod, "supports_apple10_nax", lambda: False)
    tok = _make_tiny_byte_tokenizer(tmp_path)
    hidden_sz = 16
    real_vocab_sz = tok.vocab_size
    padded_vocab_sz = real_vocab_sz + 16  # Padded lm_head columns beyond tokenizer vocab

    f32_casts: list[tuple[tuple[int, ...], str]] = []
    argmax_shapes: list[tuple[int, ...]] = []
    eval_shapes: list[list[tuple[int, ...]]] = []
    take_calls: list[tuple[tuple[int, ...], list[int]]] = []

    class _SpyArray:
        def __init__(self, data: np.ndarray, dtype: str = "float32") -> None:
            self.data = np.asarray(data)
            self._dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape

        @property
        def size(self) -> int:
            return int(self.data.size)

        @property
        def ndim(self) -> int:
            return int(self.data.ndim)

        @property
        def dtype(self) -> str:
            return self._dtype

        def astype(self, dtype: str) -> "_SpyArray":
            if dtype == "float32" and self._dtype != "float32":
                f32_casts.append((self.data.shape, self._dtype))
            np_dt = np.int32 if dtype == "int32" else np.float32
            return _SpyArray(self.data.astype(np_dt), dtype=dtype)

        def tolist(self) -> Any:
            return self.data.tolist()

        def item(self) -> Any:
            return self.data.item()

        def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
            arr = np.asarray(self.data, dtype=dtype)
            return arr.copy() if copy else arr

        def __getitem__(self, key: Any) -> "_SpyArray":
            def _u(k: Any) -> Any:
                if isinstance(k, _SpyArray):
                    return k.data
                if isinstance(k, tuple):
                    return tuple(_u(x) for x in k)
                return k

            return _SpyArray(self.data[_u(key)], dtype=self._dtype)

        def __invert__(self) -> "_SpyArray":
            return _SpyArray(~self.data, dtype="bool")

        def __and__(self, other: Any) -> "_SpyArray":
            rhs = other.data if isinstance(other, _SpyArray) else other
            return _SpyArray(self.data & rhs, dtype="bool")

        def __ge__(self, other: Any) -> "_SpyArray":
            rhs = other.data if isinstance(other, _SpyArray) else other
            return _SpyArray(self.data >= rhs, dtype="bool")

        def __lt__(self, other: Any) -> "_SpyArray":
            rhs = other.data if isinstance(other, _SpyArray) else other
            return _SpyArray(self.data < rhs, dtype="bool")

        def __le__(self, other: Any) -> "_SpyArray":
            rhs = other.data if isinstance(other, _SpyArray) else other
            return _SpyArray(self.data <= rhs, dtype="bool")

    class _SpyMx:
        bfloat16 = "bfloat16"
        float32 = "float32"
        int32 = "int32"

        def array(self, data: Any, dtype: str | None = None) -> _SpyArray:
            arr = data.data if isinstance(data, _SpyArray) else data
            np_dt = np.int32 if dtype == self.int32 else np.float32
            return _SpyArray(np.array(arr, dtype=np_dt), dtype=dtype or self.float32)

        def full(self, shape: tuple[int, ...], val: Any, dtype: str | None = None) -> _SpyArray:
            np_dt = np.int32 if dtype == self.int32 else np.float32
            return _SpyArray(np.full(shape, val, dtype=np_dt), dtype=dtype or self.int32)

        def arange(self, n: int, dtype: str | None = None) -> _SpyArray:
            return _SpyArray(np.arange(n, dtype=np.int32), dtype=dtype or self.int32)

        def take(self, arr: _SpyArray, idx: _SpyArray, axis: int = 0) -> _SpyArray:
            take_calls.append((arr.shape, [int(x) for x in idx.data.tolist()]))
            return _SpyArray(np.take(arr.data, idx.data, axis=axis), dtype=arr.dtype)

        def take_along_axis(self, arr: _SpyArray, idx: _SpyArray, axis: int = 1) -> _SpyArray:
            return _SpyArray(np.take_along_axis(arr.data, idx.data, axis=axis), dtype=arr.dtype)

        def argmax(self, arr: _SpyArray, axis: int = -1) -> _SpyArray:
            argmax_shapes.append(arr.shape)
            return _SpyArray(np.argmax(arr.data, axis=axis).astype(np.int32), dtype=self.int32)

        def isnan(self, arr: _SpyArray) -> _SpyArray:
            return _SpyArray(np.isnan(arr.data), dtype="bool")

        def any(self, arr: _SpyArray, axis: int | None = None) -> _SpyArray:
            return _SpyArray(np.asarray(np.any(arr.data, axis=axis)), dtype="bool")

        def where(self, cond: _SpyArray, x: Any, y: Any) -> _SpyArray:
            xv = x.data if isinstance(x, _SpyArray) else x
            yv = y.data if isinstance(y, _SpyArray) else y
            dt = x.dtype if isinstance(x, _SpyArray) else (y.dtype if isinstance(y, _SpyArray) else self.float32)
            return _SpyArray(np.where(cond.data, xv, yv), dtype=dt)

        def eval(self, *args: Any) -> None:
            eval_shapes.append([a.shape for a in args if hasattr(a, "shape")])

        def clear_cache(self) -> None:
            return None

    fake_mx = _SpyMx()
    monkeypatch.setattr(engine_mod, "mx", fake_mx)

    def _reset_spies() -> None:
        f32_casts.clear()
        argmax_shapes.clear()
        eval_shapes.clear()
        take_calls.clear()

    # Token IDs for boolean schema: {"ok": true|false}
    t_tok = tok.encode("true", add_special_tokens=False)[0]
    f_tok = tok.encode("false", add_special_tokens=False)[0]
    bad_tok = tok.encode("Z", add_special_tokens=False)[0]
    tok_a = tok.encode("a", add_special_tokens=False)[0]
    tok_b = tok.encode("b", add_special_tokens=False)[0]
    tok_c = tok.encode("c", add_special_tokens=False)[0]
    eos_id = tok.eos_token_id
    bool_schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    class _ScriptedModel:
        def __init__(self, *, vocab_n: int = real_vocab_sz) -> None:
            self.cfg = types.SimpleNamespace(head_dim=128, hidden_size=hidden_sz, is_moe=False)
            self.model_dir = None
            self.vocab_remap = None
            self.vocab_n = vocab_n
            self.has_full_vocab_fallback = False
            self.step_logits_fn: Any = None
            self.project_calls = 0

        def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1) -> list[dict[str, Any]]:
            return [{"step": 0, "b": batch_size}]

        def precompute_rope_trig(self, pos_mx: _SpyArray) -> tuple[_SpyArray, _SpyArray]:
            sh = (pos_mx.shape[0], 1, pos_mx.shape[1], 4)
            return _SpyArray(np.zeros(sh, dtype=np.float32), "bfloat16"), _SpyArray(np.zeros(sh, dtype=np.float32), "bfloat16")

        def forward_hidden(self, input_ids: _SpyArray, cache: list[dict[str, Any]], **_kw: Any) -> _SpyArray:
            b, s = input_ids.shape
            step_idx = int(cache[0]["step"])
            cache[0]["step"] = step_idx + 1
            h_arr = np.zeros((b, s, hidden_sz), dtype=np.float32)
            for row in range(b):
                h_arr[row, :, 0] = float(row)
                h_arr[row, :, 1] = float(step_idx)
            return _SpyArray(h_arr, dtype="bfloat16")

        def project_logits(self, h: _SpyArray, full_vocab: bool = False) -> _SpyArray:
            self.project_calls += 1
            b, s, _ = h.shape
            out = np.full((b, s, self.vocab_n), -20.0, dtype=np.float32)
            for row in range(b):
                slot_id = int(round(float(h.data[row, 0, 0])))
                step_idx = int(round(float(h.data[row, 0, 1])))
                out[row, 0] = self.step_logits_fn(slot_id, step_idx, self.vocab_n)
            return _SpyArray(out, dtype="bfloat16")

    model = _ScriptedModel(vocab_n=padded_vocab_sz)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        # 1. Empty batch stats
        empty_res = eng.generate_batch([])
        assert empty_res.items == []
        assert empty_res.stats["docs"] == 0
        assert empty_res.stats["prompt_tokens"] == 0
        assert empty_res.stats["completion_tokens"] == 0
        assert empty_res.stats["mask_fallbacks"] == 0

        # 2. Unconstrained greedy batch + padded vocab column (> real_vocab_sz) with huge/NaN logit:
        #    _project_needed_rows must slice to len(_new_to_old) BEFORE mx.argmax, and perform 0 float32 casts!
        def _logits_padded_unconstrained(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            row[real_vocab_sz + 3] = float("nan")  # Must be sliced away before argmax/NaN check!
            row[real_vocab_sz + 5] = 999.0
            if step_idx == 0:
                row[tok_a if slot_id == 0 else tok_b] = 5.0
            else:
                row[eos_id] = 6.0
            return row

        model.step_logits_fn = _logits_padded_unconstrained
        _reset_spies()
        res_uncon = eng.generate_batch(["Prompt zero", "Prompt one here"], max_tokens=4, batch_size=2, temperature=0.0)
        assert [it.token_ids for it in res_uncon.items] == [[tok_a], [tok_b]]
        assert f32_casts == [], f"Expected zero FP32 casts on greedy unconstrained wave, got {f32_casts}"
        assert all(sh[-1] == real_vocab_sz for sh in argmax_shapes)
        assert res_uncon.stats["mask_fallbacks"] == 0
        assert res_uncon.stats["prompt_tokens"] == sum(it.prompt_tokens for it in res_uncon.items)
        assert res_uncon.stats["completion_tokens"] == sum(it.completion_tokens for it in res_uncon.items)

        # 3. Grammar-constrained B=2 wave where ALL rows pass matcher.validate_tokens -> 0 FP32 casts & 0 fallbacks
        def _logits_grammar_hit(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            row[t_tok if slot_id == 0 else f_tok] = 7.0
            return row

        model.step_logits_fn = _logits_grammar_hit
        _reset_spies()
        res_ghit = eng.generate_batch(
            ["Doc zero", "Doc one with extra text"],
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=2,
            temperature=0.0,
        )
        assert [it.parsed for it in res_ghit.items] == [{"ok": True}, {"ok": False}]
        assert all(it.valid_schema for it in res_ghit.items)
        assert f32_casts == [], f"Expected zero FP32 casts when GPU argmax passes matcher, got {f32_casts}"
        assert res_ghit.stats["mask_fallbacks"] == 0

        # 4. Grammar-constrained B=2 wave with MASK MISS on row 1 only:
        #    Row 0 greedy argmax (t_tok) passes validate_tokens; Row 1 greedy argmax (bad_tok) misses ->
        #    validate_tokens MUST NOT mutate matcher state, and ONLY row 1 is cast to float32!
        def _logits_one_row_miss(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            if slot_id == 0:
                row[t_tok] = 9.0
            else:
                row[bad_tok] = 12.0  # Disallowed after '{"ok":'
                row[f_tok] = 6.0     # Highest valid token after mask fallback
            return row

        model.step_logits_fn = _logits_one_row_miss
        _reset_spies()
        res_miss = eng.generate_batch(
            ["Prompt A", "Prompt B slightly longer"],
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=2,
            temperature=0.0,
        )
        assert [it.parsed for it in res_miss.items] == [{"ok": True}, {"ok": False}]
        assert all(it.valid_schema for it in res_miss.items)
        assert res_miss.stats["mask_fallbacks"] == 1
        assert len(f32_casts) == 1 and f32_casts[0][0] == (1, real_vocab_sz)
        assert len(take_calls) == 1 and take_calls[0] == ((2, real_vocab_sz), [1])

        # Verify exact greedy parity with _select_next_token for row 1's missed step
        row1_logits = _logits_one_row_miss(1, 0, padded_vocab_sz)
        gh = eng._get_grammar_helper(bool_schema, None)
        ref_tid, _ = eng._select_next_token(
            row1_logits,
            full_hidden_1d=None,
            matcher=gh.new_matcher(),
            gram=gh,
            recent_tokens=[],
            temperature=0.0,
            repeat_penalty=True,
            collect_telemetry=False,
        )
        assert ref_tid == f_tok

        # 5. NaN in valid vocab on row 0 in B=2 grammar batch -> NaN guard (-1) triggers fallback for row 0 only
        def _logits_row0_nan(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            if slot_id == 0:
                row[tok_c] = float("nan")
                row[t_tok] = 5.0
            else:
                row[f_tok] = 8.0
            return row

        model.step_logits_fn = _logits_row0_nan
        _reset_spies()
        res_nan = eng.generate_batch(
            ["Doc NaN", "Doc OK longer"],
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=2,
            temperature=0.0,
        )
        assert res_nan.items[0].valid_schema and res_nan.items[1].valid_schema
        assert res_nan.items[1].parsed == {"ok": False}
        assert res_nan.stats["mask_fallbacks"] == 1
        assert len(f32_casts) == 1 and f32_casts[0][0] == (1, real_vocab_sz)

        # 6. Repeat-penalty override in greedy B=2 wave (cycle p=2 repeated 4x triggers penalty at step 8)
        #    Keep "Short stop" shorter than "Cycle prompt longer payload" so sorted wave places Cycle at slot 1.
        def _logits_repeat_cycle(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            if slot_id == 0:
                row[eos_id] = 10.0
                return row
            if step_idx >= 9:
                row[eos_id] = 10.0
                return row
            # Slot 1 emits [tok_a, tok_b] * 4 (8 tokens) -> at step 8, tok_a is penalized (-16.0), so tok_c (2.0) wins!
            if step_idx % 2 == 0:
                row[tok_a] = 10.0
                row[tok_c] = 2.0
            else:
                row[tok_b] = 10.0
            return row

        model.step_logits_fn = _logits_repeat_cycle
        _reset_spies()
        res_rep = eng.generate_batch(
            ["Short stop", "Cycle prompt longer payload"],
            max_tokens=12,
            batch_size=2,
            temperature=0.0,
        )
        assert res_rep.items[0].token_ids == []
        assert res_rep.items[1].token_ids == [tok_a, tok_b, tok_a, tok_b, tok_a, tok_b, tok_a, tok_b, tok_c]
        assert res_rep.stats["mask_fallbacks"] == 0
        # Only the single step where repeat penalty hit tok_a materialized a [1, V] float32 row!
        assert len(f32_casts) == 1 and f32_casts[0][0] == (1, real_vocab_sz)

        # 7. Non-greedy (temperature > 0) & telemetry (collect_telemetry=True) + B=1 mask_fallbacks aggregation
        model.step_logits_fn = _logits_one_row_miss
        _reset_spies()
        res_temp = eng.generate_batch(
            ["Temp doc A", "Temp doc B"],
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=2,
            temperature=0.5,
            seed=7,
            collect_telemetry=True,
        )
        assert all(it.valid_schema and it.telemetry is not None for it in res_temp.items)
        assert res_temp.stats["mask_fallbacks"] >= 1
        assert len(f32_casts) >= 1 and argmax_shapes == []

        # 8. Mixed wave (3 docs, batch_size=2 -> wave of 2 + B=1 _decode_single):
        #    Verify lazy argmax + mask_fallbacks sums cleanly across both _decode_wave_batched and _decode_single!
        def _logits_3docs(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            row[bad_tok] = 12.0
            row[t_tok] = 6.0
            return row

        model.step_logits_fn = _logits_3docs
        _reset_spies()
        res_3 = eng.generate_batch(
            ["Short 1", "Medium two", "Longest three payload"],
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=2,
            temperature=0.0,
        )
        assert all(it.parsed == {"ok": True} for it in res_3.items)
        assert res_3.stats["mask_fallbacks"] == 3
        assert res_3.stats["prompt_tokens"] == sum(it.prompt_tokens for it in res_3.items)
        assert res_3.stats["completion_tokens"] == sum(it.completion_tokens for it in res_3.items)

        # 9. Batch compaction (B=4 -> 2 alive rows) preserves live_rows matcher/row alignment in lazy argmax + fallback
        compact_calls: list[list[int]] = []
        monkeypatch.setattr(
            engine_mod,
            "compact_hybrid_cache",
            lambda _cache, alive_r: compact_calls.append(list(alive_r)) or list(alive_r),
        )

        class _CompactStubModel(_ScriptedModel):
            def forward_hidden(self, input_ids: _SpyArray, cache: list[dict[str, Any]], **_kw: Any) -> _SpyArray:
                b, s = input_ids.shape
                step_idx = int(cache[0]["step"])
                cache[0]["step"] = step_idx + 1
                if step_idx == 0:
                    rows = list(range(b))
                elif b == 2:
                    # After compaction of [0, 1, 2, 3] -> [1, 3], rows track original slots 1 and 3!
                    rows = [1, 3]
                else:
                    rows = list(range(b))
                h_arr = np.zeros((b, s, hidden_sz), dtype=np.float32)
                for r_i, orig_slot in enumerate(rows):
                    h_arr[r_i, :, 0] = float(orig_slot)
                    h_arr[r_i, :, 1] = float(step_idx)
                return _SpyArray(h_arr, dtype="bfloat16")

        def _logits_compact(slot_id: int, step_idx: int, v_n: int) -> np.ndarray:
            row = np.full((v_n,), -20.0, dtype=np.float32)
            if slot_id in (0, 2):
                row[eos_id] = 10.0  # Finish immediately at step 0 -> triggers compaction of [1, 3]!
            elif step_idx == 0:
                row[tok_a if slot_id == 1 else tok_b] = 9.0
            elif step_idx == 1:
                row[tok_c if slot_id == 1 else bad_tok] = 9.0
            else:
                row[eos_id] = 9.0
            return row

        c_model = _CompactStubModel(vocab_n=real_vocab_sz)
        c_model.step_logits_fn = _logits_compact
        c_eng = FastQwen3Engine(model=c_model, tokenizer=tok, warmup=False, prefix_cache_mb=0)
        try:
            _reset_spies()
            res_cmp = c_eng.generate_batch(
                ["A0", "B1aa", "C2bbbb", "D3cccccc"],
                max_tokens=4,
                batch_size=4,
                temperature=0.0,
                compact_active=True,
            )
            assert compact_calls == [[1, 3]]
            assert [it.token_ids for it in res_cmp.items] == [[], [tok_a, tok_c], [], [tok_b, bad_tok]]
            assert f32_casts == []
            assert res_cmp.stats["mask_fallbacks"] == 0
        finally:
            c_eng.close()

        # 10. Pruned vocab_remap + full_vocab fallback triggers cleanly when lazy argmax misses grammar
        from fast_qwen3 import QwenVocabRemapper

        kept_ids = np.array([i for i in range(real_vocab_sz) if i not in (t_tok, f_tok)], dtype=np.int32)
        remap = QwenVocabRemapper(kept_ids, full_vocab_size=real_vocab_sz)
        pruned_bad_idx = int(remap.old_to_new[bad_tok])

        class _RemapStubModel(_ScriptedModel):
            def __init__(self) -> None:
                super().__init__(vocab_n=len(kept_ids))
                self.vocab_remap = remap
                self.has_full_vocab_fallback = True
                self.full_vocab_calls = 0

            def project_logits(self, h: _SpyArray, full_vocab: bool = False) -> _SpyArray:
                if full_vocab:
                    self.full_vocab_calls += 1
                    b, s, _ = h.shape
                    out = np.full((b, s, real_vocab_sz), -20.0, dtype=np.float32)
                    out[:, :, f_tok] = 15.0
                    return _SpyArray(out, dtype="bfloat16")
                b, s, _ = h.shape
                out = np.full((b, s, len(kept_ids)), -20.0, dtype=np.float32)
                out[:, :, pruned_bad_idx] = 10.0
                return _SpyArray(out, dtype="bfloat16")

        r_model = _RemapStubModel()
        r_eng = FastQwen3Engine(model=r_model, tokenizer=tok, warmup=False, prefix_cache_mb=0)
        try:
            _reset_spies()
            res_rm = r_eng.generate_batch(
                ["Remap doc 1", "Remap doc 2 longer"],
                json_schema=bool_schema,
                max_tokens=32,
                batch_size=2,
                temperature=0.0,
            )
            assert [it.parsed for it in res_rm.items] == [{"ok": False}, {"ok": False}]
            assert r_model.full_vocab_calls == 2
            assert res_rm.stats["mask_fallbacks"] == 2
        finally:
            r_eng.close()
    finally:
        eng.close()


def test_q1_prefix_2hit_admission_async_eval_and_early_loop_abort_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Q1: PrefixTree 2-hit admission (`auto`), `mx.async_eval` on pure-FF steps, and early loop abort."""
    import types
    import fast_qwen3.engine as engine_mod
    from fast_shared.prefix_tree import PrefixTree

    _stub_healthy_host_memory(monkeypatch)

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=53, include_mtp=False)
    model = FastQwen3Model(cfg, w)

    # 1. `prefix_cache_mb="auto"` sets admission_min_hits=2: cold 1st sightings do not store snapshots or trip breaker;
    #    2nd sighting admits and stores; 3rd sighting hits & reuses >=256 tokens.
    eng_auto = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb="auto",
        max_prefix_cache_entries=0,
    )
    try:
        assert eng_auto.prefix_tree is not None
        assert eng_auto.prefix_tree.admission_min_hits == 2
        # Use chunk_tokens=16 to exercise 18 cold unique prefixes cleanly on CPU without tripping circuit breaker
        eng_auto.prefix_tree = PrefixTree(chunk_tokens=16, byte_budget=8 << 20, admission_min_hits=2)
        for i in range(18):
            cold_prompt = f"#{i:02d}_unique_{i * 7919}_cold_payload_with_extra_words_to_cross_sixteen_tokens."
            _ = eng_auto.generate(cold_prompt, max_tokens=2, temperature=0.0, speculative=False)
        assert eng_auto.prefix_tree.node_count == 0
        assert eng_auto.prefix_tree.snapshot_count == 0
        assert eng_auto.prefix_tree.bytes_held == 0
        assert eng_auto.prefix_tree.circuit_breaker_open is False

        shared = "Repeated statutory block for two-hit admission check. " * 2
        r1 = eng_auto.generate(shared + "Q1", max_tokens=4, temperature=0.0, speculative=False)
        assert eng_auto.prefix_tree.node_count == 0
        r2 = eng_auto.generate(shared + "Q2", max_tokens=4, temperature=0.0, speculative=False)
        assert eng_auto.prefix_tree.node_count >= 1 and eng_auto.prefix_tree.snapshot_count >= 1
        r3 = eng_auto.generate(shared + "Q3", max_tokens=4, temperature=0.0, speculative=False)
        assert eng_auto.prefix_tree.hits >= 1 and eng_auto.prefix_tree.reused_tokens >= 16
        assert r1.completion_tokens >= 1 and r2.completion_tokens >= 1 and r3.completion_tokens >= 1
    finally:
        eng_auto.close()

    # 2. Pure-FF `_project_needed_rows(..., need_rows=[])` calls `mx.async_eval` instead of synchronous `mx.eval`
    async_calls: list[int] = []
    real_async_eval = mx.async_eval

    def _spy_async_eval(*args: Any, **kwargs: Any) -> Any:
        async_calls.append(len(args))
        return real_async_eval(*args, **kwargs)

    monkeypatch.setattr(engine_mod.mx, "async_eval", _spy_async_eval)
    eng_ff = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        h_2d = mx.zeros((2, cfg.hidden_size), dtype=mx.bfloat16)
        sl, gm, lm = eng_ff._project_needed_rows(h_2d, [], 2, eager_fp32=False)
        assert sl is None and gm == {} and lm == {}
        assert len(async_calls) == 1
    finally:
        eng_ff.close()

    # 3. Early catastrophic loop abort in `_decode_single` & `_decode_wave_batched` (and table-markup exemption)
    loop_tok = tok.encode("x", add_special_tokens=False)[0]
    eos_id = tok.eos_token_id
    vocab_sz = tok.vocab_size

    class _LoopStubModel:
        def __init__(self) -> None:
            self.cfg = types.SimpleNamespace(head_dim=64, hidden_size=16, is_moe=False)
            self.model_dir = None
            self.vocab_remap = None
            self.vocab_n = vocab_sz
            self.has_full_vocab_fallback = False
            self.emit_fn: Any = None

        def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1) -> list[dict[str, Any]]:
            return [{"step": 0, "b": batch_size}]

        def precompute_rope_trig(self, pos_mx: mx.array) -> tuple[mx.array, mx.array]:
            sh = (int(pos_mx.shape[0]), 1, int(pos_mx.shape[1]), 4)
            return mx.zeros(sh, dtype=mx.bfloat16), mx.zeros(sh, dtype=mx.bfloat16)

        def forward_hidden(self, input_ids: mx.array, cache: list[dict[str, Any]], **_kw: Any) -> mx.array:
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            step_i = int(cache[0]["step"])
            cache[0]["step"] = step_i + 1
            arr = np.zeros((b, s, 16), dtype=np.float32)
            for r in range(b):
                arr[r, :, 0] = float(r)
                arr[r, :, 1] = float(step_i)
            return mx.array(arr, dtype=mx.bfloat16)

        def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
            b, s, _ = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
            out = np.full((b, s, vocab_sz), -20.0, dtype=np.float32)
            for r in range(b):
                slot_i = int(round(float(h[r, 0, 0].item())))
                step_i = int(round(float(h[r, 0, 1].item())))
                tok_pick = self.emit_fn(slot_i, step_i)
                out[r, 0, tok_pick] = 15.0
            return mx.array(out, dtype=mx.bfloat16)

    loop_m = _LoopStubModel()
    eng_loop = FastQwen3Engine(model=loop_m, tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        # 3a. Single-item p=1 loop aborts early at 24 tokens (not 64) with finish_reason="length"
        loop_m.emit_fn = lambda _slot, _step: loop_tok
        res_single = eng_loop.generate("Loop single", max_tokens=64, temperature=0.0, speculative=False)
        assert len(res_single.token_ids) == 24
        assert res_single.finish_reason == "length"

        # 3b. Valid HTML table markup (`<td>`) repeated < 40 times is NOT false-flagged at 24 tokens
        #     (requires forcing table token despite loop-breaker by stopping cleanly at 30 via EOS)
        td_ids = tok.encode("<td>", add_special_tokens=False)
        if len(td_ids) == 1:
            td_only = td_ids[0]
            loop_m.emit_fn = lambda _slot, step: td_only if step < 30 else eos_id
            res_tbl = eng_loop.generate("Table test", max_tokens=64, temperature=0.0, speculative=False)
            assert res_tbl.finish_reason == "stop" or len(res_tbl.token_ids) >= 30
        else:
            # ByteLevel tiny tokenizer encodes "<td>" as 4 byte tokens -> period 4; 6x4=24 < table_min_repeats*4
            loop_m.emit_fn = lambda _slot, step: td_ids[step % len(td_ids)] if step < 28 else eos_id
            res_tbl = eng_loop.generate("Table test", max_tokens=64, temperature=0.0, speculative=False)
            assert res_tbl.finish_reason == "stop"
            assert len(res_tbl.token_ids) == 28

        # 3c. Batched wave: slot 0 stops via EOS at 2 tokens, slot 1 loops and aborts early at 24 (< max_tokens=64)
        loop_m.emit_fn = lambda slot, step: (
            (loop_tok if step == 0 else eos_id) if slot == 0 else loop_tok
        )
        res_wave = eng_loop.generate_batch(
            ["Short A", "Looping B longer prompt"],
            max_tokens=64,
            batch_size=2,
            temperature=0.0,
        )
        assert res_wave.items[0].finish_reason == "stop" and len(res_wave.items[0].token_ids) == 1
        assert res_wave.items[1].finish_reason == "length" and len(res_wave.items[1].token_ids) == 24
    finally:
        eng_loop.close()


def test_q2_grammar_speculative_verify_pld_and_mtp_exact_parity_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Q2: grammar-checked speculative verify (`PromptLookupDrafter` + `Qwen3MtpDrafter`) matches greedy 1-step."""
    import fast_qwen3.engine as engine_mod
    from fast_qwen3.model import GrowingKVCache
    from fast_qwen3.mtp_drafter import should_use_speculative_qwen

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=67, include_mtp=True)
    model = FastQwen3Model(cfg, w)
    drafter = Qwen3MtpDrafter(cfg, w, norm_add_one=False)

    # 1. Verify should_use_speculative_qwen gating: auto ON for >=9B dense native MTP, auto OFF for 4B, ON with speculative=True
    assert should_use_speculative_qwen(
        1, 0.0, speculative=None, has_drafter_or_lookup=True, has_native_mtp=True, hidden_size=4096, is_moe=False
    ) is True
    assert should_use_speculative_qwen(
        1, 0.0, speculative=None, has_drafter_or_lookup=True, has_native_mtp=False, hidden_size=2560, is_moe=False
    ) is False
    assert should_use_speculative_qwen(
        1, 0.0, speculative=True, has_drafter_or_lookup=True, has_native_mtp=False, hidden_size=2560, is_moe=False
    ) is True

    # Multi-field JSON schema with deterministic FF bridges (`{"tag":"`, `","count":`, `,"ok":`, `}`)
    schema = {
        "type": "object",
        "properties": {
            "tag": {"type": "string", "enum": ["alpha_record", "beta_record"]},
            "count": {"type": "integer", "enum": [1234, 5678]},
            "ok": {"type": "boolean"},
        },
        "required": ["tag", "count", "ok"],
        "additionalProperties": False,
    }

    # 2. PromptLookupDrafter (mtp_drafter=None, 4B-OptiQ path) with prompt containing exact enum strings
    #    so step-0 and mid-generation drafts propose both accepted drafts, mid-draft mismatches, and trailing FF!
    eng_pld = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        prompt_pld = (
            'Candidate record alpha_record beta_record 1234 5678 true false. '
            'Extract JSON matching schema for alpha_record 1234.'
        )
        r_pld_off = eng_pld.generate(prompt_pld, json_schema=schema, max_tokens=64, temperature=0.0, speculative=False)
        r_pld_on = eng_pld.generate(prompt_pld, json_schema=schema, max_tokens=64, temperature=0.0, speculative=True)
        assert r_pld_off.valid_schema is True and r_pld_on.valid_schema is True
        assert r_pld_on.token_ids == r_pld_off.token_ids
        assert r_pld_on.parsed == r_pld_off.parsed
        assert r_pld_on.finish_reason == r_pld_off.finish_reason

        # Also check unconstrained PromptLookupDrafter parity on repetitive prompt
        r_unc_off = eng_pld.generate(prompt_pld, max_tokens=16, temperature=0.0, speculative=False)
        r_unc_on = eng_pld.generate(prompt_pld, max_tokens=16, temperature=0.0, speculative=True)
        assert r_unc_on.token_ids == r_unc_off.token_ids
    finally:
        eng_pld.close()

    # 3. Native MTP drafter + grammar-checked speculative verify parity
    eng_mtp = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False, prefix_cache_mb=0)
    try:
        r_mtp_off = eng_mtp.generate(
            "Emit structured record alpha_record.",
            json_schema=schema,
            max_tokens=64,
            temperature=0.0,
            speculative=False,
        )
        r_mtp_on = eng_mtp.generate(
            "Emit structured record alpha_record.",
            json_schema=schema,
            max_tokens=64,
            temperature=0.0,
            speculative=True,
        )
        assert r_mtp_off.valid_schema is True and r_mtp_on.valid_schema is True
        assert r_mtp_on.token_ids == r_mtp_off.token_ids
        assert r_mtp_on.parsed == r_mtp_off.parsed
    finally:
        eng_mtp.close()

    # 4. Scripted deterministic test specifically exercising:
    #    (a) accepted draft + mid-draft mismatch + bonus token, and
    #    (b) trailing `compute_ff_tokens()` emitted right after speculative verify!
    import types

    open_schema = {
        "type": "object",
        "properties": {
            "tag": {"type": "string", "minLength": 4, "maxLength": 12},
            "ok": {"type": "boolean"},
        },
        "required": ["tag", "ok"],
        "additionalProperties": False,
    }

    class _ScriptedSpecModel:
        def __init__(self) -> None:
            self.cfg = types.SimpleNamespace(
                head_dim=64,
                hidden_size=16,
                is_moe=False,
                linear_conv_kernel_dim=4,
            )
            self.model_dir = None
            self.vocab_remap = None
            self.vocab_n = tok.vocab_size
            self.has_full_vocab_fallback = False

        def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1) -> list[GrowingKVCache]:
            return [GrowingKVCache(step=kv_step, kv_i8=kv_i8)]

        def forward_hidden(self, input_ids: mx.array, cache: list[GrowingKVCache], **_kw: Any) -> mx.array:
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            k_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
            v_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
            cache[0].update_and_fetch(k_dummy, v_dummy)
            h_arr = np.zeros((b, s, 16), dtype=np.float32)
            h_arr[:, :, 0] = np.asarray(input_ids).astype(np.float32)
            return mx.array(h_arr, dtype=mx.bfloat16)

        def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
            b, s, _ = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
            out = np.full((b, s, tok.vocab_size), -20.0, dtype=np.float32)
            q_tok = tok.encode('"', add_special_tokens=False)[0]
            a_tok = tok.encode("a", add_special_tokens=False)[0]
            l_tok = tok.encode("l", add_special_tokens=False)[0]
            p_tok = tok.encode("p", add_special_tokens=False)[0]
            h_tok = tok.encode("h", add_special_tokens=False)[0]
            z_tok = tok.encode("z", add_special_tokens=False)[0]
            t_tok = tok.encode("t", add_special_tokens=False)[0]
            col_tok = tok.encode(":", add_special_tokens=False)[0]
            # Prompt has `"alph` -> drafts [l, p, h] after `"a`; target accepts `l, p`, mismatches `h -> z`,
            # then after `z` emits `"` which triggers trailing `compute_ff_tokens()` = `,"ok":`!
            next_map = {
                q_tok: a_tok,
                a_tok: l_tok,
                l_tok: p_tok,
                p_tok: z_tok,
                z_tok: q_tok,
                col_tok: t_tok,
            }
            for r in range(b):
                for pos in range(s):
                    cur_tid = int(round(float(h[r, pos, 0].item())))
                    nxt = next_map.get(cur_tid, t_tok)
                    out[r, pos, nxt] = 15.0
            return mx.array(out, dtype=mx.bfloat16)

    scr_m = _ScriptedSpecModel()
    verify_trace: list[tuple[list[int], list[int], int]] = []
    real_verify = engine_mod.verify_draft_sequence_b1

    def _spy_verify(*args: Any, **kwargs: Any) -> Any:
        drafts_arg = list(args[3])
        emitted, acc_h, n_matched = real_verify(*args, **kwargs)
        verify_trace.append((drafts_arg, list(emitted), int(n_matched)))
        return emitted, acc_h, n_matched

    monkeypatch.setattr(engine_mod, "verify_draft_sequence_b1", _spy_verify)
    eng_scr = FastQwen3Engine(model=scr_m, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        scr_prompt = 'seed "alph and more'
        res_scr_off = eng_scr.generate(scr_prompt, json_schema=open_schema, max_tokens=64, temperature=0.0, speculative=False)
        res_scr_on = eng_scr.generate(scr_prompt, json_schema=open_schema, max_tokens=64, temperature=0.0, speculative=True)
        assert res_scr_off.valid_schema is True and res_scr_on.valid_schema is True
        assert res_scr_on.token_ids == res_scr_off.token_ids
        assert res_scr_on.parsed == {"tag": "alpz", "ok": True}
        assert len(verify_trace) >= 1
        # Verify partial draft acceptance + mid-draft mismatch (drafted [l, p, h, ...] within L_q<=8, matched [l, p], emitted [l, p, z])
        assert any(n_m == 2 and 3 <= len(d) <= 7 and len(e) == 3 for d, e, n_m in verify_trace)
    finally:
        eng_scr.close()


def test_project_candidate_logits_fp32_eliminates_bf16_ulp_binning_cpu() -> None:
    """Verify 8-row FP32 candidate logit projection across tied 4-bit, untied 4-bit, and dense heads."""
    # 1. Tied 4-bit QuantizedEmbedding
    cfg_tied = Qwen3Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        tie_word_embeddings=True,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["full_attention"],
    )
    w_tied = _make_synthetic_qwen3_weights(cfg_tied, include_mtp=False)
    m_tied = FastQwen3Model(cfg_tied, w_tied, quantize_bf16_bits=4)
    cands = mx.array([2, 11, 27, 45], dtype=mx.int32)
    mx.random.seed(99)
    h_in = mx.random.normal((2, 1, 128)).astype(mx.bfloat16) * 4.0
    sub_fp32 = m_tied.project_candidate_logits_fp32(h_in, cands)
    assert sub_fp32.dtype == mx.float32
    full_ref = mx.take(m_tied.project_logits(h_in), cands, axis=-1).astype(mx.float32)
    mx.eval(sub_fp32, full_ref)
    # Within 1 BF16 ULP of full quantized head, exact vs FP32 dequantized dot product.
    w_deq = mx.dequantize(
        mx.take(m_tied.embed_tokens.weight, cands, axis=0),
        mx.take(m_tied.embed_tokens.scales, cands, axis=0),
        mx.take(m_tied.embed_tokens.biases, cands, axis=0),
        group_size=m_tied.embed_tokens.group_size,
        bits=m_tied.embed_tokens.bits,
        mode=m_tied.embed_tokens.mode,
        dtype=mx.float32,
    )
    exact_ref = mx.matmul(h_in.astype(mx.float32), w_deq.T)
    mx.eval(exact_ref)
    assert float(mx.max(mx.abs(sub_fp32 - exact_ref)).item()) < 1e-5

    # 2. Untied dense head with |logit| ~ 20: full-vocab BF16 shows ~0.125 ULP error; fp32 candidate head removes it.
    cfg_dense = Qwen3Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        tie_word_embeddings=False,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["full_attention"],
    )
    w_dense = _make_synthetic_qwen3_weights(cfg_dense, include_mtp=False)
    m_dense = FastQwen3Model(cfg_dense, w_dense, quantize_bf16_bits=None)
    h_np = np.zeros((1, 1, 128), dtype=np.float32)
    h_np[0, 0, 0] = 1.0
    h_np[0, 0, 1] = 1.0
    h_big = mx.array(h_np, dtype=mx.bfloat16)
    # Build lm_head weights producing ~20.04 and ~19.96 (both inside the 20.0 BF16 bin [19.9375, 20.0625]).
    w_np = np.zeros((64, 128), dtype=np.float32)
    w_np[:, 0] = 20.0
    w_np[2, 1] = 0.04
    w_np[11, 1] = -0.04
    m_dense.lm_head.weight = mx.array(w_np, dtype=mx.bfloat16)
    out_cand = m_dense.project_candidate_logits_fp32(h_big, cands)
    out_bf16 = mx.take(m_dense.project_logits(h_big), cands, axis=-1).astype(mx.float32)
    mx.eval(out_cand, out_bf16)
    diff_cand = abs(float(out_cand[0, 0, 0].item()) - float(out_cand[0, 0, 1].item()))
    diff_bf16 = abs(float(out_bf16[0, 0, 0].item()) - float(out_bf16[0, 0, 1].item()))
    assert diff_cand == pytest.approx(0.08, abs=1e-2)
    assert diff_bf16 == 0.0


def test_cold_lm_head_zero_vram_parity_dense_and_quantized_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`FastQwen3Model.from_pretrained` uses zero-VRAM `ColdLMHead` when pruning untied heads (`fs-ag7o`)."""
    from fast_qwen3 import QwenVocabRemapper
    from fast_shared.cold_head import ColdLMHead

    for mode_name, quantize_head in (("dense_bf16", False), ("quant_4bit", True)):
        mdir = tmp_path / f"cold_{mode_name}"
        mdir.mkdir()
        cfg = Qwen3Config(
            vocab_size=320,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            tie_word_embeddings=False,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            layer_types=["full_attention"],
        )
        raw_cfg: dict[str, Any] = {
            "model_type": "qwen3_5",
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "tie_word_embeddings": False,
            "linear_num_value_heads": cfg.linear_num_value_heads,
            "linear_num_key_heads": cfg.linear_num_key_heads,
            "linear_key_head_dim": cfg.linear_key_head_dim,
            "linear_value_head_dim": cfg.linear_value_head_dim,
            "layer_types": list(cfg.layer_types),
        }
        if quantize_head:
            raw_cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        (mdir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

        weights = _make_synthetic_qwen3_weights(cfg, include_mtp=False)
        lm_w = weights.pop("lm_head.weight")
        head_tensors: dict[str, mx.array] = {}
        if quantize_head:
            wq, sc, bi = mx.quantize(lm_w.astype(mx.bfloat16), group_size=64, bits=4)
            head_tensors["lm_head.weight"] = wq
            head_tensors["lm_head.scales"] = sc.astype(mx.bfloat16)
            head_tensors["lm_head.biases"] = bi.astype(mx.bfloat16)
        else:
            head_tensors["lm_head.weight"] = lm_w.astype(mx.bfloat16)

        shard1 = mdir / "model-00001-of-00002.safetensors"
        shard2 = mdir / "model-00002-of-00002.safetensors"
        mx.save_safetensors(str(shard1), weights)
        mx.save_safetensors(str(shard2), head_tensors)

        remap = QwenVocabRemapper(
            np.array([0, 3, 7, 15, 64, 128, 255, 319], dtype=np.int32),
            full_vocab_size=cfg.vocab_size,
        )

        # Baseline wired head (`use_cold_lm_head=False`)
        m_wired, _ = FastQwen3Model.from_pretrained(
            mdir, vocab_remap=remap, enable_fusion=False, use_cold_lm_head=False
        )
        assert not isinstance(m_wired._cold_lm_head, ColdLMHead)

        # Zero-VRAM cold head (`use_cold_lm_head=True`): must skip `mx.load` on lm_head-only shard2
        loaded_paths: list[str] = []
        orig_load = mx.load

        def _spy_load(path: Any, *args: Any, **kwargs: Any) -> Any:
            loaded_paths.append(Path(str(path)).name)
            return orig_load(path, *args, **kwargs)

        monkeypatch.setattr(mx, "load", _spy_load)
        try:
            m_cold, _ = FastQwen3Model.from_pretrained(
                mdir, vocab_remap=remap, enable_fusion=False, use_cold_lm_head=True
            )
        finally:
            monkeypatch.setattr(mx, "load", orig_load)

        assert loaded_paths == ["model-00001-of-00002.safetensors"], loaded_paths
        assert isinstance(m_cold._cold_lm_head, ColdLMHead)
        assert m_cold._cold_lm_head.wired_bytes == 0
        assert m_cold.has_full_vocab_fallback is True
        assert m_cold.vocab_n == remap.vocab_size

        h1 = mx.random.normal((1, 1, cfg.hidden_size)).astype(mx.bfloat16)
        h_batch = mx.random.normal((2, 3, cfg.hidden_size)).astype(mx.bfloat16)
        cand_ids = mx.array([319, 5, 17, 5, 290, 0], dtype=mx.int32)

        for label, cold_out, wired_out in (
            ("pruned", m_cold.project_logits(h1, full_vocab=False), m_wired.project_logits(h1, full_vocab=False)),
            ("full_1tok", m_cold.project_logits(h1, full_vocab=True), m_wired.project_logits(h1, full_vocab=True)),
            ("full_batch", m_cold.project_logits(h_batch, full_vocab=True), m_wired.project_logits(h_batch, full_vocab=True)),
            (
                "cand_fp32",
                m_cold.project_candidate_logits_fp32(h1, cand_ids, full_vocab=True),
                m_wired.project_candidate_logits_fp32(h1, cand_ids, full_vocab=True),
            ),
        ):
            mx.eval(cold_out, wired_out)
            assert cold_out.shape == wired_out.shape, (mode_name, label)
            diff = float(mx.max(mx.abs(cold_out.astype(mx.float32) - wired_out.astype(mx.float32))).item())
            assert diff <= 1e-4, f"{mode_name}/{label} diff={diff}"

        m_cold.close()
        assert m_cold._cold_lm_head is None
        m_wired.close()


def test_loop_breaker_decode_fn_spares_structural_motifs_and_catches_loops_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `decode_fn` propagation in `FastQwen3Engine` and `multimodal_batch` spares benign motifs while breaking real loops."""
    from collections import OrderedDict
    from types import SimpleNamespace
    from fast_qwen3.multimodal_batch import (
        _make_loop_decode_fn,
        batched_multimodal_generate,
        select_next_token_1d,
    )

    vocab_n = 64
    eos_id = 0
    alt_tok = 60
    tok_map: dict[int, str] = {
        0: "",
        # LaTeX: \frac{1}{k}
        10: "\\frac",
        11: "{",
        12: "1",
        13: "}{",
        14: "2}",
        15: "3}",
        16: "4}",
        17: "5}",
        18: "6}",
        # Markdown table: | a | b |
        20: "|",
        21: " a ",
        22: " b ",
        23: "1\n",
        24: "2\n",
        25: "3\n",
        26: "4\n",
        27: "5\n",
        # HTML table: <td>x</td><td>
        28: "<td>",
        29: "col",
        30: "</td>",
        # JSON: "key": "val"
        31: '"key"',
        32: '": ',
        33: '"val',
        34: '"',
        # Python branches: if x == return
        35: "if ",
        36: "x",
        37: " == ",
        38: "return",
        # Plain prose loop tokens
        40: "the ",
        41: "quick ",
        42: "brown ",
        43: "fox",
        44: " one ",
        45: " two ",
        46: " three ",
        47: " four ",
        48: " five ",
        # Extra tokens for p=6 cycle
        50: "alpha ",
        51: "beta ",
        52: "gamma ",
        53: "delta ",
        54: "epsilon ",
        55: "zeta ",
        alt_tok: " fallback",
    }

    class _MapTokenizer:
        vocab_size = vocab_n
        eos_token_id = eos_id
        stop_token_ids = frozenset({eos_id})

        def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            assert isinstance(token_ids, list)
            return "".join(tok_map.get(int(t), "") for t in token_ids)

    tok = _MapTokenizer()
    dec_fn = _make_loop_decode_fn(tok)
    assert dec_fn is not None
    assert dec_fn((10, 11, 12, 13)) == "\\frac{1}{"

    # Non-consecutive benign structural sequences (5 prior hits >= min_prior_hits=4)
    benign_cases: list[tuple[str, list[int], int]] = [
        (
            "latex_frac",
            [10, 11, 12, 13, 14, 10, 11, 12, 13, 15, 10, 11, 12, 13, 16, 10, 11, 12, 13, 17, 10, 11, 12],
            13,
        ),
        (
            "markdown_table",
            [20, 21, 20, 22, 23, 20, 21, 20, 22, 24, 20, 21, 20, 22, 25, 20, 21, 20, 22, 26, 20, 21, 20],
            22,
        ),
        (
            "html_table",
            [28, 29, 30, 28, 23, 28, 29, 30, 28, 24, 28, 29, 30, 28, 25, 28, 29, 30, 28, 26, 28, 29, 30],
            28,
        ),
        (
            "json_pairs",
            [31, 32, 33, 34, 23, 31, 32, 33, 34, 24, 31, 32, 33, 34, 25, 31, 32, 33, 34, 26, 31, 32, 33],
            34,
        ),
        (
            "python_if",
            [35, 36, 37, 38, 23, 35, 36, 37, 38, 24, 35, 36, 37, 38, 25, 35, 36, 37, 38, 26, 35, 36, 37],
            38,
        ),
    ]

    # Genuine loops: non-consecutive prose 4-gram + exact consecutive periodic p=1, p=2, p=6 (and consecutive LaTeX p=4)
    loop_cases: list[tuple[str, list[int], int]] = [
        (
            "prose_4gram",
            [40, 41, 42, 43, 44, 40, 41, 42, 43, 45, 40, 41, 42, 43, 46, 40, 41, 42, 43, 47, 40, 41, 42],
            43,
        ),
        ("periodic_p1", [40] * 6, 40),
        ("periodic_p2", [40, 41] * 4, 40),
        ("periodic_p6", [50, 51, 52, 53, 54, 55] * 3, 50),
        ("periodic_p4_even_structural", [10, 11, 12, 13] * 3, 10),
    ]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. FastQwen3Engine._select_next_token_with_meta + _select_tokens_from_hidden (greedy & GPU top-K)
        cur_logits = [np.zeros((1, vocab_n), dtype=np.float32)]

        class _ProjModel:
            vocab_remap = None
            has_full_vocab_fallback = False
            cfg = SimpleNamespace(vocab_size=vocab_n, hidden_size=4, is_moe=False)

            def __init__(self) -> None:
                self.vocab_n = vocab_n

            def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
                _ = full_vocab
                return mx.array(cur_logits[0][:, None, :], dtype=mx.float32)

        eng = FastQwen3Engine.__new__(FastQwen3Engine)
        eng.tokenizer = tok  # type: ignore[assignment]
        eng.model = _ProjModel()  # type: ignore[assignment]
        eng._new_to_old = np.arange(vocab_n, dtype=np.int32)
        eng._new_to_old_mx = None

        h_dummy = mx.zeros((1, 4), dtype=mx.float32)
        for name, hist, pref_tok in benign_cases:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[pref_tok] = 20.0
            lg[alt_tok] = 17.0  # margin +3.0 < 8.0 penalty -> only wins if 0 penalty
            cur_logits[0] = lg[None, :]

            t_meta, _, _ = eng._select_next_token_with_meta(
                lg,
                full_hidden_1d=None,
                matcher=None,
                gram=None,
                recent_tokens=hist,
                temperature=0.0,
                repeat_penalty=True,
                collect_telemetry=False,
            )
            assert t_meta == pref_tok, f"meta penalized benign {name}"

            t_hid_g, _, _ = eng._select_tokens_from_hidden(
                h_dummy,
                [0],
                1,
                matchers=[None],
                grammars=[None],
                recent_tokens_by_row=[hist],
                rngs=[np.random.default_rng(0)],
                temperature=0.0,
                top_p=1.0,
                repeat_penalty=True,
                collect_telemetry=False,
            )
            assert t_hid_g[0] == pref_tok, f"hidden greedy penalized benign {name}"

            t_hid_s, _, _ = eng._select_tokens_from_hidden(
                h_dummy,
                [0],
                1,
                matchers=[None],
                grammars=[None],
                recent_tokens_by_row=[hist],
                rngs=[np.random.default_rng(0)],
                temperature=0.05,
                top_p=0.95,
                repeat_penalty=True,
                collect_telemetry=False,
            )
            assert t_hid_s[0] == pref_tok, f"hidden top-k penalized benign {name}"

            t_mm, _ = select_next_token_1d(
                lg,
                lm=eng.model,
                new_to_old=eng._new_to_old,
                old_to_new=None,
                stop_token_ids=tok.stop_token_ids,
                vocab_size=vocab_n,
                full_hidden_1d=None,
                matcher=None,
                gram=None,
                table_gram=None,
                recent_tokens=hist,
                temperature=0.0,
                repeat_penalty=True,
                decode_fn=dec_fn,
            )
            assert t_mm == pref_tok, f"select_next_token_1d penalized benign {name}"

        for name, hist, bad_tok in loop_cases:
            lg = np.full((vocab_n,), -20.0, dtype=np.float32)
            lg[bad_tok] = 20.0
            lg[alt_tok] = 17.0
            cur_logits[0] = lg[None, :]

            t_meta, _, _ = eng._select_next_token_with_meta(
                lg,
                full_hidden_1d=None,
                matcher=None,
                gram=None,
                recent_tokens=hist,
                temperature=0.0,
                repeat_penalty=True,
                collect_telemetry=False,
            )
            assert t_meta == alt_tok, f"meta missed loop {name}"

            t_hid_g, _, _ = eng._select_tokens_from_hidden(
                h_dummy,
                [0],
                1,
                matchers=[None],
                grammars=[None],
                recent_tokens_by_row=[hist],
                rngs=[np.random.default_rng(0)],
                temperature=0.0,
                top_p=1.0,
                repeat_penalty=True,
                collect_telemetry=False,
            )
            assert t_hid_g[0] == alt_tok, f"hidden greedy missed loop {name}"

            t_hid_s, _, _ = eng._select_tokens_from_hidden(
                h_dummy,
                [0],
                1,
                matchers=[None],
                grammars=[None],
                recent_tokens_by_row=[hist],
                rngs=[np.random.default_rng(0)],
                temperature=0.05,
                top_p=0.95,
                repeat_penalty=True,
                collect_telemetry=False,
            )
            assert t_hid_s[0] == alt_tok, f"hidden top-k missed loop {name}"

            t_mm, _ = select_next_token_1d(
                lg,
                lm=eng.model,
                new_to_old=eng._new_to_old,
                old_to_new=None,
                stop_token_ids=tok.stop_token_ids,
                vocab_size=vocab_n,
                full_hidden_1d=None,
                matcher=None,
                gram=None,
                table_gram=None,
                recent_tokens=hist,
                temperature=0.0,
                repeat_penalty=True,
                decode_fn=dec_fn,
            )
            assert t_mm == alt_tok, f"select_next_token_1d missed loop {name}"

        # 2. End-to-end batched_multimodal_generate(repeat_penalty=True, detect_loops=False)
        # verifies loop_decode_fn is constructed even when detect_loops=False.
        latex_seq = [10, 11, 12, 13, 14, 10, 11, 12, 13, 15, 10, 11, 12, 13, 16, 10, 11, 12, 13, 17, 10, 11, 12, 13, 18, eos_id]
        prose_seq = [40, 41, 42, 43, 44, 40, 41, 42, 43, 45, 40, 41, 42, 43, 46, 40, 41, 42, 43, 47, 40, 41, 42, 43, 48, eos_id]

        class _MiniMMLM:
            vocab_remap = None
            has_full_vocab_fallback = False
            cfg = SimpleNamespace(
                vocab_size=vocab_n,
                hidden_size=4,
                rot_dims=4,
                rope_theta=10000.0,
                mrope_section=(1, 1, 0),
                num_hidden_layers=1,
                layer_types=["full_attention"],
            )

            def __init__(self) -> None:
                self._seqs = [latex_seq, prose_seq]
                self._step = [0, 0]

            def make_cache(self, *, kv_step: int = 256, kv_i8: Any = False, batch_size: int = 1, **_kw: Any) -> list[Any]:
                return [SimpleNamespace(offset=0, batch_size=batch_size, kv_i8=kv_i8)]

            def embed_tokens(self, ids: mx.array) -> mx.array:
                b, s = int(ids.shape[0]), int(ids.shape[1])
                return mx.zeros((b, s, 4), dtype=mx.bfloat16)

            def precompute_rope_trig(self, pos_mx: mx.array) -> tuple[mx.array, mx.array]:
                sh = (int(pos_mx.shape[0]), 1, int(pos_mx.shape[1]), 4)
                return mx.ones(sh, dtype=mx.bfloat16), mx.zeros(sh, dtype=mx.bfloat16)

            def forward_hidden(self, input_ids: mx.array | None, cache: Any, inputs_embeds: mx.array | None = None, **_kw: Any) -> mx.array:
                ref = inputs_embeds if inputs_embeds is not None else input_ids
                assert ref is not None
                b, s = int(ref.shape[0]), int(ref.shape[1])
                if s > 1:
                    self._step = [0, 0]
                out = np.zeros((b, s, 4), dtype=np.float32)
                for row_i in range(b):
                    out[row_i, -1, 0] = float(row_i)
                return mx.array(out, dtype=mx.bfloat16)

            def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
                _ = full_vocab
                h_np = np.asarray(h.astype(mx.float32))
                b = h_np.shape[0]
                lg = np.full((b, 1, vocab_n), -20.0, dtype=np.float32)
                for r in range(b):
                    seq = self._seqs[r]
                    st = self._step[r]
                    self._step[r] += 1
                    nxt = seq[st] if st < len(seq) else eos_id
                    lg[r, 0, nxt] = 20.0
                    lg[r, 0, alt_tok] = 17.0
                return mx.array(lg, dtype=mx.float32)

        mm_res, _ = batched_multimodal_generate(
            lm=_MiniMMLM(),
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None, None],
            prompt_builder=lambda i, _vc: ([1, 2 + i], []),
            image_token_id=63,
            new_to_old=np.arange(vocab_n, dtype=np.int32),
            old_to_new=None,
            grammars=[None, None],
            rolling=False,
            max_tokens=30,
            temperature=0.0,
            repeat_penalty=True,
            batch_size=2,
            kv_step=64,
            compact_active=False,
            stop_ids=tok.stop_token_ids,
            pad_token_id=eos_id,
            detect_loops=False,
        )
        # Item 0 (LaTeX \frac{1}{k}): spared completely
        assert mm_res[0].generated_ids == latex_seq[:-1]
        # Item 1 (prose 4-gram repeat): 5th occurrence of token 43 is deflected to alt_tok
        assert mm_res[1].generated_ids[23] == alt_tok

        # 3. FastQwen3Engine._decode_single MTP speculative path (`pen_near` + `d_pen` call sites)
        from fast_qwen3.model import GrowingKVCache

        class _MtpStubKV(GrowingKVCache):
            def __init__(self) -> None:
                super().__init__(step=64)

            def rewind_to(self, off: int) -> None:
                self.offset = int(off)

        class _MtpStubDrafter:
            def __init__(self) -> None:
                self.single_step_evals = 0

            def make_cache(self) -> _MtpStubKV:
                return _MtpStubKV()

            def forward_hidden(self, tok_mx: mx.array, _prev_h: mx.array, _model: Any, cache: _MtpStubKV) -> mx.array:
                b, s = int(tok_mx.shape[0]), int(tok_mx.shape[1])
                start = int(cache.offset)
                cache.offset = start + s
                out = np.zeros((b, s, 4), dtype=np.float32)
                for j in range(s):
                    # Seed advances offset by prompt_len-1=3, so step 0 drafts seq[1] at offset 4 -> pos+1=5
                    out[0, j, 0] = float(start + j + 2)
                return mx.array(out, dtype=mx.float32)

        class _MtpSeqModel:
            vocab_remap = None
            has_full_vocab_fallback = False
            cfg = SimpleNamespace(
                vocab_size=vocab_n,
                hidden_size=4,
                is_moe=False,
                linear_conv_kernel_dim=4,
                num_hidden_layers=1,
                layer_types=["full_attention"],
            )

            def __init__(self, seq: list[int]) -> None:
                self.vocab_n = vocab_n
                self._seq = seq

            def make_cache(self, **_kw: Any) -> list[Any]:
                return [_MtpStubKV()]

            def forward_hidden(self, ids: mx.array, cache: list[Any], **_kw: Any) -> mx.array:
                b, s = int(ids.shape[0]), int(ids.shape[1])
                start = int(cache[0].offset)
                cache[0].offset = start + s
                out = np.zeros((b, s, 4), dtype=np.float32)
                for j in range(s):
                    out[0, j, 0] = float(start + j + 1)
                return mx.array(out, dtype=mx.float32)

            def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
                _ = full_vocab
                h_np = np.asarray(h.astype(mx.float32))
                b, s, _ = h_np.shape
                lg = np.full((b, s, vocab_n), -20.0, dtype=np.float32)
                for j in range(s):
                    pos = int(round(float(h_np[0, j, 0]))) - 4  # prompt_len=4
                    nxt = self._seq[pos] if 0 <= pos < len(self._seq) else eos_id
                    lg[0, j, nxt] = 20.0
                    lg[0, j, alt_tok] = 17.0
                return mx.array(lg, dtype=mx.float32)

        # Align sequences with +3 prefix tokens so step 4 lands directly on `(a, b, c)` after 3 prior hits
        # (`pen_near` at min_prior_hits=3) and step 5 lands after 4 prior hits (`d_pen` at min_prior_hits=4).
        import fast_qwen3.engine as q3_eng_mod

        orig_lb = q3_eng_mod.compute_loop_breaker_penalties
        mtp_calls: list[tuple[int, bool]] = []

        def _spy_lb(*args: Any, **kwargs: Any) -> dict[int, float]:
            mtp_calls.append((int(kwargs.get("min_prior_hits", 4)), callable(kwargs.get("decode_fn"))))
            return orig_lb(*args, **kwargs)

        monkeypatch.setattr(q3_eng_mod, "compute_loop_breaker_penalties", _spy_lb)
        latex_mtp_seq = [1, 2, 3] + latex_seq
        prose_mtp_seq = [1, 2, 3] + prose_seq
        for label, seq, expect_alt in (
            ("latex_mtp", latex_mtp_seq, False),
            ("prose_mtp", prose_mtp_seq, True),
        ):
            mtp_calls.clear()
            eng_mtp = FastQwen3Engine.__new__(FastQwen3Engine)
            eng_mtp.tokenizer = tok  # type: ignore[assignment]
            eng_mtp.model = _MtpSeqModel(seq)  # type: ignore[assignment]
            drafter_stub = _MtpStubDrafter()
            eng_mtp.mtp_drafter = drafter_stub  # type: ignore[assignment]
            eng_mtp._new_to_old = np.arange(vocab_n, dtype=np.int32)
            eng_mtp._new_to_old_mx = None
            eng_mtp.kv_i8_mode = "bf16"
            eng_mtp.kv_sketch_k = None
            eng_mtp.prefill_chunk_size = 512
            eng_mtp._is_apple10 = False
            eng_mtp._is_low_ram = False
            eng_mtp._resolve_kv_i8 = lambda *_a, **_kw: "bf16"  # type: ignore[method-assign]
            eng_mtp.prefix_tree = None
            eng_mtp._prefix_cache = OrderedDict()
            eng_mtp.max_prefix_cache_entries = 0
            item = eng_mtp._decode_single(
                [1, 2, 3, 4],
                prefix_snap=None,
                suffix_ids=[1, 2, 3, 4],
                gram=None,
                schema_obj=None,
                max_tokens=len(seq),
                temperature=0.0,
                top_p=1.0,
                seed=0,
                thinking_budget=0,
                speculative=True,
                collect_telemetry=False,
            )
            assert mtp_calls and all(has_dec for _, has_dec in mtp_calls)
            assert any(mh == 3 for mh, _ in mtp_calls), f"{label} did not hit pen_near"
            if expect_alt:
                assert any(mh == 4 for mh, _ in mtp_calls), f"{label} did not enter d_pen loop"
                assert alt_tok in item.token_ids, f"MTP path missed loop {label}"
            else:
                assert item.token_ids == seq[:-1], f"MTP path deflected benign {label}"
    finally:
        mx.set_default_device(prev_dev)


def test_forward_hidden_no_duplicate_eval_sync_on_quantized_kv_prefill_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `forward_hidden` avoids duplicate per-layer `mx.eval(h)` syncs (scratch capping lives in `QuantizedKVCache.attend`, `fs-iw0g`)."""
    import fast_qwen3.model as q3_model_mod
    from fast_qwen3.model import GrowingKVCache

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = Qwen3Config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            vocab_size=320,
            tie_word_embeddings=True,
            full_attention_interval=4,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            mtp_num_hidden_layers=0,
        )
        model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=41, include_mtp=False))

        orig_eval = mx.eval
        hidden_evals: list[tuple[int, ...]] = []

        def _spy_eval(*args: Any, **kwargs: Any) -> Any:
            if len(args) == 1 and isinstance(args[0], mx.array) and args[0].ndim == 3:
                hidden_evals.append(tuple(int(d) for d in args[0].shape))
            return orig_eval(*args, **kwargs)

        monkeypatch.setattr(q3_model_mod.mx, "eval", _spy_eval)

        for kv_mode, b_sz, pre_len, s_len in (
            ("bf16", 16, 256, 16),
            ("q4_quarot", 16, 240, 16),
            ("q8", 1, 4080, 16),
            ("q4_quarot", 16, 256, 1),
        ):
            cache = model.make_cache(kv_step=pre_len + s_len + 16, kv_i8=kv_mode, gdn_state_mode="fp32", batch_size=b_sz)
            for entry in cache:
                if isinstance(entry, GrowingKVCache) and pre_len > 0:
                    k0 = mx.zeros((b_sz, cfg.num_key_value_heads, pre_len, cfg.head_dim), dtype=mx.bfloat16)
                    v0 = mx.zeros((b_sz, cfg.num_key_value_heads, pre_len, cfg.head_dim), dtype=mx.bfloat16)
                    entry.update_and_fetch(k0, v0)
            hidden_evals.clear()
            h_out = model.forward_hidden(mx.ones((b_sz, s_len), dtype=mx.int32), cache)
            orig_eval(h_out)
            assert hidden_evals == [], f"Unexpected duplicate forward_hidden eval on {kv_mode}: {hidden_evals}"
            assert h_out.shape == (b_sz, s_len, cfg.hidden_size)
    finally:
        mx.set_default_device(prev_dev)


def test_lookup_or_build_prefix_and_prefix_tree_gdn_precision_cpu(tmp_path: Path) -> None:
    """Verify `fs-qwk2`: `_lookup_or_build_prefix` keeps FP32 `gdn_raw`, and `PrefixTree` stores L0 FP32 + L1+ `int8_ef4` restored to FP32."""
    from fast_qwen3.model import DeltaSlotCache

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        tok = _make_tiny_byte_tokenizer(tmp_path)
        cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
        model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=31, include_mtp=False))
        eng = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            warmup=False,
            prefix_cache_mb=32,
            max_prefix_cache_entries=4,
            kv_i8="bf16",
        )
        try:
            # 320+ tokens so PrefixTree (chunk_tokens=256) publishes chunk 1 AND _lookup_or_build_prefix snapshots full prefix.
            pfx_txt = "Shared statutory instruction prefix for batch files. " * 7
            pfx_ids = tok.encode(pfx_txt, add_special_tokens=False)
            assert len(pfx_ids) >= 300

            snap = eng._lookup_or_build_prefix(pfx_ids, sightings=16)
            gdn_kinds = [it[0] for it in snap.layer_states if str(it[0]).startswith("gdn_")]
            assert gdn_kinds == ["gdn_raw", "gdn_raw", "gdn_raw"], f"Shared prefix was compressed: {gdn_kinds}"
            for it in snap.layer_states:
                if it[0] == "gdn_raw":
                    assert it[2].dtype == mx.float32

            # Verify PrefixTree stored Layer 0 as 2-tuple exact FP32 and Layers 1..2 as 4-tuple int8_ef4
            assert eng.prefix_tree is not None and eng.prefix_tree.snapshot_count >= 1
            m = eng.prefix_tree.match(pfx_ids, limit=len(pfx_ids) - 1, needs_snapshot=True)
            assert m.snapshot is not None and len(m.snapshot) == 3
            assert len(m.snapshot[0]) == 2 and m.snapshot[0][1].dtype == mx.float32
            assert len(m.snapshot[1]) == 4 and m.snapshot[1][3].dtype == mx.uint16
            assert len(m.snapshot[2]) == 4 and m.snapshot[2][3].dtype == mx.uint16

            # Restoring from PrefixTree populates FP32 rec_state (never truncated to bfloat16)
            c_restored, start_pos = eng._restore_from_tree_and_advance_chunks(
                pfx_ids, kv_alloc=512, use_kvi8="bf16", limit=len(pfx_ids) - 1, sightings=16
            )
            assert start_pos >= 256
            for e in c_restored:
                if isinstance(e, DeltaSlotCache):
                    assert e.rec_state is not None and e.rec_state.dtype == mx.float32
        finally:
            eng.close()
    finally:
        mx.set_default_device(prev_dev)


def _small_moe_cfg(
    *,
    hidden_size: int = 128,
    num_hidden_layers: int = 2,
    num_experts: int = 32,
    num_experts_per_tok: int = 4,
    moe_intermediate_size: int = 64,
    shared_expert_intermediate_size: int = 64,
    vocab_size: int = 128,
) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=hidden_size,
        intermediate_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=vocab_size,
        tie_word_embeddings=True,
        full_attention_interval=2,
        layer_types=tuple(
            "full_attention" if (i + 1) % 2 == 0 else "linear_attention"
            for i in range(num_hidden_layers)
        ),
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        mtp_num_hidden_layers=1,
    )


def test_sparse_moe_hoisted_fp32_router_b1_b16_b32_zero_ulp_and_adversarial_peers_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-2xvd`: `B=1` vs `B=16` vs `B=32` `0.0 ULP` `uint32` invariance on `router_logits`,
    `shared_expert_gate`, and selected expert IDs (including `NaN`/`Inf`/`0.0` peer rows & tie-heavy weights)."""
    import fast_qwen3.model as q3_model_mod
    from fast_qwen3.model import SparseMoeBlock

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _small_moe_cfg(
            hidden_size=128,
            num_hidden_layers=2,
            num_experts=32,
            num_experts_per_tok=4,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        w = _make_synthetic_qwen3_weights(cfg, seed=2101, include_mtp=False)
        moe = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4)
        assert moe.fp32_router is True

        # Craft adversarial tie-heavy router weights:
        # Experts 0..2 are clear winners; experts 3 and 4 share an identical BF16 base row plus
        # sub-BF16-ULP separation (~1e-3 around 1.0, where BF16 ULP is 1/128 = 0.0078125).
        rng = np.random.default_rng(202607)
        h, e, top_k = cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok
        w_gate_np = (rng.normal(0.0, 0.03, size=(e, h))).astype(np.float32)
        w_gate_np[: top_k + 1, : top_k + 2] = 0.0
        for k in range(top_k - 1):
            w_gate_np[k, k] = 3.0
        base_row = (rng.normal(0.0, 0.04, size=(h,))).astype(np.float32)
        base_row[: top_k + 2] = 0.0
        w_gate_np[top_k - 1] = base_row.copy()
        w_gate_np[top_k] = base_row.copy()
        w_gate_np[top_k - 1, top_k - 1] = 1.0
        w_gate_np[top_k, top_k] = 1.0
        w_gate_np[top_k - 1, top_k + 1] = 1.0 / 1024.0
        w_gate_np[top_k, top_k + 1] = -1.0 / 1024.0
        moe.gate.weight = mx.array(w_gate_np, dtype=mx.bfloat16)

        sg_w_np = (rng.normal(0.0, 0.08, size=(1, h))).astype(np.float32)
        moe.shared_expert_gate.weight = mx.array(sg_w_np, dtype=mx.bfloat16)

        x_np = (rng.normal(0.0, 0.35, size=(32, h))).astype(np.float32)
        x_np[:, : top_k - 1] = 1.0
        for r in range(32):
            # Both experts 3 and 4 sit near dot ~ 1.0, separated by +/- 2^-10 (~0.00195 < BF16 ULP 0.0078125)
            x_np[r, top_k - 1] = 1.0
            x_np[r, top_k] = 1.0
            x_np[r, top_k + 1] = 1.0 if (r % 2 == 0) else -1.0
        x_bf16 = mx.array(x_np, dtype=mx.bfloat16)
        mx.eval(moe.gate.weight, moe.shared_expert_gate.weight, x_bf16)

        # Exact FP64 ground truth on the exact BF16 wire values
        x_f64 = np.asarray(x_bf16.astype(mx.float32), dtype=np.float64)
        w_f64 = np.asarray(moe.gate.weight.astype(mx.float32), dtype=np.float64)
        sg_f64 = np.asarray(moe.shared_expert_gate.weight.astype(mx.float32), dtype=np.float64)
        ref_logits_f64 = x_f64 @ w_f64.T
        ref_sg_f64 = x_f64 @ sg_f64.T
        ref_top_sets = [set(np.argsort(ref_logits_f64[r])[-top_k:].tolist()) for r in range(32)]

        # Prove the tie-heavy fixture genuinely loses precision under BF16 nn.Linear (`fp32_router=False`)
        bf16_legacy_logits = np.asarray(moe.gate(x_bf16).astype(mx.float32))
        bf16_diffs = np.abs(bf16_legacy_logits[:, top_k - 1] - bf16_legacy_logits[:, top_k])
        assert int(np.sum(bf16_diffs == 0.0)) >= 16, "Expected BF16 router to collapse sub-ULP ties"

        # Spy on hoisted `moe_gate_logits_fp32` and `moe._run_experts` through real `SparseMoeBlock.__call__`
        orig_router_fn = q3_model_mod.moe_gate_logits_fp32
        orig_run_experts = moe._run_experts
        captured: dict[str, list[mx.array]] = {"gate": [], "shared_gate": [], "expert_ids": []}

        def spy_router(x_in: mx.array, w_in: mx.array, *, bias: mx.array | None = None) -> mx.array:
            out = orig_router_fn(x_in, w_in, bias=bias)
            if int(w_in.shape[0]) == e:
                captured["gate"].append(out)
            elif int(w_in.shape[0]) == 1:
                captured["shared_gate"].append(out)
            return out

        def spy_run_experts(x_flat: mx.array, indices: mx.array) -> mx.array:
            captured["expert_ids"].append(indices)
            return orig_run_experts(x_flat, indices)

        monkeypatch.setattr(q3_model_mod, "moe_gate_logits_fp32", spy_router)
        monkeypatch.setattr(moe, "_run_experts", spy_run_experts)

        # 1. B=1 row-by-row reference through `SparseMoeBlock.__call__`
        b1_gate_list, b1_sg_list, b1_ids_list = [], [], []
        for r in range(32):
            captured["gate"].clear()
            captured["shared_gate"].clear()
            captured["expert_ids"].clear()
            y_r = moe(x_bf16[r : r + 1])
            mx.eval(y_r, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
            assert len(captured["gate"]) == 1 and len(captured["shared_gate"]) == 1
            b1_gate_list.append(np.asarray(captured["gate"][0][0]))
            b1_sg_list.append(np.asarray(captured["shared_gate"][0][0]))
            b1_ids_list.append(np.asarray(captured["expert_ids"][0][0]))
        b1_gate = np.stack(b1_gate_list, axis=0)
        b1_sg = np.stack(b1_sg_list, axis=0)
        b1_ids = np.stack(b1_ids_list, axis=0)

        assert float(np.max(np.abs(b1_gate.astype(np.float64) - ref_logits_f64))) < 1e-5
        assert float(np.max(np.abs(b1_sg.astype(np.float64) - ref_sg_f64))) < 1e-5
        for r in range(32):
            assert set(int(v) for v in b1_ids[r]) == ref_top_sets[r], f"B=1 row {r} flipped vs FP64"

        # 2. B=16 and B=32 batched -> strictly 0.0 ULP uint32 bit-exact vs B=1!
        for batch in (16, 32):
            captured["gate"].clear()
            captured["shared_gate"].clear()
            captured["expert_ids"].clear()
            y_b = moe(x_bf16[:batch])
            mx.eval(y_b, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
            assert len(captured["gate"]) == 1 and len(captured["shared_gate"]) == 1
            got_gate = np.asarray(captured["gate"][0])
            got_sg = np.asarray(captured["shared_gate"][0])
            got_ids = np.asarray(captured["expert_ids"][0])
            assert np.array_equal(got_gate.view(np.uint32), b1_gate[:batch].view(np.uint32))
            assert np.array_equal(got_sg.view(np.uint32), b1_sg[:batch].view(np.uint32))
            assert np.array_equal(got_ids, b1_ids[:batch])

        # 2b. 3D `[B, T, H]` input & empty `T=0` (`(1, 0, H)`) end-to-end `SparseMoeBlock.__call__`
        captured["gate"].clear()
        captured["shared_gate"].clear()
        captured["expert_ids"].clear()
        y_3d = moe(x_bf16.reshape(4, 8, h))
        mx.eval(y_3d, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
        assert y_3d.shape == (4, 8, h) and int(mx.sum(mx.isnan(y_3d)).item()) == 0
        assert np.array_equal(np.asarray(captured["gate"][0]).view(np.uint32), b1_gate.view(np.uint32))
        assert np.array_equal(np.asarray(captured["shared_gate"][0]).view(np.uint32), b1_sg.view(np.uint32))
        assert np.array_equal(np.asarray(captured["expert_ids"][0]), b1_ids)

        y_empty = moe(mx.zeros((1, 0, h), dtype=mx.bfloat16))
        mx.eval(y_empty)
        assert y_empty.shape == (1, 0, h) and y_empty.dtype == mx.bfloat16

        # 3. Adversarial peer rows (`NaN`, `+Inf`, `-Inf`, `0.0`, `1e4`) must NEVER perturb finite rows!
        x_adv_np = np.asarray(x_bf16.astype(mx.float32)).copy()
        poison_rows = {1: np.nan, 2: np.inf, 3: -np.inf, 4: 0.0, 5: 1e4, 17: np.nan, 18: np.inf, 19: 0.0}
        for pr, val in poison_rows.items():
            x_adv_np[pr, :] = val
        x_adv = mx.array(x_adv_np, dtype=mx.bfloat16)
        mx.eval(x_adv)

        captured["gate"].clear()
        captured["shared_gate"].clear()
        captured["expert_ids"].clear()
        y_adv = moe(x_adv)
        mx.eval(y_adv, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
        adv_gate = np.asarray(captured["gate"][0])
        adv_sg = np.asarray(captured["shared_gate"][0])
        adv_ids = np.asarray(captured["expert_ids"][0])
        clean_rows = [r for r in range(32) if r not in poison_rows]
        assert np.array_equal(adv_gate[clean_rows].view(np.uint32), b1_gate[clean_rows].view(np.uint32))
        assert np.array_equal(adv_sg[clean_rows].view(np.uint32), b1_sg[clean_rows].view(np.uint32))
        assert np.array_equal(adv_ids[clean_rows], b1_ids[clean_rows])

        # 4. Optional additive bias on `nn.Linear` gate & shared_expert_gate forwards cleanly
        gate_b = nn.Linear(h, e, bias=True)
        gate_b.weight = moe.gate.weight
        gate_b.bias = mx.array(rng.normal(0.0, 0.05, size=(e,)).astype(np.float32), dtype=mx.bfloat16)
        sg_b = nn.Linear(h, 1, bias=True)
        sg_b.weight = moe.shared_expert_gate.weight
        sg_b.bias = mx.array(np.array([0.125], dtype=np.float32), dtype=mx.bfloat16)
        moe.gate = gate_b
        moe.shared_expert_gate = sg_b
        mx.eval(gate_b.bias, sg_b.bias)

        rl_b1 = np.stack(
            [np.asarray(moe._project_router_logits(moe.gate, x_bf16[r : r + 1])[0]) for r in range(16)],
            axis=0,
        )
        rl_b16 = np.asarray(moe._project_router_logits(moe.gate, x_bf16[:16]))
        sg_b1 = np.stack(
            [np.asarray(moe._project_router_logits(moe.shared_expert_gate, x_bf16[r : r + 1])[0]) for r in range(16)],
            axis=0,
        )
        sg_b16 = np.asarray(moe._project_router_logits(moe.shared_expert_gate, x_bf16[:16]))
        assert np.array_equal(rl_b16.view(np.uint32), rl_b1.view(np.uint32))
        assert np.array_equal(sg_b16.view(np.uint32), sg_b1.view(np.uint32))
        ref_b_f64 = ref_logits_f64[:16] + np.asarray(gate_b.bias.astype(mx.float32), dtype=np.float64)
        assert float(np.max(np.abs(rl_b16.astype(np.float64) - ref_b_f64))) < 1e-5
    finally:
        mx.set_default_device(prev_dev)


def test_sparse_moe_quantized_linear_fallback_and_legacy_fp32_router_false_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-2xvd`: `nn.QuantizedLinear` fallback safety, custom module fallback, and `fp32_router=False` legacy path."""
    import fast_qwen3.model as q3_model_mod
    from fast_qwen3.model import SparseMoeBlock

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _small_moe_cfg(
            hidden_size=128,
            num_hidden_layers=2,
            num_experts=16,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        w = _make_synthetic_qwen3_weights(cfg, seed=2102, include_mtp=False)
        mx.random.seed(2102)
        x = (mx.random.normal((16, cfg.hidden_size)) * 0.4).astype(mx.bfloat16)
        mx.eval(x)

        # 1. `nn.QuantizedLinear` fallback under `fp32_router=True` (both bias=False and bias=True)
        for use_bias in (False, True):
            moe_q = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4, fp32_router=True)
            g_lin = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=use_bias)
            g_lin.weight = moe_q.gate.weight
            sg_lin = nn.Linear(cfg.hidden_size, 1, bias=use_bias)
            sg_lin.weight = moe_q.shared_expert_gate.weight
            if use_bias:
                g_lin.bias = (mx.random.normal((cfg.num_experts,)) * 0.05).astype(mx.bfloat16)
                sg_lin.bias = mx.array([0.25], dtype=mx.bfloat16)
            moe_q.gate = nn.QuantizedLinear.from_linear(g_lin, group_size=64, bits=4)
            moe_q.shared_expert_gate = nn.QuantizedLinear.from_linear(sg_lin, group_size=64, bits=4)
            mx.eval(moe_q.gate.weight, moe_q.gate.scales, moe_q.shared_expert_gate.weight, moe_q.shared_expert_gate.scales)

            # Must not crash and must preserve 0.0 ULP batch invariance across B=1 vs B=16!
            y_q = moe_q(x)
            mx.eval(y_q)
            assert y_q.shape == (16, cfg.hidden_size)
            assert int(mx.sum(mx.isnan(y_q)).item()) == 0

            rl_b1 = np.stack(
                [np.asarray(moe_q._project_router_logits(moe_q.gate, x[i : i + 1])[0]) for i in range(16)],
                axis=0,
            )
            rl_b16 = np.asarray(moe_q._project_router_logits(moe_q.gate, x))
            sg_b1 = np.stack(
                [np.asarray(moe_q._project_router_logits(moe_q.shared_expert_gate, x[i : i + 1])[0]) for i in range(16)],
                axis=0,
            )
            sg_b16 = np.asarray(moe_q._project_router_logits(moe_q.shared_expert_gate, x))
            assert np.array_equal(rl_b16.view(np.uint32), rl_b1.view(np.uint32))
            assert np.array_equal(sg_b16.view(np.uint32), sg_b1.view(np.uint32))

        # 1b. Pre-quantized checkpoint `.scales` on `gate` / `shared_expert_gate` loads into `nn.QuantizedLinear`,
        # while unquantized BF16 router weights stay unquantized `nn.Linear` even when `quantize_bf16_bits=4`.
        moe_bf16_gate = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4, fp32_router=True)
        assert type(moe_bf16_gate.gate) is nn.Linear
        assert type(moe_bf16_gate.shared_expert_gate) is nn.Linear

        w_qgate = dict(w)
        gq_w, gq_s, gq_b = mx.quantize(w["model.layers.0.mlp.gate.weight"], group_size=64, bits=4)
        sgq_w, sgq_s, sgq_b = mx.quantize(w["model.layers.0.mlp.shared_expert_gate.weight"], group_size=64, bits=4)
        w_qgate["model.layers.0.mlp.gate.weight"] = gq_w
        w_qgate["model.layers.0.mlp.gate.scales"] = gq_s
        w_qgate["model.layers.0.mlp.gate.biases"] = gq_b
        w_qgate["model.layers.0.mlp.shared_expert_gate.weight"] = sgq_w
        w_qgate["model.layers.0.mlp.shared_expert_gate.scales"] = sgq_s
        w_qgate["model.layers.0.mlp.shared_expert_gate.biases"] = sgq_b
        moe_loaded_q = SparseMoeBlock(cfg, w_qgate, "model.layers.0.mlp", quantize_bf16_bits=4, fp32_router=True)
        assert type(moe_loaded_q.gate) is nn.QuantizedLinear
        assert type(moe_loaded_q.shared_expert_gate) is nn.QuantizedLinear
        y_loaded_q = moe_loaded_q(x)
        mx.eval(y_loaded_q)
        assert y_loaded_q.shape == (16, cfg.hidden_size) and int(mx.sum(mx.isnan(y_loaded_q)).item()) == 0

        # 2. Custom `nn.Module` AND `nn.Linear` / `nn.QuantizedLinear` subclasses overriding `__call__`
        # MUST invoke subclass `__call__` (never bypassed by `isinstance`!).
        class _CustomRouter(nn.Module):
            def __init__(self, inner: nn.Linear) -> None:
                super().__init__()
                self.inner = inner

            def __call__(self, inp: mx.array) -> mx.array:
                return self.inner(inp)

        class _SubLinear(nn.Linear):
            def __init__(self, base: nn.Linear, offset: float) -> None:
                super().__init__(int(base.weight.shape[1]), int(base.weight.shape[0]), bias=False)
                self.weight = base.weight
                self.offset = offset
                self.calls = 0

            def __call__(self, inp: mx.array) -> mx.array:
                self.calls += 1
                return super().__call__(inp) + self.offset

        class _SubQuantizedLinear(nn.QuantizedLinear):
            def __init__(self, base: nn.QuantizedLinear, offset: float) -> None:
                super().__init__(
                    int(base.scales.shape[1]) * int(base.group_size),
                    int(base.weight.shape[0]),
                    bias=False,
                    group_size=base.group_size,
                    bits=base.bits,
                    mode=base.mode,
                )
                self.weight = base.weight
                self.scales = base.scales
                if getattr(base, "biases", None) is not None:
                    self.biases = base.biases
                self.offset = offset
                self.calls = 0

            def __call__(self, inp: mx.array) -> mx.array:
                self.calls += 1
                return super().__call__(inp) + self.offset

        moe_custom = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4, fp32_router=True)
        orig_gate = moe_custom.gate
        moe_custom.gate = _CustomRouter(orig_gate)
        got_custom = moe_custom._project_router_logits(moe_custom.gate, x)
        exp_custom = orig_gate(x).astype(mx.float32)
        mx.eval(got_custom, exp_custom)
        assert np.array_equal(np.asarray(got_custom).view(np.uint32), np.asarray(exp_custom).view(np.uint32))
        y_custom = moe_custom(x)
        mx.eval(y_custom)
        assert int(mx.sum(mx.isnan(y_custom)).item()) == 0

        sub_router_calls = 0
        orig_router_fn = q3_model_mod.moe_gate_logits_fp32

        def spy_sub_router(*args: Any, **kwargs: Any) -> mx.array:
            nonlocal sub_router_calls
            sub_router_calls += 1
            return orig_router_fn(*args, **kwargs)

        monkeypatch.setattr(q3_model_mod, "moe_gate_logits_fp32", spy_sub_router)

        moe_sub = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4, fp32_router=True)
        sub_gate = _SubLinear(moe_sub.gate, offset=0.5)
        sub_sg = _SubLinear(moe_sub.shared_expert_gate, offset=-0.25)
        moe_sub.gate = sub_gate
        moe_sub.shared_expert_gate = sub_sg
        y_sub = moe_sub(x)
        got_sub_g = moe_sub._project_router_logits(sub_gate, x)
        exp_sub_g = (orig_gate(x) + 0.5).astype(mx.float32)
        mx.eval(y_sub, got_sub_g, exp_sub_g)
        assert sub_router_calls == 0, "Expected exact type check to bypass moe_gate_logits_fp32 for nn.Linear subclasses"
        assert sub_gate.calls == 2 and sub_sg.calls == 1
        assert np.array_equal(np.asarray(got_sub_g).view(np.uint32), np.asarray(exp_sub_g).view(np.uint32))
        assert int(mx.sum(mx.isnan(y_sub)).item()) == 0

        sub_qgate = _SubQuantizedLinear(moe_loaded_q.gate, offset=0.25)
        moe_sub.gate = sub_qgate
        got_sub_qg = moe_sub._project_router_logits(sub_qgate, x)
        exp_sub_qg = (moe_loaded_q.gate(x) + 0.25).astype(mx.float32)
        mx.eval(got_sub_qg, exp_sub_qg)
        assert sub_router_calls == 0
        assert sub_qgate.calls == 1
        assert np.array_equal(np.asarray(got_sub_qg).view(np.uint32), np.asarray(exp_sub_qg).view(np.uint32))

        # 3. Legacy `fp32_router=False` path bypasses `moe_gate_logits_fp32` completely
        router_calls = 0

        def count_router(*args: Any, **kwargs: Any) -> mx.array:
            nonlocal router_calls
            router_calls += 1
            return orig_router_fn(*args, **kwargs)

        monkeypatch.setattr(q3_model_mod, "moe_gate_logits_fp32", count_router)

        moe_legacy = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4, fp32_router=False)
        assert moe_legacy.fp32_router is False
        y_leg = moe_legacy(x)
        rl_leg = moe_legacy._project_router_logits(moe_legacy.gate, x)
        rl_std = moe_legacy.gate(x).astype(mx.float32)
        sg_leg = moe_legacy._project_router_logits(moe_legacy.shared_expert_gate, x)
        sg_std = moe_legacy.shared_expert_gate(x).astype(mx.float32)
        mx.eval(y_leg, rl_leg, rl_std, sg_leg, sg_std)
        assert router_calls == 0
        assert np.array_equal(np.asarray(rl_leg).view(np.uint32), np.asarray(rl_std).view(np.uint32))
        assert np.array_equal(np.asarray(sg_leg).view(np.uint32), np.asarray(sg_std).view(np.uint32))
        assert int(mx.sum(mx.isnan(y_leg)).item()) == 0
    finally:
        mx.set_default_device(prev_dev)


def test_fp32_router_passthrough_model_from_pretrained_l5_loader_and_mtp_drafter_cpu(
    tmp_path: Path,
) -> None:
    """Verify `fs-2xvd`: `fp32_router` default & override passthrough across `FastQwen3Model`,
    `from_pretrained`, `_l5_loader` (`_build_l5_decoder_block` + non-L5 fallback), and `Qwen3MtpDrafter`."""
    from dataclasses import asdict

    from fast_qwen3._l5_loader import load_qwen3_model_with_l5_dir
    from fast_qwen3.model import SparseMoeBlock
    from fast_shared.l5_io import save_l5_layer_safetensors, write_l5_manifest
    from fast_shared.l5_metal import L5Linear

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _small_moe_cfg(
            hidden_size=64,
            num_hidden_layers=2,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            vocab_size=96,
        )
        w = _make_synthetic_qwen3_weights(cfg, seed=2103, include_mtp=True)

        # 1. `FastQwen3Model.__init__` + `Qwen3MtpDrafter` direct & `from_mtp_weights`
        m_default = FastQwen3Model(cfg, w, enable_mpp_linear=False)
        assert m_default.fp32_router is True
        assert all(blk.fp32_router is True for blk in m_default.layers)
        assert all(isinstance(blk.mlp, SparseMoeBlock) and blk.mlp.fp32_router is True for blk in m_default.layers)

        m_false = FastQwen3Model(cfg, w, enable_mpp_linear=False, fp32_router=False)
        assert m_false.fp32_router is False
        assert all(blk.fp32_router is False for blk in m_false.layers)
        assert all(isinstance(blk.mlp, SparseMoeBlock) and blk.mlp.fp32_router is False for blk in m_false.layers)

        d_direct_true = Qwen3MtpDrafter(cfg, w, norm_add_one=False)
        assert d_direct_true.fp32_router is True
        assert d_direct_true.block.fp32_router is True
        assert isinstance(d_direct_true.block.mlp, SparseMoeBlock) and d_direct_true.block.mlp.fp32_router is True

        d_direct_false = Qwen3MtpDrafter(cfg, w, norm_add_one=False, fp32_router=False)
        assert d_direct_false.fp32_router is False
        assert d_direct_false.block.fp32_router is False
        assert isinstance(d_direct_false.block.mlp, SparseMoeBlock) and d_direct_false.block.mlp.fp32_router is False

        d_from_true = Qwen3MtpDrafter.from_mtp_weights(m_default, w)
        assert d_from_true is not None and d_from_true.fp32_router is True
        assert isinstance(d_from_true.block.mlp, SparseMoeBlock) and d_from_true.block.mlp.fp32_router is True

        d_from_false = Qwen3MtpDrafter.from_mtp_weights(m_false, w)
        assert d_from_false is not None and d_from_false.fp32_router is False
        assert isinstance(d_from_false.block.mlp, SparseMoeBlock) and d_from_false.block.mlp.fp32_router is False

        d_override = Qwen3MtpDrafter.from_mtp_weights(m_false, w, fp32_router=True)
        assert d_override is not None and d_override.fp32_router is True
        assert isinstance(d_override.block.mlp, SparseMoeBlock) and d_override.block.mlp.fp32_router is True

        # 2. Save synthetic MoE + MTP checkpoint on disk (with 4-bit quantized MTP `switch_mlp`
        # so `Qwen3MtpDrafter.forward_hidden` runs natively on `mx.cpu` BF16!) and build partial-layer L5 dir.
        w_disk = dict(w)
        mtp_gu = w_disk.pop("mtp.layers.0.mlp.experts.gate_up_proj")
        mtp_gw, mtp_uw = mx.split(mtp_gu, 2, axis=1)
        mtp_dw = w_disk.pop("mtp.layers.0.mlp.experts.down_proj")
        for pname, ptensor in (("gate_proj", mtp_gw), ("up_proj", mtp_uw), ("down_proj", mtp_dw)):
            pq, ps, pb = mx.quantize(ptensor, group_size=64, bits=4)
            w_disk[f"mtp.layers.0.mlp.switch_mlp.{pname}.weight"] = pq
            w_disk[f"mtp.layers.0.mlp.switch_mlp.{pname}.scales"] = ps
            w_disk[f"mtp.layers.0.mlp.switch_mlp.{pname}.biases"] = pb
        base_dir = tmp_path / "moe_base"
        base_dir.mkdir(parents=True, exist_ok=True)
        raw_cfg = {"text_config": asdict(cfg)}
        raw_cfg["text_config"]["layer_types"] = list(cfg.layer_types)
        (base_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
        mx.save_safetensors(str(base_dir / "model.safetensors"), w_disk)

        # Standard `from_pretrained` (default True + explicit False)
        fp_true, mtp_t = FastQwen3Model.from_pretrained(base_dir, enable_mpp_linear=False)
        assert fp_true.fp32_router is True
        assert all(isinstance(blk.mlp, SparseMoeBlock) and blk.mlp.fp32_router is True for blk in fp_true.layers)
        fp_false, mtp_f = FastQwen3Model.from_pretrained(base_dir, enable_mpp_linear=False, fp32_router=False)
        assert fp_false.fp32_router is False
        assert all(isinstance(blk.mlp, SparseMoeBlock) and blk.mlp.fp32_router is False for blk in fp_false.layers)
        d_fp_false = Qwen3MtpDrafter.from_mtp_weights(fp_false, mtp_f)
        assert d_fp_false is not None and d_fp_false.block.mlp.fp32_router is False

        # Partial-layer L5 dir covering ONLY layer 0 `linear_attn.out_proj`:
        # Layer 0 exercises `_build_l5_decoder_block`, layer 1 exercises fallback `Qwen3DecoderBlock`.
        l5_dir = tmp_path / "moe_l5_partial"
        l5_out_proj = L5Linear.from_linear(
            fp_true.layers[0].linear_attn.out_proj,
            box_bits=4,
            input_transform="fwht64",
            alpha_grid=(3.50,),
        )
        rel_l0 = save_l5_layer_safetensors(
            l5_dir,
            0,
            {"layers.0.linear_attn.out_proj.fused": l5_out_proj.fused},
        )
        write_l5_manifest(l5_dir, kind="mixed", layer_files={0: rel_l0}, box_bits=4)

        # Direct `load_qwen3_model_with_l5_dir` (default True) + `from_pretrained(..., l5_dir=..., fp32_router=False)`
        l5_true, mtp_l5_t = load_qwen3_model_with_l5_dir(
            base_dir,
            l5_dir=l5_dir,
            l5_backend="simdgroup",
            quantize_bf16_bits=4,
            enable_mpp_linear=False,
        )
        assert l5_true.fp32_router is True
        assert l5_true._l5_load_stats["loaded_l5_layers"] == [0]
        assert isinstance(l5_true.layers[0].linear_attn.out_proj, L5Linear)
        assert l5_true.layers[0].fp32_router is True and l5_true.layers[0].mlp.fp32_router is True
        assert l5_true.layers[1].fp32_router is True and l5_true.layers[1].mlp.fp32_router is True
        d_l5_true = Qwen3MtpDrafter.from_mtp_weights(l5_true, mtp_l5_t)
        assert d_l5_true is not None and d_l5_true.fp32_router is True
        assert d_l5_true.block.mlp.fp32_router is True

        l5_false, mtp_l5_f = FastQwen3Model.from_pretrained(
            base_dir,
            l5_dir=l5_dir,
            l5_backend="simdgroup",
            quantize_bf16_bits=4,
            enable_mpp_linear=False,
            fp32_router=False,
        )
        assert l5_false.fp32_router is False
        assert l5_false._l5_load_stats["loaded_l5_layers"] == [0]
        assert isinstance(l5_false.layers[0].linear_attn.out_proj, L5Linear)
        assert l5_false.layers[0].fp32_router is False and l5_false.layers[0].mlp.fp32_router is False
        assert l5_false.layers[1].fp32_router is False and l5_false.layers[1].mlp.fp32_router is False
        d_l5_false = Qwen3MtpDrafter.from_mtp_weights(l5_false, mtp_l5_f)
        assert d_l5_false is not None and d_l5_false.fp32_router is False
        assert d_l5_false.block.mlp.fp32_router is False

        # Smoke forward pass on both L5-loaded MoE models + MTP drafters (`forward_hidden`)
        toks = mx.array([[3, 7, 11]], dtype=mx.int32)
        h_t = l5_true.forward_hidden(toks)
        h_f = l5_false.forward_hidden(toks)
        out_t = l5_true.project_logits(h_t)
        out_f = l5_false.project_logits(h_f)
        mtp_h_t = d_l5_true.forward_hidden(toks, h_t, l5_true)
        mtp_h_f = d_l5_false.forward_hidden(toks, h_f, l5_false)
        mx.eval(out_t, out_f, mtp_h_t, mtp_h_f)
        assert out_t.shape == (1, 3, cfg.vocab_size) and int(mx.sum(mx.isnan(out_t)).item()) == 0
        assert out_f.shape == (1, 3, cfg.vocab_size) and int(mx.sum(mx.isnan(out_f)).item()) == 0
        assert mtp_h_t.shape == (1, 3, cfg.hidden_size) and int(mx.sum(mx.isnan(mtp_h_t)).item()) == 0
        assert mtp_h_f.shape == (1, 3, cfg.hidden_size) and int(mx.sum(mx.isnan(mtp_h_f)).item()) == 0
    finally:
        mx.set_default_device(prev_dev)


def test_growing_kv_cache_exact_verify_shared_prefix_and_valid_lengths_cpu() -> None:
    """Regression test for P0-1: `exact_verify_context(True)` on `GrowingKVCache` with `_shared_prefix_bf16`
    and non-`None` `valid_lengths` preserves `0.0` step-by-step parity, logical `offset`, and `valid_lengths`."""
    from fast_qwen3.model import GrowingKVCache, exact_verify_context

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(20261210)
        h_q, h_kv, d = 4, 2, 64
        scale = d**-0.5
        pre_len = 16
        s_len = 4

        # 1) BF16 shared-prefix cache under exact_verify_context(True): test both local_offset=0 and local_offset=2
        for local_warm in (0, 2):
            k_pre = mx.array(rng.standard_normal((1, h_kv, pre_len, d)).astype(np.float32), dtype=mx.bfloat16)
            v_pre = mx.array(rng.standard_normal((1, h_kv, pre_len, d)).astype(np.float32), dtype=mx.bfloat16)
            pfx = GrowingKVCache(step=16, kv_i8=False)
            pfx.update_and_fetch(k_pre, v_pre)
            assert pfx.offset == pre_len

            c_exact = GrowingKVCache(step=16, kv_i8=False)
            c_step = GrowingKVCache(step=16, kv_i8=False)
            c_exact.attach_shared_prefix(pfx)
            c_step.attach_shared_prefix(pfx)

            if local_warm > 0:
                kw = mx.array(rng.standard_normal((1, h_kv, local_warm, d)).astype(np.float32), dtype=mx.bfloat16)
                vw = mx.array(rng.standard_normal((1, h_kv, local_warm, d)).astype(np.float32), dtype=mx.bfloat16)
                qw = mx.array(rng.standard_normal((1, h_q, local_warm, d)).astype(np.float32), dtype=mx.bfloat16)
                _ = c_exact.attend(qw, kw, vw, scale=scale, mask="causal")
                _ = c_step.attend(qw, kw, vw, scale=scale, mask="causal")

            q_ver = mx.array(rng.standard_normal((1, h_q, s_len, d)).astype(np.float32), dtype=mx.bfloat16)
            k_ver = mx.array(rng.standard_normal((1, h_kv, s_len, d)).astype(np.float32), dtype=mx.bfloat16)
            v_ver = mx.array(rng.standard_normal((1, h_kv, s_len, d)).astype(np.float32), dtype=mx.bfloat16)

            with exact_verify_context(True):
                out_exact = c_exact.attend(q_ver, k_ver, v_ver, scale=scale, mask="causal")

            step_outs = [
                c_step.attend(
                    q_ver[:, :, j : j + 1, :],
                    k_ver[:, :, j : j + 1, :],
                    v_ver[:, :, j : j + 1, :],
                    scale=scale,
                    mask="causal",
                )
                for j in range(s_len)
            ]
            out_step = mx.concatenate(step_outs, axis=2)

            # Non-tautology guard: compare against the broken pre-fix slice (prefix[:j+1] only).
            bad_outs = [
                mx.fast.scaled_dot_product_attention(
                    q_ver[:, :, j : j + 1, :],
                    k_pre[:, :, : local_warm + j + 1, :],
                    v_pre[:, :, : local_warm + j + 1, :],
                    scale=scale,
                    mask=None,
                )
                for j in range(s_len)
            ]
            out_bad = mx.concatenate(bad_outs, axis=2)
            mx.eval(out_exact, out_step, out_bad)

            assert c_exact.shared_prefix_len == pre_len
            assert c_exact._offset == local_warm + s_len
            assert c_exact.offset == pre_len + local_warm + s_len == c_step.offset
            max_diff = float(mx.max(mx.abs(out_exact.astype(mx.float32) - out_step.astype(mx.float32))).item())
            assert max_diff == 0.0, f"local_warm={local_warm}: expected 0.0 diff vs T=1 decode, got {max_diff}"
            bad_diff = float(mx.max(mx.abs(out_exact.astype(mx.float32) - out_bad.astype(mx.float32))).item())
            assert bad_diff > 1e-2, f"Expected shared-prefix exact output to differ from truncated prefix ({bad_diff})"

        # 2) Quantized GrowingKVCache (`q8`) with non-None `valid_lengths` under `exact_verify_context(True)`:
        # valid_lengths=[2] on s_len=4 MUST advance row_ends/offset by 2 (NOT 4) and ignore padded slots 2..3.
        init_len = 6
        k_init = mx.array(rng.standard_normal((1, h_kv, init_len, d)).astype(np.float32), dtype=mx.bfloat16)
        v_init = mx.array(rng.standard_normal((1, h_kv, init_len, d)).astype(np.float32), dtype=mx.bfloat16)

        q_step = mx.array(rng.standard_normal((1, h_q, s_len, d)).astype(np.float32), dtype=mx.bfloat16)
        k_step = mx.array(rng.standard_normal((1, h_kv, s_len, d)).astype(np.float32), dtype=mx.bfloat16)
        v_step = mx.array(rng.standard_normal((1, h_kv, s_len, d)).astype(np.float32), dtype=mx.bfloat16)
        # Put large distinct sentinel values in padded positions 2..3 so ignoring valid_lengths is immediately obvious.
        k_step_pad = mx.concatenate([k_step[:, :, :2, :], mx.full((1, h_kv, 2, d), 50.0, dtype=mx.bfloat16)], axis=2)
        v_step_pad = mx.concatenate([v_step[:, :, :2, :], mx.full((1, h_kv, 2, d), -50.0, dtype=mx.bfloat16)], axis=2)
        v_lens = mx.array([2], dtype=mx.int32)

        qc_exact = GrowingKVCache(step=16, kv_i8="q8")
        qc_ref = GrowingKVCache(step=16, kv_i8="q8")
        assert qc_exact._qcache is not None and qc_ref._qcache is not None
        qc_exact._qcache.write_ragged(k_init, v_init, [init_len])
        qc_ref._qcache.write_ragged(k_init, v_init, [init_len])

        with exact_verify_context(True):
            q_out_exact = qc_exact.attend(
                q_step, k_step_pad, v_step_pad, scale=scale, mask="causal", valid_lengths=v_lens
            )
        q_out_ref = qc_ref.attend(
            q_step, k_step_pad, v_step_pad, scale=scale, mask="causal", valid_lengths=v_lens
        )
        mx.eval(q_out_exact, q_out_ref)

        assert qc_exact._qcache.row_ends == [init_len + 2]
        assert qc_exact.offset == init_len + 2 == qc_ref.offset
        q_max_diff = float(mx.max(mx.abs(q_out_exact.astype(mx.float32) - q_out_ref.astype(mx.float32))).item())
        assert q_max_diff == 0.0, f"Expected exact valid_lengths parity, got {q_max_diff}"
    finally:
        mx.set_default_device(prev_dev)


