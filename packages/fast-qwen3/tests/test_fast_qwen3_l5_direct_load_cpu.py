"""100% CPU-only unit tests for zero-spike shard-skipping `fast_qwen3._l5_loader`.

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is NEVER touched.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_qwen3._l5_loader as l5_loader_mod
from fast_qwen3._l5_loader import load_qwen3_model_with_l5_dir
from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.model import FastQwen3Model, Qwen3Config
from fast_qwen3.tokenizer import FastQwen3Tokenizer
from fast_shared.l5_io import (
    install_l5_adapters_from_dir,
    save_l5_layer_safetensors,
    save_l5_model_dir,
    write_l5_manifest,
)
from fast_shared.l5_metal import L5Linear
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    """Ensure every test in this module executes strictly on CPU."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _tiny_qwen3_cfg(*, attention_bias: bool = False, tie_word_embeddings: bool = True) -> Qwen3Config:
    """Tiny 2-layer hybrid Qwen3.5 config (layer 0 GDN + layer 1 FullAttention) with dims % 64 == 0."""
    return Qwen3Config(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=96,
        tie_word_embeddings=tie_word_embeddings,
        full_attention_interval=2,
        layer_types=("linear_attention", "full_attention"),
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        attention_bias=attention_bias,
    )


def _make_qwen3_raw_weights(
    cfg: Qwen3Config,
    *,
    seed: int = 19,
    zero_centered_norms: bool = False,
    hf_vlm_prefix: bool = False,
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """Return ``(non_linear_tensors, linear_tensors)`` using canonical or HF VLM key prefixes."""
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
    pfx_root = "model.language_model." if hf_vlm_prefix else "language_model.model."

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.06).astype(mx.bfloat16)

    def r_b(out_d: int) -> mx.array:
        return (mx.random.normal((out_d,)) * 0.02).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (
            mx.full((dim,), norm_base, dtype=mx.float32)  # guard: allow-fp32
            + mx.random.normal((dim,)) * 0.02
        ).astype(mx.bfloat16)

    non_lin: dict[str, mx.array] = {
        f"{pfx_root}embed_tokens.weight": r_w(v, h),
        f"{pfx_root}norm.weight": r_n(h),
    }
    if not cfg.tie_word_embeddings:
        lm_k = "lm_head.weight" if hf_vlm_prefix else "language_model.lm_head.weight"
        non_lin[lm_k] = r_w(v, h)

    lin: dict[str, mx.array] = {}
    for i in range(cfg.num_hidden_layers):
        lpx = f"{pfx_root}layers.{i}"
        non_lin[f"{lpx}.input_layernorm.weight"] = r_n(h)
        non_lin[f"{lpx}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{lpx}.linear_attn"
            lin[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            lin[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            lin[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            lin[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            lin[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            non_lin[f"{gpx}.conv1d.weight"] = (
                mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05
            ).astype(mx.bfloat16)
            non_lin[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            non_lin[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            non_lin[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{lpx}.self_attn"
            lin[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            lin[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            lin[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            lin[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            if cfg.attention_bias:
                lin[f"{apx}.q_proj.bias"] = r_b(2 * q_dim)
                lin[f"{apx}.k_proj.bias"] = r_b(kv_dim)
                lin[f"{apx}.v_proj.bias"] = r_b(kv_dim)
                lin[f"{apx}.o_proj.bias"] = r_b(h)
            non_lin[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            non_lin[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)

        mpx = f"{lpx}.mlp"
        lin[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        lin[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        lin[f"{mpx}.down_proj.weight"] = r_w(h, inter)

    return non_lin, lin


def _write_qwen3_sharded_checkpoint(
    base_dir: Path,
    cfg: Qwen3Config,
    shards: dict[str, dict[str, mx.array]],
) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = {"text_config": asdict(cfg)}
    raw_cfg["text_config"]["layer_types"] = list(cfg.layer_types)
    (base_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    for fname, tensors in shards.items():
        mx.save_safetensors(str(base_dir / fname), tensors)


class _SpyDict(dict):
    def __init__(self, inner: dict[str, Any], accessed: list[str]) -> None:
        super().__init__(inner)
        self._accessed = accessed

    def __getitem__(self, key: str) -> Any:
        self._accessed.append(key)
        return super().__getitem__(key)


def _bf16_u16(arr: mx.array) -> np.ndarray:
    arr_bf = arr.astype(mx.bfloat16)
    mx.eval(arr_bf)  # guard: allow-eval
    return np.asarray(arr_bf.view(mx.uint16))


_LINEAR_TOKENS = (
    ".in_proj_qkv.",
    ".in_proj_z.",
    ".in_proj_b.",
    ".in_proj_a.",
    ".out_proj.",
    ".q_proj.",
    ".k_proj.",
    ".v_proj.",
    ".o_proj.",
    ".gate_proj.",
    ".up_proj.",
    ".down_proj.",
)


def test_qwen3_l5_direct_load_skips_linear_and_vision_shards_zero_ulp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen3_cfg()
    non_lin, lin = _make_qwen3_raw_weights(cfg, seed=101, zero_centered_norms=False)
    vis = {"model.visual.patch_embed.weight": mx.zeros((4, 4), dtype=mx.bfloat16)}

    base_dir = tmp_path / "base"
    l5_dir = tmp_path / "l5"
    _write_qwen3_sharded_checkpoint(
        base_dir,
        cfg,
        {
            "model-00001-of-00003.safetensors": non_lin,
            "model-00002-of-00003.safetensors": lin,
            "model-00003-of-00003.safetensors": vis,
        },
    )

    # Quantize reference model in-place and persist with heterogeneous per-projection specs
    ref, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    proj_specs = {
        "layers.0.linear_attn.out_proj": {
            "box_bits": 4,
            "input_transform": "rht4096",
            "rht_block_size": 64,
            "rht_seed": 2026,
        },
        "layers.1.mlp.down_proj": {
            "box_bits": 3,
            "input_transform": "none",
        },
    }
    manifest = save_l5_model_dir(
        ref,
        l5_dir,
        box_bits=4,
        input_transform="fwht64",
        rht_block_size=64,
        projection_specs=proj_specs,
        alpha_grid=(3.50,),
        backend="simdgroup",
        in_place=True,
    )
    assert manifest.kind == "dense"
    assert manifest.dual_grid is True
    assert manifest.resolve_projection_spec("layers.0.mlp.down_proj")["dual_grid"] is True
    assert manifest.resolve_projection_spec("layers.1.mlp.down_proj")["dual_grid"] is False
    assert sorted(manifest.layer_files) == [0, 1]

    # Spy on mx.load to verify linear-only and vision-only base shards are NEVER opened!
    opened_base: list[str] = []
    accessed_base_keys: list[str] = []
    real_load = l5_loader_mod.mx.load
    base_resolved = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        raw = real_load(path, *args, **kwargs)
        if p.parent == base_resolved:
            opened_base.append(p.name)
            return _SpyDict(raw, accessed_base_keys)
        return raw

    monkeypatch.setattr(l5_loader_mod.mx, "load", spy_load)
    direct, mtp = load_qwen3_model_with_l5_dir(
        base_dir,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        load_mtp_tensors=False,
        enable_mpp_linear=False,
    )
    monkeypatch.setattr(l5_loader_mod.mx, "load", real_load)

    assert mtp == {}
    assert opened_base == ["model-00001-of-00003.safetensors"]
    assert not any(any(tok in k for tok in _LINEAR_TOKENS) for k in accessed_base_keys)

    stats = direct._l5_load_stats
    assert stats["loaded_l5_layers"] == [0, 1]
    assert stats["loaded_l5_layer_count"] == 2
    assert stats["loaded_l5_projection_count"] == 15  # 5 GDN + 3 MLP + 4 Attn + 3 MLP
    assert stats["skipped_base_linear_tensor_count"] == 15
    assert stats["total_base_shards"] == 3
    assert stats["opened_base_shards"] == 1
    assert sorted(stats["skipped_base_shards"]) == [
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]

    # Verify fused single-GEMM buckets & per-projection overrides
    assert direct.layers[0].linear_attn.in_group.num_gemms == 1
    assert isinstance(direct.layers[0].linear_attn.in_group.buckets[0], L5Linear)
    assert isinstance(direct.layers[0].linear_attn.out_proj, L5Linear)
    assert direct.layers[0].linear_attn.out_proj.input_transform == "rht4096"
    assert direct.layers[0].linear_attn.out_proj.rht_seed == 2026
    assert direct.layers[1].self_attn.qkvg_group.num_gemms == 1
    assert isinstance(direct.layers[1].self_attn.qkvg_group.buckets[0], L5Linear)
    assert direct.layers[1].mlp.gate_up.num_gemms == 1
    assert isinstance(direct.layers[0].mlp.down_proj, L5Linear)
    assert direct.layers[0].mlp.down_proj.dual_grid is True
    assert isinstance(direct.layers[1].mlp.down_proj, L5Linear)
    assert direct.layers[1].mlp.down_proj.box_bits == 3
    assert direct.layers[1].mlp.down_proj.dual_grid is False
    assert direct.layers[1].mlp.down_proj.input_transform == "none"

    # 0.0 ULP parity vs in-place quantized ref AND vs post-hoc install_l5_adapters_from_dir
    posthoc, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    assert install_l5_adapters_from_dir(posthoc, l5_dir, backend="simdgroup") == [0, 1]

    # B=1 prefill + 2 sequential decode steps
    c_dir = direct.make_cache(kv_step=16, batch_size=1)
    c_ref = ref.make_cache(kv_step=16, batch_size=1)
    c_ph = posthoc.make_cache(kv_step=16, batch_size=1)
    toks_p = mx.array([[3, 17, 42, 8]], dtype=mx.int32)
    y_dir_p = direct(toks_p, c_dir)
    y_ref_p = ref(toks_p, c_ref)
    y_ph_p = posthoc(toks_p, c_ph)
    assert np.array_equal(_bf16_u16(y_dir_p), _bf16_u16(y_ref_p))
    assert np.array_equal(_bf16_u16(y_dir_p), _bf16_u16(y_ph_p))

    for next_tok in (19, 7):
        step_t = mx.array([[next_tok]], dtype=mx.int32)
        y_dir_d = direct(step_t, c_dir)
        y_ref_d = ref(step_t, c_ref)
        y_ph_d = posthoc(step_t, c_ph)
        assert np.array_equal(_bf16_u16(y_dir_d), _bf16_u16(y_ref_d))
        assert np.array_equal(_bf16_u16(y_dir_d), _bf16_u16(y_ph_d))

    # B=2 batched prefill + decode
    c_dir2 = direct.make_cache(kv_step=16, batch_size=2)
    c_ref2 = ref.make_cache(kv_step=16, batch_size=2)
    toks_b2 = mx.array([[1, 5, 9], [2, 6, 10]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(direct(toks_b2, c_dir2)), _bf16_u16(ref(toks_b2, c_ref2)))
    next_b2 = mx.array([[21], [22]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(direct(next_b2, c_dir2)), _bf16_u16(ref(next_b2, c_ref2)))


def test_qwen3_l5_mixed_shard_zero_centered_norms_and_biases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mirror real HF Qwen3.5-4B layout: mixed shards (embed + linear in same shard), norm_add_one=True, biases."""
    cfg = _tiny_qwen3_cfg(attention_bias=True, tie_word_embeddings=False)
    non_lin, lin = _make_qwen3_raw_weights(
        cfg, seed=202, zero_centered_norms=True, hf_vlm_prefix=True
    )
    # Mix embed_tokens + layer 0 linears in shard 1, norms + layer 1 linears in shard 2
    shard1 = {"model.language_model.embed_tokens.weight": non_lin.pop("model.language_model.embed_tokens.weight")}
    shard2 = dict(non_lin)
    for k, v in lin.items():
        if ".layers.0." in k:
            shard1[k] = v
        else:
            shard2[k] = v

    base_dir = tmp_path / "base_mixed"
    l5_dir = tmp_path / "l5_mixed"
    _write_qwen3_sharded_checkpoint(
        base_dir,
        cfg,
        {
            "model-00001-of-00002.safetensors": shard1,
            "model-00002-of-00002.safetensors": shard2,
        },
    )

    ref, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    assert ref.norm_add_one is True
    save_l5_model_dir(
        ref, l5_dir, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), backend="simdgroup", in_place=True
    )

    accessed_keys: list[str] = []
    real_load = l5_loader_mod.mx.load
    base_resolved = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        raw = real_load(path, *args, **kwargs)
        if Path(path).resolve().parent == base_resolved:
            return _SpyDict(raw, accessed_keys)
        return raw

    monkeypatch.setattr(l5_loader_mod.mx, "load", spy_load)
    direct, _ = load_qwen3_model_with_l5_dir(
        base_dir,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        load_mtp_tensors=False,
        enable_mpp_linear=False,
    )
    monkeypatch.setattr(l5_loader_mod.mx, "load", real_load)

    assert direct.norm_add_one is True
    # Zero linear weight OR linear bias keys accessed from mixed base shards!
    assert not any(any(tok in k for tok in _LINEAR_TOKENS) for k in accessed_keys)
    assert direct._l5_load_stats["skipped_base_linear_tensor_count"] == 19  # 15 weights + 4 attn biases

    toks = mx.array([[4, 11, 25]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(direct(toks)), _bf16_u16(ref(toks)))


def test_qwen3_l5_partial_layer_partial_projection_and_validation_errors(
    tmp_path: Path,
) -> None:
    cfg = _tiny_qwen3_cfg()
    non_lin, lin = _make_qwen3_raw_weights(cfg, seed=303)
    base_dir = tmp_path / "base"
    _write_qwen3_sharded_checkpoint(base_dir, cfg, {"model.safetensors": {**non_lin, **lin}})

    # 1. Partial-layer hybrid: only layer 0 quantized, layer 1 untouched standard nn.Linear
    l5_partial_layer = tmp_path / "l5_layer0"
    ref_layer0, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    save_l5_model_dir(
        ref_layer0,
        l5_partial_layer,
        layers=[0],
        box_bits=4,
        input_transform="fwht64",
        alpha_grid=(3.50,),
        backend="simdgroup",
        in_place=True,
    )
    hybrid, _ = load_qwen3_model_with_l5_dir(
        base_dir,
        l5_dir=l5_partial_layer,
        l5_backend="simdgroup",
        load_mtp_tensors=False,
        enable_mpp_linear=False,
    )
    assert isinstance(hybrid.layers[0].mlp.down_proj, L5Linear)
    assert isinstance(hybrid.layers[1].mlp.down_proj, nn.Linear)
    assert hybrid._l5_load_stats["loaded_l5_layers"] == [0]
    toks = mx.array([[6, 13, 21]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(hybrid(toks)), _bf16_u16(ref_layer0(toks)))

    # 2. Partial-projection hybrid: ONLY layer 1 MLP down_proj + gate_proj quantized (up_proj + attn stay BF16)
    l5_partial_proj = tmp_path / "l5_partial_proj"
    ref_pp, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    gate_w = ref_pp.layers[1].mlp.gate_up.buckets[0].weight[: cfg.intermediate_size]
    g_lin = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
    g_lin.weight = gate_w
    l5_gate = L5Linear.from_linear(g_lin, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,))
    l5_down = L5Linear.from_linear(
        ref_pp.layers[1].mlp.down_proj, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,)
    )
    rel_pp = save_l5_layer_safetensors(
        l5_partial_proj,
        1,
        {
            "layers.1.mlp.gate_proj.fused": l5_gate.fused,
            "layers.1.mlp.down_proj.fused": l5_down.fused,
        },
    )
    assert l5_gate.dual_grid is True and l5_down.dual_grid is True
    write_l5_manifest(
        l5_partial_proj,
        kind="dense",
        layer_files={1: rel_pp},
        box_bits=4,
        dual_grid=l5_gate.dual_grid,
    )
    pp_direct, _ = load_qwen3_model_with_l5_dir(
        base_dir,
        l5_dir=l5_partial_proj,
        l5_backend="simdgroup",
        load_mtp_tensors=False,
        enable_mpp_linear=False,
    )
    assert pp_direct.layers[1].mlp.gate_up.num_gemms == 2  # 1 L5Linear (gate) + 1 nn.Linear (up)
    assert isinstance(pp_direct.layers[1].mlp.down_proj, L5Linear)
    assert pp_direct.layers[1].mlp.down_proj.dual_grid is True
    assert isinstance(pp_direct.layers[1].self_attn.o_proj, nn.Linear)
    # Guard against garbage==garbage manifest mismatch: verify 0.0 ULP vs in-memory l5_down AND high cosine vs BF16 base!
    x_probe = mx.random.normal((1, 3, cfg.intermediate_size), dtype=mx.bfloat16) * 0.25
    y_pp_dn = pp_direct.layers[1].mlp.down_proj(x_probe)
    y_mem_dn = l5_down(x_probe)
    y_base_dn = ref_pp.layers[1].mlp.down_proj(x_probe)
    mx.eval(y_pp_dn, y_mem_dn, y_base_dn)
    assert np.array_equal(_bf16_u16(y_pp_dn), _bf16_u16(y_mem_dn))
    a_dn = np.asarray(y_pp_dn.astype(mx.float32), dtype=np.float64).ravel()
    b_dn = np.asarray(y_base_dn.astype(mx.float32), dtype=np.float64).ravel()
    assert float(np.dot(a_dn, b_dn) / (np.linalg.norm(a_dn) * np.linalg.norm(b_dn) + 1e-12)) > 0.90
    install_l5_adapters_from_dir(ref_pp, l5_partial_proj, backend="simdgroup")
    assert np.array_equal(_bf16_u16(pp_direct(toks)), _bf16_u16(ref_pp(toks)))

    # 3. Validation errors
    with pytest.raises(ValueError, match="Unsupported l5_backend"):
        load_qwen3_model_with_l5_dir(base_dir, l5_dir=l5_partial_layer, l5_backend="bogus")

    moe_only_l5 = tmp_path / "l5_moe_wrong"
    rel_m = save_l5_layer_safetensors(
        moe_only_l5, 0, {"layers.0.mlp.switch_mlp.gate_up_proj.fused": mx.zeros((2, 4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(moe_only_l5, kind="moe", layer_files={0: rel_m})
    with pytest.raises(ValueError, match="Dense Qwen3 direct load requires"):
        load_qwen3_model_with_l5_dir(base_dir, l5_dir=moe_only_l5)

    bad_range = tmp_path / "l5_bad_range"
    rel_b = save_l5_layer_safetensors(
        bad_range, 9, {"layers.9.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(bad_range, kind="dense", layer_files={9: rel_b})
    with pytest.raises(ValueError, match="out of range"):
        load_qwen3_model_with_l5_dir(base_dir, l5_dir=bad_range)


def _make_tiny_tokenizer(base_dir: Path, vocab_size: int = 96) -> FastQwen3Tokenizer:
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet())[: max(1, vocab_size - 5)]:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    tok.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
        ]
    )
    tok_path = base_dir / "tokenizer.json"
    tok.save(str(tok_path))
    return FastQwen3Tokenizer(tok_path, full_vocab_size=vocab_size)


def test_qwen3_from_pretrained_and_engine_l5_dir_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen3_cfg()
    non_lin, lin = _make_qwen3_raw_weights(cfg, seed=404)
    base_dir = tmp_path / "base_eng"
    l5_dir = tmp_path / "l5_eng"
    _write_qwen3_sharded_checkpoint(
        base_dir,
        cfg,
        {
            "model-00001-of-00002.safetensors": non_lin,
            "model-00002-of-00002.safetensors": lin,
        },
    )
    tok = _make_tiny_tokenizer(base_dir, vocab_size=cfg.vocab_size)

    ref, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    assert ref._l5_dir is None
    assert ref._l5_load_stats is None
    save_l5_model_dir(
        ref, l5_dir, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), backend="simdgroup", in_place=True
    )

    opened_base: list[str] = []
    real_load = l5_loader_mod.mx.load
    base_resolved = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        if p.parent == base_resolved:
            opened_base.append(p.name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(l5_loader_mod.mx, "load", spy_load)
    # 1. Direct via FastQwen3Model.from_pretrained(..., l5_dir=...)
    direct, _ = FastQwen3Model.from_pretrained(
        base_dir,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        load_mtp_tensors=False,
        enable_mpp_linear=False,
    )
    assert opened_base == ["model-00001-of-00002.safetensors"]
    assert direct._l5_dir == l5_dir.resolve()
    assert direct._l5_backend == "simdgroup"
    toks = mx.array([[3, 11, 27]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(direct(toks)), _bf16_u16(ref(toks)))

    # 2. Direct via FastQwen3Engine(..., l5_dir=..., l5_backend=...)
    opened_base.clear()
    with FastQwen3Engine(
        model_dir=base_dir,
        tokenizer=tok,
        mtp_drafter=False,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        warmup=False,
    ) as eng:
        assert opened_base == ["model-00001-of-00002.safetensors"]
        assert eng._l5_dir == l5_dir.resolve()
        assert eng._l5_backend == "simdgroup"
        assert np.array_equal(_bf16_u16(eng.model(toks)), _bf16_u16(ref(toks)))
    monkeypatch.setattr(l5_loader_mod.mx, "load", real_load)

    with pytest.raises(ValueError, match="Unsupported l5_backend"):
        FastQwen3Model.from_pretrained(base_dir, l5_dir=l5_dir, l5_backend="bogus")
    with pytest.raises(ValueError, match="Unsupported l5_backend"):
        FastQwen3Engine(
            model_dir=base_dir,
            tokenizer=tok,
            mtp_drafter=False,
            l5_dir=l5_dir,
            l5_backend="bogus",
            warmup=False,
        )
