"""Pure-CPU verification tests for Wave-4 ticket `fs-w6xi`:
Importance-Ranked 3-Tier GPU-Resident Gemma-4 PLE (`Q6/I8 + Q4 + Q3/Q2-g64`)
via Zero-Copy `self._layer_idx_mx` Slot Permutation.

Covers:
  1. Bit-exact 2/3/4/6/8-bit MLX affine uint32 packing & F16/BF16 scales (`repack_max_err == 0.0`)
  2. Canonical `PLE_TIER_PROFILES` EarlyExit14 invariants and exact E2B MiB budgets
  3. `_TieredQuantizedEmbedding` `call_prefix`, `dequantize_prefix_f16` (`max_abs_diff == 0.0`), and bounds guards
  4. Permuted `per_layer_model_projection` (both `nn.Linear` BF16 and `nn.QuantizedLinear`) + `_layer_idx_mx`
     full 35-layer forward parity, EarlyExit14 parity, ANE export parity, and multimodal PLI parity (`max_abs_diff == 0.0`)
  5. End-to-end `packager.py --ple-tier-profile` -> `FastGemma4Model` auto-load round-trip
  6. Non-35-layer fallback to `_SplitQuantizedEmbedding`, `FAST_GEMMA4_PLE_TIER_PROFILE` env var, and INT8 sidecar compat
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _restore_mlx_device():
    prev = mx.default_device()
    try:
        yield
    finally:
        mx.set_default_device(prev)

from fast_gemma4.model import (
    FastGemma4Model,
    _SplitQuantizedEmbedding,
    _TieredQuantizedEmbedding,
    _permute_per_layer_model_projection,
)
from fast_gemma4.packager import (
    PLE_TIER_PROFILES,
    array_to_raw_tensor,
    dequantize_affine_u32,
    main as packager_main,
    pack_checkpoint_dir,
    quantize_affine_bits_u32,
    reload_and_dequantize_dir_cpu,
    resolve_ple_tier_profile,
    write_safetensors_dir,
)


def _write_synthetic_gemma4_ckpt(
    dst: Path,
    *,
    num_layers: int = 35,
    num_kv_shared: int = 20,
    vocab_size: int = 32,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    ple_dim: int = 64,
    head_dim: int = 32,
    n_q_heads: int = 2,
    n_kv_heads: int = 1,
    quantize_pmp: bool = False,
    seed: int = 42,
) -> Path:
    """Create a complete synthetic Gemma-4 safetensors checkpoint for CPU parity testing."""
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    first_kv_shared = num_layers - num_kv_shared
    layer_types = [
        "full_attention" if (i % 5 == 4 or i == first_kv_shared - 1 or i == num_layers - 1) else "sliding_attention"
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
            "num_attention_heads": n_q_heads,
            "num_key_value_heads": n_kv_heads,
            "num_global_key_value_heads": n_kv_heads,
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
            rng.normal(0.0, 0.08, (vocab_size, num_layers * ple_dim)).astype(np.float32), "BF16"
        ),
        f"{p}.per_layer_projection_norm.weight": array_to_raw_tensor(np.ones((ple_dim,), dtype=np.float32), "BF16"),
    }

    pmp_w = rng.normal(0.0, 0.04, (num_layers * ple_dim, hidden_size)).astype(np.float32)
    if quantize_pmp:
        qw, qs, qb = quantize_affine_bits_u32(pmp_w, bits=8, group_size=64, scale_dtype="BF16")
        tensors[f"{p}.per_layer_model_projection.weight"] = qw
        tensors[f"{p}.per_layer_model_projection.scales"] = qs
        tensors[f"{p}.per_layer_model_projection.biases"] = qb
        cfg["quantization"] = {
            "group_size": 64,
            "bits": 8,
            "mode": "affine",
            f"{p}.per_layer_model_projection": {"group_size": 64, "bits": 8},
        }
    else:
        tensors[f"{p}.per_layer_model_projection.weight"] = array_to_raw_tensor(pmp_w, "BF16")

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
            rng.normal(0.0, 0.03, (n_q_heads * head_dim, hidden_size)).astype(np.float32), "BF16"
        )
        if i < first_kv_shared:
            tensors[f"{lp}.self_attn.k_norm.weight"] = array_to_raw_tensor(np.ones((head_dim,), dtype=np.float32), "BF16")
            tensors[f"{lp}.self_attn.k_proj.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.03, (n_kv_heads * head_dim, hidden_size)).astype(np.float32), "BF16"
            )
            tensors[f"{lp}.self_attn.v_proj.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.03, (n_kv_heads * head_dim, hidden_size)).astype(np.float32), "BF16"
            )
        tensors[f"{lp}.self_attn.o_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.03, (hidden_size, n_q_heads * head_dim)).astype(np.float32), "BF16"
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


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("scale_dtype", ["BF16", "F16"])
def test_quantize_dequantize_affine_all_bits_bit_exact_vs_mlx_cpu(bits: int, scale_dtype: str) -> None:
    """Pure-CPU 2/3/4/6/8-bit affine packing matches MLX `mx.dequantize` with 0.0 max error."""
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(100 + bits)
    w = rng.normal(0.0, 0.12, (12, 128)).astype(np.float32)
    qw, qs, qb = quantize_affine_bits_u32(w, bits=bits, group_size=64, scale_dtype=scale_dtype)

    assert qs.dtype == scale_dtype and qb.dtype == scale_dtype
    cpu_deq = dequantize_affine_u32(qw, qs, qb, bits=bits, group_size=64)

    sc_mx_dtype = mx.float16 if scale_dtype == "F16" else mx.bfloat16
    # Verify bit-exact packed integers & affine values (in float32 AND rounded to runtime scale dtype)
    mlx_deq_f32 = mx.dequantize(
        mx.array(qw.array, dtype=mx.uint32),
        scales=mx.array(qs.to_float32(), dtype=mx.float32),
        biases=mx.array(qb.to_float32(), dtype=mx.float32),
        group_size=64,
        bits=bits,
        mode="affine",
    )
    mlx_deq_rt = mx.dequantize(
        mx.array(qw.array, dtype=mx.uint32),
        scales=mx.array(qs.to_float32(), dtype=sc_mx_dtype),
        biases=mx.array(qb.to_float32(), dtype=sc_mx_dtype),
        group_size=64,
        bits=bits,
        mode="affine",
    )
    cpu_deq_rt = mx.array(cpu_deq, dtype=sc_mx_dtype)
    mx.eval(mlx_deq_f32, mlx_deq_rt, cpu_deq_rt)
    assert mlx_deq_rt.dtype == sc_mx_dtype
    assert float(np.max(np.abs(cpu_deq - np.asarray(mlx_deq_f32, dtype=np.float32)))) == 0.0
    rt_tol = 4e-4 if scale_dtype == "F16" else 4.5e-3
    assert float(mx.max(mx.abs(cpu_deq_rt.astype(mx.float32) - mlx_deq_rt.astype(mx.float32)))) <= rt_tol


def test_ple_tier_profiles_invariants_and_e2b_mib_budgets_cpu() -> None:
    """All canonical 35L profiles preserve EarlyExit14 (`L0..13` contiguous) and hit exact E2B MiB targets."""
    expected_mib = {
        "balanced": 1404.0,
        "compact": 1324.0,
        "ultra": 1292.0,
        "quality": 1740.0,
        "i8_q4_q2": 1484.0,
    }
    assert set(PLE_TIER_PROFILES.keys()) == set(expected_mib.keys())
    auto_spec = resolve_ple_tier_profile("auto", num_layers=35, first_kv_shared=15, ple_dim=256)
    assert auto_spec is not None and auto_spec["profile"] == "balanced"

    for name, exp_mib in expected_mib.items():
        spec = resolve_ple_tier_profile(name, num_layers=35, first_kv_shared=15, ple_dim=256)
        assert spec is not None
        order = spec["layer_order"]
        slot_of = spec["slot_of"]
        assert order[:14] == tuple(range(14)), f"{name} broke EarlyExit14 prefix"
        assert sorted(order) == list(range(35))
        for s_i, orig_l in enumerate(order):
            assert slot_of[orig_l] == s_i
        # Verify exact MLX nn.QuantizedEmbedding resident bytes on Gemma-4-E2B (262,144 vocab x 256 ple_dim)
        tot_bytes = 0.0
        for t in spec["tiers"]:
            n_l = len(t["layers"])
            b = t["bits"]
            tot_bytes += n_l * 262144 * (256 * (b / 8.0) + (256 // 64) * 4.0)
        assert round(tot_bytes / (1024.0**2), 2) == exp_mib

    # Non-35-layer models (e.g. E4B 42L, 12B, 31B, tiny 4L) cleanly return None
    assert resolve_ple_tier_profile("balanced", num_layers=42, first_kv_shared=24, ple_dim=256) is None
    assert resolve_ple_tier_profile("auto", num_layers=4, first_kv_shared=2, ple_dim=64) is None
    with pytest.raises(ValueError, match="Unsupported ple_tier_profile"):
        resolve_ple_tier_profile("nonexistent_profile", num_layers=35, first_kv_shared=15, ple_dim=256)


@pytest.mark.parametrize("profile", ["balanced", "compact"])
def test_tiered_embedding_early14_prefix_bit_exact_and_guard_cpu(profile: str) -> None:
    """`call_prefix` and `dequantize_prefix_f16` on `L0..13` are bit-exact (`0.0`) and guard permuted bounds."""
    mx.set_default_device(mx.cpu)
    V, num_layers, ple_dim = 24, 35, 64
    spec = resolve_ple_tier_profile(profile, num_layers=num_layers, first_kv_shared=15, ple_dim=ple_dim)
    assert spec is not None

    rng = np.random.default_rng(123)
    w_full = mx.array(rng.normal(0.0, 0.1, (V, num_layers, ple_dim)).astype(np.float32), dtype=mx.float16)
    tiers: list[nn.QuantizedEmbedding] = []
    for t in spec["tiers"]:
        cols = len(t["layers"]) * ple_dim
        sub = w_full[:, mx.array(list(t["layers"]), dtype=mx.int32), :].reshape(V, cols)
        wq, sc, bi = mx.quantize(sub, group_size=64, bits=t["bits"], mode="affine")
        emb = nn.QuantizedEmbedding(V, cols, group_size=64, bits=t["bits"], mode="affine")
        emb.weight, emb.scales, emb.biases = wq, sc, bi
        tiers.append(emb)

    tiered = _TieredQuantizedEmbedding(
        tiers,
        layer_order=spec["layer_order"],
        ple_dim=ple_dim,
        out_dtype=mx.bfloat16,
        profile=profile,
        tier_names=[t["name"] for t in spec["tiers"]],
    )
    toks = mx.array([[0, 5, 11, 23]], dtype=mx.int32)
    full = tiered(toks)
    n_ee_cols = 14 * ple_dim
    pref = tiered.call_prefix(toks, n_ee_cols)
    scale = mx.array(ple_dim**0.5, dtype=mx.bfloat16)
    f16_pref = tiered.dequantize_prefix_f16(n_ee_cols, scale)
    full_all = tiered(mx.arange(V, dtype=mx.int32))
    mx.eval(full, pref, f16_pref, full_all)

    assert full.dtype == mx.bfloat16 and pref.dtype == mx.bfloat16 and f16_pref.dtype == mx.float16
    assert full.shape == (1, 4, num_layers * ple_dim)
    assert pref.shape == (1, 4, n_ee_cols)
    assert f16_pref.shape == (V, n_ee_cols)
    assert float(mx.max(mx.abs(full[..., :n_ee_cols] - pref))) == 0.0

    # Compare FP16 ANE table directly against head dequantized in FP16 * scale
    ref_head_f16 = (
        mx.dequantize(
            tiered.head.weight,
            tiered.head.scales,
            tiered.head.biases,
            group_size=64,
            bits=tiered.head.bits,
            mode="affine",
        )[:, :n_ee_cols]
        * scale.astype(mx.float16)
    ).astype(mx.float16)
    mx.eval(ref_head_f16)
    assert float(mx.max(mx.abs(f16_pref - ref_head_f16))) == 0.0

    # Guard: requesting beyond unpermuted prefix (L0..13) must raise ValueError
    with pytest.raises(ValueError, match="beyond unpermuted prefix"):
        tiered.call_prefix(toks, 15 * ple_dim)
    with pytest.raises(ValueError, match="beyond unpermuted prefix"):
        tiered.dequantize_prefix_f16(15 * ple_dim, scale)


@pytest.mark.parametrize("quantize_pmp", [False, True])
def test_permute_per_layer_model_projection_linear_and_qlinear_exact_cpu(quantize_pmp: bool) -> None:
    """Row-permuting `per_layer_model_projection` (`nn.Linear` & `nn.QuantizedLinear`) is bit-exact (`0.0`)."""
    mx.set_default_device(mx.cpu)
    num_layers, ple_dim, hidden = 35, 64, 128
    spec = resolve_ple_tier_profile("balanced", num_layers=num_layers, first_kv_shared=15, ple_dim=ple_dim)
    assert spec is not None
    order = spec["layer_order"]
    slot_of = spec["slot_of"]

    rng = np.random.default_rng(999 if quantize_pmp else 888)
    w_bf16 = mx.array(rng.normal(0.0, 0.05, (num_layers * ple_dim, hidden)).astype(np.float32), dtype=mx.bfloat16)
    x = mx.array(rng.normal(0.0, 0.5, (2, 5, hidden)).astype(np.float32), dtype=mx.bfloat16)

    if quantize_pmp:
        lin_ref = nn.Linear(hidden, num_layers * ple_dim, bias=False)
        lin_ref.weight = w_bf16
        pmp_ref = nn.QuantizedLinear.from_linear(lin_ref, group_size=64, bits=8, mode="affine")
        pmp_perm = nn.QuantizedLinear(hidden, num_layers * ple_dim, bias=False, group_size=64, bits=8, mode="affine")
        pmp_perm.weight = mx.array(pmp_ref.weight)
        pmp_perm.scales = mx.array(pmp_ref.scales)
        pmp_perm.biases = mx.array(pmp_ref.biases)
    else:
        pmp_ref = nn.Linear(hidden, num_layers * ple_dim, bias=False)
        pmp_ref.weight = w_bf16
        pmp_perm = nn.Linear(hidden, num_layers * ple_dim, bias=False)
        pmp_perm.weight = mx.array(w_bf16)

    _permute_per_layer_model_projection(pmp_perm, order, ple_dim)
    y_ref = pmp_ref(x).reshape(2, 5, num_layers, ple_dim)
    y_perm = pmp_perm(x).reshape(2, 5, num_layers, ple_dim)
    mx.eval(y_ref, y_perm)

    for orig_l in range(num_layers):
        diff = float(mx.max(mx.abs(y_perm[:, :, slot_of[orig_l], :] - y_ref[:, :, orig_l, :])))
        assert diff == 0.0, f"Layer {orig_l} (slot {slot_of[orig_l]}) mismatch: {diff}"
    # EarlyExit14 prefix rows 0..13 must be bit-identical in place
    assert float(mx.max(mx.abs(y_perm[:, :, :14, :] - y_ref[:, :, :14, :]))) == 0.0


@pytest.mark.parametrize("quantize_pmp", [False, True])
@pytest.mark.parametrize("profile", ["balanced", "compact"])
def test_full_35layer_model_zero_copy_slot_permutation_parity_cpu(
    tmp_path: Path, quantize_pmp: bool, profile: str
) -> None:
    """Full 35L Gemma-4 forward, EarlyExit14, ANE export, and multimodal PLI match unpermuted reference (`0.0`)."""
    mx.set_default_device(mx.cpu)
    ckpt = _write_synthetic_gemma4_ckpt(tmp_path / f"ckpt_{profile}_{int(quantize_pmp)}", quantize_pmp=quantize_pmp)

    # Load tiered model (permuted slots via _layer_idx_mx + permuted per_layer_model_projection)
    m_tier = FastGemma4Model(
        model_dir=ckpt,
        ple_mmap=False,
        ple_tier_profile=profile,
        use_mpp=False,
        lm_head_mode="bf16_mpp",
        use_fused_softcap_argmax=False,
    )
    assert isinstance(m_tier.embed_tokens_per_layer, _TieredQuantizedEmbedding)
    assert m_tier.ple_tier_profile == profile
    etpl_tier = m_tier.embed_tokens_per_layer
    slot_of = etpl_tier.slot_of
    for i in range(14):
        assert int(m_tier._layer_idx_mx[i].item()) == i
    assert any(int(m_tier._layer_idx_mx[i].item()) != i for i in range(14, 35))

    # Build exact unpermuted reference model sharing the IDENTICAL dequantized PLE values in canonical layer order 0..34
    m_ref = FastGemma4Model(
        model_dir=ckpt,
        ple_mmap=False,
        ple_tier_profile="off",
        use_mpp=False,
        lm_head_mode="bf16_mpp",
        use_fused_softcap_argmax=False,
    )
    all_rows_perm = etpl_tier(mx.arange(32, dtype=mx.int32)).reshape(32, 35, 64)
    all_rows_unperm = mx.stack([all_rows_perm[:, slot_of[orig_l], :] for orig_l in range(35)], axis=1).reshape(32, 35 * 64)
    mx.eval(all_rows_unperm)
    ref_etpl = nn.Embedding(32, 35 * 64)
    ref_etpl.weight = all_rows_unperm
    m_ref.embed_tokens_per_layer = ref_etpl

    toks = mx.array([[1, 7, 13, 21, 3, 9]], dtype=mx.int32)

    # 1. _compute_embed_and_pli slot-by-slot parity (0.0)
    h_t, pli_t = m_tier._compute_embed_and_pli(toks)
    h_r, pli_r = m_ref._compute_embed_and_pli(toks)
    mx.eval(h_t, pli_t, h_r, pli_r)
    assert pli_t is not None and pli_r is not None
    assert float(mx.max(mx.abs(h_t - h_r))) == 0.0
    for i in range(35):
        assert float(mx.max(mx.abs(pli_t[:, :, slot_of[i], :] - pli_r[:, :, i, :]))) == 0.0

    # 2. _compute_embed_and_pli_early14 bit-exact parity (0.0)
    h14_t, pli14_t = m_tier._compute_embed_and_pli_early14(toks)
    h14_r, pli14_r = m_ref._compute_embed_and_pli_early14(toks)
    mx.eval(h14_t, pli14_t, h14_r, pli14_r)
    assert pli14_t is not None and pli14_r is not None
    assert float(mx.max(mx.abs(h14_t - h14_r))) == 0.0
    assert float(mx.max(mx.abs(pli14_t - pli14_r))) == 0.0

    # 3. Multimodal _compute_pli_from_embeds parity (both early14=False and early14=True)
    mm_emb = h_t
    pli_mm_t = m_tier._compute_pli_from_embeds(mm_emb, toks, early14=False)
    pli_mm_r = m_ref._compute_pli_from_embeds(mm_emb, toks, early14=False)
    pli_mm14_t = m_tier._compute_pli_from_embeds(mm_emb, toks, early14=True)
    pli_mm14_r = m_ref._compute_pli_from_embeds(mm_emb, toks, early14=True)
    mx.eval(pli_mm_t, pli_mm_r, pli_mm14_t, pli_mm14_r)
    assert pli_mm_t is not None and pli_mm_r is not None and pli_mm14_t is not None and pli_mm14_r is not None
    assert float(mx.max(mx.abs(pli_mm14_t - pli_mm14_r))) == 0.0
    for i in range(35):
        assert float(mx.max(mx.abs(pli_mm_t[:, :, slot_of[i], :] - pli_mm_r[:, :, i, :]))) == 0.0

    # 4. ANE export (`build_cpu_ane_embed_tables` and `export_early14_f16`) bit-exact parity
    _, w_pli14_t = m_tier.build_cpu_ane_embed_tables()
    _, w_pli14_r = m_ref.build_cpu_ane_embed_tables()
    assert w_pli14_t.shape == w_pli14_r.shape == (32, 14 * 64)
    # Note: w_pli14_t dequantizes directly in FP16 before scaling, while ref went through BF16 Embedding;
    # compare exact Early14 projection matrix export (must be bit-exact 0.0!)
    npz_t = m_tier.export_early14_f16(tmp_path / f"ane_t_{profile}_{int(quantize_pmp)}.npz")
    npz_r = m_ref.export_early14_f16(tmp_path / f"ane_r_{profile}_{int(quantize_pmp)}.npz")
    with np.load(npz_t) as dt, np.load(npz_r) as dr:
        assert float(np.max(np.abs(dt["per_layer_model_proj_w"] - dr["per_layer_model_proj_w"]))) == 0.0

    # 5. Full 35-layer `forward_step_ragged` logits parity (`max_abs_diff == 0.0`)
    pref_t = m_tier.prefill_prefix([])
    pref_r = m_ref.prefill_prefix([])
    c_t = m_tier.make_batch_cache(pref_t, batch_size=1, doc_cap_full=32, swa_ring_cap=32)
    c_r = m_ref.make_batch_cache(pref_r, batch_size=1, doc_cap_full=32, swa_ring_cap=32)
    lg_t = m_tier.forward_step_ragged(toks, c_t, mx.zeros((1,), dtype=mx.int32), apply_softcap=True)
    lg_r = m_ref.forward_step_ragged(toks, c_r, mx.zeros((1,), dtype=mx.int32), apply_softcap=True)
    mx.eval(lg_t, lg_r)
    assert float(mx.max(mx.abs(lg_t - lg_r))) == 0.0


def test_packager_tiered_ple_roundtrip_and_non35_fallback_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`packager.py --ple-tier-profile` packs 35L tiered PLE, auto-loads cleanly, and falls back on non-35L."""
    mx.set_default_device(mx.cpu)

    # A. 35-layer Gemma-4-E2B synthetic checkpoint -> 3-tier packager round-trip
    src35 = _write_synthetic_gemma4_ckpt(tmp_path / "src35", num_layers=35, num_kv_shared=20, ple_dim=64)
    dst35 = tmp_path / "dst35_compact"
    rc = packager_main([str(src35), str(dst35), "--no-vocab-remap", "--ple-tier-profile", "compact"])
    assert rc == 0

    deq, raw, cfg = reload_and_dequantize_dir_cpu(dst35)
    assert "ple_tiered" in cfg and cfg["ple_tiered"]["profile"] == "compact"
    assert cfg["ple_tiered"]["layer_order"][:14] == list(range(14))
    assert cfg["ple_tiered"]["scale_dtype"] == "float16"
    for t_name in ("head", "mid", "tail"):
        k_w = f"language_model.model.embed_tokens_per_layer_{t_name}.weight"
        k_s = f"language_model.model.embed_tokens_per_layer_{t_name}.scales"
        assert k_w in raw and k_w in deq
        assert raw[k_s].dtype == "F16"
    assert "language_model.model.embed_tokens_per_layer.weight" not in raw

    # Auto-load pre-packed tiered checkpoint with zero extra flags
    m_loaded = FastGemma4Model(model_dir=dst35, ple_mmap=False, use_mpp=False, use_fused_softcap_argmax=False)
    assert isinstance(m_loaded.embed_tokens_per_layer, _TieredQuantizedEmbedding)
    assert m_loaded.ple_tier_profile == "compact"
    assert [int(t.bits) for t in m_loaded.embed_tokens_per_layer.tiers] == [6, 4, 2]
    assert all(t.scales.dtype == mx.float16 for t in m_loaded.embed_tokens_per_layer.tiers)
    pref = m_loaded.prefill_prefix([])
    cache = m_loaded.make_batch_cache(pref, batch_size=1, doc_cap_full=32, swa_ring_cap=32)
    lg = m_loaded.forward_step_ragged(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache, mx.zeros((1,), dtype=mx.int32))
    mx.eval(lg)
    assert lg.shape == (1, 4, 32)

    # B. Non-35-layer checkpoint (4 layers, first_kv_shared=2) cleanly falls back to fs-ih24 split PLE
    src4 = _write_synthetic_gemma4_ckpt(tmp_path / "src4", num_layers=4, num_kv_shared=2, ple_dim=64)
    dst4 = tmp_path / "dst4_fallback"
    rep4 = pack_checkpoint_dir(src4, dst4, vocab_out=None, ple_tier_profile="balanced")
    assert rep4.ple_tiered_meta is None
    cfg4 = json.loads((dst4 / "config.json").read_text(encoding="utf-8"))
    assert "ple_tiered" not in cfg4 and cfg4["ple_split"]["split_layer"] == 2 and cfg4["ple_split"]["tail_bits"] == 4

    # Runtime non-35L fallback also uses _SplitQuantizedEmbedding with identity _layer_idx_mx
    m4_rt = FastGemma4Model(model_dir=src4, ple_mmap=False, ple_tier_profile="auto", use_mpp=False, use_fused_softcap_argmax=False)
    assert isinstance(m4_rt.embed_tokens_per_layer, _SplitQuantizedEmbedding)
    assert [int(x.item()) for x in m4_rt._layer_idx_mx] == [0, 1, 2, 3]

    # C. Env var FAST_GEMMA4_PLE_TIER_PROFILE + explicit override + INT8 sidecar backward compat
    monkeypatch.setenv("FAST_GEMMA4_PLE_TIER_PROFILE", "ultra")
    m_env = FastGemma4Model(model_dir=src35, ple_mmap=False, use_mpp=False, use_fused_softcap_argmax=False)
    assert isinstance(m_env.embed_tokens_per_layer, _TieredQuantizedEmbedding)
    assert m_env.ple_tier_profile == "ultra"

    m_off = FastGemma4Model(model_dir=src35, ple_mmap=False, ple_tier_profile="off", use_mpp=False, use_fused_softcap_argmax=False)
    assert not isinstance(m_off.embed_tokens_per_layer, _TieredQuantizedEmbedding)
    assert m_off.ple_tier_profile is None

    # Pre-packed INT8 sidecar stays active when ple_mmap=True even with env var set
    dst_sc = tmp_path / "dst35_sidecar"
    pack_checkpoint_dir(src35, dst_sc, vocab_out=None, ple_sidecar_int8=True)
    m_sc = FastGemma4Model(model_dir=dst_sc, ple_mmap=True, use_mpp=False, use_fused_softcap_argmax=False)
    assert m_sc.ple_mmap_enabled is True
    assert m_sc.embed_tokens_per_layer is None
    assert [int(x.item()) for x in m_sc._layer_idx_mx] == list(range(35))
