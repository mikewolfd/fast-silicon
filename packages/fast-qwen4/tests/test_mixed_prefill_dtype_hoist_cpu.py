"""CPU-only regression tests for BUG-2: BF16 scale defaults, FP32 upcast guard & hoisted split syncs."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4.model import Gemma4SwitchGLU, _SwitchProj
import fast_gemma4.model as g4_model_mod
from fast_qwen3.packager import (
    _quantize_affine_safe_scale,
    pack_qwen3_hutchinson_kkt_checkpoint,
)
from fast_qwen4._checkpoint import _build_mixed_expert_proj, _replace
from fast_qwen4.model import Qwen4Config, _ExpertProjection, _SwitchGLU
import fast_qwen4.model as q4_model_mod
from fast_qwen4.packager import _slice_or_quantize_experts, pack_mixed_bit_checkpoint
from fast_shared.moe_qmv_metal import (
    compute_mixed_prefill_split,
    gather_qmm_mixed_prefill,
)


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", "1")
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _cosine(a: mx.array | np.ndarray, b: mx.array | np.ndarray) -> float:
    af = np.asarray(a.astype(mx.float32) if isinstance(a, mx.array) else a, dtype=np.float64).ravel()
    bf = np.asarray(b.astype(mx.float32) if isinstance(b, mx.array) else b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def test_qwen4_and_qwen3_packagers_default_bf16_scales_and_honest_rtn_metadata(tmp_path: Path) -> None:
    """Verify BUG-2 packager scale_dtype defaults (BF16 for bits<=4, FP16 for bits>=6) & honest RTN metadata."""
    rng = np.random.default_rng(20261209)

    # 1. Qwen4 `_slice_or_quantize_experts` default & auto behavior
    w_exp = mx.array((rng.standard_normal((4, 64, 64)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    proj = {"weight": w_exp, "spec": None}
    idx = np.array([0, 1], dtype=np.int32)
    (_, s3_def, b3_def), _ = _slice_or_quantize_experts(proj, idx, target_bits=3)
    (_, s4_auto, b4_auto), _ = _slice_or_quantize_experts(proj, idx, target_bits=4, scale_dtype="auto")
    (_, s6_auto, b6_auto), _ = _slice_or_quantize_experts(proj, idx, target_bits=6, scale_dtype="auto")
    assert s3_def.dtype == mx.bfloat16 and b3_def.dtype == mx.bfloat16
    assert s4_auto.dtype == mx.bfloat16 and b4_auto.dtype == mx.bfloat16
    assert s6_auto.dtype == mx.float16 and b6_auto.dtype == mx.float16

    # 2. Qwen4 `pack_mixed_bit_checkpoint` emits BF16 scales/biases by default
    src_q4 = tmp_path / "qwen4_src"
    dst_q4 = tmp_path / "qwen4_dst"
    src_q4.mkdir()
    h, inter, e_cnt = 64, 64, 4
    q4_cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": h,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "intermediate_size": inter,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": inter,
        "num_experts": e_cnt,
        "num_experts_per_tok": 2,
        "vocab_size": 32,
    }
    (src_q4 / "config.json").write_text(json.dumps(q4_cfg), encoding="utf-8")
    q4_tensors = {
        "model.embed_tokens.weight": mx.array((rng.standard_normal((32, h)) * 0.05).astype(np.float32), dtype=mx.bfloat16),
        "model.layers.0.mlp.gate.weight": mx.array((rng.standard_normal((e_cnt, h)) * 0.05).astype(np.float32), dtype=mx.bfloat16),
        "model.layers.0.mlp.switch_mlp.gate_up_proj.weight": mx.array(
            (rng.standard_normal((e_cnt, 2 * inter, h)) * 0.05).astype(np.float32), dtype=mx.bfloat16
        ),
        "model.layers.0.mlp.switch_mlp.down_proj.weight": mx.array(
            (rng.standard_normal((e_cnt, h, inter)) * 0.05).astype(np.float32), dtype=mx.bfloat16
        ),
    }
    mx.save_safetensors(str(src_q4 / "model.safetensors"), q4_tensors)
    pack_mixed_bit_checkpoint(
        src_q4,
        dst_q4,
        n_hot_per_layer=[2],
        permutations=[list(range(e_cnt))],
        device="cpu",
    )
    out_cfg = json.loads((dst_q4 / "config.json").read_text(encoding="utf-8"))
    out_man = json.loads((dst_q4 / "expert_permutation.json").read_text(encoding="utf-8"))
    assert out_cfg["mixed_bit_experts"]["scale_dtype"] == "bfloat16"
    assert out_man["scale_dtype"] == "bfloat16"
    packed_shards = sorted(dst_q4.glob("*.safetensors"))
    assert packed_shards
    loaded_q4: dict[str, mx.array] = {}
    for sp in packed_shards:
        loaded_q4.update(mx.load(str(sp)))  # type: ignore[arg-type]
    for k, arr in loaded_q4.items():
        if k.endswith((".scales", ".biases")):
            assert arr.dtype == mx.bfloat16, f"Expected BF16 scale/bias on {k}, got {arr.dtype}"

    # 3. Qwen3 `_quantize_affine_safe_scale` & `pack_qwen3_hutchinson_kkt_checkpoint`
    w_q3 = mx.array((rng.standard_normal((64, 64)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    _, s3_q3, b3_q3, dt3 = _quantize_affine_safe_scale(w_q3, bits=3)
    _, s4_q3, b4_q3, dt4 = _quantize_affine_safe_scale(w_q3, bits=4, scale_dtype="auto")
    _, s6_q3, b6_q3, dt6 = _quantize_affine_safe_scale(w_q3, bits=6, scale_dtype="auto")
    assert dt3 == "bfloat16" and s3_q3.dtype == mx.bfloat16 and b3_q3.dtype == mx.bfloat16
    assert dt4 == "bfloat16" and s4_q3.dtype == mx.bfloat16 and b4_q3.dtype == mx.bfloat16
    assert dt6 == "float16" and s6_q3.dtype == mx.float16 and b6_q3.dtype == mx.float16

    src_q3 = tmp_path / "qwen3_src"
    dst_q3 = tmp_path / "qwen3_dst"
    src_q3.mkdir()
    (src_q3 / "config.json").write_text(json.dumps({"hidden_size": 64, "num_hidden_layers": 2}), encoding="utf-8")
    q3_tensors = {
        "model.embed_tokens.weight": mx.array((rng.standard_normal((16, 64)) * 0.05).astype(np.float32), dtype=mx.bfloat16),
    }
    for li in range(2):
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            q3_tensors[f"model.layers.{li}.mlp.{proj_name}.weight"] = mx.array(
                (rng.standard_normal((64, 64)) * 0.05).astype(np.float32), dtype=mx.bfloat16
            )
    mx.save_safetensors(str(src_q3 / "model.safetensors"), q3_tensors)
    kkt_json = tmp_path / "kkt.json"
    kkt_json.write_text(json.dumps({"kkt_allocation": {"layers_4b": [0]}}), encoding="utf-8")

    # Backwards-compatible CLI kwarg `gptq_damp_ratio=0.20` is accepted without error,
    # while metadata honestly marks `quant_method: "rtn"` instead of claiming GPTQ ran.
    report = pack_qwen3_hutchinson_kkt_checkpoint(
        src_q3,
        dst_q3,
        kkt_json=kkt_json,
        gptq_damp_ratio=0.20,
        device="cpu",
    )
    assert report.scale_dtype == "bfloat16"
    assert report.quant_method == "rtn"
    assert "gptq_damp_ratio" not in report.to_dict()
    assert report.to_dict()["quant_method"] == "rtn"

    q3_out_cfg = json.loads((dst_q3 / "config.json").read_text(encoding="utf-8"))
    pack_meta = q3_out_cfg["fast_silicon_kkt_pack"]
    assert pack_meta["quant_method"] == "rtn"
    assert pack_meta["scale_dtype"] == "bfloat16"
    assert "gptq_damp_ratio" not in pack_meta

    packed_q3 = mx.load(str(dst_q3 / "model.safetensors"))
    assert isinstance(packed_q3, dict)
    for k, arr in packed_q3.items():
        if k.endswith((".scales", ".biases")):
            assert arr.dtype == mx.bfloat16, f"Expected BF16 scale/bias on {k}, got {arr.dtype}"


def test_checkpoint_and_gather_qmm_guard_legacy_fp16_scales_against_fp32_upcast() -> None:
    """Legacy FP16 scales with BF16 activations MUST cast cleanly and never silently promote to FP32."""
    rng = np.random.default_rng(77)
    e_cnt, out_dim, in_dim = 4, 64, 64
    w_fp16 = mx.array((rng.standard_normal((e_cnt, out_dim, in_dim)) * 0.05).astype(np.float32), dtype=mx.float16)
    wq4, sq4_fp16, bq4_fp16 = mx.quantize(w_fp16[:2], group_size=64, bits=4, mode="affine")
    wq3, sq3_fp16, bq3_fp16 = mx.quantize(w_fp16[2:], group_size=64, bits=3, mode="affine")
    mx.eval(wq4, sq4_fp16, bq4_fp16, wq3, sq3_fp16, bq3_fp16)
    assert sq4_fp16.dtype == mx.float16 and sq3_fp16.dtype == mx.float16

    # 1. `_build_mixed_expert_proj` casts legacy FP16 scales/biases to BF16 on load
    proj_q3 = _build_mixed_expert_proj(
        {"weight": wq3, "scales": sq3_fp16, "biases": bq3_fp16},
        "layers.0.mlp.switch_mlp.down_proj_q3",
        expected_experts=2,
        out_dim=out_dim,
        in_dim=in_dim,
        expected_bits=3,
    )
    assert proj_q3.scales.dtype == mx.bfloat16
    assert proj_q3.biases.dtype == mx.bfloat16

    # 2. `_replace` casts legacy FP16 scales/biases to BF16 for uniform <=4b `_ExpertProjection`
    wq4_all, sq4_all_fp16, bq4_all_fp16 = mx.quantize(w_fp16, group_size=64, bits=4, mode="affine")
    cfg = Qwen4Config(
        hidden_size=in_dim,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        moe_intermediate_size=out_dim,
        num_experts=e_cnt,
        num_experts_per_tok=2,
    )
    ep = _ExpertProjection(e_cnt, out_dim, in_dim)
    rep = _replace(
        cfg,
        ep,
        {"weight": wq4_all, "scales": sq4_all_fp16, "biases": bq4_all_fp16},
        "layers.0.mlp.switch_mlp.down_proj",
    )
    assert rep.scales.dtype == mx.bfloat16
    assert rep.biases.dtype == mx.bfloat16

    # 3. `gather_qmm_mixed_prefill` keeps BF16 output even if caller passes raw FP16 scales directly
    x_bf16 = mx.array((rng.standard_normal((6, in_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    hot_fp16 = (wq4, sq4_fp16, bq4_fp16)
    cold_fp16 = (wq3, sq3_fp16, bq3_fp16)
    hot_bf16 = (wq4, sq4_fp16.astype(mx.bfloat16), bq4_fp16.astype(mx.bfloat16))
    cold_bf16 = (wq3, sq3_fp16.astype(mx.bfloat16), bq3_fp16.astype(mx.bfloat16))

    for rhs_vals, n_hot in (
        ([0, 0, 1, 2, 2, 3], 2),  # mixed hot + cold
        ([2, 2, 3, 3], 2),  # all cold (split == 0)
        ([0, 0, 1, 1], 2),  # all hot (split == m_tasks)
        ([0, 1, 0, 1], 0),  # n_hot <= 0
        ([0, 1, 0, 1], 2),  # n_hot >= num_experts (with num_experts=2)
    ):
        rhs = mx.array(rhs_vals, dtype=mx.uint32)
        lhs = mx.arange(len(rhs_vals), dtype=mx.uint32) % 6
        eff_e = 2 if n_hot == 0 or (rhs_vals == [0, 1, 0, 1] and n_hot == 2) else e_cnt
        y_guarded = gather_qmm_mixed_prefill(
            x_bf16,
            rhs,
            lhs,
            hot_tuple=hot_fp16,
            cold_tuple=cold_fp16,
            n_hot=n_hot,
            num_experts=eff_e,
            n_dim=out_dim,
        )
        y_ref = gather_qmm_mixed_prefill(
            x_bf16,
            rhs,
            lhs,
            hot_tuple=hot_bf16,
            cold_tuple=cold_bf16,
            n_hot=n_hot,
            num_experts=eff_e,
            n_dim=out_dim,
        )
        mx.eval(y_guarded, y_ref)
        assert y_guarded.dtype == mx.bfloat16
        assert _cosine(y_guarded, y_ref) > 0.9999


def test_qwen4_switch_glu_forward_sorted_bf16_and_single_hoisted_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assert `_SwitchGLU.forward_sorted(x_bf16, experts).dtype == mx.bfloat16` & 1 split call/layer."""
    rng = np.random.default_rng(101)
    e_cnt, n_hot, h_dim, i_dim = 4, 2, 64, 64
    w_gu = mx.array((rng.standard_normal((e_cnt, 2 * i_dim, h_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    w_dn = mx.array((rng.standard_normal((e_cnt, h_dim, i_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)

    def _mk_ep(w: mx.array, bits: int, scale_dt: mx.Dtype) -> _ExpertProjection:
        wq, sq, bq = mx.quantize(w.astype(scale_dt), group_size=64, bits=bits, mode="affine")
        ep = _ExpertProjection(int(w.shape[0]), int(w.shape[1]), int(w.shape[2]))
        ep.spec = {"group_size": 64, "bits": bits, "mode": "affine"}
        ep.weight, ep.scales, ep.biases = wq, sq, bq
        return ep

    sw_cfg = Qwen4Config(
        hidden_size=h_dim,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        moe_intermediate_size=i_dim,
        num_experts=e_cnt,
        num_experts_per_tok=2,
    )
    sw = _SwitchGLU(sw_cfg)
    # Deliberately give cold Q3 experts legacy FP16 scales to verify end-to-end BF16 preservation!
    sw.configure_mixed_bit(
        n_hot=n_hot,
        num_experts=e_cnt,
        gate_up_proj_q4=_mk_ep(w_gu[:n_hot], 4, mx.bfloat16),
        gate_up_proj_q3=_mk_ep(w_gu[n_hot:], 3, mx.float16),
        down_proj_q4=_mk_ep(w_dn[:n_hot], 4, mx.bfloat16),
        down_proj_q3=_mk_ep(w_dn[n_hot:], 3, mx.float16),
    )

    split_calls = 0
    seen_splits: list[int | None] = []
    orig_split = compute_mixed_prefill_split
    orig_gmm = gather_qmm_mixed_prefill

    def _spy_split(rhs_sorted: mx.array, n_hot_arg: int) -> int:
        nonlocal split_calls
        split_calls += 1
        return orig_split(rhs_sorted, n_hot_arg)

    def _spy_gmm(*args: Any, **kwargs: Any) -> mx.array:
        seen_splits.append(kwargs.get("split"))
        return orig_gmm(*args, **kwargs)

    monkeypatch.setattr(q4_model_mod, "compute_mixed_prefill_split", _spy_split)
    monkeypatch.setattr(q4_model_mod, "gather_qmm_mixed_prefill", _spy_gmm)

    x_bf16 = mx.array((rng.standard_normal((6, h_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    experts = mx.array([[0, 2], [1, 3], [2, 0], [3, 1], [0, 3], [1, 2]], dtype=mx.uint32)

    down, inv_order = sw.forward_sorted(x_bf16, experts)
    mx.eval(down, inv_order)

    assert down.dtype == mx.bfloat16, f"Expected BF16 forward_sorted output, got {down.dtype}"
    assert split_calls == 1, f"Expected compute_mixed_prefill_split called ONCE per layer, got {split_calls}"
    assert len(seen_splits) == 2 and seen_splits[0] is not None and seen_splits[0] == seen_splits[1]

    # Verify accuracy against dense FP32 SwiGLU reference
    y_unsorted = down[inv_order].reshape(6, 2, h_dim)
    x_f32 = np.asarray(x_bf16.astype(mx.float32))
    w_gu_f32 = np.asarray(w_gu.astype(mx.float32))
    w_dn_f32 = np.asarray(w_dn.astype(mx.float32))
    exp_np = np.asarray(experts)
    ref = np.zeros((6, 2, h_dim), dtype=np.float32)
    for t in range(6):
        for k in range(2):
            e = int(exp_np[t, k])
            gu_v = w_gu_f32[e] @ x_f32[t]
            g_v, u_v = gu_v[:i_dim], gu_v[i_dim:]
            mid_v = (g_v / (1.0 + np.exp(-g_v))) * u_v
            ref[t, k] = w_dn_f32[e] @ mid_v
    assert _cosine(y_unsorted, ref) > 0.96


def test_gemma4_switch_glu_mixed_tokens_bf16_and_single_hoisted_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assert `Gemma4SwitchGLU._forward_mixed_tokens` keeps BF16 and hoists 1 split call per layer."""
    rng = np.random.default_rng(202)
    e_cnt, n_hot, h_dim, i_dim = 4, 2, 64, 64
    w_gu = mx.array((rng.standard_normal((e_cnt, 2 * i_dim, h_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    w_dn = mx.array((rng.standard_normal((e_cnt, h_dim, i_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)

    def _mk_sp(w: mx.array, bits: int, scale_dt: mx.Dtype) -> _SwitchProj:
        wq, sq, bq = mx.quantize(w.astype(scale_dt), group_size=64, bits=bits, mode="affine")
        return _SwitchProj(wq, sq, bq, group_size=64, bits=bits, mode="affine")

    g4_sw = Gemma4SwitchGLU(
        n_hot=n_hot,
        num_experts=e_cnt,
        gate_up_proj_q4=_mk_sp(w_gu[:n_hot], 4, mx.bfloat16),
        gate_up_proj_q3=_mk_sp(w_gu[n_hot:], 3, mx.float16),
        down_proj_q4=_mk_sp(w_dn[:n_hot], 4, mx.bfloat16),
        down_proj_q3=_mk_sp(w_dn[n_hot:], 3, mx.float16),
    )

    split_calls = 0
    seen_splits: list[int | None] = []
    orig_split = compute_mixed_prefill_split
    orig_gmm = gather_qmm_mixed_prefill

    def _spy_split(rhs_sorted: mx.array, n_hot_arg: int) -> int:
        nonlocal split_calls
        split_calls += 1
        return orig_split(rhs_sorted, n_hot_arg)

    def _spy_gmm(*args: Any, **kwargs: Any) -> mx.array:
        seen_splits.append(kwargs.get("split"))
        return orig_gmm(*args, **kwargs)

    monkeypatch.setattr(g4_model_mod, "compute_mixed_prefill_split", _spy_split)
    monkeypatch.setattr(g4_model_mod, "gather_qmm_mixed_prefill", _spy_gmm)

    x_bf16 = mx.array((rng.standard_normal((6, h_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    top_k_idx = mx.array([[0, 2], [1, 3], [2, 0], [3, 1], [0, 3], [1, 2]], dtype=mx.uint32)
    top_k_w = mx.array([[0.6, 0.4]] * 6, dtype=mx.float32)

    out = g4_sw._forward_mixed_tokens(x_bf16, top_k_idx, top_k_w, singleton=True)
    mx.eval(out)

    assert out.dtype == mx.bfloat16, f"Expected BF16 Gemma4 mixed output, got {out.dtype}"
    assert split_calls == 1, f"Expected compute_mixed_prefill_split called ONCE per layer, got {split_calls}"
    assert len(seen_splits) == 2 and seen_splits[0] is not None and seen_splits[0] == seen_splits[1]

    # Compare against dense FP32 GeGLU reference (CPU mx.gather_mm requires float32)
    ref_sw = Gemma4SwitchGLU(
        _SwitchProj(w_gu.astype(mx.float32)), _SwitchProj(w_dn.astype(mx.float32))
    )
    ref_out = ref_sw(x_bf16.astype(mx.float32), top_k_idx, top_k_w)
    mx.eval(ref_out)
    assert _cosine(out, ref_out) > 0.96
