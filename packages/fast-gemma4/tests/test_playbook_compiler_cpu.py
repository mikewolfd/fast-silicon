"""Pure-CPU unit tests for `fast_gemma4.playbook_compiler` (`fs-6d0m`).

Runs 100% on CPU (`mx.cpu`) with synthetic tiny Gemma-4 models — zero multi-GB weights,
zero GPU memory, and zero `/tmp/m4_gpu_validation.lock` usage.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_gemma4.playbook_compiler import (
    DEFAULT_KV_SHARED_TARGET_KEYS,
    PlaybookAdapterBundle,
    PlaybookAdapterRuntimeGate,
    PlaybookCompileConfig,
    PlaybookLoRALinear,
    _forward_gemma4_layer_diff,
    _run_frozen_prefix,
    clamp_lora_delta_rms,
    compile_playbook_adapter,
    compute_lora_delta_rms,
    compute_module_nullspace_projector,
    project_lora_a_nullspace,
    resolve_kv_shared_layer_range,
    verify_nullspace_leak,
)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _TinyMockGemma4Model:
    """Minimal 4-layer quantized or dense Gemma-4 mock (L0..L1 KV-storing; L2..L3 KV-shared)."""

    def __init__(
        self,
        *,
        vocab: int = 128,
        d: int = 64,
        inter: int = 128,
        ple_dim: int = 64,
        quantized: bool = True,
        seed: int = 42,
    ) -> None:
        mx.random.seed(seed)
        self.num_layers = 4
        self.first_kv_shared = 2
        self.hidden_size = d
        self.window_size = 16
        self.softcap = 30.0
        self.eps = 1e-6
        self.act_dtype = mx.bfloat16
        self.n_q_heads = 4
        self.n_kv_heads = 1
        self.ple_dim = ple_dim

        def _make_lin(in_f: int, out_f: int) -> nn.Module:
            lin = nn.Linear(in_f, out_f, bias=False)
            lin.weight = (mx.random.normal((out_f, in_f)) * (1.0 / math.sqrt(in_f))).astype(mx.bfloat16)
            if quantized:
                return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
            return lin

        emb = nn.Embedding(vocab, d)
        emb.weight = (mx.random.normal((vocab, d)) * 0.05).astype(mx.bfloat16)
        self.embed_tokens = emb
        self.lm_head = emb
        self.embed_scale = mx.array(math.sqrt(d), dtype=mx.bfloat16)
        self.norm_w = mx.ones((d,), dtype=mx.bfloat16)

        self.layers: list[dict[str, Any]] = []
        layer_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
        prev_kvs = [0, 1, 0, 1]
        for i in range(self.num_layers):
            is_full = layer_types[i] == "full_attention"
            is_shared = i >= self.first_kv_shared
            hd = 16
            inv_freq = (1.0 / (10000.0 ** (mx.arange(0, hd, 2, dtype=mx.float32) / float(hd)))).astype(mx.float32)
            q_dim = self.n_q_heads * hd
            kv_dim = self.n_kv_heads * hd
            ld: dict[str, Any] = {
                "idx": i,
                "is_shared": is_shared,
                "prev_kv": prev_kvs[i],
                "is_full": is_full,
                "head_dim": hd,
                "n_q_heads": self.n_q_heads,
                "n_kv_heads": self.n_kv_heads,
                "k_eq_v": False,
                "inv_freq": inv_freq,
                "w_in": mx.ones((d,), dtype=mx.bfloat16),
                "w_post_attn": mx.ones((d,), dtype=mx.bfloat16),
                "w_pre_ff": mx.ones((d,), dtype=mx.bfloat16),
                "w_post_ff": mx.ones((d,), dtype=mx.bfloat16),
                "w_post_ple": mx.ones((d,), dtype=mx.bfloat16),
                "w_qn": mx.ones((hd,), dtype=mx.bfloat16),
                "w_kn": None if is_shared else mx.ones((hd,), dtype=mx.bfloat16),
                "layer_scalar": mx.ones((1,), dtype=mx.bfloat16),
                "qkv_proj": None if is_shared else _make_lin(d, q_dim + 2 * kv_dim),
                "q_proj": _make_lin(d, q_dim) if is_shared else None,
                "o_proj": _make_lin(q_dim, d),
                "gate_up_proj": _make_lin(d, 2 * inter),
                "down_proj": _make_lin(inter, d),
                "ple_gate": _make_lin(d, ple_dim),
                "ple_proj": _make_lin(ple_dim, d),
            }
            self.layers.append(ld)

    def _compute_embed_and_pli(self, toks: mx.array) -> tuple[mx.array, mx.array]:
        h = self.embed_tokens(toks) * self.embed_scale
        b_sz, seq_len = toks.shape
        pli = mx.zeros((b_sz, seq_len, self.num_layers, self.ple_dim), dtype=mx.bfloat16)
        return h, pli


def _run_full_hidden(model: _TinyMockGemma4Model, token_ids: list[int]) -> mx.array:
    inp = mx.array([token_ids], dtype=mx.int32)
    h, pli, kvs, fm, sm = _run_frozen_prefix(model, inp, model.num_layers)
    _ = (pli, kvs, fm, sm)
    out = mx.fast.rms_norm(h, model.norm_w, float(model.eps))
    mx.eval(out)
    return out


# ---------------------------------------------------------------------------
# 1. KV-Shared Layer Enforcement Tests (E2B L15..34 & E4B L24..41)
# ---------------------------------------------------------------------------


def test_resolve_kv_shared_layer_range_e2b_and_e4b() -> None:
    # Gemma-4-E2B: 35 layers, 20 KV-shared -> strictly L15..34 (excludes KV-storing 0..14)
    e2b_layers = resolve_kv_shared_layer_range(num_layers=35, num_kv_shared=20, layers_only_kv_shared=True)
    assert e2b_layers == tuple(range(15, 35))
    assert all(i >= 15 for i in e2b_layers)
    assert len(e2b_layers) == 20

    # Gemma-4-E4B: 42 layers, 18 KV-shared -> strictly L24..41 (excludes KV-storing 0..23)
    e4b_layers = resolve_kv_shared_layer_range(num_layers=42, num_kv_shared=18, layers_only_kv_shared=True)
    assert e4b_layers == tuple(range(24, 42))
    assert all(i >= 24 for i in e4b_layers)
    assert len(e4b_layers) == 18

    # Attempting to touch any KV-storing layer while layers_only_kv_shared=True must fail
    with pytest.raises(ValueError, match="KV-storing"):
        resolve_kv_shared_layer_range(35, 20, first_lora_layer=14, layers_only_kv_shared=True)
    with pytest.raises(ValueError, match="KV-storing"):
        resolve_kv_shared_layer_range(42, 18, first_lora_layer=23, layers_only_kv_shared=True)
    with pytest.raises(ValueError, match="num_kv_shared > 0"):
        resolve_kv_shared_layer_range(35, 0, layers_only_kv_shared=True)

    # Sub-range inside KV-shared layers is allowed
    assert resolve_kv_shared_layer_range(35, 20, first_lora_layer=20, layers_only_kv_shared=True) == tuple(range(20, 35))


def test_config_rejects_unprojected_down_proj_and_bundle_touches_zero_kv_storing_layers() -> None:
    cfg_default = PlaybookCompileConfig()
    assert cfg_default.rank == 16
    assert cfg_default.layers_only_kv_shared is True
    assert cfg_default.nullspace_energy_thresh == 0.95
    assert cfg_default.max_delta_rms_ratio == 0.15
    assert cfg_default.replay_ratio == 0.50
    assert cfg_default.fp64_nullspace_svd is True
    assert cfg_default.target_keys == DEFAULT_KV_SHARED_TARGET_KEYS
    assert "down_proj" not in cfg_default.target_keys

    with pytest.raises(ValueError, match="down_proj"):
        PlaybookCompileConfig(target_keys=("q_proj", "o_proj", "gate_up_proj", "down_proj"))

    model = _TinyMockGemma4Model(quantized=True)
    orig_kv_storing_refs = [
        (model.layers[i]["qkv_proj"], model.layers[i]["o_proj"], model.layers[i]["gate_up_proj"], model.layers[i]["down_proj"])
        for i in range(model.first_kv_shared)
    ]
    orig_down_shared_refs = [model.layers[i]["down_proj"] for i in range(model.first_kv_shared, model.num_layers)]

    bundle = PlaybookAdapterBundle(model, config=PlaybookCompileConfig(playbook_id="meridian_v42", rank=8))
    assert bundle.adapted_layers == (2, 3)
    assert len(bundle.overlays) == 6  # 2 KV-shared layers x 3 keys (q_proj, o_proj, gate_up_proj)
    assert not any("down_proj" in k for k in bundle.overlays)
    assert not any(k.startswith(("l0_", "l1_")) for k in bundle.overlays)

    # Exact object identity on every KV-storing layer (0..1) and every down_proj
    for i in range(model.first_kv_shared):
        assert (
            model.layers[i]["qkv_proj"],
            model.layers[i]["o_proj"],
            model.layers[i]["gate_up_proj"],
            model.layers[i]["down_proj"],
        ) == orig_kv_storing_refs[i]
    for j, i in enumerate(range(model.first_kv_shared, model.num_layers)):
        assert model.layers[i]["down_proj"] is orig_down_shared_refs[j]


# ---------------------------------------------------------------------------
# 2. Nullspace Projector Idempotence, Orthogonality, & Norm Clamping Tests
# ---------------------------------------------------------------------------


def test_nullspace_projector_idempotence_orthogonality_and_clean_suppression() -> None:
    rng = np.random.default_rng(20261208)
    d_in = 64
    k_clean = 16
    # Construct clean activations strictly inside a 16-dim orthonormal subspace
    q_basis, _ = np.linalg.qr(rng.standard_normal((d_in, k_clean)))
    coeffs = rng.standard_normal((128, k_clean))
    h_clean = (coeffs @ q_basis.T).astype(np.float64)  # [128, 64]

    spec = compute_module_nullspace_projector(
        h_clean, energy_thresh=0.95, max_keep_frac=0.85, fp64_svd=True
    )
    assert spec.d_in == d_in
    assert spec.eff_k_tau <= k_clean
    assert spec.null_dim == d_in - spec.eff_k_tau

    # Verify symmetry, idempotence (P_perp @ P_perp == P_perp), and orthogonality (P_perp @ U_k == 0)
    p32 = spec.p_perp.astype(np.float64)
    assert float(np.max(np.abs(p32 - p32.T))) < 1e-6
    assert float(np.max(np.abs((p32 @ p32) - p32))) < 1e-6
    assert float(np.max(np.abs(p32 @ spec.u_k.astype(np.float64)))) < 1e-6
    assert spec.idempotence_err < 1e-6
    assert spec.orthogonality_err < 1e-6

    # Capture 100% of the rank-16 clean subspace (energy=0.9999) and verify ||H_clean @ A_proj|| / ||H_clean @ A|| < 1e-5
    spec_full = compute_module_nullspace_projector(
        h_clean, energy_thresh=0.9999, max_keep_frac=0.85, fp64_svd=True
    )
    assert spec_full.eff_k_tau == k_clean

    # Check both NumPy and MLX for input_axis=0 ([d_in, r]) and input_axis=1 ([r, d_in])
    a_raw_np = rng.standard_normal((d_in, 8)).astype(np.float32)
    a_proj_np = project_lora_a_nullspace(a_raw_np, spec_full.p_perp, input_axis=0)
    ratio_np = float(np.linalg.norm(h_clean @ a_proj_np) / np.linalg.norm(h_clean @ a_raw_np))
    assert ratio_np < 1e-5
    assert verify_nullspace_leak(a_proj_np, spec_full.u_k, input_axis=0)["rel_frob_leak"] < 1e-5

    a_raw_mx = mx.array(a_raw_np, dtype=mx.float32)
    a_proj_mx = project_lora_a_nullspace(a_raw_mx, spec_full.p_perp, input_axis=0)
    mx.eval(a_proj_mx)
    ratio_mx = float(np.linalg.norm(h_clean @ np.asarray(a_proj_mx)) / np.linalg.norm(h_clean @ a_raw_np))
    assert ratio_mx < 1e-5
    assert verify_nullspace_leak(a_proj_mx, spec_full.u_k, input_axis=0)["rel_frob_leak"] < 1e-5

    # Axis 1 layout ([r, d_in]): ||A_proj @ H_clean^T|| / ||A @ H_clean^T|| < 1e-5
    a_ax1 = mx.array(a_raw_np.T, dtype=mx.float32)
    a_ax1_proj = project_lora_a_nullspace(a_ax1, spec_full.p_perp, input_axis=1)
    mx.eval(a_ax1_proj)
    ratio_ax1 = float(
        np.linalg.norm(np.asarray(a_ax1_proj) @ h_clean.T) / np.linalg.norm(a_raw_np.T @ h_clean.T)
    )
    assert ratio_ax1 < 1e-5
    assert verify_nullspace_leak(a_ax1_proj, spec_full.u_k, input_axis=1)["rel_frob_leak"] < 1e-5


def test_norm_clamping_exact_gram_rms_and_preserves_nullspace() -> None:
    rng = np.random.default_rng(7)
    d_in, d_out, rank = 64, 96, 8
    h_clean = rng.standard_normal((80, 12)) @ np.linalg.qr(rng.standard_normal((d_in, 12)))[0].T
    spec = compute_module_nullspace_projector(h_clean, energy_thresh=0.9999, max_keep_frac=0.85)

    a_proj = project_lora_a_nullspace(mx.array(rng.standard_normal((d_in, rank)), dtype=mx.float32), spec.p_perp, input_axis=0)
    b_huge = mx.array(rng.standard_normal((rank, d_out)) * 5.0, dtype=mx.float32)
    mx.eval(a_proj, b_huge)

    # Exact O(r^2) Gram trace RMS must match explicit dense delta_W RMS
    scale = 1.5
    gram_rms = compute_lora_delta_rms(a_proj, b_huge, scale=scale)
    dw_explicit = scale * (np.asarray(a_proj, dtype=np.float64) @ np.asarray(b_huge, dtype=np.float64))
    explicit_rms = float(np.sqrt(np.mean(dw_explicit * dw_explicit)))
    assert abs(gram_rms - explicit_rms) < 1e-5

    # Clamp to 0.15 * base_rms and verify both bound and exact nullspace preservation
    base_rms = 0.08
    a_c, b_c, ratio_after, did_clamp = clamp_lora_delta_rms(
        a_proj, b_huge, base_rms=base_rms, scale=scale, max_ratio=0.15
    )
    mx.eval(a_c, b_c)
    assert did_clamp is True
    assert abs(ratio_after - 0.15) < 1e-6
    new_rms = compute_lora_delta_rms(a_c, b_c, scale=scale)
    assert abs((new_rms / base_rms) - 0.15) < 1e-5
    assert verify_nullspace_leak(a_c, spec.u_k, input_axis=0)["rel_frob_leak"] < 1e-5

    # Already within cap -> no-op
    _, _, ratio_small, did_clamp_small = clamp_lora_delta_rms(
        a_c, b_c, base_rms=base_rms, scale=scale, max_ratio=0.20
    )
    assert did_clamp_small is False
    assert abs(ratio_small - 0.15) < 1e-5


# ---------------------------------------------------------------------------
# 3. PlaybookAdapterRuntimeGate Hard-Bypass & Batch Merge/Unmerge Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantized", [False, True])
def test_runtime_gate_hard_bypass_and_batch_merge_unmerge_roundtrip(quantized: bool) -> None:
    model = _TinyMockGemma4Model(quantized=quantized, seed=101)
    probe_tokens = [4, 17, 29, 41, 55, 63, 72, 88]
    y_frozen_base = _run_full_hidden(model, probe_tokens)

    cfg = PlaybookCompileConfig(playbook_id="meridian_v42", rank=8, scale=1.0, lora_fp32=True)
    bundle = PlaybookAdapterBundle(model, config=cfg)
    # Populate non-trivial LoRA B weights so active adapter measurably changes outputs
    mx.random.seed(999)
    for ov in bundle.overlays.values():
        ov.lora_b = (mx.random.normal(ov.lora_b.shape) * 0.08).astype(ov.lora_b.dtype)
    mx.eval(bundle.trainable_parameters())

    gate = PlaybookAdapterRuntimeGate(model, bundle, loaded_playbook_id="meridian_v42")
    assert gate.is_active is False
    assert gate.is_merged is False

    # 1. Hard-bypass checks: enable_thinking=True, playbook_id=None, and mismatched playbook_id -> 0.0 diff!
    for pb_id, th, exp_reason in (
        ("meridian_v42", True, "hard_bypass_enable_thinking"),
        (None, False, "hard_bypass_no_playbook_id"),
        ("other_playbook_v1", False, "hard_bypass_playbook_mismatch"),
        ("other_playbook_v1", True, "hard_bypass_enable_thinking"),
    ):
        dec = gate.apply_request_gate(playbook_id=pb_id, enable_thinking=th)
        assert dec.active is False
        assert dec.merged is False
        assert dec.reason == exp_reason
        y_bypass = _run_full_hidden(model, probe_tokens)
        max_diff = float(mx.max(mx.abs(y_bypass.astype(mx.float32) - y_frozen_base.astype(mx.float32))).item())
        assert max_diff == 0.0, f"Bypass failed for ({pb_id}, thinking={th}): max_diff={max_diff}"

    # 2. Exact match (playbook_id="meridian_v42", enable_thinking=False) activates overlay cleanly
    dec_on = gate.apply_request_gate(playbook_id="meridian_v42", enable_thinking=False)
    assert dec_on.active is True
    assert dec_on.merged is False
    y_overlay_active = _run_full_hidden(model, probe_tokens)
    delta_vs_base = float(mx.max(mx.abs(y_overlay_active.astype(mx.float32) - y_frozen_base.astype(mx.float32))).item())
    assert delta_vs_base > 1e-3, "Active adapter should measurably shift hidden states"

    # 3. Batch linear merge on matching nothink request replaces overlays with pure nn.Linear
    dec_merge = gate.merge_for_batch(playbook_id="meridian_v42", enable_thinking=False)
    assert dec_merge.active is True
    assert dec_merge.merged is True
    assert gate.is_merged is True
    for idx in bundle.adapted_layers:
        for key in cfg.target_keys:
            assert isinstance(model.layers[idx][key], nn.Linear)
            assert not isinstance(model.layers[idx][key], PlaybookLoRALinear)

    y_merged = _run_full_hidden(model, probe_tokens)
    ym_np = np.asarray(y_merged.astype(mx.float32)).reshape(-1)
    yo_np = np.asarray(y_overlay_active.astype(mx.float32)).reshape(-1)
    merge_cos = float(np.dot(ym_np, yo_np) / (np.linalg.norm(ym_np) * np.linalg.norm(yo_np)))
    merge_vs_overlay_diff = float(np.max(np.abs(ym_np - yo_np)))
    # Multi-layer BF16 merged Linear vs FP32 overlay agrees within ~3 BF16 ULPs and cos >= 0.9998
    assert merge_cos >= 0.9998, f"Merged vs overlay cosine too low: {merge_cos}"
    assert merge_vs_overlay_diff < 0.08, f"Merged vs overlay diff too large: {merge_vs_overlay_diff}"

    # Verify exact <1e-5 merge linearity on an FP32 dense linear layer
    lin_f32 = nn.Linear(32, 48, bias=False)
    lin_f32.weight = mx.random.normal((48, 32)).astype(mx.float32) * 0.1
    ov_f32 = PlaybookLoRALinear(lin_f32, rank=4, scale=1.5, dropout=0.0, lora_fp32=True)
    ov_f32.lora_b = mx.random.normal((4, 48)).astype(mx.float32) * 0.1
    ov_f32.eval()
    x_f32 = mx.random.normal((3, 5, 32)).astype(mx.float32)
    y_ov_exact = ov_f32(x_f32)
    y_mg_exact = ov_f32.build_merged_linear(weight_dtype=mx.float32)(x_f32)
    mx.eval(y_ov_exact, y_mg_exact)
    assert float(mx.max(mx.abs(y_ov_exact - y_mg_exact)).item()) < 1e-5

    # 4. Calling enable_thinking=True while merged MUST auto-unmerge & restore exact 0.0 diff vs frozen base!
    dec_think_interrupt = gate.merge_for_batch(playbook_id="meridian_v42", enable_thinking=True)
    assert dec_think_interrupt.active is False
    assert dec_think_interrupt.merged is False
    assert gate.is_merged is False
    y_after_think_bypass = _run_full_hidden(model, probe_tokens)
    diff_after_think = float(
        mx.max(mx.abs(y_after_think_bypass.astype(mx.float32) - y_frozen_base.astype(mx.float32))).item()
    )
    assert diff_after_think == 0.0, f"Auto-unmerge on enable_thinking=True failed: diff={diff_after_think}"

    # 5. Context manager scoped_request(merge_for_batch=True) restores 0.0 base parity even on exception
    with pytest.raises(RuntimeError, match="simulated_batch_error"):
        with gate.scoped_request(playbook_id="meridian_v42", enable_thinking=False, merge_for_batch=True) as d_ctx:
            assert d_ctx.active is True
            assert d_ctx.merged is True
            raise RuntimeError("simulated_batch_error")
    assert gate.is_merged is False
    assert gate.is_active is False
    y_after_ctx = _run_full_hidden(model, probe_tokens)
    assert float(mx.max(mx.abs(y_after_ctx.astype(mx.float32) - y_frozen_base.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 4. End-to-End `compile_playbook_adapter` CPU Integration & Persistence Test
# ---------------------------------------------------------------------------


def test_compile_playbook_adapter_end_to_end_cpu(tmp_path: Path) -> None:
    model = _TinyMockGemma4Model(quantized=True, seed=314)
    probe_clean = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]
    y_base_clean = _run_full_hidden(model, probe_clean)

    # Disjoint token vocabularies for clean replay (1..48) vs playbook target (64..120)
    clean_records = [
        {"s_full": [1 + ((i * 5 + j * 3) % 46) for j in range(16)], "s_plen": 10}
        for i in range(12)
    ]
    playbook_records = [
        {
            "t_full": [60 + ((i * 7 + j * 2) % 60) for j in range(20)],
            "t_plen": 14,
            "s_full": [60 + ((i * 7 + j * 2) % 60) for j in range(4, 20)],
            "s_plen": 10,
        }
        for i in range(6)
    ]

    cfg = PlaybookCompileConfig(
        playbook_id="meridian_cpu_e2e",
        rank=4,
        scale=1.0,
        dropout=0.0,
        layers_only_kv_shared=True,
        nullspace_energy_thresh=0.90,
        nullspace_max_keep_frac=0.80,
        max_delta_rms_ratio=0.15,
        replay_ratio=0.50,
        epochs=2,
        lr=3e-3,
        min_lr=1e-3,
        warmup_steps=1,
        grad_accum=2,
        top_k=16,
        chunk_size=4,
        use_grad_checkpoint=True,
        seed=20261208,
    )

    res = compile_playbook_adapter(
        model,
        playbook_records=playbook_records,
        clean_replay_records=clean_records,
        config=cfg,
        output_dir=tmp_path,
    )

    # Verify strict architectural, nullspace, norm-clamp, and persistence invariants
    assert res.metrics["adapted_layers"] == [2, 3]
    assert res.metrics["kv_storing_layers_modified"] == 0
    assert res.metrics["n_modules"] == 6
    assert res.metrics["nullspace_leak_init"]["max_rel_frob_leak"] < 1e-5
    assert res.metrics["nullspace_leak_final"]["max_rel_frob_leak"] < 1e-5
    assert res.metrics["final_norm_clamp"]["max_delta_over_base_rms"] <= 0.15 + 1e-5
    assert res.metrics["total_opt_steps"] == 12
    assert res.adapter_path is not None and res.adapter_path.is_file()
    meta_path = res.adapter_path.with_suffix(".meta.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["playbook_id"] == "meridian_cpu_e2e"
    assert meta["adapted_layers"] == [2, 3]

    # Verify safetensors reload round-trip is bit-exact (0.0 diff)
    before = {k: np.asarray(v.astype(mx.float32)) for k, v in tree_flatten(res.bundle.trainable_parameters())}
    for ov in res.bundle.overlays.values():
        ov.lora_b = mx.zeros_like(ov.lora_b)
    res.bundle.load_adapter(res.adapter_path)
    after = {k: np.asarray(v.astype(mx.float32)) for k, v in tree_flatten(res.bundle.trainable_parameters())}
    assert max(float(np.max(np.abs(before[k] - after[k]))) for k in before) == 0.0

    # Verify runtime gate: 0.0 diff on enable_thinking=True, active on matching playbook_id, 0.0 after unmerge
    with res.gate.scoped_request(playbook_id="meridian_cpu_e2e", enable_thinking=True, merge_for_batch=True) as d_th:
        assert d_th.active is False and d_th.merged is False
        y_th = _run_full_hidden(model, probe_clean)
        assert float(mx.max(mx.abs(y_th.astype(mx.float32) - y_base_clean.astype(mx.float32))).item()) == 0.0

    with res.gate.scoped_request(playbook_id="meridian_cpu_e2e", enable_thinking=False, merge_for_batch=True) as d_pb:
        assert d_pb.active is True and d_pb.merged is True
        y_pb = _run_full_hidden(model, [65, 70, 75, 80, 85, 90, 95, 100])
        assert mx.all(mx.isfinite(y_pb)).item()

    # Exact 0.0 restoration after exiting scoped batch merge
    y_restored = _run_full_hidden(model, probe_clean)
    assert float(mx.max(mx.abs(y_restored.astype(mx.float32) - y_base_clean.astype(mx.float32))).item()) == 0.0


def test_distill_loss_custom_vjp_chunked_head_exact_parity_cpu() -> None:
    """Verify `fs-3mg8` `_compute_distill_loss` matches unchunked softcap KL/CE loss & LoRA grads (`<= 1e-5`)."""
    from fast_gemma4.playbook_compiler import _compute_distill_loss, _lm_head_softcap_logits_f32

    model = _TinyMockGemma4Model(quantized=False, seed=707)
    # Use FP32 weights so BF16 rounding noise does not mask exact analytical gradient parity
    model.embed_tokens.weight = model.embed_tokens.weight.astype(mx.float32)
    model.norm_w = model.norm_w.astype(mx.float32)
    model.embed_scale = model.embed_scale.astype(mx.float32)
    model.act_dtype = mx.float32
    for ld in model.layers:
        for k, v in list(ld.items()):
            if isinstance(v, nn.Linear):
                v.weight = v.weight.astype(mx.float32)
            elif isinstance(v, mx.array) and v.dtype == mx.bfloat16:
                ld[k] = v.astype(mx.float32)

    cfg = PlaybookCompileConfig(playbook_id="parity_check", rank=4, scale=1.0, dropout=0.0, lora_fp32=True)
    bundle = PlaybookAdapterBundle(model, config=cfg)
    mx.random.seed(808)
    for ov in bundle.overlays.values():
        ov.lora_b = (mx.random.normal(ov.lora_b.shape) * 0.05).astype(mx.float32)
    mx.eval(bundle.trainable_parameters())

    full_ids = [3, 9, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91]
    plen = 5
    inp = mx.array([full_ids[:-1]], dtype=mx.int32)
    ans_start = plen - 1
    targets = mx.array(full_ids[plen:], dtype=mx.int32)
    n_ans = int(targets.shape[0])

    h_pfx, pli, pfx_kvs, full_mask, swa_mask = _run_frozen_prefix(model, inp, bundle.first_lora_layer)
    # Build synthetic teacher top-K intentionally overlapping `targets` on half the tokens
    t_ids_np = np.stack([np.arange(k, k + 8, dtype=np.int32) % 128 for k in range(n_ans)], axis=0)
    t_ids_np[::2, 0] = np.asarray(targets)[::2]
    t_ids = mx.array(t_ids_np, dtype=mx.int32)
    t_probs_np = np.linspace(0.3, 0.05, 8, dtype=np.float32)[None, :].repeat(n_ans, axis=0)
    t_probs_np /= t_probs_np.sum(axis=-1, keepdims=True)
    t_probs = mx.array(t_probs_np, dtype=mx.float32)
    w_kl = mx.array(np.linspace(0.2, 1.0, n_ans, dtype=np.float32), dtype=mx.float32)
    w_ce = mx.array(np.linspace(0.8, 0.1, n_ans, dtype=np.float32), dtype=mx.float32)
    mx.eval(h_pfx, pli, t_ids, t_probs, w_kl, w_ce)

    def _unchunked_ref(b_mod: PlaybookAdapterBundle, use_kl: bool, use_ce: bool) -> mx.array:
        _ = b_mod
        kv_c = list(pfx_kvs)
        hx = h_pfx
        for idx in range(int(bundle.first_lora_layer), int(model.num_layers)):
            ld = model.layers[idx]
            prev_kv = kv_c[ld["prev_kv"]] if ld["is_shared"] else None
            mask = full_mask if ld["is_full"] else swa_mask
            pli_i = pli[:, :, idx, :] if pli is not None else None
            hx, kv_pair = _forward_gemma4_layer_diff(model, ld, hx, pli_i, prev_kv, mask)
            kv_c[idx] = kv_pair
        h_ans = mx.fast.rms_norm(hx[0, ans_start:, :], model.norm_w, float(model.eps))
        logits = _lm_head_softcap_logits_f32(model, h_ans)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        tot = mx.array(0.0, dtype=mx.float32)
        if use_kl:
            s_top_logp = mx.take_along_axis(logits, t_ids, axis=-1) - lse
            tot = tot + mx.sum((-mx.sum(t_probs * s_top_logp, axis=-1)) * w_kl)
        if use_ce:
            y_lg = mx.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
            tot = tot + mx.sum((lse[:, 0] - y_lg) * w_ce)
        return tot * (1.0 / float(n_ans))

    for mode_name, use_kl, use_ce in (("kl_only", True, False), ("ce_only", False, True), ("fused_kl_ce", True, True)):
        v_ref, g_ref = nn.value_and_grad(bundle, lambda b: _unchunked_ref(b, use_kl, use_ce))(bundle)
        v_got, g_got = nn.value_and_grad(
            bundle,
            lambda b: _compute_distill_loss(
                b,
                model,
                h_pfx,
                pli,
                pfx_kvs,
                full_mask,
                swa_mask,
                ans_start,
                targets,
                t_ids if use_kl else None,
                t_probs if use_kl else None,
                token_kl_weights=w_kl if use_kl else None,
                token_ce_weights=w_ce if use_ce else None,
                use_ckpt=False,
                chunk_size=3,
            ),
        )(bundle)
        mx.eval(v_ref, g_ref, v_got, g_got)
        assert abs(float(v_ref.item()) - float(v_got.item())) <= 1e-5, f"{mode_name}: loss diff"
        flat_ref = dict(tree_flatten(g_ref))
        flat_got = dict(tree_flatten(g_got))
        max_g_diff = max(
            float(mx.max(mx.abs(flat_ref[k] - flat_got[k])).item()) for k in flat_ref
        )
        assert max_g_diff <= 1e-5, f"{mode_name}: max grad diff {max_g_diff}"


# ---------------------------------------------------------------------------
# 5. `load_playbook_runtime_gate` Export / Scale Parity & `compile-playbook` CLI Tests
# ---------------------------------------------------------------------------


def test_load_playbook_runtime_gate_exported_and_no_meta_scale_default_cpu(tmp_path: Path) -> None:
    import fast_gemma4
    from fast_gemma4 import playbook_compiler
    from fast_gemma4.playbook_compiler import load_playbook_runtime_gate

    assert "load_playbook_runtime_gate" in playbook_compiler.__all__
    assert fast_gemma4.load_playbook_runtime_gate is load_playbook_runtime_gate

    model = _TinyMockGemma4Model(quantized=True, seed=55)
    cfg = PlaybookCompileConfig(playbook_id="no_meta_scale", rank=16, scale=1.0)
    bundle = PlaybookAdapterBundle(model, config=cfg)
    saved = bundle.save_adapter(tmp_path / "playbook_no_meta_scale.safetensors")
    bundle.detach_from_model()

    # Delete sidecar .meta.json and verify fallback scale matches PlaybookCompileConfig.scale == 1.0
    meta_path = saved.with_suffix(".meta.json")
    assert meta_path.is_file()
    meta_path.unlink()

    gate = load_playbook_runtime_gate(model, saved, playbook_id="no_meta_scale")
    assert gate.loaded_playbook_id == "no_meta_scale"
    assert gate.bundle.config.scale == pytest.approx(1.0)
    assert all(ov.scale == pytest.approx(1.0) for ov in gate.bundle.overlays.values())


def test_compile_playbook_cli_parser_and_mocked_dispatch_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    import fast_gemma4.cli as g4_cli
    import fast_gemma4.model as g4_model
    import fast_gemma4.playbook_compiler as g4_pc
    import fast_gemma4.tokenizer as g4_tok

    parser = g4_cli.build_parser()

    # 1. Verify parser defaults and explicit flag overrides
    parsed_def = parser.parse_args(
        ["compile-playbook", "--playbook-file", "pb.jsonl", "--output-dir", str(tmp_path / "out_def")]
    )
    assert parsed_def.cmd == "compile-playbook"
    assert parsed_def.playbook_file == "pb.jsonl"
    assert parsed_def.clean_replay_file is None
    assert parsed_def.playbook_id == "default"
    assert parsed_def.model_dir is None
    assert parsed_def.rank == 16
    assert parsed_def.epochs == 2
    assert parsed_def.lr == pytest.approx(1.5e-4)
    assert parsed_def.no_gpu_lock is False

    parsed_ov = parser.parse_args(
        [
            "compile-playbook",
            "--playbook-file",
            "pb.jsonl",
            "--clean-replay-file",
            "clean.jsonl",
            "--output-dir",
            str(tmp_path / "out_ov"),
            "--playbook-id",
            "meridian_v7",
            "--model-dir",
            "/tmp/fake_model",
            "--rank",
            "8",
            "--epochs",
            "3",
            "--lr",
            "1e-4",
            "--no-gpu-lock",
        ]
    )
    assert parsed_ov.clean_replay_file == "clean.jsonl"
    assert parsed_ov.playbook_id == "meridian_v7"
    assert parsed_ov.model_dir == "/tmp/fake_model"
    assert parsed_ov.rank == 8
    assert parsed_ov.epochs == 3
    assert parsed_ov.lr == pytest.approx(1e-4)
    assert parsed_ov.no_gpu_lock is True

    # 2. Mocked dispatch: pre-tokenized JSONL + clean-replay-file + default acquire_hw_lock
    pb_tok_file = tmp_path / "pb_tok.jsonl"
    pb_tok_file.write_text(
        json.dumps({"s_full": [1, 2, 3, 4, 5], "s_plen": 3, "t_full": [9, 1, 2, 3, 4, 5], "t_plen": 4}) + "\n",
        encoding="utf-8",
    )
    clean_tok_file = tmp_path / "clean_tok.jsonl"
    clean_tok_file.write_text(
        json.dumps({"s_full": [10, 11, 12, 13], "s_plen": 2}) + "\n",
        encoding="utf-8",
    )

    lock_calls: list[str] = []
    compile_calls: list[dict[str, Any]] = []
    tok_init_paths: list[Any] = []

    @contextmanager
    def _fake_lock(label: str):
        lock_calls.append(label)
        yield

    class _FakeModel:
        def __init__(self, *, paths: Any = None, model_dir: Any = None, **_kw: Any) -> None:
            self.paths = paths
            self.model_dir = model_dir
            self.tokenizer_json = tmp_path / "tokenizer.json"

    class _FakeTokenizer:
        def __init__(self, path: Any) -> None:
            tok_init_paths.append(path)

        def encode_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> list[int]:
            assert add_generation_prompt is True and enable_thinking is False
            text = " ".join(str(m.get("content", "")) for m in messages)
            return [100 + i for i, _ in enumerate(text.split(), start=1)]

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [200 + i for i, _ in enumerate(text.split(), start=1)]

    def _fake_compile(
        model: Any,
        *,
        playbook_records: Any,
        clean_replay_records: Any,
        config: PlaybookCompileConfig,
        output_dir: Any = None,
    ) -> Any:
        compile_calls.append(
            {
                "model": model,
                "playbook_records": list(playbook_records),
                "clean_replay_records": list(clean_replay_records),
                "config": config,
                "output_dir": Path(output_dir),
            }
        )
        ap = Path(output_dir) / f"playbook_{config.playbook_id}.safetensors"
        return SimpleNamespace(
            config=config,
            adapter_path=ap,
            metrics={"playbook_id": config.playbook_id, "total_opt_steps": 4},
        )

    monkeypatch.setattr(g4_cli, "acquire_hw_lock", _fake_lock)
    monkeypatch.setattr(g4_model, "FastGemma4Model", _FakeModel)
    monkeypatch.setattr(g4_tok, "FastGemma4Tokenizer", _FakeTokenizer)
    monkeypatch.setattr(g4_pc, "compile_playbook_adapter", _fake_compile)

    out_dir_1 = tmp_path / "out_pretok"
    rc1 = g4_cli._cmd_compile_playbook(
        parser.parse_args(
            [
                "compile-playbook",
                "--playbook-file",
                str(pb_tok_file),
                "--clean-replay-file",
                str(clean_tok_file),
                "--output-dir",
                str(out_dir_1),
                "--playbook-id",
                "pb_pretok",
                "--rank",
                "8",
                "--epochs",
                "1",
                "--lr",
                "2e-4",
            ]
        )
    )
    assert rc1 == 0
    assert lock_calls == ["gemma4_compile_playbook"]
    assert tok_init_paths == []  # Pre-tokenized inputs do not even need to construct tokenizer
    assert len(compile_calls) == 1
    c1 = compile_calls[0]
    assert c1["config"].playbook_id == "pb_pretok"
    assert c1["config"].rank == 8 and c1["config"].epochs == 1 and c1["config"].lr == pytest.approx(2e-4)
    assert c1["playbook_records"] == [{"s_full": [1, 2, 3, 4, 5], "s_plen": 3, "t_full": [9, 1, 2, 3, 4, 5], "t_plen": 4}]
    assert c1["clean_replay_records"] == [{"s_full": [10, 11, 12, 13], "s_plen": 2}]
    out1 = json.loads(capsys.readouterr().out)
    assert out1["playbook_id"] == "pb_pretok"
    assert out1["n_playbook_records"] == 1
    assert out1["n_clean_replay_records"] == 1
    assert out1["metrics"]["total_opt_steps"] == 4

    # 3. Mocked dispatch: text {prompt, answer, teacher_prompt} + omitted --clean-replay-file + --no-gpu-lock
    pb_text_file = tmp_path / "pb_text.jsonl"
    pb_text_file.write_text(
        json.dumps(
            {
                "prompt": "Classify contract clause",
                "teacher_prompt": "Rubric rules: always tag indemnity clauses. Classify contract clause",
                "answer": "indemnity risk",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir_2 = tmp_path / "out_text"
    rc2 = g4_cli._cmd_compile_playbook(
        parser.parse_args(
            [
                "compile-playbook",
                "--playbook-file",
                str(pb_text_file),
                "--output-dir",
                str(out_dir_2),
                "--playbook-id",
                "pb_text",
                "--no-gpu-lock",
            ]
        )
    )
    assert rc2 == 0
    assert lock_calls == ["gemma4_compile_playbook"]  # --no-gpu-lock did NOT acquire lock
    assert len(tok_init_paths) == 1
    assert len(compile_calls) == 2
    c2 = compile_calls[1]
    rec2 = c2["playbook_records"][0]
    assert rec2["s_plen"] == 3 and len(rec2["s_full"]) == 5
    assert rec2["t_plen"] > rec2["s_plen"]
    assert (len(rec2["t_full"]) - rec2["t_plen"]) == (len(rec2["s_full"]) - rec2["s_plen"]) == 2
    assert len(c2["clean_replay_records"]) == len(g4_cli._DEFAULT_CLEAN_REPLAY_ANCHORS)
    out2 = json.loads(capsys.readouterr().out)
    assert out2["playbook_id"] == "pb_text"
    assert out2["n_playbook_records"] == 1
    assert out2["n_clean_replay_records"] == len(g4_cli._DEFAULT_CLEAN_REPLAY_ANCHORS)

    # 4. Fail-closed when --clean-replay-file is omitted and tokenizer.json is unavailable
    class _FakeModelNoTok:
        def __init__(self, *, paths: Any = None, model_dir: Any = None, **_kw: Any) -> None:
            self.tokenizer_json = None

    monkeypatch.setattr(g4_model, "FastGemma4Model", _FakeModelNoTok)
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    with pytest.raises(FileNotFoundError, match="--clean-replay-file"):
        g4_cli._cmd_compile_playbook(
            parser.parse_args(
                [
                    "--home",
                    str(empty_home),
                    "compile-playbook",
                    "--playbook-file",
                    str(pb_tok_file),
                    "--output-dir",
                    str(tmp_path / "out_fail_closed"),
                    "--no-gpu-lock",
                ]
            )
        )


def test_prepare_playbook_records_null_fields_types_and_teacher_answer_equality_cpu() -> None:
    import fast_gemma4.cli as g4_cli

    class _DummyTok:
        def encode_chat(self, messages: list[dict[str, Any]], **_kw: Any) -> list[int]:
            return [10 + i for i, _ in enumerate(" ".join(str(m["content"]) for m in messages).split())]

        def encode(self, text: str, **_kw: Any) -> list[int]:
            return [50 + i for i, _ in enumerate(text.split())]

    tok = _DummyTok()

    # Explicit null optional fields (`t_full: null`, `t_plen: null`) and null `s_full`/`s_plen` fallback to prompt/answer
    pretok_null_teacher = g4_cli._prepare_playbook_records(
        [{"s_full": [1, 2, 3, 4], "s_plen": 2, "t_full": None, "t_plen": None}],
        None,
        label="pb",
    )
    assert pretok_null_teacher == [{"s_full": [1, 2, 3, 4], "s_plen": 2}]

    text_null_pretok = g4_cli._prepare_playbook_records(
        [
            {
                "s_full": None,
                "s_plen": None,
                "prompt": "tag invoice",
                "answer": "paid",
                "teacher_prompt": None,
            }
        ],
        tok,
        label="pb",
    )
    assert len(text_null_pretok) == 1 and "t_full" not in text_null_pretok[0]

    # Exact teacher/student answer token mismatch (same length, different token IDs) MUST fail
    with pytest.raises(ValueError, match="teacher answer tokens"):
        g4_cli._prepare_playbook_records(
            [{"s_full": [1, 2, 3, 4], "s_plen": 2, "t_full": [9, 1, 2, 3, 99], "t_plen": 3}],
            None,
            label="pb",
        )

    # Reject bool / non-list / non-str malformed fields
    for bad_row in (
        {"s_full": [True, 2, 3], "s_plen": 1},
        {"s_full": [1, 2, 3], "s_plen": True},
        {"s_full": "not_a_list", "s_plen": 1},
        {"s_full": [1, 2, 3], "s_plen": None},
        {"prompt": 123, "answer": "ok"},
        {"prompt": "hi", "answer": True},
        {"prompt": "hi", "answer": None},
        {"prompt": ["not_a_dict"], "answer": "ok"},
    ):
        with pytest.raises(ValueError):
            g4_cli._prepare_playbook_records([bad_row], tok, label="pb")


def test_acquire_hw_lock_chip_aware_m4_m5_env_restore_and_exception_cleanup_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl
    import os

    import fast_gemma4.cli as g4_cli
    import fast_shared.bench as fs_bench

    m4_lock = tmp_path / "m4_gpu_validation.lock"
    m5_lock = tmp_path / "m5_gpu_validation.lock"
    m4_real = os.path.realpath(str(m4_lock))
    m5_real = os.path.realpath(str(m5_lock))

    monkeypatch.setattr(fs_bench, "DEFAULT_M4_GPU_LOCK_PATH", str(m4_lock))
    monkeypatch.setattr(fs_bench, "DEFAULT_M5_GPU_LOCK_PATH", str(m5_lock))

    flock_ex_count = 0
    real_flock = fcntl.flock

    def _spy_flock(fd: int, op: int) -> None:
        nonlocal flock_ex_count
        if op & fcntl.LOCK_EX:
            flock_ex_count += 1
        real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", _spy_flock)
    for var in (
        "FAST_SILICON_CPU_ONLY",
        "FAST_SILICON_GPU_LOCK_HELD",
        "FAST_SILICON_GPU_LOCK_HELD_PATH",
        "FAST_SILICON_GPU_LOCK_PATH",
        "M4_GPU_LOCK_HELD",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. M4 host -> m4 lock path (canonical realpath), exports all 3 env vars, restores on exit
    monkeypatch.setattr(fs_bench, "_probe_host_cpu_brand_stdlib", lambda: "Apple M4 Pro")
    with g4_cli.acquire_hw_lock("m4_test"):
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        assert os.path.realpath(os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH", "")) == m4_real
        assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
        # Nested re-entrant call must NOT acquire again
        with g4_cli.acquire_hw_lock("m4_nested"):
            pass
    assert flock_ex_count == 1
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD_PATH" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ
    assert "M4_GPU_LOCK_HELD" not in os.environ

    # 2. M5 host -> m5 lock path; standalone acquisition does NOT set M4_GPU_LOCK_HELD,
    #    and the legacy M4 flag alone must still acquire the M5 lock.
    monkeypatch.setattr(fs_bench, "_probe_host_cpu_brand_stdlib", lambda: "Apple M5")
    with g4_cli.acquire_hw_lock("m5_test"):
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        assert os.path.realpath(os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH", "")) == m5_real
        assert "M4_GPU_LOCK_HELD" not in os.environ
        with g4_cli.acquire_hw_lock("m5_nested"):
            pass
    assert flock_ex_count == 2
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD_PATH" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ

    monkeypatch.setenv("M4_GPU_LOCK_HELD", "1")
    with g4_cli.acquire_hw_lock("m5_with_m4_held"):
        assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        assert os.path.realpath(os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH", "")) == m5_real
        assert os.environ.get("M4_GPU_LOCK_HELD") == "1"
    assert flock_ex_count == 3
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD_PATH" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ
    assert os.environ.get("M4_GPU_LOCK_HELD") == "1"

    # 3. Exception cleanup restores previous env cleanly
    monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)
    with pytest.raises(RuntimeError, match="boom"):
        with g4_cli.acquire_hw_lock("m5_err"):
            assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
            raise RuntimeError("boom")
    assert flock_ex_count == 4
    assert "FAST_SILICON_GPU_LOCK_HELD" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_HELD_PATH" not in os.environ
    assert "FAST_SILICON_GPU_LOCK_PATH" not in os.environ

    # 4. M4_GPU_LOCK_HELD=1 DOES bypass on M4 host
    monkeypatch.setattr(fs_bench, "_probe_host_cpu_brand_stdlib", lambda: "Apple M4")
    monkeypatch.setenv("M4_GPU_LOCK_HELD", "1")
    count_before = flock_ex_count
    with g4_cli.acquire_hw_lock("m4_inherited"):
        pass
    assert flock_ex_count == count_before
