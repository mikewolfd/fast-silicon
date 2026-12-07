"""CPU end-to-end tests for the streaming `oQ3.25e` Zipf-KKT Qwen4 packager (`fs-oskt`)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4LanguageModel, cli as cli_module, load_qwen4_model
from fast_qwen4.model import _SwitchGLU
from fast_qwen4.packager import (
    MixedBitCalibration,
    calibrate_qwen4_mixed_bit,
    compute_expert_distortion_from_shards,
    pack_mixed_bit_checkpoint,
    verify_permutation_invariance,
)


def _mini_qwen4_config(num_layers: int = 2, num_experts: int = 16) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=256,
        vocab_size=256,
        num_hidden_layers=num_layers,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"][:num_layers],
        hc_lowrank=64,
        ple_layer_ids=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=16,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=num_experts,
        num_experts_per_tok=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )


def _write_synthetic_qwen4_source(
    directory: Path,
    cfg: Qwen4Config,
    *,
    quantize_experts_q4: bool = True,
    split_gate_up: bool = False,
    key_prefix: str = "",
    quantize_router_layer: int | None = None,
    add_router_bias: bool = False,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Write a synthetic Qwen4 checkpoint (`Q4_g64` or dense `BF16` experts, `BF16` router)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(seed)
        model = Qwen4LanguageModel(cfg)
        model.apply(
            lambda w: mx.array(
                (rng.standard_normal(w.shape) * 0.03).astype(np.float32),
                dtype=mx.bfloat16,
            )
            if w.dtype in (mx.float32, mx.bfloat16, mx.float16)
            else w
        )
        mx.eval(model.parameters())

        flat_raw = dict(tree_flatten(model.parameters()))
        tensors: dict[str, mx.array] = {}
        orig_q4_experts: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]] = {}
        orig_routers: dict[int, dict[str, mx.array]] = {}

        i_dim = cfg.moe_intermediate_size
        for k, v in flat_raw.items():
            tensors[key_prefix + k] = v

        for li in range(cfg.num_hidden_layers):
            gate_key = f"{key_prefix}layers.{li}.mlp.gate.weight"
            w_gate = tensors[gate_key]
            orig_routers[li] = {"weight": w_gate}
            if add_router_bias:
                b_gate = mx.array(
                    (rng.standard_normal((cfg.num_experts,)) * 0.05).astype(np.float32),
                    dtype=mx.bfloat16,
                )
                tensors[f"{key_prefix}layers.{li}.mlp.gate.bias"] = b_gate
                orig_routers[li]["bias"] = b_gate

            if quantize_router_layer == li:
                rw, rs, rb = mx.quantize(w_gate, group_size=64, bits=4, mode="affine")
                tensors[gate_key] = rw
                tensors[f"{key_prefix}layers.{li}.mlp.gate.scales"] = rs
                tensors[f"{key_prefix}layers.{li}.mlp.gate.biases"] = rb

            sw_pfx = f"{key_prefix}layers.{li}.mlp.switch_mlp."
            gu_bf = tensors.pop(sw_pfx + "gate_up_proj.weight")
            dn_bf = tensors.pop(sw_pfx + "down_proj.weight")

            if quantize_experts_q4:
                if split_gate_up:
                    g4 = mx.quantize(gu_bf[:, :i_dim, :], group_size=64, bits=4, mode="affine")
                    u4 = mx.quantize(gu_bf[:, i_dim:, :], group_size=64, bits=4, mode="affine")
                    for sub, arr in zip(("weight", "scales", "biases"), g4):
                        tensors[sw_pfx + f"gate_proj.{sub}"] = arr
                    for sub, arr in zip(("weight", "scales", "biases"), u4):
                        tensors[sw_pfx + f"up_proj.{sub}"] = arr
                    gu4 = tuple(mx.concatenate([a, b], axis=-2) for a, b in zip(g4, u4))
                else:
                    gu4 = mx.quantize(gu_bf, group_size=64, bits=4, mode="affine")
                    for sub, arr in zip(("weight", "scales", "biases"), gu4):
                        tensors[sw_pfx + f"gate_up_proj.{sub}"] = arr
                dn4 = mx.quantize(dn_bf, group_size=64, bits=4, mode="affine")
                for sub, arr in zip(("weight", "scales", "biases"), dn4):
                    tensors[sw_pfx + f"down_proj.{sub}"] = arr
                mx.eval(*gu4, *dn4)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
                orig_q4_experts[li] = {"gate_up": gu4, "down": dn4}
            else:
                if split_gate_up:
                    tensors[sw_pfx + "gate_proj.weight"] = gu_bf[:, :i_dim, :]
                    tensors[sw_pfx + "up_proj.weight"] = gu_bf[:, i_dim:, :]
                else:
                    tensors[sw_pfx + "gate_up_proj.weight"] = gu_bf
                tensors[sw_pfx + "down_proj.weight"] = dn_bf

        mx.eval(tensors)
        directory.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(cfg)
        if quantize_experts_q4:
            cfg_dict["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        (directory / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        mx.save_safetensors(str(directory / "model.safetensors"), tensors)
        return {
            "orig_q4_experts": orig_q4_experts,
            "orig_routers": orig_routers,
            "key_prefix": key_prefix,
        }
    finally:
        mx.set_default_device(prev_dev)


def _fp32_switch_glu_oracle(
    x: mx.array,
    switch_glu: _SwitchGLU,
    experts: mx.array,
) -> np.ndarray:
    """Exact FP32 dequantized reference oracle for mixed-bit `_SwitchGLU`."""
    assert switch_glu.is_mixed_bit and switch_glu.n_hot is not None
    n_hot = int(switch_glu.n_hot)
    k_dim = switch_glu._hidden_size
    interm_dim = switch_glu._interm_size
    gu_q4 = switch_glu.get("gate_up_proj_q4")
    gu_q3 = switch_glu.get("gate_up_proj_q3")
    dn_q4 = switch_glu.get("down_proj_q4")
    dn_q3 = switch_glu.get("down_proj_q3")

    eids_np = np.asarray(experts.astype(mx.uint32)).reshape(-1)
    top_k = int(experts.shape[-1])
    x_f32 = np.asarray(x.reshape(-1, k_dim).astype(mx.float32))
    out = np.empty((eids_np.size, k_dim), dtype=np.float32)

    cache_gu: dict[int, np.ndarray] = {}
    cache_dn: dict[int, np.ndarray] = {}
    for eid in np.unique(eids_np):
        e = int(eid)
        if e < n_hot:
            assert gu_q4 is not None and dn_q4 is not None
            w_gu = mx.dequantize(
                gu_q4.weight[e : e + 1],
                gu_q4.scales[e : e + 1].astype(mx.float32),
                gu_q4.biases[e : e + 1].astype(mx.float32),
                group_size=64,
                bits=4,
                mode="affine",
                dtype=mx.float32,
            )
            w_dn = mx.dequantize(
                dn_q4.weight[e : e + 1],
                dn_q4.scales[e : e + 1].astype(mx.float32),
                dn_q4.biases[e : e + 1].astype(mx.float32),
                group_size=64,
                bits=4,
                mode="affine",
                dtype=mx.float32,
            )
        else:
            c = e - n_hot
            assert gu_q3 is not None and dn_q3 is not None
            w_gu = mx.dequantize(
                gu_q3.weight[c : c + 1],
                gu_q3.scales[c : c + 1].astype(mx.float32),
                gu_q3.biases[c : c + 1].astype(mx.float32),
                group_size=64,
                bits=3,
                mode="affine",
                dtype=mx.float32,
            )
            w_dn = mx.dequantize(
                dn_q3.weight[c : c + 1],
                dn_q3.scales[c : c + 1].astype(mx.float32),
                dn_q3.biases[c : c + 1].astype(mx.float32),
                group_size=64,
                bits=3,
                mode="affine",
                dtype=mx.float32,
            )
        mx.eval(w_gu, w_dn)
        cache_gu[e] = np.asarray(w_gu[0], dtype=np.float32)
        cache_dn[e] = np.asarray(w_dn[0], dtype=np.float32)

    for m, eid in enumerate(eids_np):
        gu_v = cache_gu[int(eid)] @ x_f32[m // top_k]
        g, u = gu_v[:interm_dim], gu_v[interm_dim:]
        mid = (g / (1.0 + np.exp(-g))) * u
        out[m] = cache_dn[int(eid)] @ mid
    return out.reshape(*experts.shape, k_dim)


def _cos_and_max_diff(got: mx.array, ref_f32: np.ndarray) -> tuple[float, float]:
    g = np.asarray(got.astype(mx.float32)).reshape(-1)
    r = ref_f32.reshape(-1)
    cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-12))
    max_d = float(np.max(np.abs(g - r)))
    return cos, max_d


def _assert_loaded_switch_glu_matches_oracle(
    loaded: Qwen4LanguageModel,
    cfg: Qwen4Config,
    *,
    batches: tuple[int, ...] = (1, 8),
    input_dtype: mx.Dtype = mx.float32,
) -> None:
    rng = np.random.default_rng(9090)
    for li, layer in enumerate(loaded.layers):
        sw = layer.mlp.switch_mlp
        assert sw.is_mixed_bit and sw.n_hot is not None
        for batch in batches:
            x = mx.array(
                (rng.standard_normal((batch, cfg.hidden_size)) * 0.25).astype(np.float32),
                dtype=input_dtype,
            )
            eids_np = np.stack(
                [rng.choice(cfg.num_experts, size=cfg.num_experts_per_tok, replace=False) for _ in range(batch)],
                axis=0,
            ).astype(np.uint32)
            # Ensure boundary expert IDs around n_hot are exercised whenever possible
            if 0 < sw.n_hot < cfg.num_experts:
                eids_np[0, 0] = 0
                eids_np[0, 1] = sw.n_hot - 1
                eids_np[0, 2] = sw.n_hot
                eids_np[0, 3] = cfg.num_experts - 1
            experts = mx.array(eids_np, dtype=mx.uint32)
            mx.eval(x, experts)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]

            got_call = sw(x, experts)
            dn_sorted, inv = sw.forward_sorted(x, experts)
            got_sorted = dn_sorted[inv].reshape(batch, cfg.num_experts_per_tok, cfg.hidden_size)
            mx.eval(got_call, got_sorted)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]

            ref = _fp32_switch_glu_oracle(x, sw, experts)
            cos_c, max_c = _cos_and_max_diff(got_call, ref)
            cos_s, max_s = _cos_and_max_diff(got_sorted, ref)
            assert cos_c >= 0.99999, f"L{li} B={batch} __call__ cos={cos_c:.8f}"
            assert max_c <= 1e-3, f"L{li} B={batch} __call__ max_d={max_c:.6f}"
            assert cos_s >= 0.99999, f"L{li} B={batch} forward_sorted cos={cos_s:.8f}"
            assert max_s <= 1e-3, f"L{li} B={batch} forward_sorted max_d={max_s:.6f}"
            assert float(mx.max(mx.abs(got_call - got_sorted)).item()) == 0.0

            # Also verify BF16 __call__ and forward_sorted agree bit-for-bit on CPU
            if input_dtype != mx.bfloat16:
                x_bf = x.astype(mx.bfloat16)
                gc_bf = sw(x_bf, experts)
                ds_bf, inv_bf = sw.forward_sorted(x_bf, experts)
                gs_bf = ds_bf[inv_bf].reshape(batch, cfg.num_experts_per_tok, cfg.hidden_size)
                mx.eval(gc_bf, gs_bf)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
                assert float(mx.max(mx.abs(gc_bf - gs_bf)).item()) == 0.0


def test_pack_mixed_q4_source_roundtrip_bit_exact_router_and_hot_q4_cpu(tmp_path: Path) -> None:
    """End-to-end 2-layer Q4_g64 -> mixed-bit pack: exact router invariance, 0 hot Q4 drift, FP32 parity B=1 & B=8."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_config(num_layers=2, num_experts=16)
        src_dir = tmp_path / "src_q4_split"
        out_dir = tmp_path / "packed_mixed"
        # Use split gate_proj+up_proj + language_model.model. prefix (real oQ4e-mtp layout!)
        meta = _write_synthetic_qwen4_source(
            src_dir,
            cfg,
            quantize_experts_q4=True,
            split_gate_up=True,
            key_prefix="language_model.model.",
            seed=101,
        )

        # Calibration with Zipf traffic + distortion + explicit RTAQ pinned expert
        rng = np.random.default_rng(202)
        traffic = np.array(
            [
                1000.0 / (np.arange(1, 17, dtype=np.float64) ** 1.3),
                1000.0 / (np.arange(1, 17, dtype=np.float64)[::-1] ** 1.3),
            ]
        )
        # Include an unvisited expert to exercise DuoRate p.156 median imputation
        traffic[0, 15] = 0.0
        distortion = rng.uniform(0.5, 2.5, size=(2, 16))
        rtaq_mask = np.zeros((2, 16), dtype=bool)
        rtaq_mask[0, 14] = True  # Pin cold-traffic expert 14 via RTAQ!

        cal_path = tmp_path / "cal.json"
        cal_path.write_text(
            json.dumps(
                {
                    "traffic_counts": traffic.tolist(),
                    "expert_distortion": distortion.tolist(),
                    "kl_frozen_layer": [1.2, 0.9],
                    "rtaq_mask": rtaq_mask.tolist(),
                }
            ),
            encoding="utf-8",
        )

        # Force multi-shard output via tight max_shard_bytes (~1 MiB)
        report = pack_mixed_bit_checkpoint(
            src_dir,
            out_dir,
            target_avg_bits=3.25,  # 8 hot slots across 32 total experts
            calibration_path=cal_path,
            max_shard_bytes=1 * 1024 * 1024,
            verify_routing=True,
            device="cpu",
        )

        assert report.num_layers == 2 and report.num_experts == 16
        assert report.achieved_avg_bits == 3.25
        assert sum(report.n_hot_per_layer) == 8
        assert report.all_routers_verified_exact is True
        assert report.permutation_max_abs_diff == 0.0
        assert report.hot_q4_preserved_bit_exact_layers == sum(1 for n in report.n_hot_per_layer if n > 0)
        assert len(report.output_shards) >= 2
        assert (out_dir / "model.safetensors.index.json").is_file()
        assert (out_dir / "expert_permutation.json").is_file()

        # Check config.json mixed_bit_experts + expert_permutation manifest
        cfg_out = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        mbe = cfg_out["mixed_bit_experts"]
        assert mbe["n_hot_per_layer"] == report.n_hot_per_layer
        assert len(mbe["expert_permutation"]) == 2
        manifest = json.loads((out_dir / "expert_permutation.json").read_text(encoding="utf-8"))
        assert manifest["new_to_old"] == mbe["expert_permutation"]
        assert manifest["rtaq_reserve_count"] == 1
        # Verify RTAQ-pinned expert 14 on L0 was placed inside [0, n_hot[0])!
        perm_l0 = manifest["new_to_old"][0]
        assert 14 in perm_l0[: report.n_hot_per_layer[0]]

        # Load packed checkpoint via fast_qwen4._checkpoint into Qwen4LanguageModel
        loaded = load_qwen4_model(out_dir, cold_head=False, cold_expert_offload_ratio="auto")
        try:
            # 1. Verify router bit-exact invariance (`max_abs_diff == 0.0`) on loaded model weights
            for li in range(cfg.num_layers if hasattr(cfg, "num_layers") else cfg.num_hidden_layers):
                perm_l = np.asarray(manifest["new_to_old"][li], dtype=np.int32)
                rep = verify_permutation_invariance(
                    meta["orig_routers"][li]["weight"],
                    loaded.layers[li].mlp.gate.weight,
                    perm_l,
                    top_k=cfg.num_experts_per_tok,
                    layer_idx=li,
                    n_hot=report.n_hot_per_layer[li],
                )
                assert rep.passed
                assert rep.max_full_logit_abs_diff == 0.0
                assert rep.max_topk_logit_abs_diff == 0.0
                assert rep.exact_mapped_id_match_rate == 1.0

                # 2. Verify hot Q4 experts are preserved BIT-FOR-BIT identically (0 double-quantization drift!)
                n_hot_l = report.n_hot_per_layer[li]
                sw = loaded.layers[li].mlp.switch_mlp
                assert sw.is_mixed_bit and sw.n_hot == n_hot_l
                if n_hot_l > 0:
                    hot_ids = mx.array(perm_l[:n_hot_l], dtype=mx.int32)
                    orig_gu = meta["orig_q4_experts"][li]["gate_up"]
                    orig_dn = meta["orig_q4_experts"][li]["down"]
                    assert np.array_equal(
                        np.asarray(sw.gate_up_proj_q4.weight), np.asarray(orig_gu[0][hot_ids])
                    )
                    assert np.array_equal(
                        np.asarray(sw.gate_up_proj_q4.scales.view(mx.uint16)),
                        np.asarray(orig_gu[1][hot_ids].view(mx.uint16)),
                    )
                    assert np.array_equal(
                        np.asarray(sw.gate_up_proj_q4.biases.view(mx.uint16)),
                        np.asarray(orig_gu[2][hot_ids].view(mx.uint16)),
                    )
                    assert np.array_equal(
                        np.asarray(sw.down_proj_q4.weight), np.asarray(orig_dn[0][hot_ids])
                    )
                    assert np.array_equal(
                        np.asarray(sw.down_proj_q4.scales.view(mx.uint16)),
                        np.asarray(orig_dn[1][hot_ids].view(mx.uint16)),
                    )
                    assert np.array_equal(
                        np.asarray(sw.down_proj_q4.biases.view(mx.uint16)),
                        np.asarray(orig_dn[2][hot_ids].view(mx.uint16)),
                    )

            # 3. Verify FP32 dequant oracle parity across B=1 and B=8
            _assert_loaded_switch_glu_matches_oracle(loaded, cfg, batches=(1, 8))

            # 4. Full Qwen4LanguageModel forward_hidden across B=1 and B=8
            for batch in (1, 8):
                toks = mx.array(
                    np.tile(np.arange(1, 6, dtype=np.int32)[None, :], (batch, 1)),
                    dtype=mx.int32,
                )
                h = loaded.forward_hidden(toks)
                mx.eval(h)
                assert h.shape == (batch, 5, cfg.hidden_size)
                assert np.all(np.isfinite(np.asarray(h.astype(mx.float32))))
        finally:
            loaded.close()
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize(
    "n_hot_plan",
    [
        [0, 0],     # Edge case: n_hot == 0 (all Q3)
        [16, 16],   # Edge case: n_hot == E (all Q4)
        [4, 4],     # Edge case: n_hot == 4 (mixed Q4 + Q3)
        [0, 16],    # Mixed-layer extreme: L0 pure Q3, L1 pure Q4
    ],
)
def test_pack_mixed_edge_cases_n_hot_0_4_E_cpu(tmp_path: Path, n_hot_plan: list[int]) -> None:
    """Verify n_hot == 0 (all Q3), n_hot == E (all Q4), and n_hot == 4 mixed round-trip & parity."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_config(num_layers=2, num_experts=16)
        src_dir = tmp_path / "src"
        out_dir = tmp_path / f"out_{n_hot_plan[0]}_{n_hot_plan[1]}"
        meta = _write_synthetic_qwen4_source(src_dir, cfg, quantize_experts_q4=True, seed=303)

        report = pack_mixed_bit_checkpoint(
            src_dir,
            out_dir,
            n_hot_per_layer=n_hot_plan,
            verify_routing=True,
            device="cpu",
        )
        assert report.n_hot_per_layer == n_hot_plan
        assert report.all_routers_verified_exact is True
        assert report.permutation_max_abs_diff == 0.0

        loaded = load_qwen4_model(out_dir, cold_head=False)
        try:
            for li, nh in enumerate(n_hot_plan):
                sw = loaded.layers[li].mlp.switch_mlp
                assert sw.is_mixed_bit and sw.n_hot == nh
                if nh == 0:
                    assert sw.get("gate_up_proj_q4") is None and sw.get("down_proj_q4") is None
                    assert sw.get("gate_up_proj_q3") is not None
                elif nh == cfg.num_experts:
                    assert sw.get("gate_up_proj_q3") is None and sw.get("down_proj_q3") is None
                    assert sw.get("gate_up_proj_q4") is not None
                else:
                    assert sw.get("gate_up_proj_q4") is not None and sw.get("gate_up_proj_q3") is not None
            _assert_loaded_switch_glu_matches_oracle(loaded, cfg, batches=(1, 8))

            # For n_hot == E (all Q4, zero cold quantization), packed full-model hidden must match source model!
            # Use fp32_router=True so tiny synthetic N(0, 0.03) weights do not hit artificial BF16 argpartition ties.
            if all(nh == cfg.num_experts for nh in n_hot_plan):
                src_model = load_qwen4_model(src_dir, cold_head=False, fp32_router=True)
                pck_model = load_qwen4_model(out_dir, cold_head=False, fp32_router=True)
                try:
                    toks = mx.array([[1, 7, 13, 21]], dtype=mx.int32)
                    h_src = src_model.forward_hidden(toks)
                    h_pck = pck_model.forward_hidden(toks)
                    mx.eval(h_src, h_pck)
                    cos, max_d = _cos_and_max_diff(h_pck, np.asarray(h_src.astype(mx.float32)))
                    assert cos >= 0.99995, f"All-Q4 permutation changed full-model hidden: cos={cos:.8f}"
                    assert max_d <= 2e-2, f"All-Q4 permutation max_d={max_d:.6f}"
                finally:
                    src_model.close()
                    pck_model.close()
        finally:
            loaded.close()
    finally:
        mx.set_default_device(prev_dev)


def test_pack_mixed_rejects_quantized_router_and_allows_explicit_override_cpu(tmp_path: Path) -> None:
    """Enforce `mlp.gate >= BF16` by default; fail loudly on quantized routers unless overridden."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_config(num_layers=2, num_experts=16)
        src_dir = tmp_path / "src_quant_router"
        _write_synthetic_qwen4_source(
            src_dir, cfg, quantize_experts_q4=True, quantize_router_layer=1, seed=404
        )

        with pytest.raises(ValueError, match="quantized MoE router detected.*mlp.gate must be >= BF16"):
            pack_mixed_bit_checkpoint(
                src_dir,
                tmp_path / "should_fail",
                n_hot_per_layer=[4, 4],
                device="cpu",
            )

        # Explicit override succeeds
        out_ok = tmp_path / "override_ok"
        rep = pack_mixed_bit_checkpoint(
            src_dir,
            out_ok,
            n_hot_per_layer=[4, 4],
            allow_quantized_router=True,
            device="cpu",
        )
        assert rep.n_hot_per_layer == [4, 4]
        assert (out_ok / "config.json").is_file()
    finally:
        mx.set_default_device(prev_dev)


def test_pack_mixed_dense_bf16_source_and_calibration_flow_cpu(tmp_path: Path) -> None:
    """Verify BF16 dense source packing, calibration without distortion (auto-shard distortion), and built-in calibrator."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_config(num_layers=2, num_experts=16)
        src_dir = tmp_path / "src_bf16"
        _write_synthetic_qwen4_source(
            src_dir, cfg, quantize_experts_q4=False, add_router_bias=False, seed=505
        )

        # 1. Built-in lightweight calibrator over token sequences
        seqs = [
            [1, 5, 11, 17, 23, 29, 31, 37],
            [2, 6, 12, 18, 24, 30, 32, 38],
        ]
        cal = calibrate_qwen4_mixed_bit(src_dir, token_sequences=seqs, device="cpu")
        assert cal.traffic_counts.shape == (2, 16)
        assert float(np.sum(cal.traffic_counts)) == 2 * (8 + 8) * cfg.num_experts_per_tok
        assert cal.expert_distortion is not None and cal.expert_distortion.shape == (2, 16)
        assert np.all(cal.expert_distortion > 0.0)

        # 2. Packing from BF16 source with calibration JSON that omits distortion -> auto-computes shard distortion
        cal_no_dist = tmp_path / "traffic_only.json"
        cal_no_dist.write_text(
            json.dumps({"traffic_counts": cal.traffic_counts.tolist()}),
            encoding="utf-8",
        )
        out_dir = tmp_path / "packed_bf16"
        rep = pack_mixed_bit_checkpoint(
            src_dir,
            out_dir,
            target_avg_bits=3.5,
            calibration_path=cal_no_dist,
            force_full_layers=[1],  # Pin L1 to 100% Q4 (16/16 experts -> exactly 3.5 avg bits)
            device="cpu",
        )
        assert rep.n_hot_per_layer == [0, 16]
        assert rep.force_full_layers == [1]
        assert "shard_distortion" in rep.calibration_source
        assert rep.all_routers_verified_exact is True
        assert rep.permutation_max_abs_diff == 0.0

        # Shard distortion standalone helper matches shape & positivity
        dist_check = compute_expert_distortion_from_shards(src_dir, device="cpu")
        assert dist_check.shape == (2, 16) and np.all(dist_check > 0.0)

        # Also verify router-bias permutation bit-exactness when a checkpoint includes mlp.gate.bias
        src_bias = tmp_path / "src_bias"
        _write_synthetic_qwen4_source(
            src_bias, cfg, quantize_experts_q4=True, add_router_bias=True, seed=506
        )
        rep_bias = pack_mixed_bit_checkpoint(
            src_bias,
            tmp_path / "packed_bias",
            n_hot_per_layer=[4, 8],
            verify_routing=True,
            device="cpu",
        )
        assert rep_bias.all_routers_verified_exact is True
        assert rep_bias.permutation_max_abs_diff == 0.0
    finally:
        mx.set_default_device(prev_dev)


def test_verify_permutation_invariance_detects_corrupted_router_cpu() -> None:
    """verify_permutation_invariance must pass with 0.0 diff on exact perm and fail on wrong perm."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(606)
        w = mx.array((rng.standard_normal((16, 256)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
        b = mx.array((rng.standard_normal((16,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        perm = rng.permutation(16).astype(np.int32)
        wp = w[mx.array(perm)]
        bp = b[mx.array(perm)]
        mx.eval(w, b, wp, bp)

        ok = verify_permutation_invariance(w, wp, perm, bias_orig=b, bias_perm=bp, top_k=4)
        assert ok.passed
        assert ok.max_full_logit_abs_diff == 0.0
        assert ok.max_topk_logit_abs_diff == 0.0
        assert ok.exact_mapped_id_match_rate == 1.0

        # Swap two rows in perm -> must fail loudly!
        bad_perm = perm.copy()
        bad_perm[0], bad_perm[1] = bad_perm[1], bad_perm[0]
        bad = verify_permutation_invariance(w, wp, bad_perm, bias_orig=b, bias_perm=bp, top_k=4)
        assert not bad.passed
        assert bad.max_full_logit_abs_diff > 0.0
    finally:
        mx.set_default_device(prev_dev)


def test_cli_pack_mixed_subcommand_roundtrip_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-qwen4 pack-mixed` CLI end-to-end invocation and reload."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_config(num_layers=2, num_experts=16)
        src_dir = tmp_path / "cli_src"
        out_dir = tmp_path / "cli_out"
        _write_synthetic_qwen4_source(src_dir, cfg, quantize_experts_q4=True, seed=707)
        # Include auxiliary tokenizer files to verify they are copied verbatim
        (src_dir / "tiktoken.model").write_text("dummy-vocab\n", encoding="utf-8")
        (src_dir / "tokenizer_config.json").write_text('{"model_max_length": 32768}\n', encoding="utf-8")

        cal_path = tmp_path / "cli_cal.json"
        cal_path.write_text(
            json.dumps(
                MixedBitCalibration(
                    traffic_counts=np.ones((2, 16), dtype=np.float64),
                    expert_distortion=np.arange(1, 33, dtype=np.float64).reshape(2, 16),
                ).to_json_dict()
            ),
            encoding="utf-8",
        )

        rc = cli_module.main(
            [
                "pack-mixed",
                "--model",
                str(src_dir),
                "--output",
                str(out_dir),
                "--target-bits",
                "3.25",
                "--calibration",
                str(cal_path),
                "--force-full-layers",
                "none",
                "--device",
                "cpu",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["achieved_avg_bits"] == 3.25
        assert payload["all_routers_verified_exact"] is True
        assert payload["permutation_max_abs_diff"] == 0.0
        assert sum(payload["n_hot_per_layer"]) == 8
        assert (out_dir / "tiktoken.model").read_text(encoding="utf-8") == "dummy-vocab\n"
        assert (out_dir / "tokenizer_config.json").is_file()

        loaded = load_qwen4_model(out_dir, cold_head=False)
        try:
            _assert_loaded_switch_glu_matches_oracle(loaded, cfg, batches=(1, 8))
        finally:
            loaded.close()
    finally:
        mx.set_default_device(prev_dev)


def test_default_l24_l25_floor_and_duorate_regimes_40l_cpu() -> None:
    """Verify 40L Qwen4-35B default L24-25 factual floor, RTAQ 2% reserve, and DuoRate storage vs decode_read."""
    from fast_qwen4.packager import _solve_allocation_plan

    cfg_40l = Qwen4Config(num_hidden_layers=40, num_experts=256)
    rng = np.random.default_rng(808)
    # Steep Zipf traffic favoring low expert IDs vs distortion favoring high expert IDs
    zipf = 1000.0 / (np.arange(1, 257, dtype=np.float64) ** 1.4)
    traffic = np.tile(zipf[None, :], (40, 1))
    distortion = np.tile(np.linspace(0.2, 4.0, 256)[None, :], (40, 1))
    rtaq_scores = np.zeros((40, 256), dtype=np.float64)
    rtaq_scores[5, 250] = 999.0  # Strong </think>-termination expert

    cal = MixedBitCalibration(
        traffic_counts=traffic,
        expert_distortion=distortion,
        kl_frozen_layer=np.ones((40,), dtype=np.float64),
        rtaq_scores=rtaq_scores,
        source="synthetic_40l",
    )

    plan_store = _solve_allocation_plan(
        cfg_40l,
        cal,
        target_avg_bits=3.25,
        budget_regime="storage",
        pi_gamma=1.0,
        impute_unvisited="median",
        force_full_layers=None,  # Auto-applies DEFAULT_FACTUAL_FLOOR_LAYERS = (24, 25)!
        rtaq_reserve_frac=0.02,
        n_hot_per_layer=None,
        permutations=None,
    )
    assert plan_store["force_full_layers"] == [24, 25]
    assert int(plan_store["n_hot"][24]) == 256
    assert int(plan_store["n_hot"][25]) == 256
    assert plan_store["avg_bits"] == 3.25
    # RTAQ-pinned expert 250 on layer 5 must be inside [0, n_hot[5])
    assert 250 in plan_store["new_to_old"][5, : int(plan_store["n_hot"][5])].tolist()

    plan_read = _solve_allocation_plan(
        cfg_40l,
        cal,
        target_avg_bits=3.25,
        budget_regime="decode_read",
        pi_gamma=1.0,
        impute_unvisited="median",
        force_full_layers=[24, 25],
        rtaq_reserve_frac=0.0,
        n_hot_per_layer=None,
        permutations=None,
    )
    # In decode_read (uniform pi), highest-distortion high expert IDs dominate;
    # in storage (Zipf pi), highest-traffic low expert IDs dominate!
    hot_store_l0 = set(plan_store["new_to_old"][0, : int(plan_store["n_hot"][0])].tolist())
    hot_read_l0 = set(plan_read["new_to_old"][0, : int(plan_read["n_hot"][0])].tolist())
    assert hot_store_l0 != hot_read_l0
    assert 0 in hot_store_l0 and 255 in hot_read_l0


def test_cli_pack_mixed_validation_errors_cpu(tmp_path: Path) -> None:
    """Invalid pack-mixed CLI flags fail cleanly with SystemExit(2)."""
    with pytest.raises(SystemExit) as exc1:
        cli_module.main(
            [
                "pack-mixed",
                "--model",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--target-bits",
                "4.5",
            ]
        )
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        cli_module.main(
            [
                "pack-mixed",
                "--model",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--calibration",
                str(tmp_path / "cal.json"),
                "--calibrate",
            ]
        )
    assert exc2.value.code == 2

