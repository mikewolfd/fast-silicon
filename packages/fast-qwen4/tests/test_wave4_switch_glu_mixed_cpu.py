"""Stage B parity & checkpoint loader tests for mixed-bit `_SwitchGLU` (`fs-w3ie`)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import (
    Qwen4Config,
    Qwen4LanguageModel,
    load_qwen4_model,
)
from fast_qwen4._checkpoint import _bind_mixed_switch_glu, _expert_layout
from fast_qwen4.model import _ExpertProjection, _SwitchGLU


def _make_quant_proj(
    w_bf16: mx.array, *, bits: int
) -> _ExpertProjection:
    e_cnt, out_dim, in_dim = (int(d) for d in w_bf16.shape)
    wq, sq, bq = mx.quantize(w_bf16, group_size=64, bits=bits, mode="affine")
    proj = _ExpertProjection(e_cnt, out_dim, in_dim)
    proj.spec = {"group_size": 64, "bits": bits, "mode": "affine"}
    proj.weight = wq
    proj.scales = sq
    proj.biases = bq
    return proj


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
        gu = cache_gu[int(eid)] @ x_f32[m // top_k]
        g, u = gu[:interm_dim], gu[interm_dim:]
        mid = (g / (1.0 + np.exp(-g))) * u
        out[m] = cache_dn[int(eid)] @ mid
    return out.reshape(*experts.shape, k_dim)


def _cos_and_max_diff(got: mx.array, ref_f32: np.ndarray) -> tuple[float, float]:
    g = np.asarray(got.astype(mx.float32)).reshape(-1)
    r = ref_f32.reshape(-1)
    cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-12))
    max_d = float(np.max(np.abs(g - r)))
    return cos, max_d


@pytest.fixture(scope="module")
def qwen4_35b_switch_weights():
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(20261208)
        e_cnt, k_dim, interm_dim = 256, 2048, 512
        w_gu = mx.array(
            (rng.standard_normal((e_cnt, 2 * interm_dim, k_dim)) * 0.02).astype(np.float32),
            dtype=mx.bfloat16,
        )
        w_dn = mx.array(
            (rng.standard_normal((e_cnt, k_dim, interm_dim)) * 0.02).astype(np.float32),
            dtype=mx.bfloat16,
        )
        gu4 = mx.quantize(w_gu, group_size=64, bits=4, mode="affine")
        gu3 = mx.quantize(w_gu, group_size=64, bits=3, mode="affine")
        dn4 = mx.quantize(w_dn, group_size=64, bits=4, mode="affine")
        dn3 = mx.quantize(w_dn, group_size=64, bits=3, mode="affine")
        mx.eval(*gu4, *gu3, *dn4, *dn3)
        del w_gu, w_dn
        yield {
            "E": e_cnt,
            "K": k_dim,
            "I": interm_dim,
            "gu4": gu4,
            "gu3": gu3,
            "dn4": dn4,
            "dn3": dn3,
        }
    finally:
        mx.clear_cache()
        mx.set_default_device(prev_dev)


def _build_mixed_switch_glu(weights: dict, n_hot: int) -> _SwitchGLU:
    e_cnt, k_dim, interm_dim = weights["E"], weights["K"], weights["I"]
    cfg = Qwen4Config(
        hidden_size=k_dim,
        moe_intermediate_size=interm_dim,
        num_experts=e_cnt,
        num_experts_per_tok=8,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        ple_layer_ids=[],
    )
    sw = _SwitchGLU(cfg)

    def _wrap(tup, n_rows: int, out_dim: int, in_dim: int, bits: int) -> _ExpertProjection | None:
        if n_rows <= 0:
            return None
        proj = _ExpertProjection(n_rows, out_dim, in_dim)
        proj.spec = {"group_size": 64, "bits": bits, "mode": "affine"}
        proj.weight, proj.scales, proj.biases = tup
        return proj

    gu_q4 = _wrap(tuple(t[:n_hot] for t in weights["gu4"]), n_hot, 2 * interm_dim, k_dim, 4) if n_hot > 0 else None
    dn_q4 = _wrap(tuple(t[:n_hot] for t in weights["dn4"]), n_hot, k_dim, interm_dim, 4) if n_hot > 0 else None
    n_cold = e_cnt - n_hot
    gu_q3 = _wrap(tuple(t[n_hot:] for t in weights["gu3"]), n_cold, 2 * interm_dim, k_dim, 3) if n_cold > 0 else None
    dn_q3 = _wrap(tuple(t[n_hot:] for t in weights["dn3"]), n_cold, k_dim, interm_dim, 3) if n_cold > 0 else None
    return sw.configure_mixed_bit(
        n_hot=n_hot,
        num_experts=e_cnt,
        gate_up_proj_q4=gu_q4,
        gate_up_proj_q3=gu_q3,
        down_proj_q4=dn_q4,
        down_proj_q3=dn_q3,
    )


@pytest.mark.parametrize("m_tasks", [8, 16, 32, 64, 96])
@pytest.mark.parametrize("n_hot", [0, 1, 51, 256])
def test_switch_glu_mixed_bit_call_and_forward_sorted_parity(
    qwen4_35b_switch_weights,
    m_tasks: int,
    n_hot: int,
) -> None:
    """Verify `_SwitchGLU.__call__` & `forward_sorted` parity vs FP32 oracle for M=8..96 & edge n_hot."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        top_k = 8
        batch = m_tasks // top_k
        e_cnt = qwen4_35b_switch_weights["E"]
        k_dim = qwen4_35b_switch_weights["K"]
        sw = _build_mixed_switch_glu(qwen4_35b_switch_weights, n_hot)
        assert sw.is_mixed_bit and sw.n_hot == n_hot
        assert "gate_up_proj" not in sw and "down_proj" not in sw

        rng = np.random.default_rng(7700 + m_tasks * 13 + n_hot)
        x = mx.array((rng.standard_normal((batch, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        probs = 1.0 / (np.arange(1, e_cnt + 1, dtype=np.float64) ** 1.35)
        probs /= probs.sum()
        eids_np = np.stack(
            [rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(batch)],
            axis=0,
        ).astype(np.uint32)
        bnd = max(0, min(e_cnt - 1, n_hot))
        eids_np[0, :4] = np.array([0, max(0, bnd - 1), bnd, e_cnt - 1], dtype=np.uint32)
        experts = mx.array(eids_np, dtype=mx.uint32)
        mx.eval(x, experts)

        got_call = sw(x, experts)
        down_sorted, inv_order = sw.forward_sorted(x, experts)
        got_sorted = down_sorted[inv_order].reshape(*experts.shape, k_dim)
        mx.eval(got_call, got_sorted)

        ref = _fp32_switch_glu_oracle(x, sw, experts)
        cos_c, max_c = _cos_and_max_diff(got_call, ref)
        cos_s, max_s = _cos_and_max_diff(got_sorted, ref)

        assert got_call.shape == (batch, top_k, k_dim)
        assert down_sorted.shape == (m_tasks, 1, k_dim)
        assert inv_order.shape == (m_tasks,) and inv_order.dtype == mx.uint32
        assert max_c <= 1e-3, f"__call__ M={m_tasks}, n_hot={n_hot}: max_d={max_c:.6f}"
        assert cos_c >= 0.99999, f"__call__ M={m_tasks}, n_hot={n_hot}: cos={cos_c:.8f}"
        assert max_s <= 1e-3, f"forward_sorted M={m_tasks}, n_hot={n_hot}: max_d={max_s:.6f}"
        assert cos_s >= 0.99999, f"forward_sorted M={m_tasks}, n_hot={n_hot}: cos={cos_s:.8f}"
        # __call__ and forward_sorted must agree bit-for-bit
        assert float(mx.max(mx.abs(got_call - got_sorted)).item()) == 0.0
    finally:
        mx.set_default_device(prev_dev)


def _tiny_mixed_config(num_layers: int = 3, num_experts: int = 8) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=128,
        vocab_size=192,
        num_hidden_layers=num_layers,
        layer_types=["linear_attention", "full_attention", "linear_attention"][:num_layers],
        hc_lowrank=64,
        ple_layer_ids=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )


def _write_mixed_checkpoint(
    directory: Path,
    cfg: Qwen4Config,
    n_hot_per_layer: list[int],
    *,
    split_gate_up_layer: int | None = None,
    embed_n_hot_tensor: bool = False,
    include_config_meta: bool = True,
) -> Qwen4LanguageModel:
    """Create a real safetensors Qwen4 checkpoint with mixed-bit SwitchGLU layers."""
    rng = np.random.default_rng(1337)
    ref = Qwen4LanguageModel(cfg)
    ref.apply(
        lambda w: mx.array((rng.standard_normal(w.shape) * 0.02).astype(np.float32), dtype=mx.bfloat16)
        if w.dtype in (mx.float32, mx.bfloat16, mx.float16)
        else w
    )
    mx.eval(ref.parameters())

    flat = dict(tree_flatten(ref.parameters()))
    e_cnt = cfg.num_experts
    h, i = cfg.hidden_size, cfg.moe_intermediate_size

    for li, n_hot in enumerate(n_hot_per_layer):
        prefix = f"layers.{li}.mlp.switch_mlp."
        gu_bf = flat.pop(prefix + "gate_up_proj.weight")
        dn_bf = flat.pop(prefix + "down_proj.weight")

        if n_hot > 0:
            if split_gate_up_layer == li:
                g4 = mx.quantize(gu_bf[:n_hot, :i, :], group_size=64, bits=4, mode="affine")
                u4 = mx.quantize(gu_bf[:n_hot, i:, :], group_size=64, bits=4, mode="affine")
                for sub, arr in zip(("weight", "scales", "biases"), g4):
                    flat[prefix + f"gate_proj_q4.{sub}"] = arr
                for sub, arr in zip(("weight", "scales", "biases"), u4):
                    flat[prefix + f"up_proj_q4.{sub}"] = arr
            else:
                gu4 = mx.quantize(gu_bf[:n_hot], group_size=64, bits=4, mode="affine")
                for sub, arr in zip(("weight", "scales", "biases"), gu4):
                    flat[prefix + f"gate_up_proj_q4.{sub}"] = arr
            dn4 = mx.quantize(dn_bf[:n_hot], group_size=64, bits=4, mode="affine")
            for sub, arr in zip(("weight", "scales", "biases"), dn4):
                flat[prefix + f"down_proj_q4.{sub}"] = arr

        if n_hot < e_cnt:
            if split_gate_up_layer == li:
                g3 = mx.quantize(gu_bf[n_hot:, :i, :], group_size=64, bits=3, mode="affine")
                u3 = mx.quantize(gu_bf[n_hot:, i:, :], group_size=64, bits=3, mode="affine")
                for sub, arr in zip(("weight", "scales", "biases"), g3):
                    flat[prefix + f"gate_proj_q3.{sub}"] = arr
                for sub, arr in zip(("weight", "scales", "biases"), u3):
                    flat[prefix + f"up_proj_q3.{sub}"] = arr
            else:
                gu3 = mx.quantize(gu_bf[n_hot:], group_size=64, bits=3, mode="affine")
                for sub, arr in zip(("weight", "scales", "biases"), gu3):
                    flat[prefix + f"gate_up_proj_q3.{sub}"] = arr
            dn3 = mx.quantize(dn_bf[n_hot:], group_size=64, bits=3, mode="affine")
            for sub, arr in zip(("weight", "scales", "biases"), dn3):
                flat[prefix + f"down_proj_q3.{sub}"] = arr

        if embed_n_hot_tensor:
            flat[prefix + "n_hot"] = mx.array([n_hot], dtype=mx.uint32)

    mx.eval(flat)
    cfg_dict = asdict(cfg)
    # Global quantization=4b simulates real oQ4e-based checkpoints where Q3 cold shards coexist!
    cfg_dict["quantization"] = {"group_size": 64, "bits": 4}
    if include_config_meta:
        cfg_dict["mixed_bit_experts"] = {"n_hot_per_layer": list(n_hot_per_layer)}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    mx.save_safetensors(str(directory / "model.safetensors"), flat)
    return ref


def test_checkpoint_loader_mixed_bit_roundtrip_and_uniform_preservation_cpu(tmp_path: Path) -> None:
    """Verify full `load_qwen4_model` round-trip for mixed-bit layers (n_hot=0, mid, E) & uniform checkpoints."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _tiny_mixed_config(num_layers=3, num_experts=8)
        n_hot_plan = [8, 3, 0]  # L0=pure Q4, L1=mixed Q4+Q3 (split gate/up!), L2=pure Q3
        ckpt_dir = tmp_path / "mixed_ckpt"
        _write_mixed_checkpoint(
            ckpt_dir,
            cfg,
            n_hot_plan,
            split_gate_up_layer=1,
            embed_n_hot_tensor=True,
            include_config_meta=True,
        )

        loaded = load_qwen4_model(ckpt_dir, cold_head=False, cold_expert_offload_ratio="auto")
        assert loaded._expert_offload_pool is None
        assert loaded._cold_expert_offload_ratio == 0.0
        for li, expected_n_hot in enumerate(n_hot_plan):
            sw = loaded.layers[li].mlp.switch_mlp
            assert sw.is_mixed_bit and sw.n_hot == expected_n_hot
            assert "gate_up_proj" not in sw and "down_proj" not in sw
            if expected_n_hot > 0:
                assert sw.gate_up_proj_q4.spec == {"group_size": 64, "bits": 4, "mode": "affine"}
                assert int(sw.gate_up_proj_q4.weight.shape[0]) == expected_n_hot
            else:
                assert sw.get("gate_up_proj_q4") is None
            if expected_n_hot < cfg.num_experts:
                assert sw.gate_up_proj_q3.spec == {"group_size": 64, "bits": 3, "mode": "affine"}
                assert int(sw.gate_up_proj_q3.weight.shape[0]) == cfg.num_experts - expected_n_hot
            else:
                assert sw.get("gate_up_proj_q3") is None

        # Forward pass on loaded model (both single-token decode and multi-token prefill!)
        toks_prefill = mx.array([[1, 5, 9, 12, 3]], dtype=mx.int32)
        h_prefill = loaded.forward_hidden(toks_prefill)
        mx.eval(h_prefill)
        assert h_prefill.shape == (1, 5, cfg.hidden_size)
        assert np.all(np.isfinite(np.asarray(h_prefill.astype(mx.float32))))

        cache = loaded.make_cache(8)
        h_dec = loaded.forward_hidden(toks_prefill[:, :1], cache)
        mx.eval(h_dec)
        assert h_dec.shape == (1, 1, cfg.hidden_size)
        assert np.all(np.isfinite(np.asarray(h_dec.astype(mx.float32))))

        # Explicit metadata mismatch must fail loudly
        bad_dir = tmp_path / "bad_meta_ckpt"
        _write_mixed_checkpoint(bad_dir, cfg, [8, 3, 0], include_config_meta=False)
        cfg_json = json.loads((bad_dir / "config.json").read_text())
        cfg_json["mixed_bit_experts"] = {"n_hot_per_layer": [8, 5, 0]}  # wrong n_hot for L1!
        (bad_dir / "config.json").write_text(json.dumps(cfg_json))
        with pytest.raises(ValueError, match="metadata n_hot=5 != Q4 expert count 3"):
            load_qwen4_model(bad_dir, cold_head=False)

        # Uniform BF16 checkpoint remains 100% bit-exact untouched
        unif_dir = tmp_path / "uniform_ckpt"
        unif_dir.mkdir()
        ref_unif = Qwen4LanguageModel(cfg)
        mx.eval(ref_unif.parameters())
        (unif_dir / "config.json").write_text(json.dumps(asdict(cfg)))
        mx.save_safetensors(str(unif_dir / "model.safetensors"), dict(tree_flatten(ref_unif.parameters())))
        loaded_unif = load_qwen4_model(unif_dir, cold_head=False)
        assert not loaded_unif.layers[0].mlp.switch_mlp.is_mixed_bit
        h_ref = ref_unif.forward_hidden(toks_prefill)
        h_got = loaded_unif.forward_hidden(toks_prefill)
        mx.eval(h_ref, h_got)
        assert float(mx.max(mx.abs(h_ref - h_got)).item()) == 0.0
    finally:
        mx.set_default_device(prev_dev)


def test_bind_mixed_switch_glu_rejects_conflicting_uniform_tensors_cpu() -> None:
    """Mixing uniform and mixed-bit SwitchGLU tensors in the same layer raises cleanly."""
    cfg = _tiny_mixed_config(num_layers=1, num_experts=4)
    sw = _SwitchGLU(cfg)
    values = {
        "mlp.switch_mlp.gate_up_proj.weight": mx.zeros((4, 128, 128)),
        "mlp.switch_mlp.gate_up_proj_q4.weight": mx.zeros((2, 128, 16), dtype=mx.uint32),
    }
    names = {k: k for k in values}
    _expert_layout(cfg, values, names)
    with pytest.raises(ValueError, match="Conflicting uniform and mixed-bit"):
        _bind_mixed_switch_glu(cfg, sw, 0, values, names)
