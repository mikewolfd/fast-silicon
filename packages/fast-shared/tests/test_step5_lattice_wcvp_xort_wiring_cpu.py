"""Pure-CPU unit tests for Step 5 wiring (`fs-qiq5`, `fs-4egx`, `fs-9srx`).

Strictly forces `mx.set_default_device(mx.cpu)` so zero Metal GPU work runs.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


from fast_shared import xor_trellis_metal
from fast_shared.e8_lattice import (
    FastE8SwitchGLUAdapter,
    discover_e8_layer_files,
    install_e8_adapters_from_dir,
    quantize_e8_block,
    quantize_e8_layer_weights,
    save_e8_model_dir,
)
from fast_shared.l5_io import (
    _select_l5_linear_with_optional_h_diag,
    collect_h_diag_map,
    discover_l5_layer_files,
    install_l5_adapters_from_dir,
    save_l5_model_dir,
)
from fast_shared.l5_lattice import quantize_l5_fused_g64_np
from fast_shared.l5_metal import FastL5SwitchGLUAdapter, L5Linear, quantize_l5_layer_weights
from fast_shared.weighted_cvp import (
    nearest_d8_warped_4_weighted,
    quantize_e8_2b_wc1_c_weighted,
    quantize_e8_weighted_cvp,
    quantize_l5_r4_weighted_cvp,
    quantize_l5_weighted_cvp_stacked,
    weighted_h_error,
)
from fast_shared.xort_io import (
    FastXortSwitchGLUAdapter,
    XortLinear,
    discover_xort_layer_files,
    install_xort_adapters_from_dir,
    save_xort_model_dir,
)


class _ToySwitchProj(nn.Module):
    def __init__(self, w: mx.array) -> None:
        super().__init__()
        self.weight = w


class _ToySwitchMLP(nn.Module):
    def __init__(self, e: int, n_mid: int, k: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.gate_up_proj = _ToySwitchProj(mx.array((rng.standard_normal((e, 2 * n_mid, k)) * 0.05).astype(np.float32)))
        self.down_proj = _ToySwitchProj(mx.array((rng.standard_normal((e, k, n_mid)) * 0.05).astype(np.float32)))


class _ToyMoELayer(nn.Module):
    def __init__(self, e: int, n_mid: int, k: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.switch_mlp = _ToySwitchMLP(e, n_mid, k, rng)


class _ToyDenseAttn(nn.Module):
    def __init__(self, d: int, rng: np.random.Generator) -> None:
        super().__init__()
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = nn.Linear(d, d, bias=False)
            lin.weight = mx.array((rng.standard_normal((d, d)) * 0.05).astype(np.float32))
            setattr(self, attr, lin)


class _ToyDenseMLP(nn.Module):
    def __init__(self, d: int, inter: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)
        self.gate_proj.weight = mx.array((rng.standard_normal((inter, d)) * 0.05).astype(np.float32))
        self.up_proj.weight = mx.array((rng.standard_normal((inter, d)) * 0.05).astype(np.float32))
        self.down_proj.weight = mx.array((rng.standard_normal((d, inter)) * 0.05).astype(np.float32))


class _ToyDenseLayer(nn.Module):
    def __init__(self, d: int, inter: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.self_attn = _ToyDenseAttn(d, rng)
        self.mlp = _ToyDenseMLP(d, inter, rng)


class _ToyModel:
    def __init__(self, layers: list[Any]) -> None:
        self.layers = layers


def test_weighted_cvp_delegation_shims_exact_parity() -> None:
    """Verify fs-qiq5 h_diag delegation in e8_lattice, l5_lattice, and l5_metal matches weighted_cvp bit-for-bit."""
    rng = np.random.default_rng(42)
    w_e8 = (rng.standard_normal((2, 8, 64)) * 0.08).astype(np.float32)
    h_64 = (np.exp(rng.normal(0.0, 1.5, size=(64,)))).astype(np.float32)

    # Raw headerless quantize_e8_block defaults to compand_mode='none' (matching dequantize_e8_np),
    # while explicit compand_mode='auto' selects wc1_c weighted CVP for symmetric E8-2b.
    c1, s1 = quantize_e8_block(w_e8, bits=2, symmetric=True, h_diag=h_64)
    c2, s2 = quantize_e8_weighted_cvp(w_e8, h_64, bits=2, symmetric=True, return_mlx=True)
    mx.eval(c1, s1, c2, s2)
    np.testing.assert_array_equal(np.asarray(c1), np.asarray(c2))
    np.testing.assert_array_equal(np.asarray(s1).view(np.uint16), np.asarray(s2).view(np.uint16))

    c1_auto, s1_auto = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="auto", h_diag=h_64)
    c3_wc_ref, s3_wc_ref = quantize_e8_2b_wc1_c_weighted(w_e8, h_64, return_mlx=True)
    mx.eval(c1_auto, s1_auto, c3_wc_ref, s3_wc_ref)
    np.testing.assert_array_equal(np.asarray(c1_auto), np.asarray(c3_wc_ref))
    np.testing.assert_array_equal(np.asarray(s1_auto).view(np.uint16), np.asarray(s3_wc_ref).view(np.uint16))

    c3, s3, st3 = quantize_e8_layer_weights(
        w_e8, bits=2, apply_fwht=False, symmetric=True, compand_mode="none", h_diag=h_64, return_stats=True
    )
    mx.eval(c3, s3)
    np.testing.assert_array_equal(np.asarray(c3), np.asarray(c2))
    assert np.isfinite(st3.sqnr_db)

    c3_auto, s3_auto, st3_auto = quantize_e8_layer_weights(
        w_e8, bits=2, apply_fwht=False, symmetric=True, h_diag=h_64, return_stats=True
    )
    mx.eval(c3_auto, s3_auto)
    np.testing.assert_array_equal(np.asarray(c3_auto), np.asarray(c3_wc_ref))
    np.testing.assert_array_equal(np.asarray(s3_auto).view(np.uint16), np.asarray(s3_wc_ref).view(np.uint16))
    assert np.isfinite(st3_auto.sqnr_db)

    w_l5 = (rng.standard_normal((8, 64)) * 0.08).astype(np.float32)
    # Raw headerless L5 encoders default dual_grid=False (matching dequantize_l5_fused_g64_np / qmm_l5),
    # while explicit dual_grid='auto' resolves to True on symmetric R4/R5.
    f_lat_def = quantize_l5_fused_g64_np(w_l5, box_bits=4, fwht_block=0, h_diag=h_64)
    f_ref = quantize_l5_r4_weighted_cvp(w_l5, h_64, use_gpu=False, return_mlx=False)
    np.testing.assert_array_equal(f_lat_def, f_ref)

    f_lat_auto = quantize_l5_fused_g64_np(w_l5, box_bits=4, fwht_block=0, dual_grid="auto", h_diag=h_64)
    f_ref_dg = quantize_l5_weighted_cvp_stacked(
        w_l5, h_64, box_bits=4, dual_grid=True, gauge_mode="rms", use_gpu=False, return_mlx=False
    )
    np.testing.assert_array_equal(f_lat_auto, f_ref_dg)

    # quantize_l5_layer_weights auto-selects input_transform='none' when h_diag is provided,
    # keeping dual_grid=False by default and supporting explicit dual_grid='auto'!
    f_met_def, st_met = quantize_l5_layer_weights(w_l5, box_bits=4, h_diag=h_64, return_stats=True)
    f_met_auto, st_met_auto = quantize_l5_layer_weights(
        w_l5, box_bits=4, dual_grid="auto", h_diag=h_64, return_stats=True
    )
    mx.eval(f_met_def, f_met_auto)
    np.testing.assert_array_equal(np.asarray(f_met_def), f_ref)
    np.testing.assert_array_equal(np.asarray(f_met_auto), f_ref_dg)
    assert np.isfinite(st_met_auto.sqnr_db) and np.isfinite(st_met.sqnr_db)

    # Explicit input_transform='fwht64' alongside h_diag still fails closed with ValueError.
    with pytest.raises(ValueError, match="input_transform='none'"):
        quantize_l5_layer_weights(w_l5, box_bits=4, input_transform="fwht64", h_diag=h_64)


def test_collect_h_diag_map_and_l5_io_adaptive_esg_roundtrip(tmp_path: Path) -> None:
    """Verify collect_h_diag_map prefix dedup + save_l5_model_dir adaptive FWHT gate & ESG_32."""
    # Prefix dedup: sequence 0 has [100, 100] prefix + [1, 1] body; sequence 1 repeats prefix [100, 100] + [2, 2] body
    seq0 = np.array([[100.0] * 64, [100.0] * 64, [1.0] * 64], dtype=np.float32)
    seq1 = np.array([[100.0] * 64, [100.0] * 64, [2.0] * 64], dtype=np.float32)
    h_dedup = collect_h_diag_map({"layers.0.mlp.down_proj": [seq0, seq1]}, shared_prefix_tokens=2)
    h_raw = collect_h_diag_map({"layers.0.mlp.down_proj": [seq0, seq1]}, shared_prefix_tokens=0)
    # Deduplicated skips 2 huge prefix rows on seq1 -> strictly smaller mean(x^2)
    assert float(h_dedup["layers.0.mlp.down_proj"][0]) < float(h_raw["layers.0.mlp.down_proj"][0])

    rng = np.random.default_rng(123)
    d, inter = 64, 64
    model = _ToyModel([_ToyDenseLayer(d, inter, rng)])
    x_test = mx.array((rng.standard_normal((2, d)) * 0.5).astype(np.float32))
    # Reference SwiGLU output before ESG + L5 packing
    ref_mlp = model.layers[0].mlp
    y_ref = ref_mlp.down_proj(nn.silu(ref_mlp.gate_proj(x_test)) * ref_mlp.up_proj(x_test))
    mx.eval(y_ref)

    # Anisotropic curvature on down_proj input
    h_aniso = np.ones((inter,), dtype=np.float32)
    h_aniso[:8] = 100.0
    h_map = {
        "layers.0.mlp.down_proj": h_aniso,
        "layers.0.self_attn.q_proj": h_aniso,
    }
    l5_dir = tmp_path / "l5_dense"
    man = save_l5_model_dir(
        model,
        l5_dir,
        box_bits=4,
        input_transform="fwht64",
        h_diag_map=h_map,
        adaptive_fwht_gate=True,
        use_esg=True,
    )
    assert 0 in man.layer_files

    installed = install_l5_adapters_from_dir(model, l5_dir)
    assert installed == [0]
    assert isinstance(model.layers[0].mlp.down_proj, L5Linear)
    y_l5 = model.layers[0].mlp.down_proj(
        nn.silu(model.layers[0].mlp.gate_proj(x_test)) * model.layers[0].mlp.up_proj(x_test)
    )
    mx.eval(y_l5)
    # ESG_32 + L5-R4 preserves SwiGLU semantics accurately
    cos = float(
        np.dot(np.asarray(y_ref).ravel(), np.asarray(y_l5).ravel())
        / (np.linalg.norm(np.asarray(y_ref)) * np.linalg.norm(np.asarray(y_l5)) + 1e-12)
    )
    assert cos > 0.90, f"Expected high SwiGLU cosine after ESG_32+L5, got {cos:.4f}"


def test_e8_2b_defaults_wc1_c_and_save_install_roundtrip(tmp_path: Path) -> None:
    """Verify fs-4egx: quantize_e8_layer_weights defaults symmetric 2-bit to wc1_c and packs/loads e8_dir."""
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((2, 16, 128)) * 0.06).astype(np.float32)
    c_def, s_def, st_def = quantize_e8_layer_weights(w, bits=2, symmetric=True, return_stats=True)
    c_wc, s_wc, st_wc = quantize_e8_layer_weights(w, bits=2, symmetric=True, compand_mode="wc1_c", return_stats=True)
    c_no, s_no, st_no = quantize_e8_layer_weights(w, bits=2, symmetric=True, compand_mode="none", return_stats=True)
    mx.eval(c_def, s_def, c_wc, s_wc, c_no, s_no)
    np.testing.assert_array_equal(np.asarray(c_def), np.asarray(c_wc))
    np.testing.assert_array_equal(np.asarray(s_def).view(np.uint16), np.asarray(s_wc).view(np.uint16))
    assert float(np.mean(np.asarray(s_def, dtype=np.float16) < 0)) > 0.25
    assert st_def.sqnr_db > st_no.sqnr_db + 0.15

    moe_model = _ToyModel([_ToyMoELayer(2, 64, 64, rng)])
    e8_dir = tmp_path / "e8_moe"
    man = save_e8_model_dir(moe_model, e8_dir, bits=2, symmetric=True)
    assert man.compand_mode == "wc1_c"
    disc = discover_e8_layer_files(e8_dir)
    assert disc.compand_mode == "wc1_c"
    installed = install_e8_adapters_from_dir(moe_model, e8_dir)
    assert installed == [0]
    assert isinstance(moe_model.layers[0].mlp.switch_mlp, FastE8SwitchGLUAdapter)


def test_gemma4_dict_layer_l5_and_xort_roundtrip(tmp_path: Path) -> None:
    """Verify Gemma-4 dict-style layers pack & load cleanly via l5_io and xort_io."""
    rng = np.random.default_rng(99)
    d = 128
    def _lin(out_d: int, in_d: int) -> nn.Linear:
        m = nn.Linear(in_d, out_d, bias=False)
        m.weight = mx.array((rng.standard_normal((out_d, in_d)) * 0.05).astype(np.float32))
        return m

    dict_layer = {
        "qkv_proj": _lin(d, d),
        "o_proj": _lin(d, d),
        "gate_up_proj": _lin(2 * d, d),
        "down_proj": _lin(d, d),
        "w_gu": mx.zeros((2 * d, d)),
        "w_dn": mx.zeros((d, d)),
    }
    model_l5 = _ToyModel([dict(dict_layer)])
    l5_dir = tmp_path / "gemma4_l5"
    save_l5_model_dir(model_l5, l5_dir, box_bits=4)
    assert install_l5_adapters_from_dir(model_l5, l5_dir) == [0]
    assert isinstance(model_l5.layers[0]["gate_up_proj"], L5Linear)
    assert "w_gu" not in model_l5.layers[0]
    x = mx.array((rng.standard_normal((2, d)) * 0.3).astype(np.float32))
    out_l5 = model_l5.layers[0]["o_proj"](x)
    mx.eval(out_l5)
    assert out_l5.shape == (2, d) and np.all(np.isfinite(np.asarray(out_l5)))

    model_xort = _ToyModel([dict(dict_layer)])
    xort_dir = tmp_path / "gemma4_xort"
    save_xort_model_dir(model_xort, xort_dir, L=12)
    assert install_xort_adapters_from_dir(model_xort, xort_dir) == [0]
    assert isinstance(model_xort.layers[0]["gate_up_proj"], XortLinear)
    assert "w_gu" not in model_xort.layers[0]
    out_xort = model_xort.layers[0]["o_proj"](x)
    mx.eval(out_xort)
    assert out_xort.shape == (2, d) and np.all(np.isfinite(np.asarray(out_xort)))


def test_xort_moe_oom_guard_and_switch_glu_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fs-9srx: MoE full-E dequant is skipped when avg_tok_per_exp < 8.0, and xort_io round-trips MoE."""
    rng = np.random.default_rng(314)
    e_dim, n_dim, k_dim = 16, 16, 128
    w = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.05).astype(np.float32)
    packed, meta = xor_trellis_metal.quantize_xor_trellis_weights(w, L=12, n_alpha=1)

    # Sparse MoE wave: m_tokens=16, top_k=2 -> m_tasks=32, E=16 -> avg_tok_per_exp=2.0 < 8.0!
    x = mx.array((rng.standard_normal((16, k_dim)) * 0.2).astype(np.float32))
    lhs = mx.repeat(mx.arange(16, dtype=mx.uint32), 2)
    rhs = mx.array((rng.integers(0, e_dim, size=(32,))).astype(np.uint32))

    called = {"full_e": 0}
    orig_deq = xor_trellis_metal.dequantize_xor_trellis_metal

    def _spy_deq(*args: Any, **kwargs: Any) -> Any:
        called["full_e"] += 1
        return orig_deq(*args, **kwargs)

    monkeypatch.setattr(xor_trellis_metal, "dequantize_xor_trellis_metal", _spy_deq)

    # Even with m_tokens=16 >= prefill_dequant_min_m=16 and dequant_dtype=mx.bfloat16, full-E dequant MUST NOT fire!
    y_sparse = xor_trellis_metal.gather_qmm_xor_trellis(
        x, packed, meta, rhs, K=k_dim, L=12, lhs_indices=lhs, prefill_dequant_min_m=16, dequant_dtype=mx.bfloat16
    )
    mx.eval(y_sparse)
    assert called["full_e"] == 0, "OOM guard failed: full-E dequant ran when avg_tok_per_exp < 8.0!"
    assert y_sparse.shape == (32, n_dim) and np.all(np.isfinite(np.asarray(y_sparse)))

    # High reuse: m_tokens=16, E=1 (dense) -> MUST use decoupled dequant when dequant_dtype is set
    packed_d, meta_d = xor_trellis_metal.quantize_xor_trellis_weights(w[0], L=12, n_alpha=1)
    y_dense = xor_trellis_metal.qmm_xor_trellis(
        x, packed_d, meta_d, K=k_dim, L=12, prefill_dequant_min_m=16, dequant_dtype=mx.bfloat16
    )
    mx.eval(y_dense)
    assert called["full_e"] == 1

    # End-to-end MoE SwitchGLU save/load/forward via xort_io
    moe_model = _ToyModel([_ToyMoELayer(2, 128, 128, rng)])
    xort_dir = tmp_path / "xort_moe"
    man = save_xort_model_dir(moe_model, xort_dir, L=12, n_alpha=1)
    assert man.kind == "moe"
    assert discover_xort_layer_files(xort_dir).layer_files == {0: "layer_00.safetensors"}
    assert install_xort_adapters_from_dir(moe_model, xort_dir) == [0]
    sw = moe_model.layers[0].mlp.switch_mlp
    assert isinstance(sw, FastXortSwitchGLUAdapter)
    y_sw = sw(
        mx.array((rng.standard_normal((2, 128)) * 0.2).astype(np.float32)),
        mx.array([[0, 1], [1, 0]], dtype=mx.uint32),
        mx.array([[0.6, 0.4], [0.7, 0.3]], dtype=mx.float32),
    )
    mx.eval(y_sw)
    assert y_sw.shape == (2, 128) and np.all(np.isfinite(np.asarray(y_sw)))


def test_cli_parsers_expose_lattice_and_xort_flags() -> None:
    """Verify fast-qwen3, fast-qwen4, and fast-gemma4 CLIs expose --l5-dir, --e8-dir, --xort-dir, pack-lattice."""
    from fast_gemma4.cli import build_parser as g4_parser
    from fast_qwen3.cli import build_parser as q3_parser
    from fast_qwen4.cli import build_parser as q4_parser

    q3_args = q3_parser().parse_args(["serve", "--l5-dir", "/tmp/l5", "--l5-backend", "nax", "--xort-dir", "/tmp/x"])
    assert q3_args.l5_dir == "/tmp/l5" and q3_args.l5_backend == "nax" and q3_args.xort_dir == "/tmp/x"
    q3_pack = q3_parser().parse_args(["pack-lattice", "--format", "l5", "--output", "/tmp/o", "--adaptive-fwht-gate", "--use-esg"])
    assert q3_pack.adaptive_fwht_gate is True and q3_pack.use_esg is True
    assert q3_pack.dual_grid is None
    assert q3_parser().parse_args(["pack-lattice", "--format", "l5", "--output", "/tmp/o", "--dual-grid"]).dual_grid is True
    assert q3_parser().parse_args(["pack-lattice", "--format", "l5", "--output", "/tmp/o", "--no-dual-grid"]).dual_grid is False

    q4_args = q4_parser().parse_args(["serve", "--l5-dir", "/tmp/l5", "--e8-dir", "/tmp/e8", "--xort-dir", "/tmp/x"])
    assert q4_args.l5_dir == "/tmp/l5" and q4_args.e8_dir == "/tmp/e8" and q4_args.xort_dir == "/tmp/x"
    q4_pack = q4_parser().parse_args(["pack-lattice", "--format", "e8", "--e8-bits", "2", "--output", "/tmp/o"])
    assert q4_pack.compand_mode == "auto" and q4_pack.dual_grid is None
    assert q4_parser().parse_args(["pack-lattice", "--format", "l5", "--output", "/tmp/o", "--no-dual-grid"]).dual_grid is False

    g4_args = g4_parser().parse_args(["serve", "--l5-dir", "/tmp/l5", "--xort-dir", "/tmp/x"])
    assert g4_args.l5_dir == "/tmp/l5" and g4_args.xort_dir == "/tmp/x"
    g4_pack = g4_parser().parse_args(["pack-lattice", "--format", "l5", "--box-bits", "5", "--output", "/tmp/o"])
    assert g4_pack.box_bits == 5 and g4_pack.dual_grid is None
    assert g4_parser().parse_args(["pack-lattice", "--format", "l5", "--output", "/tmp/o", "--no-dual-grid"]).dual_grid is False


# ---------------------------------------------------------------------------
# BUG-3 Regression Suite: Real Models (`FastQwen3Model`, `_SwitchGLU`, `Gemma4SwitchGLU`)
# ---------------------------------------------------------------------------


def _cos(a: mx.array | np.ndarray, b: mx.array | np.ndarray) -> float:
    af = np.asarray(a.astype(mx.float32) if isinstance(a, mx.array) else a, dtype=np.float64).ravel()
    bf = np.asarray(b.astype(mx.float32) if isinstance(b, mx.array) else b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _build_tiny_real_qwen3_model(*, seed: int = 2026) -> Any:
    """Construct a real 2-layer `FastQwen3Model` (L0 GDN + L1 FullAttn + SwiGLUMLP)."""
    from fast_qwen3 import FastQwen3Model, Qwen3Config

    cfg = Qwen3Config(
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=64,
        tie_word_embeddings=True,
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )
    rng = np.random.default_rng(seed)
    h, inter, v = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def rw(o: int, i: int) -> mx.array:
        return mx.array((rng.standard_normal((o, i)) * 0.06).astype(np.float32), dtype=mx.bfloat16)

    def rn(d: int) -> mx.array:
        return mx.array((1.0 + rng.standard_normal((d,)) * 0.02).astype(np.float32), dtype=mx.bfloat16)

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": mx.array(
            (rng.standard_normal((v, h)) * 0.5).astype(np.float32), dtype=mx.bfloat16
        ),
        "model.norm.weight": rn(h),
    }
    for li in range(cfg.num_hidden_layers):
        px = f"model.layers.{li}"
        w[f"{px}.input_layernorm.weight"] = rn(h)
        w[f"{px}.post_attention_layernorm.weight"] = rn(h)
        if cfg.layer_types[li] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = rw(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = rw(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = rw(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = rw(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = rw(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = mx.array(
                (rng.standard_normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(np.float32),
                dtype=mx.bfloat16,
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = rw(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = rw(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = rw(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = rw(h, q_dim)
            w[f"{apx}.q_norm.weight"] = rn(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = rn(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = rw(inter, h)
        w[f"{mpx}.up_proj.weight"] = rw(inter, h)
        w[f"{mpx}.down_proj.weight"] = rw(h, inter)
    return FastQwen3Model(cfg, w, enable_fusion=True)


def _iter_qwen3_decoder_linears(model: Any) -> list[tuple[str, nn.Module]]:
    """Collect every leaf linear module across all decoder layers of a `FastQwen3Model`."""
    found: list[tuple[str, nn.Module]] = []
    for li, layer in enumerate(model.layers):
        lin_attn = getattr(layer, "linear_attn", None)
        if lin_attn is not None:
            for bi, bmod in enumerate(lin_attn.in_group.buckets):
                found.append((f"layers.{li}.linear_attn.in_group[{bi}]", bmod))
            found.append((f"layers.{li}.linear_attn.out_proj", lin_attn.out_proj))
        self_attn = getattr(layer, "self_attn", None)
        if self_attn is not None:
            for bi, bmod in enumerate(self_attn.qkvg_group.buckets):
                found.append((f"layers.{li}.self_attn.qkvg_group[{bi}]", bmod))
            found.append((f"layers.{li}.self_attn.o_proj", self_attn.o_proj))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for bi, bmod in enumerate(mlp.gate_up.buckets):
                found.append((f"layers.{li}.mlp.gate_up[{bi}]", bmod))
            found.append((f"layers.{li}.mlp.down_proj", mlp.down_proj))
    return found


def test_bug3_1_l5_esg_never_corrupts_non_swiglu_and_adaptive_gate_consistent(tmp_path: Path) -> None:
    """BUG-3(1): `use_esg=True` + `adaptive_fwht_gate=True` on real `FastQwen3Model` preserves cos > 0.90 everywhere."""
    ref_model = _build_tiny_real_qwen3_model(seed=404)
    dst_model = _build_tiny_real_qwen3_model(seed=404)
    rng = np.random.default_rng(4041)

    # Anisotropic curvature on EVERY projection stem (GDN, FullAttn, Dense MLP)
    h_aniso = np.ones((128,), dtype=np.float32)
    h_aniso[:16] = 25.0
    h_map = {
        "layers.0.linear_attn.in_proj_qkv": h_aniso,
        "layers.0.linear_attn.in_proj_z": h_aniso,
        "layers.0.linear_attn.in_proj_b": h_aniso,
        "layers.0.linear_attn.in_proj_a": h_aniso,
        "layers.0.linear_attn.out_proj": h_aniso,
        "layers.0.mlp.gate_proj": h_aniso,
        "layers.0.mlp.up_proj": h_aniso,
        "layers.0.mlp.down_proj": h_aniso,
        "layers.1.self_attn.q_proj": h_aniso,
        "layers.1.self_attn.k_proj": h_aniso,
        "layers.1.self_attn.v_proj": h_aniso,
        "layers.1.self_attn.o_proj": h_aniso,
        "layers.1.mlp.gate_proj": h_aniso,
        "layers.1.mlp.up_proj": h_aniso,
        "layers.1.mlp.down_proj": h_aniso,
    }

    # Direct check: standalone `_select_l5_linear_with_optional_h_diag` with `use_esg=True` + `adaptive_fwht_gate=True`
    # MUST NOT permute standalone linear or compare unpermuted w_np against permuted deq_zero!
    standalone = nn.Linear(128, 64, bias=False)
    standalone.weight = mx.array((rng.standard_normal((64, 128)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    x_probe = mx.array((rng.standard_normal((4, 128)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    spec = {
        "box_bits": 4,
        "symmetric": True,
        "use_subgain": True,
        "dual_grid": False,
        "input_transform": "fwht64",
        "rht_seed": 0,
        "rht_block_size": 64,
    }
    l5_standalone = _select_l5_linear_with_optional_h_diag(
        standalone,
        spec,
        encoder_mode="fast",
        backend="simdgroup",
        alpha_grid=None,
        h_diag=h_aniso,
        adaptive_fwht_gate=True,
        use_esg=True,
    )
    y_st_ref = standalone(x_probe)
    y_st_l5 = l5_standalone(x_probe)
    mx.eval(y_st_ref, y_st_l5)
    assert _cos(y_st_ref, y_st_l5) > 0.95, f"Standalone L5 corrupted under use_esg=True: cos={_cos(y_st_ref, y_st_l5):.4f}"

    l5_dir = tmp_path / "qwen3_l5_esg"
    save_l5_model_dir(
        ref_model,
        l5_dir,
        box_bits=4,
        input_transform="fwht64",
        h_diag_map=h_map,
        adaptive_fwht_gate=True,
        use_esg=True,
    )
    assert install_l5_adapters_from_dir(dst_model, l5_dir, backend="simdgroup") == [0, 1]

    # 100% linear conversion check
    leafs = _iter_qwen3_decoder_linears(dst_model)
    assert len(leafs) > 0
    for name, mod in leafs:
        assert isinstance(mod, L5Linear), f"{name} was not converted to L5Linear (got {type(mod)})"

    # Per-projection cosine > 0.90 on EVERY GDN, FullAttn, and Dense MLP projection
    x_in = mx.array((rng.standard_normal((4, 128)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    gdn_ref_in = ref_model.layers[0].linear_attn.in_group(x_in)
    gdn_l5_in = dst_model.layers[0].linear_attn.in_group(x_in)
    for k in ("qkv", "z", "b", "a"):
        mx.eval(gdn_ref_in[k], gdn_l5_in[k])
        c = _cos(gdn_ref_in[k], gdn_l5_in[k])
        assert c > 0.90, f"GDN in_group[{k}] cos={c:.4f} <= 0.90"

    c_gdn_o = _cos(ref_model.layers[0].linear_attn.out_proj(x_in), dst_model.layers[0].linear_attn.out_proj(x_in))
    assert c_gdn_o > 0.90, f"GDN out_proj cos={c_gdn_o:.4f}"

    fa_ref = ref_model.layers[1].self_attn.qkvg_group(x_in)
    fa_l5 = dst_model.layers[1].self_attn.qkvg_group(x_in)
    for k in ("q", "k", "v", "gate"):
        mx.eval(fa_ref[k], fa_l5[k])
        c = _cos(fa_ref[k], fa_l5[k])
        assert c > 0.90, f"FullAttn qkvg_group[{k}] cos={c:.4f} <= 0.90"

    c_fa_o = _cos(ref_model.layers[1].self_attn.o_proj(x_in), dst_model.layers[1].self_attn.o_proj(x_in))
    assert c_fa_o > 0.90, f"FullAttn o_proj cos={c_fa_o:.4f}"

    for li in (0, 1):
        c_mlp = _cos(ref_model.layers[li].mlp(x_in), dst_model.layers[li].mlp(x_in))
        assert c_mlp > 0.90, f"Layer {li} SwiGLUMLP cos={c_mlp:.4f}"

    tok_ids = mx.array([[1, 7, 13, 21]], dtype=mx.int32)
    logits_ref = ref_model(tok_ids)
    logits_l5 = dst_model(tok_ids)
    mx.eval(logits_ref, logits_l5)
    assert _cos(logits_ref, logits_l5) > 0.90


def test_bug3_2_and_3_e8_h_diag_map_no_fwht_and_gemma4_dict_roundtrip(tmp_path: Path) -> None:
    """BUG-3(2) & (3): E8 with real NumPy h_diag_map, apply_fwht=False, per-proj manifest & Gemma-4 dict GeGLU."""
    from fast_gemma4.model import Gemma4SwitchGLU, _SwitchProj
    from fast_qwen4.model import Qwen4Config, _SwitchGLU

    rng = np.random.default_rng(505)
    e_cnt, h_dim, i_dim = 4, 128, 128
    w_gu = mx.array((rng.standard_normal((e_cnt, 2 * i_dim, h_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    w_dn = mx.array((rng.standard_normal((e_cnt, h_dim, i_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    q4_cfg = Qwen4Config(
        hidden_size=h_dim,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        moe_intermediate_size=i_dim,
        num_experts=e_cnt,
        num_experts_per_tok=2,
    )

    def _make_qwen4_sw_model() -> _ToyModel:
        sw = _SwitchGLU(q4_cfg)
        sw.gate_up_proj.weight = w_gu
        sw.down_proj.weight = w_dn
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.switch_mlp = sw
        return _ToyModel([layer])

    # Case A: Real NumPy h_diag_map on down_proj ONLY -> mixed (gate_up=fwht64, down=none) + ESG_8!
    h_aniso = np.ones((i_dim,), dtype=np.float32)
    h_aniso[:16] = 25.0
    h_map_mixed = {"layers.0.mlp.switch_mlp.down_proj": h_aniso}

    m_ref = _make_qwen4_sw_model()
    m_dst = _make_qwen4_sw_model()
    e8_dir_mixed = tmp_path / "e8_mixed_hdiag"
    man_m = save_e8_model_dir(
        m_ref,
        e8_dir_mixed,
        bits=3,
        symmetric=True,
        apply_fwht=True,
        h_diag_map=h_map_mixed,
        use_esg=True,
    )
    raw_man = json.loads((e8_dir_mixed / "e8_manifest.json").read_text(encoding="utf-8"))
    assert raw_man["projection_specs"]["layers.0.mlp.switch_mlp.gate_up_proj"]["input_transform"] == "fwht64"
    assert raw_man["projection_specs"]["layers.0.mlp.switch_mlp.down_proj"]["input_transform"] == "none"
    assert man_m.projection_specs["layers.0.mlp.switch_mlp.down_proj"]["input_transform"] == "none"

    assert install_e8_adapters_from_dir(m_dst, e8_dir_mixed, backend="simdgroup", grouped_min_tokens=4) == [0]
    ad_m = m_dst.layers[0].mlp.switch_mlp
    assert isinstance(ad_m, FastE8SwitchGLUAdapter)
    assert ad_m.gate_up_proj.input_transform == "fwht64"
    assert ad_m.down_proj.input_transform == "none"

    x_bf = mx.array((rng.standard_normal((6, h_dim)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    experts = mx.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]], dtype=mx.uint32)
    # Dense CPU mx.gather_mm requires float32 for reference oracle
    sw_ref_f32 = _SwitchGLU(q4_cfg)
    sw_ref_f32.gate_up_proj.weight = w_gu.astype(mx.float32)
    sw_ref_f32.down_proj.weight = w_dn.astype(mx.float32)
    y_ref = sw_ref_f32(x_bf.astype(mx.float32), experts)
    y_e8_grouped = ad_m(x_bf, experts)
    y_e8_exact = ad_m(x_bf, experts, exact=True)
    ds_e8, inv_e8 = ad_m.forward_sorted(x_bf, experts)
    mx.eval(y_ref, y_e8_grouped, y_e8_exact, ds_e8, inv_e8)
    assert _cos(y_ref, y_e8_grouped) > 0.90
    assert _cos(y_ref, y_e8_exact) > 0.90
    assert _cos(y_ref, ds_e8[inv_e8].reshape(6, 2, h_dim)) > 0.90

    # Case B: Both projections packed with `apply_fwht=False` + real NumPy h_diag_map on both
    h_map_both = {
        "layers.0.mlp.switch_mlp.gate_up_proj": h_aniso,
        "layers.0.mlp.switch_mlp.down_proj": h_aniso,
    }
    m_dst_nofwht = _make_qwen4_sw_model()
    e8_dir_nofwht = tmp_path / "e8_no_fwht"
    save_e8_model_dir(
        m_ref,
        e8_dir_nofwht,
        bits=3,
        symmetric=True,
        apply_fwht=False,
        h_diag_map=h_map_both,
        use_esg=True,
    )
    assert install_e8_adapters_from_dir(m_dst_nofwht, e8_dir_nofwht, backend="simdgroup", grouped_min_tokens=4) == [0]
    ad_nf = m_dst_nofwht.layers[0].mlp.switch_mlp
    assert ad_nf.gate_up_proj.input_transform == "none"
    assert ad_nf.down_proj.input_transform == "none"
    y_nf = ad_nf(x_bf, experts)
    mx.eval(y_nf)
    assert _cos(y_ref, y_nf) > 0.90

    # Case C: Gemma-4 dict layer with real `Gemma4SwitchGLU` (GeGLU) + 3D singleton call!
    g4_ref_sw_f32 = Gemma4SwitchGLU(
        _SwitchProj(w_gu.astype(mx.float32)), _SwitchProj(w_dn.astype(mx.float32))
    )
    g4_model_src = _ToyModel([{"moe_experts": Gemma4SwitchGLU(_SwitchProj(w_gu), _SwitchProj(w_dn))}])
    g4_model_dst = _ToyModel([{"moe_experts": Gemma4SwitchGLU(_SwitchProj(w_gu), _SwitchProj(w_dn))}])
    e8_g4_dir = tmp_path / "e8_gemma4_dict"
    save_e8_model_dir(
        g4_model_src,
        e8_g4_dir,
        bits=3,
        symmetric=True,
        apply_fwht=False,
        h_diag_map=h_map_both,
        use_esg=True,
    )
    assert install_e8_adapters_from_dir(g4_model_dst, e8_g4_dir, backend="simdgroup", grouped_min_tokens=4) == [0]
    g4_ad = g4_model_dst.layers[0]["moe_experts"]
    assert isinstance(g4_ad, FastE8SwitchGLUAdapter) and g4_ad.act == "geglu"

    h_3d = mx.array((rng.standard_normal((1, 4, h_dim)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    idx_3d = mx.array([[[0, 1], [1, 2], [2, 3], [3, 0]]], dtype=mx.uint32)
    w_3d = mx.array([[[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]]], dtype=mx.float32)
    y_g4_ref = g4_ref_sw_f32(h_3d.astype(mx.float32), idx_3d, w_3d)
    y_g4_e8 = g4_ad(h_3d, idx_3d, w_3d, singleton=False)
    y_g4_e8_s = g4_ad(h_3d, idx_3d, w_3d, singleton=True)
    mx.eval(y_g4_ref, y_g4_e8, y_g4_e8_s)
    assert _cos(y_g4_ref, y_g4_e8) > 0.90
    assert _cos(y_g4_ref, y_g4_e8_s) > 0.90


def test_bug3_4_l5_and_xort_gemma4_dict_geglu_qkv_splits_and_qwen4_contract(tmp_path: Path) -> None:
    """BUG-3(4): Gemma-4 dict GeGLU + singleton + qkv split refresh & Qwen4 forward_sorted/exact contracts."""
    from fast_gemma4.model import Gemma4SwitchGLU, _SwitchProj
    from fast_qwen4.model import Qwen4Config, _SwitchGLU

    rng = np.random.default_rng(606)
    e_cnt, h_dim, i_dim = 4, 128, 128
    q_dim, kv_dim = 128, 128
    q4_cfg = Qwen4Config(
        hidden_size=h_dim,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        moe_intermediate_size=i_dim,
        num_experts=e_cnt,
        num_experts_per_tok=2,
    )

    def _lin(out_d: int, in_d: int) -> nn.Linear:
        m = nn.Linear(in_d, out_d, bias=False)
        m.weight = mx.array((rng.standard_normal((out_d, in_d)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        return m

    w_gu_e = mx.array((rng.standard_normal((e_cnt, 2 * i_dim, h_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    w_dn_e = mx.array((rng.standard_normal((e_cnt, h_dim, i_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    qkv_base = _lin(q_dim + kv_dim, h_dim)
    o_base = _lin(h_dim, h_dim)
    gu_base = _lin(2 * i_dim, h_dim)
    dn_base = _lin(h_dim, i_dim)

    def _make_gemma4_dict_model() -> _ToyModel:
        q_sp = nn.Linear(h_dim, q_dim, bias=False)
        q_sp.weight = mx.contiguous(qkv_base.weight[:q_dim])
        kv_sp = nn.Linear(h_dim, kv_dim, bias=False)
        kv_sp.weight = mx.contiguous(qkv_base.weight[q_dim:])
        qkv_c = nn.Linear(h_dim, q_dim + kv_dim, bias=False)
        qkv_c.weight = mx.contiguous(qkv_base.weight)
        o_c = nn.Linear(h_dim, h_dim, bias=False)
        o_c.weight = mx.contiguous(o_base.weight)
        gu_c = nn.Linear(h_dim, 2 * i_dim, bias=False)
        gu_c.weight = mx.contiguous(gu_base.weight)
        dn_c = nn.Linear(i_dim, h_dim, bias=False)
        dn_c.weight = mx.contiguous(dn_base.weight)
        return _ToyModel(
            [
                {
                    "n_q_heads": 2,
                    "head_dim": 64,
                    "qkv_proj": qkv_c,
                    "q_proj_split": q_sp,
                    "kv_proj_only": kv_sp,
                    "_mpp_i8_qkv_proj": "stale_cache_sentinel",
                    "o_proj": o_c,
                    "gate_up_proj": gu_c,
                    "down_proj": dn_c,
                    "w_gu": mx.zeros((2 * i_dim, h_dim)),
                    "w_dn": mx.zeros((h_dim, i_dim)),
                    "moe_experts": Gemma4SwitchGLU(_SwitchProj(w_gu_e), _SwitchProj(w_dn_e)),
                }
            ]
        )

    h_aniso = np.ones((h_dim,), dtype=np.float32)
    h_aniso[:16] = 16.0
    h_map = {
        "layers.0.self_attn.qkv_proj": h_aniso,
        "layers.0.self_attn.o_proj": h_aniso,
        "layers.0.mlp.down_proj": h_aniso,
        "layers.0.mlp.switch_mlp.down_proj": h_aniso,
    }

    x_2d = mx.array((rng.standard_normal((4, h_dim)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    h_3d = mx.array((rng.standard_normal((1, 4, h_dim)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    idx_3d = mx.array([[[0, 1], [1, 2], [2, 3], [3, 0]]], dtype=mx.uint32)
    w_3d = mx.array([[[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]]], dtype=mx.float32)

    ref_g4 = _make_gemma4_dict_model().layers[0]
    ref_qkv = ref_g4["qkv_proj"](x_2d)
    ref_o = ref_g4["o_proj"](x_2d)
    g_r, u_r = mx.split(ref_g4["gate_up_proj"](x_2d), 2, axis=-1)
    ref_dense_geglu = ref_g4["down_proj"]((nn.gelu_approx(g_r.astype(mx.float32)) * u_r.astype(mx.float32)).astype(x_2d.dtype))
    ref_moe_f32 = Gemma4SwitchGLU(
        _SwitchProj(w_gu_e.astype(mx.float32)), _SwitchProj(w_dn_e.astype(mx.float32))
    )(h_3d.astype(mx.float32), idx_3d, w_3d)
    mx.eval(ref_qkv, ref_o, ref_dense_geglu, ref_moe_f32)

    # 1. L5 Gemma-4 dict roundtrip (with use_esg=True + adaptive_fwht_gate=True + h_diag_map)
    l5_src = _make_gemma4_dict_model()
    l5_dst = _make_gemma4_dict_model()
    l5_dir = tmp_path / "gemma4_l5_full"
    save_l5_model_dir(
        l5_src,
        l5_dir,
        box_bits=4,
        input_transform="fwht64",
        h_diag_map=h_map,
        adaptive_fwht_gate=True,
        use_esg=True,
    )
    assert install_l5_adapters_from_dir(l5_dst, l5_dir, backend="simdgroup", grouped_min_tokens=4) == [0]
    l0 = l5_dst.layers[0]
    assert isinstance(l0["qkv_proj"], L5Linear)
    assert isinstance(l0["q_proj_split"], L5Linear)
    assert isinstance(l0["kv_proj_only"], L5Linear)
    assert "_mpp_i8_qkv_proj" not in l0
    assert isinstance(l0["moe_experts"], FastL5SwitchGLUAdapter) and l0["moe_experts"].act == "geglu"

    got_qkv = l0["qkv_proj"](x_2d)
    got_cat = mx.concatenate([l0["q_proj_split"](x_2d), l0["kv_proj_only"](x_2d)], axis=-1)
    mx.eval(got_qkv, got_cat)
    np.testing.assert_array_equal(
        np.asarray(got_qkv.astype(mx.bfloat16).view(mx.uint16)),
        np.asarray(got_cat.astype(mx.bfloat16).view(mx.uint16)),
    )
    assert _cos(ref_qkv, got_qkv) > 0.90
    assert _cos(ref_o, l0["o_proj"](x_2d)) > 0.90
    g_l5, u_l5 = mx.split(l0["gate_up_proj"](x_2d), 2, axis=-1)
    got_dense_geglu = l0["down_proj"]((nn.gelu_approx(g_l5.astype(mx.float32)) * u_l5.astype(mx.float32)).astype(x_2d.dtype))
    assert _cos(ref_dense_geglu, got_dense_geglu) > 0.90
    assert _cos(ref_moe_f32, l0["moe_experts"](h_3d, idx_3d, w_3d, singleton=False)) > 0.90
    assert _cos(ref_moe_f32, l0["moe_experts"](h_3d, idx_3d, w_3d, singleton=True)) > 0.90

    # 2. XOR-Trellis Gemma-4 dict roundtrip (with real NumPy h_diag_map + moe_experts GeGLU + qkv splits)
    xort_src = _make_gemma4_dict_model()
    xort_dst = _make_gemma4_dict_model()
    xort_dir = tmp_path / "gemma4_xort_full"
    # Collect real per-channel activation curvature via collect_h_diag_map (non-uniform real NumPy arrays)
    h_flat_f32 = h_3d.reshape(-1, h_dim).astype(mx.float32)
    moe_dn_acts: list[np.ndarray] = []
    for e_i in range(e_cnt):
        gu_e = h_flat_f32 @ w_gu_e[e_i].astype(mx.float32).T
        ge_i, ue_i = mx.split(gu_e, 2, axis=-1)
        moe_dn_acts.append(np.asarray(nn.gelu_approx(ge_i) * ue_i))
    xort_h_map = collect_h_diag_map(
        {
            "layers.0.self_attn.qkv_proj": [np.asarray(x_2d.astype(mx.float32))],
            "layers.0.self_attn.o_proj": [np.asarray(x_2d.astype(mx.float32))],
            "layers.0.mlp.down_proj": [
                np.asarray((nn.gelu_approx(g_r.astype(mx.float32)) * u_r.astype(mx.float32)))
            ],
            "layers.0.mlp.switch_mlp.gate_up_proj": [np.asarray(h_flat_f32)],
            "layers.0.mlp.switch_mlp.down_proj": moe_dn_acts,
        }
    )
    save_xort_model_dir(xort_src, xort_dir, L=12, n_alpha=2, h_diag_map=xort_h_map)
    assert install_xort_adapters_from_dir(xort_dst, xort_dir) == [0]
    x0 = xort_dst.layers[0]
    assert isinstance(x0["qkv_proj"], XortLinear)
    assert isinstance(x0["q_proj_split"], XortLinear)
    assert isinstance(x0["kv_proj_only"], XortLinear)
    assert "_mpp_i8_qkv_proj" not in x0
    assert isinstance(x0["moe_experts"], FastXortSwitchGLUAdapter) and x0["moe_experts"].act == "geglu"

    got_xqkv = x0["qkv_proj"](x_2d)
    got_xcat = mx.concatenate([x0["q_proj_split"](x_2d), x0["kv_proj_only"](x_2d)], axis=-1)
    mx.eval(got_xqkv, got_xcat)
    np.testing.assert_array_equal(
        np.asarray(got_xqkv.astype(mx.bfloat16).view(mx.uint16)),
        np.asarray(got_xcat.astype(mx.bfloat16).view(mx.uint16)),
    )
    assert _cos(ref_qkv, got_xqkv) > 0.90
    assert _cos(ref_o, x0["o_proj"](x_2d)) > 0.90
    g_x, u_x = mx.split(x0["gate_up_proj"](x_2d), 2, axis=-1)
    got_x_geglu = x0["down_proj"]((nn.gelu_approx(g_x.astype(mx.float32)) * u_x.astype(mx.float32)).astype(x_2d.dtype))
    assert _cos(ref_dense_geglu, got_x_geglu) > 0.90
    assert _cos(ref_moe_f32, x0["moe_experts"](h_3d, idx_3d, w_3d, singleton=False)) > 0.90
    assert _cos(ref_moe_f32, x0["moe_experts"](h_3d, idx_3d, w_3d, singleton=True)) > 0.90

    # 3. Real Qwen4 `_SwitchGLU` call contract (`forward_sorted` + `exact=True/False`) on FastXortSwitchGLUAdapter
    q4_sw_src = _SwitchGLU(q4_cfg)
    q4_sw_src.gate_up_proj.weight = w_gu_e
    q4_sw_src.down_proj.weight = w_dn_e
    q4_sw_ref_f32 = _SwitchGLU(q4_cfg)
    q4_sw_ref_f32.gate_up_proj.weight = w_gu_e.astype(mx.float32)
    q4_sw_ref_f32.down_proj.weight = w_dn_e.astype(mx.float32)

    q4_layer_src = nn.Module()
    q4_layer_src.mlp = nn.Module()
    q4_layer_src.mlp.switch_mlp = q4_sw_src
    q4_layer_dst = nn.Module()
    q4_layer_dst.mlp = nn.Module()
    q4_layer_dst.mlp.switch_mlp = _SwitchGLU(q4_cfg)

    x_2d_f32 = x_2d.astype(mx.float32)
    q4_dn_acts: list[np.ndarray] = []
    for e_i in range(e_cnt):
        gu_q = x_2d_f32 @ w_gu_e[e_i].astype(mx.float32).T
        gq_i, uq_i = mx.split(gu_q, 2, axis=-1)
        q4_dn_acts.append(np.asarray(nn.silu(gq_i) * uq_i))
    q4_h_map = collect_h_diag_map(
        {
            "layers.0.mlp.switch_mlp.gate_up_proj": [np.asarray(x_2d_f32)],
            "layers.0.mlp.switch_mlp.down_proj": q4_dn_acts,
        }
    )

    xort_q4_dir = tmp_path / "qwen4_xort_moe"
    save_xort_model_dir(_ToyModel([q4_layer_src]), xort_q4_dir, L=12, n_alpha=2, h_diag_map=q4_h_map)
    assert install_xort_adapters_from_dir(_ToyModel([q4_layer_dst]), xort_q4_dir) == [0]
    x_sw = q4_layer_dst.mlp.switch_mlp
    assert isinstance(x_sw, FastXortSwitchGLUAdapter) and x_sw.act == "swiglu"

    exp_2d = mx.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=mx.uint32)
    y_q4_ref = q4_sw_ref_f32(x_2d.astype(mx.float32), exp_2d)
    y_q4_x = x_sw(x_2d, exp_2d)
    y_q4_x_exact = x_sw(x_2d, exp_2d, exact=True)
    ds_x, inv_x = x_sw.forward_sorted(x_2d, exp_2d)
    mx.eval(y_q4_ref, y_q4_x, y_q4_x_exact, ds_x, inv_x)
    assert ds_x.shape == (8, 1, h_dim) and inv_x.shape == (8,)
    assert _cos(y_q4_ref, y_q4_x) > 0.90
    assert _cos(y_q4_ref, y_q4_x_exact) > 0.90
    assert _cos(y_q4_ref, ds_x[inv_x].reshape(4, 2, h_dim)) > 0.90


def test_bug3_5_xort_full_qwen3_100_percent_conversion_and_cosine(tmp_path: Path) -> None:
    """BUG-3(5): `save_xort_model_dir` / `install_xort_adapters_from_dir` converts 100% of real `FastQwen3Model` linears."""
    ref_model = _build_tiny_real_qwen3_model(seed=707)
    dst_model = _build_tiny_real_qwen3_model(seed=707)
    rng = np.random.default_rng(7071)

    x_in = mx.array((rng.standard_normal((4, 128)) * 0.3).astype(np.float32), dtype=mx.bfloat16)
    x_in_np = np.asarray(x_in.astype(mx.float32))
    # Collect realistic non-uniform NumPy h_diag_map from actual activations
    gu0_r = ref_model.layers[0].mlp.gate_up(x_in)
    gu1_r = ref_model.layers[1].mlp.gate_up(x_in)
    h_map = collect_h_diag_map(
        {
            "layers.0.linear_attn.in_proj_qkv": [x_in_np],
            "layers.0.linear_attn.out_proj": [x_in_np],
            "layers.0.mlp.down_proj": [
                np.asarray((nn.silu(gu0_r["gate"].astype(mx.float32)) * gu0_r["up"].astype(mx.float32)))
            ],
            "layers.1.self_attn.q_proj": [x_in_np],
            "layers.1.self_attn.o_proj": [x_in_np],
            "layers.1.mlp.down_proj": [
                np.asarray((nn.silu(gu1_r["gate"].astype(mx.float32)) * gu1_r["up"].astype(mx.float32)))
            ],
        }
    )

    xort_dir = tmp_path / "qwen3_xort_full"
    man = save_xort_model_dir(ref_model, xort_dir, L=12, n_alpha=2, h_diag_map=h_map)
    assert sorted(man.layer_files) == [0, 1]
    assert install_xort_adapters_from_dir(dst_model, xort_dir) == [0, 1]

    # Assert 100% of decoder linear buckets / projections are converted to XortLinear!
    leafs = _iter_qwen3_decoder_linears(dst_model)
    assert len(leafs) > 0
    for name, mod in leafs:
        assert isinstance(mod, XortLinear), f"{name} was NOT converted to XortLinear (got {type(mod)})"

    # Assert cos > 0.90 on EVERY single projection + full model forward
    gdn_ref_in = ref_model.layers[0].linear_attn.in_group(x_in)
    gdn_x_in = dst_model.layers[0].linear_attn.in_group(x_in)
    for k in ("qkv", "z", "b", "a"):
        mx.eval(gdn_ref_in[k], gdn_x_in[k])
        c = _cos(gdn_ref_in[k], gdn_x_in[k])
        assert c > 0.90, f"Xort GDN in_group[{k}] cos={c:.4f} <= 0.90"

    assert _cos(ref_model.layers[0].linear_attn.out_proj(x_in), dst_model.layers[0].linear_attn.out_proj(x_in)) > 0.90

    fa_ref = ref_model.layers[1].self_attn.qkvg_group(x_in)
    fa_x = dst_model.layers[1].self_attn.qkvg_group(x_in)
    for k in ("q", "k", "v", "gate"):
        mx.eval(fa_ref[k], fa_x[k])
        c = _cos(fa_ref[k], fa_x[k])
        assert c > 0.90, f"Xort FullAttn qkvg_group[{k}] cos={c:.4f} <= 0.90"

    assert _cos(ref_model.layers[1].self_attn.o_proj(x_in), dst_model.layers[1].self_attn.o_proj(x_in)) > 0.90

    for li in (0, 1):
        gu_ref = ref_model.layers[li].mlp.gate_up(x_in)
        gu_x = dst_model.layers[li].mlp.gate_up(x_in)
        for gk in ("gate", "up"):
            assert _cos(gu_ref[gk], gu_x[gk]) > 0.90, f"Xort Layer {li} mlp.{gk} cos"
        assert _cos(ref_model.layers[li].mlp.down_proj(x_in), dst_model.layers[li].mlp.down_proj(x_in)) > 0.90
        c_mlp = _cos(ref_model.layers[li].mlp(x_in), dst_model.layers[li].mlp(x_in))
        assert c_mlp > 0.90, f"Xort Layer {li} SwiGLUMLP cos={c_mlp:.4f}"

    tok_ids = mx.array([[1, 7, 13, 21]], dtype=mx.int32)
    logits_ref = ref_model(tok_ids)
    logits_x = dst_model(tok_ids)
    mx.eval(logits_ref, logits_x)
    assert _cos(logits_ref, logits_x) > 0.90


# ---------------------------------------------------------------------------
# fs-kg14 Promoted Stacked wCVP + Companding / Dual-Grid Tests (Pure CPU)
# ---------------------------------------------------------------------------


def test_kg14_nearest_d8_warped_4_weighted_exhaustive_brute_force() -> None:
    """Exhaustive 32,768-codeword verification of exact O(8) nearest_d8_warped_4_weighted."""
    import itertools

    from fast_shared.e8_lattice import _e8_wc1_c_levels

    even_u = np.array(
        [u for u in itertools.product(range(4), repeat=8) if (sum(u) & 1) == 0],
        dtype=np.int32,
    )
    assert even_u.shape == (32768, 8)
    l0, l1 = _e8_wc1_c_levels()
    rng = np.random.default_rng(20261209)

    for lv in (l0, l1):
        codebook = lv[even_u]
        v = rng.standard_normal((24, 8)) * 2.2
        om = np.exp(rng.uniform(-3.5, 3.5, size=(24, 8)))
        y_fast, u_fast, d2_fast = nearest_d8_warped_4_weighted(v, lv, om)
        assert np.all((np.sum(u_fast, axis=-1) & 1) == 0)
        np.testing.assert_array_equal(y_fast, lv[u_fast])
        for i in range(v.shape[0]):
            costs = np.sum(om[i][None, :] * ((codebook - v[i][None, :]) ** 2), axis=1)
            min_brute = float(np.min(costs))
            actual_cost = float(np.sum(om[i] * ((y_fast[i] - v[i]) ** 2)))
            assert abs(actual_cost - float(d2_fast[i])) < 1e-11
            assert abs(actual_cost - min_brute) < 1e-11

    with pytest.raises(ValueError, match="Expected last dim 8"):
        nearest_d8_warped_4_weighted(np.zeros((2, 7)), l0, np.ones((2, 7)))
    with pytest.raises(ValueError, match="Expected 4 warped levels"):
        nearest_d8_warped_4_weighted(np.zeros((2, 8)), np.zeros((3,)), np.ones((2, 8)))


def test_kg14_e8_2b_wcvp_wc1_c_parity_zero_bytes_and_anisotropic_gain() -> None:
    """Verify E8-2b wCVP+WC1_C: 0.0 decode parity, 2.250 bpw, zero 0x8000 scales, and H-MSE superiority."""
    from fast_shared.e8_lattice import dequantize_e8_np, qmm_e8
    from fast_shared.weighted_cvp import compute_esg_permutation

    rng = np.random.default_rng(14101)
    n_dim, k_dim = 48, 256
    w = (rng.standard_normal((n_dim, k_dim)) * 0.05).astype(np.float32)
    w[0, :] = 0.0  # Exact zero row -> must not emit -0.0 (0x8000)
    w[1, :] = 1e-10  # Underflow-to-zero row -> must not emit -0.0 (0x8000)
    h = np.exp(rng.standard_normal(k_dim) * 2.0).astype(np.float32)

    codes, scales = quantize_e8_2b_wc1_c_weighted(w, h, use_gpu=False, return_mlx=False)
    assert codes.shape == (n_dim, k_dim // 16) and codes.dtype == np.uint32
    assert scales.shape == (n_dim, k_dim // 64) and scales.dtype == np.float16
    assert (codes.nbytes + scales.nbytes) * 8.0 / (n_dim * k_dim) == 2.25

    sc_u16 = scales.view(np.uint16)
    assert not bool(np.any(sc_u16 == np.uint16(0x8000))), "Forbidden -0.0 (0x8000) scale emitted"
    assert bool(np.all(sc_u16[0] == np.uint16(0x0000)))
    assert bool(np.any(scales > 0)) and bool(np.any(scales < 0))

    # Exact 0.0 decode parity vs unmodified CPU qmm_e8 and dequantize_e8_np
    w_deq = dequantize_e8_np(
        codes[None, :, :], scales[None, :, :], bits=2, symmetric=True, compand_mode="wc1_c"
    )[0]
    eye_k = mx.eye(k_dim, dtype=mx.float32)
    out_eye = qmm_e8(
        eye_k,
        mx.array(codes, dtype=mx.uint32),
        mx.array(scales, dtype=mx.float16),
        bits=2,
        symmetric=True,
        compand_mode="wc1_c",
    )
    mx.eval(out_eye)
    assert float(np.max(np.abs(np.asarray(out_eye) - w_deq.T))) == 0.0

    # Weighted H-MSE superiority: wCVP+WC1_C beats both wCVP+none and unweighted WC1_C
    c_none, s_none = quantize_e8_weighted_cvp(w, h, bits=2, symmetric=True, use_gpu=False, return_mlx=False)
    w_none = dequantize_e8_np(c_none[None, :, :], s_none[None, :, :], bits=2, symmetric=True, compand_mode="none")[0]
    c_unw, s_unw = quantize_e8_2b_wc1_c_weighted(w, None, use_gpu=False, return_mlx=False)
    w_unw = dequantize_e8_np(c_unw[None, :, :], s_unw[None, :, :], bits=2, symmetric=True, compand_mode="wc1_c")[0]

    err_wc_w = weighted_h_error(w[2:], w_deq[2:], h)
    err_none_w = weighted_h_error(w[2:], w_none[2:], h)
    err_wc_unw = weighted_h_error(w[2:], w_unw[2:], h)
    assert err_wc_w < err_none_w * 0.95, f"Expected WC1_C wCVP < none wCVP, got {err_wc_w:.6e} vs {err_none_w:.6e}"
    assert err_wc_w < err_wc_unw * 0.70, f"Expected weighted WC1_C < unweighted WC1_C, got {err_wc_w:.6e} vs {err_wc_unw:.6e}"

    # ESG_8 permutation consistency & empty-batch handling
    perm8, _ = compute_esg_permutation(h, 8)
    c_esg, s_esg = quantize_e8_2b_wc1_c_weighted(w, h, use_esg=True, use_gpu=False, return_mlx=False)
    c_exp, s_exp = quantize_e8_2b_wc1_c_weighted(w[:, perm8], h[perm8], use_esg=False, use_gpu=False, return_mlx=False)
    np.testing.assert_array_equal(c_esg, c_exp)
    np.testing.assert_array_equal(s_esg.view(np.uint16), s_exp.view(np.uint16))

    c_empty, s_empty = quantize_e8_2b_wc1_c_weighted(
        np.zeros((0, 128), dtype=np.float32), np.ones((128,), dtype=np.float32), use_gpu=False, return_mlx=False
    )
    assert c_empty.shape == (0, 8) and s_empty.shape == (0, 2)


def test_kg14_l5_r4_r5_wcvp_dual_grid_parity_zero_bytes_and_anisotropic_gain() -> None:
    """Verify L5-R4 & L5-R5 wCVP+dual_grid: 0.0 parity, s0>=0, w3[15] mode bit, 0 extra bytes, H-MSE lift."""
    from fast_shared.l5_lattice import (
        dequantize_l5_fused_g64_np,
        extract_l5_dual_grid_modes,
        unpack_l5_fused_g64,
    )
    from fast_shared.l5_metal import qmm_l5
    from fast_shared.weighted_cvp import compute_esg_permutation

    rng = np.random.default_rng(14202)
    n_dim, k_dim = 32, 256
    w = (rng.standard_normal((n_dim, k_dim)) * 0.05).astype(np.float32)
    w[0, :] = 0.0
    h = np.exp(rng.standard_normal(k_dim) * 2.0).astype(np.float32)
    eye_k = mx.eye(k_dim, dtype=mx.float32)

    for box_bits, exp_bpw in ((4, 3.0), (5, 4.0)):
        f_std = quantize_l5_weighted_cvp_stacked(
            w, h, box_bits=box_bits, dual_grid=False, gauge_mode="rms", use_gpu=False, return_mlx=False
        )
        f_dg = quantize_l5_weighted_cvp_stacked(
            w, h, box_bits=box_bits, dual_grid=True, gauge_mode="rms", use_gpu=False, return_mlx=False
        )
        f_dg_unw = quantize_l5_weighted_cvp_stacked(
            w, None, box_bits=box_bits, dual_grid=True, gauge_mode="rms", use_gpu=False, return_mlx=False
        )
        assert f_dg.dtype == np.uint32
        assert f_dg.nbytes * 8.0 / (n_dim * k_dim) == exp_bpw

        # Verify s0 >= 0 invariant and active w3[15] mode-bit usage
        _, _, _, _, _, sc_f16, _ = unpack_l5_fused_g64(f_dg, box_bits=box_bits, dual_grid=True)
        assert bool(np.all(sc_f16 >= np.float16(0.0)))
        assert not bool(np.any(sc_f16.view(np.uint16) == np.uint16(0x8000)))
        modes = extract_l5_dual_grid_modes(f_dg, box_bits=box_bits)
        m1_frac = float(np.mean(modes[1:]))
        assert 0.0 < m1_frac < 1.0, f"L5-R{box_bits} expected both dual-grid modes active, got m1_frac={m1_frac:.3f}"

        # Exact 0.0 decode parity vs unmodified CPU qmm_l5 and dequantize_l5_fused_g64_np
        w_dg = dequantize_l5_fused_g64_np(f_dg, box_bits=box_bits, dual_grid=True)
        out_eye = qmm_l5(
            eye_k,
            mx.array(f_dg, dtype=mx.uint32),
            box_bits=box_bits,
            symmetric=True,
            use_subgain=True,
            dual_grid=True,
        )
        mx.eval(out_eye)
        assert float(np.max(np.abs(np.asarray(out_eye) - w_dg.T))) == 0.0

        # Weighted H-MSE superiority: wCVP+dual_grid beats wCVP+std and unweighted dual_grid
        w_std = dequantize_l5_fused_g64_np(f_std, box_bits=box_bits, dual_grid=False)
        w_unw = dequantize_l5_fused_g64_np(f_dg_unw, box_bits=box_bits, dual_grid=True)
        err_dg_w = weighted_h_error(w[1:], w_dg[1:], h)
        err_std_w = weighted_h_error(w[1:], w_std[1:], h)
        err_dg_unw = weighted_h_error(w[1:], w_unw[1:], h)
        assert err_dg_w < err_std_w * 0.97, f"L5-R{box_bits}: expected dual_grid < std, got {err_dg_w:.6e} vs {err_std_w:.6e}"
        assert err_dg_w < err_dg_unw * 0.65, f"L5-R{box_bits}: expected weighted < unweighted, got {err_dg_w:.6e} vs {err_dg_unw:.6e}"

        # No-subgain mode also preserves 0.0 parity and s0 >= 0
        f_nosg = quantize_l5_weighted_cvp_stacked(
            w[:8], h, box_bits=box_bits, dual_grid=True, use_subgain=False, use_gpu=False, return_mlx=False
        )
        w_nosg = dequantize_l5_fused_g64_np(f_nosg, box_bits=box_bits, use_subgain=False, dual_grid=True)
        out_nosg = qmm_l5(
            eye_k,
            mx.array(f_nosg, dtype=mx.uint32),
            box_bits=box_bits,
            symmetric=True,
            use_subgain=False,
            dual_grid=True,
        )
        mx.eval(out_nosg)
        assert float(np.max(np.abs(np.asarray(out_nosg) - w_nosg.T))) == 0.0

        # ESG_32 consistency + empty batch
        perm32, _ = compute_esg_permutation(h, 32)
        f_esg = quantize_l5_weighted_cvp_stacked(
            w[:8], h, box_bits=box_bits, dual_grid=True, use_esg=True, use_gpu=False, return_mlx=False
        )
        f_exp = quantize_l5_weighted_cvp_stacked(
            w[:8, perm32], h[perm32], box_bits=box_bits, dual_grid=True, use_esg=False, use_gpu=False, return_mlx=False
        )
        np.testing.assert_array_equal(f_esg, f_exp)

        f_empty = quantize_l5_weighted_cvp_stacked(
            np.zeros((0, 128), dtype=np.float32),
            np.ones((128,), dtype=np.float32),
            box_bits=box_bits,
            dual_grid=True,
            use_gpu=False,
            return_mlx=False,
        )
        assert f_empty.shape == (0, 2 * (6 if box_bits == 4 else 8))

        # L5-R4 std matches production quantize_l5_r4_weighted_cvp bit-exact
        if box_bits == 4:
            f_prod = quantize_l5_r4_weighted_cvp(w, h, use_gpu=False, return_mlx=False)
            np.testing.assert_array_equal(f_std, f_prod)


def test_kg14_fail_closed_guards_e8_3b_linf_and_fwht_blocked(tmp_path: Path) -> None:
    """Verify strict fail-closed ValueError guards for Dead-End Row 70 (E8-3b), killed L_inf, and FWHT+h_diag."""
    rng = np.random.default_rng(14303)
    w_e8 = (rng.standard_normal((2, 8, 64)) * 0.05).astype(np.float32)
    w_l5 = (rng.standard_normal((8, 64)) * 0.05).astype(np.float32)
    h_64 = np.ones((64,), dtype=np.float32)

    # 1. E8-3b companding MUST keep raising ValueError everywhere (Dead-End Row 70)
    with pytest.raises(ValueError, match="bits=2"):
        quantize_e8_block(w_e8, bits=3, symmetric=True, compand_mode="wc1_c", h_diag=h_64)
    with pytest.raises(ValueError, match="bits=2"):
        quantize_e8_layer_weights(w_e8, bits=3, apply_fwht=False, symmetric=True, compand_mode="wc1_c", h_diag=h_64)
    moe_model = _ToyModel([_ToyMoELayer(2, 64, 64, rng)])
    with pytest.raises(ValueError, match="bits=2"):
        save_e8_model_dir(
            moe_model,
            tmp_path / "e8_3b_bad",
            bits=3,
            symmetric=True,
            compand_mode="wc1_c",
            h_diag_map={"layers.0.mlp.switch_mlp.down_proj": h_64},
        )

    # 2. E8-2b symmetric=False or unknown compand_mode MUST keep raising ValueError
    with pytest.raises(ValueError, match="symmetric=True"):
        quantize_e8_block(w_e8, bits=2, symmetric=False, compand_mode="wc1_c", h_diag=h_64)
    with pytest.raises(ValueError, match="symmetric=True"):
        quantize_e8_layer_weights(w_e8, bits=2, apply_fwht=False, symmetric=False, compand_mode="wc1_c", h_diag=h_64)
    with pytest.raises(ValueError, match="Unsupported compand_mode"):
        quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="wc1", h_diag=h_64)
    with pytest.raises(ValueError, match="use_esg=True requires h_diag"):
        quantize_e8_2b_wc1_c_weighted(w_e8, None, use_esg=True, use_gpu=False)

    # 3. Killed L_inf / union gauge MUST raise ValueError in quantize_l5_weighted_cvp_stacked
    for killed_gauge in ("linf", "union", "max"):
        with pytest.raises(ValueError, match="Unsupported gauge_mode"):
            quantize_l5_weighted_cvp_stacked(w_l5, h_64, box_bits=4, dual_grid=True, gauge_mode=killed_gauge)

    # 4. L5 box_bits=3 and symmetric=False+dual_grid=True MUST raise ValueError with h_diag
    with pytest.raises(ValueError, match="box_bits"):
        quantize_l5_weighted_cvp_stacked(w_l5, h_64, box_bits=3, dual_grid=False)
    with pytest.raises(ValueError, match="box_bits"):
        quantize_l5_fused_g64_np(w_l5, box_bits=3, fwht_block=0, h_diag=h_64)
    with pytest.raises(ValueError, match="box_bits"):
        quantize_l5_layer_weights(w_l5, box_bits=3, input_transform="none", h_diag=h_64)
    with pytest.raises(ValueError, match="symmetric=True"):
        quantize_l5_weighted_cvp_stacked(w_l5, h_64, box_bits=4, dual_grid=True, symmetric=False)
    with pytest.raises(ValueError, match="use_esg=True requires h_diag"):
        quantize_l5_weighted_cvp_stacked(w_l5, None, box_bits=4, dual_grid=True, use_esg=True)

    # 5. L5 fwht_block != 0 and input_transform != 'none' MUST stay blocked with h_diag for R4 & R5
    for r in (4, 5):
        for fb in (32, 64):
            with pytest.raises(ValueError, match="fwht_block=0"):
                quantize_l5_fused_g64_np(w_l5, box_bits=r, dual_grid=True, fwht_block=fb, h_diag=h_64)
        for itf in ("fwht64", "rht4096"):
            with pytest.raises(ValueError, match="input_transform='none'"):
                quantize_l5_layer_weights(
                    w_l5, box_bits=r, dual_grid=True, input_transform=itf, rht_block_size=64, h_diag=h_64
                )


def test_kg14_e2e_layer_routing_e8_lattice_and_l5_io(tmp_path: Path) -> None:
    """Verify end-to-end E8-2b wCVP+WC1_C and L5-R4/R5 wCVP+dual_grid routing through e8_lattice, l5_metal, l5_io."""
    from fast_shared.e8_lattice import dequantize_e8_np
    from fast_shared.l5_lattice import dequantize_l5_fused_g64_np

    rng = np.random.default_rng(14404)
    k_dim = 64
    h_aniso = np.ones((k_dim,), dtype=np.float32)
    h_aniso[:8] = 64.0

    # 1. E8-2b block + layer weights + save_e8_model_dir / install_e8_adapters_from_dir round-trip
    w_e8 = (rng.standard_normal((2, 16, k_dim)) * 0.05).astype(np.float32)
    c_blk, s_blk = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="wc1_c", h_diag=h_aniso)
    c_lay, s_lay, st_lay = quantize_e8_layer_weights(
        w_e8, bits=2, apply_fwht=False, symmetric=True, compand_mode="auto", h_diag=h_aniso, return_stats=True
    )
    c_ref, s_ref = quantize_e8_2b_wc1_c_weighted(w_e8, h_aniso, return_mlx=True)
    mx.eval(c_blk, s_blk, c_lay, s_lay, c_ref, s_ref)
    np.testing.assert_array_equal(np.asarray(c_blk), np.asarray(c_ref))
    np.testing.assert_array_equal(np.asarray(s_blk).view(np.uint16), np.asarray(s_ref).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(c_lay), np.asarray(c_ref))
    np.testing.assert_array_equal(np.asarray(s_lay).view(np.uint16), np.asarray(s_ref).view(np.uint16))

    deq_e8 = dequantize_e8_np(np.asarray(c_lay), np.asarray(s_lay), bits=2, symmetric=True, compand_mode="wc1_c")
    sig_e8 = float(np.sum(w_e8.astype(np.float64) ** 2))
    err_e8 = float(np.sum((w_e8.astype(np.float64) - deq_e8.astype(np.float64)) ** 2))
    manual_sqnr_e8 = 10.0 * np.log10(sig_e8 / max(err_e8, 1e-30))
    assert abs(st_lay.sqnr_db - float(manual_sqnr_e8)) < 1e-4

    moe_e8_src = _ToyModel([_ToyMoELayer(2, k_dim, k_dim, rng)])
    moe_e8_dst = _ToyModel([_ToyMoELayer(2, k_dim, k_dim, rng)])
    e8_h_map = {
        "layers.0.mlp.switch_mlp.gate_up_proj": h_aniso,
        "layers.0.mlp.switch_mlp.down_proj": h_aniso,
    }
    e8_dir = tmp_path / "e8_2b_wcvp_wc1c"
    man_e8 = save_e8_model_dir(moe_e8_src, e8_dir, bits=2, symmetric=True, h_diag_map=e8_h_map)
    assert man_e8.compand_mode == "wc1_c"
    for stem in ("layers.0.mlp.switch_mlp.gate_up_proj", "layers.0.mlp.switch_mlp.down_proj"):
        assert man_e8.projection_specs[stem]["compand_mode"] == "wc1_c"
        assert man_e8.projection_specs[stem]["input_transform"] == "none"
    assert install_e8_adapters_from_dir(moe_e8_dst, e8_dir, backend="simdgroup") == [0]
    ad_e8 = moe_e8_dst.layers[0].mlp.switch_mlp
    assert isinstance(ad_e8, FastE8SwitchGLUAdapter)
    assert ad_e8.gate_up_proj.compand_mode == "wc1_c" and ad_e8.gate_up_proj.input_transform == "none"
    assert ad_e8.down_proj.compand_mode == "wc1_c" and ad_e8.down_proj.input_transform == "none"
    x_e8 = mx.array((rng.standard_normal((2, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    y_e8 = ad_e8(x_e8, mx.array([[0, 1], [1, 0]], dtype=mx.uint32))
    mx.eval(y_e8)
    assert y_e8.shape == (2, 2, k_dim) and bool(np.all(np.isfinite(np.asarray(y_e8.astype(mx.float32)))))

    # 2. L5-R4 & L5-R5 wCVP+dual_grid routing in l5_lattice, l5_metal, and l5_io (dense + MoE)
    w_l5 = (rng.standard_normal((16, k_dim)) * 0.05).astype(np.float32)
    for r, exp_bpw in ((4, 3.0), (5, 4.0)):
        f_np = quantize_l5_fused_g64_np(w_l5, box_bits=r, dual_grid=True, fwht_block=0, h_diag=h_aniso)
        f_ref = quantize_l5_weighted_cvp_stacked(
            w_l5, h_aniso, box_bits=r, dual_grid=True, gauge_mode="rms", use_gpu=False, return_mlx=False
        )
        np.testing.assert_array_equal(f_np, f_ref)

        f_met, st_met = quantize_l5_layer_weights(
            w_l5, box_bits=r, dual_grid=True, input_transform="none", h_diag=h_aniso, return_stats=True
        )
        mx.eval(f_met)
        np.testing.assert_array_equal(np.asarray(f_met), f_ref)
        assert st_met.effective_bpw == exp_bpw
        deq_l5 = dequantize_l5_fused_g64_np(f_ref, box_bits=r, dual_grid=True)
        sig_l5 = float(np.sum(w_l5.astype(np.float64) ** 2))
        err_l5 = float(np.sum((w_l5.astype(np.float64) - deq_l5.astype(np.float64)) ** 2))
        manual_sqnr_l5 = 10.0 * np.log10(sig_l5 / max(err_l5, 1e-30))
        assert abs(st_met.sqnr_db - float(manual_sqnr_l5)) < 1e-4

        # Dense L5Linear via save_l5_model_dir + install_l5_adapters_from_dir (adaptive_fwht_gate=True)
        dense_src = _ToyModel([_ToyDenseLayer(k_dim, k_dim, rng)])
        x_d = mx.array((rng.standard_normal((4, k_dim)) * 0.25).astype(np.float32))
        y_q_ref = dense_src.layers[0].self_attn.q_proj(x_d)
        mx.eval(y_q_ref)
        dense_dir = tmp_path / f"l5_r{r}_dg_dense"
        man_d = save_l5_model_dir(
            dense_src,
            dense_dir,
            box_bits=r,
            dual_grid=True,
            input_transform="fwht64",
            h_diag_map={"layers.0.self_attn.q_proj": h_aniso, "layers.0.mlp.down_proj": h_aniso},
            adaptive_fwht_gate=True,
        )
        assert man_d.dual_grid is True and man_d.box_bits == r
        assert install_l5_adapters_from_dir(dense_src, dense_dir, backend="simdgroup") == [0]
        q_mod = dense_src.layers[0].self_attn.q_proj
        assert isinstance(q_mod, L5Linear) and q_mod.box_bits == r and q_mod.dual_grid is True
        assert q_mod.input_transform == "none"
        y_q_l5 = q_mod(x_d)
        mx.eval(y_q_l5)
        assert _cos(y_q_ref, y_q_l5) > 0.92

        # MoE SwitchGLU via save_l5_model_dir + install_l5_adapters_from_dir (input_transform="none" + h_diag)
        moe_l5_src = _ToyModel([_ToyMoELayer(2, k_dim, k_dim, rng)])
        moe_dir = tmp_path / f"l5_r{r}_dg_moe"
        save_l5_model_dir(
            moe_l5_src,
            moe_dir,
            box_bits=r,
            dual_grid=True,
            input_transform="none",
            h_diag_map={
                "layers.0.mlp.switch_mlp.gate_up_proj": h_aniso,
                "layers.0.mlp.switch_mlp.down_proj": h_aniso,
            },
            adaptive_fwht_gate=False,
        )
        assert install_l5_adapters_from_dir(moe_l5_src, moe_dir, backend="simdgroup") == [0]
        sw_l5 = moe_l5_src.layers[0].mlp.switch_mlp
        assert isinstance(sw_l5, FastL5SwitchGLUAdapter)
        assert sw_l5.gate_up_proj.box_bits == r and sw_l5.gate_up_proj.dual_grid is True
        assert sw_l5.down_proj.box_bits == r and sw_l5.down_proj.dual_grid is True
        assert sw_l5.gate_up_proj.input_transform == "none" and sw_l5.down_proj.input_transform == "none"
        y_sw_l5 = sw_l5(
            x_d,
            mx.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=mx.uint32),
            mx.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=mx.float32),
        )
        mx.eval(y_sw_l5)
        assert y_sw_l5.shape == (4, k_dim) and bool(np.all(np.isfinite(np.asarray(y_sw_l5))))


def test_kg14_smart_defaults_and_explicit_overrides(tmp_path: Path) -> None:
    """Verify 8/8 `fs-kg14` smart defaults (`dual_grid='auto'`, `h_diag` auto-none, `E8-2b` `compand_mode='auto'`) + opt-outs."""
    rng = np.random.default_rng(20261209)
    k_dim = 64
    h_vec = np.exp(rng.normal(0.0, 1.5, size=(k_dim,))).astype(np.float32)

    # 1. L5Linear.from_linear: R4/R5 -> dual_grid=True; R3 & asymmetric -> False; explicit False works; h_diag -> input_transform='none'
    lin = nn.Linear(k_dim, 16, bias=False)
    lin.weight = mx.array((rng.standard_normal((16, k_dim)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    l5_r4 = L5Linear.from_linear(lin, box_bits=4)
    l5_r5 = L5Linear.from_linear(lin, box_bits=5)
    l5_r3 = L5Linear.from_linear(lin, box_bits=3)
    l5_asym = L5Linear.from_linear(lin, box_bits=4, symmetric=False)
    l5_optout = L5Linear.from_linear(lin, box_bits=4, dual_grid=False)
    l5_hdiag = L5Linear.from_linear(lin, box_bits=4, h_diag=h_vec)
    assert l5_r4.dual_grid is True and l5_r4.input_transform == "fwht64"
    assert l5_r5.dual_grid is True
    assert l5_r3.dual_grid is False
    assert l5_asym.dual_grid is False
    assert l5_optout.dual_grid is False
    assert l5_hdiag.dual_grid is True and l5_hdiag.input_transform == "none"

    # Explicit fwht64 + h_diag still raises ValueError
    with pytest.raises(ValueError, match="input_transform='none'"):
        L5Linear.from_linear(lin, box_bits=4, input_transform="fwht64", h_diag=h_vec)

    # 2. FastL5SwitchGLUAdapter.from_switch_glu: default dual_grid='auto' -> True for R4/R5, False for R3 / explicit False
    moe_layer = _ToyMoELayer(2, k_dim, k_dim, rng)
    sw_r4 = FastL5SwitchGLUAdapter.from_switch_glu(moe_layer.mlp.switch_mlp, box_bits=4)
    sw_r3 = FastL5SwitchGLUAdapter.from_switch_glu(moe_layer.mlp.switch_mlp, box_bits=3)
    sw_off = FastL5SwitchGLUAdapter.from_switch_glu(moe_layer.mlp.switch_mlp, box_bits=4, dual_grid=False)
    assert sw_r4.gate_up_proj.dual_grid is True and sw_r4.down_proj.dual_grid is True
    assert sw_r3.gate_up_proj.dual_grid is False and sw_r3.down_proj.dual_grid is False
    assert sw_off.gate_up_proj.dual_grid is False and sw_off.down_proj.dual_grid is False

    # 3. save_l5_model_dir: default dual_grid='auto' -> R4 True, R3 False, mixed R4+R3 per-proj auto, explicit False opt-out
    m_r4 = _ToyModel([_ToyDenseLayer(k_dim, k_dim, rng)])
    man_r4 = save_l5_model_dir(
        m_r4,
        tmp_path / "l5_auto_r4_het",
        box_bits=4,
        projection_specs={"layers.0.mlp.down_proj": {"box_bits": 3}},
    )
    assert man_r4.dual_grid is True
    assert man_r4.resolve_projection_spec("layers.0.self_attn.q_proj")["dual_grid"] is True
    assert man_r4.resolve_projection_spec("layers.0.mlp.down_proj")["dual_grid"] is False

    man_r3 = save_l5_model_dir(_ToyModel([_ToyDenseLayer(k_dim, k_dim, rng)]), tmp_path / "l5_auto_r3", box_bits=3)
    assert man_r3.dual_grid is False

    man_off = save_l5_model_dir(
        _ToyModel([_ToyDenseLayer(k_dim, k_dim, rng)]), tmp_path / "l5_off_r4", box_bits=4, dual_grid=False
    )
    assert man_off.dual_grid is False

    # 4. Raw headerless L5 encoders default to dual_grid=False (0-flag encode/decode symmetry, high SQNR),
    #    while explicit dual_grid='auto' selects True on symmetric R4/R5 and False on R3.
    from fast_shared.l5_lattice import dequantize_l5_fused_g64_np

    w_raw = (rng.standard_normal((16, k_dim)) * 0.08).astype(np.float32)
    f_np_def = quantize_l5_fused_g64_np(w_raw, box_bits=4)
    deq_np_def = dequantize_l5_fused_g64_np(f_np_def, box_bits=4)
    sqnr_raw = 10.0 * np.log10(
        float(np.sum(w_raw.astype(np.float64) ** 2))
        / max(float(np.sum((w_raw.astype(np.float64) - deq_np_def.astype(np.float64)) ** 2)), 1e-30)
    )
    assert sqnr_raw > 14.0, f"Zero-flag raw L5-R4 encode/decode SQNR regressed: {sqnr_raw:.2f} dB"

    f_np_auto = quantize_l5_fused_g64_np(w_raw, box_bits=4, dual_grid="auto")
    f_np_true = quantize_l5_fused_g64_np(w_raw, box_bits=4, dual_grid=True)
    np.testing.assert_array_equal(f_np_auto, f_np_true)
    f_np_r3_auto = quantize_l5_fused_g64_np(w_raw, box_bits=3, dual_grid="auto")
    f_np_r3_false = quantize_l5_fused_g64_np(w_raw, box_bits=3, dual_grid=False)
    np.testing.assert_array_equal(f_np_r3_auto, f_np_r3_false)

    f_lay_def = quantize_l5_layer_weights(w_raw, box_bits=4, input_transform="none")
    f_lay_auto = quantize_l5_layer_weights(w_raw, box_bits=4, input_transform="none", dual_grid="auto")
    mx.eval(f_lay_def, f_lay_auto)
    np.testing.assert_array_equal(np.asarray(f_lay_def), f_np_def)
    np.testing.assert_array_equal(np.asarray(f_lay_auto), f_np_true)

    # 5. Raw headerless quantize_e8_block defaults to compand_mode='none' (0-flag encode/decode symmetry),
    #    while explicit compand_mode='auto' resolves to 'wc1_c' for symmetric 2b and 'none' for 3b (Row 70 fence).
    from fast_shared.e8_lattice import dequantize_e8_np

    w_e8 = (rng.standard_normal((2, 8, k_dim)) * 0.08).astype(np.float32)
    c2_def, s2_def = quantize_e8_block(w_e8, bits=2, symmetric=True)
    c2_none, s2_none = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="none")
    c2_auto, s2_auto = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="auto")
    c2_wc, s2_wc = quantize_e8_block(w_e8, bits=2, symmetric=True, compand_mode="wc1_c")
    c2_asym_auto, s2_asym_auto = quantize_e8_block(w_e8, bits=2, symmetric=False, compand_mode="auto")
    c2_asym_none, s2_asym_none = quantize_e8_block(w_e8, bits=2, symmetric=False, compand_mode="none")
    c3_auto, s3_auto = quantize_e8_block(w_e8, bits=3, symmetric=True, compand_mode="auto")
    c3_none, s3_none = quantize_e8_block(w_e8, bits=3, symmetric=True, compand_mode="none")
    mx.eval(
        c2_def, s2_def, c2_none, s2_none, c2_auto, s2_auto, c2_wc, s2_wc,
        c2_asym_auto, s2_asym_auto, c2_asym_none, s2_asym_none, c3_auto, s3_auto, c3_none, s3_none,
    )
    np.testing.assert_array_equal(np.asarray(c2_def), np.asarray(c2_none))
    np.testing.assert_array_equal(np.asarray(s2_def).view(np.uint16), np.asarray(s2_none).view(np.uint16))
    deq_e8_def = dequantize_e8_np(np.asarray(c2_def), np.asarray(s2_def), bits=2, symmetric=True)
    assert _cos(w_e8, deq_e8_def) > 0.94
    np.testing.assert_array_equal(np.asarray(c2_auto), np.asarray(c2_wc))
    np.testing.assert_array_equal(np.asarray(s2_auto).view(np.uint16), np.asarray(s2_wc).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(c2_asym_auto), np.asarray(c2_asym_none))
    np.testing.assert_array_equal(np.asarray(c3_auto), np.asarray(c3_none))
    with pytest.raises(ValueError, match="bits=2"):
        quantize_e8_block(w_e8, bits=3, symmetric=True, compand_mode="wc1_c")
