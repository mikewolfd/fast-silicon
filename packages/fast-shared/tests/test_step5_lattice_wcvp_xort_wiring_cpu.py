"""Pure-CPU unit tests for Step 5 wiring (`fs-qiq5`, `fs-4egx`, `fs-9srx`).

Strictly forces `mx.set_default_device(mx.cpu)` so zero Metal GPU work runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

mx.set_default_device(mx.cpu)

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
    collect_h_diag_map,
    discover_l5_layer_files,
    install_l5_adapters_from_dir,
    save_l5_model_dir,
)
from fast_shared.l5_lattice import quantize_l5_fused_g64_np
from fast_shared.l5_metal import L5Linear, quantize_l5_layer_weights
from fast_shared.weighted_cvp import quantize_e8_weighted_cvp, quantize_l5_r4_weighted_cvp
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

    c1, s1 = quantize_e8_block(w_e8, bits=2, symmetric=True, h_diag=h_64)
    c2, s2 = quantize_e8_weighted_cvp(w_e8, h_64, bits=2, symmetric=True, return_mlx=True)
    mx.eval(c1, s1, c2, s2)
    np.testing.assert_array_equal(np.asarray(c1), np.asarray(c2))
    np.testing.assert_array_equal(np.asarray(s1).view(np.uint16), np.asarray(s2).view(np.uint16))

    c3, s3, st3 = quantize_e8_layer_weights(w_e8, bits=2, apply_fwht=False, symmetric=True, h_diag=h_64, return_stats=True)
    mx.eval(c3, s3)
    np.testing.assert_array_equal(np.asarray(c3), np.asarray(c2))
    assert np.isfinite(st3.sqnr_db)

    w_l5 = (rng.standard_normal((8, 64)) * 0.08).astype(np.float32)
    f_lat = quantize_l5_fused_g64_np(w_l5, box_bits=4, fwht_block=0, h_diag=h_64)
    f_ref = quantize_l5_r4_weighted_cvp(w_l5, h_64, use_gpu=False, return_mlx=False)
    np.testing.assert_array_equal(f_lat, f_ref)

    f_met, st_met = quantize_l5_layer_weights(w_l5, box_bits=4, input_transform="none", h_diag=h_64, return_stats=True)
    mx.eval(f_met)
    np.testing.assert_array_equal(np.asarray(f_met), f_ref)
    assert np.isfinite(st_met.sqnr_db)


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

    q4_args = q4_parser().parse_args(["serve", "--l5-dir", "/tmp/l5", "--e8-dir", "/tmp/e8", "--xort-dir", "/tmp/x"])
    assert q4_args.l5_dir == "/tmp/l5" and q4_args.e8_dir == "/tmp/e8" and q4_args.xort_dir == "/tmp/x"
    q4_pack = q4_parser().parse_args(["pack-lattice", "--format", "e8", "--e8-bits", "2", "--output", "/tmp/o"])
    assert q4_pack.compand_mode == "auto"

    g4_args = g4_parser().parse_args(["serve", "--l5-dir", "/tmp/l5", "--xort-dir", "/tmp/x"])
    assert g4_args.l5_dir == "/tmp/l5" and g4_args.xort_dir == "/tmp/x"
    g4_pack = g4_parser().parse_args(["pack-lattice", "--format", "l5", "--box-bits", "5", "--output", "/tmp/o"])
    assert g4_pack.box_bits == 5
