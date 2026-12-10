"""100% CPU-only unit tests for `fast_shared.l5_io` (manifest, atomic save, round-trip & installers).

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is NEVER touched.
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

from fast_shared.l5_io import (
    L5_MANIFEST_FILENAME,
    L5_MANIFEST_FORMAT_VERSION,
    L5LayerManifest,
    build_l5_bucketed_linear_group,
    concat_compatible_l5_linears,
    discover_l5_layer_files,
    discover_l5_layer_projections,
    extract_l5_linear_tensors,
    extract_l5_switch_glu_tensors,
    inspect_l5_safetensor_header_keys,
    install_l5_adapters_from_dir,
    interleave_l5_q_gate_to_q_proj,
    load_l5_layer_tensors,
    load_l5_linear,
    load_l5_switch_glu_adapter,
    save_l5_layer_safetensors,
    save_l5_model_dir,
    split_l5_q_proj_to_q_gate,
    write_l5_manifest,
)
from fast_shared.l5_metal import (
    FastL5SwitchGLUAdapter,
    L5ExpertProjection,
    L5Linear,
)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    """Ensure every test in this module executes strictly on CPU."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _u16_bits(arr: mx.array) -> np.ndarray:
    arr_bf = arr.astype(mx.bfloat16)
    mx.eval(arr_bf)  # guard: allow-eval
    return np.asarray(arr_bf.view(mx.uint16))


# ---------------------------------------------------------------------------
# 1. Manifest Validation, Path-Traversal Guards & Forward-Compatible Fields
# ---------------------------------------------------------------------------


def test_l5_manifest_validation_and_path_traversal_guards(tmp_path: Path) -> None:
    empty_dir = tmp_path / "missing"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match=L5_MANIFEST_FILENAME):
        discover_l5_layer_files(empty_dir)

    d = tmp_path / "valid_base"
    d.mkdir()
    dummy_fused = mx.zeros((4, 6), dtype=mx.uint32)
    rel = save_l5_layer_safetensors(d, 0, {"layers.0.mlp.down_proj.fused": dummy_fused})
    assert rel == "l5_layer_00.safetensors"
    # Verify atomic save left no temp files behind
    assert sorted(p.name for p in d.iterdir()) == ["l5_layer_00.safetensors"]

    manifest_p = d / L5_MANIFEST_FILENAME

    # Non-dict JSON
    manifest_p.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        discover_l5_layer_files(d)

    # Unsupported format_version & bool rejection
    for bad_ver in (0, 2, True):
        manifest_p.write_text(
            json.dumps({"format_version": bad_ver, "layer_files": {"0": rel}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="format_version"):
            discover_l5_layer_files(d)

    # Invalid kind
    manifest_p.write_text(
        json.dumps({"format_version": 1, "kind": "sparse", "layer_files": {"0": rel}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kind"):
        discover_l5_layer_files(d)

    # Invalid box_bits
    for bad_bits in (2, 6, True, "4"):
        manifest_p.write_text(
            json.dumps({"format_version": 1, "box_bits": bad_bits, "layer_files": {"0": rel}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="box_bits"):
            discover_l5_layer_files(d)

    # Invalid input_transform
    manifest_p.write_text(
        json.dumps({"format_version": 1, "input_transform": "dct", "layer_files": {"0": rel}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="input_transform"):
        discover_l5_layer_files(d)

    # Invalid rht_block_size
    for bad_rbs in (96, 8192, True):
        manifest_p.write_text(
            json.dumps(
                {"format_version": 1, "rht_block_size": bad_rbs, "layer_files": {"0": rel}}
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="rht_block_size"):
            discover_l5_layer_files(d)

    # Path traversal & invalid filename rejection
    for bad_rel in (
        "../escape.safetensors",
        "/abs/l5_layer_00.safetensors",
        "sub/../../escape.safetensors",
        "l5_layer_00.bin",
        "sub\\l5_layer_00.safetensors",
        "l5_layer_00.safetensors\x00",
        "",
    ):
        manifest_p.write_text(
            json.dumps({"format_version": 1, "layer_files": {"0": bad_rel}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Invalid L5 layer safetensors filename"):
            discover_l5_layer_files(d)

    # Missing safetensors file
    manifest_p.write_text(
        json.dumps({"format_version": 1, "layer_files": {"0": "missing_00.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing L5 layer 0"):
        discover_l5_layer_files(d)

    # Negative layer index
    manifest_p.write_text(
        json.dumps({"format_version": 1, "layer_files": {"-1": rel}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Negative layer index"):
        discover_l5_layer_files(d)

    # Invalid projection_specs override
    manifest_p.write_text(
        json.dumps(
            {
                "format_version": 1,
                "layer_files": {"0": rel},
                "projection_specs": {"layers.0.mlp.down_proj": {"box_bits": 7}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="box_bits"):
        discover_l5_layer_files(d)

    # Fail-closed check: dual_grid=True is forbidden for box_bits=3 (ABI locked to R4/R5)
    with pytest.raises(ValueError, match="dual_grid"):
        write_l5_manifest(
            d,
            kind="dense",
            layer_files={0: rel},
            box_bits=4,
            dual_grid=True,
            projection_specs={"layers.0.mlp.down_proj": {"box_bits": 3, "dual_grid": True}},
        )

    # Forward-compatible manifest with per-projection LDLQ32 / dual-grid / 3-tier fields
    write_l5_manifest(
        d,
        kind="dense",
        layer_files={0: rel},
        box_bits=4,
        symmetric=True,
        use_subgain=True,
        input_transform="fwht64",
        rht_block_size=4096,
        rht_seed=1000,
        dual_grid=True,
        projection_specs={
            "layers.0.mlp.down_proj": {
                "box_bits": 3,
                "input_transform": "rht4096",
                "rht_seed": 2026,
                "rht_block_size": 1024,
                "dual_grid": False,
                "dual_grid_flags": 0x1,
                "packer": "ldlq32_b2_4x2",
                "hessian_damping": 0.10,
            }
        },
        extra_metadata={"source_model": "synthetic-test"},
    )
    loaded = discover_l5_layer_files(d)
    assert isinstance(loaded, L5LayerManifest)
    assert loaded.format_version == L5_MANIFEST_FORMAT_VERSION
    assert loaded.kind == "dense"
    assert loaded.dual_grid is True
    assert loaded.extra_metadata == {"source_model": "synthetic-test"}

    ov = loaded.resolve_projection_spec("model.layers.0.mlp.down_proj")
    assert ov["box_bits"] == 3
    assert ov["input_transform"] == "rht4096"
    assert ov["rht_seed"] == 2026
    assert ov["rht_block_size"] == 1024
    assert ov["dual_grid"] is False
    assert ov["dual_grid_flags"] == 0x1
    assert ov["packer"] == "ldlq32_b2_4x2"
    assert ov["hessian_damping"] == pytest.approx(0.10)

    default_spec = loaded.resolve_projection_spec("layers.0.mlp.gate_proj")
    assert default_spec["box_bits"] == 4
    assert default_spec["dual_grid"] is True
    assert default_spec["input_transform"] == "fwht64"

    # Zero-byte header discovery
    hdr_keys = inspect_l5_safetensor_header_keys(d / rel)
    assert hdr_keys == {"layers.0.mlp.down_proj.fused"}
    fused_by_l, bias_by_l = discover_l5_layer_projections(loaded)
    assert fused_by_l == {0: {"layers.0.mlp.down_proj"}}
    assert bias_by_l == {0: set()}

    # Wrong-layer tensor check on load
    with pytest.raises(ValueError, match="mismatched key"):
        load_l5_layer_tensors(d, 1, rel)


# ---------------------------------------------------------------------------
# 2. Dense L5Linear Round-Trip (0.0 ULP) + Q/Gate Split & Bucketed Fusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("input_transform", ["fwht64", "rht4096", "none"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_l5_linear_save_reload_zero_ulp_parity(
    tmp_path: Path,
    box_bits: int,
    input_transform: str,
    with_bias: bool,
) -> None:
    rng = np.random.default_rng(1000 + box_bits * 17 + int(with_bias))
    lin = nn.Linear(128, 64, bias=with_bias)
    lin.weight = mx.array(rng.standard_normal((64, 128)) * 0.1, dtype=mx.bfloat16)
    if with_bias:
        lin.bias = mx.array(rng.standard_normal((64,)) * 0.05, dtype=mx.bfloat16)

    orig = L5Linear.from_linear(
        lin,
        box_bits=box_bits,
        input_transform=input_transform,
        encoder_mode="fast",
        use_subgain=True,
        symmetric=True,
        rht_block_size=64,
        rht_seed=777,
    )
    assert orig.dual_grid is (box_bits in (4, 5))
    stem = "layers.0.mlp.down_proj"
    rel = save_l5_layer_safetensors(
        tmp_path,
        0,
        extract_l5_linear_tensors(orig, stem, include_rht_sign_bits=(input_transform == "rht4096")),
    )
    write_l5_manifest(
        tmp_path,
        kind="dense",
        layer_files={0: rel},
        box_bits=box_bits,
        symmetric=True,
        use_subgain=True,
        dual_grid=orig.dual_grid,
        input_transform=input_transform,
        rht_block_size=64,
        rht_seed=777,
    )
    manifest = discover_l5_layer_files(tmp_path)
    tensors = load_l5_layer_tensors(manifest.root, 0, rel)
    reloaded = load_l5_linear(tensors, stem, manifest=manifest, backend="simdgroup")
    assert reloaded.dual_grid is (box_bits in (4, 5))

    x = mx.array(rng.standard_normal((2, 3, 128)) * 0.25, dtype=mx.bfloat16)
    assert np.array_equal(_u16_bits(orig(x)), _u16_bits(reloaded(x)))
    assert np.array_equal(np.asarray(orig.fused), np.asarray(reloaded.fused))


def test_l5_q_proj_split_interleave_and_bucketed_group_zero_ulp() -> None:
    rng = np.random.default_rng(4242)
    num_q_heads, head_dim, hidden = 2, 16, 128
    q_dim = num_q_heads * head_dim

    q_full_base = nn.Linear(hidden, 2 * q_dim, bias=True)
    q_full_base.weight = mx.array(rng.standard_normal((2 * q_dim, hidden)) * 0.08, dtype=mx.bfloat16)
    q_full_base.bias = mx.array(rng.standard_normal((2 * q_dim,)) * 0.02, dtype=mx.bfloat16)
    l5_q_full = L5Linear.from_linear(q_full_base, box_bits=4, input_transform="fwht64")

    l5_q, l5_g = split_l5_q_proj_to_q_gate(l5_q_full, num_q_heads, head_dim)
    reinterleaved_f = interleave_l5_q_gate_to_q_proj(l5_q.fused, l5_g.fused, num_q_heads, head_dim)
    assert l5_q.bias is not None and l5_g.bias is not None and l5_q_full.bias is not None
    reinterleaved_b = interleave_l5_q_gate_to_q_proj(l5_q.bias, l5_g.bias, num_q_heads, head_dim)
    mx.eval(reinterleaved_f, reinterleaved_b)  # guard: allow-eval
    assert np.array_equal(np.asarray(reinterleaved_f), np.asarray(l5_q_full.fused))
    assert np.array_equal(_u16_bits(reinterleaved_b), _u16_bits(l5_q_full.bias))

    # Homogeneous fusion -> 1 bucket, 0.0 ULP exact
    k_base = nn.Linear(hidden, 32, bias=True)
    k_base.weight = mx.array(rng.standard_normal((32, hidden)) * 0.08, dtype=mx.bfloat16)
    k_base.bias = mx.array(rng.standard_normal((32,)) * 0.02, dtype=mx.bfloat16)
    l5_k = L5Linear.from_linear(k_base, box_bits=4, input_transform="fwht64")

    grp_fused = build_l5_bucketed_linear_group(
        [("q", l5_q), ("k", l5_k), ("gate", l5_g)], enable_fusion=True
    )
    grp_sep = build_l5_bucketed_linear_group(
        [("q", l5_q), ("k", l5_k), ("gate", l5_g)], enable_fusion=False
    )
    assert grp_fused.num_gemms == 1
    assert grp_sep.num_gemms == 3

    x = mx.array(rng.standard_normal((1, 4, hidden)) * 0.2, dtype=mx.bfloat16)
    out_f = grp_fused(x)
    out_s = grp_sep(x)
    for key in ("q", "k", "gate"):
        assert np.array_equal(_u16_bits(out_f[key]), _u16_bits(out_s[key]))

    # Heterogeneous L5 tier (R3) + standard nn.Linear -> distinct buckets, 0.0 ULP exact
    v_base = nn.Linear(hidden, 32, bias=True)
    v_base.weight = mx.array(rng.standard_normal((32, hidden)) * 0.08, dtype=mx.bfloat16)
    v_base.bias = mx.array(rng.standard_normal((32,)) * 0.02, dtype=mx.bfloat16)
    l5_v_r3 = L5Linear.from_linear(v_base, box_bits=3, input_transform="fwht64")

    grp_het = build_l5_bucketed_linear_group(
        [("q", l5_q), ("k", l5_k), ("v", l5_v_r3), ("raw", v_base)], enable_fusion=True
    )
    assert grp_het.num_gemms == 3  # (q+k R4), (v R3), (raw Linear)
    out_het = grp_het(x)
    assert np.array_equal(_u16_bits(out_het["q"]), _u16_bits(l5_q(x)))
    assert np.array_equal(_u16_bits(out_het["k"]), _u16_bits(l5_k(x)))
    assert np.array_equal(_u16_bits(out_het["v"]), _u16_bits(l5_v_r3(x)))
    assert np.array_equal(_u16_bits(out_het["raw"]), _u16_bits(v_base(x)))

    # Mismatched concat raises cleanly
    with pytest.raises(ValueError, match="mismatched specs"):
        concat_compatible_l5_linears([l5_q, l5_v_r3])


# ---------------------------------------------------------------------------
# 3. MoE FastL5SwitchGLUAdapter Round-Trip (0.0 ULP) + Heterogeneous Projection Specs
# ---------------------------------------------------------------------------


def test_l5_switch_glu_save_reload_zero_ulp_and_heterogeneous_specs(tmp_path: Path) -> None:
    rng = np.random.default_rng(7070)
    e_dim, h_dim, i_dim = 4, 64, 64

    w_gu = mx.array(rng.standard_normal((e_dim, 2 * i_dim, h_dim)) * 0.1, dtype=mx.bfloat16)
    w_dn = mx.array(rng.standard_normal((e_dim, h_dim, i_dim)) * 0.1, dtype=mx.bfloat16)
    gu_proj = L5ExpertProjection.from_weight(
        w_gu, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,)
    )
    dn_proj = L5ExpertProjection.from_weight(
        w_dn, box_bits=3, input_transform="rht4096", rht_block_size=64, rht_seed=99, alpha_grid=(2.10,)
    )
    assert gu_proj.dual_grid is True
    assert dn_proj.dual_grid is False
    orig = FastL5SwitchGLUAdapter(
        gu_proj, dn_proj, grouped_min_tokens=4, fused_swiglu_min_rows=2, backend="simdgroup"
    )

    rel = save_l5_layer_safetensors(tmp_path, 0, extract_l5_switch_glu_tensors(orig, 0))
    write_l5_manifest(
        tmp_path,
        kind="moe",
        layer_files={0: rel},
        box_bits=4,
        dual_grid=gu_proj.dual_grid,
        input_transform="fwht64",
        projection_specs={
            "layers.0.mlp.switch_mlp.down_proj": {
                "box_bits": 3,
                "dual_grid": False,
                "input_transform": "rht4096",
                "rht_block_size": 64,
                "rht_seed": 99,
            }
        },
    )
    manifest = discover_l5_layer_files(tmp_path)
    reloaded = load_l5_switch_glu_adapter(
        manifest.root,
        0,
        rel,
        manifest=manifest,
        grouped_min_tokens=4,
        fused_swiglu_min_rows=2,
        backend="simdgroup",
    )
    assert reloaded.gate_up_proj.box_bits == 4
    assert reloaded.gate_up_proj.dual_grid is True
    assert reloaded.gate_up_proj.input_transform == "fwht64"
    assert reloaded.down_proj.box_bits == 3
    assert reloaded.down_proj.dual_grid is False
    assert reloaded.down_proj.input_transform == "rht4096"
    assert reloaded.down_proj.rht_block_size == 64
    assert reloaded.down_proj.rht_seed == 99

    for m_tok in (1, 5):
        x = mx.array(rng.standard_normal((m_tok, h_dim)) * 0.25, dtype=mx.bfloat16)
        experts = mx.array(rng.integers(0, e_dim, size=(m_tok, 2), dtype=np.uint32))
        assert np.array_equal(_u16_bits(orig(x, experts)), _u16_bits(reloaded(x, experts)))
        ds0, inv0 = orig.forward_sorted(x, experts)
        ds1, inv1 = reloaded.forward_sorted(x, experts)
        assert np.array_equal(_u16_bits(ds0), _u16_bits(ds1))
        assert np.array_equal(np.asarray(inv0), np.asarray(inv1))


# ---------------------------------------------------------------------------
# 4. Generic Model `save_l5_model_dir` & `install_l5_adapters_from_dir` (Dense / MoE / Mixed)
# ---------------------------------------------------------------------------


class _SyntheticDenseLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.self_attn = _SyntheticAttn(hidden, rng)
        self.mlp = _SyntheticMLP(hidden, inter, rng)

    def __call__(self, x: mx.array) -> mx.array:
        return self.mlp(self.self_attn(x))


class _SyntheticAttn(nn.Module):
    def __init__(self, hidden: int, rng: np.random.Generator) -> None:
        super().__init__()
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = nn.Linear(hidden, hidden, bias=False)
            lin.weight = mx.array(rng.standard_normal((hidden, hidden)) * 0.08, dtype=mx.bfloat16)
            setattr(self, nm, lin)

    def __call__(self, x: mx.array) -> mx.array:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _SyntheticMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, rng: np.random.Generator) -> None:
        super().__init__()
        for nm, i_d, o_d in (
            ("gate_proj", hidden, inter),
            ("up_proj", hidden, inter),
            ("down_proj", inter, hidden),
        ):
            lin = nn.Linear(i_d, o_d, bias=False)
            lin.weight = mx.array(rng.standard_normal((o_d, i_d)) * 0.08, dtype=mx.bfloat16)
            setattr(self, nm, lin)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _SyntheticSwitchProj:
    def __init__(self, w: mx.array) -> None:
        self.weight = w


class _SyntheticSwitchGLU:
    def __init__(self, e_dim: int, h_dim: int, i_dim: int, rng: np.random.Generator) -> None:
        self.gate_up_proj = _SyntheticSwitchProj(
            mx.array(rng.standard_normal((e_dim, 2 * i_dim, h_dim)) * 0.08, dtype=mx.bfloat16)
        )
        self.down_proj = _SyntheticSwitchProj(
            mx.array(rng.standard_normal((e_dim, h_dim, i_dim)) * 0.08, dtype=mx.bfloat16)
        )


class _SyntheticMoeMLP(nn.Module):
    def __init__(self, e_dim: int, h_dim: int, i_dim: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.switch_mlp: Any = _SyntheticSwitchGLU(e_dim, h_dim, i_dim, rng)


class _SyntheticMoeLayer(nn.Module):
    def __init__(self, e_dim: int, h_dim: int, i_dim: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.mlp = _SyntheticMoeMLP(e_dim, h_dim, i_dim, rng)


class _SyntheticModel(nn.Module):
    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = layers


def test_save_and_install_l5_model_dir_dense_and_mixed(tmp_path: Path) -> None:
    rng_a = np.random.default_rng(1234)
    rng_b = np.random.default_rng(1234)
    m_src = _SyntheticModel([_SyntheticDenseLayer(64, 64, rng_a), _SyntheticDenseLayer(64, 64, rng_a)])
    m_dst = _SyntheticModel([_SyntheticDenseLayer(64, 64, rng_b), _SyntheticDenseLayer(64, 64, rng_b)])

    l5_dir = tmp_path / "dense_l5"
    manifest = save_l5_model_dir(
        m_src,
        l5_dir,
        box_bits=4,
        input_transform="fwht64",
        projection_specs={
            "layers.1.mlp.down_proj": {"box_bits": 3, "input_transform": "none"},
        },
        alpha_grid=(3.50,),
        in_place=True,
    )
    assert manifest.kind == "dense"
    assert manifest.dual_grid is True
    assert sorted(manifest.layer_files) == [0, 1]
    assert manifest.projection_specs["layers.1.mlp.down_proj"]["box_bits"] == 3
    assert manifest.projection_specs["layers.1.mlp.down_proj"]["dual_grid"] is False
    assert isinstance(m_src.layers[0].mlp.down_proj, L5Linear)
    assert m_src.layers[0].mlp.down_proj.dual_grid is True
    assert isinstance(m_src.layers[1].mlp.down_proj, L5Linear)
    assert m_src.layers[1].mlp.down_proj.box_bits == 3
    assert m_src.layers[1].mlp.down_proj.dual_grid is False

    installed = install_l5_adapters_from_dir(m_dst, l5_dir, backend="simdgroup")
    assert installed == [0, 1]
    assert isinstance(m_dst.layers[0].mlp.down_proj, L5Linear)
    assert m_dst.layers[0].mlp.down_proj.dual_grid is True
    assert isinstance(m_dst.layers[1].mlp.down_proj, L5Linear)
    assert m_dst.layers[1].mlp.down_proj.box_bits == 3
    assert m_dst.layers[1].mlp.down_proj.dual_grid is False
    assert m_dst.layers[1].mlp.down_proj.input_transform == "none"

    x = mx.array(np.random.default_rng(9).standard_normal((1, 3, 64)) * 0.2, dtype=mx.bfloat16)
    y_src = m_src.layers[1](m_src.layers[0](x))
    y_dst = m_dst.layers[1](m_dst.layers[0](x))
    assert np.array_equal(_u16_bits(y_src), _u16_bits(y_dst))

    # Mixed model (layer 0 dense + layer 1 MoE) -> kind="mixed"
    rng_m = np.random.default_rng(555)
    m_mix = _SyntheticModel(
        [_SyntheticDenseLayer(64, 64, rng_m), _SyntheticMoeLayer(4, 64, 64, rng_m)]
    )
    mix_dir = tmp_path / "mixed_l5"
    mix_manifest = save_l5_model_dir(
        m_mix, mix_dir, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), in_place=True
    )
    assert mix_manifest.kind == "mixed"
    assert mix_manifest.dual_grid is True
    assert isinstance(m_mix.layers[0].mlp.down_proj, L5Linear)
    assert m_mix.layers[0].mlp.down_proj.dual_grid is True
    assert isinstance(m_mix.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)
    assert m_mix.layers[1].mlp.switch_mlp.gate_up_proj.dual_grid is True
    assert m_mix.layers[1].mlp.switch_mlp.down_proj.dual_grid is True

    # Partial install onto fresh clone installs only requested layer
    rng_m2 = np.random.default_rng(555)
    m_mix2 = _SyntheticModel(
        [_SyntheticDenseLayer(64, 64, rng_m2), _SyntheticMoeLayer(4, 64, 64, rng_m2)]
    )
    assert install_l5_adapters_from_dir(m_mix2, mix_dir, layers=[1]) == [1]
    assert not isinstance(m_mix2.layers[0].mlp.down_proj, L5Linear)
    assert isinstance(m_mix2.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)
    assert m_mix2.layers[1].mlp.switch_mlp.gate_up_proj.dual_grid is True
    assert m_mix2.layers[1].mlp.switch_mlp.down_proj.dual_grid is True
