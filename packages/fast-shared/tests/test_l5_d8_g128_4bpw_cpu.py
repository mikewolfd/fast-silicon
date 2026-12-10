"""100% CPU-only unit tests for `fast_shared.l5_d8` & `l5_io` v2 manifest (`fs-9jse`).

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is NEVER touched.
Covers:
  1. Zero-eager-MLX import isolation & pure-CPU codec operation with `mlx` blocked.
  2. Half-Major v2 wire bijection (`4bpw` & `3bpw`), bit-parallel vs independent geometric
     Voronoi decoder, `D_8^4` shift invariance, boundary coset `v^(0)=0 / flip=0xF`,
     `-0.0` scale canonicalization, and fail-closed validator guards.
  3. Quantization SQNR vs shipped `L5-R5` (`>= +0.90 dB`), `w7[15]` coarse sub-gain rescue,
     and `fwht128_np` / `fwht128_mlx` orthogonality parity.
  4. Fail-closed `L5LayerManifest` `format_version=2` (`codec`), `l5_linear_spec_key` codec
     separation, `build_l5_bucketed_linear_group`, `split_l5_q_proj_to_q_gate`, and Gemma-4
     `K=704` (`% 128 != 0`) automatic `l5_box_g64` fallback + 0.0 ULP save/reload roundtrip.
  5. CPU `l5_d8_qmm` & `L5D8Linear` parity across `bpw in {3, 4}`, `input_transform`,
     non-aligned `N=131`, and `M in {0, 1, 5, 17}`.
  6. Metal kernel source & `<= 4 KiB` constant address-space guards.
"""

from __future__ import annotations

from collections.abc import Iterator
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_shared
import fast_shared.l5_d8 as d8
from fast_shared.l5_d8 import (
    L5_BOX_CODEC_G64,
    L5_D8_BYTES_PER_G128,
    L5_D8_CODEC_3BPW,
    L5_D8_CODEC_4BPW,
    L5_D8_DENOM,
    L5_D8_SCF_WORD_INDEX,
    L5_D8_WORDS_PER_G128,
    L5D8Linear,
    d8_minkowski_gauge_32d,
    decode_d8_bitparallel_np,
    decode_d8_reference_from_fields_np,
    dequantize_l5_d8_g128_np,
    extract_l5_d8_subgain_coarse,
    fwht128_mlx,
    fwht128_np,
    is_l5_d8_eligible_k,
    l5_d8_bpw_for_codec,
    l5_d8_codec_for_bpw,
    l5_d8_qmm,
    pack_l5_d8_g128_np,
    q_d8_exact_scaled_np,
    quantize_l5_d8_g128_np,
    quantize_l5_d8_layer_weights,
    resolve_l5_codec_for_k,
    unpack_l5_d8_g128_np,
    voronoi_mod_d8_exact_np,
)
from fast_shared.l5_io import (
    DEFAULT_L5_CODEC,
    L5_MANIFEST_FILENAME,
    L5_MANIFEST_FORMAT_VERSION,
    L5_MANIFEST_FORMAT_VERSION_V2,
    build_l5_bucketed_linear_group,
    concat_compatible_l5_linears,
    discover_l5_layer_files,
    extract_l5_linear_tensors,
    install_l5_adapters_from_dir,
    interleave_l5_q_gate_to_q_proj,
    l5_linear_spec_key,
    load_l5_layer_tensors,
    load_l5_linear,
    save_l5_layer_safetensors,
    save_l5_model_dir,
    split_l5_q_proj_to_q_gate,
    write_l5_manifest,
)
from fast_shared.l5_lattice import (
    dequantize_l5_fused_g64_np,
    is_in_l5_int,
    l5_fused_constant_tables,
    nearest_l5,
    quantize_l5_fused_g64_np,
)
from fast_shared.l5_metal import L5Linear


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


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.mean(ref.astype(np.float64) ** 2))
    err = float(np.mean((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-30))


# ---------------------------------------------------------------------------
# 1. Zero-Eager-MLX Import Isolation & Lazy Exports
# ---------------------------------------------------------------------------


def test_zero_eager_mlx_import_and_cpu_codec_without_mlx() -> None:
    for sym in d8.__all__:
        assert sym in fast_shared.__all__, f"Missing fast_shared.__all__ export: {sym}"
        assert hasattr(fast_shared, sym), f"Missing lazy fast_shared.{sym}"

    # Verify `import fast_shared` never eagerly imports mlx, and `fast_shared.l5_d8` CPU codec runs without mlx
    code = (
        "import sys, numpy as np\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "sys.modules['mlx.nn'] = None\n"
        "import fast_shared\n"
        "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None\n"
        "import fast_shared.l5_d8 as d8\n"
        "rng = np.random.default_rng(7)\n"
        "w = rng.standard_normal((2, 128)).astype(np.float32) * 0.1\n"
        "packed = d8.quantize_l5_d8_g128_np(w, bpw=4)\n"
        "deq = d8.dequantize_l5_d8_g128_np(packed, bpw=4)\n"
        "assert packed.shape == (2, 16) and deq.shape == (2, 128)\n"
        "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Half-Major v2 Wire Bijection, Shift Invariance & Boundary Coset Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bpw", [3, 4])
def test_wire_bijection_bitparallel_vs_reference_and_boundaries(bpw: int) -> None:
    rng = np.random.default_rng(20261210 + bpw * 37)
    n_rows, n_g128 = 8, 4
    n_vecs = n_g128 * 4
    denom = L5_D8_DENOM[bpw]
    wpg = L5_D8_WORDS_PER_G128[bpw]
    scf_idx = L5_D8_SCF_WORD_INDEX[bpw]

    # Generate valid L_5 points via nearest_l5
    raw = rng.standard_normal((n_rows * n_vecs, 32)) * (denom * 0.6)
    p_f64, h_bit, m_idx, a_msg = nearest_l5(raw, k_level=5, mode="fast")
    p_int = np.rint(p_f64).astype(np.int64)
    assert bool(np.all(is_in_l5_int(p_int)))

    tabs = l5_fused_constant_tables()
    c_masks = tabs["rm_lo"][a_msg & 0xFF] ^ tabs["rm_hi"][(a_msg >> 8) & 0xFF]
    b_masks = c_masks ^ tabs["u_tab"][m_idx]
    b_bits = ((b_masks[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & np.uint32(1)).astype(np.int64)
    z_int = (p_int - h_bit.astype(np.int64)[:, None] - 2 * b_bits) >> 2

    z_r = z_int.reshape(n_rows, n_vecs, 32)
    h_r = h_bit.reshape(n_rows, n_vecs)
    m_r = m_idx.reshape(n_rows, n_vecs)
    a_r = a_msg.reshape(n_rows, n_vecs)

    scales = np.abs(rng.standard_normal((n_rows, n_g128))).astype(np.float16) + np.float16(0.05)
    scales[0, 0] = np.float16(-0.0)  # must canonicalize to +0.0 without flipping coarse bit
    q_sub = rng.integers(-8, 8, size=(n_rows, n_g128, 3), dtype=np.int8)
    coarse = rng.integers(0, 2, size=(n_rows, n_g128), dtype=np.uint8)

    packed = pack_l5_d8_g128_np(z_r, h_r, m_r, a_r, scales, q_sub, coarse, bpw=bpw, validate_l5=True)
    assert packed.shape == (n_rows, n_g128 * wpg)
    assert packed.dtype == np.uint32
    assert packed.nbytes == n_rows * n_g128 * L5_D8_BYTES_PER_G128[bpw]
    assert np.array_equal(extract_l5_d8_subgain_coarse(packed, bpw=bpw), coarse)

    # Shift invariance under d * D_8^4: adding arbitrary even-sum 8D shifts produces IDENTICAL words
    q_shift = rng.integers(-3, 4, size=(n_rows, n_vecs, 4, 8), dtype=np.int64)
    q_shift[..., 0] ^= (np.sum(q_shift, axis=-1) & 1)  # enforce D_8 even sum
    z_shifted = z_r + (denom // 4) * q_shift.reshape(n_rows, n_vecs, 32)
    packed_shifted = pack_l5_d8_g128_np(
        z_shifted, h_r, m_r, a_r, scales, q_sub, coarse, bpw=bpw, validate_l5=True
    )
    assert np.array_equal(packed, packed_shifted)

    # Bit-parallel vs independent geometric Voronoi reference decoder: 0 diff & 0 IEEE-754 bit mismatches
    u_bp = unpack_l5_d8_g128_np(packed, bpw=bpw, decoder="bitparallel")
    u_ref = unpack_l5_d8_g128_np(packed, bpw=bpw, decoder="reference")
    for a_u, b_u in zip(u_bp, u_ref):
        assert np.array_equal(a_u, b_u)
    assert np.array_equal(u_bp[0], voronoi_mod_d8_exact_np(p_int, bpw=bpw).reshape(n_rows, n_vecs, 32))
    assert bool(np.all(is_in_l5_int(u_bp[0].reshape(-1, 32))))
    assert float(np.max(d8_minkowski_gauge_32d(u_bp[0], bpw=bpw))) <= 1.0 + 1e-12

    deq_bp = dequantize_l5_d8_g128_np(packed, bpw=bpw, decoder="bitparallel")
    deq_ref = dequantize_l5_d8_g128_np(packed, bpw=bpw, decoder="reference")
    assert np.array_equal(deq_bp.view(np.uint32), deq_ref.view(np.uint32))

    # Adversarial boundary coset: v^(0) = (0..0), flip4 = 0xF -> every block maps coord 0 to -denom
    bnd = np.zeros((1, wpg), dtype=np.uint32)
    bnd[0, scf_idx] = np.uint32(0xFFFF8000 | 0x3400)  # scale=0.25, coarse=1, flip0..3=0xF
    v_bp_b = unpack_l5_d8_g128_np(bnd, bpw=bpw, decoder="bitparallel")[0]
    v_ref_b = unpack_l5_d8_g128_np(bnd, bpw=bpw, decoder="reference")[0]
    assert np.array_equal(v_bp_b, v_ref_b)
    expected_vec = np.zeros((32,), dtype=np.int64)
    expected_vec[[0, 8, 16, 24]] = -denom
    for k in range(4):
        assert np.array_equal(v_bp_b[0, k], expected_vec)

    # Validation fail-closed guards
    bad_sc = scales.copy()
    bad_sc[0, 0] = np.float16(-0.5)
    with pytest.raises(ValueError, match="Negative scale"):
        pack_l5_d8_g128_np(z_r, h_r, m_r, a_r, bad_sc, q_sub, coarse, bpw=bpw)
    bad_z = z_r.copy()
    bad_z[0, 0, 0] ^= 1  # breaks L_5 parity
    with pytest.raises(ValueError, match="Parity mismatch"):
        pack_l5_d8_g128_np(bad_z, h_r, m_r, a_r, scales, q_sub, coarse, bpw=bpw, validate_l5=True)
    with pytest.raises(ValueError, match="divisible by 128"):
        quantize_l5_d8_g128_np(np.zeros((2, 704), dtype=np.float32), bpw=bpw)


def test_q_d8_and_codec_eligibility_helpers() -> None:
    assert l5_d8_codec_for_bpw(4) == L5_D8_CODEC_4BPW
    assert l5_d8_codec_for_bpw(3) == L5_D8_CODEC_3BPW
    assert l5_d8_bpw_for_codec(L5_D8_CODEC_4BPW) == 4
    assert l5_d8_bpw_for_codec(L5_D8_CODEC_3BPW) == 3
    assert is_l5_d8_eligible_k(128) is True
    assert is_l5_d8_eligible_k(2560) is True
    assert is_l5_d8_eligible_k(704) is False
    assert is_l5_d8_eligible_k(64) is False

    # Gemma-4 K=704 fallback
    assert resolve_l5_codec_for_k(L5_D8_CODEC_4BPW, 704) == (L5_BOX_CODEC_G64, 5)
    assert resolve_l5_codec_for_k(L5_D8_CODEC_3BPW, 704) == (L5_BOX_CODEC_G64, 4)
    assert resolve_l5_codec_for_k(L5_D8_CODEC_4BPW, 2560) == (L5_D8_CODEC_4BPW, 5)
    with pytest.raises(ValueError, match="not divisible"):
        resolve_l5_codec_for_k(L5_D8_CODEC_4BPW, 96)

    # q_d8_exact_scaled_np always returns even-sum integer vectors in D_8
    rng = np.random.default_rng(11)
    pts = rng.integers(-64, 65, size=(512, 8), dtype=np.int64)
    q = q_d8_exact_scaled_np(pts, denom=32)
    assert bool(np.all((np.sum(q, axis=1) & 1) == 0))


# ---------------------------------------------------------------------------
# 3. Quantization Quality (`>= +0.90 dB` vs L5-R5) & `w7[15]` Coarse Rescue
# ---------------------------------------------------------------------------


def test_quantize_sqnr_beats_l5_r5_and_coarse_bit_rescues_spread() -> None:
    rng = np.random.default_rng(20261210)
    w = rng.standard_normal((32, 256)).astype(np.float32) * 0.05

    packed_d8, stats_d8 = quantize_l5_d8_g128_np(
        w, bpw=4, fwht_block=64, enable_coarse_bit=True, return_stats=True
    )
    deq_d8 = dequantize_l5_d8_g128_np(packed_d8, bpw=4, fwht_block=64)
    sqnr_d8 = _sqnr_db(w, deq_d8)

    packed_r5 = quantize_l5_fused_g64_np(w, box_bits=5, symmetric=True, fwht_block=64, use_subgain=True)
    deq_r5 = dequantize_l5_fused_g64_np(packed_r5, box_bits=5, symmetric=True, fwht_block=64, use_subgain=True)
    sqnr_r5 = _sqnr_db(w, deq_r5)

    assert stats_d8["wrap_rate"] == 0.0
    assert sqnr_d8 - sqnr_r5 >= 0.90, f"Expected >= +0.90 dB over L5-R5, got {sqnr_d8 - sqnr_r5:+.3f} dB"

    # High inter-32D spread (3x scale jump inside a g128 group): w7[15] coarse mode rescues SQNR
    w_spread = rng.standard_normal((16, 256)).astype(np.float32) * 0.05
    w_spread[:, 32:64] *= 3.0
    w_spread[:, 96:128] *= 0.25
    p_fine = quantize_l5_d8_g128_np(w_spread, bpw=4, fwht_block=0, enable_coarse_bit=False)
    p_auto, st_auto = quantize_l5_d8_g128_np(
        w_spread, bpw=4, fwht_block=0, enable_coarse_bit=True, return_stats=True
    )
    sqnr_fine = _sqnr_db(w_spread, dequantize_l5_d8_g128_np(p_fine, bpw=4))
    sqnr_auto = _sqnr_db(w_spread, dequantize_l5_d8_g128_np(p_auto, bpw=4))
    assert st_auto["coarse_frac"] > 0.25
    assert sqnr_auto > sqnr_fine + 1.0

    # FWHT-128 self-inverse & MLX parity
    x = rng.standard_normal((4, 256)).astype(np.float32)
    h_np = fwht128_np(x)
    assert np.allclose(fwht128_np(h_np), x, atol=1e-6)
    h_mx = fwht128_mlx(mx.array(x, dtype=mx.float32))  # guard: allow-fp32
    mx.eval(h_mx)  # guard: allow-eval
    assert np.allclose(np.asarray(h_mx), h_np, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Manifest v2 Fail-Closed Codec Validation, Spec Keys & K=704 Fallback
# ---------------------------------------------------------------------------


def test_manifest_v2_fail_closed_and_l5_linear_spec_key(tmp_path: Path) -> None:
    d = tmp_path / "v2_checks"
    d.mkdir()
    dummy_fused = mx.zeros((4, 16), dtype=mx.uint32)
    rel = save_l5_layer_safetensors(d, 0, {"layers.0.mlp.down_proj.fused": dummy_fused})
    mp = d / L5_MANIFEST_FILENAME

    # v2 without explicit codec fails closed
    mp.write_text(json.dumps({"format_version": 2, "layer_files": {"0": rel}}), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version=2.*codec"):
        discover_l5_layer_files(d)

    # v2 with unknown codec fails closed
    mp.write_text(
        json.dumps({"format_version": 2, "codec": "l5_bogus", "layer_files": {"0": rel}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="codec"):
        discover_l5_layer_files(d)

    # v1 with non-default codec fails closed (root & projection_specs)
    mp.write_text(
        json.dumps({"format_version": 1, "codec": L5_D8_CODEC_4BPW, "layer_files": {"0": rel}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="format_version=2"):
        discover_l5_layer_files(d)
    mp.write_text(
        json.dumps(
            {
                "format_version": 1,
                "layer_files": {"0": rel},
                "projection_specs": {"layers.0.mlp.down_proj": {"codec": L5_D8_CODEC_4BPW}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="format_version=2"):
        discover_l5_layer_files(d)

    # dual_grid=True rejected on D8 codec
    with pytest.raises(ValueError, match="dual_grid"):
        write_l5_manifest(
            d, kind="dense", layer_files={0: rel}, codec=L5_D8_CODEC_4BPW, box_bits=5, dual_grid=True
        )

    # Auto-bump to format_version=2 for D8 codec, stays v1 for l5_box_g64
    write_l5_manifest(d, kind="dense", layer_files={0: rel}, codec=L5_D8_CODEC_4BPW, box_bits=5)
    m_v2 = discover_l5_layer_files(d)
    assert m_v2.format_version == L5_MANIFEST_FORMAT_VERSION_V2
    assert m_v2.codec == L5_D8_CODEC_4BPW
    assert m_v2.resolve_projection_spec("layers.0.mlp.down_proj")["codec"] == L5_D8_CODEC_4BPW

    d_v1 = tmp_path / "v1_default"
    d_v1.mkdir()
    rel1 = save_l5_layer_safetensors(d_v1, 0, {"layers.0.mlp.down_proj.fused": dummy_fused})
    write_l5_manifest(d_v1, kind="dense", layer_files={0: rel1}, codec=DEFAULT_L5_CODEC, box_bits=5)
    m_v1 = discover_l5_layer_files(d_v1)
    assert m_v1.format_version == L5_MANIFEST_FORMAT_VERSION
    assert m_v1.codec == DEFAULT_L5_CODEC

    # l5_linear_spec_key strictly separates shape-identical L5D8Linear vs L5Linear (both 16 u32/128w!)
    rng = np.random.default_rng(99)
    lin_a = nn.Linear(128, 32, bias=True)
    lin_a.weight = mx.array(rng.standard_normal((32, 128)) * 0.08, dtype=mx.bfloat16)
    lin_a.bias = mx.array(rng.standard_normal((32,)) * 0.02, dtype=mx.bfloat16)
    lin_b = nn.Linear(128, 32, bias=True)
    lin_b.weight = mx.array(rng.standard_normal((32, 128)) * 0.08, dtype=mx.bfloat16)
    lin_b.bias = mx.array(rng.standard_normal((32,)) * 0.02, dtype=mx.bfloat16)

    mod_d8_a = L5D8Linear.from_linear(lin_a, bpw=4, input_transform="fwht64")
    mod_d8_b = L5D8Linear.from_linear(lin_b, bpw=4, input_transform="fwht64")
    mod_box = L5Linear.from_linear(lin_a, box_bits=5, input_transform="fwht64", dual_grid=False)

    assert mod_d8_a.fused.shape == mod_box.fused.shape == (32, 16)
    assert l5_linear_spec_key(mod_d8_a) != l5_linear_spec_key(mod_box)
    assert l5_linear_spec_key(mod_d8_a) == l5_linear_spec_key(mod_d8_b)

    with pytest.raises(ValueError, match="mismatched specs"):
        concat_compatible_l5_linears([mod_d8_a, mod_box])

    # Compatible L5D8Linear concatenation + heterogeneous bucketed group (0.0 ULP exact)
    grp = build_l5_bucketed_linear_group(
        [("d8_a", mod_d8_a), ("d8_b", mod_d8_b), ("box", mod_box)], enable_fusion=True
    )
    assert grp.num_gemms == 2  # (d8_a + d8_b fused) and (box separate)
    x = mx.array(rng.standard_normal((1, 3, 128)) * 0.2, dtype=mx.bfloat16)
    out = grp(x)
    assert np.array_equal(_u16_bits(out["d8_a"]), _u16_bits(mod_d8_a(x)))
    assert np.array_equal(_u16_bits(out["d8_b"]), _u16_bits(mod_d8_b(x)))
    assert np.array_equal(_u16_bits(out["box"]), _u16_bits(mod_box(x)))

    # Q/Gate split + interleave roundtrip on L5D8Linear
    q_lin = nn.Linear(128, 64, bias=True)
    q_lin.weight = mx.array(rng.standard_normal((64, 128)) * 0.08, dtype=mx.bfloat16)
    q_lin.bias = mx.array(rng.standard_normal((64,)) * 0.02, dtype=mx.bfloat16)
    q_d8 = L5D8Linear.from_linear(q_lin, bpw=4, input_transform="fwht64")
    q_only, g_only = split_l5_q_proj_to_q_gate(q_d8, num_q_heads=2, head_dim=16)
    assert isinstance(q_only, L5D8Linear) and isinstance(g_only, L5D8Linear)
    re_f = interleave_l5_q_gate_to_q_proj(q_only.fused, g_only.fused, 2, 16)
    mx.eval(re_f)  # guard: allow-eval
    assert np.array_equal(np.asarray(re_f), np.asarray(q_d8.fused))


class _GemmaK704Attn(nn.Module):
    def __init__(self, hidden: int, rng: np.random.Generator) -> None:
        super().__init__()
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = nn.Linear(hidden, hidden, bias=False)
            lin.weight = mx.array(rng.standard_normal((hidden, hidden)) * 0.06, dtype=mx.bfloat16)
            setattr(self, nm, lin)

    def __call__(self, x: mx.array) -> mx.array:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _GemmaK704MLP(nn.Module):
    def __init__(self, hidden: int, inter: int, rng: np.random.Generator) -> None:
        super().__init__()
        for nm, i_d, o_d in (
            ("gate_proj", hidden, inter),
            ("up_proj", hidden, inter),
            ("down_proj", inter, hidden),
        ):
            lin = nn.Linear(i_d, o_d, bias=False)
            lin.weight = mx.array(rng.standard_normal((o_d, i_d)) * 0.06, dtype=mx.bfloat16)
            setattr(self, nm, lin)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _GemmaK704Layer(nn.Module):
    def __init__(self, hidden: int, inter: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.self_attn = _GemmaK704Attn(hidden, rng)
        self.mlp = _GemmaK704MLP(hidden, inter, rng)

    def __call__(self, x: mx.array) -> mx.array:
        return self.mlp(self.self_attn(x))


class _GemmaK704Model(nn.Module):
    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = layers


def test_k704_gemma4_fallback_save_reload_roundtrip(tmp_path: Path) -> None:
    """Verify K=704 (Gemma-4-26B-A4B, 11x64, %128!=0) auto-falls back to l5_box_g64 in v2 manifest."""
    rng_a = np.random.default_rng(704)
    rng_b = np.random.default_rng(704)
    # hidden=128 (%128==0 -> l5_d8_g128_4bpw), inter=704 (%128==64 -> down_proj falls back to l5_box_g64!)
    m_src = _GemmaK704Model([_GemmaK704Layer(128, 704, rng_a)])
    m_dst = _GemmaK704Model([_GemmaK704Layer(128, 704, rng_b)])

    out_dir = tmp_path / "gemma_k704_d8"
    manifest = save_l5_model_dir(
        m_src,
        out_dir,
        codec=L5_D8_CODEC_4BPW,
        input_transform="fwht64",
        in_place=True,
    )
    assert manifest.format_version == L5_MANIFEST_FORMAT_VERSION_V2
    assert manifest.codec == L5_D8_CODEC_4BPW
    assert manifest.projection_specs["layers.0.mlp.down_proj"]["codec"] == L5_BOX_CODEC_G64
    assert isinstance(m_src.layers[0].self_attn.o_proj, L5D8Linear)
    assert isinstance(m_src.layers[0].mlp.gate_proj, L5D8Linear)
    assert isinstance(m_src.layers[0].mlp.down_proj, L5Linear)
    assert m_src.layers[0].mlp.down_proj.box_bits == 5

    installed = install_l5_adapters_from_dir(m_dst, out_dir, backend="simdgroup")
    assert installed == [0]
    assert isinstance(m_dst.layers[0].self_attn.o_proj, L5D8Linear)
    assert isinstance(m_dst.layers[0].mlp.down_proj, L5Linear)

    x = mx.array(np.random.default_rng(17).standard_normal((1, 2, 128)) * 0.2, dtype=mx.bfloat16)
    assert np.array_equal(_u16_bits(m_src.layers[0](x)), _u16_bits(m_dst.layers[0](x)))


# ---------------------------------------------------------------------------
# 5. CPU `l5_d8_qmm` & `L5D8Linear` Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bpw", [3, 4])
@pytest.mark.parametrize("input_transform", ["fwht64", "fwht128", "none"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_l5_d8_qmm_and_linear_cpu_parity(
    tmp_path: Path, bpw: int, input_transform: str, with_bias: bool
) -> None:
    rng = np.random.default_rng(500 + bpw * 13 + int(with_bias))
    n_dim, k_dim = 131, 256  # non-aligned N=131
    lin = nn.Linear(k_dim, n_dim, bias=with_bias)
    lin.weight = mx.array(rng.standard_normal((n_dim, k_dim)) * 0.08, dtype=mx.bfloat16)
    if with_bias:
        lin.bias = mx.array(rng.standard_normal((n_dim,)) * 0.02, dtype=mx.bfloat16)

    mod = L5D8Linear.from_linear(lin, bpw=bpw, input_transform=input_transform)
    assert mod.codec == l5_d8_codec_for_bpw(bpw)
    assert mod.out_features == n_dim and mod.in_features == k_dim

    # Save & reload via l5_io manifest v2
    stem = "layers.0.self_attn.o_proj"
    rel = save_l5_layer_safetensors(tmp_path, 0, extract_l5_linear_tensors(mod, stem))
    write_l5_manifest(
        tmp_path,
        kind="dense",
        layer_files={0: rel},
        codec=mod.codec,
        box_bits=bpw + 1,
        input_transform=input_transform,
    )
    man = discover_l5_layer_files(tmp_path)
    reloaded = load_l5_linear(load_l5_layer_tensors(man.root, 0, rel), stem, manifest=man)
    assert isinstance(reloaded, L5D8Linear)

    # M=0 empty batch, M=1, M=5
    x0 = mx.zeros((0, k_dim), dtype=mx.bfloat16)
    assert mod(x0).shape == (0, n_dim)

    for m_rows in (1, 5):
        x = mx.array(rng.standard_normal((m_rows, k_dim)) * 0.25, dtype=mx.bfloat16)
        y0 = mod(x)
        y1 = reloaded(x)
        assert np.array_equal(_u16_bits(y0), _u16_bits(y1))

        # Direct reference check via wire dequantizer
        fw_blk = 64 if input_transform == "fwht64" else (128 if input_transform == "fwht128" else 0)
        w_ref = dequantize_l5_d8_g128_np(np.asarray(mod.fused), bpw=bpw, fwht_block=fw_blk)
        y_ref = np.asarray(x.astype(mx.float32), dtype=np.float32) @ w_ref.T
        if with_bias and mod.bias is not None:
            y_ref = y_ref + np.asarray(mod.bias.astype(mx.float32), dtype=np.float32)
        mx.eval(y0)  # guard: allow-eval
        max_diff = float(np.max(np.abs(np.asarray(y0.astype(mx.float32)) - y_ref)))
        assert max_diff <= 1e-2

    # quantize_l5_d8_layer_weights return_stats smoke
    _, st = quantize_l5_d8_layer_weights(lin.weight, bpw=bpw, input_transform="none", return_stats=True)
    assert st.codec == mod.codec and st.sqnr_db > 10.0


# ---------------------------------------------------------------------------
# 6. Metal Kernel Source & Constant Address-Space Guards
# ---------------------------------------------------------------------------


def test_l5_d8_metal_source_and_constant_addrspace_guards() -> None:
    hdr_lut = d8._build_lut_qmv_header()
    hdr_f32 = d8._build_f32_qmv_header()
    hdr_mma = d8._build_mma_header()

    for hdr in (hdr_lut, hdr_f32, hdr_mma):
        assert "load_x4(const constant bfloat16_t*" in hdr
        assert "load_x4(const constant half*" in hdr
        assert "load_x4(const constant float*" in hdr
        assert "d8_load_u2(const constant uint*" in hdr
        assert "d8_load_u4(const constant uint*" in hdr
        assert "SUBGAIN4_LUT[32]" in hdr
        assert "exp2(" not in hdr

    # Zero-ctz one-hot tg_lut lookup + 15-bit LUT helpers
    assert "fill_lut16_i16_fast_half" in hdr_lut
    assert "dot_mask_lut16_i16_int" in hdr_lut
    assert "mm & (0u - mm)" in hdr_lut

    # Winning kl2_rn1_stream half-streamed layout: 4.25 KiB double-buffered TG-SRAM, 1 barrier, 0 hardcoded device casts
    lut_src = inspect.getsource(d8._get_l5_d8_lut_qmv_kernel)
    assert "tg_lut[2][4 * 264]" in lut_src
    assert "tg_xsum[2][8]" in lut_src
    assert "SUBS_PER_SIMD = 16u" in lut_src
    assert "const device" not in lut_src
    assert lut_src.count("threadgroup_barrier") == 1
